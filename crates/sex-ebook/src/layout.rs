// SPDX-License-Identifier: GPL-3.0-only
//! Text reflowed into pages of `cols` characters by `rows` lines, for a monospace face.
//! Each chapter starts a page. A position in a book is (chapter, character offset in
//! the chapter's text), where a chapter's text is its blocks joined by one separator
//! each; every page knows the offset of its first character, so a position saved at
//! one font size finds the page holding the same text at another.
use crate::{Book, Kind};
use alloc::string::String;
use alloc::vec::Vec;

const SWAR_HI: u64 = 0x8080_8080_8080_8080;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style { Body, Heading, Quote, Pre }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line { pub text: String, pub style: Style }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page {
    pub chapter: usize,
    /// The chapter offset of the first character on the page.
    pub start: usize,
    pub lines: Vec<Line>,
}

/// A place in a book that does not depend on the page size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Position { pub chapter: usize, pub offset: usize }

struct Pager { cols: usize, rows: usize, pages: Vec<Page>, chapter: usize }

impl Pager {
    #[inline]
    fn line(&mut self, text: String, style: Style, offset: usize) {
        let need_new = self.pages.last().map_or(true, |p| p.chapter != self.chapter || p.lines.len() >= self.rows);
        if need_new {
            // No blank line at the top of a page.
            if text.is_empty() { return; }
            self.pages.push(Page { chapter: self.chapter, start: offset, lines: Vec::with_capacity(self.rows) });
        }
        self.pages.last_mut().unwrap().lines.push(Line { text, style });
    }
}

#[inline]
fn is_all_ascii(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        if (w & SWAR_HI) != 0 {
            return false;
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] >= 0x80 {
            return false;
        }
        i += 1;
    }
    true
}

/// Wraps `text` to `cols` characters, invoking `emit(char_start, trimmed_line)` without
/// allocating `Vec<char>` or intermediate `String`s. Returns total character count in `text`.
fn wrap_each(text: &str, cols: usize, mut emit: impl FnMut(usize, &str)) -> usize {
    let cols = cols.max(1);
    let bytes = text.as_bytes();
    if is_all_ascii(bytes) {
        let len = bytes.len();
        let mut i = 0usize;
        while i < len {
            while i < len && bytes[i] == b' ' {
                i += 1;
            }
            if i >= len {
                break;
            }
            let start = i;
            let mut end = (start + cols).min(len);
            if end < len && bytes[end] != b' ' {
                let mut sp = end;
                while sp > start + 1 {
                    sp -= 1;
                    if bytes[sp] == b' ' {
                        end = sp;
                        break;
                    }
                }
            }
            emit(start, text[start..end].trim_end());
            i = end;
        }
        return len;
    }
    wrap_each_utf8(text, cols, emit)
}

fn wrap_each_utf8(text: &str, cols: usize, mut emit: impl FnMut(usize, &str)) -> usize {
    let mut b_pos = 0usize;
    let mut c_pos = 0usize;
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut total_chars = 0usize;

    while b_pos < len {
        while b_pos < len && bytes[b_pos] == b' ' {
            b_pos += 1;
            c_pos += 1;
        }
        if b_pos >= len {
            break;
        }
        let start_b = b_pos;
        let start_c = c_pos;
        let mut scan_b = b_pos;
        let mut scan_c = c_pos;
        let mut last_sp: Option<(usize, usize)> = None;
        while scan_b < len && scan_c - start_c < cols {
            let b = bytes[scan_b];
            if b < 0x80 {
                if b == b' ' && scan_c > start_c {
                    last_sp = Some((scan_c, scan_b));
                }
                scan_b += 1;
            } else {
                let Some(ch) = text[scan_b..].chars().next() else { break };
                scan_b += ch.len_utf8();
            }
            scan_c += 1;
        }
        let (end_c, end_b) = if scan_b < len && bytes[scan_b] != b' ' {
            if let Some(sp) = last_sp { sp } else { (scan_c, scan_b) }
        } else {
            (scan_c, scan_b)
        };
        emit(start_c, text[start_b..end_b].trim_end());
        b_pos = end_b;
        c_pos = end_c;
        if c_pos > total_chars {
            total_chars = c_pos;
        }
    }
    if c_pos > total_chars {
        total_chars = c_pos;
    }
    total_chars
}

/// Words wrapped to `cols`, each line with the char index in `text` where it starts.
/// A word longer than a line is cut.
pub fn wrap(text: &str, cols: usize) -> Vec<(usize, String)> {
    let cols = cols.max(1);
    let mut out = Vec::with_capacity((text.len() / cols).saturating_add(1));
    let _ = wrap_each(text, cols, |start, line| out.push((start, String::from(line))));
    out
}

/// The book's pages at `cols` by `rows` characters.
pub fn paginate(book: &Book, cols: usize, rows: usize) -> Vec<Page> {
    let mut p = Pager { cols: cols.max(8), rows: rows.max(2), pages: Vec::new(), chapter: 0 };
    for (n, chapter) in book.chapters.iter().enumerate() {
        p.chapter = n;
        let mut offset = 0;
        for block in &chapter.blocks {
            let (style, indent, first) = match block.kind {
                Kind::Heading(_) => (Style::Heading, 0, ""),
                Kind::Quote => (Style::Quote, 2, ""),
                Kind::Item => (Style::Body, 2, "- "),
                Kind::Pre => (Style::Pre, 0, ""),
                Kind::Para => (Style::Body, 0, ""),
            };
            if p.pages.last().is_some_and(|pg| pg.chapter == n) {
                p.line(String::new(), style, offset);
            }
            if style == Style::Pre {
                let mut at = offset;
                for raw in block.text.split('\n') {
                    if raw.is_empty() {
                        p.line(String::from(" "), style, at);
                        at += 1;
                    } else if is_all_ascii(raw.as_bytes()) {
                        let rb = raw.as_bytes();
                        for (k, piece) in rb.chunks(p.cols).enumerate() {
                            let s = core::str::from_utf8(piece).unwrap_or("");
                            p.line(String::from(s), style, at + k * p.cols);
                        }
                        at += rb.len() + 1;
                    } else {
                        let mut start_b = 0usize;
                        let mut count = 0usize;
                        let mut chunk_idx = 0usize;
                        let mut total_raw = 0usize;
                        for (bi, _) in raw.char_indices() {
                            if count == p.cols {
                                p.line(String::from(&raw[start_b..bi]), style, at + chunk_idx * p.cols);
                                start_b = bi;
                                count = 0;
                                chunk_idx += 1;
                            }
                            count += 1;
                            total_raw += 1;
                        }
                        p.line(String::from(&raw[start_b..]), style, at + chunk_idx * p.cols);
                        at += total_raw + 1;
                    }
                }
                offset = at;
            } else {
                let width = p.cols - indent;
                let mut k = 0usize;
                let first_pad = indent.saturating_sub(first.len());
                let used = wrap_each(&block.text, width, |at, text| {
                    let pad = if k == 0 { first_pad } else { indent };
                    let prefix_len = if k == 0 { first.len() } else { 0 };
                    let mut line = String::with_capacity(pad + prefix_len + text.len());
                    for _ in 0..pad {
                        line.push(' ');
                    }
                    if k == 0 {
                        line.push_str(first);
                    }
                    line.push_str(text);
                    p.line(line, style, offset + at);
                    k += 1;
                });
                offset += used + 1;
            }
        }
        if !p.pages.last().is_some_and(|pg| pg.chapter == n) {
            // An empty chapter still has a page, so the TOC can open it.
            p.pages.push(Page { chapter: n, start: 0, lines: Vec::new() });
        }
    }
    p.pages
}

/// The page holding `pos`: the last page that starts at or before it (`O(log P)`).
pub fn page_of(pages: &[Page], pos: Position) -> usize {
    let key = (pos.chapter, pos.offset);
    pages.partition_point(|p| (p.chapter, p.start) <= key).checked_sub(1).unwrap_or(0)
}

/// The first page of `chapter` (or the last page before it, if it has none).
pub fn chapter_page(pages: &[Page], chapter: usize) -> usize { page_of(pages, Position { chapter, offset: 0 }) }

impl Page {
    pub fn position(&self) -> Position { Position { chapter: self.chapter, offset: self.start } }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Chapter;

    #[test]
    fn wrap_paginate_and_page_of_edge_cases() {
        assert!(wrap("   ", 10).is_empty());
        assert_eq!(wrap("abcdefghijkl", 5), alloc::vec![(0, String::from("abcde")), (5, String::from("fghij")), (10, String::from("kl"))]);
        assert_eq!(wrap("ééééé  ààà", 5), alloc::vec![(0, String::from("ééééé")), (7, String::from("ààà"))]);
        assert_eq!(wrap("a bbbbbb", 4), alloc::vec![(0, String::from("a")), (2, String::from("bbbb")), (6, String::from("bb"))]);
        let book = Book {
            format: crate::Format::Epub,
            title: String::new(),
            author: String::new(),
            toc: alloc::vec![],
            images: alloc::vec![],
            chapters: alloc::vec![
                Chapter { title: String::from("0"), blocks: alloc::vec![] },
                Chapter {
                    title: String::from("1"),
                    blocks: alloc::vec![
                        crate::Block { kind: Kind::Heading(1), text: String::from("H") },
                        crate::Block { kind: Kind::Item, text: String::from("café one two three four") },
                        crate::Block { kind: Kind::Pre, text: String::from("\néééééééééé\n") },
                    ],
                },
            ],
        };
        let pages = paginate(&book, 8, 2);
        assert_eq!(chapter_page(&pages, 0), 0);
        assert_eq!(chapter_page(&pages, 1), 1);
        for ch in 0..2 {
            for off in 0..40 {
                let pos = Position { chapter: ch, offset: off };
                let linear = pages.iter().rposition(|p| (p.chapter, p.start) <= (ch, off)).unwrap_or(0);
                assert_eq!(page_of(&pages, pos), linear);
            }
        }
    }
}
