// SPDX-License-Identifier: GPL-3.0-only
//! Searching the scrollback: plain text or (with the `regex` feature) a regular
//! expression over history and screen together, soft-wrapped rows joined into the line
//! the program wrote. Matches are in absolute rows, and the screen keeps a set of them
//! to paint ([`Screen::set_highlights`]).

use crate::{Point, Screen};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// A match from `start` to `end`, both inclusive, in absolute rows (row 0 is the oldest
/// history line). A match on a soft-wrapped line can end on a later row than it starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Match {
    pub start: Point,
    pub end: Point,
}
impl Match {
    pub fn contains(&self, p: Point) -> bool { p >= self.start && p <= self.end }
}

/// How the renderer paints a cell for the search highlights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Highlight {
    None,
    Match,
    /// The match the search is on now.
    Current,
}

/// Most matches one search returns: enough for any screenful of scrollback.
const MAX_MATCHES: usize = 100_000;

impl Screen {
    /// Every match of `pattern` in history and screen, oldest first. A plain pattern is
    /// literal text; with `regex` it is a regular expression (when the crate is built
    /// without the `regex` feature, or the expression does not compile, nothing matches).
    /// Matches do not overlap and are never empty.
    pub fn search(&self, pattern: &str, regex: bool, case_sensitive: bool) -> Vec<Match> {
        let mut out = Vec::new();
        if pattern.is_empty() { return out; }
        let mut finder = match Finder::new(pattern, regex, case_sensitive) { Some(f) => f, None => return out };
        let total = self.history.len() + self.rows;
        let is_plain = finder.is_plain_ascii();
        let cols = self.cols;
        let mut row = 0;
        let mut ascii_buf: Vec<u8> = Vec::new();
        let mut text = String::new();
        let mut cells: Vec<Point> = Vec::new();
        let mut offsets: Vec<usize> = Vec::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();

        while row < total && out.len() < MAX_MATCHES {
            // One logical line: this row and the rows it soft-wraps onto.
            let first = row;
            let mut last = row;
            while last + 1 < total && self.abs_line(last).is_some_and(|l| l.wrapped) { last += 1; }
            ranges.clear();

            if is_plain {
                // Zero-alloc ASCII fast path: byte offset maps directly to (row, col) with
                // no UTF-8 encoding and no offsets/cells arrays built.
                ascii_buf.clear();
                let mut all_ascii = true;
                let mut uniform_width = true;
                'ascii_fill: for r in first..=last {
                    let Some(line) = self.abs_line(r) else { break };
                    if r < last && line.cells.len() != cols { uniform_width = false; }
                    let keep = if r == last {
                        line.cells.iter().rposition(|c| c.ch != ' ').map_or(0, |i| i + 1)
                    } else {
                        line.cells.len()
                    };
                    let old_len = ascii_buf.len();
                    ascii_buf.resize(old_len + keep, 0);
                    let dst = &mut ascii_buf[old_len..old_len + keep];
                    for (slot, c) in dst.iter_mut().zip(&line.cells[..keep]) {
                        let ch = c.ch;
                        if !ch.is_ascii() || ch == crate::SPACER {
                            all_ascii = false;
                            break 'ascii_fill;
                        }
                        *slot = ch as u8;
                    }
                }
                if all_ascii {
                    finder.find_all_ascii(&ascii_buf, &mut |a, b| ranges.push((a, b)));
                    if !ranges.is_empty() {
                        if first == last {
                            for &(a, b) in &ranges {
                                if b > a {
                                    out.push(Match {
                                        start: Point { row: first, col: a },
                                        end: Point { row: first, col: b - 1 },
                                    });
                                }
                            }
                        } else if uniform_width {
                            for &(a, b) in &ranges {
                                if b > a {
                                    let last_idx = b - 1;
                                    out.push(Match {
                                        start: Point { row: first + a / cols, col: a % cols },
                                        end: Point { row: first + last_idx / cols, col: last_idx % cols },
                                    });
                                }
                            }
                        } else {
                            self.build_cell_map(first, last, &mut text, &mut offsets, &mut cells);
                            push_mapped_matches(&ranges, &offsets, &cells, &mut out);
                        }
                    }
                    row = last + 1;
                    continue;
                }
            }

            // General UTF-8 path (regex, non-ASCII, or lines containing wide-char SPACERs).
            // Only build `offsets`/`cells` when the line actually produces a match.
            text.clear();
            for r in first..=last {
                let Some(line) = self.abs_line(r) else { break };
                let keep = if r == last {
                    line.cells.iter().rposition(|c| c.ch != ' ').map_or(0, |i| i + 1)
                } else {
                    line.cells.len()
                };
                for c in &line.cells[..keep] {
                    if c.ch == crate::SPACER { continue; }
                    text.push(c.ch);
                }
            }
            finder.find_all(&text, &mut |a, b| {
                if out.len() + ranges.len() < MAX_MATCHES { ranges.push((a, b)); }
            });
            if !ranges.is_empty() {
                self.build_cell_map(first, last, &mut text, &mut offsets, &mut cells);
                push_mapped_matches(&ranges, &offsets, &cells, &mut out);
                if out.len() >= MAX_MATCHES { break; }
            }
            row = last + 1;
        }
        out.truncate(MAX_MATCHES);
        out
    }

    fn build_cell_map(
        &self,
        first: usize,
        last: usize,
        text: &mut String,
        offsets: &mut Vec<usize>,
        cells: &mut Vec<Point>,
    ) {
        text.clear();
        offsets.clear();
        cells.clear();
        for r in first..=last {
            let Some(line) = self.abs_line(r) else { break };
            let keep = if r == last {
                line.cells.iter().rposition(|c| c.ch != ' ').map_or(0, |i| i + 1)
            } else {
                line.cells.len()
            };
            for (col, c) in line.cells[..keep].iter().enumerate() {
                if c.ch == crate::SPACER { continue; }
                offsets.push(text.len());
                cells.push(Point { row: r, col });
                text.push(c.ch);
            }
        }
        offsets.push(text.len());
    }

    /// The matches the renderer paints, and which one is current (painted stronger).
    pub fn set_highlights(&mut self, matches: Vec<Match>, current: Option<usize>) {
        self.ext.highlights = matches;
        self.ext.highlights_base = self.ext.dropped;
        self.ext.current = current.filter(|&i| i < self.ext.highlights.len());
        self.all_dirty = true;
    }
    pub fn clear_highlights(&mut self) {
        if !self.ext.highlights.is_empty() { self.ext.highlights.clear(); self.ext.current = None; self.all_dirty = true; }
    }
    /// The highlighted matches, in today's absolute rows (ones that left the history are gone).
    pub fn highlights(&self) -> Vec<Match> {
        let shift = self.ext.dropped.wrapping_sub(self.ext.highlights_base);
        self.ext.highlights.iter().filter(|m| m.start.row >= shift).map(|m| Match {
            start: Point { row: m.start.row - shift, col: m.start.col },
            end: Point { row: m.end.row - shift, col: m.end.col },
        }).collect()
    }
    pub fn current_highlight(&self) -> Option<usize> { self.ext.current }
    /// How a visible cell is highlighted.
    pub fn highlight(&self, col: usize, row: usize) -> Highlight {
        if self.ext.highlights.is_empty() { return Highlight::None; }
        let p = self.point_at(col, row);
        // Stored rows are as they were when set; shift the point instead of every match.
        let shift = self.ext.dropped.wrapping_sub(self.ext.highlights_base);
        let p = Point { row: p.row.saturating_add(shift), col: p.col };
        let hs = &self.ext.highlights;
        let i = hs.partition_point(|m| m.start <= p);
        if i == 0 || !hs[i - 1].contains(p) { return Highlight::None; }
        if self.ext.current == Some(i - 1) { Highlight::Current } else { Highlight::Match }
    }
    /// Brings absolute row `row` into view, a third of the way down, unless it is
    /// already visible.
    pub fn scroll_to(&mut self, row: usize) {
        let top = self.point_at(0, 0).row;
        if row >= top && row < top + self.rows { return; }
        self.view_top(row.saturating_sub(self.rows / 3));
    }
}

#[inline]
fn push_mapped_matches(
    ranges: &[(usize, usize)],
    offsets: &[usize],
    cells: &[Point],
    out: &mut Vec<Match>,
) {
    if cells.is_empty() { return; }
    for &(a, b) in ranges {
        // Byte range a..b to the cells of its first and last characters.
        let first = offsets.partition_point(|&o| o < a);
        let last = offsets.partition_point(|&o| o < b).saturating_sub(1);
        if first < cells.len() && last >= first {
            out.push(Match { start: cells[first], end: cells[last.min(cells.len() - 1)] });
        }
    }
}

/// Builds the Knuth-Morris-Pratt longest-proper-prefix-suffix table once per search.
fn build_lps<T: PartialEq>(needle: &[T]) -> Vec<usize> {
    let mut lps = vec![0usize; needle.len()];
    let mut len = 0usize;
    let mut i = 1usize;
    while i < needle.len() {
        if needle[i] == needle[len] {
            len += 1;
            lps[i] = len;
            i += 1;
        } else if len != 0 {
            len = lps[len - 1];
        } else {
            lps[i] = 0;
            i += 1;
        }
    }
    lps
}

/// Zero-alloc linear-time exact byte matcher with first+last byte skip.
#[inline]
fn find_exact_bytes(hay: &[u8], needle: &[u8], lps: &[usize], hit: &mut dyn FnMut(usize, usize)) {
    let m = needle.len();
    let len = hay.len();
    if m == 0 || m > len { return; }
    let first = needle[0];
    let last = needle[m - 1];
    let mut i = 0usize;
    let mut j = 0usize;
    while i < len {
        if j == 0 {
            if i + m > len { break; }
            while i + m <= len && !(hay[i] == first && hay[i + m - 1] == last) { i += 1; }
            if i + m > len { break; }
            if m == 1 {
                hit(i, i + 1);
                i += 1;
                continue;
            }
            j = 1;
            i += 1;
            continue;
        }
        if hay[i] == needle[j] {
            j += 1;
            i += 1;
            if j == m {
                hit(i - m, i);
                j = 0;
            }
        } else {
            j = lps[j - 1];
        }
    }
}

/// Matches a single byte against a pre-lowercased ASCII byte using branchless `| 0x20`
/// for ASCII letters. Exact for all bytes in `0x00..=0xFF`.
#[inline(always)]
fn ascii_eq_ci(b: u8, lo: u8, is_alpha: bool) -> bool {
    if is_alpha { (b | 0x20) == lo } else { b == lo }
}

/// Zero-alloc linear-time ASCII case-insensitive byte matcher with first+last byte skip.
#[inline]
fn find_ascii_ci_bytes(hay: &[u8], needle_lower: &[u8], lps: &[usize], hit: &mut dyn FnMut(usize, usize)) {
    let m = needle_lower.len();
    let len = hay.len();
    if m == 0 || m > len { return; }
    let first_lo = needle_lower[0];
    let first_alpha = first_lo.is_ascii_lowercase();
    let last_lo = needle_lower[m - 1];
    let last_alpha = last_lo.is_ascii_lowercase();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < len {
        if j == 0 {
            while i + m <= len
                && !(ascii_eq_ci(hay[i], first_lo, first_alpha)
                    && ascii_eq_ci(hay[i + m - 1], last_lo, last_alpha))
            {
                i += 1;
            }
            if i + m > len { break; }
            if m == 1 {
                hit(i, i + 1);
                i += 1;
                continue;
            }
            j = 1;
            i += 1;
            continue;
        }
        if hay[i].to_ascii_lowercase() == needle_lower[j] {
            j += 1;
            i += 1;
            if j == m {
                hit(i - m, i);
                j = 0;
            }
        } else {
            j = lps[j - 1];
        }
    }
}

/// A plain or regex matcher. Calls back with byte ranges of non-overlapping, non-empty matches.
enum Finder {
    PlainExact { bytes: Vec<u8>, lps: Vec<usize>, ascii: bool },
    PlainFold {
        needle_bytes: Vec<u8>,
        byte_lps: Vec<usize>,
        needle_chars: Vec<char>,
        char_lps: Vec<usize>,
        hay: Vec<(usize, char)>,
        ascii: bool,
    },
    #[cfg(feature = "regex")]
    Regex(regex_automata::meta::Regex),
}
impl Finder {
    fn new(pattern: &str, regex: bool, case_sensitive: bool) -> Option<Finder> {
        if regex {
            #[cfg(feature = "regex")]
            {
                let syntax = regex_automata::util::syntax::Config::new().case_insensitive(!case_sensitive);
                return regex_automata::meta::Regex::builder().syntax(syntax).build(pattern).ok().map(Finder::Regex);
            }
            #[cfg(not(feature = "regex"))]
            return None;
        }
        if case_sensitive {
            let bytes = pattern.as_bytes().to_vec();
            let lps = build_lps(&bytes);
            Some(Finder::PlainExact { ascii: pattern.is_ascii(), bytes, lps })
        } else {
            let ascii = pattern.is_ascii();
            let needle_bytes = if ascii {
                pattern.as_bytes().iter().map(|b| b.to_ascii_lowercase()).collect()
            } else {
                Vec::new()
            };
            let byte_lps = if ascii { build_lps(&needle_bytes) } else { Vec::new() };
            let needle_chars: Vec<char> = pattern.chars().map(fold_char).collect();
            let char_lps = build_lps(&needle_chars);
            Some(Finder::PlainFold { needle_bytes, byte_lps, needle_chars, char_lps, hay: Vec::new(), ascii })
        }
    }
    #[inline]
    fn is_plain_ascii(&self) -> bool {
        match self {
            Finder::PlainExact { ascii, .. } | Finder::PlainFold { ascii, .. } => *ascii,
            #[cfg(feature = "regex")]
            Finder::Regex(_) => false,
        }
    }
    #[inline]
    fn find_all_ascii(&mut self, bytes: &[u8], hit: &mut dyn FnMut(usize, usize)) {
        match self {
            Finder::PlainExact { bytes: needle, lps, ascii } => {
                if *ascii { find_exact_bytes(bytes, needle, lps, hit); }
            }
            Finder::PlainFold { needle_bytes, byte_lps, ascii, .. } => {
                if *ascii { find_ascii_ci_bytes(bytes, needle_bytes, byte_lps, hit); }
            }
            #[cfg(feature = "regex")]
            Finder::Regex(_) => {}
        }
    }
    fn find_all(&mut self, text: &str, hit: &mut dyn FnMut(usize, usize)) {
        match self {
            Finder::PlainExact { bytes: needle, lps, .. } => {
                find_exact_bytes(text.as_bytes(), needle, lps, hit);
            }
            Finder::PlainFold { needle_bytes, byte_lps, needle_chars, char_lps, hay, ascii } => {
                if *ascii && text.is_ascii() {
                    find_ascii_ci_bytes(text.as_bytes(), needle_bytes, byte_lps, hit);
                    return;
                }
                hay.clear();
                hay.extend(text.char_indices().map(|(i, c)| (i, fold_char(c))));
                let m = needle_chars.len();
                let len = hay.len();
                if m == 0 || m > len { return; }
                let first = needle_chars[0];
                let mut i = 0usize;
                let mut j = 0usize;
                while i < len {
                    if j == 0 {
                        if i + m > len { break; }
                        while i < len && hay[i].1 != first { i += 1; }
                        if i + m > len { break; }
                        j = 1;
                        i += 1;
                        if m == 1 {
                            let start = hay[i - 1].0;
                            let end = hay.get(i).map_or(text.len(), |p| p.0);
                            hit(start, end);
                            j = 0;
                        }
                        continue;
                    }
                    if hay[i].1 == needle_chars[j] {
                        j += 1;
                        i += 1;
                        if j == m {
                            let start = hay[i - m].0;
                            let end = hay.get(i).map_or(text.len(), |p| p.0);
                            hit(start, end);
                            j = 0;
                        }
                    } else {
                        j = char_lps[j - 1];
                    }
                }
            }
            #[cfg(feature = "regex")]
            Finder::Regex(re) => {
                for m in re.find_iter(text) { if !m.is_empty() { hit(m.start(), m.end()); } }
            }
        }
    }
}

/// Simple case folding: one lowercase character per character, which is what a terminal
/// search needs (no expansions such as `ß` to `ss`).
#[inline]
fn fold_char(c: char) -> char { if c.is_ascii() { c.to_ascii_lowercase() } else { c.to_lowercase().next().unwrap_or(c) } }