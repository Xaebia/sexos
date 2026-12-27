// SPDX-License-Identifier: GPL-3.0-only
//! Soft wrap: a line split into screen rows of at most `cols` columns, breaking after
//! spaces where it can and mid-word only when a word is wider than the row. The text
//! itself never changes; rows are byte ranges into the line.

use alloc::vec::Vec;

/// Display columns of one character (tabs to the next multiple of four).
#[inline]
fn width(c: u8, col: usize) -> usize { if c == b'\t' { 4 - (col & 3) } else { 1 } }

/// Rows of `line` (one line, no `\n`) at `cols` columns: (start, end) byte offsets.
/// An empty line is one empty row.
pub fn rows(line: &[u8], cols: usize) -> Vec<(usize, usize)> {
    let cols = cols.max(1);
    if line.is_empty() { return alloc::vec![(0, 0)]; }
    let mut out = Vec::with_capacity((line.len() / cols).saturating_add(1));
    let len = line.len();
    let mut start = 0;
    while start < len {
        let mut col = 0;
        let mut at = start;
        let mut last_break = None;
        while at < len {
            let b = line[at];
            let w = width(b, col);
            if col + w > cols { break; }
            col += w;
            let next = if b < 0x80 { at + 1 } else { crate::next_char(line, at) };
            if b == b' ' || b == b'\t' { last_break = Some(next); }
            at = next;
        }
        if at >= len { out.push((start, len)); return out; }
        let end = match last_break { Some(b) if b > start => b, _ => at.max(crate::next_char(line, start)) };
        out.push((start, end));
        start = end;
    }
    out
}

/// Which row of `rows` holds byte `at` (the end of the line belongs to the last row;
/// a break point belongs to the row it starts).
#[inline]
pub fn row_of(rows: &[(usize, usize)], at: usize) -> usize {
    rows.partition_point(|r| r.1 <= at).min(rows.len().saturating_sub(1))
}
