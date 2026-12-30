// SPDX-License-Identifier: GPL-3.0-only
//! Markdown preview: CommonMark's everyday blocks (headings, paragraphs joined across
//! lines, lists, numbered lists, task boxes, quotes, fenced and indented code, rules,
//! tables kept as text) and inline styles (strong, emphasis, code, links, strikeout),
//! laid out as styled runs for a text grid. Jot wraps and draws them.

use alloc::string::String;
use alloc::vec::Vec;
use crate::swar_zero_bytes;

const LO: u64 = 0x0101_0101_0101_0101;
const T_TICK: u64 = (b'`' as u64) * LO;
const T_STAR: u64 = (b'*' as u64) * LO;
const T_UNDER: u64 = (b'_' as u64) * LO;
const T_TILDE: u64 = (b'~' as u64) * LO;
const T_LBRK: u64 = (b'[' as u64) * LO;
const T_BANG: u64 = (b'!' as u64) * LO;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style { Plain, Strong, Emphasis, Code, Link, Strike, Heading(u8), Quote, Rule, Bullet }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// Columns of indent before the first run (lists, quotes).
    pub indent: usize,
    /// What starts the block (`• `, `1. `, `☐ `, `│ `), drawn in the indent.
    pub marker: String,
    pub runs: Vec<(String, Style)>,
    /// Code keeps its lines; everything else wraps.
    pub code: bool,
    /// Source line the block starts on, so the preview can follow the cursor.
    pub line: usize,
}

#[inline]
fn find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    let splat = (needle as u64) * LO;
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let m = swar_zero_bytes(w ^ splat);
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn find_inline_trigger(bytes: &[u8], mut i: usize) -> Option<usize> {
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let m = swar_zero_bytes(w ^ T_TICK)
            | swar_zero_bytes(w ^ T_STAR)
            | swar_zero_bytes(w ^ T_UNDER)
            | swar_zero_bytes(w ^ T_TILDE)
            | swar_zero_bytes(w ^ T_LBRK)
            | swar_zero_bytes(w ^ T_BANG);
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < bytes.len() {
        if matches!(bytes[i], b'`' | b'*' | b'_' | b'~' | b'[' | b'!') {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn find_pair(bytes: &[u8], a: u8, b: u8) -> Option<usize> {
    let mut off = 0;
    while off + 1 < bytes.len() {
        let rel = find_byte(&bytes[off..bytes.len() - 1], a)?;
        let pos = off + rel;
        if bytes[pos + 1] == b {
            return Some(pos);
        }
        off = pos + 1;
    }
    None
}

#[inline]
fn heading(l: &str) -> Option<(u8, &str)> {
    let b = l.as_bytes();
    if b.first() != Some(&b'#') {
        return None;
    }
    let mut n = 1;
    while n < b.len() && b[n] == b'#' {
        n += 1;
    }
    if n <= 6 && (n == b.len() || b[n] == b' ') {
        Some((n as u8, l[n..].trim().trim_end_matches('#').trim_end()))
    } else {
        None
    }
}

#[cold]
fn is_rule_unicode(l: &str) -> bool {
    let mut ch = '\0';
    let mut count = 0usize;
    for c in l.chars() {
        if c.is_whitespace() {
            continue;
        }
        if c == '-' || c == '*' || c == '_' {
            if ch == '\0' {
                ch = c;
            } else if ch != c {
                return false;
            }
            count += 1;
        } else {
            return false;
        }
    }
    count >= 3
}

#[inline]
fn is_rule(l: &str) -> bool {
    let mut ch = 0u8;
    let mut count = 0usize;
    for &b in l.as_bytes() {
        match b {
            b'-' | b'*' | b'_' => {
                if ch == 0 {
                    ch = b;
                } else if ch != b {
                    return false;
                }
                count += 1;
            }
            b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c => {}
            b if b >= 0x80 => return is_rule_unicode(l),
            _ => return false,
        }
    }
    count >= 3
}

#[inline]
fn setext_level(next: &str) -> Option<u8> {
    let t = next.trim();
    let b = t.as_bytes();
    let first = *b.first()?;
    if first == b'=' && b.iter().all(|&c| c == b'=') {
        Some(1)
    } else if first == b'-' && b.len() >= 2 && b.iter().all(|&c| c == b'-') {
        Some(2)
    } else {
        None
    }
}

#[inline]
fn push_u64(mut v: u64, out: &mut String) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

/// A list item: (indent, marker, rest).
#[inline]
fn item(l: &str) -> Option<(usize, String, &str)> {
    let t = l.trim_start();
    let tb = t.as_bytes();
    let first = *tb.first()?;
    let indent = l.len() - t.len();
    if matches!(first, b'-' | b'*' | b'+') && tb.get(1) == Some(&b' ') {
        let rest = &t[2..];
        if let Some(r) = rest.strip_prefix("[ ] ") {
            return Some((indent, String::from("☐ "), r));
        }
        if let Some(r) = rest.strip_prefix("[x] ").or_else(|| rest.strip_prefix("[X] ")) {
            return Some((indent, String::from("☑ "), r));
        }
        return Some((indent, String::from("• "), rest));
    }
    if first.is_ascii_digit() {
        let mut digits = 1;
        while digits < tb.len() && digits < 10 && tb[digits].is_ascii_digit() {
            digits += 1;
        }
        if digits < 10 {
            let after = &t[digits..];
            if let Some(rest) = after.strip_prefix(". ").or_else(|| after.strip_prefix(") ")) {
                let mut marker = String::with_capacity(digits + 2);
                if let Ok(v) = t[..digits].parse::<u64>() {
                    push_u64(v, &mut marker);
                } else {
                    marker.push_str(&t[..digits]);
                }
                marker.push_str(". ");
                return Some((indent, marker, rest));
            }
        }
    }
    None
}

#[inline]
fn push_run(out: &mut Vec<(String, Style)>, t: &str, st: Style) {
    if t.is_empty() {
        return;
    }
    if let Some(last) = out.last_mut() {
        if last.1 == st {
            last.0.push_str(t);
            return;
        }
    }
    out.push((String::from(t), st));
}

/// Inline styles of one paragraph's text, written into `out` in strict `O(N)`.
fn inline_into(s: &str, base: Style, out: &mut Vec<(String, Style)>) {
    let b = s.as_bytes();
    let mut i = 0;
    let mut plain = 0;
    let mut no_tick = false;
    let mut no_dstar = false;
    let mut no_dunder = false;
    let mut no_dtilde = false;
    let mut no_star = false;
    let mut no_under = false;
    let mut no_link = false;

    while let Some(pos) = find_inline_trigger(b, i) {
        i = pos;
        let c = b[i];
        let mut hit: Option<(usize, &str, Style)> = None;
        match c {
            b'`' if !no_tick => {
                if let Some(e) = find_byte(&b[i + 1..], b'`') {
                    hit = Some((e + 2, &s[i + 1..i + 1 + e], Style::Code));
                } else {
                    no_tick = true;
                }
            }
            b'*' if b.get(i + 1) == Some(&b'*') => {
                if !no_dstar {
                    if let Some(e) = find_pair(&b[i + 2..], b'*', b'*') {
                        if e > 0 {
                            hit = Some((e + 4, &s[i + 2..i + 2 + e], Style::Strong));
                        }
                    } else {
                        no_dstar = true;
                    }
                }
            }
            b'_' if b.get(i + 1) == Some(&b'_') => {
                if !no_dunder {
                    if let Some(e) = find_pair(&b[i + 2..], b'_', b'_') {
                        if e > 0 {
                            hit = Some((e + 4, &s[i + 2..i + 2 + e], Style::Strong));
                        }
                    } else {
                        no_dunder = true;
                    }
                }
            }
            b'~' if b.get(i + 1) == Some(&b'~') => {
                if !no_dtilde {
                    if let Some(e) = find_pair(&b[i + 2..], b'~', b'~') {
                        if e > 0 {
                            hit = Some((e + 4, &s[i + 2..i + 2 + e], Style::Strike));
                        }
                    } else {
                        no_dtilde = true;
                    }
                }
            }
            b'*' if !no_star && i + 1 < b.len() && !b[i + 1].is_ascii_whitespace() => {
                if let Some(e) = find_byte(&b[i + 1..], b'*') {
                    if e > 0 {
                        hit = Some((e + 2, &s[i + 1..i + 1 + e], Style::Emphasis));
                    }
                } else {
                    no_star = true;
                }
            }
            b'_' if !no_under && i + 1 < b.len() && !b[i + 1].is_ascii_whitespace() => {
                let in_word = i > 0 && b[i - 1].is_ascii_alphanumeric();
                if !in_word {
                    if let Some(e) = find_byte(&b[i + 1..], b'_') {
                        if e > 0 {
                            hit = Some((e + 2, &s[i + 1..i + 1 + e], Style::Emphasis));
                        }
                    } else {
                        no_under = true;
                    }
                }
            }
            b'[' if !no_link => {
                if let Some(close) = find_pair(&b[i..], b']', b'(') {
                    if let Some(end) = find_byte(&b[i + close + 2..], b')') {
                        hit = Some((close + 3 + end, &s[i + 1..i + close], Style::Link));
                    } else {
                        no_link = true;
                    }
                } else {
                    no_link = true;
                }
            }
            b'!' if !no_link && b.get(i + 1) == Some(&b'[') => {
                if let Some(close) = find_pair(&b[i..], b']', b'(') {
                    if let Some(end) = find_byte(&b[i + close + 2..], b')') {
                        hit = Some((close + 3 + end, &s[i + 2..i + close], Style::Link));
                    } else {
                        no_link = true;
                    }
                } else {
                    no_link = true;
                }
            }
            _ => {}
        }
        match hit {
            Some((n, inner, st)) => {
                push_run(out, &s[plain..i], base);
                let st = if base != Style::Plain && st == Style::Emphasis {
                    base
                } else {
                    st
                };
                if st == Style::Code {
                    push_run(out, inner, st);
                } else {
                    inline_into(inner, st, out);
                }
                i += n;
                plain = i;
            }
            None => {
                i += 1;
            }
        }
    }
    push_run(out, &s[plain..], base);
}

/// Inline styles of one paragraph's text.
pub fn inline(s: &str, base: Style) -> Vec<(String, Style)> {
    let mut out = Vec::new();
    inline_into(s, base, &mut out);
    out
}

/// Zero-allocation line cursor matching `text.split('\n')` identically with 1-line lookahead.
struct LineCursor<'a> {
    text: &'a str,
    pos: usize,
    done: bool,
    idx: usize,
    peeked: Option<(usize, &'a str)>,
}

impl<'a> LineCursor<'a> {
    #[inline]
    fn new(text: &'a str) -> Self {
        Self { text, pos: 0, done: false, idx: 0, peeked: None }
    }

    #[inline]
    fn raw_next(&mut self) -> Option<(usize, &'a str)> {
        if self.done {
            return None;
        }
        let line_idx = self.idx;
        self.idx += 1;
        let bytes = self.text.as_bytes();
        match find_byte(&bytes[self.pos..], b'\n') {
            Some(rel) => {
                let end = self.pos + rel;
                let line = &self.text[self.pos..end];
                self.pos = end + 1;
                Some((line_idx, line))
            }
            None => {
                let line = &self.text[self.pos..];
                self.pos = bytes.len();
                self.done = true;
                Some((line_idx, line))
            }
        }
    }

    #[inline]
    fn next(&mut self) -> Option<(usize, &'a str)> {
        if let Some(p) = self.peeked.take() {
            return Some(p);
        }
        self.raw_next()
    }

    #[inline]
    fn peek(&mut self) -> Option<&'a str> {
        if self.peeked.is_none() {
            self.peeked = self.raw_next();
        }
        self.peeked.map(|(_, l)| l)
    }
}

pub fn parse(text: &str) -> Vec<Block> {
    let mut out = Vec::new();
    let mut cur = LineCursor::new(text);
    let mut para = String::new();
    while let Some((start, raw_line)) = cur.next() {
        let l = raw_line.trim_end_matches('\r');
        if l.trim().is_empty() {
            continue;
        }
        let trimmed_start = l.trim_start();
        if let Some(fence) = if trimmed_start.starts_with("```") {
            Some("```")
        } else if trimmed_start.starts_with("~~~") {
            Some("~~~")
        } else {
            None
        } {
            let mut runs = Vec::new();
            while let Some((_, line)) = cur.next() {
                if line.trim_start().starts_with(fence) {
                    break;
                }
                runs.push((String::from(line), Style::Code));
            }
            out.push(Block { indent: 2, marker: String::new(), runs, code: true, line: start });
            continue;
        }
        if l.starts_with("    ") || l.starts_with('\t') {
            let mut runs = Vec::new();
            let push_code = |runs: &mut Vec<(String, Style)>, line: &str| {
                let s = line.trim_start_matches('\t').get(4.min(line.len())..).unwrap_or("");
                runs.push((String::from(s), Style::Code));
            };
            push_code(&mut runs, raw_line);
            while let Some(next_line) = cur.peek() {
                if !(next_line.starts_with("    ") || next_line.starts_with('\t')) {
                    break;
                }
                let (_, line) = cur.next().unwrap();
                push_code(&mut runs, line);
            }
            out.push(Block { indent: 2, marker: String::new(), runs, code: true, line: start });
            continue;
        }
        if let Some((n, t)) = heading(l) {
            out.push(Block { indent: 0, marker: String::new(), runs: inline(t, Style::Heading(n)), code: false, line: start });
            continue;
        }
        // Setext headings: a line underlined with === or ---.
        let maybe_item = item(l);
        if maybe_item.is_none() {
            if let Some(next_line) = cur.peek() {
                if let Some(n) = setext_level(next_line) {
                    let _ = cur.next();
                    out.push(Block { indent: 0, marker: String::new(), runs: inline(l.trim(), Style::Heading(n)), code: false, line: start });
                    continue;
                }
            }
        }
        if is_rule(l) {
            out.push(Block { indent: 0, marker: String::new(), runs: alloc::vec![(String::new(), Style::Rule)], code: false, line: start });
            continue;
        }
        if trimmed_start.starts_with('>') {
            para.clear();
            para.push_str(trimmed_start[1..].trim());
            while let Some(next_line) = cur.peek() {
                let ns = next_line.trim_start();
                if !ns.starts_with('>') {
                    break;
                }
                let _ = cur.next();
                let t = ns[1..].trim();
                if !para.is_empty() {
                    para.push(' ');
                }
                para.push_str(t);
            }
            out.push(Block { indent: 2, marker: String::from("│ "), runs: inline(&para, Style::Quote), code: false, line: start });
            continue;
        }
        if let Some((ind, marker, rest)) = maybe_item {
            para.clear();
            para.push_str(rest.trim());
            // Lazy continuation lines belong to the item.
            while let Some(next_line) = cur.peek() {
                if next_line.trim().is_empty()
                    || !next_line.starts_with(' ')
                    || item(next_line).is_some()
                    || heading(next_line).is_some()
                {
                    break;
                }
                let _ = cur.next();
                para.push(' ');
                para.push_str(next_line.trim());
            }
            let width = marker.chars().count();
            out.push(Block { indent: ind / 2 * 2 + width, marker, runs: inline(&para, Style::Plain), code: false, line: start });
            continue;
        }
        // A paragraph: lines until a blank line or another block begins.
        para.clear();
        let mut first_line = Some(l);
        let mut emitted_table = false;
        loop {
            let t = if let Some(fl) = first_line.take() {
                fl
            } else {
                let Some(next_raw) = cur.peek() else { break };
                let nt = next_raw.trim_end_matches('\r');
                let ns = nt.trim_start();
                if nt.trim().is_empty()
                    || heading(nt).is_some()
                    || item(nt).is_some()
                    || ns.starts_with('>')
                    || ns.starts_with("```")
                    || (!para.is_empty() && is_rule(nt))
                    || (!para.is_empty() && ns.starts_with('|'))
                {
                    break;
                }
                let _ = cur.next();
                nt
            };
            // Tables keep their own lines.
            if t.trim_start().starts_with('|') {
                let mut runs = Vec::new();
                runs.push((String::from(t.trim()), Style::Plain));
                while let Some(next_raw) = cur.peek() {
                    if !next_raw.trim_start().starts_with('|') {
                        break;
                    }
                    let (_, line) = cur.next().unwrap();
                    runs.push((String::from(line.trim()), Style::Plain));
                }
                out.push(Block { indent: 0, marker: String::new(), runs, code: true, line: start });
                para.clear();
                emitted_table = true;
                break;
            }
            let hard = t.ends_with("  ");
            if !para.is_empty() {
                para.push(' ');
            }
            para.push_str(t.trim());
            if hard {
                para.push('\n');
            }
        }
        if !emitted_table && !para.is_empty() {
            out.push(Block { indent: 0, marker: String::new(), runs: inline(&para, Style::Plain), code: false, line: start });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_paths_match_blocks_and_inline_edge_cases() {
        let md = "# Title\n\nSome **bold** and *it* and `code`,\njoined line.\n\n- one\n- [x] done\n1. first\n\n> quoted\n> more\n\n```\nfn x() {}\n```\n\n---\nsnake_case_word and [a link](http://x)\n";
        let b = parse(md);
        assert_eq!(b[0].runs, alloc::vec![(String::from("Title"), Style::Heading(1))]);
        assert_eq!(b[1].runs.len(), 7);
        assert_eq!((b[2].marker.as_str(), b[3].marker.as_str(), b[4].marker.as_str()), ("• ", "☑ ", "1. "));
        assert_eq!(b[5].runs[0].0, "quoted more");
        assert!(b[6].code && b[6].runs[0].0 == "fn x() {}");
        assert_eq!(b[7].runs[0].1, Style::Rule);
        assert_eq!(b[8].runs, alloc::vec![(String::from("snake_case_word and "), Style::Plain), (String::from("a link"), Style::Link)]);
        assert_eq!(b[8].line, 17);
        assert_eq!(inline("~~gone~~ **_both_**", Style::Plain), alloc::vec![(String::from("gone"), Style::Strike), (String::from(" "), Style::Plain), (String::from("both"), Style::Strong)]);
        assert_eq!(parse("Title\n=====\ntext")[0].runs[0].1, Style::Heading(1));
        assert!(is_rule(" - - - ") && !is_rule("--") && !is_rule("-*-"));
        // Unmatched delimiters stay plain text without quadratic rescanning.
        let adv = "[a *b _c `d ~~e";
        assert_eq!(inline(adv, Style::Plain), alloc::vec![(String::from(adv), Style::Plain)]);
    }
}
