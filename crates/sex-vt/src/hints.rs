// SPDX-License-Identifier: GPL-3.0-only
//! Quick-select hints, as kitty's and WezTerm's: everything on the visible screen that
//! looks worth copying or opening (URLs, file paths with an optional `:line:col`, git
//! hashes, IP addresses, email addresses, long numbers) gets a short label to type.
//!
//! The detectors are small hand-written scanners rather than regular expressions, so
//! they cost nothing to build and work without the `regex` feature.

use crate::Screen;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintKind {
    Url,
    Email,
    Ip,
    /// A file path, maybe with `:line` or `:line:col` after it.
    Path,
    /// 7 to 40 hex digits: a git commit.
    Hash,
    /// Four digits or more: a PID, a port, an issue number.
    Number,
}

/// One hint: its label, what it found, and where on the visible screen it is, from
/// (`col`, `row`) to (`end_col`, `end_row`) inclusive (a hint can continue on a
/// soft-wrapped row).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hint {
    pub label: String,
    pub kind: HintKind,
    pub text: String,
    pub col: usize,
    pub row: usize,
    pub end_col: usize,
    pub end_row: usize,
}

/// The order labels take their letters from: the home row first.
pub const ALPHABET: &str = "asdfghjklqwertyuiopzxcvbnm";

const F_WORD: u8 = 1 << 0;
const F_DIGIT: u8 = 1 << 1;
const F_HEX: u8 = 1 << 2;
const F_HEX_LOW: u8 = 1 << 3;
const F_LOCAL: u8 = 1 << 4;
const F_PATH: u8 = 1 << 5;
const F_ALPHA: u8 = 1 << 6;
const F_URL_STOP: u8 = 1 << 7;

const ASCII_CLS: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut i = 0usize;
    while i < 128 {
        let b = i as u8;
        let mut f = 0u8;
        let is_lower = b >= b'a' && b <= b'z';
        let is_upper = b >= b'A' && b <= b'Z';
        let is_alpha = is_lower || is_upper;
        let is_digit = b >= b'0' && b <= b'9';
        let is_alnum = is_alpha || is_digit;
        if is_alnum || b == b'_' {
            f |= F_WORD;
        }
        if is_digit {
            f |= F_DIGIT;
        }
        if is_digit || (b >= b'a' && b <= b'f') || (b >= b'A' && b <= b'F') {
            f |= F_HEX;
        }
        if is_digit || (b >= b'a' && b <= b'f') {
            f |= F_HEX_LOW;
        }
        if is_alnum || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-') {
            f |= F_LOCAL;
        }
        if is_alnum || matches!(b, b'.' | b'_' | b'-' | b'/' | b'~' | b'+' | b'%' | b'@' | b'=' | b',' | b'#') {
            f |= F_PATH;
        }
        if is_alpha {
            f |= F_ALPHA;
        }
        if b <= 0x20 || b == 0x7f || matches!(b, b'<' | b'>' | b'"' | b'`' | b'|' | b'\\' | b'^') {
            f |= F_URL_STOP;
        }
        t[i] = f;
        i += 1;
    }
    t
};

#[inline(always)]
fn cls(c: char) -> u8 {
    let u = c as u32;
    if u < 128 { ASCII_CLS[u as usize] } else { 0 }
}

/// Every detector requires at least one of `:`, `/`, `.`, `@`, or an ASCII digit.
#[inline(always)]
fn is_trigger(c: char) -> bool {
    let u = c as u32;
    u < 128 && matches!(u as u8, b':' | b'/' | b'.' | b'@' | b'0'..=b'9')
}

/// The hints on the visible screen, top to bottom, labelled.
pub fn find(screen: &Screen) -> Vec<Hint> {
    let mut found: Vec<(HintKind, String, (usize, usize), (usize, usize))> = Vec::new();
    let rows = screen.rows();
    let cols = screen.cols();
    let mut chars: Vec<char> = Vec::with_capacity(cols);
    let mut at: Vec<(usize, usize)> = Vec::new();
    let mut hits: Vec<(HintKind, usize, usize)> = Vec::new();
    let mut row = 0;
    while row < rows {
        // A logical line: this row and the visible rows it soft-wraps onto.
        let first = row;
        let mut last = row;
        while last + 1 < rows && screen.visible_line(last).is_some_and(|l| l.wrapped) {
            last += 1;
        }
        chars.clear();
        let mut has_trigger = false;
        let mut non_ws_end = 0usize;
        let mut has_spacer = false;
        if last == first {
            for c in 0..cols {
                let ch = screen.visible(c, first).ch;
                if ch == crate::SPACER {
                    has_spacer = true;
                    continue;
                }
                if is_trigger(ch) {
                    has_trigger = true;
                }
                if ch != ' ' && (ch.is_ascii() || !ch.is_whitespace()) {
                    non_ws_end = chars.len() + 1;
                }
                chars.push(ch);
            }
            if has_trigger && non_ws_end > 0 {
                hits.clear();
                scan_into(&chars[..non_ws_end], &mut hits);
                if !hits.is_empty() {
                    if !has_spacer {
                        for &(kind, a, b) in &hits {
                            let mut text = String::with_capacity(b - a);
                            for &ch in &chars[a..b] {
                                text.push(ch);
                            }
                            found.push((kind, text, (a, first), (b - 1, first)));
                        }
                    } else {
                        at.clear();
                        for c in 0..cols {
                            if screen.visible(c, first).ch != crate::SPACER {
                                at.push((c, first));
                            }
                        }
                        for &(kind, a, b) in &hits {
                            let mut text = String::with_capacity(b - a);
                            for &ch in &chars[a..b] {
                                text.push(ch);
                            }
                            found.push((kind, text, at[a], at[b - 1]));
                        }
                    }
                }
            }
        } else {
            at.clear();
            for r in first..=last {
                for c in 0..cols {
                    let ch = screen.visible(c, r).ch;
                    if ch == crate::SPACER {
                        continue;
                    }
                    if is_trigger(ch) {
                        has_trigger = true;
                    }
                    if ch != ' ' && (ch.is_ascii() || !ch.is_whitespace()) {
                        non_ws_end = chars.len() + 1;
                    }
                    chars.push(ch);
                    at.push((c, r));
                }
            }
            if has_trigger && non_ws_end > 0 {
                hits.clear();
                scan_into(&chars[..non_ws_end], &mut hits);
                for &(kind, a, b) in &hits {
                    let mut text = String::with_capacity(b - a);
                    for &ch in &chars[a..b] {
                        text.push(ch);
                    }
                    found.push((kind, text, at[a], at[b - 1]));
                }
            }
        }
        row = last + 1;
    }
    let labels = labels(found.len());
    found
        .into_iter()
        .zip(labels)
        .map(|((kind, text, (col, row), (end_col, end_row)), label)| Hint {
            label,
            kind,
            text,
            col,
            row,
            end_col,
            end_row,
        })
        .collect()
}

/// `n` labels, none a prefix of another, as short as they can be: single letters while
/// they last, then the remaining letters start two-letter labels (kitty's scheme).
pub fn labels(n: usize) -> Vec<String> {
    let abc = ALPHABET.as_bytes();
    let k = abc.len();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    if n <= k {
        for &b in &abc[..n] {
            let mut s = String::with_capacity(1);
            s.push(b as char);
            out.push(s);
        }
        return out;
    }
    if n <= k * k {
        // s singles leave k - s prefixes of k labels each: s + (k - s) * k >= n.
        let singles = (k * k - n) / (k - 1);
        for &b in &abc[..singles] {
            let mut s = String::with_capacity(1);
            s.push(b as char);
            out.push(s);
        }
        'outer: for &p in &abc[singles..] {
            for &c in abc {
                if out.len() == n {
                    break 'outer;
                }
                let mut s = String::with_capacity(2);
                s.push(p as char);
                s.push(c as char);
                out.push(s);
            }
        }
        return out;
    }
    'three: for &a in abc {
        for &b in abc {
            for &c in abc {
                if out.len() == n {
                    break 'three;
                }
                let mut s = String::with_capacity(3);
                s.push(a as char);
                s.push(b as char);
                s.push(c as char);
                out.push(s);
            }
        }
    }
    out
}

/// What the letters typed so far pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolve {
    /// This hint's label was typed in full.
    Exact(usize),
    /// Some labels start with what was typed: keep reading.
    Prefix,
    /// No label starts with it.
    None,
}

pub fn resolve(hints: &[Hint], typed: &str) -> Resolve {
    if let Some(i) = hints.iter().position(|h| h.label == typed) {
        return Resolve::Exact(i);
    }
    if hints.iter().any(|h| h.label.starts_with(typed)) {
        Resolve::Prefix
    } else {
        Resolve::None
    }
}

// ---- The detectors ----

#[inline(always)]
fn word(c: char) -> bool {
    let u = c as u32;
    if u < 128 { (ASCII_CLS[u as usize] & F_WORD) != 0 } else { c.is_alphanumeric() }
}

#[inline(always)]
fn at_word_end(s: &[char], i: usize) -> bool {
    s.get(i).is_none_or(|&c| !word(c))
}

#[inline(always)]
fn is_path_char(c: char) -> bool {
    let u = c as u32;
    if u < 128 { (ASCII_CLS[u as usize] & F_PATH) != 0 } else { c.is_alphanumeric() }
}

#[inline(always)]
fn is_url_char(c: char) -> bool {
    let u = c as u32;
    if u < 128 { (ASCII_CLS[u as usize] & F_URL_STOP) == 0 } else { !c.is_whitespace() && !c.is_control() }
}

/// Every hint in one logical line, as (kind, start, end exclusive), left to right.
fn scan_into(s: &[char], out: &mut Vec<(HintKind, usize, usize)>) {
    let len = s.len();
    let mut i = 0;
    while i < len {
        let ch = s[i];
        if ch == ' ' {
            i += 1;
            continue;
        }
        let boundary = i == 0 || !word(s[i - 1]);
        if !boundary {
            i += 1;
            if word(ch) {
                while i < len && word(s[i]) {
                    i += 1;
                }
            }
            continue;
        }
        if ch.is_ascii() && !matches!(ch, '\t' | '\n' | '\r' | '\x0b' | '\x0c')
            || !ch.is_whitespace()
        {
            let f = cls(ch);
            let hit = match ch {
                'h' | 'f' | 's' | 'g' | 'm' | 'w' => url(s, i).map(|e| (HintKind::Url, e)),
                _ => None,
            }
            .or_else(|| if (f & F_LOCAL) != 0 { email(s, i).map(|e| (HintKind::Email, e)) } else { None })
            .or_else(|| if (f & F_HEX) != 0 || ch == ':' { ipv6(s, i).map(|e| (HintKind::Ip, e)) } else { None })
            .or_else(|| if (f & F_DIGIT) != 0 { ipv4(s, i).map(|e| (HintKind::Ip, e)) } else { None })
            .or_else(|| if is_path_char(ch) { path(s, i).map(|e| (HintKind::Path, e)) } else { None })
            .or_else(|| if (f & F_HEX_LOW) != 0 { hash(s, i).map(|e| (HintKind::Hash, e)) } else { None })
            .or_else(|| if (f & F_DIGIT) != 0 { number(s, i).map(|e| (HintKind::Number, e)) } else { None });
            if let Some((kind, end)) = hit {
                out.push((kind, i, end));
                i = end;
                continue;
            }
        }
        i += 1;
        if word(ch) {
            while i < len && word(s[i]) {
                i += 1;
            }
        }
    }
}

#[inline]
fn starts_with_bytes(s: &[char], i: usize, p: &[u8]) -> bool {
    if i + p.len() > s.len() {
        return false;
    }
    for (k, &b) in p.iter().enumerate() {
        if s[i + k] != b as char {
            return false;
        }
    }
    true
}

/// Drops sentence punctuation and closing brackets that do not belong to the match.
fn trim_end(s: &[char], start: usize, mut end: usize) -> usize {
    let (mut p, mut b, mut c) = (0isize, 0isize, 0isize);
    for &ch in &s[start..end] {
        match ch {
            '(' => p += 1,
            ')' => p -= 1,
            '[' => b += 1,
            ']' => b -= 1,
            '{' => c += 1,
            '}' => c -= 1,
            _ => {}
        }
    }
    while end > start {
        match s[end - 1] {
            '.' | ',' | ';' | ':' | '!' | '?' | '\'' | '"' => end -= 1,
            ')' if p < 0 => { p += 1; end -= 1; }
            ']' if b < 0 => { b += 1; end -= 1; }
            '}' if c < 0 => { c += 1; end -= 1; }
            _ => break,
        }
    }
    end
}

fn url(s: &[char], i: usize) -> Option<usize> {
    let slen = match s[i] {
        'h' if starts_with_bytes(s, i + 1, b"ttps://") => 8,
        'h' if starts_with_bytes(s, i + 1, b"ttp://") => 7,
        'f' if starts_with_bytes(s, i + 1, b"tp://") => 6,
        'f' if starts_with_bytes(s, i + 1, b"ile://") => 7,
        's' if starts_with_bytes(s, i + 1, b"ftp://") => 7,
        's' if starts_with_bytes(s, i + 1, b"sh://") => 6,
        'g' if starts_with_bytes(s, i + 1, b"it://") => 6,
        'm' if starts_with_bytes(s, i + 1, b"ailto:") => 7,
        'w' if starts_with_bytes(s, i + 1, b"ww.") => 4,
        _ => return None,
    };
    let mut end = i + slen;
    while end < s.len() && is_url_char(s[end]) {
        end += 1;
    }
    let end = trim_end(s, i, end);
    (end > i + slen).then_some(end)
}

fn email(s: &[char], i: usize) -> Option<usize> {
    let mut j = i;
    while j < s.len() && (cls(s[j]) & F_LOCAL) != 0 {
        j += 1;
    }
    if j == i || s.get(j) != Some(&'@') {
        return None;
    }
    let d0 = j + 1;
    let mut k = d0;
    while k < s.len() {
        let c = s[k];
        if (cls(c) & (F_ALPHA | F_DIGIT)) != 0 || c == '-' || c == '.' {
            k += 1;
        } else {
            break;
        }
    }
    while k > d0 && s[k - 1] == '.' {
        k -= 1;
    }
    let domain = &s[d0..k];
    let dot = domain.iter().rposition(|&c| c == '.')?;
    let tld = &domain[dot + 1..];
    (dot > 0 && tld.len() >= 2 && tld.iter().all(|&c| (cls(c) & F_ALPHA) != 0)).then_some(k)
}

fn ipv4(s: &[char], i: usize) -> Option<usize> {
    let mut j = i;
    for part in 0..4 {
        if part > 0 {
            if s.get(j) != Some(&'.') {
                return None;
            }
            j += 1;
        }
        let d0 = j;
        let mut v = 0u32;
        while j < s.len() && j - d0 < 3 {
            let c = s[j];
            if !c.is_ascii_digit() {
                break;
            }
            v = v * 10 + (c as u32 - b'0' as u32);
            j += 1;
        }
        if j == d0 || v > 255 {
            return None;
        }
    }
    if s.get(j).is_some_and(|c| c.is_ascii_digit())
        || (s.get(j) == Some(&'.') && s.get(j + 1).is_some_and(|c| c.is_ascii_digit()))
    {
        return None;
    }
    // An optional port.
    if s.get(j) == Some(&':') && s.get(j + 1).is_some_and(|c| c.is_ascii_digit()) {
        let mut k = j + 1;
        while k < s.len() && s[k].is_ascii_digit() {
            k += 1;
        }
        if at_word_end(s, k) {
            j = k;
        }
    }
    at_word_end(s, j).then_some(j)
}

fn ipv6(s: &[char], i: usize) -> Option<usize> {
    let mut j = i;
    let mut colons = 0usize;
    let mut has_digit = false;
    while j < s.len() {
        let c = s[j];
        let f = cls(c);
        if (f & F_HEX) != 0 {
            if (f & F_DIGIT) != 0 {
                has_digit = true;
            }
            j += 1;
        } else if c == ':' {
            colons += 1;
            j += 1;
        } else {
            break;
        }
    }
    if colons < 2 || !has_digit {
        return None;
    }
    // A trailing lone colon is punctuation ("addr fe80::1: up").
    while j > i && s[j - 1] == ':' && !(j >= i + 2 && s[j - 2] == ':') {
        j -= 1;
        colons -= 1;
    }
    if colons < 2 || (!at_word_end(s, j) && s.get(j) != Some(&'%')) {
        return None;
    }
    let mut doubles = 0usize;
    let mut groups = 0usize;
    let mut colon_run = 0usize;
    let mut group_len = 0usize;
    let mut has_digit_trimmed = false;
    for &c in &s[i..j] {
        if c == ':' {
            if group_len > 0 {
                groups += 1;
                group_len = 0;
            }
            colon_run += 1;
            if colon_run == 2 {
                doubles += 1;
                if doubles > 1 {
                    return None;
                }
            } else if colon_run >= 3 {
                return None;
            }
        } else {
            if c.is_ascii_digit() {
                has_digit_trimmed = true;
            }
            colon_run = 0;
            group_len += 1;
            if group_len > 4 {
                return None;
            }
        }
    }
    if group_len > 0 {
        groups += 1;
    }
    if !has_digit_trimmed {
        return None;
    }
    if !((groups == 8 && doubles == 0) || (doubles == 1 && groups < 8)) {
        return None;
    }
    Some(j)
}

fn path(s: &[char], i: usize) -> Option<usize> {
    let mut j = i;
    let mut saw_trigger = false;
    while j < s.len() {
        let c = s[j];
        if !is_path_char(c) {
            break;
        }
        if c == '/' || c == '.' {
            saw_trigger = true;
        }
        j += 1;
    }
    if !saw_trigger {
        return None;
    }
    let mut j = trim_end(s, i, j);
    let t = &s[i..j];
    let mut has_slash = false;
    let mut has_letter = false;
    let mut has_non_root = false;
    let mut has_inner_dot = false;
    for (k, &c) in t.iter().enumerate() {
        if c == '/' {
            has_slash = true;
        } else {
            if c != '.' && c != '~' {
                has_non_root = true;
            }
            if c == '.' && k > 0 {
                has_inner_dot = true;
            }
            let f = cls(c);
            if (f & F_ALPHA) != 0 || (!c.is_ascii() && c.is_alphabetic()) {
                has_letter = true;
            }
        }
    }
    let dotted = !has_slash && has_inner_dot && t.last().is_some_and(|c| c.is_alphanumeric());
    let line_at = |pos: usize| s.get(pos) == Some(&':') && s.get(pos + 1).is_some_and(|c| c.is_ascii_digit());
    if !has_letter || !has_non_root || !(has_slash || (dotted && line_at(j))) {
        return None;
    }
    // `:line` and `:line:col`.
    for _ in 0..2 {
        if !line_at(j) {
            break;
        }
        let mut k = j + 1;
        while k < s.len() && s[k].is_ascii_digit() {
            k += 1;
        }
        j = k;
    }
    Some(j)
}

fn hash(s: &[char], i: usize) -> Option<usize> {
    let mut j = i;
    let mut has_digit = false;
    let mut has_alpha = false;
    while j < s.len() {
        let f = cls(s[j]);
        if (f & F_HEX_LOW) == 0 {
            break;
        }
        if (f & F_DIGIT) != 0 {
            has_digit = true;
        } else {
            has_alpha = true;
        }
        j += 1;
    }
    let len = j - i;
    ((7..=40).contains(&len) && has_digit && has_alpha && at_word_end(s, j)).then_some(j)
}

fn number(s: &[char], i: usize) -> Option<usize> {
    let mut j = i;
    while j < s.len() && s[j].is_ascii_digit() {
        j += 1;
    }
    (j - i >= 4 && at_word_end(s, j)).then_some(j)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan_line(line: &str) -> Vec<(HintKind, String)> {
        let chars: Vec<char> = line.chars().collect();
        let mut hits = Vec::new();
        scan_into(&chars, &mut hits);
        hits.into_iter().map(|(k, a, b)| (k, chars[a..b].iter().collect())).collect()
    }

    #[test]
    fn colon_boundary_and_ipv6_edge_cases() {
        let got = scan_line("12345:6789 bad:::1 fe80::1: 12:30:45 ::1 2001:db8::1");
        assert_eq!(got, alloc::vec![
            (HintKind::Number, String::from("12345")),
            (HintKind::Number, String::from("6789")),
            (HintKind::Ip, String::from("::1")),
            (HintKind::Ip, String::from("fe80::1")),
            (HintKind::Ip, String::from("::1")),
            (HintKind::Ip, String::from("2001:db8::1")),
        ]);
    }
}
