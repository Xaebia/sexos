// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Strings and translations in Fluent's syntax (projectfluent.org), the format Firefox
//! and many Rust programs use, read by our own parser: `fluent-rs` needs `std`, and
//! SexOS programs are often `no_std`. (Moved here from Weft on 2026-12-05 so Tatami,
//! the Shell and every other program share it.)
//!
//! What it reads: messages and terms (`-brand = SexOS`), attributes (`.tooltip = ...`),
//! multi-line values, comments, placeables with variables (`{ $count }`), terms and
//! other messages (`{ -brand }`, `{ other-message }`), string and number literals, and
//! select expressions on numbers (CLDR plural categories of the language) or strings:
//!
//! ```text
//! files-selected = { $count ->
//!     [0] Nothing selected
//!     [one] One file selected
//!    *[other] { $count } files selected
//! }
//! ```
//!
//! A message missing in the person's language comes from English, then shows its id,
//! so a half-translated program still works.
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

const LO: u64 = 0x0101_0101_0101_0101;
const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const HI: u64 = 0x8080_8080_8080_8080;

#[inline(always)]
fn find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    let splat = (needle as u64) * LO;
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let x = w ^ splat;
        let m = !(((x & LOW7).wrapping_add(LOW7)) | x) & HI;
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] == needle { return Some(i); }
        i += 1;
    }
    None
}

/// Zero-allocation line cursor matching `str::lines()` identically with 2-line lookahead.
struct LineCursor<'a> {
    s: &'a str,
    pos: usize,
    buf: [Option<&'a str>; 2],
    len: usize,
}

impl<'a> LineCursor<'a> {
    #[inline]
    fn new(s: &'a str) -> Self {
        Self { s, pos: 0, buf: [None, None], len: 0 }
    }

    #[inline]
    fn raw_next(&mut self) -> Option<&'a str> {
        let b = self.s.as_bytes();
        if self.pos >= b.len() {
            return None;
        }
        match find_byte(&b[self.pos..], b'\n') {
            Some(rel) => {
                let nl = self.pos + rel;
                let end = if nl > self.pos && b[nl - 1] == b'\r' { nl - 1 } else { nl };
                let line = &self.s[self.pos..end];
                self.pos = nl + 1;
                Some(line)
            }
            None => {
                let line = &self.s[self.pos..];
                self.pos = b.len();
                Some(line)
            }
        }
    }

    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        if self.len > 0 {
            let item = self.buf[0];
            self.buf[0] = self.buf[1];
            self.buf[1] = None;
            self.len -= 1;
            return item;
        }
        self.raw_next()
    }

    #[inline]
    fn peek(&mut self, idx: usize) -> Option<&'a str> {
        while self.len <= idx {
            let n = self.raw_next()?;
            self.buf[self.len] = Some(n);
            self.len += 1;
        }
        self.buf[idx]
    }
}

/// A value given to a message.
#[derive(Clone, Debug, PartialEq)]
pub enum Arg<'a> { Str(&'a str), Num(f64) }

impl<'a> From<&'a str> for Arg<'a> { fn from(s: &'a str) -> Self { Arg::Str(s) } }
impl From<i64> for Arg<'_> { fn from(n: i64) -> Self { Arg::Num(n as f64) } }
impl From<usize> for Arg<'_> { fn from(n: usize) -> Self { Arg::Num(n as f64) } }
impl From<f64> for Arg<'_> { fn from(n: f64) -> Self { Arg::Num(n) } }

#[derive(Clone, Debug, PartialEq)]
enum Part { Text(String), Var(String), Ref(String), Lit(String), Select { selector: String, variants: Vec<(String, Pattern)>, default: usize } }

#[derive(Clone, Debug, PartialEq, Default)]
struct Pattern(Vec<Part>);

#[derive(Clone, Debug, Default)]
struct Message { value: Option<Pattern>, attrs: BTreeMap<String, Pattern> }

/// One language's messages.
#[derive(Clone, Debug, Default)]
pub struct Catalog { messages: BTreeMap<String, Message> }

/// A parse problem: the line and what was wrong. Bad entries are skipped, the rest kept.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem { pub line: usize, pub what: &'static str }

#[inline]
fn is_cont_line(cur: &mut LineCursor<'_>) -> bool {
    let Some(l) = cur.peek(0) else { return false };
    let t = l.trim_start();
    if l.trim() == "}" {
        return true;
    }
    if (l.starts_with(' ') || l.starts_with('\t')) && !t.starts_with('.') {
        return true;
    }
    if l.trim().is_empty() {
        return cur
            .peek(1)
            .is_some_and(|x| x.starts_with(' ') && !x.trim_start().starts_with('.'));
    }
    false
}

impl Catalog {
    /// Reads an `.ftl` text; returns the problems it skipped.
    pub fn add_ftl(&mut self, ftl: &str) -> Vec<Problem> {
        let mut problems = Vec::new();
        let mut cur = LineCursor::new(ftl);
        let mut line_no = 0usize;
        let mut current: Option<&str> = None;
        let mut body_buf = String::new();
        while let Some(line) = cur.next() {
            line_no += 1;
            let n = line_no;
            if line.trim().is_empty() || line.starts_with('#') {
                if !line.starts_with(' ') {
                    current = if line.trim().is_empty() { current } else { None };
                }
                continue;
            }
            let indented = line.starts_with(' ') || line.starts_with('\t');
            let (is_attr, key, first) = if indented {
                let t = line.trim_start();
                if let Some(rest) = t.strip_prefix('.') {
                    match rest.split_once('=') {
                        Some((k, v)) => (true, k.trim(), v),
                        None => { problems.push(Problem { line: n, what: "attribute without =" }); continue; }
                    }
                } else {
                    problems.push(Problem { line: n, what: "indented line outside a message" });
                    continue;
                }
            } else {
                match line.split_once('=') {
                    Some((k, v)) => (false, k.trim(), v),
                    None => { problems.push(Problem { line: n, what: "line without =" }); continue; }
                }
            };
            let first_trimmed = first.trim_start();
            let body: &str = if is_cont_line(&mut cur) {
                body_buf.clear();
                body_buf.push_str(first_trimmed);
                while is_cont_line(&mut cur) {
                    let l = cur.next().unwrap();
                    line_no += 1;
                    body_buf.push('\n');
                    body_buf.push_str(l.trim_start());
                }
                body_buf.trim_end()
            } else {
                first_trimmed.trim_end()
            };
            let Some(pattern) = parse_pattern(body) else {
                problems.push(Problem { line: n, what: "bad placeable" });
                continue;
            };
            if is_attr {
                match current.and_then(|c| self.messages.get_mut(c)) {
                    Some(m) => { m.attrs.insert(key.to_string(), pattern); }
                    None => problems.push(Problem { line: n, what: "attribute without a message" }),
                }
            } else {
                if !valid_id(key) {
                    problems.push(Problem { line: n, what: "bad identifier" });
                    continue;
                }
                let value = if body.is_empty() { None } else { Some(pattern) };
                self.messages.insert(key.to_string(), Message { value, attrs: BTreeMap::new() });
                current = Some(key);
            }
        }
        problems
    }
    pub fn has(&self, id: &str) -> bool { self.messages.contains_key(id) }
    pub fn len(&self) -> usize { self.messages.len() }
    pub fn is_empty(&self) -> bool { self.messages.is_empty() }
}

#[inline]
fn valid_id(s: &str) -> bool {
    let s = s.strip_prefix('-').unwrap_or(s);
    let b = s.as_bytes();
    b.first().is_some_and(u8::is_ascii_alphabetic)
        && b.iter().all(|&c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

fn parse_pattern(s: &str) -> Option<Pattern> {
    let b = s.as_bytes();
    let Some(first) = find_byte(b, b'{') else {
        let mut parts = Vec::new();
        if !s.is_empty() {
            parts.push(Part::Text(s.to_string()));
        }
        return Some(Pattern(parts));
    };
    let mut parts = Vec::new();
    let mut i = 0;
    let mut open = first;
    loop {
        // Find the matching brace.
        let mut depth = 0usize;
        let mut j = open;
        let mut in_str = false;
        while j < b.len() {
            match b[j] {
                b'"' => in_str = !in_str,
                b'{' if !in_str => depth += 1,
                b'}' if !in_str => {
                    depth -= 1;
                    if depth == 0 { break; }
                }
                _ => {}
            }
            j += 1;
        }
        if j >= b.len() { return None; }
        if open > i {
            parts.push(Part::Text(s[i..open].to_string()));
        }
        parts.push(parse_placeable(s[open + 1..j].trim())?);
        i = j + 1;
        match find_byte(&b[i..], b'{') {
            Some(rel) => open = i + rel,
            None => {
                if i < b.len() {
                    parts.push(Part::Text(s[i..].to_string()));
                }
                return Some(Pattern(parts));
            }
        }
    }
}

fn parse_placeable(s: &str) -> Option<Part> {
    if let Some((sel, rest)) = s.split_once("->") {
        let selector = sel.trim().strip_prefix('$')?.to_string();
        let mut variants = Vec::new();
        let mut default = None;
        let mut cur: Option<(String, String, bool)> = None;
        for line in rest.lines() {
            let t = line.trim();
            if t.is_empty() { if let Some(c) = cur.as_mut() { c.1.push('\n'); } continue; }
            let (star, t2) = match t.strip_prefix('*') { Some(r) => (true, r), None => (false, t) };
            if t2.starts_with('[') {
                if let Some(end) = t2.find(']') {
                    if let Some((k, v, d)) = cur.take() { if d { default = Some(variants.len()); } variants.push((k, parse_pattern(v.trim())?)); }
                    cur = Some((t2[1..end].trim().to_string(), t2[end + 1..].trim_start().to_string(), star));
                    continue;
                }
            }
            if let Some(c) = cur.as_mut() { c.1.push('\n'); c.1.push_str(t); }
        }
        if let Some((k, v, d)) = cur.take() { if d { default = Some(variants.len()); } variants.push((k, parse_pattern(v.trim())?)); }
        return Some(Part::Select { selector, variants, default: default? });
    }
    if let Some(v) = s.strip_prefix('$') { return valid_id(v).then(|| Part::Var(v.to_string())); }
    if let Some(l) = s.strip_prefix('"').and_then(|x| x.strip_suffix('"')) { return Some(Part::Lit(l.replace("\\\"", "\""))); }
    if s.parse::<f64>().is_ok() { return Some(Part::Lit(s.to_string())); }
    valid_id(s.split('.').next()?).then(|| Part::Ref(s.to_string()))
}


impl Catalog {
    /// Every message and term id, sorted.
    pub fn ids(&self) -> impl Iterator<Item = &str> { self.messages.keys().map(|k| k.as_str()) }
    /// Ids of message `id`'s attributes.
    pub fn attributes(&self, id: &str) -> Vec<&str> {
        self.messages.get(id).map(|m| m.attrs.keys().map(|k| k.as_str()).collect()).unwrap_or_default()
    }
    /// The variables (`$name`) message `id` (or `id.attr`) uses, sorted, without duplicates.
    pub fn variables(&self, id: &str) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(p) = self.pattern_of(id) { vars(p, &mut out); }
        out.sort();
        out.dedup();
        out
    }
    /// The messages and terms message `id` refers to (`{ -brand }`, `{ other }`).
    pub fn references(&self, id: &str) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(p) = self.pattern_of(id) { refs(p, &mut out); }
        out.sort();
        out.dedup();
        out
    }
    /// The variant keys of every select in message `id`.
    pub fn variant_keys(&self, id: &str) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(p) = self.pattern_of(id) { keys(p, &mut out); }
        out
    }
    fn pattern_of(&self, id: &str) -> Option<&Pattern> {
        let (msg, attr) = match id.split_once('.') { Some((m, a)) => (m, Some(a)), None => (id, None) };
        let m = self.messages.get(msg)?;
        match attr { Some(a) => m.attrs.get(a), None => m.value.as_ref() }
    }
    /// Rewrites the visible text of every message (not terms, which hold names, and
    /// not variables or references) with `f`: how the Serbo-Croatian Cyrillic catalogue
    /// is made from the Latin one, letter for letter.
    pub fn map_text(&mut self, f: &dyn Fn(&str) -> String) {
        for (id, m) in self.messages.iter_mut() {
            if id.starts_with('-') { continue; }
            if let Some(p) = m.value.as_mut() { map_pattern(p, f); }
            for p in m.attrs.values_mut() { map_pattern(p, f); }
        }
    }
}

fn map_pattern(p: &mut Pattern, f: &dyn Fn(&str) -> String) {
    for part in p.0.iter_mut() {
        match part {
            Part::Text(t) => *t = f(t),
            Part::Select { variants, .. } => for (_, v) in variants.iter_mut() { map_pattern(v, f); },
            _ => {}
        }
    }
}
fn vars(p: &Pattern, out: &mut Vec<String>) {
    for part in &p.0 {
        match part {
            Part::Var(v) => out.push(v.clone()),
            Part::Select { selector, variants, .. } => { out.push(selector.clone()); for (_, v) in variants { vars(v, out); } }
            _ => {}
        }
    }
}
fn refs(p: &Pattern, out: &mut Vec<String>) {
    for part in &p.0 {
        match part {
            Part::Ref(r) => out.push(r.clone()),
            Part::Select { variants, .. } => for (_, v) in variants { refs(v, out); },
            _ => {}
        }
    }
}
fn keys(p: &Pattern, out: &mut Vec<String>) {
    for part in &p.0 {
        if let Part::Select { variants, .. } = part { for (k, v) in variants { out.push(k.clone()); keys(v, out); } }
    }
}

/// The program's strings: its language's catalogue over English.
#[derive(Clone, Debug)]
pub struct Strings {
    /// The BCP 47 tag of the language shown, such as `de`, `zh-Hant-TW` or `sh-Cyrl`.
    pub language: String,
    local: Catalog,
    english: Catalog,
}

impl Default for Strings {
    fn default() -> Self { Strings::new("en") }
}

#[inline(always)]
fn tag_byte_eq_ci(a: u8, b: u8) -> bool {
    let na = if a == b'_' { b'-' } else { a.to_ascii_lowercase() };
    let nb = if b == b'_' { b'-' } else { b.to_ascii_lowercase() };
    na == nb
}

/// True when a catalogue tagged `catalog` serves language `language`: the same tag, or
/// a less specific one (`pt` serves `pt-BR`; `zh-Hans` does not serve `zh-Hant-TW`).
#[inline]
pub fn serves(catalog: &str, language: &str) -> bool {
    let cb = catalog.as_bytes();
    let lb = language.as_bytes();
    if lb.len() < cb.len() {
        return false;
    }
    if lb.len() > cb.len() && lb[cb.len()] != b'-' && lb[cb.len()] != b'_' {
        return false;
    }
    cb.iter().zip(lb).all(|(&a, &b)| tag_byte_eq_ci(a, b))
}

impl Strings {
    /// Empty strings in `language`; fill them with [`Strings::add`].
    pub fn new(language: &str) -> Strings {
        Strings { language: language.into(), local: Catalog::default(), english: Catalog::default() }
    }
    /// Strings in `language` with the shared system catalogue (setup, languages, app
    /// descriptions) already added.
    pub fn system(language: &str) -> Strings {
        let mut s = Strings::new(language);
        s.add_set(crate::catalogs::SYSTEM);
        s
    }
    /// Adds one catalogue per language from a table of `(tag, ftl)`; only English and
    /// the person's language are kept.
    pub fn add_set(&mut self, set: &[(&str, &str)]) {
        for (tag, ftl) in set { self.add(tag, ftl); }
    }
    /// Adds a catalogue: `language` "en" fills the English fallback, a catalogue that
    /// serves the person's language fills the local one, any other is ignored. A
    /// Serbo-Croatian Latin catalogue also serves Serbo-Croatian Cyrillic, spelled
    /// letter for letter (`crate::translit`).
    pub fn add(&mut self, language: &str, ftl: &str) -> Vec<Problem> {
        if serves(language, "en") && serves("en", language) { return self.english.add_ftl(ftl); }
        if serves(language, &self.language) {
            return self.local.add_ftl(ftl);
        }
        if serves(language, "sh-Latn") && serves("sh-Cyrl", &self.language) {
            let mut c = Catalog::default();
            let p = c.add_ftl(ftl);
            c.map_text(&crate::translit::latin_to_cyrillic);
            for (k, v) in c.messages { self.local.messages.insert(k, v); }
            return p;
        }
        Vec::new()
    }
    /// Message `id` (or `id.attribute`), formatted with `args`.
    pub fn format(&self, id: &str, args: &[(&str, Arg)]) -> String {
        let mut out = String::new();
        if !self.write(&mut out, id, args, 0) { out.clear(); out.push_str(id); }
        out
    }
    pub fn get(&self, id: &str) -> String { self.format(id, &[]) }
    /// True when `id` exists in the person's language (not only in English).
    pub fn has_local(&self, id: &str) -> bool {
        let msg = id.split_once('.').map_or(id, |(m, _)| m);
        self.local.messages.contains_key(msg)
    }
    /// The writing direction of the language shown.
    pub fn direction(&self) -> crate::Direction {
        crate::more(&self.language).or_else(|| crate::language(&self.language)).map_or(crate::Direction::Ltr, |l| l.direction)
    }

    #[inline]
    fn find(&self, id: &str) -> Option<(&Pattern, &Catalog)> {
        let (msg, attr) = match id.split_once('.') { Some((m, a)) => (m, Some(a)), None => (id, None) };
        if !self.local.messages.is_empty() {
            if let Some(m) = self.local.messages.get(msg) {
                let p = match attr { Some(a) => m.attrs.get(a), None => m.value.as_ref() };
                if let Some(p) = p { return Some((p, &self.local)); }
            }
        }
        if let Some(m) = self.english.messages.get(msg) {
            let p = match attr { Some(a) => m.attrs.get(a), None => m.value.as_ref() };
            if let Some(p) = p { return Some((p, &self.english)); }
        }
        None
    }

    fn write(&self, out: &mut String, id: &str, args: &[(&str, Arg)], depth: u8) -> bool {
        // References nest at most 8 deep, and one message formats to at most
        // MAX_FORMATTED bytes: a catalogue whose messages reference each other several
        // times over (`a = {b}{b}{b}`, `b = {c}{c}{c}` ...) cannot multiply its text.
        if depth > 8 || out.len() > MAX_FORMATTED { return false; }
        let Some((p, _)) = self.find(id) else { return false };
        self.pattern(out, p, args, depth);
        true
    }

    fn pattern(&self, out: &mut String, p: &Pattern, args: &[(&str, Arg)], depth: u8) {
        for part in &p.0 {
            if out.len() > MAX_FORMATTED { return; }
            match part {
                Part::Text(t) | Part::Lit(t) => out.push_str(t),
                Part::Var(v) => match args.iter().find(|(k, _)| k == v) {
                    Some((_, Arg::Str(s))) => out.push_str(s),
                    Some((_, Arg::Num(n))) => number(out, *n),
                    None => { out.push('{'); out.push('$'); out.push_str(v); out.push('}'); }
                },
                Part::Ref(r) => { if !self.write(out, r, args, depth + 1) { out.push_str(r); } }
                Part::Select { selector, variants, default } => {
                    let chosen = match args.iter().find(|(k, _)| k == selector) {
                        Some((_, Arg::Num(n))) => {
                            let mut buf = [0u8; 24];
                            let mut exact_owned = String::new();
                            let exact: &str = if is_exact_int(*n) {
                                fmt_i64_stack(*n as i64, &mut buf)
                            } else {
                                number(&mut exact_owned, *n);
                                exact_owned.as_str()
                            };
                            let cat = crate::plural::plural(&self.language, *n);
                            variants.iter().position(|(k, _)| k == exact).or_else(|| variants.iter().position(|(k, _)| k == cat))
                        }
                        Some((_, Arg::Str(s))) => variants.iter().position(|(k, _)| k == s),
                        None => None,
                    };
                    let (_, pat) = &variants[chosen.unwrap_or(*default)];
                    self.pattern(out, pat, args, depth + 1);
                }
            }
        }
    }
}


/// The most text one message formats to (64 KiB): far above any real string.
pub const MAX_FORMATTED: usize = 64 << 10;

#[inline(always)]
fn is_exact_int(n: f64) -> bool {
    (n - libm::trunc(n)) == 0.0 && n.abs() < 1e15
}

#[inline]
fn fmt_i64_stack(v: i64, buf: &mut [u8; 24]) -> &str {
    let mut pos = buf.len();
    let mut u = v.unsigned_abs();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (u % 10) as u8;
        u /= 10;
        if u == 0 {
            break;
        }
    }
    if v < 0 {
        pos -= 1;
        buf[pos] = b'-';
    }
    core::str::from_utf8(&buf[pos..]).unwrap_or("")
}

#[inline]
fn number(out: &mut String, n: f64) {
    if is_exact_int(n) {
        let mut buf = [0u8; 24];
        out.push_str(fmt_i64_stack(n as i64, &mut buf));
    } else {
        let _ = write!(out, "{}", n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_paths_match_fluent_edge_cases() {
        assert!(serves("pt", "pt-BR"));
        assert!(serves("zh_Hans", "zh-Hans-CN"));
        assert!(!serves("zh-Hans", "zh-Hant-TW"));
        assert!(serves("en_US", "en-us"));
        assert!(!serves("de", "de2"));

        let ftl = "-brand = SexOS\r\n\r\nmsg = Hi { $who }\r\n    .tip = Open { -brand }\r\n\r\nfiles = { $n ->\r\n    [0] none\r\n    [one] one\r\n   *[other] { $n } files\r\n}\r\n";
        let mut s = Strings::new("en");
        assert!(s.add("en", ftl).is_empty());
        assert_eq!(s.format("msg", &[("who", "Ada".into())]), "Hi Ada");
        assert_eq!(s.get("msg.tip"), "Open SexOS");
        assert_eq!(s.format("files", &[("n", 0usize.into())]), "none");
        assert_eq!(s.format("files", &[("n", 1i64.into())]), "one");
        assert_eq!(s.format("files", &[("n", (-0.0f64).into())]), "none");
        assert_eq!(s.format("files", &[("n", 1.5f64.into())]), "1.5 files");
        assert_eq!(s.format("files", &[("n", (-3i64).into())]), "-3 files");
        // Fuzz prefix panic-freedom sanity.
        for (idx, _) in ftl.char_indices() {
            let mut c = Catalog::default();
            let _ = c.add_ftl(&ftl[..idx]);
        }
    }
}
