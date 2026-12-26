// SPDX-License-Identifier: GPL-3.0-only
//! Syntax colouring without tree-sitter: small hand-written lexers, one line at a time,
//! carrying only what crosses lines (a block comment, a multi-line string, a fenced code
//! block). Colouring a line needs the state at its start, which [`Highlighter`] keeps per
//! line so a long file is lexed once and an edit relexes from its line on.

use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Plain, Keyword, Type, String, Number, Comment, Punct, Macro, Heading, Emphasis, Code, Link, Key }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang { Plain, Rust, C, Js, Markdown, Toml }

impl Lang {
    /// From a file name's extension.
    pub fn from_name(name: &[u8]) -> Lang {
        let Some(dot) = name.iter().rposition(|&b| b == b'.') else { return Lang::Plain; };
        let ext = &name[dot + 1..];
        if ext.eq_ignore_ascii_case(b"rs") {
            Lang::Rust
        } else if ext.eq_ignore_ascii_case(b"c")
            || ext.eq_ignore_ascii_case(b"h")
            || ext.eq_ignore_ascii_case(b"cc")
            || ext.eq_ignore_ascii_case(b"cpp")
            || ext.eq_ignore_ascii_case(b"hpp")
            || ext.eq_ignore_ascii_case(b"cxx")
        {
            Lang::C
        } else if ext.eq_ignore_ascii_case(b"js")
            || ext.eq_ignore_ascii_case(b"mjs")
            || ext.eq_ignore_ascii_case(b"ts")
            || ext.eq_ignore_ascii_case(b"jsx")
            || ext.eq_ignore_ascii_case(b"tsx")
            || ext.eq_ignore_ascii_case(b"json")
        {
            Lang::Js
        } else if ext.eq_ignore_ascii_case(b"md") || ext.eq_ignore_ascii_case(b"markdown") {
            Lang::Markdown
        } else if ext.eq_ignore_ascii_case(b"toml") {
            Lang::Toml
        } else {
            Lang::Plain
        }
    }
    pub fn name(self) -> &'static str {
        match self { Lang::Plain => "Text", Lang::Rust => "Rust", Lang::C => "C", Lang::Js => "JavaScript", Lang::Markdown => "Markdown", Lang::Toml => "TOML" }
    }
}

/// What carries from one line to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State { block_comment: u8, string: Option<u8>, fence: bool }

/// A coloured run: `start..end` bytes of the line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span { pub start: usize, pub end: usize, pub kind: Kind }

const IS_IDENT: [bool; 256] = {
    let mut t = [false; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        t[i] = b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
        i += 1;
    }
    t
};

const IS_PUNCT: [bool; 256] = {
    let mut t = [false; 256];
    let p = b"{}()[];,.:=<>+-*/&|!?%^~";
    let mut i = 0;
    while i < p.len() {
        t[p[i] as usize] = true;
        i += 1;
    }
    t
};

#[inline]
fn ident(b: u8) -> bool { IS_IDENT[b as usize] }

#[inline]
fn classify_rust(word: &[u8]) -> Kind {
    match word {
        b"as" | b"async" | b"await" | b"break" | b"const" | b"continue" | b"crate" | b"dyn"
        | b"else" | b"enum" | b"extern" | b"false" | b"fn" | b"for" | b"if" | b"impl" | b"in"
        | b"let" | b"loop" | b"match" | b"mod" | b"move" | b"mut" | b"pub" | b"ref" | b"return"
        | b"self" | b"Self" | b"static" | b"struct" | b"super" | b"trait" | b"true" | b"type"
        | b"unsafe" | b"use" | b"where" | b"while" | b"yield" => Kind::Keyword,
        b"u8" | b"u16" | b"u32" | b"u64" | b"u128" | b"usize" | b"i8" | b"i16" | b"i32" | b"i64"
        | b"i128" | b"isize" | b"f32" | b"f64" | b"bool" | b"char" | b"str" | b"String" | b"Vec"
        | b"Option" | b"Result" | b"Box" | b"Some" | b"None" | b"Ok" | b"Err" => Kind::Type,
        _ => if word[0].is_ascii_uppercase() { Kind::Type } else { Kind::Plain },
    }
}

#[inline]
fn classify_c(word: &[u8]) -> Kind {
    match word {
        b"auto" | b"break" | b"case" | b"class" | b"const" | b"continue" | b"default" | b"delete"
        | b"do" | b"else" | b"enum" | b"extern" | b"for" | b"goto" | b"if" | b"inline"
        | b"namespace" | b"new" | b"nullptr" | b"private" | b"protected" | b"public" | b"register"
        | b"return" | b"sizeof" | b"static" | b"struct" | b"switch" | b"template" | b"this"
        | b"typedef" | b"union" | b"using" | b"virtual" | b"volatile" | b"while" | b"true"
        | b"false" | b"NULL" => Kind::Keyword,
        b"void" | b"char" | b"short" | b"int" | b"long" | b"float" | b"double" | b"signed"
        | b"unsigned" | b"bool" | b"size_t" | b"uint8_t" | b"uint16_t" | b"uint32_t" | b"uint64_t"
        | b"int8_t" | b"int16_t" | b"int32_t" | b"int64_t" | b"FILE" => Kind::Type,
        _ => Kind::Plain,
    }
}

#[inline]
fn classify_js(word: &[u8]) -> Kind {
    match word {
        b"async" | b"await" | b"break" | b"case" | b"catch" | b"class" | b"const" | b"continue"
        | b"debugger" | b"default" | b"delete" | b"do" | b"else" | b"export" | b"extends"
        | b"false" | b"finally" | b"for" | b"function" | b"if" | b"import" | b"in" | b"instanceof"
        | b"let" | b"new" | b"null" | b"of" | b"return" | b"static" | b"super" | b"switch"
        | b"this" | b"throw" | b"true" | b"try" | b"typeof" | b"undefined" | b"var" | b"void"
        | b"while" | b"with" | b"yield" => Kind::Keyword,
        b"Array" | b"Object" | b"String" | b"Number" | b"Boolean" | b"Promise" | b"Map" | b"Set"
        | b"Math" | b"JSON" | b"console" | b"window" | b"document" => Kind::Type,
        _ => Kind::Plain,
    }
}

/// Colours one line given the state at its start; returns the spans and the state at its end.
pub fn line(lang: Lang, text: &[u8], state: State) -> (Vec<Span>, State) {
    match lang {
        Lang::Plain => (Vec::new(), state),
        Lang::Markdown => markdown::<true>(text, state),
        Lang::Toml => toml::<true>(text, state),
        Lang::Rust => code::<true, true>(text, state, classify_rust),
        Lang::C => code::<true, false>(text, state, classify_c),
        Lang::Js => code::<true, false>(text, state, classify_js),
    }
}

/// Advances only the cross-line lexer state for one line, allocating nothing.
fn line_state(lang: Lang, text: &[u8], state: State) -> State {
    match lang {
        Lang::Plain => state,
        Lang::Markdown => markdown::<false>(text, state).1,
        Lang::Toml => toml::<false>(text, state).1,
        Lang::Rust => code::<false, true>(text, state, classify_rust).1,
        Lang::C => code::<false, false>(text, state, classify_c).1,
        Lang::Js => code::<false, false>(text, state, classify_js).1,
    }
}

#[inline]
fn code<const EMIT: bool, const RUST: bool>(
    t: &[u8],
    mut st: State,
    classify: fn(&[u8]) -> Kind,
) -> (Vec<Span>, State) {
    if t.is_empty() { return (Vec::new(), st); }
    let mut out = if EMIT { Vec::with_capacity((t.len() >> 2).clamp(4, 32)) } else { Vec::new() };
    let mut i = 0;
    let len = t.len();
    let push = |out: &mut Vec<Span>, start: usize, end: usize, kind: Kind| {
        if EMIT && end > start { out.push(Span { start, end, kind }); }
    };
    // Continuing a block comment or a string from the line before.
    if st.block_comment > 0 {
        while i < len && st.block_comment > 0 {
            if t[i] == b'*' && t.get(i + 1) == Some(&b'/') { st.block_comment -= 1; i += 2; }
            else if RUST && t[i] == b'/' && t.get(i + 1) == Some(&b'*') { st.block_comment += 1; i += 2; }
            else { i += 1; }
        }
        push(&mut out, 0, i, Kind::Comment);
    } else if let Some(q) = st.string {
        let (end, closed) = scan_string(t, 0, q);
        i = end;
        if closed { st.string = None; }
        push(&mut out, 0, i, Kind::String);
    }
    while i < len {
        let b = t[i];
        if b == b' ' || b == b'\t' {
            i += 1;
            continue;
        }
        let start = i;
        if b == b'/' {
            let next = t.get(i + 1).copied();
            if next == Some(b'/') {
                push(&mut out, i, len, Kind::Comment);
                i = len;
            } else if next == Some(b'*') {
                st.block_comment = 1;
                i += 2;
                while i < len && st.block_comment > 0 {
                    if t[i] == b'*' && t.get(i + 1) == Some(&b'/') { st.block_comment -= 1; i += 2; }
                    else if RUST && t[i] == b'/' && t.get(i + 1) == Some(&b'*') { st.block_comment += 1; i += 2; }
                    else { i += 1; }
                }
                push(&mut out, start, i, Kind::Comment);
            } else {
                push(&mut out, i, i + 1, Kind::Punct);
                i += 1;
            }
        } else if b == b'"' || (!RUST && (b == b'`' || b == b'\'')) {
            let (end, closed) = scan_string(t, i + 1, b);
            i = end;
            // JS template literals and Rust strings may span lines; C and JS quotes do not.
            if !closed && (b == b'`' || (RUST && b == b'"')) { st.string = Some(b); }
            push(&mut out, start, i, Kind::String);
        } else if RUST && b == b'\'' {
            // A char literal ('a', '\n') or a lifetime ('a): only the former closes.
            let close = if t.get(i + 1) == Some(&b'\\') {
                t[i + 2..].iter().position(|c| *c == b'\'').map(|p| i + 3 + p)
            } else if t.get(i + 2) == Some(&b'\'') {
                Some(i + 3)
            } else {
                None
            };
            match close {
                Some(end) => { i = end; push(&mut out, start, i, Kind::String); }
                None => { i += 1; while i < len && ident(t[i]) { i += 1; } push(&mut out, start, i, Kind::Type); }
            }
        } else if b.is_ascii_digit() {
            i += 1;
            while i < len && (t[i].is_ascii_alphanumeric() || t[i] == b'_' || (t[i] == b'.' && t.get(i + 1).is_some_and(u8::is_ascii_digit))) { i += 1; }
            push(&mut out, start, i, Kind::Number);
        } else if b == b'#' && !RUST && t[..i].iter().all(|c| *c == b' ' || *c == b'\t') {
            push(&mut out, i, len, Kind::Macro); i = len;
        } else if RUST && b == b'#' && t.get(i + 1).is_some_and(|c| *c == b'[' || *c == b'!') {
            let end = t[i..].iter().position(|c| *c == b']').map_or(len, |p| i + p + 1);
            push(&mut out, i, end, Kind::Macro); i = end;
        } else if ident(b) {
            i += 1;
            while i < len && ident(t[i]) { i += 1; }
            if RUST && t.get(i) == Some(&b'!') {
                i += 1;
                push(&mut out, start, i, Kind::Macro);
            } else if EMIT {
                let kind = classify(&t[start..i]);
                if kind != Kind::Plain { push(&mut out, start, i, kind); }
            }
        } else if IS_PUNCT[b as usize] {
            push(&mut out, i, i + 1, Kind::Punct); i += 1;
        } else {
            i += 1;
        }
    }
    (out, st)
}

/// From `i` (just after an opening quote) to just after the closing one; `false` if the
/// line ended first. Backslash escapes the next byte.
#[inline]
fn scan_string(t: &[u8], mut i: usize, q: u8) -> (usize, bool) {
    let len = t.len();
    while i < len {
        let b = t[i];
        if b == b'\\' { i += 2; continue; }
        if b == q { return (i + 1, true); }
        i += 1;
    }
    (len, false)
}

fn markdown<const EMIT: bool>(t: &[u8], mut st: State) -> (Vec<Span>, State) {
    let trimmed = t.trim_ascii_start();
    if trimmed.starts_with(b"```") || trimmed.starts_with(b"~~~") {
        st.fence = !st.fence;
        let out = if EMIT { alloc::vec![Span { start: 0, end: t.len(), kind: Kind::Code }] } else { Vec::new() };
        return (out, st);
    }
    if !EMIT { return (Vec::new(), st); }
    let mut out = Vec::new();
    if st.fence { if !t.is_empty() { out.push(Span { start: 0, end: t.len(), kind: Kind::Code }); } return (out, st); }
    if trimmed.starts_with(b"#") { out.push(Span { start: 0, end: t.len(), kind: Kind::Heading }); return (out, st); }
    if trimmed.starts_with(b">") { out.push(Span { start: 0, end: t.len(), kind: Kind::Comment }); return (out, st); }
    let lead = t.len() - trimmed.len();
    if trimmed.starts_with(b"- ") || trimmed.starts_with(b"* ") || trimmed.starts_with(b"+ ") { out.push(Span { start: lead, end: lead + 1, kind: Kind::Punct }); }
    let mut i = 0;
    while i < t.len() {
        match t[i] {
            b'`' => { let end = t[i + 1..].iter().position(|c| *c == b'`').map_or(t.len(), |p| i + p + 2); out.push(Span { start: i, end, kind: Kind::Code }); i = end; }
            b'*' | b'_' if t.get(i + 1).is_some_and(|c| !c.is_ascii_whitespace()) && (i == 0 || !ident(t[i - 1])) => {
                let m = t[i];
                let double = t.get(i + 1) == Some(&m);
                let from = i + 1 + double as usize;
                let close = t[from..].iter().position(|c| *c == m).map(|p| from + p + 1 + double as usize);
                match close { Some(end) if end <= t.len() => { out.push(Span { start: i, end, kind: Kind::Emphasis }); i = end; } _ => i += 1 }
            }
            b'[' => {
                // [text](url)
                if let Some(close) = t[i..].iter().position(|c| *c == b']') {
                    let c = i + close;
                    if t.get(c + 1) == Some(&b'(') {
                        let end = t[c..].iter().position(|x| *x == b')').map_or(t.len(), |p| c + p + 1);
                        out.push(Span { start: i, end, kind: Kind::Link });
                        i = end;
                        continue;
                    }
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    (out, st)
}

fn toml<const EMIT: bool>(t: &[u8], mut st: State) -> (Vec<Span>, State) {
    let mut out = Vec::new();
    let mut i = 0;
    if let Some(q) = st.string {
        let close = t.windows(3).position(|w| w == [q; 3]).map(|p| p + 3);
        let end = close.unwrap_or(t.len());
        if EMIT { out.push(Span { start: 0, end, kind: Kind::String }); }
        if close.is_some() { st.string = None; }
        i = end;
    }
    let trimmed_at = t.len() - t.trim_ascii_start().len();
    if i == 0 && t[trimmed_at..].starts_with(b"[") {
        if EMIT { out.push(Span { start: trimmed_at, end: t.len(), kind: Kind::Heading }); }
        return (out, st);
    }
    // A key up to `=`.
    if i == 0 {
        if let Some(eq) = t.iter().position(|b| *b == b'=') {
            if !t[..eq].contains(&b'#') && !t[..eq].contains(&b'"') {
                let key_end = t[..eq].trim_ascii_end().len();
                if EMIT && key_end > trimmed_at { out.push(Span { start: trimmed_at, end: key_end, kind: Kind::Key }); }
                i = eq + 1;
            }
        }
    }
    while i < t.len() {
        let b = t[i];
        let start = i;
        if b == b'#' {
            if EMIT { out.push(Span { start: i, end: t.len(), kind: Kind::Comment }); }
            break;
        }
        if b == b'"' || b == b'\'' {
            if t[i..].starts_with(&[b; 3]) {
                let close = t[i + 3..].windows(3).position(|w| w == [b; 3]).map(|p| i + 3 + p + 3);
                i = close.unwrap_or(t.len());
                if close.is_none() { st.string = Some(b); }
            } else { i = scan_string(t, i + 1, b).0; }
            if EMIT { out.push(Span { start, end: i, kind: Kind::String }); }
        } else if b.is_ascii_digit() || (b == b'-' && t.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            i += 1;
            while i < t.len() && (t[i].is_ascii_alphanumeric() || b"._-:+".contains(&t[i])) { i += 1; }
            if EMIT { out.push(Span { start, end: i, kind: Kind::Number }); }
        } else if ident(b) {
            i += 1;
            while i < t.len() && ident(t[i]) { i += 1; }
            if EMIT && matches!(&t[start..i], b"true" | b"false") { out.push(Span { start, end: i, kind: Kind::Keyword }); }
        } else { i += 1; }
    }
    (out, st)
}

/// SWAR 8-byte scan for `b'\n'` starting at `from`.
#[inline]
fn find_nl(hay: &[u8], from: usize) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const NL: u64 = (b'\n' as u64) * LO;
    let mut i = from;
    let len = hay.len();
    while i + 8 <= len {
        let w = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let x = w ^ NL;
        let m = x.wrapping_sub(LO) & !x & HI;
        if m != 0 {
            return Some(i + (m.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < len {
        if hay[i] == b'\n' { return Some(i); }
        i += 1;
    }
    None
}

struct LineScanner<'a> {
    text: &'a [u8],
    pos: usize,
    done: bool,
}

impl<'a> LineScanner<'a> {
    #[inline]
    fn new(text: &'a [u8]) -> Self { Self { text, pos: 0, done: false } }

    #[inline]
    fn next_line(&mut self) -> Option<&'a [u8]> {
        if self.done { return None; }
        match find_nl(self.text, self.pos) {
            Some(nl) => {
                let line = &self.text[self.pos..nl];
                self.pos = nl + 1;
                Some(line)
            }
            None => {
                let line = &self.text[self.pos..];
                self.pos = self.text.len();
                self.done = true;
                Some(line)
            }
        }
    }

    #[inline]
    fn skip_lines(&mut self, n: usize) -> usize {
        let mut skipped = 0;
        while skipped < n && !self.done {
            match find_nl(self.text, self.pos) {
                Some(nl) => { self.pos = nl + 1; skipped += 1; }
                None => { self.pos = self.text.len(); self.done = true; skipped += 1; }
            }
        }
        skipped
    }
}

/// Keeps each line's starting state, so colouring line N needs no lexing above it twice.
pub struct Highlighter {
    pub lang: Lang,
    /// `starts[n]` is the state at the start of line `n`, for the lines known so far.
    starts: Vec<State>,
}

impl Highlighter {
    pub fn new(lang: Lang) -> Self { Highlighter { lang, starts: alloc::vec![State::default()] } }
    /// The text changed at line `from` or below: forget what follows it.
    pub fn invalidate(&mut self, from: usize) { self.starts.truncate(from.saturating_add(1)); }
    /// Spans for lines `first..first + count` of `text`, one list per line.
    pub fn visible(&mut self, text: &[u8], first: usize, count: usize) -> Vec<Vec<Span>> {
        if count == 0 { return Vec::new(); }
        let mut scanner = LineScanner::new(text);
        if self.lang == Lang::Plain {
            if scanner.skip_lines(first) < first { return Vec::new(); }
            let avail = scanner.skip_lines(count);
            return alloc::vec![Vec::new(); avail];
        }
        let known = self.starts.len() - 1;
        if first <= known {
            if scanner.skip_lines(first) < first { return Vec::new(); }
        } else {
            if scanner.skip_lines(known) < known { return Vec::new(); }
            for k in known..first {
                let Some(l) = scanner.next_line() else { return Vec::new(); };
                let next = line_state(self.lang, l, self.starts[k]);
                self.starts.push(next);
            }
        }
        let mut st = self.starts[first];
        let max_remaining_lines = text.len().saturating_sub(scanner.pos).saturating_add(1);
        let mut out = Vec::with_capacity(count.min(max_remaining_lines));
        for offset in 0..count {
            let Some(l) = scanner.next_line() else { break; };
            let k = first + offset;
            if self.starts.len() == k { self.starts.push(st); }
            let (spans, next) = line(self.lang, l, st);
            out.push(spans);
            st = next;
        }
        if !scanner.done && self.starts.len() == first + out.len() {
            self.starts.push(st);
        }
        out
    }
}
