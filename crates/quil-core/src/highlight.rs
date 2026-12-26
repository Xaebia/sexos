// SPDX-License-Identifier: GPL-3.0-only
//! Syntax colouring until tree-sitter arrives (slice O4): a small lexer per language
//! family that marks keywords, types, strings, numbers and comments line by line. A line
//! can start inside a block comment or Rust raw string; the caller carries that state.

use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Plain, Keyword, Type, String, Number, Comment, Punct, Function }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang { Plain, Rust, C, Js, Python, Shell, Toml, Markdown, Go, Zig }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum State { #[default] Normal, BlockComment, RustRawString(u8) }

impl Lang {
    pub fn from_path(path: &[u8]) -> Lang {
        let ext = path.rsplit(|b| *b == b'.').next().unwrap_or(b"");
        match ext {
            b"rs" => Lang::Rust, b"c" | b"h" | b"cc" | b"cpp" | b"hpp" | b"cxx" => Lang::C,
            b"js" | b"mjs" | b"ts" | b"tsx" | b"jsx" | b"json" => Lang::Js, b"py" => Lang::Python,
            b"sh" | b"bash" => Lang::Shell, b"toml" | b"ini" | b"cfg" => Lang::Toml, b"md" | b"markdown" => Lang::Markdown,
            b"go" => Lang::Go, b"zig" => Lang::Zig, _ => Lang::Plain,
        }
    }
    pub fn name(self) -> &'static str {
        match self { Lang::Plain => "Plain Text", Lang::Rust => "Rust", Lang::C => "C/C++", Lang::Js => "JavaScript", Lang::Python => "Python",
            Lang::Shell => "Shell", Lang::Toml => "TOML", Lang::Markdown => "Markdown", Lang::Go => "Go", Lang::Zig => "Zig" }
    }
    /// What Toggle Line Comment puts in front of a line.
    pub fn comment(self) -> &'static [u8] {
        match self { Lang::Python | Lang::Shell | Lang::Toml => b"#", Lang::Markdown | Lang::Plain => b"#", _ => b"//" }
    }
    fn is_keyword(self, word: &[u8]) -> bool {
        let len = word.len();
        if !(2..=11).contains(&len) {
            return false;
        }
        let b0 = word[0];
        match self {
            Lang::Rust => match (len, b0) {
                (2, b'a') => word == b"as",
                (2, b'f') => word == b"fn",
                (2, b'i') => matches!(word, b"if" | b"in"),
                (3, b'd') => word == b"dyn",
                (3, b'f') => word == b"for",
                (3, b'l') => word == b"let",
                (3, b'm') => matches!(word, b"mod" | b"mut"),
                (3, b'p') => word == b"pub",
                (3, b'r') => word == b"ref",
                (3, b'u') => word == b"use",
                (4, b'e') => matches!(word, b"else" | b"enum"),
                (4, b'i') => word == b"impl",
                (4, b'l') => word == b"loop",
                (4, b'm') => word == b"move",
                (4, b's') => word == b"self",
                (4, b'S') => word == b"Self",
                (4, b't') => matches!(word, b"true" | b"type"),
                (5, b'a') => matches!(word, b"async" | b"await"),
                (5, b'b') => word == b"break",
                (5, b'c') => matches!(word, b"const" | b"crate"),
                (5, b'f') => word == b"false",
                (5, b'm') => word == b"match",
                (5, b's') => word == b"super",
                (5, b't') => word == b"trait",
                (5, b'w') => matches!(word, b"where" | b"while"),
                (5, b'y') => word == b"yield",
                (6, b'e') => word == b"extern",
                (6, b'r') => word == b"return",
                (6, b's') => matches!(word, b"static" | b"struct"),
                (6, b'u') => word == b"unsafe",
                (8, b'c') => word == b"continue",
                _ => false,
            },
            Lang::C => match (len, b0) {
                (2, b'd') => word == b"do",
                (2, b'i') => word == b"if",
                (3, b'f') => word == b"for",
                (3, b'i') => word == b"int",
                (3, b'n') => word == b"new",
                (3, b'#') => word == b"#if",
                (4, b'a') => word == b"auto",
                (4, b'c') => matches!(word, b"case" | b"char"),
                (4, b'e') => matches!(word, b"else" | b"enum"),
                (4, b'g') => word == b"goto",
                (4, b'l') => word == b"long",
                (4, b'v') => word == b"void",
                (5, b'b') => word == b"break",
                (5, b'c') => matches!(word, b"class" | b"const"),
                (5, b'f') => word == b"float",
                (5, b's') => word == b"short",
                (5, b'u') => word == b"union",
                (5, b'w') => word == b"while",
                (6, b'd') => word == b"double",
                (6, b'e') => word == b"extern",
                (6, b'i') => word == b"inline",
                (6, b'p') => word == b"public",
                (6, b'r') => word == b"return",
                (6, b's') => matches!(word, b"signed" | b"sizeof" | b"static" | b"struct" | b"switch"),
                (6, b'#') => matches!(word, b"#endif" | b"#ifdef"),
                (7, b'd') => word == b"default",
                (7, b'n') => word == b"nullptr",
                (7, b'p') => word == b"private",
                (7, b't') => word == b"typedef",
                (7, b'#') => matches!(word, b"#define" | b"#ifndef"),
                (8, b'c') => word == b"continue",
                (8, b't') => word == b"template",
                (8, b'u') => word == b"unsigned",
                (8, b'v') => word == b"volatile",
                (8, b'#') => word == b"#include",
                (9, b'n') => word == b"namespace",
                _ => false,
            },
            Lang::Js => match (len, b0) {
                (2, b'd') => word == b"do",
                (2, b'i') => matches!(word, b"if" | b"in"),
                (2, b'o') => word == b"of",
                (3, b'f') => word == b"for",
                (3, b'l') => word == b"let",
                (3, b'n') => word == b"new",
                (3, b't') => word == b"try",
                (3, b'v') => word == b"var",
                (4, b'c') => word == b"case",
                (4, b'e') => word == b"else",
                (4, b'n') => word == b"null",
                (4, b't') => matches!(word, b"this" | b"true" | b"type"),
                (4, b'v') => word == b"void",
                (5, b'a') => matches!(word, b"async" | b"await"),
                (5, b'b') => word == b"break",
                (5, b'c') => matches!(word, b"catch" | b"class" | b"const"),
                (5, b'f') => word == b"false",
                (5, b's') => word == b"super",
                (5, b't') => word == b"throw",
                (5, b'w') => word == b"while",
                (5, b'y') => word == b"yield",
                (6, b'd') => word == b"delete",
                (6, b'e') => word == b"export",
                (6, b'i') => word == b"import",
                (6, b'r') => word == b"return",
                (6, b's') => matches!(word, b"static" | b"switch"),
                (6, b't') => word == b"typeof",
                (7, b'd') => word == b"default",
                (7, b'e') => word == b"extends",
                (7, b'f') => word == b"finally",
                (8, b'c') => word == b"continue",
                (8, b'f') => word == b"function",
                (9, b'i') => word == b"interface",
                (9, b'u') => word == b"undefined",
                (10, b'i') => word == b"instanceof",
                _ => false,
            },
            Lang::Python => match (len, b0) {
                (2, b'a') => word == b"as",
                (2, b'i') => matches!(word, b"if" | b"in" | b"is"),
                (2, b'o') => word == b"or",
                (3, b'a') => word == b"and",
                (3, b'd') => matches!(word, b"def" | b"del"),
                (3, b'f') => word == b"for",
                (3, b'n') => word == b"not",
                (3, b't') => word == b"try",
                (4, b'e') => matches!(word, b"elif" | b"else"),
                (4, b'f') => word == b"from",
                (4, b'N') => word == b"None",
                (4, b'p') => word == b"pass",
                (4, b'T') => word == b"True",
                (4, b'w') => word == b"with",
                (5, b'a') => matches!(word, b"async" | b"await"),
                (5, b'b') => word == b"break",
                (5, b'c') => word == b"class",
                (5, b'F') => word == b"False",
                (5, b'r') => word == b"raise",
                (5, b'w') => word == b"while",
                (5, b'y') => word == b"yield",
                (6, b'a') => word == b"assert",
                (6, b'e') => word == b"except",
                (6, b'g') => word == b"global",
                (6, b'i') => word == b"import",
                (6, b'l') => word == b"lambda",
                (6, b'r') => word == b"return",
                (7, b'f') => word == b"finally",
                (8, b'c') => word == b"continue",
                (8, b'n') => word == b"nonlocal",
                _ => false,
            },
            Lang::Shell => match (len, b0) {
                (2, b'd') => word == b"do",
                (2, b'f') => word == b"fi",
                (2, b'i') => matches!(word, b"if" | b"in"),
                (3, b'f') => word == b"for",
                (4, b'c') => word == b"case",
                (4, b'd') => word == b"done",
                (4, b'e') => matches!(word, b"elif" | b"else" | b"esac"),
                (4, b't') => word == b"then",
                (5, b'l') => word == b"local",
                (5, b'u') => word == b"until",
                (5, b'w') => word == b"while",
                (6, b'e') => word == b"export",
                (6, b'r') => word == b"return",
                (8, b'f') => word == b"function",
                _ => false,
            },
            Lang::Go => match (len, b0) {
                (2, b'g') => word == b"go",
                (2, b'i') => word == b"if",
                (3, b'f') => word == b"for",
                (3, b'm') => word == b"map",
                (3, b'n') => word == b"nil",
                (3, b'v') => word == b"var",
                (4, b'c') => matches!(word, b"case" | b"chan"),
                (4, b'e') => word == b"else",
                (4, b'f') => word == b"func",
                (4, b'g') => word == b"goto",
                (4, b't') => matches!(word, b"true" | b"type"),
                (5, b'b') => word == b"break",
                (5, b'c') => word == b"const",
                (5, b'd') => word == b"defer",
                (5, b'f') => word == b"false",
                (5, b'r') => word == b"range",
                (6, b'i') => word == b"import",
                (6, b'r') => word == b"return",
                (6, b's') => matches!(word, b"select" | b"struct" | b"switch"),
                (7, b'd') => word == b"default",
                (7, b'p') => word == b"package",
                (8, b'c') => word == b"continue",
                (9, b'i') => word == b"interface",
                (11, b'f') => word == b"fallthrough",
                _ => false,
            },
            Lang::Zig => match (len, b0) {
                (2, b'f') => word == b"fn",
                (2, b'i') => word == b"if",
                (3, b'f') => word == b"for",
                (3, b'p') => word == b"pub",
                (3, b't') => word == b"try",
                (3, b'v') => word == b"var",
                (4, b'e') => matches!(word, b"else" | b"enum"),
                (4, b'n') => word == b"null",
                (4, b't') => word == b"true",
                (5, b'c') => matches!(word, b"catch" | b"const"),
                (5, b'd') => word == b"defer",
                (5, b'f') => word == b"false",
                (5, b'u') => word == b"union",
                (5, b'w') => word == b"while",
                (6, b'r') => word == b"return",
                (6, b's') => matches!(word, b"struct" | b"switch"),
                (8, b'c') => word == b"comptime",
                (8, b'e') => word == b"errdefer",
                (9, b'u') => word == b"undefined",
                _ => false,
            },
            Lang::Toml => match (len, b0) {
                (4, b't') => word == b"true",
                (5, b'f') => word == b"false",
                _ => false,
            },
            Lang::Plain | Lang::Markdown => false,
        }
    }
    fn block_comments(self) -> bool { matches!(self, Lang::Rust | Lang::C | Lang::Js | Lang::Go) }
}

/// Return the first content byte and the number of delimiter hashes.
fn rust_raw_string_start(text: &[u8], start: usize) -> Option<(usize, u8)> {
    let mut at = start;
    if text.get(at) == Some(&b'b') { at += 1; }
    if text.get(at) != Some(&b'r') { return None; }
    at += 1;
    let marks = at;
    while text.get(at) == Some(&b'#') && at - marks < 255 { at += 1; }
    if text.get(at) != Some(&b'"') { return None; }
    Some((at + 1, (at - marks) as u8))
}

fn rust_raw_string_end(text: &[u8], start: usize, hashes: u8) -> Option<usize> {
    let mut at = start;
    let h = hashes as usize;
    while let Some(rel) = text.get(at..).and_then(|s| memchr::memchr(b'"', s)) {
        let q = at + rel;
        let end = q.checked_add(1 + h)?;
        if text.get(q + 1..end).is_some_and(|suffix| suffix.iter().all(|b| *b == b'#')) {
            return Some(end);
        }
        at = q + 1;
    }
    None
}

/// End of a complete one-line Python f-string, including `f`, `fr`, or `rf`.
/// Triple-quoted and multiline strings need cross-line lexer state.
fn python_f_string_end(text: &[u8], start: usize) -> Option<usize> {
    let first = text.get(start)?.to_ascii_lowercase();
    let mut at = start + 1;
    match first {
        b'f' => { if text.get(at).is_some_and(|b| b.to_ascii_lowercase() == b'r') { at += 1; } }
        b'r' => { if text.get(at).is_some_and(|b| b.to_ascii_lowercase() == b'f') { at += 1; } else { return None; } }
        _ => return None,
    }
    let quote = *text.get(at)?;
    if !matches!(quote, b'\'' | b'"') || text.get(at + 1) == Some(&quote) && text.get(at + 2) == Some(&quote) {
        return None;
    }
    at += 1;
    while at < text.len() {
        if text[at] == b'\\' { at = (at + 2).min(text.len()); continue; }
        if text[at] == quote { return Some(at + 1); }
        at += 1;
    }
    None
}

/// Color simple references in a complete, one-line f-string. Escaped braces
/// and expressions needing Python parsing stay within the string span.
fn python_inline_f_string(text: &[u8], start: usize, end: usize, out: &mut Vec<(usize, usize, Kind)>) {
    let Some(quote) = (start..end).find(|&at| matches!(text[at], b'\'' | b'"')) else {
        if end > start { out.push((start, end, Kind::String)); }
        return;
    };
    let (mut at, mut segment) = (quote + 1, start);
    while at + 1 < end {
        if text[at] == b'\\' { at = (at + 2).min(end - 1); continue; }
        if text[at..].starts_with(b"{{") { at += 2; continue; }
        if text[at] == b'{' {
            let begin = at + 1;
            let mut after = begin;
            if text.get(after).is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_') {
                after += 1;
                while text.get(after).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_') { after += 1; }
                if after < end - 1 && text[after] == b'}' {
                    if at > segment { out.push((segment, at, Kind::String)); }
                    out.push((at, begin, Kind::Punct));
                    let kind = if Lang::Python.is_keyword(&text[begin..after]) { Kind::Keyword }
                        else if text[begin].is_ascii_uppercase() { Kind::Type } else { Kind::Plain };
                    out.push((begin, after, kind));
                    out.push((after, after + 1, Kind::Punct));
                    segment = after + 1;
                    at = segment;
                    continue;
                }
            }
        }
        at += 1;
    }
    out.push((segment, end, Kind::String));
}

/// Split only simple `${identifier}` substitutions in a complete one-line JS
/// template. Complex expressions stay string-colored until a parser is used.
fn js_inline_template(text: &[u8], start: usize, out: &mut Vec<(usize, usize, Kind)>) -> Option<usize> {
    let mut end = start + 1;
    while end < text.len() {
        if text[end] == b'\\' { end = (end + 2).min(text.len()); continue; }
        if text[end] == b'`' { break; }
        end += 1;
    }
    if end == text.len() { return None; }
    let (mut i, mut segment) = (start + 1, start);
    while i < end {
        if text[i] == b'\\' { i = (i + 2).min(end); continue; }
        if text[i..end].starts_with(b"${") {
            let begin = i + 2;
            let mut after = begin;
            if text.get(after).is_some_and(|b| b.is_ascii_alphabetic() || matches!(*b, b'_' | b'$')) {
                after += 1;
                while text.get(after).is_some_and(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'$')) { after += 1; }
                if after < end && text[after] == b'}' {
                    if i > segment { out.push((segment, i, Kind::String)); }
                    out.push((i, begin, Kind::Punct));
                    let kind = if Lang::Js.is_keyword(&text[begin..after]) { Kind::Keyword }
                        else if text[begin].is_ascii_uppercase() { Kind::Type } else { Kind::Plain };
                    out.push((begin, after, kind));
                    out.push((after, after + 1, Kind::Punct));
                    segment = after + 1;
                    i = segment;
                    continue;
                }
            }
        }
        i += 1;
    }
    out.push((segment, end + 1, Kind::String));
    Some(end + 1)
}

const IDENT_CONT: [bool; 256] = {
    let mut t = [false; 256];
    let mut b = 0usize;
    while b < 256 {
        t[b] = (b as u8).is_ascii_alphanumeric() || b as u8 == b'_' || b >= 0x80;
        b += 1;
    }
    t
};

/// Colours one line and returns the state carried into the next line.
pub fn line_state(lang: Lang, text: &[u8], state: State, out: &mut Vec<(usize, usize, Kind)>) -> State {
    out.clear();
    let n = text.len();
    let mut i = 0;
    let push = |out: &mut Vec<(usize, usize, Kind)>, a: usize, b: usize, k: Kind| if b > a { out.push((a, b, k)) };
    if lang == Lang::Markdown {
        let k = if text.starts_with(b"#") { Kind::Keyword } else if text.starts_with(b"```") || text.starts_with(b"    ") { Kind::String } else if text.starts_with(b"> ") { Kind::Comment } else { Kind::Plain };
        push(out, 0, n, k);
        return State::Normal;
    }
    match state {
        State::RustRawString(hashes) => match rust_raw_string_end(text, 0, hashes) {
            Some(end) => { push(out, 0, end, Kind::String); i = end; }
            None => { push(out, 0, n, Kind::String); return state; }
        },
        State::BlockComment => match memchr::memmem::find(text, b"*/").map(|p| p + 2) {
            Some(e) => { push(out, 0, e, Kind::Comment); i = e; }
            None => { push(out, 0, n, Kind::Comment); return state; }
        },
        State::Normal => {}
    }
    let block_comments = lang.block_comments();
    let is_plain = lang == Lang::Plain;
    let hash_comment = matches!(lang, Lang::Python | Lang::Shell | Lang::Toml);
    while i < n {
        let c = text[i];
        if c <= b' ' {
            i += 1;
            while i < n && text[i] <= b' ' { i += 1; }
            continue;
        }
        if lang == Lang::Rust && matches!(c, b'b' | b'r') {
            if let Some((body, hashes)) = rust_raw_string_start(text, i) {
                match rust_raw_string_end(text, body, hashes) {
                    Some(end) => { push(out, i, end, Kind::String); i = end; }
                    None => { push(out, i, n, Kind::String); return State::RustRawString(hashes); }
                }
                continue;
            }
        }
        if lang == Lang::Python && matches!(c, b'f' | b'F' | b'r' | b'R') {
            if let Some(end) = python_f_string_end(text, i) {
                python_inline_f_string(text, i, end, out);
                i = end;
                continue;
            }
        }
        if lang == Lang::Js && c == b'`' {
            if let Some(end) = js_inline_template(text, i, out) { i = end; continue; }
        }
        if (hash_comment && c == b'#') || (!hash_comment && !is_plain && c == b'/' && text.get(i + 1) == Some(&b'/')) {
            push(out, i, n, Kind::Comment);
            return State::Normal;
        }
        if block_comments && c == b'/' && text.get(i + 1) == Some(&b'*') {
            let s = i;
            i += 2;
            match memchr::memmem::find(&text[i..], b"*/").map(|p| i + p + 2) {
                Some(e) => { push(out, s, e, Kind::Comment); i = e; }
                None => { push(out, s, n, Kind::Comment); return State::BlockComment; }
            }
            continue;
        }
        if !is_plain && (c == b'"' || c == b'\'' || c == b'`') {
            // A Rust lifetime ('a) is not a string.
            if lang == Lang::Rust && c == b'\'' && text.get(i + 2).is_some_and(|b| *b != b'\'') && text.get(i + 1).is_some_and(|b| b.is_ascii_alphabetic()) {
                let s = i; i += 1; while i < n && (text[i].is_ascii_alphanumeric() || text[i] == b'_') { i += 1; } push(out, s, i, Kind::Type); continue;
            }
            let s = i; i += 1;
            while i < n && text[i] != c { if text[i] == b'\\' { i += 1; } i += 1; }
            i = (i + 1).min(n);
            push(out, s, i, Kind::String);
            continue;
        }
        if c.is_ascii_digit() {
            let s = i;
            while i < n && (text[i].is_ascii_alphanumeric() || text[i] == b'_' || text[i] == b'.') { i += 1; }
            push(out, s, i, Kind::Number);
            continue;
        }
        if IDENT_CONT[c as usize] || c == b'#' {
            let s = i;
            i += 1;
            while i < n && IDENT_CONT[text[i] as usize] { i += 1; }
            if lang == Lang::Rust && text.get(i) == Some(&b'!') { i += 1; push(out, s, i, Kind::Function); continue; }
            let word = &text[s..i];
            let kind = if lang.is_keyword(word) { Kind::Keyword }
                else if !is_plain && c.is_ascii_uppercase() { Kind::Type }
                else if !is_plain && text.get(i) == Some(&b'(') { Kind::Function }
                else { Kind::Plain };
            push(out, s, i, kind);
            continue;
        }
        if !is_plain && c.is_ascii_punctuation() { push(out, i, i + 1, Kind::Punct); }
        i += 1;
    }
    State::Normal
}

/// Compatibility entry point for callers that only track block comments.
pub fn line(lang: Lang, text: &[u8], in_comment: bool, out: &mut Vec<(usize, usize, Kind)>) -> bool {
    line_state(lang, text, if in_comment { State::BlockComment } else { State::Normal }, out) == State::BlockComment
}
