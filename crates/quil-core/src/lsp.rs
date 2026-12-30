// SPDX-License-Identifier: GPL-3.0-only
//! Bounded LSP wire framing, native syntax/quickfix diagnostics, LSP
//! `publishDiagnostics` JSON parsing, `rustc`/`sexbuild` compiler diagnostic parsing,
//! and declaration/symbol extraction for Quil.
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

pub const MAX_BODY: usize = 1 << 20;
const MAX_HEADER: usize = 1024;
const MAX_DIAGNOSTICS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Error,
    Warning,
    Info,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColUnit {
    Byte,
    Char,
    Utf16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuickFix {
    pub title: String,
    pub line: u32,
    pub start_col: u32,
    pub end_col: u32,
    pub col_unit: ColUnit,
    pub replacement: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub line: u32,
    pub character: u32,
    pub end_character: u32,
    pub col_unit: ColUnit,
    pub severity: Severity,
    pub code: Option<String>,
    pub source: String,
    pub message: String,
    pub quickfixes: Vec<QuickFix>,
}

impl Diagnostic {
    pub fn simple(line: u32, character: u32, message: impl Into<String>) -> Self {
        Self {
            line,
            character,
            end_character: character.saturating_add(1),
            col_unit: ColUnit::Byte,
            severity: Severity::Warning,
            code: None,
            source: "quil-syntax".to_string(),
            message: message.into(),
            quickfixes: Vec::new(),
        }
    }
}

/// Converts a column in `unit` (Byte, Char, or Utf16) within a single UTF-8 line
/// to a safe byte offset snapped down to a UTF-8 character boundary.
pub fn resolve_col_byte(line: &str, col: u32, unit: ColUnit) -> usize {
    match unit {
        ColUnit::Byte => {
            let mut at = (col as usize).min(line.len());
            while at > 0 && !line.is_char_boundary(at) {
                at -= 1;
            }
            at
        }
        ColUnit::Char => {
            let mut count = 0u32;
            for (idx, _) in line.char_indices() {
                if count == col {
                    return idx;
                }
                count += 1;
            }
            line.len()
        }
        ColUnit::Utf16 => {
            let mut units = 0u32;
            for (idx, ch) in line.char_indices() {
                if units >= col {
                    return idx;
                }
                units += ch.len_utf16() as u32;
                if units > col {
                    return idx;
                }
            }
            line.len()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Symbol {
    pub name: String,
    pub kind: u32,
    pub line: u32,
    pub character: u32,
}

/// Converts a `QuickFix` (0-based line, column in `fix.col_unit`) into a
/// UTF-8-safe byte range `(start, end)` and replacement text for `Editor`.
pub fn apply_quickfix(text: &str, fix: &QuickFix) -> Option<(usize, usize, String)> {
    let mut line_start = 0usize;
    for _ in 0..fix.line {
        line_start = text[line_start..].find('\n').map(|n| line_start + n + 1)?;
    }
    let line_end = text[line_start..]
        .find('\n')
        .map_or(text.len(), |n| line_start + n);
    let line_str = &text[line_start..line_end];
    let s_col = resolve_col_byte(line_str, fix.start_col, fix.col_unit);
    let e_col = resolve_col_byte(line_str, fix.end_col, fix.col_unit);
    if s_col > e_col {
        return None;
    }
    let start = line_start + s_col;
    let end = line_start + e_col;
    if !text.is_char_boundary(start) || !text.is_char_boundary(end) {
        return None;
    }
    Some((start, end, fix.replacement.clone()))
}

/// A bounded outline for Quil's bundled service. This recognizes declaration
/// heads, not full language syntax; the client still uses LSP documentSymbol.
pub fn symbols(text: &str, language: &str) -> Vec<Symbol> {
    symbols_with_meta(text, language, 128)
        .into_iter()
        .map(|(s, _, _)| s)
        .collect()
}

const ONES: u64 = 0x0101_0101_0101_0101;
const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;

/// Borrow-free SWAR byte-equality mask: bit 7 of each matching lane is set, zero false positives.
#[inline(always)]
fn eq_mask_u64(word: u64, splat: u64) -> u64 {
    let x = word ^ splat;
    !(((x & LOW7).wrapping_add(LOW7)) | x | LOW7)
}

#[inline]
fn find_crlfcrlf(bytes: &[u8]) -> Option<usize> {
    let cr = (b'\r' as u64) * ONES;
    let mut i = 0;
    while i + 32 <= bytes.len() {
        let w0 = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let w1 = u64::from_le_bytes([
            bytes[i + 8], bytes[i + 9], bytes[i + 10], bytes[i + 11],
            bytes[i + 12], bytes[i + 13], bytes[i + 14], bytes[i + 15],
        ]);
        let w2 = u64::from_le_bytes([
            bytes[i + 16], bytes[i + 17], bytes[i + 18], bytes[i + 19],
            bytes[i + 20], bytes[i + 21], bytes[i + 22], bytes[i + 23],
        ]);
        let w3 = u64::from_le_bytes([
            bytes[i + 24], bytes[i + 25], bytes[i + 26], bytes[i + 27],
            bytes[i + 28], bytes[i + 29], bytes[i + 30], bytes[i + 31],
        ]);
        let m0 = eq_mask_u64(w0, cr);
        let m1 = eq_mask_u64(w1, cr);
        let m2 = eq_mask_u64(w2, cr);
        let m3 = eq_mask_u64(w3, cr);
        if (m0 | m1 | m2 | m3) != 0 {
            for (k, mut m) in [(0, m0), (8, m1), (16, m2), (24, m3)] {
                while m != 0 {
                    let pos = i + k + (m.trailing_zeros() as usize >> 3);
                    if bytes.get(pos + 1..pos + 4) == Some(b"\n\r\n") {
                        return Some(pos);
                    }
                    m &= m - 1;
                }
            }
        }
        i += 32;
    }
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let mut m = eq_mask_u64(w, cr);
        while m != 0 {
            let pos = i + (m.trailing_zeros() as usize >> 3);
            if bytes.get(pos + 1..pos + 4) == Some(b"\n\r\n") {
                return Some(pos);
            }
            m &= m - 1;
        }
        i += 8;
    }
    while i + 4 <= bytes.len() {
        if bytes[i] == b'\r' && &bytes[i + 1..i + 4] == b"\n\r\n" {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn fmt_usize(mut n: usize, buf: &mut [u8; 20]) -> &[u8] {
    let mut i = 20usize;
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    &buf[i..]
}

#[inline]
fn match_rust_decl(head: &str) -> Option<(&'static str, u32, bool)> {
    let b0 = *head.as_bytes().first()?;
    let candidates: &[(&str, u32, bool)] = match b0 {
        b'p' => {
            if let Some(rest) = head.strip_prefix("pub ") {
                match rest.as_bytes().first().copied() {
                    Some(b'f') if rest.starts_with("fn ") => return Some(("pub fn ", 12, true)),
                    Some(b's') if rest.starts_with("struct ") => return Some(("pub struct ", 23, true)),
                    Some(b's') if rest.starts_with("static ") => return Some(("pub static ", 14, true)),
                    Some(b'e') if rest.starts_with("enum ") => return Some(("pub enum ", 10, true)),
                    Some(b'e') if rest.starts_with("extern \"C\" fn ") => return Some(("pub extern \"C\" fn ", 12, true)),
                    Some(b'c') if rest.starts_with("const fn ") => return Some(("pub const fn ", 12, true)),
                    Some(b'c') if rest.starts_with("const ") => return Some(("pub const ", 13, true)),
                    Some(b't') if rest.starts_with("trait ") => return Some(("pub trait ", 11, true)),
                    Some(b't') if rest.starts_with("type ") => return Some(("pub type ", 26, true)),
                    Some(b'm') if rest.starts_with("mod ") => return Some(("pub mod ", 2, true)),
                    Some(b'a') if rest.starts_with("async fn ") => return Some(("pub async fn ", 12, true)),
                    Some(b'u') if rest.starts_with("unsafe fn ") => return Some(("pub unsafe fn ", 12, true)),
                    _ => return None,
                }
            }
            &[
                ("pub(crate) async fn ", 12, false),
                ("pub(super) async fn ", 12, false),
                ("pub(crate) const fn ", 12, false),
                ("pub(crate) unsafe fn ", 12, false),
                ("pub(crate) fn ", 12, false),
                ("pub(super) fn ", 12, false),
                ("pub(crate) struct ", 23, false),
                ("pub(super) struct ", 23, false),
                ("pub(crate) enum ", 10, false),
                ("pub(super) enum ", 10, false),
                ("pub(crate) trait ", 11, false),
                ("pub(crate) const ", 13, false),
                ("pub(crate) static ", 14, false),
                ("pub(crate) type ", 26, false),
                ("pub(crate) mod ", 2, false),
            ]
        }
        b'a' => &[("async fn ", 12, false)],
        b'c' => &[("const fn ", 12, false), ("const ", 13, false)],
        b'u' => &[("unsafe fn ", 12, false)],
        b'f' => &[("fn ", 12, false)],
        b's' => &[("struct ", 23, false), ("static ", 14, false)],
        b'e' => &[("extern \"C\" fn ", 12, false), ("enum ", 10, false)],
        b't' => &[("trait ", 11, false), ("type ", 26, false)],
        b'i' => &[("impl ", 5, false)],
        b'm' => &[("mod ", 2, false)],
        _ => return None,
    };
    candidates.iter().copied().find(|(p, _, _)| head.starts_with(p))
}

/// Like [`symbols`], also returning visibility (`is_pub`) and a concise signature snippet.
pub fn symbols_with_meta(text: &str, language: &str, limit: usize) -> Vec<(Symbol, bool, String)> {
    let mut out = Vec::new();
    for (line, source) in text.lines().enumerate() {
        if out.len() >= limit {
            break;
        }
        let head = source.trim_start();
        if head.is_empty() {
            continue;
        }
        let matched: Option<(&str, u32, bool)> = match language {
            "rust" => match_rust_decl(head),
            "python" => match head.as_bytes()[0] {
                b'a' if head.starts_with("async def ") => Some(("async def ", 12, true)),
                b'd' if head.starts_with("def ") => Some(("def ", 12, true)),
                b'c' if head.starts_with("class ") => Some(("class ", 5, true)),
                _ => None,
            },
            "javascript" => match head.as_bytes()[0] {
                b'e' => [
                    ("export async function ", 12, true),
                    ("export function ", 12, true),
                    ("export class ", 5, true),
                    ("export interface ", 11, true),
                    ("export type ", 26, true),
                    ("export const ", 13, true),
                ].into_iter().find(|(p, _, _)| head.starts_with(p)),
                b'a' if head.starts_with("async function ") => Some(("async function ", 12, false)),
                b'f' if head.starts_with("function ") => Some(("function ", 12, false)),
                b'c' if head.starts_with("class ") => Some(("class ", 5, false)),
                b'i' if head.starts_with("interface ") => Some(("interface ", 11, false)),
                _ => None,
            },
            _ => None,
        };
        let Some((prefix, kind, is_pub)) = matched else { continue };
        let column = source.len() - head.len();
        let rest_b = head[prefix.len()..].as_bytes();
        let mut nlen = 0usize;
        let max_n = rest_b.len().min(64);
        while nlen < max_n && (rest_b[nlen].is_ascii_alphanumeric() || rest_b[nlen] == b'_') {
            nlen += 1;
        }
        if nlen == 0 || (!rest_b[0].is_ascii_alphabetic() && rest_b[0] != b'_') {
            continue;
        }
        let name = String::from(&head[prefix.len()..prefix.len() + nlen]);
        let sig_raw = head.trim_end();
        let sig = if sig_raw.is_ascii() {
            String::from(&sig_raw[..sig_raw.len().min(96)])
        } else {
            sig_raw.chars().take(96).collect()
        };
        let col_prefix = &source[..column];
        let col_units = if col_prefix.is_ascii() {
            col_prefix.len()
        } else {
            col_prefix.encode_utf16().count()
        };
        out.push((
            Symbol {
                name,
                kind,
                line: line as u32,
                character: (col_units + prefix.len()) as u32,
            },
            is_pub,
            sig,
        ));
    }
    out
}

/// Resolve one identifier to a unique declaration in the same text snapshot.
pub fn definition(text: &str, language: &str, cursor: usize) -> Option<Symbol> {
    let name = identifier_at(text, cursor)?;
    let mut found = None;
    for symbol in symbols(text, language).into_iter().filter(|s| s.name == name) {
        if found.is_some() {
            return None;
        }
        found = Some(symbol);
    }
    found
}

/// Identifier under one byte cursor. UTF-8 elsewhere in the document remains position-safe.
pub fn identifier_at(text: &str, cursor: usize) -> Option<&str> {
    let bytes = text.as_bytes();
    if cursor > bytes.len() || !text.is_char_boundary(cursor) {
        return None;
    }
    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = cursor;
    while start > 0 && ident(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = cursor;
    while end < bytes.len() && ident(bytes[end]) {
        end += 1;
    }
    (start != end).then_some(&text[start..end])
}

/// A bounded plain-text summary for one unique declaration in this snapshot.
pub fn hover(text: &str, language: &str, cursor: usize) -> Option<String> {
    let symbol = definition(text, language, cursor)?;
    let kind = match symbol.kind {
        12 => "Function",
        23 => "Struct",
        10 => "Enum",
        11 => "Trait",
        13 => "Const",
        14 => "Static",
        26 => "Type",
        2 => "Module",
        5 => "Type",
        _ => "Declaration",
    };
    Some(format!("{kind} {} at line {}", symbol.name, symbol.line + 1))
}

/// A small, bounded completion set for the bundled language service.
pub fn complete(text: &str, language: &str, cursor: usize) -> (usize, Vec<String>) {
    let bytes = text.as_bytes();
    if cursor > bytes.len() || !text.is_char_boundary(cursor) {
        return (cursor.min(bytes.len()), Vec::new());
    }
    let mut start = cursor;
    while start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_') {
        start -= 1;
    }
    let prefix = &text[start..cursor];
    if prefix.is_empty() {
        return (start, Vec::new());
    }
    let keywords: &[&str] = match language {
        "rust" => &[
            "async", "await", "const", "else", "enum", "fn", "for", "if", "impl", "let", "match",
            "mod", "mut", "pub", "return", "self", "struct", "trait", "type", "use", "where",
            "while",
        ],
        "python" => &[
            "async", "await", "class", "def", "elif", "else", "except", "for", "from", "if",
            "import", "in", "None", "pass", "return", "self", "try", "while", "with", "yield",
        ],
        "javascript" => &[
            "async", "await", "class", "const", "else", "export", "for", "from", "function", "if",
            "import", "let", "return", "this", "var", "while",
        ],
        _ => &[],
    };
    let mut out = Vec::new();
    for symbol in symbols(text, language) {
        if symbol.name.starts_with(prefix) && symbol.name != prefix && !out.contains(&symbol.name) {
            out.push(symbol.name);
        }
        if out.len() == 8 {
            return (start, out);
        }
    }
    for &word in keywords {
        if word.starts_with(prefix) && word != prefix && !out.iter().any(|item| item == word) {
            out.push(word.to_string());
        }
        if out.len() == 8 {
            break;
        }
    }
    (start, out)
}

/// Convert an LSP UTF-16 position into an offset in the open UTF-8 snapshot.
pub fn offset_at_position(text: &str, line: u64, character: u64) -> Option<usize> {
    let mut at = 0usize;
    for _ in 0..line {
        at = text[at..].find('\n').map(|n| at + n + 1)?;
    }
    let mut units = 0u64;
    for (delta, c) in text[at..].char_indices() {
        if units == character {
            return Some(at + delta);
        }
        if c == '\n' {
            return None;
        }
        units += c.len_utf16() as u64;
        if units > character {
            return None;
        }
    }
    (units == character).then_some(text.len())
}

pub fn frame(body: &[u8]) -> Vec<u8> {
    let mut nbuf = [0u8; 20];
    let len_bytes = fmt_usize(body.len(), &mut nbuf);
    let mut out = Vec::with_capacity(16 + len_bytes.len() + 4 + body.len());
    out.extend_from_slice(b"Content-Length: ");
    out.extend_from_slice(len_bytes);
    out.extend_from_slice(b"\r\n\r\n");
    out.extend_from_slice(body);
    out
}

/// Takes exactly one JSON-RPC body, leaving later frames buffered. Refuses huge input.
pub fn take_frame(input: &mut Vec<u8>) -> Result<Option<Vec<u8>>, &'static str> {
    let search = &input[..input.len().min(MAX_HEADER + 4)];
    let Some(header_end) = find_crlfcrlf(search) else {
        return if input.len() > MAX_HEADER {
            Err("LSP header is too long")
        } else {
            Ok(None)
        };
    };
    if header_end > MAX_HEADER {
        return Err("LSP header is too long");
    }
    let header = core::str::from_utf8(&input[..header_end]).map_err(|_| "Invalid LSP header")?;
    let mut length = None;
    for line in header.split("\r\n") {
        if let Some(value) = line.strip_prefix("Content-Length:") {
            if length.is_some() {
                return Err("Duplicate LSP length");
            }
            length = Some(
                value
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "Invalid LSP length")?,
            );
        }
    }
    let length = length.ok_or("Missing LSP length")?;
    if length > MAX_BODY {
        return Err("LSP message is too large");
    }
    let body_start = header_end + 4;
    let end = body_start.checked_add(length).ok_or("LSP message is too large")?;
    if input.len() < end {
        return Ok(None);
    }
    let body = input[body_start..end].to_vec();
    input.drain(..end);
    Ok(Some(body))
}

/// Native syntax diagnostics with actionable [`QuickFix`] edits for matching delimiters
/// (outside strings/comments) and trailing whitespace.
pub fn diagnose(text: &str, language: &str) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let mut stack: Vec<(u8, u32, u32)> = Vec::new();
    let mut line = 0u32;
    let mut col = 0u32;
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut quote = 0u8;
    let mut line_comment = false;
    let mut block_comment = false;
    let lines: Vec<&str> = text.split('\n').collect();
    let last_line_idx = lines.len().saturating_sub(1) as u32;
    let last_line_len = lines.last().map_or(0, |l| l.len()) as u32;

    while i < bytes.len() && out.len() < MAX_DIAGNOSTICS {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        if b == b'\n' {
            if i > 0 && matches!(bytes[i - 1], b' ' | b'\t') {
                let mut trim_start = col;
                let mut back = i;
                while back > 0 && matches!(bytes[back - 1], b' ' | b'\t') {
                    back -= 1;
                    trim_start = trim_start.saturating_sub(1);
                }
                out.push(Diagnostic {
                    line,
                    character: trim_start,
                    end_character: col,
                    col_unit: ColUnit::Byte,
                    severity: Severity::Warning,
                    code: Some("trailing-ws".to_string()),
                    source: "quil-syntax".to_string(),
                    message: "Trailing whitespace".to_string(),
                    quickfixes: vec![QuickFix {
                        title: "Remove trailing whitespace".to_string(),
                        line,
                        start_col: trim_start,
                        end_col: col,
                        col_unit: ColUnit::Byte,
                        replacement: String::new(),
                    }],
                });
            }
            line += 1;
            col = 0;
            line_comment = false;
            i += 1;
            continue;
        }
        if line_comment {
            i += 1;
            col += 1;
            continue;
        }
        if block_comment {
            if b == b'*' && next == b'/' {
                block_comment = false;
                i += 2;
                col += 2;
            } else {
                i += 1;
                col += 1;
            }
            continue;
        }
        if quote != 0 {
            if b == b'\\' {
                if next == b'\n' {
                    line += 1;
                    col = 0;
                    i += 2;
                    continue;
                }
                if next == b'\r' && bytes.get(i + 2) == Some(&b'\n') {
                    line += 1;
                    col = 0;
                    i += 3;
                    continue;
                }
                i = (i + 2).min(bytes.len());
                col += 2;
                continue;
            }
            if b == quote {
                quote = 0;
            }
            i += 1;
            col += 1;
            continue;
        }
        if b == b'/' && next == b'/' && language != "python" {
            line_comment = true;
            i += 2;
            col += 2;
            continue;
        }
        if b == b'/' && next == b'*' && language != "python" {
            block_comment = true;
            i += 2;
            col += 2;
            continue;
        }
        if b == b'#' && language == "python" {
            line_comment = true;
            i += 1;
            col += 1;
            continue;
        }
        if b == b'"' {
            quote = b'"';
            i += 1;
            col += 1;
            continue;
        }
        if b == b'\'' {
            if language == "rust" {
                // Distinguish Rust char literals ('a', '\n', '🦀') from lifetimes/labels (<'a>, &'static, 'outer:).
                if next == b'\\' {
                    let mut j = (i + 2).min(bytes.len());
                    if j < bytes.len() && bytes[j] == b'x' {
                        j = (j + 3).min(bytes.len());
                    } else if j < bytes.len() && bytes[j] == b'u' {
                        while j < bytes.len() && bytes[j] != b'}' && bytes[j] != b'\n' {
                            j += 1;
                        }
                        if j < bytes.len() && bytes[j] == b'}' {
                            j += 1;
                        }
                    } else if j < bytes.len() {
                        j += 1;
                    }
                    if bytes.get(j) == Some(&b'\'') {
                        col += (j + 1 - i) as u32;
                        i = j + 1;
                        continue;
                    }
                    // Unknown/non-char escape: skip single quote cleanly.
                    i += 1;
                    col += 1;
                    continue;
                }
                if let Some(ch) = text.get(i + 1..).and_then(|s| s.chars().next()) {
                    let after = i + 1 + ch.len_utf8();
                    if ch != '\n' && bytes.get(after) == Some(&b'\'') {
                        col += (after + 1 - i) as u32;
                        i = after + 1;
                        continue;
                    }
                }
                // Rust lifetime or loop label: do not enter quote mode.
                i += 1;
                col += 1;
                continue;
            }
            quote = b'\'';
            i += 1;
            col += 1;
            continue;
        }
        if matches!(b, b'(' | b'[' | b'{') {
            stack.push((b, line, col));
        }
        if matches!(b, b')' | b']' | b'}') {
            let wanted = match b {
                b')' => b'(',
                b']' => b'[',
                _ => b'{',
            };
            if stack.last().is_some_and(|entry| entry.0 == wanted) {
                stack.pop();
            } else {
                out.push(Diagnostic {
                    line,
                    character: col,
                    end_character: col.saturating_add(1),
                    col_unit: ColUnit::Byte,
                    severity: Severity::Error,
                    code: Some("unmatched-delim".to_string()),
                    source: "quil-syntax".to_string(),
                    message: format!("Unmatched {}", b as char),
                    quickfixes: vec![QuickFix {
                        title: format!("Remove unmatched '{}'", b as char),
                        line,
                        start_col: col,
                        end_col: col.saturating_add(1),
                        col_unit: ColUnit::Byte,
                        replacement: String::new(),
                    }],
                });
            }
        }
        i += 1;
        col += 1;
    }
    for (open, line, character) in stack
        .into_iter()
        .rev()
        .take(MAX_DIAGNOSTICS.saturating_sub(out.len()))
    {
        let close = match open {
            b'(' => ')',
            b'[' => ']',
            _ => '}',
        };
        out.push(Diagnostic {
            line,
            character,
            end_character: character.saturating_add(1),
            col_unit: ColUnit::Byte,
            severity: Severity::Error,
            code: Some("unclosed-delim".to_string()),
            source: "quil-syntax".to_string(),
            message: format!("Unclosed {}", open as char),
            quickfixes: vec![QuickFix {
                title: format!("Insert closing '{close}'"),
                line: last_line_idx,
                start_col: last_line_len,
                end_col: last_line_len,
                col_unit: ColUnit::Byte,
                replacement: close.to_string(),
            }],
        });
    }
    out
}

// ── Minimal bounded JSON scanner (`#![no_std]`, zero dependencies) ───────────

#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Num(i64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Num(n) if *n >= 0 => Some(*n as u64),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0, depth: 0 }
    }
    fn ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }
    fn parse_val(&mut self) -> Option<Json> {
        self.ws();
        if self.depth > 24 || self.pos >= self.bytes.len() {
            return None;
        }
        match self.bytes[self.pos] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(Json::Str),
            b't' if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Some(Json::Bool(true))
            }
            b'f' if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Some(Json::Bool(false))
            }
            b'n' if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Some(Json::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => None,
        }
    }
    fn parse_obj(&mut self) -> Option<Json> {
        self.pos += 1; // '{'
        self.depth += 1;
        let mut pairs = Vec::new();
        self.ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Some(Json::Obj(pairs));
        }
        loop {
            self.ws();
            if pairs.len() > 256 {
                return None;
            }
            let k = self.parse_str()?;
            self.ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return None;
            }
            self.pos += 1;
            let v = self.parse_val()?;
            pairs.push((k, v));
            self.ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Some(Json::Obj(pairs));
                }
                _ => return None,
            }
        }
    }
    fn parse_arr(&mut self) -> Option<Json> {
        self.pos += 1; // '['
        self.depth += 1;
        let mut items = Vec::new();
        self.ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            self.depth -= 1;
            return Some(Json::Arr(items));
        }
        loop {
            if items.len() > 256 {
                return None;
            }
            items.push(self.parse_val()?);
            self.ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Some(Json::Arr(items));
                }
                _ => return None,
            }
        }
    }
    fn parse_str(&mut self) -> Option<String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Some(out);
            }
            if b == b'\\' {
                let esc = *self.bytes.get(self.pos)?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'u' => {
                        let hex = core::str::from_utf8(self.bytes.get(self.pos..self.pos + 4)?)
                            .ok()?;
                        self.pos += 4;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    _ => return None,
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                let start = self.pos - 1;
                let width = match b {
                    0xC2..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF4 => 4,
                    _ => 1,
                };
                let max_end = (start + width).min(self.bytes.len());
                let mut end = start + 1;
                while end < max_end && (self.bytes[end] & 0xC0) == 0x80 {
                    end += 1;
                }
                if let Ok(s) = core::str::from_utf8(&self.bytes[start..end]) {
                    out.push_str(s);
                } else {
                    out.push('\u{FFFD}');
                }
                self.pos = end;
            }
        }
        None
    }
    fn parse_num(&mut self) -> Option<Json> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        let n = s.parse::<i64>().ok()?;
        // Skip optional fraction/exponent.
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        Some(Json::Num(n))
    }
}

/// Parses an LSP `textDocument/publishDiagnostics` JSON-RPC body into `(relative_path, diagnostics)`.
pub fn parse_publish_diagnostics(body: &[u8]) -> Option<(String, Vec<Diagnostic>)> {
    if body.len() > MAX_BODY {
        return None;
    }
    let root = JsonParser::new(body).parse_val()?;
    if root.get("method")?.as_str()? != "textDocument/publishDiagnostics" {
        return None;
    }
    let params = root.get("params")?;
    let uri = params.get("uri")?.as_str()?;
    let path = uri.strip_prefix("file://").unwrap_or(uri).to_string();
    let arr = params.get("diagnostics")?.as_arr()?;
    let mut diags = Vec::new();
    for item in arr.iter().take(MAX_DIAGNOSTICS) {
        let range = item.get("range")?;
        let start = range.get("start")?;
        let end = range.get("end");
        let line = start.get("line")?.as_u64()? as u32;
        let character = start.get("character")?.as_u64()? as u32;
        let end_character = end
            .and_then(|e| e.get("character"))
            .and_then(Json::as_u64)
            .map_or(character.saturating_add(1), |v| v as u32);
        let severity = match item.get("severity").and_then(Json::as_u64) {
            Some(1) => Severity::Error,
            Some(2) => Severity::Warning,
            _ => Severity::Info,
        };
        let message = item.get("message")?.as_str()?.to_string();
        let source = item
            .get("source")
            .and_then(Json::as_str)
            .unwrap_or("lsp")
            .to_string();
        let code = item.get("code").and_then(|c| match c {
            Json::Str(s) => Some(s.clone()),
            Json::Num(n) => Some(n.to_string()),
            _ => None,
        });
        diags.push(Diagnostic {
            line,
            character,
            end_character,
            col_unit: ColUnit::Utf16,
            severity,
            code,
            source,
            message,
            quickfixes: Vec::new(),
        });
    }
    Some((path, diags))
}

/// Parses `rustc --message-format=json` lines AND plain `rustc`/`sexbuild` stderr lines
/// into `(file_path, Diagnostic)` pairs with real `MachineApplicable` quickfixes.
pub fn parse_compiler_diagnostics(output: &str) -> Vec<(String, Diagnostic)> {
    let mut out = Vec::new();
    let lines: Vec<&str> = output.lines().collect();
    let mut i = 0;
    while i < lines.len() && out.len() < MAX_DIAGNOSTICS {
        let line = lines[i].trim();
        if line.starts_with('{') {
            if let Some(parsed) = parse_rustc_json_line(line) {
                out.push(parsed);
            }
            i += 1;
            continue;
        }
        // Human-readable rustc/sexbuild format:
        // error[E0425]: cannot find value `x`
        //   --> crates/foo/src/lib.rs:12:5
        let (sev, rest) = if let Some(r) = line.strip_prefix("error") {
            (Severity::Error, r)
        } else if let Some(r) = line.strip_prefix("warning") {
            (Severity::Warning, r)
        } else {
            i += 1;
            continue;
        };
        let (code, msg) = if let Some(after_br) = rest.strip_prefix('[') {
            if let Some((c, m)) = after_br.split_once("]: ") {
                (Some(c.to_string()), m.trim().to_string())
            } else {
                i += 1;
                continue;
            }
        } else if let Some(m) = rest.strip_prefix(": ") {
            (None, m.trim().to_string())
        } else {
            i += 1;
            continue;
        };
        if let Some(loc_line) = lines.get(i + 1) {
            if let Some(loc) = loc_line.trim().strip_prefix("--> ") {
                if let Some((file, l, c)) = parse_file_line_col(loc) {
                    out.push((
                        file,
                        Diagnostic {
                            line: l.saturating_sub(1),
                            character: c.saturating_sub(1),
                            end_character: c,
                            col_unit: ColUnit::Char,
                            severity: sev,
                            code,
                            source: "rustc".to_string(),
                            message: msg,
                            quickfixes: Vec::new(),
                        },
                    ));
                    i += 2;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

fn parse_file_line_col(loc: &str) -> Option<(String, u32, u32)> {
    let mut parts = loc.rsplitn(3, ':');
    let col: u32 = parts.next()?.parse().ok()?;
    let line: u32 = parts.next()?.parse().ok()?;
    let file = parts.next()?.to_string();
    Some((file, line, col))
}

fn parse_rustc_json_line(line: &str) -> Option<(String, Diagnostic)> {
    let root = JsonParser::new(line.as_bytes()).parse_val()?;
    if root.get("reason")?.as_str()? != "compiler-message" {
        return None;
    }
    let msg_obj = root.get("message")?;
    let level = msg_obj.get("level")?.as_str()?;
    let severity = match level {
        "error" => Severity::Error,
        "warning" => Severity::Warning,
        _ => Severity::Info,
    };
    let message = msg_obj.get("message")?.as_str()?.to_string();
    let code = msg_obj
        .get("code")
        .and_then(|c| c.get("code"))
        .and_then(Json::as_str)
        .map(ToString::to_string);
    let spans = msg_obj.get("spans")?.as_arr()?;
    let primary = spans
        .iter()
        .find(|s| s.get("is_primary") == Some(&Json::Bool(true)))
        .or_else(|| spans.first())?;
    let file = primary.get("file_name")?.as_str()?.to_string();
    let l1 = primary.get("line_start")?.as_u64()? as u32;
    let c1 = primary.get("column_start")?.as_u64()? as u32;
    let c2 = primary.get("column_end").and_then(Json::as_u64).map_or(c1 + 1, |v| v as u32);
    let mut quickfixes = Vec::new();
    if let Some(children) = msg_obj.get("children").and_then(Json::as_arr) {
        for ch in children {
            let child_msg = ch.get("message").and_then(Json::as_str).unwrap_or("Apply fix");
            if let Some(cspans) = ch.get("spans").and_then(Json::as_arr) {
                for sp in cspans {
                    let applicable = sp.get("suggestion_applicability").and_then(Json::as_str);
                    if let (Some(rep), Some("MachineApplicable")) = (
                        sp.get("suggested_replacement").and_then(Json::as_str),
                        applicable,
                    ) {
                        if let (Some(sl), Some(sc), Some(ec)) = (
                            sp.get("line_start").and_then(Json::as_u64),
                            sp.get("column_start").and_then(Json::as_u64),
                            sp.get("column_end").and_then(Json::as_u64),
                        ) {
                            quickfixes.push(QuickFix {
                                title: child_msg.to_string(),
                                line: (sl as u32).saturating_sub(1),
                                start_col: (sc as u32).saturating_sub(1),
                                end_col: (ec as u32).saturating_sub(1),
                                col_unit: ColUnit::Char,
                                replacement: rep.to_string(),
                            });
                        }
                    }
                }
            }
        }
    }
    Some((
        file,
        Diagnostic {
            line: l1.saturating_sub(1),
            character: c1.saturating_sub(1),
            end_character: c2.saturating_sub(1).max(c1),
            col_unit: ColUnit::Char,
            severity,
            code,
            source: "rustc".to_string(),
            message,
            quickfixes,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_and_adjacent_lsp_frames() {
        let a = frame(br#"{"jsonrpc":"2.0","id":1}"#);
        let b = frame(br#"{"method":"textDocument/publishDiagnostics"}"#);
        let mut input = a[..9].to_vec();
        assert_eq!(take_frame(&mut input), Ok(None));
        input.extend_from_slice(&a[9..]);
        input.extend_from_slice(&b);
        assert_eq!(
            take_frame(&mut input).unwrap(),
            Some(br#"{"jsonrpc":"2.0","id":1}"#.to_vec())
        );
        assert_eq!(
            take_frame(&mut input).unwrap(),
            Some(br#"{"method":"textDocument/publishDiagnostics"}"#.to_vec())
        );
        assert!(input.is_empty());
    }

    #[test]
    fn diagnostics_ignore_strings_and_comments_and_offer_quickfixes() {
        let src = "fn main() { // }\n println!(\"}\");  \n";
        let issues = diagnose(src, "rust");
        assert_eq!(issues.len(), 2);
        assert_eq!(issues[0].message, "Trailing whitespace");
        assert_eq!(issues[0].severity, Severity::Warning);
        let (s, e, rep) = apply_quickfix(src, &issues[0].quickfixes[0]).unwrap();
        assert_eq!(&src[s..e], "  ");
        assert_eq!(rep, "");
        assert_eq!(issues[1].message, "Unclosed {");
        assert_eq!(issues[1].severity, Severity::Error);
        assert_eq!(issues[1].quickfixes[0].replacement, "}");
        assert_eq!(diagnose("print('ok')\n", "python"), Vec::new());
        assert_eq!(diagnose("let x = [1, 2];\n", "javascript"), Vec::new());
    }

    #[test]
    fn parses_lsp_publish_diagnostics_and_rustc_json_and_text() {
        let lsp_msg = br#"{"jsonrpc":"2.0","method":"textDocument/publishDiagnostics","params":{"uri":"file://src/lib.rs","diagnostics":[{"range":{"start":{"line":3,"character":4},"end":{"line":3,"character":9}},"severity":1,"code":"E0425","source":"rust-analyzer","message":"cannot find value `foo`"}]}}"#;
        let (path, diags) = parse_publish_diagnostics(lsp_msg).unwrap();
        assert_eq!(path, "src/lib.rs");
        assert_eq!(diags[0].line, 3);
        assert_eq!(diags[0].character, 4);
        assert_eq!(diags[0].end_character, 9);
        assert_eq!(diags[0].severity, Severity::Error);
        assert_eq!(diags[0].code.as_deref(), Some("E0425"));

        let rustc_json = r#"{"reason":"compiler-message","message":{"level":"warning","message":"variable does not need to be mutable","code":{"code":"unused_mut"},"spans":[{"file_name":"crates/demo/src/main.rs","line_start":2,"column_start":9,"column_end":13,"is_primary":true}],"children":[{"message":"remove this `mut`","spans":[{"file_name":"crates/demo/src/main.rs","line_start":2,"column_start":9,"column_end":13,"suggested_replacement":"","suggestion_applicability":"MachineApplicable"}]}]}}"#;
        let parsed = parse_compiler_diagnostics(rustc_json);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "crates/demo/src/main.rs");
        assert_eq!(parsed[0].1.severity, Severity::Warning);
        assert_eq!(parsed[0].1.line, 1);
        assert_eq!(parsed[0].1.quickfixes[0].title, "remove this `mut`");

        let text = "error[E0308]: mismatched types\n  --> apps/git/src/main.rs:10:7\n";
        let tparsed = parse_compiler_diagnostics(text);
        assert_eq!(tparsed.len(), 1);
        assert_eq!(tparsed[0].0, "apps/git/src/main.rs");
        assert_eq!(tparsed[0].1.line, 9);
        assert_eq!(tparsed[0].1.character, 6);
        assert_eq!(tparsed[0].1.code.as_deref(), Some("E0308"));
    }

    #[test]
    fn completion_respects_prefix_and_utf16_position() {
        let text = "// 🦀\nfn main() {\n  ret\n}";
        let at = offset_at_position(text, 2, 5).unwrap();
        let (start, items) = complete(text, "rust", at);
        assert_eq!(&text[start..at], "ret");
        assert_eq!(items, ["return"]);
        assert_eq!(offset_at_position(text, 0, 4), None);
        assert!(complete(text, "rust", text.len() + 1).1.is_empty());
    }

    #[test]
    fn completion_offers_unique_same_file_declarations() {
        for (text, language, want) in [
            ("fn helper() {}\nfn helper() {}\nhel", "rust", "helper"),
            ("def helper():\n    pass\nhel", "python", "helper"),
            ("function helper() {}\nhel", "javascript", "helper"),
        ] {
            let (start, items) = complete(text, language, text.len());
            assert_eq!(&text[start..], "hel");
            assert_eq!(items, [want]);
        }
        let comment = "// fn hidden() {}\nhid";
        assert!(complete(comment, "rust", comment.len()).1.is_empty());
    }

    #[test]
    fn outline_bounds_and_recognizes_declaration_heads() {
        assert_eq!(
            symbols("// fn fake() {}\npub fn real() {}\npub(crate) struct Thing;\npub const MAX_N: usize = 4;\n", "rust")
                .iter()
                .map(|s| (&*s.name, s.line, s.kind))
                .collect::<Vec<_>>(),
            [("real", 1, 12), ("Thing", 2, 23), ("MAX_N", 3, 13)]
        );
        assert_eq!(
            symbols("  async def fetch():\n    pass\nclass Client:\n", "python")
                .iter()
                .map(|s| (&*s.name, s.character))
                .collect::<Vec<_>>(),
            [("fetch", 12), ("Client", 6)]
        );
        assert_eq!(symbols("export function go() {}\n", "javascript")[0].name, "go");
        assert!(symbols("fn x() {}\n".repeat(140).as_str(), "rust").len() == 128);
    }

    #[test]
    fn definition_requires_one_same_file_declaration() {
        let text = "// 🦀\nfn helper() {}\nfn main() { helper(); }\n";
        let at = text.rfind("helper();").unwrap() + 3;
        let symbol = definition(text, "rust", at).unwrap();
        assert_eq!((symbol.name.as_str(), symbol.line), ("helper", 1));
        assert_eq!(definition(text, "rust", text.len() + 1), None);
        assert_eq!(definition(text, "python", at), None);
        let ambiguous = "fn helper() {}\nfn helper() {}\nhelper();";
        assert_eq!(definition(ambiguous, "rust", ambiguous.rfind("helper();").unwrap() + 2), None);
    }

    #[test]
    fn hover_requires_a_unique_declaration_in_the_snapshot() {
        for (text, language, want) in [
            ("fn helper() {}\nhelper();", "rust", "Function helper at line 1"),
            ("class Client:\n    pass\nClient", "python", "Type Client at line 1"),
            ("function run() {}\nrun()", "javascript", "Function run at line 1"),
        ] {
            let at = text.rfind('\n').unwrap() + 2;
            assert_eq!(hover(text, language, at).as_deref(), Some(want));
        }
        let ambiguous = "fn helper() {}\nfn helper() {}\nhelper();";
        assert_eq!(hover(ambiguous, "rust", ambiguous.len() - 4), None);
    }

    #[test]
    fn json_string_parser_survives_invalid_or_truncated_utf8_before_quote() {
        let msg = b"{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{\"uri\":\"file://a.rs\",\"diagnostics\":[{\"range\":{\"start\":{\"line\":0,\"character\":0}},\"severity\":1,\"message\":\"bad\x80\"}]}}";
        let (path, diags) = parse_publish_diagnostics(msg).unwrap();
        assert_eq!(path, "a.rs");
        assert_eq!(diags[0].message, "bad\u{FFFD}");

        let msg_trunc = b"{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{\"uri\":\"file://a.rs\",\"diagnostics\":[{\"range\":{\"start\":{\"line\":0,\"character\":0}},\"severity\":1,\"message\":\"bad\xc3\"}]}}";
        let (_, diags_trunc) = parse_publish_diagnostics(msg_trunc).unwrap();
        assert_eq!(diags_trunc[0].message, "bad\u{FFFD}");
    }
}
