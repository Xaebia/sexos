// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` + `alloc` pure-Rust safe Thompson NFA (PikeVM) linear-time RegExp engine.
//!
//! Guarantees `O(N * M)` worst-case matching time (where `N` is input length and `M` is
//! compiled NFA instruction count) with **zero catastrophic backtracking** even on
//! adversarial patterns such as `(a+)+b` against long runs of `'a'`.
//!
//! Supported syntax & features:
//! - Flags (`RegExpFlags`): `i` (ignoreCase), `m` (multiline), `g` (global), `s` (dotAll).
//! - Literals and escapes (`\\`, `\.`, `\n`, `\r`, `\t`, `\f`, `\v`, `\0`, `\xHH`, etc.).
//! - Wildcard `.` (respecting `s` / `dotAll`).
//! - Anchors `^`, `$` (respecting `m` / `multiline`), word boundaries `\b`, `\B`.
//! - Character classes `[a-z]`, negated `[^...]`, and shorthand classes `\d`/`\D`, `\w`/`\W`, `\s`/`\S`.
//! - Alternation `|`, grouping `(...)` (capturing) and `(?:...)` (non-capturing).
//! - Greedy and lazy quantifiers: `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`, `*?`, `+?`, `??`, `{m,n}?`.
//! - Submatch capture groups (`RegExpMatch`) and replacement (`replace`, `replace_all`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Upper bound on compiled NFA instructions to prevent memory exhaustion on
/// pathological bounded quantifiers like `a{1000000}`.
const MAX_NFA_INSTS: usize = 65_536;

/// Upper bound on nesting depth during pattern parsing.
const MAX_PARSE_DEPTH: usize = 128;

/// Errors returned when compiling an invalid or oversized regular expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegExpError {
    /// Unknown flag character in flags string.
    InvalidFlag(char),
    /// Unmatched `(` without closing `)`.
    UnclosedGroup,
    /// Unexpected closing `)`.
    UnmatchedParen,
    /// Unclosed character class `[...]`.
    UnclosedClass,
    /// Invalid range inside character class (e.g., `[z-a]`).
    InvalidClassRange,
    /// Quantifier applied to nothing (e.g., `*abc` or `|+`).
    NothingToRepeat,
    /// Invalid `{m,n}` quantifier syntax or `m > n`.
    InvalidQuantifier,
    /// Trailing backslash `\` with no escaped character.
    TrailingEscape,
    /// Pattern exceeds maximum nesting depth.
    NestingTooDeep,
    /// Compiled NFA exceeds [`MAX_NFA_INSTS`].
    PatternTooLarge,
}

/// ECMAScript RegExp flags (`i`, `m`, `g`, `s`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegExpFlags {
    /// `i`: case-insensitive matching.
    pub ignore_case: bool,
    /// `m`: `^` and `$` match start/end of each line.
    pub multiline: bool,
    /// `g`: global stateful matching (`exec` advances `last_index`).
    pub global: bool,
    /// `s`: `.` matches line terminators (`\n`, `\r`, `\u{2028}`, `\u{2029}`).
    pub dot_all: bool,
}

impl RegExpFlags {
    /// Parses a flags string containing any combination of `i`, `m`, `g`, `s`.
    pub fn parse(flags: &str) -> Result<Self, RegExpError> {
        let mut out = Self::default();
        for ch in flags.chars() {
            match ch {
                'i' => out.ignore_case = true,
                'm' => out.multiline = true,
                'g' => out.global = true,
                's' => out.dot_all = true,
                other => return Err(RegExpError::InvalidFlag(other)),
            }
        }
        Ok(out)
    }
}

/// A single match result with byte span and capturing group spans.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegExpMatch {
    /// Start byte offset of the full match in the input string.
    pub start: usize,
    /// End byte offset (exclusive) of the full match in the input string.
    pub end: usize,
    /// Capture group spans. Index `0` is always the full match `Some((start, end))`;
    /// indices `1..=group_count` correspond to parenthesized capturing groups `(...)`.
    pub captures: Vec<Option<(usize, usize)>>,
}

impl RegExpMatch {
    /// Returns the matched substring for the full match (group 0).
    pub fn as_str<'a>(&self, input: &'a str) -> &'a str {
        &input[self.start..self.end]
    }

    /// Returns the matched substring for capture group `index` (0 = full match).
    pub fn group<'a>(&self, input: &'a str, index: usize) -> Option<&'a str> {
        let (s, e) = (*self.captures.get(index)?)?;
        Some(&input[s..e])
    }
}

// ---------------------------------------------------------------------------
// Character class representation
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum ClassAtom {
    Range(char, char),
    Digit { negated: bool },
    Word { negated: bool },
    Space { negated: bool },
}

#[derive(Clone, Debug)]
struct CharClass {
    ascii_bits: [u64; 2],
    atoms: Vec<ClassAtom>,
    negated: bool,
    ignore_case: bool,
    can_match_non_ascii: bool,
}

impl CharClass {
    fn compile(atoms: Vec<ClassAtom>, negated: bool, ignore_case: bool) -> Self {
        let mut cls = Self {
            ascii_bits: [0, 0],
            atoms,
            negated,
            ignore_case,
            can_match_non_ascii: false,
        };
        for b in 0u8..128u8 {
            if cls.matches_slow(b as char) {
                cls.ascii_bits[(b >> 6) as usize] |= 1u64 << (b & 63);
            }
        }
        cls.can_match_non_ascii = cls.compute_can_match_non_ascii();
        cls
    }

    fn compute_can_match_non_ascii(&self) -> bool {
        if self.negated {
            return true;
        }
        for atom in &self.atoms {
            match *atom {
                ClassAtom::Digit { negated: true }
                | ClassAtom::Word { negated: true }
                | ClassAtom::Space { .. } => return true,
                ClassAtom::Digit { negated: false } | ClassAtom::Word { negated: false } => {}
                ClassAtom::Range(lo, hi) => {
                    if hi > '\x7F' {
                        return true;
                    }
                    if self.ignore_case
                        && (char_in_range_ci('\u{0131}', lo, hi)
                            || char_in_range_ci('\u{017F}', lo, hi)
                            || char_in_range_ci('\u{212A}', lo, hi))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn matches_ascii_byte(&self, b: u8) -> bool {
        debug_assert!(b < 128);
        (self.ascii_bits[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    #[inline]
    fn matches(&self, ch: char) -> bool {
        let code = ch as u32;
        if code < 128 {
            self.matches_ascii_byte(code as u8)
        } else if !self.can_match_non_ascii {
            false
        } else {
            self.matches_slow(ch)
        }
    }

    fn matches_slow(&self, ch: char) -> bool {
        let mut hit = false;
        for atom in &self.atoms {
            let m = match *atom {
                ClassAtom::Range(lo, hi) => {
                    if self.ignore_case {
                        char_in_range_ci(ch, lo, hi)
                    } else {
                        ch >= lo && ch <= hi
                    }
                }
                ClassAtom::Digit { negated } => ch.is_ascii_digit() ^ negated,
                ClassAtom::Word { negated } => is_word_char(ch) ^ negated,
                ClassAtom::Space { negated } => is_js_whitespace(ch) ^ negated,
            };
            if m {
                hit = true;
                break;
            }
        }
        hit ^ self.negated
    }
}

#[inline]
fn is_line_terminator(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

#[inline]
fn is_word_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

#[inline]
fn is_js_whitespace(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '\t' | '\n' | '\r' | '\x0B' | '\x0C' | '\u{00A0}' | '\u{FEFF}'
    ) || ch.is_whitespace()
}

#[inline]
fn chars_eq_ci(a: char, b: char) -> bool {
    if a == b {
        return true;
    }
    if a.is_ascii() && b.is_ascii() {
        return a.eq_ignore_ascii_case(&b);
    }
    a.to_lowercase().eq(b.to_lowercase())
}

#[inline]
fn char_in_range_ci(ch: char, lo: char, hi: char) -> bool {
    if ch >= lo && ch <= hi {
        return true;
    }
    if ch.is_ascii() && lo.is_ascii() && hi.is_ascii() {
        let lower = ch.to_ascii_lowercase();
        let upper = ch.to_ascii_uppercase();
        return (lower >= lo && lower <= hi) || (upper >= lo && upper <= hi);
    }
    let mut lower_it = ch.to_lowercase();
    if let Some(lc) = lower_it.next() {
        if lower_it.next().is_none() && lc >= lo && lc <= hi {
            return true;
        }
    }
    let mut upper_it = ch.to_uppercase();
    if let Some(uc) = upper_it.next() {
        if upper_it.next().is_none() && uc >= lo && uc <= hi {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// AST & recursive-descent parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Ast {
    Empty,
    Literal(char),
    Any,
    Class(CharClass),
    AssertStart,
    AssertEnd,
    AssertWordBoundary { negated: bool },
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Repeat {
        expr: alloc::boxed::Box<Ast>,
        min: usize,
        max: Option<usize>,
        greedy: bool,
    },
    Group {
        index: Option<usize>,
        expr: alloc::boxed::Box<Ast>,
    },
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    flags: RegExpFlags,
    group_count: usize,
    depth: usize,
    _marker: core::marker::PhantomData<&'a str>,
}

impl<'a> Parser<'a> {
    fn new(pattern: &'a str, flags: RegExpFlags) -> Self {
        Self {
            chars: pattern.chars().collect(),
            pos: 0,
            flags,
            group_count: 0,
            depth: 0,
            _marker: core::marker::PhantomData,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.chars.get(self.pos).copied()?;
        self.pos += 1;
        Some(ch)
    }

    fn parse(mut self) -> Result<(Ast, usize), RegExpError> {
        let ast = self.parse_alt()?;
        if self.pos < self.chars.len() {
            return Err(RegExpError::UnmatchedParen);
        }
        Ok((ast, self.group_count))
    }

    fn parse_alt(&mut self) -> Result<Ast, RegExpError> {
        let mut branches = Vec::new();
        branches.push(self.parse_concat()?);
        while self.peek() == Some('|') {
            self.bump();
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Ast::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<Ast, RegExpError> {
        let mut items = Vec::new();
        while let Some(ch) = self.peek() {
            if ch == '|' || ch == ')' {
                break;
            }
            items.push(self.parse_quantified()?);
        }
        match items.len() {
            0 => Ok(Ast::Empty),
            1 => Ok(items.pop().unwrap()),
            _ => Ok(Ast::Concat(items)),
        }
    }

    fn parse_quantified(&mut self) -> Result<Ast, RegExpError> {
        let atom = self.parse_atom()?;
        let mut node = atom;
        while let Some(ch) = self.peek() {
            let (min, max) = match ch {
                '*' => {
                    self.bump();
                    (0, None)
                }
                '+' => {
                    self.bump();
                    (1, None)
                }
                '?' => {
                    self.bump();
                    (0, Some(1))
                }
                '{' => {
                    if let Some(bounds) = self.try_parse_brace_quantifier()? {
                        bounds
                    } else {
                        break;
                    }
                }
                _ => break,
            };
            let greedy = if self.peek() == Some('?') {
                self.bump();
                false
            } else {
                true
            };
            node = Ast::Repeat {
                expr: alloc::boxed::Box::new(node),
                min,
                max,
                greedy,
            };
        }
        Ok(node)
    }

    fn try_parse_brace_quantifier(&mut self) -> Result<Option<(usize, Option<usize>)>, RegExpError> {
        let saved = self.pos;
        if self.bump() != Some('{') {
            return Ok(None);
        }
        let min = match self.parse_uint() {
            Some(v) => v,
            None => {
                self.pos = saved;
                return Ok(None);
            }
        };
        let max = match self.peek() {
            Some('}') => {
                self.bump();
                Some(min)
            }
            Some(',') => {
                self.bump();
                if self.peek() == Some('}') {
                    self.bump();
                    None
                } else {
                    let hi = match self.parse_uint() {
                        Some(v) => v,
                        None => {
                            self.pos = saved;
                            return Ok(None);
                        }
                    };
                    if self.bump() != Some('}') {
                        self.pos = saved;
                        return Ok(None);
                    }
                    if hi < min {
                        return Err(RegExpError::InvalidQuantifier);
                    }
                    Some(hi)
                }
            }
            _ => {
                self.pos = saved;
                return Ok(None);
            }
        };
        Ok(Some((min, max)))
    }

    fn parse_uint(&mut self) -> Option<usize> {
        let start = self.pos;
        let mut val: usize = 0;
        while let Some(ch) = self.peek() {
            if let Some(d) = ch.to_digit(10) {
                val = val.saturating_mul(10).saturating_add(d as usize);
                self.bump();
            } else {
                break;
            }
        }
        if self.pos == start {
            None
        } else {
            Some(val)
        }
    }

    fn parse_atom(&mut self) -> Result<Ast, RegExpError> {
        let ch = match self.bump() {
            Some(c) => c,
            None => return Ok(Ast::Empty),
        };
        match ch {
            '.' => Ok(Ast::Any),
            '^' => Ok(Ast::AssertStart),
            '$' => Ok(Ast::AssertEnd),
            '*' | '+' | '?' => Err(RegExpError::NothingToRepeat),
            '(' => {
                self.depth += 1;
                if self.depth > MAX_PARSE_DEPTH {
                    return Err(RegExpError::NestingTooDeep);
                }
                let index = if self.peek() == Some('?')
                    && self.chars.get(self.pos + 1).copied() == Some(':')
                {
                    self.pos += 2;
                    None
                } else {
                    self.group_count += 1;
                    Some(self.group_count)
                };
                let expr = self.parse_alt()?;
                if self.bump() != Some(')') {
                    return Err(RegExpError::UnclosedGroup);
                }
                self.depth -= 1;
                Ok(Ast::Group {
                    index,
                    expr: alloc::boxed::Box::new(expr),
                })
            }
            '[' => self.parse_class(),
            '\\' => self.parse_escape(),
            other => Ok(Ast::Literal(other)),
        }
    }

    fn parse_escape(&mut self) -> Result<Ast, RegExpError> {
        let ch = self.bump().ok_or(RegExpError::TrailingEscape)?;
        match ch {
            'd' => Ok(Ast::Class(CharClass::compile(
                vec![ClassAtom::Digit { negated: false }],
                false,
                false,
            ))),
            'D' => Ok(Ast::Class(CharClass::compile(
                vec![ClassAtom::Digit { negated: true }],
                false,
                false,
            ))),
            'w' => Ok(Ast::Class(CharClass::compile(
                vec![ClassAtom::Word { negated: false }],
                false,
                false,
            ))),
            'W' => Ok(Ast::Class(CharClass::compile(
                vec![ClassAtom::Word { negated: true }],
                false,
                false,
            ))),
            's' => Ok(Ast::Class(CharClass::compile(
                vec![ClassAtom::Space { negated: false }],
                false,
                false,
            ))),
            'S' => Ok(Ast::Class(CharClass::compile(
                vec![ClassAtom::Space { negated: true }],
                false,
                false,
            ))),
            'b' => Ok(Ast::AssertWordBoundary { negated: false }),
            'B' => Ok(Ast::AssertWordBoundary { negated: true }),
            other => Ok(Ast::Literal(self.decode_escaped_char(other))),
        }
    }

    fn decode_escaped_char(&mut self, ch: char) -> char {
        match ch {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'f' => '\x0C',
            'v' => '\x0B',
            '0' => '\0',
            'x' => {
                if let Some(c) = self.try_parse_hex(2) {
                    c
                } else {
                    'x'
                }
            }
            'u' => {
                if let Some(c) = self.try_parse_hex(4) {
                    c
                } else {
                    'u'
                }
            }
            other => other,
        }
    }

    fn try_parse_hex(&mut self, digits: usize) -> Option<char> {
        if self.pos + digits > self.chars.len() {
            return None;
        }
        let mut val: u32 = 0;
        for i in 0..digits {
            let d = self.chars[self.pos + i].to_digit(16)?;
            val = (val << 4) | d;
        }
        let c = char::from_u32(val)?;
        self.pos += digits;
        Some(c)
    }

    fn parse_class(&mut self) -> Result<Ast, RegExpError> {
        let negated = if self.peek() == Some('^') {
            self.bump();
            true
        } else {
            false
        };
        let mut atoms = Vec::new();
        let mut first = true;
        loop {
            let ch = self.bump().ok_or(RegExpError::UnclosedClass)?;
            if ch == ']' && !first {
                break;
            }
            first = false;
            let item = if ch == '\\' {
                let esc = self.bump().ok_or(RegExpError::TrailingEscape)?;
                match esc {
                    'd' => {
                        atoms.push(ClassAtom::Digit { negated: false });
                        continue;
                    }
                    'D' => {
                        atoms.push(ClassAtom::Digit { negated: true });
                        continue;
                    }
                    'w' => {
                        atoms.push(ClassAtom::Word { negated: false });
                        continue;
                    }
                    'W' => {
                        atoms.push(ClassAtom::Word { negated: true });
                        continue;
                    }
                    's' => {
                        atoms.push(ClassAtom::Space { negated: false });
                        continue;
                    }
                    'S' => {
                        atoms.push(ClassAtom::Space { negated: true });
                        continue;
                    }
                    other => self.decode_escaped_char(other),
                }
            } else {
                ch
            };

            if self.peek() == Some('-') && self.chars.get(self.pos + 1).copied() != Some(']') {
                self.bump(); // consume '-'
                let end_raw = self.bump().ok_or(RegExpError::UnclosedClass)?;
                let end_ch = if end_raw == '\\' {
                    let esc = self.bump().ok_or(RegExpError::TrailingEscape)?;
                    self.decode_escaped_char(esc)
                } else {
                    end_raw
                };
                if end_ch < item {
                    return Err(RegExpError::InvalidClassRange);
                }
                atoms.push(ClassAtom::Range(item, end_ch));
            } else {
                atoms.push(ClassAtom::Range(item, item));
            }
        }
        Ok(Ast::Class(CharClass::compile(
            atoms,
            negated,
            self.flags.ignore_case,
        )))
    }
}

// ---------------------------------------------------------------------------
// Thompson NFA bytecode compiler & compile-time prefilter analysis
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Inst {
    Char { ch: char, ignore_case: bool },
    Any { dot_all: bool },
    Class(u32),
    AssertStart { multiline: bool },
    AssertEnd { multiline: bool },
    AssertWordBoundary { negated: bool },
    Jmp(u32),
    /// Ordered split: `first` has higher priority than `second`.
    Split(u32, u32),
    /// Save current byte offset into capture slot.
    Save(u32),
    /// Accepting state.
    Match,
}

#[derive(Clone, Debug)]
enum PrefixFilter {
    None,
    /// Pure literal pattern with no assertions, no captures, and unanchored start.
    ExactLiteral { bytes: Vec<u8>, ignore_case: bool },
    /// Every match starts with this exact byte sequence (`len >= 2`).
    Literal { bytes: Vec<u8>, ignore_case: bool },
    /// Every match starts with this single byte.
    First1(u8),
    /// Every match starts with one of these two bytes.
    First2(u8, u8),
    /// Every match starts with one of these three bytes.
    First3(u8, u8, u8),
    /// Every match starts with an ASCII byte in `lo..=hi` (inclusive, `lo <= hi < 0x80`).
    AsciiRange(u8, u8),
    /// Every match starts with a byte `b` in `[u64; 4]` (continuation bytes `0x80..=0xBF` always 0).
    Bitmap([u64; 4]),
}

#[inline]
fn swar_has_zero_raw(v: u64) -> u64 {
    v.wrapping_sub(0x0101_0101_0101_0101) & !v
}

#[inline]
fn swar_splat(b: u8) -> u64 {
    0x0101_0101_0101_0101u64 * (b as u64)
}

#[inline]
fn swar_eq_ci_raw(w: u64, b: u8) -> u64 {
    if b.is_ascii_alphabetic() {
        let lo = b | 0x20;
        let v = (w | 0x2020_2020_2020_2020) ^ swar_splat(lo);
        swar_has_zero_raw(v)
    } else {
        swar_has_zero_raw(w ^ swar_splat(b))
    }
}

fn swar_find_byte1(haystack: &[u8], mut pos: usize, b0: u8) -> Option<usize> {
    let splat0 = swar_splat(b0);
    while pos + 8 <= haystack.len() {
        let w = u64::from_le_bytes(haystack[pos..pos + 8].try_into().unwrap());
        let hit = swar_has_zero_raw(w ^ splat0) & 0x8080_8080_8080_8080;
        if hit != 0 {
            return Some(pos + ((hit.trailing_zeros() >> 3) as usize));
        }
        pos += 8;
    }
    while pos < haystack.len() {
        if haystack[pos] == b0 {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

fn swar_find_byte2(haystack: &[u8], mut pos: usize, b0: u8, b1: u8) -> Option<usize> {
    let s0 = swar_splat(b0);
    let s1 = swar_splat(b1);
    while pos + 8 <= haystack.len() {
        let w = u64::from_le_bytes(haystack[pos..pos + 8].try_into().unwrap());
        let hit = (swar_has_zero_raw(w ^ s0) | swar_has_zero_raw(w ^ s1)) & 0x8080_8080_8080_8080;
        if hit != 0 {
            return Some(pos + ((hit.trailing_zeros() >> 3) as usize));
        }
        pos += 8;
    }
    while pos < haystack.len() {
        let b = haystack[pos];
        if b == b0 || b == b1 {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

fn swar_find_byte3(haystack: &[u8], mut pos: usize, b0: u8, b1: u8, b2: u8) -> Option<usize> {
    let s0 = swar_splat(b0);
    let s1 = swar_splat(b1);
    let s2 = swar_splat(b2);
    while pos + 8 <= haystack.len() {
        let w = u64::from_le_bytes(haystack[pos..pos + 8].try_into().unwrap());
        let hit = (swar_has_zero_raw(w ^ s0)
            | swar_has_zero_raw(w ^ s1)
            | swar_has_zero_raw(w ^ s2))
            & 0x8080_8080_8080_8080;
        if hit != 0 {
            return Some(pos + ((hit.trailing_zeros() >> 3) as usize));
        }
        pos += 8;
    }
    while pos < haystack.len() {
        let b = haystack[pos];
        if b == b0 || b == b1 || b == b2 {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

fn swar_find_ascii_range(haystack: &[u8], mut pos: usize, lo: u8, hi: u8) -> Option<usize> {
    debug_assert!(lo <= hi && hi < 128);
    let add_lo = swar_splat(128 - lo);
    let add_hi = swar_splat(127 - hi);
    while pos + 8 <= haystack.len() {
        let w = u64::from_le_bytes(haystack[pos..pos + 8].try_into().unwrap());
        let low7 = w & 0x7F7F_7F7F_7F7F_7F7F;
        let ge_lo = low7.wrapping_add(add_lo);
        let gt_hi = low7.wrapping_add(add_hi);
        let hit = ge_lo & !gt_hi & !w & 0x8080_8080_8080_8080;
        if hit != 0 {
            return Some(pos + ((hit.trailing_zeros() >> 3) as usize));
        }
        pos += 8;
    }
    while pos < haystack.len() {
        let b = haystack[pos];
        if b >= lo && b <= hi {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

fn swar_find_bitmap(haystack: &[u8], mut pos: usize, bits: &[u64; 4]) -> Option<usize> {
    let [w0, w1, w2, w3] = *bits;
    let table = [w0, w1, w2, w3];
    while pos + 8 <= haystack.len() {
        let chunk = &haystack[pos..pos + 8];
        let m0 = (table[(chunk[0] >> 6) as usize] >> (chunk[0] & 63)) & 1;
        let m1 = (table[(chunk[1] >> 6) as usize] >> (chunk[1] & 63)) & 1;
        let m2 = (table[(chunk[2] >> 6) as usize] >> (chunk[2] & 63)) & 1;
        let m3 = (table[(chunk[3] >> 6) as usize] >> (chunk[3] & 63)) & 1;
        let m4 = (table[(chunk[4] >> 6) as usize] >> (chunk[4] & 63)) & 1;
        let m5 = (table[(chunk[5] >> 6) as usize] >> (chunk[5] & 63)) & 1;
        let m6 = (table[(chunk[6] >> 6) as usize] >> (chunk[6] & 63)) & 1;
        let m7 = (table[(chunk[7] >> 6) as usize] >> (chunk[7] & 63)) & 1;
        if (m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7) != 0 {
            if m0 != 0 {
                return Some(pos);
            }
            if m1 != 0 {
                return Some(pos + 1);
            }
            if m2 != 0 {
                return Some(pos + 2);
            }
            if m3 != 0 {
                return Some(pos + 3);
            }
            if m4 != 0 {
                return Some(pos + 4);
            }
            if m5 != 0 {
                return Some(pos + 5);
            }
            if m6 != 0 {
                return Some(pos + 6);
            }
            return Some(pos + 7);
        }
        pos += 8;
    }
    while pos < haystack.len() {
        let b = haystack[pos];
        if ((table[(b >> 6) as usize] >> (b & 63)) & 1) != 0 {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

fn swar_find_literal(
    haystack: &[u8],
    mut pos: usize,
    needle: &[u8],
    ignore_case: bool,
) -> Option<usize> {
    let n = needle.len();
    if n == 0 {
        return Some(pos);
    }
    if pos + n > haystack.len() {
        return None;
    }
    if n == 1 {
        let b0 = needle[0];
        if ignore_case && b0.is_ascii_alphabetic() {
            return swar_find_byte2(haystack, pos, b0.to_ascii_lowercase(), b0.to_ascii_uppercase());
        }
        return swar_find_byte1(haystack, pos, b0);
    }

    let last_off = n - 1;
    let b0 = needle[0];
    let blast = needle[last_off];
    let end = haystack.len() - n + 1;

    if !ignore_case {
        let s0 = swar_splat(b0);
        let slast = swar_splat(blast);
        while pos + 8 <= end {
            let w0 = u64::from_le_bytes(haystack[pos..pos + 8].try_into().unwrap());
            let w1 = u64::from_le_bytes(
                haystack[pos + last_off..pos + last_off + 8].try_into().unwrap(),
            );
            let mut hit = (swar_has_zero_raw(w0 ^ s0) & swar_has_zero_raw(w1 ^ slast))
                & 0x8080_8080_8080_8080;
            while hit != 0 {
                let lane = (hit.trailing_zeros() >> 3) as usize;
                let cand = pos + lane;
                if &haystack[cand..cand + n] == needle {
                    return Some(cand);
                }
                hit &= hit - 1;
            }
            pos += 8;
        }
        while pos < end {
            if haystack[pos] == b0
                && haystack[pos + last_off] == blast
                && &haystack[pos..pos + n] == needle
            {
                return Some(pos);
            }
            pos += 1;
        }
    } else {
        while pos + 8 <= end {
            let w0 = u64::from_le_bytes(haystack[pos..pos + 8].try_into().unwrap());
            let w1 = u64::from_le_bytes(
                haystack[pos + last_off..pos + last_off + 8].try_into().unwrap(),
            );
            let mut hit = (swar_eq_ci_raw(w0, b0) & swar_eq_ci_raw(w1, blast))
                & 0x8080_8080_8080_8080;
            while hit != 0 {
                let lane = (hit.trailing_zeros() >> 3) as usize;
                let cand = pos + lane;
                if haystack[cand..cand + n].eq_ignore_ascii_case(needle) {
                    return Some(cand);
                }
                hit &= hit - 1;
            }
            pos += 8;
        }
        while pos < end {
            if haystack[pos].eq_ignore_ascii_case(&b0)
                && haystack[pos + last_off].eq_ignore_ascii_case(&blast)
                && haystack[pos..pos + n].eq_ignore_ascii_case(needle)
            {
                return Some(pos);
            }
            pos += 1;
        }
    }
    None
}

impl PrefixFilter {
    #[inline]
    fn is_active(&self) -> bool {
        !matches!(self, PrefixFilter::None)
    }

    #[inline]
    fn find(&self, haystack: &[u8], from: usize) -> Option<usize> {
        match self {
            PrefixFilter::None => Some(from),
            PrefixFilter::ExactLiteral { bytes, ignore_case }
            | PrefixFilter::Literal { bytes, ignore_case } => {
                swar_find_literal(haystack, from, bytes, *ignore_case)
            }
            PrefixFilter::First1(b0) => swar_find_byte1(haystack, from, *b0),
            PrefixFilter::First2(b0, b1) => swar_find_byte2(haystack, from, *b0, *b1),
            PrefixFilter::First3(b0, b1, b2) => swar_find_byte3(haystack, from, *b0, *b1, *b2),
            PrefixFilter::AsciiRange(lo, hi) => swar_find_ascii_range(haystack, from, *lo, *hi),
            PrefixFilter::Bitmap(bits) => swar_find_bitmap(haystack, from, bits),
        }
    }
}

fn ast_is_pure_empty(ast: &Ast) -> bool {
    match ast {
        Ast::Empty => true,
        Ast::Group { expr, .. } => ast_is_pure_empty(expr),
        Ast::Concat(items) => items.iter().all(ast_is_pure_empty),
        Ast::Alt(branches) => !branches.is_empty() && branches.iter().all(ast_is_pure_empty),
        Ast::Repeat { expr, max, .. } => *max == Some(0) || ast_is_pure_empty(expr),
        _ => false,
    }
}

fn ast_starts_with_anchor(ast: &Ast) -> bool {
    match ast {
        Ast::AssertStart => true,
        Ast::Group { expr, .. } => ast_starts_with_anchor(expr),
        Ast::Concat(items) => {
            for item in items {
                if ast_starts_with_anchor(item) {
                    return true;
                }
                if !ast_is_pure_empty(item) {
                    return false;
                }
            }
            false
        }
        Ast::Alt(branches) => !branches.is_empty() && branches.iter().all(ast_starts_with_anchor),
        Ast::Repeat { expr, min, .. } => *min >= 1 && ast_starts_with_anchor(expr),
        _ => false,
    }
}

#[inline]
fn set_bit(bits: &mut [u64; 4], b: u8) {
    bits[(b >> 6) as usize] |= 1u64 << (b & 63);
}

#[inline]
fn set_utf8_lead_bytes(bits: &mut [u64; 4]) {
    for b in 0xC2u8..=0xF4u8 {
        set_bit(bits, b);
    }
}

#[inline]
fn is_safe_ascii_ci_char(ch: char) -> bool {
    ch.is_ascii() && ch != 'k' && ch != 'K'
}

fn try_extract_exact_literal(ast: &Ast, flags: RegExpFlags, out: &mut Vec<u8>) -> bool {
    match ast {
        Ast::Empty => true,
        Ast::Literal(ch) => {
            if flags.ignore_case {
                if is_safe_ascii_ci_char(*ch) {
                    out.push(*ch as u8);
                    true
                } else {
                    false
                }
            } else {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                out.extend_from_slice(s.as_bytes());
                true
            }
        }
        Ast::Group { index: None, expr } => try_extract_exact_literal(expr, flags, out),
        Ast::Concat(items) => items
            .iter()
            .all(|item| try_extract_exact_literal(item, flags, out)),
        Ast::Repeat { max: Some(0), .. } => true,
        _ => false,
    }
}

fn collect_prefix_literal(ast: &Ast, flags: RegExpFlags, out: &mut Vec<u8>, done: &mut bool) {
    if *done {
        return;
    }
    match ast {
        Ast::Empty => {}
        Ast::AssertStart | Ast::AssertEnd | Ast::AssertWordBoundary { .. } => {
            if !out.is_empty() {
                *done = true;
            }
        }
        Ast::Literal(ch) => {
            if flags.ignore_case {
                if is_safe_ascii_ci_char(*ch) {
                    out.push(*ch as u8);
                } else {
                    *done = true;
                }
            } else {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                out.extend_from_slice(s.as_bytes());
            }
        }
        Ast::Group { expr, .. } => collect_prefix_literal(expr, flags, out, done),
        Ast::Concat(items) => {
            for item in items {
                collect_prefix_literal(item, flags, out, done);
                if *done {
                    break;
                }
            }
        }
        Ast::Repeat { expr, min, max, .. } => {
            if *max == Some(0) {
                return;
            }
            if *min == 0 {
                *done = true;
                return;
            }
            if *max == Some(*min) {
                for _ in 0..*min {
                    collect_prefix_literal(expr, flags, out, done);
                    if *done || out.len() >= 64 {
                        *done = true;
                        break;
                    }
                }
            } else {
                collect_prefix_literal(expr, flags, out, done);
                *done = true;
            }
        }
        Ast::Any | Ast::Class(_) | Ast::Alt(_) => {
            *done = true;
        }
    }
}

fn extract_first_bytes(ast: &Ast, flags: RegExpFlags) -> (bool, [u64; 4]) {
    match ast {
        Ast::Empty
        | Ast::AssertStart
        | Ast::AssertEnd
        | Ast::AssertWordBoundary { .. } => (true, [0u64; 4]),
        Ast::Literal(ch) => {
            let mut bits = [0u64; 4];
            if !flags.ignore_case {
                let mut buf = [0u8; 4];
                let b0 = ch.encode_utf8(&mut buf).as_bytes()[0];
                set_bit(&mut bits, b0);
            } else if ch.is_ascii() {
                let b = *ch as u8;
                set_bit(&mut bits, b.to_ascii_lowercase());
                set_bit(&mut bits, b.to_ascii_uppercase());
                if b == b'k' || b == b'K' {
                    set_bit(&mut bits, 0xE2);
                }
            } else if *ch == '\u{212A}' {
                set_bit(&mut bits, b'k');
                set_bit(&mut bits, b'K');
                set_bit(&mut bits, 0xE2);
            } else {
                set_utf8_lead_bytes(&mut bits);
            }
            (false, bits)
        }
        Ast::Any => {
            let mut bits = [!0u64; 4];
            bits[2] = 0;
            bits[3] = 0;
            set_utf8_lead_bytes(&mut bits);
            if !flags.dot_all {
                bits[0] &= !(1u64 << b'\n');
                bits[0] &= !(1u64 << b'\r');
            }
            (false, bits)
        }
        Ast::Class(cls) => {
            let mut bits = [cls.ascii_bits[0], cls.ascii_bits[1], 0, 0];
            if cls.can_match_non_ascii {
                set_utf8_lead_bytes(&mut bits);
            }
            (false, bits)
        }
        Ast::Group { expr, .. } => extract_first_bytes(expr, flags),
        Ast::Concat(items) => {
            let mut bits = [0u64; 4];
            let mut all_nullable = true;
            for item in items {
                let (n, f) = extract_first_bytes(item, flags);
                for i in 0..4 {
                    bits[i] |= f[i];
                }
                if !n {
                    all_nullable = false;
                    break;
                }
            }
            (all_nullable, bits)
        }
        Ast::Alt(branches) => {
            if branches.is_empty() {
                return (true, [0u64; 4]);
            }
            let mut bits = [0u64; 4];
            let mut any_nullable = false;
            for b in branches {
                let (n, f) = extract_first_bytes(b, flags);
                any_nullable |= n;
                for i in 0..4 {
                    bits[i] |= f[i];
                }
            }
            (any_nullable, bits)
        }
        Ast::Repeat { expr, min, max, .. } => {
            if *max == Some(0) {
                return (true, [0u64; 4]);
            }
            let (n, f) = extract_first_bytes(expr, flags);
            ((*min == 0) || n, f)
        }
    }
}

fn build_prefix_filter(
    ast: &Ast,
    flags: RegExpFlags,
    group_count: usize,
    has_assertions: bool,
    anchored_start: bool,
) -> PrefixFilter {
    if !has_assertions && group_count == 0 && !anchored_start {
        let mut exact = Vec::new();
        if try_extract_exact_literal(ast, flags, &mut exact) && !exact.is_empty() {
            return PrefixFilter::ExactLiteral {
                bytes: exact,
                ignore_case: flags.ignore_case,
            };
        }
    }

    let (nullable, first) = extract_first_bytes(ast, flags);
    if nullable {
        return PrefixFilter::None;
    }

    let mut prefix_lit = Vec::new();
    let mut done = false;
    collect_prefix_literal(ast, flags, &mut prefix_lit, &mut done);
    if prefix_lit.len() >= 2 {
        return PrefixFilter::Literal {
            bytes: prefix_lit,
            ignore_case: flags.ignore_case,
        };
    }

    let popcnt: u32 = first.iter().map(|w| w.count_ones()).sum();
    if popcnt == 0 || popcnt >= 160 {
        return PrefixFilter::None;
    }

    if popcnt <= 3 {
        let mut found = [0u8; 3];
        let mut idx = 0;
        for (w_idx, &w_val) in first.iter().enumerate() {
            let mut w = w_val;
            while w != 0 {
                let b = (w_idx * 64 + w.trailing_zeros() as usize) as u8;
                found[idx] = b;
                idx += 1;
                w &= w - 1;
            }
        }
        return match popcnt {
            1 => PrefixFilter::First1(found[0]),
            2 => PrefixFilter::First2(found[0], found[1]),
            3 => PrefixFilter::First3(found[0], found[1], found[2]),
            _ => PrefixFilter::None,
        };
    }

    if first[2] == 0 && first[3] == 0 {
        // Check if pure ASCII contiguous range [lo..=hi].
        let mut lo: Option<u8> = None;
        let mut hi: u8 = 0;
        for w_idx in 0..2 {
            let w = first[w_idx];
            if w != 0 {
                let min_b = (w_idx * 64 + w.trailing_zeros() as usize) as u8;
                let max_b = (w_idx * 64 + (63 - w.leading_zeros() as usize)) as u8;
                if lo.is_none() {
                    lo = Some(min_b);
                }
                hi = max_b;
            }
        }
        if let Some(lo_b) = lo {
            if popcnt == (hi - lo_b) as u32 + 1 {
                return PrefixFilter::AsciiRange(lo_b, hi);
            }
        }
    }

    PrefixFilter::Bitmap(first)
}

struct Compiler {
    insts: Vec<Inst>,
    classes: Vec<CharClass>,
    flags: RegExpFlags,
    has_assertions: bool,
}

impl Compiler {
    fn new(flags: RegExpFlags) -> Self {
        Self {
            insts: Vec::new(),
            classes: Vec::new(),
            flags,
            has_assertions: false,
        }
    }

    fn emit(&mut self, inst: Inst) -> Result<u32, RegExpError> {
        if self.insts.len() >= MAX_NFA_INSTS {
            return Err(RegExpError::PatternTooLarge);
        }
        let idx = self.insts.len() as u32;
        self.insts.push(inst);
        Ok(idx)
    }

    fn compile_root(mut self, ast: &Ast) -> Result<(Vec<Inst>, Vec<CharClass>, bool), RegExpError> {
        // Wrap in lazy unanchored prefix `.*?` so PikeVM finds the leftmost-first
        // match in a single O(N * M) pass:
        //   0: Split(3, 1)
        //   1: Any { dot_all: true }
        //   2: Jmp(0)
        //   3: Save(0)
        //   ...pattern...
        //   Save(1)
        //   Match
        let prefix_split = self.emit(Inst::Split(3, 1))?;
        let _prefix_any = self.emit(Inst::Any { dot_all: true })?;
        let _prefix_jmp = self.emit(Inst::Jmp(prefix_split))?;
        self.emit(Inst::Save(0))?;
        self.compile_ast(ast)?;
        self.emit(Inst::Save(1))?;
        self.emit(Inst::Match)?;
        Ok((self.insts, self.classes, self.has_assertions))
    }

    fn compile_ast(&mut self, ast: &Ast) -> Result<(), RegExpError> {
        match ast {
            Ast::Empty => Ok(()),
            Ast::Literal(ch) => {
                self.emit(Inst::Char {
                    ch: *ch,
                    ignore_case: self.flags.ignore_case,
                })?;
                Ok(())
            }
            Ast::Any => {
                self.emit(Inst::Any {
                    dot_all: self.flags.dot_all,
                })?;
                Ok(())
            }
            Ast::Class(cls) => {
                let cls_idx = self.classes.len() as u32;
                self.classes.push(cls.clone());
                self.emit(Inst::Class(cls_idx))?;
                Ok(())
            }
            Ast::AssertStart => {
                self.has_assertions = true;
                self.emit(Inst::AssertStart {
                    multiline: self.flags.multiline,
                })?;
                Ok(())
            }
            Ast::AssertEnd => {
                self.has_assertions = true;
                self.emit(Inst::AssertEnd {
                    multiline: self.flags.multiline,
                })?;
                Ok(())
            }
            Ast::AssertWordBoundary { negated } => {
                self.has_assertions = true;
                self.emit(Inst::AssertWordBoundary { negated: *negated })?;
                Ok(())
            }
            Ast::Concat(items) => {
                for item in items {
                    self.compile_ast(item)?;
                }
                Ok(())
            }
            Ast::Alt(branches) => {
                if branches.is_empty() {
                    return Ok(());
                }
                if branches.len() == 1 {
                    return self.compile_ast(&branches[0]);
                }
                let mut end_jmps = Vec::with_capacity(branches.len() - 1);
                for (i, branch) in branches.iter().enumerate() {
                    let is_last = i + 1 == branches.len();
                    if !is_last {
                        let split_idx = self.emit(Inst::Split(0, 0))? as usize;
                        let branch_start = self.insts.len() as u32;
                        self.compile_ast(branch)?;
                        let jmp_idx = self.emit(Inst::Jmp(0))? as usize;
                        end_jmps.push(jmp_idx);
                        let next_branch = self.insts.len() as u32;
                        self.insts[split_idx] = Inst::Split(branch_start, next_branch);
                    } else {
                        self.compile_ast(branch)?;
                    }
                }
                let end = self.insts.len() as u32;
                for jmp_idx in end_jmps {
                    self.insts[jmp_idx] = Inst::Jmp(end);
                }
                Ok(())
            }
            Ast::Group { index, expr } => {
                if let Some(group_idx) = index {
                    self.emit(Inst::Save((*group_idx * 2) as u32))?;
                    self.compile_ast(expr)?;
                    self.emit(Inst::Save((*group_idx * 2 + 1) as u32))?;
                } else {
                    self.compile_ast(expr)?;
                }
                Ok(())
            }
            Ast::Repeat {
                expr,
                min,
                max,
                greedy,
            } => {
                // Emit `min` mandatory copies.
                for _ in 0..*min {
                    self.compile_ast(expr)?;
                }
                match *max {
                    None => {
                        let split_idx = self.emit(Inst::Split(0, 0))? as usize;
                        let body = self.insts.len() as u32;
                        self.compile_ast(expr)?;
                        self.emit(Inst::Jmp(split_idx as u32))?;
                        let after = self.insts.len() as u32;
                        self.insts[split_idx] = if *greedy {
                            Inst::Split(body, after)
                        } else {
                            Inst::Split(after, body)
                        };
                    }
                    Some(max_n) => {
                        let extra = max_n.saturating_sub(*min);
                        for _ in 0..extra {
                            let split_idx = self.emit(Inst::Split(0, 0))? as usize;
                            let body = self.insts.len() as u32;
                            self.compile_ast(expr)?;
                            let after = self.insts.len() as u32;
                            self.insts[split_idx] = if *greedy {
                                Inst::Split(body, after)
                            } else {
                                Inst::Split(after, body)
                            };
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

const CLOSURE_HAS_ASSERT: u32 = u32::MAX;

fn build_static_closures(insts: &[Inst]) -> (Vec<u64>, Vec<u32>, Vec<(u32, u32)>) {
    let n = insts.len();
    let compute_masks = n <= 64;
    let compute_pool = n <= 2048;

    let mut eps_masks = if compute_masks {
        vec![0u64; n]
    } else {
        Vec::new()
    };
    let mut eps_pool = Vec::new();
    let mut eps_ranges = if compute_pool {
        vec![(0u32, CLOSURE_HAS_ASSERT); n]
    } else {
        Vec::new()
    };

    if !compute_masks && !compute_pool {
        return (eps_masks, eps_pool, eps_ranges);
    }

    let mut visited = vec![0u32; n];
    let mut stack = Vec::with_capacity(64);
    let mut pool_exceeded = false;

    for start_pc in 0..n {
        let gen = (start_pc + 1) as u32;
        stack.clear();
        stack.push(start_pc as u32);
        let pool_start = eps_pool.len();
        let mut mask = 0u64;
        let mut touched_assert = false;

        while let Some(pc) = stack.pop() {
            let idx = pc as usize;
            if visited[idx] == gen {
                continue;
            }
            visited[idx] = gen;
            match insts[idx] {
                Inst::Jmp(target) => {
                    if visited[target as usize] != gen {
                        stack.push(target);
                    }
                }
                Inst::Split(first, second) => {
                    if visited[second as usize] != gen {
                        stack.push(second);
                    }
                    if visited[first as usize] != gen {
                        stack.push(first);
                    }
                }
                Inst::Save(_) => {
                    if visited[idx + 1] != gen {
                        stack.push((idx + 1) as u32);
                    }
                }
                Inst::AssertStart { .. }
                | Inst::AssertEnd { .. }
                | Inst::AssertWordBoundary { .. } => {
                    touched_assert = true;
                    break;
                }
                Inst::Char { .. } | Inst::Any { .. } | Inst::Class(_) | Inst::Match => {
                    if compute_masks && idx < 64 {
                        mask |= 1u64 << idx;
                    }
                    if compute_pool && !pool_exceeded {
                        if eps_pool.len() >= 65_536 {
                            pool_exceeded = true;
                        } else {
                            eps_pool.push(pc);
                        }
                    }
                }
            }
        }

        if touched_assert {
            eps_pool.truncate(pool_start);
            if compute_masks {
                // Bit 0 (Inst 0 is always Split) marks assertion-dependent closures.
                eps_masks[start_pc] = 1;
            }
            if compute_pool && !pool_exceeded {
                eps_ranges[start_pc] = (0, CLOSURE_HAS_ASSERT);
            }
        } else {
            if compute_masks {
                eps_masks[start_pc] = mask;
            }
            if compute_pool && !pool_exceeded {
                eps_ranges[start_pc] = (pool_start as u32, (eps_pool.len() - pool_start) as u32);
            }
        }
    }

    if pool_exceeded {
        eps_pool.clear();
        eps_ranges.clear();
    }

    (eps_masks, eps_pool, eps_ranges)
}

// ---------------------------------------------------------------------------
// PikeVM linear-time O(N * M) simulator (zero-alloc bitmask, Thread0, CoW SlotArena)
// ---------------------------------------------------------------------------

const UNSET: usize = usize::MAX;

#[derive(Clone, Copy)]
struct Thread0 {
    pc: u32,
    start: usize,
}

#[derive(Clone, Copy)]
struct ThreadSlots {
    pc: u32,
    slots_id: u32,
}

struct SlotArena {
    stride: usize,
    data: Vec<usize>,
    refs: Vec<u32>,
    free: Vec<u32>,
}

impl SlotArena {
    fn new(stride: usize) -> Self {
        Self {
            stride,
            data: Vec::with_capacity(stride * 16),
            refs: Vec::with_capacity(16),
            free: Vec::with_capacity(16),
        }
    }

    fn reset(&mut self, stride: usize) {
        self.stride = stride;
        self.data.clear();
        self.refs.clear();
        self.free.clear();
    }

    fn alloc_empty(&mut self) -> u32 {
        if let Some(id) = self.free.pop() {
            let off = (id as usize) * self.stride;
            self.data[off..off + self.stride].fill(UNSET);
            self.refs[id as usize] = 1;
            id
        } else {
            let id = self.refs.len() as u32;
            self.data.resize(self.data.len() + self.stride, UNSET);
            self.refs.push(1);
            id
        }
    }

    #[inline]
    fn inc_ref(&mut self, id: u32) {
        self.refs[id as usize] += 1;
    }

    #[inline]
    fn dec_ref(&mut self, id: u32) {
        let r = &mut self.refs[id as usize];
        *r -= 1;
        if *r == 0 {
            self.free.push(id);
        }
    }

    #[inline]
    fn write_slot(&mut self, id: u32, slot: usize, val: usize) -> u32 {
        if self.refs[id as usize] == 1 {
            self.data[(id as usize) * self.stride + slot] = val;
            id
        } else {
            self.refs[id as usize] -= 1;
            let new_id = if let Some(fid) = self.free.pop() {
                fid
            } else {
                let nid = self.refs.len() as u32;
                self.data.resize(self.data.len() + self.stride, UNSET);
                self.refs.push(0);
                nid
            };
            let src = (id as usize) * self.stride;
            let dst = (new_id as usize) * self.stride;
            self.data.copy_within(src..src + self.stride, dst);
            self.data[dst + slot] = val;
            self.refs[new_id as usize] = 1;
            new_id
        }
    }

    #[inline]
    fn slice(&self, id: u32) -> &[usize] {
        let off = (id as usize) * self.stride;
        &self.data[off..off + self.stride]
    }
}

struct ExecScratch {
    cur0: Vec<Thread0>,
    next0: Vec<Thread0>,
    visited: Vec<u32>,
    stack_u32: Vec<u32>,
    cur_slots: Vec<ThreadSlots>,
    next_slots: Vec<ThreadSlots>,
    stack_slots: Vec<(u32, u32)>,
    arena: SlotArena,
}

impl ExecScratch {
    fn new(num_insts: usize, stride: usize) -> Self {
        Self {
            cur0: Vec::with_capacity(num_insts.min(64)),
            next0: Vec::with_capacity(num_insts.min(64)),
            visited: vec![0u32; num_insts],
            stack_u32: Vec::with_capacity(num_insts.min(64)),
            cur_slots: Vec::new(),
            next_slots: Vec::new(),
            stack_slots: Vec::new(),
            arena: SlotArena::new(stride),
        }
    }
}

#[inline]
fn prev_char_at(input: &str, pos: usize) -> Option<char> {
    if pos == 0 {
        None
    } else {
        let b = input.as_bytes()[pos - 1];
        if b < 0x80 {
            Some(b as char)
        } else {
            input[..pos].chars().next_back()
        }
    }
}

#[inline]
fn char_at(input: &str, pos: usize) -> Option<char> {
    let bytes = input.as_bytes();
    if pos >= bytes.len() {
        None
    } else if bytes[pos] < 0x80 {
        Some(bytes[pos] as char)
    } else {
        input[pos..].chars().next()
    }
}

#[inline]
fn match_char_ascii(b0: u8, ch: char, ignore_case: bool) -> bool {
    if ch.is_ascii() {
        if ignore_case {
            b0.eq_ignore_ascii_case(&(ch as u8))
        } else {
            b0 == (ch as u8)
        }
    } else if ignore_case {
        chars_eq_ci(b0 as char, ch)
    } else {
        false
    }
}

#[inline]
fn match_char_unicode(c: char, ch: char, ignore_case: bool) -> bool {
    if ignore_case {
        chars_eq_ci(c, ch)
    } else {
        c == ch
    }
}

/// Compiled linear-time Thompson NFA regular expression.
#[derive(Clone, Debug)]
pub struct RegExp {
    source: String,
    flags: RegExpFlags,
    insts: Vec<Inst>,
    classes: Vec<CharClass>,
    group_count: usize,
    anchored_start: bool,
    has_assertions: bool,
    prefix: PrefixFilter,
    eps_masks: Vec<u64>,
    eps_pool: Vec<u32>,
    eps_ranges: Vec<(u32, u32)>,
    /// Stateful cursor used by [`RegExp::exec`] when `flags.global` is set.
    pub last_index: usize,
}

impl RegExp {
    /// Compiles `pattern` with the given `flags` string (`i`, `m`, `g`, `s`).
    pub fn new(pattern: &str, flags: &str) -> Result<Self, RegExpError> {
        let parsed_flags = RegExpFlags::parse(flags)?;
        Self::with_flags(pattern, parsed_flags)
    }

    /// Compiles `pattern` with explicit [`RegExpFlags`].
    pub fn with_flags(pattern: &str, flags: RegExpFlags) -> Result<Self, RegExpError> {
        let parser = Parser::new(pattern, flags);
        let (ast, group_count) = parser.parse()?;
        let anchored_start = !flags.multiline && ast_starts_with_anchor(&ast);
        let compiler = Compiler::new(flags);
        let (insts, classes, has_assertions) = compiler.compile_root(&ast)?;
        let prefix = build_prefix_filter(&ast, flags, group_count, has_assertions, anchored_start);
        let (eps_masks, eps_pool, eps_ranges) = build_static_closures(&insts);
        Ok(Self {
            source: String::from(pattern),
            flags,
            insts,
            classes,
            group_count,
            anchored_start,
            has_assertions,
            prefix,
            eps_masks,
            eps_pool,
            eps_ranges,
            last_index: 0,
        })
    }

    /// Returns the original pattern source string.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Returns the compiled flags.
    pub fn flags(&self) -> RegExpFlags {
        self.flags
    }

    /// Returns the number of capturing groups (excluding group 0).
    pub fn group_count(&self) -> usize {
        self.group_count
    }

    /// Returns the number of compiled NFA bytecode instructions (`M`).
    pub fn instruction_count(&self) -> usize {
        self.insts.len()
    }

    /// Returns `true` if `input` matches anywhere.
    pub fn is_match(&self, input: &str) -> bool {
        if let PrefixFilter::ExactLiteral { .. } = &self.prefix {
            return self.prefix.find(input.as_bytes(), 0).is_some();
        }
        if self.insts.len() <= 64 {
            if !self.has_assertions {
                self.is_match_u64_static(input)
            } else {
                self.is_match_u64_assert(input)
            }
        } else {
            self.is_match_bitset(input)
        }
    }

    /// Finds the leftmost-first match in `input`.
    pub fn find(&self, input: &str) -> Option<RegExpMatch> {
        self.find_at(input, 0)
    }

    /// ECMAScript-style stateful `exec`: when `global` is set, starts at
    /// `self.last_index` and updates `self.last_index` to `m.end` (or `0` on miss).
    pub fn exec(&mut self, input: &str) -> Option<RegExpMatch> {
        let start = if self.flags.global {
            if self.last_index > input.len() {
                self.last_index = 0;
                return None;
            }
            self.last_index
        } else {
            0
        };
        match self.find_at(input, start) {
            Some(m) => {
                if self.flags.global {
                    self.last_index = m.end;
                }
                Some(m)
            }
            None => {
                if self.flags.global {
                    self.last_index = 0;
                }
                None
            }
        }
    }

    /// Finds all non-overlapping matches in `input`.
    pub fn find_all(&self, input: &str) -> Vec<RegExpMatch> {
        let mut out = Vec::new();
        if let PrefixFilter::ExactLiteral { bytes, .. } = &self.prefix {
            let mut pos = 0;
            let hay = input.as_bytes();
            let len = bytes.len();
            while pos <= hay.len() {
                match self.prefix.find(hay, pos) {
                    Some(s) => {
                        let e = s + len;
                        out.push(RegExpMatch {
                            start: s,
                            end: e,
                            captures: vec![Some((s, e))],
                        });
                        pos = e;
                    }
                    None => break,
                }
            }
            return out;
        }
        let mut pos = 0;
        let stride = (self.group_count + 1) * 2;
        let mut scratch = if self.group_count == 0 && self.insts.len() <= 64 {
            None
        } else {
            Some(ExecScratch::new(self.insts.len(), stride))
        };
        while pos <= input.len() {
            let matched = match &mut scratch {
                Some(sc) => self.find_at_with_scratch(input, pos, sc),
                None => self.find_at_stack64(input, pos),
            };
            match matched {
                Some(m) => {
                    // An empty match restarts one character after where it matched
                    // (not after `pos`, which can lie before an empty match found
                    // further on); an empty match at the end of the input is the last.
                    let next_pos = if m.end > m.start {
                        m.end
                    } else if m.end < input.len() {
                        m.end + input[m.end..].chars().next().map_or(1, char::len_utf8)
                    } else {
                        out.push(m);
                        break;
                    };
                    out.push(m);
                    pos = next_pos;
                }
                None => break,
            }
        }
        out
    }

    /// Replaces the first match in `input` using `replacement` (supports `$&`, `$1`..`$9`, `$$`).
    pub fn replace(&self, input: &str, replacement: &str) -> String {
        match self.find(input) {
            Some(m) => {
                let mut out = String::with_capacity(input.len());
                out.push_str(&input[..m.start]);
                expand_replacement(&mut out, input, &m, replacement);
                out.push_str(&input[m.end..]);
                out
            }
            None => String::from(input),
        }
    }

    /// Replaces all non-overlapping matches in `input` using `replacement`
    /// (supports `$&`, `$1`..`$9`, `$$`).
    pub fn replace_all(&self, input: &str, replacement: &str) -> String {
        let matches = self.find_all(input);
        if matches.is_empty() {
            return String::from(input);
        }
        let mut out = String::with_capacity(input.len());
        let mut last = 0;
        for m in &matches {
            out.push_str(&input[last..m.start]);
            expand_replacement(&mut out, input, m, replacement);
            last = m.end;
        }
        out.push_str(&input[last..]);
        out
    }

    /// Finds the leftmost-first match starting at or after byte offset `start_byte`.
    ///
    /// Runs in guaranteed `O(N * M)` time with zero exponential backtracking.
    pub fn find_at(&self, input: &str, start_byte: usize) -> Option<RegExpMatch> {
        if start_byte > input.len() || !input.is_char_boundary(start_byte) {
            return None;
        }
        if self.anchored_start && start_byte > 0 {
            return None;
        }
        if let PrefixFilter::ExactLiteral { bytes, .. } = &self.prefix {
            let s = self.prefix.find(input.as_bytes(), start_byte)?;
            let e = s + bytes.len();
            return Some(RegExpMatch {
                start: s,
                end: e,
                captures: vec![Some((s, e))],
            });
        }
        if self.group_count == 0 && self.insts.len() <= 64 {
            return self.find_at_stack64(input, start_byte);
        }
        let stride = (self.group_count + 1) * 2;
        let mut scratch = ExecScratch::new(self.insts.len(), stride);
        self.find_at_with_scratch(input, start_byte, &mut scratch)
    }

    #[inline]
    fn match_inst_ascii(&self, pc: usize, b0: u8) -> bool {
        match self.insts[pc] {
            Inst::Char { ch, ignore_case } => match_char_ascii(b0, ch, ignore_case),
            Inst::Any { dot_all } => dot_all || (b0 != b'\n' && b0 != b'\r'),
            Inst::Class(cls_idx) => self.classes[cls_idx as usize].matches_ascii_byte(b0),
            _ => false,
        }
    }

    #[inline]
    fn match_inst_unicode(&self, pc: usize, c: char) -> bool {
        match self.insts[pc] {
            Inst::Char { ch, ignore_case } => match_char_unicode(c, ch, ignore_case),
            Inst::Any { dot_all } => dot_all || !is_line_terminator(c),
            Inst::Class(cls_idx) => self.classes[cls_idx as usize].matches(c),
            _ => false,
        }
    }

    fn is_match_u64_static(&self, input: &str) -> bool {
        let bytes = input.as_bytes();
        let match_bit = 1u64 << (self.insts.len() - 1);
        let prefix_active = !self.anchored_start && self.prefix.is_active();
        let start_pc = if self.anchored_start { 3 } else { 0 };

        let mut pos = 0usize;
        if prefix_active {
            match self.prefix.find(bytes, 0) {
                Some(p) => pos = p,
                None => return false,
            }
        }

        let mut cur = self.eps_masks[start_pc];
        if (cur & match_bit) != 0 {
            return true;
        }

        while pos < bytes.len() {
            let b0 = bytes[pos];
            let has_prefix = (cur & 2) != 0;
            cur &= !2;
            let mut next = 0u64;

            let next_pos = if b0 < 0x80 {
                while cur != 0 {
                    let pc = cur.trailing_zeros() as usize;
                    cur &= cur - 1;
                    if self.match_inst_ascii(pc, b0) {
                        next |= self.eps_masks[pc + 1];
                    }
                }
                pos + 1
            } else {
                let c = input[pos..].chars().next().unwrap();
                while cur != 0 {
                    let pc = cur.trailing_zeros() as usize;
                    cur &= cur - 1;
                    if self.match_inst_unicode(pc, c) {
                        next |= self.eps_masks[pc + 1];
                    }
                }
                pos + c.len_utf8()
            };

            if (next & match_bit) != 0 {
                return true;
            }
            if has_prefix {
                if next == 0 {
                    if prefix_active {
                        match self.prefix.find(bytes, next_pos) {
                            Some(jump_pos) => {
                                pos = jump_pos;
                                cur = self.eps_masks[0];
                                if (cur & match_bit) != 0 {
                                    return true;
                                }
                                continue;
                            }
                            None => return false,
                        }
                    } else {
                        cur = self.eps_masks[0];
                        if (cur & match_bit) != 0 {
                            return true;
                        }
                        pos = next_pos;
                        continue;
                    }
                }
                next |= self.eps_masks[0];
                if (next & match_bit) != 0 {
                    return true;
                }
            }
            if next == 0 {
                return false;
            }
            cur = next;
            pos = next_pos;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn add_mask_u64_assert(
        &self,
        start_pc: u32,
        input_len: usize,
        byte_pos: usize,
        prev_char: Option<char>,
        next_char: Option<char>,
    ) -> u64 {
        let mut visited = 0u64;
        let mut stack = [0u8; 64];
        let mut sp = 1usize;
        stack[0] = start_pc as u8;
        visited |= 1u64 << start_pc;
        let mut out = 0u64;

        while sp > 0 {
            sp -= 1;
            let pc = stack[sp] as usize;
            match self.insts[pc] {
                Inst::Jmp(t) => {
                    let bit = 1u64 << t;
                    if (visited & bit) == 0 {
                        visited |= bit;
                        stack[sp] = t as u8;
                        sp += 1;
                    }
                }
                Inst::Split(a, b) => {
                    let ba = 1u64 << a;
                    if (visited & ba) == 0 {
                        visited |= ba;
                        stack[sp] = a as u8;
                        sp += 1;
                    }
                    let bb = 1u64 << b;
                    if (visited & bb) == 0 {
                        visited |= bb;
                        stack[sp] = b as u8;
                        sp += 1;
                    }
                }
                Inst::Save(_) => {
                    let next_pc = pc + 1;
                    let bit = 1u64 << next_pc;
                    if (visited & bit) == 0 {
                        visited |= bit;
                        stack[sp] = next_pc as u8;
                        sp += 1;
                    }
                }
                Inst::AssertStart { multiline } => {
                    if byte_pos == 0 || (multiline && prev_char.is_some_and(is_line_terminator)) {
                        let next_pc = pc + 1;
                        let bit = 1u64 << next_pc;
                        if (visited & bit) == 0 {
                            visited |= bit;
                            stack[sp] = next_pc as u8;
                            sp += 1;
                        }
                    }
                }
                Inst::AssertEnd { multiline } => {
                    if byte_pos == input_len
                        || (multiline && next_char.is_some_and(is_line_terminator))
                    {
                        let next_pc = pc + 1;
                        let bit = 1u64 << next_pc;
                        if (visited & bit) == 0 {
                            visited |= bit;
                            stack[sp] = next_pc as u8;
                            sp += 1;
                        }
                    }
                }
                Inst::AssertWordBoundary { negated } => {
                    let prev_word = prev_char.is_some_and(is_word_char);
                    let next_word = next_char.is_some_and(is_word_char);
                    if (prev_word != next_word) ^ negated {
                        let next_pc = pc + 1;
                        let bit = 1u64 << next_pc;
                        if (visited & bit) == 0 {
                            visited |= bit;
                            stack[sp] = next_pc as u8;
                            sp += 1;
                        }
                    }
                }
                Inst::Char { .. } | Inst::Any { .. } | Inst::Class(_) | Inst::Match => {
                    out |= 1u64 << pc;
                }
            }
        }
        out
    }

    fn is_match_u64_assert(&self, input: &str) -> bool {
        let bytes = input.as_bytes();
        let match_bit = 1u64 << (self.insts.len() - 1);
        let prefix_active = !self.anchored_start && self.prefix.is_active();
        let start_pc = if self.anchored_start { 3 } else { 0 };

        let mut pos = 0usize;
        if prefix_active {
            match self.prefix.find(bytes, 0) {
                Some(p) => pos = p,
                None => return false,
            }
        }

        let m0 = self.eps_masks[start_pc as usize];
        let mut cur = if (m0 & 1) == 0 {
            m0
        } else {
            self.add_mask_u64_assert(
                start_pc,
                bytes.len(),
                pos,
                prev_char_at(input, pos),
                char_at(input, pos),
            )
        };
        if (cur & match_bit) != 0 {
            return true;
        }

        while pos < bytes.len() {
            let b0 = bytes[pos];
            let has_prefix = (cur & 2) != 0;
            cur &= !2;
            let mut next = 0u64;
            let mut after_ch_cached: Option<Option<char>> = None;

            let (c, next_pos) = if b0 < 0x80 {
                let npos = pos + 1;
                while cur != 0 {
                    let pc = cur.trailing_zeros() as usize;
                    cur &= cur - 1;
                    if self.match_inst_ascii(pc, b0) {
                        let m = self.eps_masks[pc + 1];
                        if (m & 1) == 0 {
                            next |= m;
                        } else {
                            let after_ch =
                                *after_ch_cached.get_or_insert_with(|| char_at(input, npos));
                            next |= self.add_mask_u64_assert(
                                (pc + 1) as u32,
                                bytes.len(),
                                npos,
                                Some(b0 as char),
                                after_ch,
                            );
                        }
                    }
                }
                (b0 as char, npos)
            } else {
                let c = input[pos..].chars().next().unwrap();
                let npos = pos + c.len_utf8();
                while cur != 0 {
                    let pc = cur.trailing_zeros() as usize;
                    cur &= cur - 1;
                    if self.match_inst_unicode(pc, c) {
                        let m = self.eps_masks[pc + 1];
                        if (m & 1) == 0 {
                            next |= m;
                        } else {
                            let after_ch =
                                *after_ch_cached.get_or_insert_with(|| char_at(input, npos));
                            next |= self.add_mask_u64_assert(
                                (pc + 1) as u32,
                                bytes.len(),
                                npos,
                                Some(c),
                                after_ch,
                            );
                        }
                    }
                }
                (c, npos)
            };

            if (next & match_bit) != 0 {
                return true;
            }
            if has_prefix {
                let m_zero = self.eps_masks[0];
                if next == 0 {
                    if prefix_active {
                        match self.prefix.find(bytes, next_pos) {
                            Some(jump_pos) => {
                                pos = jump_pos;
                                cur = if (m_zero & 1) == 0 {
                                    m_zero
                                } else {
                                    self.add_mask_u64_assert(
                                        0,
                                        bytes.len(),
                                        pos,
                                        prev_char_at(input, pos),
                                        char_at(input, pos),
                                    )
                                };
                                if (cur & match_bit) != 0 {
                                    return true;
                                }
                                continue;
                            }
                            None => return false,
                        }
                    } else {
                        pos = next_pos;
                        cur = if (m_zero & 1) == 0 {
                            m_zero
                        } else {
                            let after_ch =
                                *after_ch_cached.get_or_insert_with(|| char_at(input, next_pos));
                            self.add_mask_u64_assert(0, bytes.len(), pos, Some(c), after_ch)
                        };
                        if (cur & match_bit) != 0 {
                            return true;
                        }
                        continue;
                    }
                }
                next |= if (m_zero & 1) == 0 {
                    m_zero
                } else {
                    let after_ch =
                        *after_ch_cached.get_or_insert_with(|| char_at(input, next_pos));
                    self.add_mask_u64_assert(0, bytes.len(), next_pos, Some(c), after_ch)
                };
                if (next & match_bit) != 0 {
                    return true;
                }
            }
            if next == 0 {
                return false;
            }
            cur = next;
            pos = next_pos;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn add_mask_bitset(
        &self,
        out_bits: &mut [u64],
        visited: &mut [u64],
        stack: &mut Vec<u32>,
        start_pc: u32,
        input_len: usize,
        byte_pos: usize,
        prev_char: Option<char>,
        next_char: Option<char>,
    ) {
        if !self.eps_ranges.is_empty() {
            let (off, len) = self.eps_ranges[start_pc as usize];
            if len != CLOSURE_HAS_ASSERT {
                let s = off as usize;
                let e = s + len as usize;
                for &t in &self.eps_pool[s..e] {
                    let idx = t as usize;
                    out_bits[idx >> 6] |= 1u64 << (idx & 63);
                }
                return;
            }
        }

        visited.fill(0);
        stack.clear();
        let sp = start_pc as usize;
        visited[sp >> 6] |= 1u64 << (sp & 63);
        stack.push(start_pc);

        while let Some(pc) = stack.pop() {
            let idx = pc as usize;
            match self.insts[idx] {
                Inst::Jmp(t) => {
                    let ti = t as usize;
                    let mask = 1u64 << (ti & 63);
                    if (visited[ti >> 6] & mask) == 0 {
                        visited[ti >> 6] |= mask;
                        stack.push(t);
                    }
                }
                Inst::Split(a, b) => {
                    let ai = a as usize;
                    let amask = 1u64 << (ai & 63);
                    if (visited[ai >> 6] & amask) == 0 {
                        visited[ai >> 6] |= amask;
                        stack.push(a);
                    }
                    let bi = b as usize;
                    let bmask = 1u64 << (bi & 63);
                    if (visited[bi >> 6] & bmask) == 0 {
                        visited[bi >> 6] |= bmask;
                        stack.push(b);
                    }
                }
                Inst::Save(_) => {
                    let ni = idx + 1;
                    let mask = 1u64 << (ni & 63);
                    if (visited[ni >> 6] & mask) == 0 {
                        visited[ni >> 6] |= mask;
                        stack.push(ni as u32);
                    }
                }
                Inst::AssertStart { multiline } => {
                    if byte_pos == 0 || (multiline && prev_char.is_some_and(is_line_terminator)) {
                        let ni = idx + 1;
                        let mask = 1u64 << (ni & 63);
                        if (visited[ni >> 6] & mask) == 0 {
                            visited[ni >> 6] |= mask;
                            stack.push(ni as u32);
                        }
                    }
                }
                Inst::AssertEnd { multiline } => {
                    if byte_pos == input_len
                        || (multiline && next_char.is_some_and(is_line_terminator))
                    {
                        let ni = idx + 1;
                        let mask = 1u64 << (ni & 63);
                        if (visited[ni >> 6] & mask) == 0 {
                            visited[ni >> 6] |= mask;
                            stack.push(ni as u32);
                        }
                    }
                }
                Inst::AssertWordBoundary { negated } => {
                    let prev_word = prev_char.is_some_and(is_word_char);
                    let next_word = next_char.is_some_and(is_word_char);
                    if (prev_word != next_word) ^ negated {
                        let ni = idx + 1;
                        let mask = 1u64 << (ni & 63);
                        if (visited[ni >> 6] & mask) == 0 {
                            visited[ni >> 6] |= mask;
                            stack.push(ni as u32);
                        }
                    }
                }
                Inst::Char { .. } | Inst::Any { .. } | Inst::Class(_) | Inst::Match => {
                    out_bits[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        }
    }

    fn is_match_bitset(&self, input: &str) -> bool {
        let bytes = input.as_bytes();
        let n = self.insts.len();
        let words = (n + 63) / 64;
        let match_idx = n - 1;
        let match_word = match_idx >> 6;
        let match_bit = 1u64 << (match_idx & 63);

        let prefix_active = !self.anchored_start && self.prefix.is_active();
        let start_pc = if self.anchored_start { 3 } else { 0 };

        let mut cur_bits = vec![0u64; words];
        let mut next_bits = vec![0u64; words];
        let mut visited = vec![0u64; words];
        let mut stack = Vec::with_capacity(64);

        let mut pos = 0usize;
        if prefix_active {
            match self.prefix.find(bytes, 0) {
                Some(p) => pos = p,
                None => return false,
            }
        }

        let init_prev = if self.has_assertions {
            prev_char_at(input, pos)
        } else {
            None
        };
        let init_next = if self.has_assertions {
            char_at(input, pos)
        } else {
            None
        };
        self.add_mask_bitset(
            &mut cur_bits,
            &mut visited,
            &mut stack,
            start_pc,
            bytes.len(),
            pos,
            init_prev,
            init_next,
        );
        if (cur_bits[match_word] & match_bit) != 0 {
            return true;
        }

        while pos < bytes.len() {
            let b0 = bytes[pos];
            let has_prefix = (cur_bits[0] & 2) != 0;
            cur_bits[0] &= !2;

            let (c, next_pos) = if b0 < 0x80 {
                (b0 as char, pos + 1)
            } else {
                let c = input[pos..].chars().next().unwrap();
                (c, pos + c.len_utf8())
            };
            let prev_after = if self.has_assertions { Some(c) } else { None };
            let after_ch = if self.has_assertions {
                char_at(input, next_pos)
            } else {
                None
            };

            for w_idx in 0..words {
                let mut w = cur_bits[w_idx];
                cur_bits[w_idx] = 0;
                let base = w_idx * 64;
                while w != 0 {
                    let pc = base + w.trailing_zeros() as usize;
                    w &= w - 1;
                    let matched = if b0 < 0x80 {
                        match self.insts[pc] {
                            Inst::Char { ch, ignore_case } => match_char_ascii(b0, ch, ignore_case),
                            Inst::Any { dot_all } => dot_all || (b0 != b'\n' && b0 != b'\r'),
                            Inst::Class(cls_idx) => {
                                self.classes[cls_idx as usize].matches_ascii_byte(b0)
                            }
                            _ => false,
                        }
                    } else {
                        match self.insts[pc] {
                            Inst::Char { ch, ignore_case } => {
                                match_char_unicode(c, ch, ignore_case)
                            }
                            Inst::Any { dot_all } => dot_all || !is_line_terminator(c),
                            Inst::Class(cls_idx) => self.classes[cls_idx as usize].matches(c),
                            _ => false,
                        }
                    };
                    if matched {
                        self.add_mask_bitset(
                            &mut next_bits,
                            &mut visited,
                            &mut stack,
                            (pc + 1) as u32,
                            bytes.len(),
                            next_pos,
                            prev_after,
                            after_ch,
                        );
                    }
                }
            }

            if (next_bits[match_word] & match_bit) != 0 {
                return true;
            }
            let any_next = next_bits.iter().any(|&w| w != 0);
            if has_prefix {
                if !any_next {
                    if prefix_active {
                        match self.prefix.find(bytes, next_pos) {
                            Some(jump_pos) => {
                                pos = jump_pos;
                                let jp_prev = if self.has_assertions {
                                    prev_char_at(input, pos)
                                } else {
                                    None
                                };
                                let jp_next = if self.has_assertions {
                                    char_at(input, pos)
                                } else {
                                    None
                                };
                                self.add_mask_bitset(
                                    &mut cur_bits,
                                    &mut visited,
                                    &mut stack,
                                    0,
                                    bytes.len(),
                                    pos,
                                    jp_prev,
                                    jp_next,
                                );
                                if (cur_bits[match_word] & match_bit) != 0 {
                                    return true;
                                }
                                continue;
                            }
                            None => return false,
                        }
                    } else {
                        pos = next_pos;
                        self.add_mask_bitset(
                            &mut cur_bits,
                            &mut visited,
                            &mut stack,
                            0,
                            bytes.len(),
                            pos,
                            prev_after,
                            after_ch,
                        );
                        if (cur_bits[match_word] & match_bit) != 0 {
                            return true;
                        }
                        continue;
                    }
                }
                self.add_mask_bitset(
                    &mut next_bits,
                    &mut visited,
                    &mut stack,
                    0,
                    bytes.len(),
                    next_pos,
                    prev_after,
                    after_ch,
                );
                if (next_bits[match_word] & match_bit) != 0 {
                    return true;
                }
            } else if !any_next {
                return false;
            }

            core::mem::swap(&mut cur_bits, &mut next_bits);
            pos = next_pos;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn add_thread0_stack64(
        &self,
        out: &mut [Thread0; 64],
        out_len: &mut usize,
        visited: &mut u64,
        start_pc: u32,
        start: usize,
        input: &str,
        byte_pos: usize,
        prev_char: Option<char>,
        next_char_cached: &mut Option<Option<char>>,
    ) {
        let (off, len) = self.eps_ranges[start_pc as usize];
        if len != CLOSURE_HAS_ASSERT {
            let mask = self.eps_masks[start_pc as usize];
            let new_bits = mask & !*visited;
            if new_bits == 0 {
                return;
            }
            let s = off as usize;
            let e = s + len as usize;
            if (mask & *visited) == 0 {
                *visited |= mask;
                for &t in &self.eps_pool[s..e] {
                    out[*out_len] = Thread0 { pc: t, start };
                    *out_len += 1;
                }
            } else {
                *visited |= mask;
                for &t in &self.eps_pool[s..e] {
                    let bit = 1u64 << t;
                    if (new_bits & bit) != 0 {
                        out[*out_len] = Thread0 { pc: t, start };
                        *out_len += 1;
                    }
                }
            }
            return;
        }

        let input_len = input.len();
        let next_char = *next_char_cached.get_or_insert_with(|| char_at(input, byte_pos));
        let mut stack = [0u32; 130];
        let mut sp = 1usize;
        stack[0] = start_pc;

        while sp > 0 {
            sp -= 1;
            let pc = stack[sp];
            let bit = 1u64 << pc;
            if (*visited & bit) != 0 {
                continue;
            }
            *visited |= bit;
            let idx = pc as usize;
            match self.insts[idx] {
                Inst::Jmp(t) => {
                    if (*visited & (1u64 << t)) == 0 {
                        stack[sp] = t;
                        sp += 1;
                    }
                }
                Inst::Split(a, b) => {
                    if (*visited & (1u64 << b)) == 0 {
                        stack[sp] = b;
                        sp += 1;
                    }
                    if (*visited & (1u64 << a)) == 0 {
                        stack[sp] = a;
                        sp += 1;
                    }
                }
                Inst::Save(_) => {
                    let next_pc = idx + 1;
                    if (*visited & (1u64 << next_pc)) == 0 {
                        stack[sp] = next_pc as u32;
                        sp += 1;
                    }
                }
                Inst::AssertStart { multiline } => {
                    if byte_pos == 0 || (multiline && prev_char.is_some_and(is_line_terminator)) {
                        let next_pc = idx + 1;
                        if (*visited & (1u64 << next_pc)) == 0 {
                            stack[sp] = next_pc as u32;
                            sp += 1;
                        }
                    }
                }
                Inst::AssertEnd { multiline } => {
                    if byte_pos == input_len
                        || (multiline && next_char.is_some_and(is_line_terminator))
                    {
                        let next_pc = idx + 1;
                        if (*visited & (1u64 << next_pc)) == 0 {
                            stack[sp] = next_pc as u32;
                            sp += 1;
                        }
                    }
                }
                Inst::AssertWordBoundary { negated } => {
                    let prev_word = prev_char.is_some_and(is_word_char);
                    let next_word = next_char.is_some_and(is_word_char);
                    if (prev_word != next_word) ^ negated {
                        let next_pc = idx + 1;
                        if (*visited & (1u64 << next_pc)) == 0 {
                            stack[sp] = next_pc as u32;
                            sp += 1;
                        }
                    }
                }
                Inst::Char { .. } | Inst::Any { .. } | Inst::Class(_) | Inst::Match => {
                    out[*out_len] = Thread0 { pc, start };
                    *out_len += 1;
                }
            }
        }
    }

    fn find_span_stack64(&self, input: &str, start_byte: usize) -> Option<(usize, usize)> {
        let bytes = input.as_bytes();
        let prefix_active = !self.anchored_start && self.prefix.is_active();
        let start_pc = if self.anchored_start { 3 } else { 0 };

        let mut pos = start_byte;
        if prefix_active {
            pos = self.prefix.find(bytes, pos)?;
        }

        let dummy = Thread0 { pc: 0, start: 0 };
        let mut buf_a = [dummy; 64];
        let mut buf_b = [dummy; 64];
        let mut cur_len = 0usize;
        let mut next_len;
        let mut cur = &mut buf_a;
        let mut next = &mut buf_b;

        let mut visited = 0u64;
        let init_prev = if self.has_assertions {
            prev_char_at(input, pos)
        } else {
            None
        };
        let mut init_next_cached = None;
        self.add_thread0_stack64(
            cur,
            &mut cur_len,
            &mut visited,
            start_pc,
            pos,
            input,
            pos,
            init_prev,
            &mut init_next_cached,
        );

        let mut best: Option<(usize, usize)> = None;

        loop {
            visited = 0u64;
            next_len = 0;

            let (b0, c, next_pos) = if pos < bytes.len() {
                let b0 = bytes[pos];
                if b0 < 0x80 {
                    (b0, b0 as char, pos + 1)
                } else {
                    let ch = input[pos..].chars().next().unwrap();
                    (b0, ch, pos + ch.len_utf8())
                }
            } else {
                (0u8, '\0', pos)
            };
            let has_char = pos < bytes.len();
            let prev_after = if has_char && self.has_assertions {
                Some(c)
            } else {
                None
            };
            let mut after_ch_cached = None;

            let mut jumped_to: Option<usize> = None;

            for i in 0..cur_len {
                let thread = cur[i];
                let pc = thread.pc as usize;
                match self.insts[pc] {
                    Inst::Match => {
                        best = Some((thread.start, pos));
                        break;
                    }
                    Inst::Char { ch, ignore_case } => {
                        if has_char {
                            let matched = if b0 < 0x80 {
                                match_char_ascii(b0, ch, ignore_case)
                            } else {
                                match_char_unicode(c, ch, ignore_case)
                            };
                            if matched {
                                self.add_thread0_stack64(
                                    next,
                                    &mut next_len,
                                    &mut visited,
                                    thread.pc + 1,
                                    thread.start,
                                    input,
                                    next_pos,
                                    prev_after,
                                    &mut after_ch_cached,
                                );
                            }
                        }
                    }
                    Inst::Any { dot_all } => {
                        if has_char {
                            if pc == 1 {
                                if best.is_some() {
                                    continue;
                                }
                                if next_len == 0 && prefix_active {
                                    debug_assert_eq!(i + 1, cur_len);
                                    if let Some(jp) = self.prefix.find(bytes, next_pos) {
                                        jumped_to = Some(jp);
                                    } else {
                                        // No more candidate prefixes in input; terminate cleanly.
                                        jumped_to = Some(usize::MAX);
                                    }
                                    break;
                                }
                                self.add_thread0_stack64(
                                    next,
                                    &mut next_len,
                                    &mut visited,
                                    2,
                                    next_pos,
                                    input,
                                    next_pos,
                                    prev_after,
                                    &mut after_ch_cached,
                                );
                            } else {
                                let ok = if b0 < 0x80 {
                                    dot_all || (b0 != b'\n' && b0 != b'\r')
                                } else {
                                    dot_all || !is_line_terminator(c)
                                };
                                if ok {
                                    self.add_thread0_stack64(
                                        next,
                                        &mut next_len,
                                        &mut visited,
                                        thread.pc + 1,
                                        thread.start,
                                        input,
                                        next_pos,
                                        prev_after,
                                        &mut after_ch_cached,
                                    );
                                }
                            }
                        }
                    }
                    Inst::Class(cls_idx) => {
                        if has_char {
                            let ok = if b0 < 0x80 {
                                self.classes[cls_idx as usize].matches_ascii_byte(b0)
                            } else {
                                self.classes[cls_idx as usize].matches(c)
                            };
                            if ok {
                                self.add_thread0_stack64(
                                    next,
                                    &mut next_len,
                                    &mut visited,
                                    thread.pc + 1,
                                    thread.start,
                                    input,
                                    next_pos,
                                    prev_after,
                                    &mut after_ch_cached,
                                );
                            }
                        }
                    }
                    Inst::Jmp(_)
                    | Inst::Split(_, _)
                    | Inst::Save(_)
                    | Inst::AssertStart { .. }
                    | Inst::AssertEnd { .. }
                    | Inst::AssertWordBoundary { .. } => {}
                }
            }

            if let Some(jp) = jumped_to {
                if jp == usize::MAX {
                    break;
                }
                pos = jp;
                cur_len = 0;
                visited = 0u64;
                let jp_prev = if self.has_assertions {
                    prev_char_at(input, pos)
                } else {
                    None
                };
                let mut jp_next_cached = None;
                self.add_thread0_stack64(
                    cur,
                    &mut cur_len,
                    &mut visited,
                    0,
                    pos,
                    input,
                    pos,
                    jp_prev,
                    &mut jp_next_cached,
                );
                continue;
            }

            if next_len == 0 || !has_char {
                break;
            }

            core::mem::swap(&mut cur, &mut next);
            cur_len = next_len;
            pos = next_pos;
        }

        best
    }

    fn find_at_stack64(&self, input: &str, start_byte: usize) -> Option<RegExpMatch> {
        let (s, e) = self.find_span_stack64(input, start_byte)?;
        Some(RegExpMatch {
            start: s,
            end: e,
            captures: vec![Some((s, e))],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn add_thread0_vec(
        &self,
        out: &mut Vec<Thread0>,
        visited: &mut [u32],
        gen: u32,
        stack: &mut Vec<u32>,
        start_pc: u32,
        start: usize,
        input: &str,
        byte_pos: usize,
        prev_char: Option<char>,
        next_char_cached: &mut Option<Option<char>>,
    ) {
        if !self.eps_ranges.is_empty() {
            let (off, len) = self.eps_ranges[start_pc as usize];
            if len != CLOSURE_HAS_ASSERT {
                let s = off as usize;
                let e = s + len as usize;
                for &t in &self.eps_pool[s..e] {
                    let idx = t as usize;
                    if visited[idx] != gen {
                        visited[idx] = gen;
                        out.push(Thread0 { pc: t, start });
                    }
                }
                return;
            }
        }

        let input_len = input.len();
        let next_char = *next_char_cached.get_or_insert_with(|| char_at(input, byte_pos));
        stack.clear();
        stack.push(start_pc);

        while let Some(pc) = stack.pop() {
            let idx = pc as usize;
            if visited[idx] == gen {
                continue;
            }
            visited[idx] = gen;
            match self.insts[idx] {
                Inst::Jmp(t) => {
                    if visited[t as usize] != gen {
                        stack.push(t);
                    }
                }
                Inst::Split(a, b) => {
                    if visited[b as usize] != gen {
                        stack.push(b);
                    }
                    if visited[a as usize] != gen {
                        stack.push(a);
                    }
                }
                Inst::Save(_) => {
                    let ni = idx + 1;
                    if visited[ni] != gen {
                        stack.push(ni as u32);
                    }
                }
                Inst::AssertStart { multiline } => {
                    if byte_pos == 0 || (multiline && prev_char.is_some_and(is_line_terminator)) {
                        let ni = idx + 1;
                        if visited[ni] != gen {
                            stack.push(ni as u32);
                        }
                    }
                }
                Inst::AssertEnd { multiline } => {
                    if byte_pos == input_len
                        || (multiline && next_char.is_some_and(is_line_terminator))
                    {
                        let ni = idx + 1;
                        if visited[ni] != gen {
                            stack.push(ni as u32);
                        }
                    }
                }
                Inst::AssertWordBoundary { negated } => {
                    let prev_word = prev_char.is_some_and(is_word_char);
                    let next_word = next_char.is_some_and(is_word_char);
                    if (prev_word != next_word) ^ negated {
                        let ni = idx + 1;
                        if visited[ni] != gen {
                            stack.push(ni as u32);
                        }
                    }
                }
                Inst::Char { .. } | Inst::Any { .. } | Inst::Class(_) | Inst::Match => {
                    out.push(Thread0 { pc, start });
                }
            }
        }
    }

    fn find_span_vec(
        &self,
        input: &str,
        start_byte: usize,
        sc: &mut ExecScratch,
    ) -> Option<(usize, usize)> {
        let bytes = input.as_bytes();
        let prefix_active = !self.anchored_start && self.prefix.is_active();
        let start_pc = if self.anchored_start { 3 } else { 0 };

        let mut pos = start_byte;
        if prefix_active {
            pos = self.prefix.find(bytes, pos)?;
        }

        sc.cur0.clear();
        sc.next0.clear();
        sc.visited.fill(0);
        let mut gen: u32 = 1;

        let init_prev = if self.has_assertions {
            prev_char_at(input, pos)
        } else {
            None
        };
        let mut init_next_cached = None;
        self.add_thread0_vec(
            &mut sc.cur0,
            &mut sc.visited,
            gen,
            &mut sc.stack_u32,
            start_pc,
            pos,
            input,
            pos,
            init_prev,
            &mut init_next_cached,
        );

        let mut best: Option<(usize, usize)> = None;

        loop {
            gen = gen.wrapping_add(1);
            if gen == 0 {
                sc.visited.fill(0);
                gen = 1;
            }
            sc.next0.clear();

            let (b0, c, next_pos) = if pos < bytes.len() {
                let b0 = bytes[pos];
                if b0 < 0x80 {
                    (b0, b0 as char, pos + 1)
                } else {
                    let ch = input[pos..].chars().next().unwrap();
                    (b0, ch, pos + ch.len_utf8())
                }
            } else {
                (0u8, '\0', pos)
            };
            let has_char = pos < bytes.len();
            let prev_after = if has_char && self.has_assertions {
                Some(c)
            } else {
                None
            };
            let mut after_ch_cached = None;

            let mut jumped_to: Option<usize> = None;

            for i in 0..sc.cur0.len() {
                let thread = sc.cur0[i];
                let pc = thread.pc as usize;
                match self.insts[pc] {
                    Inst::Match => {
                        best = Some((thread.start, pos));
                        break;
                    }
                    Inst::Char { ch, ignore_case } => {
                        if has_char {
                            let matched = if b0 < 0x80 {
                                match_char_ascii(b0, ch, ignore_case)
                            } else {
                                match_char_unicode(c, ch, ignore_case)
                            };
                            if matched {
                                self.add_thread0_vec(
                                    &mut sc.next0,
                                    &mut sc.visited,
                                    gen,
                                    &mut sc.stack_u32,
                                    thread.pc + 1,
                                    thread.start,
                                    input,
                                    next_pos,
                                    prev_after,
                                    &mut after_ch_cached,
                                );
                            }
                        }
                    }
                    Inst::Any { dot_all } => {
                        if has_char {
                            if pc == 1 {
                                if best.is_some() {
                                    continue;
                                }
                                if sc.next0.is_empty() && prefix_active {
                                    debug_assert_eq!(i + 1, sc.cur0.len());
                                    if let Some(jp) = self.prefix.find(bytes, next_pos) {
                                        jumped_to = Some(jp);
                                    } else {
                                        jumped_to = Some(usize::MAX);
                                    }
                                    break;
                                }
                                self.add_thread0_vec(
                                    &mut sc.next0,
                                    &mut sc.visited,
                                    gen,
                                    &mut sc.stack_u32,
                                    2,
                                    next_pos,
                                    input,
                                    next_pos,
                                    prev_after,
                                    &mut after_ch_cached,
                                );
                            } else {
                                let ok = if b0 < 0x80 {
                                    dot_all || (b0 != b'\n' && b0 != b'\r')
                                } else {
                                    dot_all || !is_line_terminator(c)
                                };
                                if ok {
                                    self.add_thread0_vec(
                                        &mut sc.next0,
                                        &mut sc.visited,
                                        gen,
                                        &mut sc.stack_u32,
                                        thread.pc + 1,
                                        thread.start,
                                        input,
                                        next_pos,
                                        prev_after,
                                        &mut after_ch_cached,
                                    );
                                }
                            }
                        }
                    }
                    Inst::Class(cls_idx) => {
                        if has_char {
                            let ok = if b0 < 0x80 {
                                self.classes[cls_idx as usize].matches_ascii_byte(b0)
                            } else {
                                self.classes[cls_idx as usize].matches(c)
                            };
                            if ok {
                                self.add_thread0_vec(
                                    &mut sc.next0,
                                    &mut sc.visited,
                                    gen,
                                    &mut sc.stack_u32,
                                    thread.pc + 1,
                                    thread.start,
                                    input,
                                    next_pos,
                                    prev_after,
                                    &mut after_ch_cached,
                                );
                            }
                        }
                    }
                    Inst::Jmp(_)
                    | Inst::Split(_, _)
                    | Inst::Save(_)
                    | Inst::AssertStart { .. }
                    | Inst::AssertEnd { .. }
                    | Inst::AssertWordBoundary { .. } => {}
                }
            }

            if let Some(jp) = jumped_to {
                if jp == usize::MAX {
                    break;
                }
                pos = jp;
                sc.cur0.clear();
                gen = gen.wrapping_add(1);
                if gen == 0 {
                    sc.visited.fill(0);
                    gen = 1;
                }
                let jp_prev = if self.has_assertions {
                    prev_char_at(input, pos)
                } else {
                    None
                };
                let mut jp_next_cached = None;
                self.add_thread0_vec(
                    &mut sc.cur0,
                    &mut sc.visited,
                    gen,
                    &mut sc.stack_u32,
                    0,
                    pos,
                    input,
                    pos,
                    jp_prev,
                    &mut jp_next_cached,
                );
                continue;
            }

            if sc.next0.is_empty() || !has_char {
                break;
            }

            core::mem::swap(&mut sc.cur0, &mut sc.next0);
            pos = next_pos;
        }

        best
    }

    #[allow(clippy::too_many_arguments)]
    fn add_thread_slots(
        &self,
        list: &mut Vec<ThreadSlots>,
        arena: &mut SlotArena,
        visited: &mut [u32],
        gen: u32,
        stack: &mut Vec<(u32, u32)>,
        start_pc: u32,
        start_slots: u32,
        input_len: usize,
        byte_pos: usize,
        prev_char: Option<char>,
        next_char: Option<char>,
    ) {
        stack.clear();
        stack.push((start_pc, start_slots));

        while let Some((pc, mut slots_id)) = stack.pop() {
            let idx = pc as usize;
            if visited[idx] == gen {
                arena.dec_ref(slots_id);
                continue;
            }
            visited[idx] = gen;

            match self.insts[idx] {
                Inst::Jmp(target) => {
                    if visited[target as usize] != gen {
                        stack.push((target, slots_id));
                    } else {
                        arena.dec_ref(slots_id);
                    }
                }
                Inst::Split(first, second) => {
                    let vf = visited[first as usize] == gen;
                    let vs = visited[second as usize] == gen;
                    match (vf, vs) {
                        (true, true) => arena.dec_ref(slots_id),
                        (false, true) => stack.push((first, slots_id)),
                        (true, false) => stack.push((second, slots_id)),
                        (false, false) => {
                            arena.inc_ref(slots_id);
                            stack.push((second, slots_id));
                            stack.push((first, slots_id));
                        }
                    }
                }
                Inst::Save(slot) => {
                    let s = slot as usize;
                    if s < arena.stride {
                        slots_id = arena.write_slot(slots_id, s, byte_pos);
                    }
                    let ni = idx + 1;
                    if visited[ni] != gen {
                        stack.push((ni as u32, slots_id));
                    } else {
                        arena.dec_ref(slots_id);
                    }
                }
                Inst::AssertStart { multiline } => {
                    let ok = byte_pos == 0
                        || (multiline && prev_char.is_some_and(is_line_terminator));
                    let ni = idx + 1;
                    if ok && visited[ni] != gen {
                        stack.push((ni as u32, slots_id));
                    } else {
                        arena.dec_ref(slots_id);
                    }
                }
                Inst::AssertEnd { multiline } => {
                    let ok = byte_pos == input_len
                        || (multiline && next_char.is_some_and(is_line_terminator));
                    let ni = idx + 1;
                    if ok && visited[ni] != gen {
                        stack.push((ni as u32, slots_id));
                    } else {
                        arena.dec_ref(slots_id);
                    }
                }
                Inst::AssertWordBoundary { negated } => {
                    let prev_word = prev_char.is_some_and(is_word_char);
                    let next_word = next_char.is_some_and(is_word_char);
                    let is_boundary = prev_word != next_word;
                    let ni = idx + 1;
                    if (is_boundary ^ negated) && visited[ni] != gen {
                        stack.push((ni as u32, slots_id));
                    } else {
                        arena.dec_ref(slots_id);
                    }
                }
                Inst::Char { .. } | Inst::Any { .. } | Inst::Class(_) | Inst::Match => {
                    list.push(ThreadSlots { pc, slots_id });
                }
            }
        }
    }

    fn find_anchored_captures(
        &self,
        input: &str,
        m_start: usize,
        limit_end: Option<usize>,
        sc: &mut ExecScratch,
    ) -> Option<RegExpMatch> {
        let bytes = input.as_bytes();
        let stride = (self.group_count + 1) * 2;
        sc.arena.reset(stride);
        sc.cur_slots.clear();
        sc.next_slots.clear();
        sc.visited.fill(0);
        let mut gen: u32 = 1;

        let init_id = sc.arena.alloc_empty();
        let init_prev = if self.has_assertions {
            prev_char_at(input, m_start)
        } else {
            None
        };
        let init_next = if self.has_assertions {
            char_at(input, m_start)
        } else {
            None
        };
        self.add_thread_slots(
            &mut sc.cur_slots,
            &mut sc.arena,
            &mut sc.visited,
            gen,
            &mut sc.stack_slots,
            3,
            init_id,
            bytes.len(),
            m_start,
            init_prev,
            init_next,
        );

        let mut pos = m_start;
        let mut best_match: Option<u32> = None;

        loop {
            gen = gen.wrapping_add(1);
            if gen == 0 {
                sc.visited.fill(0);
                gen = 1;
            }
            sc.next_slots.clear();

            let at_limit = limit_end.is_some_and(|e| pos >= e);
            let has_char = !at_limit && pos < bytes.len();
            let (b0, c, next_pos) = if has_char {
                let b0 = bytes[pos];
                if b0 < 0x80 {
                    (b0, b0 as char, pos + 1)
                } else {
                    let ch = input[pos..].chars().next().unwrap();
                    (b0, ch, pos + ch.len_utf8())
                }
            } else {
                (0u8, '\0', pos)
            };
            let prev_after = if has_char && self.has_assertions {
                Some(c)
            } else {
                None
            };
            let after_ch = if has_char && self.has_assertions {
                char_at(input, next_pos)
            } else {
                None
            };

            for i in 0..sc.cur_slots.len() {
                let thread = sc.cur_slots[i];
                let pc = thread.pc as usize;
                let inst = self.insts[pc];
                if matches!(inst, Inst::Match) {
                    if let Some(old) = best_match.replace(thread.slots_id) {
                        sc.arena.dec_ref(old);
                    }
                    for &rem in &sc.cur_slots[i + 1..] {
                        sc.arena.dec_ref(rem.slots_id);
                    }
                    break;
                }
                if !has_char {
                    sc.arena.dec_ref(thread.slots_id);
                    continue;
                }
                let matched = match inst {
                    Inst::Char { ch, ignore_case } => {
                        if b0 < 0x80 {
                            match_char_ascii(b0, ch, ignore_case)
                        } else {
                            match_char_unicode(c, ch, ignore_case)
                        }
                    }
                    Inst::Any { dot_all } => {
                        if b0 < 0x80 {
                            dot_all || (b0 != b'\n' && b0 != b'\r')
                        } else {
                            dot_all || !is_line_terminator(c)
                        }
                    }
                    Inst::Class(cls_idx) => {
                        if b0 < 0x80 {
                            self.classes[cls_idx as usize].matches_ascii_byte(b0)
                        } else {
                            self.classes[cls_idx as usize].matches(c)
                        }
                    }
                    Inst::Jmp(_)
                    | Inst::Split(_, _)
                    | Inst::Save(_)
                    | Inst::AssertStart { .. }
                    | Inst::AssertEnd { .. }
                    | Inst::AssertWordBoundary { .. }
                    | Inst::Match => false,
                };
                if matched {
                    self.add_thread_slots(
                        &mut sc.next_slots,
                        &mut sc.arena,
                        &mut sc.visited,
                        gen,
                        &mut sc.stack_slots,
                        thread.pc + 1,
                        thread.slots_id,
                        bytes.len(),
                        next_pos,
                        prev_after,
                        after_ch,
                    );
                } else {
                    sc.arena.dec_ref(thread.slots_id);
                }
            }
            sc.cur_slots.clear();

            if sc.next_slots.is_empty() || !has_char {
                break;
            }

            core::mem::swap(&mut sc.cur_slots, &mut sc.next_slots);
            pos = next_pos;
        }

        let best_id = best_match?;
        let slots = sc.arena.slice(best_id);
        let start = slots[0];
        let end = slots[1];
        if start == UNSET || end == UNSET {
            return None;
        }
        let mut captures = Vec::with_capacity(self.group_count + 1);
        for g in 0..=self.group_count {
            let s = slots[g * 2];
            let e = slots[g * 2 + 1];
            captures.push(if s != UNSET && e != UNSET {
                Some((s, e))
            } else {
                None
            });
        }
        Some(RegExpMatch {
            start,
            end,
            captures,
        })
    }

    fn find_at_with_scratch(
        &self,
        input: &str,
        start_byte: usize,
        sc: &mut ExecScratch,
    ) -> Option<RegExpMatch> {
        if start_byte > input.len() || !input.is_char_boundary(start_byte) {
            return None;
        }
        if self.anchored_start && start_byte > 0 {
            return None;
        }
        if self.group_count == 0 {
            let (s, e) = if self.insts.len() <= 64 {
                self.find_span_stack64(input, start_byte)?
            } else {
                self.find_span_vec(input, start_byte, sc)?
            };
            return Some(RegExpMatch {
                start: s,
                end: e,
                captures: vec![Some((s, e))],
            });
        }

        if self.anchored_start && input.len() <= 128 {
            return self.find_anchored_captures(input, 0, None, sc);
        }

        let (m_start, m_end) = if self.insts.len() <= 64 {
            self.find_span_stack64(input, start_byte)?
        } else {
            self.find_span_vec(input, start_byte, sc)?
        };
        self.find_anchored_captures(input, m_start, Some(m_end), sc)
    }
}

/// Expands ECMAScript replacement tokens (`$$`, `$&`, `$1`..`$9`) into `out`.
fn expand_replacement(out: &mut String, input: &str, m: &RegExpMatch, replacement: &str) {
    let bytes = replacement.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'$' => {
                    out.push('$');
                    i += 2;
                    continue;
                }
                b'&' => {
                    out.push_str(m.as_str(input));
                    i += 2;
                    continue;
                }
                b'1'..=b'9' => {
                    let idx = (bytes[i + 1] - b'0') as usize;
                    if let Some(captured) = m.group(input, idx) {
                        out.push_str(captured);
                    }
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        let ch = replacement[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_anchors_and_dot() {
        let re = RegExp::new("^hello.world$", "").unwrap();
        assert!(re.is_match("hello world"));
        assert!(re.is_match("hello-world"));
        assert!(!re.is_match("hello\nworld"));
        assert!(!re.is_match("say hello world"));

        // dotAll (`s`) allows `.` to match newlines.
        let re_s = RegExp::new("^hello.world$", "s").unwrap();
        assert!(re_s.is_match("hello\nworld"));
    }

    #[test]
    fn flags_ignore_case_and_multiline() {
        let re_i = RegExp::new("kaleidoscope", "i").unwrap();
        let m = re_i.find("Welcome to KaLeIdOsCoPe!").unwrap();
        assert_eq!(m.as_str("Welcome to KaLeIdOsCoPe!"), "KaLeIdOsCoPe");

        let re_m = RegExp::new("^item=\\d+$", "m").unwrap();
        let text = "header\nitem=42\nfooter\nitem=99";
        let matches = re_m.find_all(text);
        assert_eq!(matches.len(), 2);
        assert_eq!(matches[0].as_str(text), "item=42");
        assert_eq!(matches[1].as_str(text), "item=99");
    }

    #[test]
    fn character_classes_and_shorthands() {
        let re = RegExp::new("^[a-zA-Z_][\\w]*\\s*=\\s*[^\\s;]+;$", "").unwrap();
        assert!(re.is_match("foo_1 = 42;"));
        assert!(!re.is_match("1foo = 42;"));

        let negated = RegExp::new("[^0-9]+", "").unwrap();
        let m = negated.find("1234abc567").unwrap();
        assert_eq!(m.as_str("1234abc567"), "abc");

        let ci_class = RegExp::new("^[a-f]+$", "i").unwrap();
        assert!(ci_class.is_match("DeAdBeEf"));
        assert!(!ci_class.is_match("DeAdBeEg"));
    }

    #[test]
    fn greedy_and_lazy_quantifiers_with_captures() {
        let greedy = RegExp::new("<(.+)>", "").unwrap();
        let html = "<b>one</b><i>two</i>";
        let mg = greedy.find(html).unwrap();
        assert_eq!(mg.group(html, 1), Some("b>one</b><i>two</i"));

        let lazy = RegExp::new("<(.+?)>", "").unwrap();
        let ml = lazy.find(html).unwrap();
        assert_eq!(ml.group(html, 1), Some("b"));

        let bounded = RegExp::new("^a{2,4}b{1,2}?c$", "").unwrap();
        assert!(!bounded.is_match("abc"));
        assert!(bounded.is_match("aabc"));
        assert!(bounded.is_match("aaaabbc"));
        assert!(!bounded.is_match("aaaaabc"));
    }

    #[test]
    fn alternation_and_nested_captures() {
        let re = RegExp::new("(cat|dog)-(\\d{2,4})", "").unwrap();
        let m = re.find("pet: dog-2026!").unwrap();
        assert_eq!(m.as_str("pet: dog-2026!"), "dog-2026");
        assert_eq!(m.group("pet: dog-2026!", 1), Some("dog"));
        assert_eq!(m.group("pet: dog-2026!", 2), Some("2026"));

        let non_cap = RegExp::new("(?:https?|ftp)://([^/]+)", "").unwrap();
        let url = "https://kaleidoscope.sex/index.html";
        let mu = non_cap.find(url).unwrap();
        assert_eq!(non_cap.group_count(), 1);
        assert_eq!(mu.group(url, 1), Some("kaleidoscope.sex"));
    }

    #[test]
    fn global_exec_and_replace_all() {
        let mut re = RegExp::new("(\\w+)=(\\d+)", "g").unwrap();
        let input = "a=1, b=22, c=333";
        let m1 = re.exec(input).unwrap();
        assert_eq!(m1.as_str(input), "a=1");
        let m2 = re.exec(input).unwrap();
        assert_eq!(m2.as_str(input), "b=22");
        let m3 = re.exec(input).unwrap();
        assert_eq!(m3.as_str(input), "c=333");
        assert!(re.exec(input).is_none());
        assert_eq!(re.last_index, 0);

        let replaced = re.replace_all(input, "$1:$2");
        assert_eq!(replaced, "a:1, b:22, c:333");

        let wrapped = re.replace_all("x=7 y=8", "[$&]");
        assert_eq!(wrapped, "[x=7] [y=8]");

        let dollar = re.replace("x=7", "$$1=$2");
        assert_eq!(dollar, "$1=7");
    }

    #[test]
    fn adversarial_redos_linear_time_check() {
        // Classic catastrophic backtracking ReDoS patterns:
        // On a backtracking engine, `(a+)+b` against 30+ 'a's takes O(2^N) time.
        // On Thompson NFA / PikeVM, even 2,000 'a's runs in strictly O(N * M) time.
        let re1 = RegExp::new("^(a+)+b$", "").unwrap();
        let mut evil = String::with_capacity(2001);
        for _ in 0..2000 {
            evil.push('a');
        }
        evil.push('c');
        assert!(!re1.is_match(&evil));

        // Positive match at the end of 2,000 'a's also completes linearly.
        evil.pop();
        evil.push('b');
        let m = re1.find(&evil).unwrap();
        assert_eq!(m.start, 0);
        assert_eq!(m.end, 2001);

        // Nested alternation + Kleene star ReDoS: `(a|aa)+b`
        let re2 = RegExp::new("^(a|aa)+b$", "").unwrap();
        let mut evil2 = String::with_capacity(1001);
        for _ in 0..1000 {
            evil2.push('a');
        }
        evil2.push('!');
        assert!(!re2.is_match(&evil2));
    }

    #[test]
    fn error_handling_invalid_patterns() {
        assert_eq!(RegExp::new("abc", "z").unwrap_err(), RegExpError::InvalidFlag('z'));
        assert_eq!(RegExp::new("(abc", "").unwrap_err(), RegExpError::UnclosedGroup);
        assert_eq!(RegExp::new("abc)", "").unwrap_err(), RegExpError::UnmatchedParen);
        assert_eq!(RegExp::new("[abc", "").unwrap_err(), RegExpError::UnclosedClass);
        assert_eq!(RegExp::new("[z-a]", "").unwrap_err(), RegExpError::InvalidClassRange);
        assert_eq!(RegExp::new("*abc", "").unwrap_err(), RegExpError::NothingToRepeat);
        assert_eq!(RegExp::new("a{5,2}", "").unwrap_err(), RegExpError::InvalidQuantifier);
        assert_eq!(RegExp::new("abc\\", "").unwrap_err(), RegExpError::TrailingEscape);
        assert_eq!(
            RegExp::new("a{100000}", "").unwrap_err(),
            RegExpError::PatternTooLarge
        );
    }

    #[test]
    fn empty_matches_do_not_repeat_after_a_later_empty_match() {
        // `$` matches once, at the end; it used to be found again from every position.
        let re = RegExp::new("$", "g").unwrap();
        let all = re.find_all("abc");
        assert_eq!(all.len(), 1);
        assert_eq!((all[0].start, all[0].end), (3, 3));
        assert_eq!(re.replace_all("abc", "X"), "abcX");

        // Empty matches between characters still occur once per position.
        let empty = RegExp::new("", "g").unwrap();
        assert_eq!(empty.find_all("ab").len(), 3);
        assert_eq!(empty.replace_all("ab", "-"), "-a-b-");

        // Mixed: `b*` on "abc" matches "" at 0, "b" at 1, "" at 2 and "" at 3.
        let bs = RegExp::new("b*", "g").unwrap();
        assert_eq!(bs.replace_all("abc", "X"), "XaXXcX");
        assert_eq!(RegExp::new("$", "g").unwrap().replace_all("", "X"), "X");
    }
}
