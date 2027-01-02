// SPDX-License-Identifier: GPL-3.0-only
//! CSS Selectors Level 4, CSS Nesting Desugarer, CSS Math Functions,
//! Custom Properties (`var()` / `@property`), and `@media` / `@supports` Evaluator.
//!
//! Pure `#![no_std]` + `alloc` implementation with `#![forbid(unsafe_code)]` and zero
//! external crate dependencies.

#![forbid(unsafe_code)]

#[cfg(test)]
extern crate alloc;

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Add;

// ===========================================================================
// 1. Self-Contained DOM Tree for Selector Matching
// ===========================================================================

/// Node index inside [`DomTree`].
pub type NodeId = usize;

/// Interactive / form pseudo-class state flags on a [`DomElement`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ElementState {
    pub hover: bool,
    pub focus: bool,
    pub active: bool,
    pub checked: bool,
    pub disabled: bool,
    pub visited: bool,
    pub link: bool,
}

/// A DOM element node used by [`Selector4::matches`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomElement {
    pub tag: String,
    pub id: Option<String>,
    pub classes: Vec<String>,
    pub attributes: BTreeMap<String, String>,
    pub state: ElementState,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
    pub has_text_content: bool,
}

impl DomElement {
    pub fn new(tag: &str) -> Self {
        Self {
            tag: tag.to_ascii_lowercase(),
            id: None,
            classes: Vec::new(),
            attributes: BTreeMap::new(),
            state: ElementState::default(),
            parent: None,
            children: Vec::new(),
            has_text_content: false,
        }
    }

    pub fn with_id(mut self, id: &str) -> Self {
        self.id = Some(id.to_string());
        self.attributes.insert("id".to_string(), id.to_string());
        self
    }

    pub fn with_class(mut self, cls: &str) -> Self {
        for part in cls.split_ascii_whitespace() {
            if !part.is_empty() && !self.classes.iter().any(|c| c == part) {
                self.classes.push(part.to_string());
            }
        }
        self
    }

    pub fn with_attr(mut self, name: &str, value: &str) -> Self {
        let key = name.to_ascii_lowercase();
        if key == "id" {
            self.id = Some(value.to_string());
        } else if key == "class" {
            for part in value.split_ascii_whitespace() {
                if !part.is_empty() && !self.classes.iter().any(|c| c == part) {
                    self.classes.push(part.to_string());
                }
            }
        }
        self.attributes.insert(key, value.to_string());
        self
    }

    pub fn with_state(mut self, state: ElementState) -> Self {
        self.state = state;
        self
    }
}

/// Arena-backed DOM tree for Selectors Level 4 matching.
#[derive(Clone, Debug, Default)]
pub struct DomTree {
    nodes: Vec<DomElement>,
}

impl DomTree {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn add_node(&mut self, elem: DomElement) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(elem);
        id
    }

    pub fn add_child(&mut self, parent: NodeId, mut elem: DomElement) -> NodeId {
        elem.parent = Some(parent);
        let id = self.nodes.len();
        self.nodes.push(elem);
        if let Some(p) = self.nodes.get_mut(parent) {
            p.children.push(id);
        }
        id
    }

    pub fn get(&self, id: NodeId) -> Option<&DomElement> {
        self.nodes.get(id)
    }

    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut DomElement> {
        self.nodes.get_mut(id)
    }

    pub fn prev_sibling(&self, node: NodeId) -> Option<NodeId> {
        let siblings = &self.nodes.get(self.nodes.get(node)?.parent?)?.children;
        let pos = siblings.iter().position(|&c| c == node)?;
        pos.checked_sub(1).map(|i| siblings[i])
    }

    pub fn next_sibling(&self, node: NodeId) -> Option<NodeId> {
        let siblings = &self.nodes.get(self.nodes.get(node)?.parent?)?.children;
        let pos = siblings.iter().position(|&c| c == node)?;
        siblings.get(pos + 1).copied()
    }
}

// ===========================================================================
// 2. CSS Selectors Level 4: AST, Parser, Specificity & Matcher
// ===========================================================================

/// Selector specificity tuple `(id, class/attr/pseudo-class, type/pseudo-element)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Specificity(pub u32, pub u32, pub u32);

impl Specificity {
    pub const ZERO: Self = Self(0, 0, 0);

    #[inline]
    pub const fn new(id: u32, class: u32, ty: u32) -> Self {
        Self(id, class, ty)
    }

    #[inline]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(
            self.0.saturating_add(rhs.0),
            self.1.saturating_add(rhs.1),
            self.2.saturating_add(rhs.2),
        )
    }
}

impl Add for Specificity {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        self.saturating_add(rhs)
    }
}

/// Errors returned while parsing a Selectors Level 4 string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectorError {
    Empty,
    UnexpectedToken(String),
    UnclosedParen,
    UnclosedBracket,
    InvalidNthSyntax(String),
    EmptyArgumentList,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combinator {
    Descendant,
    Child,
    NextSibling,
    SubsequentSibling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttrOp {
    Exists,
    Exact,
    Includes,
    DashMatch,
    Prefix,
    Suffix,
    Substring,
}

/// Parsed `An+B` microsyntax formula.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnPlusB {
    pub a: i32,
    pub b: i32,
}

impl AnPlusB {
    /// Checks whether a 1-based index matches `An + B` for some integer `n >= 0`.
    #[inline]
    pub fn matches_index(self, index: i32) -> bool {
        if index <= 0 {
            return false;
        }
        let i = index as i64;
        let a = self.a as i64;
        let b = self.b as i64;
        if a == 0 {
            i == b
        } else if a > 0 {
            i >= b && (i - b) % a == 0
        } else {
            i <= b && (b - i) % (-a) == 0
        }
    }
}

/// A relative selector used inside `:has(...)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelativeSelector {
    pub leading: Combinator,
    pub selector: ComplexSelector,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SimpleSelector {
    Universal,
    Type(String),
    Id(String),
    Class(String),
    Attr {
        name: String,
        op: AttrOp,
        value: Option<String>,
        case_insensitive: bool,
    },
    PseudoElement(String),
    PseudoClass(String),
    Is(Vec<ComplexSelector>),
    Where(Vec<ComplexSelector>),
    Not(Vec<ComplexSelector>),
    Has(Vec<RelativeSelector>),
    NthChild {
        anb: AnPlusB,
        of: Option<Vec<ComplexSelector>>,
        from_last: bool,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompoundSelector {
    pub parts: Vec<SimpleSelector>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComplexSelector {
    pub head: CompoundSelector,
    pub tail: Vec<(Combinator, CompoundSelector)>,
}

/// A parsed CSS Selectors Level 4 selector (single or comma-separated list).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selector4 {
    pub selectors: Vec<ComplexSelector>,
}

impl Selector4 {
    pub fn parse(input: &str) -> Result<Self, SelectorError> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(SelectorError::Empty);
        }
        let segments = split_top_level(trimmed, ',')?;
        let mut selectors = Vec::with_capacity(segments.len());
        for seg in segments {
            let s = seg.trim();
            if s.is_empty() {
                return Err(SelectorError::UnexpectedToken(",".to_string()));
            }
            selectors.push(parse_complex_selector(s)?);
        }
        Ok(Self { selectors })
    }

    pub fn specificity(&self) -> Specificity {
        max_spec(&self.selectors)
    }

    pub fn matches(&self, tree: &DomTree, node: NodeId) -> bool {
        self.selectors.iter().any(|sel| match_complex(tree, node, sel))
    }
}

impl ComplexSelector {
    pub fn specificity(&self) -> Specificity {
        let mut spec = compound_spec(&self.head);
        for (_, comp) in &self.tail {
            spec = spec + compound_spec(comp);
        }
        spec
    }
}

fn max_spec(list: &[ComplexSelector]) -> Specificity {
    list.iter().map(ComplexSelector::specificity).max().unwrap_or(Specificity::ZERO)
}

fn compound_spec(comp: &CompoundSelector) -> Specificity {
    comp.parts.iter().fold(Specificity::ZERO, |acc, p| acc + simple_spec(p))
}

fn simple_spec(simple: &SimpleSelector) -> Specificity {
    match simple {
        SimpleSelector::Universal | SimpleSelector::Where(_) => Specificity::ZERO,
        SimpleSelector::Type(_) | SimpleSelector::PseudoElement(_) => Specificity(0, 0, 1),
        SimpleSelector::Id(_) => Specificity(1, 0, 0),
        SimpleSelector::Class(_)
        | SimpleSelector::Attr { .. }
        | SimpleSelector::PseudoClass(_) => Specificity(0, 1, 0),
        SimpleSelector::Is(list) | SimpleSelector::Not(list) => max_spec(list),
        SimpleSelector::Has(list) => list
            .iter()
            .map(|r| r.selector.specificity())
            .max()
            .unwrap_or(Specificity::ZERO),
        SimpleSelector::NthChild { of, .. } => {
            Specificity(0, 1, 0) + of.as_deref().map(max_spec).unwrap_or(Specificity::ZERO)
        }
    }
}

fn split_top_level(input: &str, delim: char) -> Result<Vec<&str>, SelectorError> {
    let bytes = input.as_bytes();
    let delim_b = delim as u8;
    let is_ascii_delim = delim.is_ascii();
    let (mut out, mut pdepth, mut bdepth, mut quote, mut esc, mut start) =
        (Vec::new(), 0usize, 0usize, None::<u8>, false, 0usize);
    if is_ascii_delim {
        for (idx, &b) in bytes.iter().enumerate() {
            if esc {
                esc = false;
                continue;
            }
            if b == b'\\' {
                esc = true;
                continue;
            }
            if let Some(q) = quote {
                if b == q {
                    quote = None;
                }
                continue;
            }
            match b {
                b'"' | b'\'' => quote = Some(b),
                b'(' => pdepth += 1,
                b')' => {
                    pdepth = pdepth
                        .checked_sub(1)
                        .ok_or_else(|| SelectorError::UnexpectedToken(")".into()))?;
                }
                b'[' => bdepth += 1,
                b']' => {
                    bdepth = bdepth
                        .checked_sub(1)
                        .ok_or_else(|| SelectorError::UnexpectedToken("]".into()))?;
                }
                c if c == delim_b && pdepth == 0 && bdepth == 0 => {
                    out.push(&input[start..idx]);
                    start = idx + 1;
                }
                _ => {}
            }
        }
    } else {
        for (idx, ch) in input.char_indices() {
            if esc {
                esc = false;
                continue;
            }
            if ch == '\\' {
                esc = true;
                continue;
            }
            if let Some(q) = quote {
                if ch as u32 == q as u32 {
                    quote = None;
                }
                continue;
            }
            match ch {
                '"' | '\'' => quote = Some(ch as u8),
                '(' => pdepth += 1,
                ')' => {
                    pdepth = pdepth
                        .checked_sub(1)
                        .ok_or_else(|| SelectorError::UnexpectedToken(")".into()))?;
                }
                '[' => bdepth += 1,
                ']' => {
                    bdepth = bdepth
                        .checked_sub(1)
                        .ok_or_else(|| SelectorError::UnexpectedToken("]".into()))?;
                }
                c if c == delim && pdepth == 0 && bdepth == 0 => {
                    out.push(&input[start..idx]);
                    start = idx + ch.len_utf8();
                }
                _ => {}
            }
        }
    }
    if pdepth != 0 {
        return Err(SelectorError::UnclosedParen);
    }
    if bdepth != 0 {
        return Err(SelectorError::UnclosedBracket);
    }
    out.push(&input[start..]);
    Ok(out)
}

struct Cursor<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(src: &'a str) -> Self { Self { src, pos: 0 } }
    fn rest(&self) -> &'a str { &self.src[self.pos..] }
    fn is_eof(&self) -> bool { self.pos >= self.src.len() }
    fn peek(&self) -> Option<char> { self.rest().chars().next() }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_ws(&mut self) -> bool {
        let start = self.pos;
        while self.peek().map(|c| c.is_ascii_whitespace()).unwrap_or(false) {
            self.bump();
        }
        self.pos > start
    }

    #[inline]
    fn read_ident_str(&mut self) -> &'a str {
        let bytes = self.src.as_bytes();
        let start = self.pos;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        &self.src[start..self.pos]
    }

    #[inline]
    fn read_ident(&mut self) -> String {
        self.read_ident_str().to_string()
    }

    fn read_paren_body(&mut self) -> Result<&'a str, SelectorError> {
        let (start, mut depth, mut quote, mut esc) = (self.pos, 1usize, None::<char>, false);
        while let Some(ch) = self.bump() {
            if esc {
                esc = false;
                continue;
            }
            if ch == '\\' {
                esc = true;
                continue;
            }
            if let Some(q) = quote {
                if ch == q {
                    quote = None;
                }
                continue;
            }
            match ch {
                '"' | '\'' => quote = Some(ch),
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(&self.src[start..self.pos - 1]);
                    }
                }
                _ => {}
            }
        }
        Err(SelectorError::UnclosedParen)
    }

    fn read_quoted(&mut self, quote: char) -> Result<String, SelectorError> {
        let (mut out, mut esc) = (String::new(), false);
        while let Some(ch) = self.bump() {
            if esc {
                out.push(ch);
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == quote {
                return Ok(out);
            } else {
                out.push(ch);
            }
        }
        Err(SelectorError::UnclosedBracket)
    }
}

fn parse_complex_selector(input: &str) -> Result<ComplexSelector, SelectorError> {
    let mut cur = Cursor::new(input);
    cur.skip_ws();
    let head = parse_compound(&mut cur)?;
    let mut tail = Vec::new();
    loop {
        let had_ws = cur.skip_ws();
        if cur.is_eof() {
            break;
        }
        let comb = match cur.peek() {
            Some('>') => { cur.bump(); cur.skip_ws(); Combinator::Child }
            Some('+') => { cur.bump(); cur.skip_ws(); Combinator::NextSibling }
            Some('~') => { cur.bump(); cur.skip_ws(); Combinator::SubsequentSibling }
            Some(_) if had_ws => Combinator::Descendant,
            Some(c) => return Err(SelectorError::UnexpectedToken(c.to_string())),
            None => break,
        };
        tail.push((comb, parse_compound(&mut cur)?));
    }
    Ok(ComplexSelector { head, tail })
}

fn parse_relative_selector(input: &str) -> Result<RelativeSelector, SelectorError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(SelectorError::Empty);
    }
    let (leading, rest) = if let Some(r) = trimmed.strip_prefix('>') {
        (Combinator::Child, r.trim())
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (Combinator::NextSibling, r.trim())
    } else if let Some(r) = trimmed.strip_prefix('~') {
        (Combinator::SubsequentSibling, r.trim())
    } else {
        (Combinator::Descendant, trimmed)
    };
    Ok(RelativeSelector {
        leading,
        selector: parse_complex_selector(rest)?,
    })
}

fn parse_compound(cur: &mut Cursor<'_>) -> Result<CompoundSelector, SelectorError> {
    let mut parts = Vec::new();
    while let Some(ch) = cur.peek() {
        if ch.is_ascii_whitespace() || matches!(ch, '>' | '+' | '~' | ',') {
            break;
        }
        match ch {
            '*' => { cur.bump(); parts.push(SimpleSelector::Universal); }
            '#' => {
                cur.bump();
                let id = cur.read_ident();
                if id.is_empty() { return Err(SelectorError::UnexpectedToken("#".into())); }
                parts.push(SimpleSelector::Id(id));
            }
            '.' => {
                cur.bump();
                let cls = cur.read_ident();
                if cls.is_empty() { return Err(SelectorError::UnexpectedToken(".".into())); }
                parts.push(SimpleSelector::Class(cls));
            }
            '[' => { cur.bump(); parts.push(parse_attr_selector(cur)?); }
            ':' => {
                cur.bump();
                if cur.peek() == Some(':') {
                    cur.bump();
                    let raw = cur.read_ident_str();
                    if raw.is_empty() { return Err(SelectorError::UnexpectedToken("::".into())); }
                    parts.push(SimpleSelector::PseudoElement(ascii_lower_string(raw)));
                } else {
                    let raw = cur.read_ident_str();
                    if raw.is_empty() { return Err(SelectorError::UnexpectedToken(":".into())); }
                    if cur.peek() == Some('(') {
                        cur.bump();
                        let body = cur.read_paren_body()?;
                        parts.push(parse_functional_pseudo(raw, body)?);
                    } else {
                        parts.push(SimpleSelector::PseudoClass(ascii_lower_string(raw)));
                    }
                }
            }
            c if c.is_ascii_alphabetic() || c == '_' || c == '-' => {
                parts.push(SimpleSelector::Type(ascii_lower_string(cur.read_ident_str())));
            }
            other => return Err(SelectorError::UnexpectedToken(other.to_string())),
        }
    }
    if parts.is_empty() {
        return Err(SelectorError::Empty);
    }
    Ok(CompoundSelector { parts })
}

fn parse_attr_selector(cur: &mut Cursor<'_>) -> Result<SimpleSelector, SelectorError> {
    cur.skip_ws();
    let raw_name = cur.read_ident_str();
    if raw_name.is_empty() {
        return Err(SelectorError::UnexpectedToken("[".into()));
    }
    let name = ascii_lower_string(raw_name);
    cur.skip_ws();
    if cur.peek() == Some(']') {
        cur.bump();
        return Ok(SimpleSelector::Attr { name, op: AttrOp::Exists, value: None, case_insensitive: false });
    }
    let op = match cur.bump() {
        Some('=') => AttrOp::Exact,
        Some('~') if cur.bump() == Some('=') => AttrOp::Includes,
        Some('|') if cur.bump() == Some('=') => AttrOp::DashMatch,
        Some('^') if cur.bump() == Some('=') => AttrOp::Prefix,
        Some('$') if cur.bump() == Some('=') => AttrOp::Suffix,
        Some('*') if cur.bump() == Some('=') => AttrOp::Substring,
        _ => return Err(SelectorError::UnexpectedToken("attr-op".into())),
    };
    cur.skip_ws();
    let value = match cur.peek() {
        Some(q @ ('"' | '\'')) => { cur.bump(); cur.read_quoted(q)? }
        Some(_) => {
            let start = cur.pos;
            while let Some(c) = cur.peek() {
                if c.is_ascii_whitespace() || c == ']' { break; }
                cur.bump();
            }
            cur.src[start..cur.pos].to_string()
        }
        None => return Err(SelectorError::UnclosedBracket),
    };
    cur.skip_ws();
    let mut case_insensitive = false;
    if let Some(flag @ ('i' | 'I' | 's' | 'S')) = cur.peek() {
        cur.bump();
        case_insensitive = matches!(flag, 'i' | 'I');
        cur.skip_ws();
    }
    if cur.bump() != Some(']') {
        return Err(SelectorError::UnclosedBracket);
    }
    Ok(SimpleSelector::Attr { name, op, value: Some(value), case_insensitive })
}

fn parse_selector_list_strict(body: &str) -> Result<Vec<ComplexSelector>, SelectorError> {
    let mut list = Vec::new();
    for seg in split_top_level(body, ',')? {
        let s = seg.trim();
        if s.is_empty() {
            return Err(SelectorError::EmptyArgumentList);
        }
        list.push(parse_complex_selector(s)?);
    }
    if list.is_empty() {
        return Err(SelectorError::EmptyArgumentList);
    }
    Ok(list)
}

fn parse_functional_pseudo(name: &str, body: &str) -> Result<SimpleSelector, SelectorError> {
    if name.eq_ignore_ascii_case("is") || name.eq_ignore_ascii_case("where") {
        let mut list = Vec::new();
        for seg in split_top_level(body, ',')? {
            let s = seg.trim();
            if !s.is_empty() {
                if let Ok(sel) = parse_complex_selector(s) {
                    list.push(sel);
                }
            }
        }
        Ok(if name.eq_ignore_ascii_case("is") {
            SimpleSelector::Is(list)
        } else {
            SimpleSelector::Where(list)
        })
    } else if name.eq_ignore_ascii_case("not") {
        Ok(SimpleSelector::Not(parse_selector_list_strict(body)?))
    } else if name.eq_ignore_ascii_case("has") {
        let mut list = Vec::new();
        for seg in split_top_level(body, ',')? {
            let s = seg.trim();
            if s.is_empty() {
                return Err(SelectorError::EmptyArgumentList);
            }
            list.push(parse_relative_selector(s)?);
        }
        if list.is_empty() {
            return Err(SelectorError::EmptyArgumentList);
        }
        Ok(SimpleSelector::Has(list))
    } else if name.eq_ignore_ascii_case("nth-child") || name.eq_ignore_ascii_case("nth-last-child")
    {
        let (anb_str, of_str) = split_nth_of_clause(body)?;
        let anb = parse_an_plus_b(anb_str)?;
        let of = match of_str {
            Some(s) => Some(parse_selector_list_strict(s)?),
            None => None,
        };
        Ok(SimpleSelector::NthChild {
            anb,
            of,
            from_last: name.eq_ignore_ascii_case("nth-last-child"),
        })
    } else {
        Err(SelectorError::UnexpectedToken(format!(":{}()", name.to_ascii_lowercase())))
    }
}

#[inline]
fn ascii_lower_string(s: &str) -> String {
    if s.bytes().any(|b| b.is_ascii_uppercase()) {
        s.to_ascii_lowercase()
    } else {
        s.to_string()
    }
}

fn split_nth_of_clause(body: &str) -> Result<(&str, Option<&str>), SelectorError> {
    let bytes = body.as_bytes();
    let mut depth = 0usize;
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth == 0 && i + 2 <= bytes.len() {
            let is_of = (bytes[i] | 32) == b'o' && (bytes[i + 1] | 32) == b'f';
            let l_ws = i > 0 && bytes[i - 1].is_ascii_whitespace();
            let r_ws = i + 2 < bytes.len() && bytes[i + 2].is_ascii_whitespace();
            if is_of && l_ws && r_ws {
                let right = body[i + 2..].trim();
                if right.is_empty() {
                    return Err(SelectorError::EmptyArgumentList);
                }
                return Ok((body[..i].trim(), Some(right)));
            }
        }
    }
    Ok((body.trim(), None))
}

/// Parses CSS `An+B` microsyntax (`odd`, `even`, `2n+1`, `-n+3`, `3n-1`, `5`, etc.).
pub fn parse_an_plus_b(input: &str) -> Result<AnPlusB, SelectorError> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let skip_ws = |idx: &mut usize| {
        while *idx < len && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };
    skip_ws(&mut i);
    if i >= len {
        return Err(SelectorError::InvalidNthSyntax(input.to_string()));
    }

    // Check `odd` / `even` without allocation.
    let mut end = i;
    while end < len && !bytes[end].is_ascii_whitespace() {
        end += 1;
    }
    let first_tok = &bytes[i..end];
    if first_tok.eq_ignore_ascii_case(b"odd") {
        let mut rest = end;
        skip_ws(&mut rest);
        if rest == len {
            return Ok(AnPlusB { a: 2, b: 1 });
        }
    } else if first_tok.eq_ignore_ascii_case(b"even") {
        let mut rest = end;
        skip_ws(&mut rest);
        if rest == len {
            return Ok(AnPlusB { a: 2, b: 0 });
        }
    }

    // Optional leading sign for A or B.
    let mut sign = 1i32;
    let mut has_sign = false;
    if bytes[i] == b'+' {
        has_sign = true;
        i += 1;
        skip_ws(&mut i);
    } else if bytes[i] == b'-' {
        has_sign = true;
        sign = -1;
        i += 1;
        skip_ws(&mut i);
    }

    // Optional digits.
    let digits_start = i;
    let mut num_val = 0i32;
    while i < len && bytes[i].is_ascii_digit() {
        let d = (bytes[i] - b'0') as i32;
        num_val = num_val
            .checked_mul(10)
            .and_then(|v| if sign >= 0 { v.checked_add(d) } else { v.checked_sub(d) })
            .ok_or_else(|| SelectorError::InvalidNthSyntax(input.to_string()))?;
        i += 1;
    }
    let has_digits = i > digits_start;
    skip_ws(&mut i);

    if i < len && (bytes[i] == b'n' || bytes[i] == b'N') {
        let a = if has_digits {
            num_val
        } else if has_sign {
            sign
        } else {
            1
        };
        i += 1;
        skip_ws(&mut i);
        if i == len {
            return Ok(AnPlusB { a, b: 0 });
        }
        let b_sign = match bytes[i] {
            b'+' => 1i32,
            b'-' => -1i32,
            _ => return Err(SelectorError::InvalidNthSyntax(input.to_string())),
        };
        i += 1;
        skip_ws(&mut i);
        let b_start = i;
        let mut b_val = 0i32;
        while i < len && bytes[i].is_ascii_digit() {
            let d = (bytes[i] - b'0') as i32;
            b_val = b_val
                .checked_mul(10)
                .and_then(|v| if b_sign >= 0 { v.checked_add(d) } else { v.checked_sub(d) })
                .ok_or_else(|| SelectorError::InvalidNthSyntax(input.to_string()))?;
            i += 1;
        }
        if i == b_start {
            return Err(SelectorError::InvalidNthSyntax(input.to_string()));
        }
        skip_ws(&mut i);
        if i != len {
            return Err(SelectorError::InvalidNthSyntax(input.to_string()));
        }
        Ok(AnPlusB { a, b: b_val })
    } else if has_digits && i == len {
        Ok(AnPlusB { a: 0, b: num_val })
    } else {
        Err(SelectorError::InvalidNthSyntax(input.to_string()))
    }
}

fn match_complex(tree: &DomTree, node: NodeId, sel: &ComplexSelector) -> bool {
    match_complex_at(tree, node, sel, sel.tail.len())
}

fn match_complex_at(tree: &DomTree, node: NodeId, sel: &ComplexSelector, step: usize) -> bool {
    let comp = if step == 0 { &sel.head } else { &sel.tail[step - 1].1 };
    if !match_compound(tree, node, comp) {
        return false;
    }
    if step == 0 {
        return true;
    }
    match sel.tail[step - 1].0 {
        Combinator::Child => tree
            .get(node)
            .and_then(|e| e.parent)
            .map(|p| match_complex_at(tree, p, sel, step - 1))
            .unwrap_or(false),
        Combinator::Descendant => {
            let mut cur = tree.get(node).and_then(|e| e.parent);
            while let Some(anc) = cur {
                if match_complex_at(tree, anc, sel, step - 1) {
                    return true;
                }
                cur = tree.get(anc).and_then(|e| e.parent);
            }
            false
        }
        Combinator::NextSibling => {
            let Some(parent) = tree.get(node).and_then(|e| e.parent).and_then(|p| tree.get(p)) else {
                return false;
            };
            let siblings = &parent.children;
            let Some(pos) = siblings.iter().position(|&c| c == node) else {
                return false;
            };
            pos.checked_sub(1)
                .map(|i| match_complex_at(tree, siblings[i], sel, step - 1))
                .unwrap_or(false)
        }
        Combinator::SubsequentSibling => {
            let Some(parent) = tree.get(node).and_then(|e| e.parent).and_then(|p| tree.get(p)) else {
                return false;
            };
            let siblings = &parent.children;
            let Some(pos) = siblings.iter().position(|&c| c == node) else {
                return false;
            };
            siblings[..pos]
                .iter()
                .rev()
                .any(|&sib| match_complex_at(tree, sib, sel, step - 1))
        }
    }
}

fn any_descendant_forward(
    tree: &DomTree,
    node: NodeId,
    sel: &ComplexSelector,
    step: usize,
) -> bool {
    let Some(el) = tree.get(node) else {
        return false;
    };
    for &child in &el.children {
        if match_relative_forward(tree, child, sel, step)
            || any_descendant_forward(tree, child, sel, step)
        {
            return true;
        }
    }
    false
}

fn any_forward_match(
    tree: &DomTree,
    node: NodeId,
    comb: Combinator,
    sel: &ComplexSelector,
    step: usize,
) -> bool {
    match comb {
        Combinator::Child => tree
            .get(node)
            .map(|e| e.children.iter().any(|&c| match_relative_forward(tree, c, sel, step)))
            .unwrap_or(false),
        Combinator::Descendant => any_descendant_forward(tree, node, sel, step),
        Combinator::NextSibling => tree
            .next_sibling(node)
            .map(|n| match_relative_forward(tree, n, sel, step))
            .unwrap_or(false),
        Combinator::SubsequentSibling => {
            let Some(parent) = tree.get(node).and_then(|e| e.parent).and_then(|p| tree.get(p)) else {
                return false;
            };
            let siblings = &parent.children;
            let Some(pos) = siblings.iter().position(|&c| c == node) else {
                return false;
            };
            siblings[pos + 1..]
                .iter()
                .any(|&sib| match_relative_forward(tree, sib, sel, step))
        }
    }
}

fn match_relative(tree: &DomTree, anchor: NodeId, rel: &RelativeSelector) -> bool {
    any_forward_match(tree, anchor, rel.leading, &rel.selector, 0)
}

fn match_relative_forward(tree: &DomTree, node: NodeId, sel: &ComplexSelector, step: usize) -> bool {
    let comp = if step == 0 { &sel.head } else { &sel.tail[step - 1].1 };
    if !match_compound(tree, node, comp) {
        return false;
    }
    if step >= sel.tail.len() {
        return true;
    }
    any_forward_match(tree, node, sel.tail[step].0, sel, step + 1)
}

#[inline]
fn is_expensive_simple(simple: &SimpleSelector) -> bool {
    matches!(
        simple,
        SimpleSelector::Is(_)
            | SimpleSelector::Where(_)
            | SimpleSelector::Not(_)
            | SimpleSelector::Has(_)
            | SimpleSelector::NthChild { .. }
    )
}

fn match_compound(tree: &DomTree, node: NodeId, comp: &CompoundSelector) -> bool {
    if comp.parts.len() <= 1 {
        return comp.parts.iter().all(|p| match_simple(tree, node, p));
    }
    // Check cheap simple selectors (tag, id, class, state, attr) before expensive pseudo-functions.
    let mut has_expensive = false;
    for p in &comp.parts {
        if is_expensive_simple(p) {
            has_expensive = true;
            continue;
        }
        if !match_simple(tree, node, p) {
            return false;
        }
    }
    if !has_expensive {
        return true;
    }
    for p in &comp.parts {
        if is_expensive_simple(p) && !match_simple(tree, node, p) {
            return false;
        }
    }
    true
}

#[inline]
fn contains_ascii_case_insensitive(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    let first = needle[0].to_ascii_lowercase();
    let tail = &needle[1..];
    let limit = haystack.len() - needle.len();
    for i in 0..=limit {
        if haystack[i].to_ascii_lowercase() == first
            && haystack[i + 1..i + needle.len()].eq_ignore_ascii_case(tail)
        {
            return true;
        }
    }
    false
}

fn match_simple(tree: &DomTree, node: NodeId, simple: &SimpleSelector) -> bool {
    let Some(el) = tree.get(node) else { return false };
    match simple {
        SimpleSelector::Universal | SimpleSelector::PseudoElement(_) => true,
        SimpleSelector::Type(t) => {
            el.tag.len() == t.len() && (el.tag == *t || el.tag.eq_ignore_ascii_case(t))
        }
        SimpleSelector::Id(id) => el.id.as_deref() == Some(id.as_str()),
        SimpleSelector::Class(cls) => el.classes.iter().any(|c| c == cls),
        SimpleSelector::Attr { name, op, value, case_insensitive } => {
            let Some(actual) = el.attributes.get(name) else { return false };
            if *op == AttrOp::Exists { return true; }
            let Some(exp) = value.as_deref() else { return false };
            // Byte comparisons: prefix/suffix lengths come from `exp` and need not fall on
            // a char boundary of `actual` (e.g. `[title^=a]` against "é").
            let eq = |a: &[u8], b: &[u8]| if *case_insensitive { a.eq_ignore_ascii_case(b) } else { a == b };
            let (actual_b, exp_b) = (actual.as_bytes(), exp.as_bytes());
            match op {
                AttrOp::Exists => true,
                AttrOp::Exact => eq(actual_b, exp_b),
                AttrOp::Includes => actual.split_ascii_whitespace().any(|w| eq(w.as_bytes(), exp_b)),
                AttrOp::DashMatch => {
                    eq(actual_b, exp_b)
                        || (actual_b.len() > exp_b.len()
                            && actual_b.get(exp_b.len()) == Some(&b'-')
                            && eq(&actual_b[..exp_b.len()], exp_b))
                }
                AttrOp::Prefix => !exp.is_empty() && actual_b.len() >= exp_b.len() && eq(&actual_b[..exp_b.len()], exp_b),
                AttrOp::Suffix => !exp.is_empty() && actual_b.len() >= exp_b.len() && eq(&actual_b[actual_b.len() - exp_b.len()..], exp_b),
                AttrOp::Substring => {
                    !exp.is_empty()
                        && if *case_insensitive {
                            contains_ascii_case_insensitive(actual_b, exp_b)
                        } else {
                            actual.contains(exp)
                        }
                }
            }
        }
        SimpleSelector::PseudoClass(name) => match name.as_str() {
            "root" => el.parent.is_none(),
            "empty" => el.children.is_empty() && !el.has_text_content,
            "first-child" => el.parent.and_then(|p| tree.get(p)).and_then(|p| p.children.first().copied()) == Some(node),
            "last-child" => el.parent.and_then(|p| tree.get(p)).and_then(|p| p.children.last().copied()) == Some(node),
            "only-child" => el.parent.and_then(|p| tree.get(p)).map(|p| p.children == [node]).unwrap_or(false),
            "hover" => el.state.hover,
            "focus" => el.state.focus,
            "active" => el.state.active,
            "checked" => el.state.checked,
            "disabled" => el.state.disabled,
            "enabled" => !el.state.disabled,
            "visited" => el.state.visited,
            "link" => el.state.link,
            _ => false,
        },
        SimpleSelector::Is(list) | SimpleSelector::Where(list) => list.iter().any(|s| match_complex(tree, node, s)),
        SimpleSelector::Not(list) => !list.iter().any(|s| match_complex(tree, node, s)),
        SimpleSelector::Has(list) => list.iter().any(|rel| match_relative(tree, node, rel)),
        SimpleSelector::NthChild { anb, of, from_last } => {
            let Some(parent) = el.parent.and_then(|p| tree.get(p)) else { return false };
            let children = &parent.children;
            let Some(filter) = of else {
                let Some(pos) = children.iter().position(|&s| s == node) else { return false };
                let index = if *from_last {
                    (children.len() - pos) as i32
                } else {
                    (pos + 1) as i32
                };
                return anb.matches_index(index);
            };
            if !filter.iter().any(|s| match_complex(tree, node, s)) {
                return false;
            }
            let early_cap = if anb.a < 0 || anb.a == 0 {
                if anb.b <= 0 {
                    return false;
                }
                Some(anb.b)
            } else {
                None
            };
            let mut count = 1i32;
            if *from_last {
                for &sib in children.iter().rev() {
                    if sib == node {
                        return anb.matches_index(count);
                    }
                    if filter.iter().any(|s| match_complex(tree, sib, s)) {
                        count += 1;
                        if let Some(cap) = early_cap {
                            if count > cap {
                                return false;
                            }
                        }
                    }
                }
            } else {
                for &sib in children {
                    if sib == node {
                        return anb.matches_index(count);
                    }
                    if filter.iter().any(|s| match_complex(tree, sib, s)) {
                        count += 1;
                        if let Some(cap) = early_cap {
                            if count > cap {
                                return false;
                            }
                        }
                    }
                }
            }
            false
        }
    }
}

// ===========================================================================
// 3. CSS Nesting Desugarer (`desugar_nested_css`)
// ===========================================================================

/// A flattened standard CSS rule produced by [`desugar_nested_css`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatCssRule {
    pub at_rules: Vec<String>,
    pub selector: String,
    pub declarations: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CssNestingError {
    UnclosedBlock,
    UnexpectedClosingBrace,
}

/// Flattens nested CSS rules (explicit `&`, implicit descendant/combinator nesting,
/// and nested conditional `@media`/`@supports` blocks) into flat [`FlatCssRule`]s.
pub fn desugar_nested_css(css: &str) -> Result<Vec<FlatCssRule>, CssNestingError> {
    let cleaned = strip_css_comments(css);
    let mut out = Vec::new();
    let mut idx = 0usize;
    parse_css_block(&cleaned, &mut idx, &[], &[], &mut out, false)?;
    Ok(out)
}

/// Desugars nested CSS and serializes the flattened rules back to standard CSS text.
pub fn desugar_nested_css_to_string(css: &str) -> Result<String, CssNestingError> {
    let mut out = String::new();
    for rule in desugar_nested_css(css)? {
        for at in &rule.at_rules {
            out.push_str(at);
            out.push_str(" { ");
        }
        out.push_str(&rule.selector);
        out.push_str(" { ");
        for (i, (prop, val)) in rule.declarations.iter().enumerate() {
            if i > 0 { out.push(' '); }
            out.push_str(prop);
            out.push_str(": ");
            out.push_str(val);
            out.push(';');
        }
        out.push_str(" }");
        for _ in &rule.at_rules {
            out.push_str(" }");
        }
        out.push('\n');
    }
    Ok(out)
}

fn strip_css_comments(src: &str) -> Cow<'_, str> {
    if !src.contains("/*") {
        return Cow::Borrowed(src);
    }
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut span_start = 0usize;
    let mut i = 0usize;
    let mut quote = None::<u8>;
    while i < len {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < len {
                i += 2;
            } else {
                if b == q {
                    quote = None;
                }
                i += 1;
            }
            continue;
        }
        if b == b'"' || b == b'\'' {
            quote = Some(b);
            i += 1;
        } else if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            if i > span_start {
                out.push_str(&src[span_start..i]);
            }
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            span_start = i;
        } else {
            i += 1;
        }
    }
    if span_start < len {
        out.push_str(&src[span_start..]);
    }
    Cow::Owned(out)
}

fn parse_css_block(
    src: &str,
    idx: &mut usize,
    parents: &[String],
    at_rules: &[String],
    out: &mut Vec<FlatCssRule>,
    expect_close: bool,
) -> Result<(), CssNestingError> {
    let bytes = src.as_bytes();
    let (mut decls, mut nested) = (Vec::new(), Vec::new());

    while *idx < bytes.len() {
        while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() { *idx += 1; }
        if *idx >= bytes.len() { break; }
        if bytes[*idx] == b'}' {
            if !expect_close { return Err(CssNestingError::UnexpectedClosingBrace); }
            *idx += 1;
            flush_rule(parents, at_rules, &mut decls, out);
            out.extend(nested);
            return Ok(());
        }
        let (start, mut pdepth, mut quote, mut term) = (*idx, 0usize, None::<u8>, 0u8);
        while *idx < bytes.len() {
            let b = bytes[*idx];
            if let Some(q) = quote {
                if b == b'\\' && *idx + 1 < bytes.len() { *idx += 2; continue; }
                if b == q { quote = None; }
                *idx += 1;
                continue;
            }
            match b {
                b'"' | b'\'' => quote = Some(b),
                b'(' => pdepth += 1,
                b')' => pdepth = pdepth.saturating_sub(1),
                b'{' | b';' | b'}' if pdepth == 0 => { term = b; break; }
                _ => {}
            }
            *idx += 1;
        }
        let chunk = src[start..*idx].trim();
        match term {
            b';' => {
                *idx += 1;
                if let Some(d) = split_declaration(chunk) { decls.push(d); }
            }
            b'{' => {
                *idx += 1;
                if chunk.starts_with('@') {
                    let mut child_at = at_rules.to_vec();
                    child_at.push(normalize_spaces(chunk));
                    parse_css_block(src, idx, parents, &child_at, &mut nested, true)?;
                } else {
                    let combined = combine_nested_selectors(parents, chunk);
                    parse_css_block(src, idx, &combined, at_rules, &mut nested, true)?;
                }
            }
            _ => {
                if let Some(d) = split_declaration(chunk) { decls.push(d); }
            }
        }
    }
    if expect_close { return Err(CssNestingError::UnclosedBlock); }
    flush_rule(parents, at_rules, &mut decls, out);
    out.extend(nested);
    Ok(())
}

fn flush_rule(
    selectors: &[String],
    at_rules: &[String],
    decls: &mut Vec<(String, String)>,
    out: &mut Vec<FlatCssRule>,
) {
    if !selectors.is_empty() && !decls.is_empty() {
        out.push(FlatCssRule {
            at_rules: at_rules.to_vec(),
            selector: selectors.join(", "),
            declarations: core::mem::take(decls),
        });
    }
}

fn split_declaration(chunk: &str) -> Option<(String, String)> {
    let colon = chunk.find(':')?;
    let (prop, val) = (chunk[..colon].trim(), chunk[colon + 1..].trim());
    if prop.is_empty() || val.is_empty() { None } else { Some((prop.to_string(), val.to_string())) }
}

fn normalize_spaces(s: &str) -> String {
    let trimmed = s.trim();
    let bytes = trimmed.as_bytes();
    let mut needs_norm = false;
    let mut prev_ws = false;
    for &b in bytes {
        if b.is_ascii_whitespace() {
            if b != b' ' || prev_ws {
                needs_norm = true;
                break;
            }
            prev_ws = true;
        } else {
            prev_ws = false;
        }
    }
    if !needs_norm {
        return trimmed.to_string();
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut prev = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_whitespace() {
            if !prev {
                out.push(' ');
                prev = true;
            }
        } else {
            out.push(ch);
            prev = false;
        }
    }
    out
}

fn combine_nested_selectors(parents: &[String], child_list: &str) -> Vec<String> {
    let children: Vec<String> = split_top_level(child_list, ',')
        .unwrap_or_else(|_| vec![child_list])
        .into_iter()
        .map(normalize_spaces)
        .filter(|s| !s.is_empty())
        .collect();
    if parents.is_empty() {
        return children;
    }
    let mut combined = Vec::with_capacity(parents.len() * children.len());
    for parent in parents {
        for child in &children {
            let expanded = if child.contains('&') {
                normalize_spaces(&child.replace('&', parent))
            } else {
                normalize_spaces(&format!("{} {}", parent, child))
            };
            combined.push(expanded);
        }
    }
    combined
}

// ===========================================================================
// 4. CSS Math Functions Evaluator (`eval_css_math`)
// ===========================================================================

/// Layout/viewport context used to resolve relative CSS length units to pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LengthContext {
    pub font_size_px: f64,
    pub root_font_size_px: f64,
    pub viewport_width_px: f64,
    pub viewport_height_px: f64,
    pub dynamic_viewport_height_px: f64,
    pub percentage_base_px: f64,
}

impl Default for LengthContext {
    fn default() -> Self {
        Self {
            font_size_px: 16.0,
            root_font_size_px: 16.0,
            viewport_width_px: 1280.0,
            viewport_height_px: 720.0,
            dynamic_viewport_height_px: 720.0,
            percentage_base_px: 100.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MathError {
    Empty,
    DivisionByZero,
    NonFiniteResult,
    UnknownFunction(String),
    UnknownUnit(String),
    InvalidSyntax(String),
    InvalidArgCount { func: String, expected: &'static str, got: usize },
    RecursionLimitExceeded,
}

const MAX_MATH_DEPTH: usize = 64;

/// Evaluates CSS math expressions (`calc()`, `min()`, `max()`, `clamp()`, or plain
/// lengths/numbers) into a resolved `f64` pixel (or unitless scalar) value.
pub fn eval_css_math(expr: &str, ctx: &LengthContext) -> Result<f64, MathError> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err(MathError::Empty);
    }
    let mut cur = Cursor::new(trimmed);
    let val = parse_math_add(&mut cur, ctx, 0)?;
    cur.skip_ws();
    if !cur.is_eof() {
        return Err(MathError::InvalidSyntax(cur.rest().to_string()));
    }
    if !val.is_finite() {
        return Err(MathError::NonFiniteResult);
    }
    Ok(val)
}

fn parse_math_add(cur: &mut Cursor<'_>, ctx: &LengthContext, depth: usize) -> Result<f64, MathError> {
    if depth > MAX_MATH_DEPTH { return Err(MathError::RecursionLimitExceeded); }
    let mut lhs = parse_math_mul(cur, ctx, depth + 1)?;
    loop {
        cur.skip_ws();
        let op = match cur.peek() {
            Some('+') => '+',
            Some('-') => '-',
            _ => break,
        };
        cur.bump();
        let rhs = parse_math_mul(cur, ctx, depth + 1)?;
        lhs = if op == '+' { lhs + rhs } else { lhs - rhs };
        if !lhs.is_finite() { return Err(MathError::NonFiniteResult); }
    }
    Ok(lhs)
}

fn parse_math_mul(cur: &mut Cursor<'_>, ctx: &LengthContext, depth: usize) -> Result<f64, MathError> {
    if depth > MAX_MATH_DEPTH { return Err(MathError::RecursionLimitExceeded); }
    let mut lhs = parse_math_unary(cur, ctx, depth + 1)?;
    loop {
        cur.skip_ws();
        let op = match cur.peek() {
            Some('*') => '*',
            Some('/') => '/',
            _ => break,
        };
        cur.bump();
        let rhs = parse_math_unary(cur, ctx, depth + 1)?;
        if op == '*' {
            lhs *= rhs;
        } else {
            if rhs == 0.0 || !rhs.is_finite() {
                return Err(MathError::DivisionByZero);
            }
            lhs /= rhs;
        }
        if !lhs.is_finite() { return Err(MathError::NonFiniteResult); }
    }
    Ok(lhs)
}

fn parse_math_unary(cur: &mut Cursor<'_>, ctx: &LengthContext, depth: usize) -> Result<f64, MathError> {
    if depth > MAX_MATH_DEPTH { return Err(MathError::RecursionLimitExceeded); }
    cur.skip_ws();
    match cur.peek() {
        Some('+') => { cur.bump(); parse_math_unary(cur, ctx, depth + 1) }
        Some('-') => { cur.bump(); Ok(-parse_math_unary(cur, ctx, depth + 1)?) }
        _ => parse_math_primary(cur, ctx, depth + 1),
    }
}

fn parse_math_primary(cur: &mut Cursor<'_>, ctx: &LengthContext, depth: usize) -> Result<f64, MathError> {
    if depth > MAX_MATH_DEPTH { return Err(MathError::RecursionLimitExceeded); }
    cur.skip_ws();
    let Some(ch) = cur.peek() else { return Err(MathError::Empty) };
    if ch == '(' {
        cur.bump();
        let v = parse_math_add(cur, ctx, depth + 1)?;
        cur.skip_ws();
        if cur.bump() != Some(')') {
            return Err(MathError::InvalidSyntax("missing ')'".into()));
        }
        return Ok(v);
    }
    if ch.is_ascii_alphabetic() {
        let func = cur.read_ident_str();
        cur.skip_ws();
        if cur.peek() != Some('(') {
            return Err(MathError::InvalidSyntax(func.to_string()));
        }
        cur.bump();
        if func.eq_ignore_ascii_case("calc") {
            let mut count = 0usize;
            let mut val = 0.0f64;
            loop {
                cur.skip_ws();
                if cur.peek() == Some(')') {
                    cur.bump();
                    break;
                }
                let v = parse_math_add(cur, ctx, depth + 1)?;
                if count == 0 {
                    val = v;
                }
                count += 1;
                cur.skip_ws();
                match cur.peek() {
                    Some(',') => { cur.bump(); }
                    Some(')') => { cur.bump(); break; }
                    _ => return Err(MathError::InvalidSyntax("expected ',' or ')' in calc()".into())),
                }
            }
            return if count == 1 {
                Ok(val)
            } else {
                Err(MathError::InvalidArgCount { func: "calc".into(), expected: "1", got: count })
            };
        }
        if func.eq_ignore_ascii_case("min") || func.eq_ignore_ascii_case("max") {
            let is_min = func.eq_ignore_ascii_case("min");
            let mut count = 0usize;
            let mut acc = if is_min { f64::INFINITY } else { f64::NEG_INFINITY };
            loop {
                cur.skip_ws();
                if cur.peek() == Some(')') {
                    cur.bump();
                    break;
                }
                let v = parse_math_add(cur, ctx, depth + 1)?;
                acc = if is_min { acc.min(v) } else { acc.max(v) };
                count += 1;
                cur.skip_ws();
                match cur.peek() {
                    Some(',') => { cur.bump(); }
                    Some(')') => { cur.bump(); break; }
                    _ => {
                        return Err(MathError::InvalidSyntax(format!(
                            "expected ',' or ')' in {}()",
                            func.to_ascii_lowercase()
                        )));
                    }
                }
            }
            return if count > 0 {
                Ok(acc)
            } else {
                Err(MathError::InvalidArgCount {
                    func: func.to_ascii_lowercase(),
                    expected: ">= 1",
                    got: 0,
                })
            };
        }
        if func.eq_ignore_ascii_case("clamp") {
            let mut vals = [0.0f64; 3];
            let mut count = 0usize;
            loop {
                cur.skip_ws();
                if cur.peek() == Some(')') {
                    cur.bump();
                    break;
                }
                let v = parse_math_add(cur, ctx, depth + 1)?;
                if count < 3 {
                    vals[count] = v;
                }
                count += 1;
                cur.skip_ws();
                match cur.peek() {
                    Some(',') => { cur.bump(); }
                    Some(')') => { cur.bump(); break; }
                    _ => return Err(MathError::InvalidSyntax("expected ',' or ')' in clamp()".into())),
                }
            }
            return if count == 3 {
                Ok(vals[0].max(vals[1].min(vals[2])))
            } else {
                Err(MathError::InvalidArgCount { func: "clamp".into(), expected: "3", got: count })
            };
        }
        return Err(MathError::UnknownFunction(func.to_ascii_lowercase()));
    }
    if ch.is_ascii_digit() || ch == '.' {
        return parse_number_and_unit(cur, ctx);
    }
    Err(MathError::InvalidSyntax(ch.to_string()))
}

fn parse_number_and_unit(cur: &mut Cursor<'_>, ctx: &LengthContext) -> Result<f64, MathError> {
    let bytes = cur.src.as_bytes();
    let len = bytes.len();
    let (start, mut saw_dot) = (cur.pos, false);
    while cur.pos < len {
        let b = bytes[cur.pos];
        if b.is_ascii_digit() {
            cur.pos += 1;
        } else if b == b'.' && !saw_dot {
            saw_dot = true;
            cur.pos += 1;
        } else {
            break;
        }
    }
    if cur.pos < len && matches!(bytes[cur.pos], b'e' | b'E') {
        let saved = cur.pos;
        cur.pos += 1;
        if cur.pos < len && matches!(bytes[cur.pos], b'+' | b'-') {
            cur.pos += 1;
        }
        let exp_start = cur.pos;
        while cur.pos < len && bytes[cur.pos].is_ascii_digit() {
            cur.pos += 1;
        }
        if cur.pos == exp_start {
            cur.pos = saved;
        }
    }
    let num_str = &cur.src[start..cur.pos];
    let num = num_str.parse::<f64>().map_err(|_| MathError::InvalidSyntax(num_str.into()))?;
    let unit_start = cur.pos;
    if cur.pos < len && bytes[cur.pos] == b'%' {
        cur.pos += 1;
    } else {
        while cur.pos < len && bytes[cur.pos].is_ascii_alphabetic() {
            cur.pos += 1;
        }
    }
    let unit = &bytes[unit_start..cur.pos];
    resolve_unit_bytes(num, unit, ctx)
}

#[inline]
fn resolve_unit_bytes(num: f64, unit: &[u8], ctx: &LengthContext) -> Result<f64, MathError> {
    let val = match unit.len() {
        0 => num,
        1 if unit[0] == b'%' => num * ctx.percentage_base_px / 100.0,
        2 => {
            if unit.eq_ignore_ascii_case(b"px") {
                num
            } else if unit.eq_ignore_ascii_case(b"em") {
                num * ctx.font_size_px
            } else if unit.eq_ignore_ascii_case(b"vw") {
                num * ctx.viewport_width_px / 100.0
            } else if unit.eq_ignore_ascii_case(b"vh") {
                num * ctx.viewport_height_px / 100.0
            } else if unit.eq_ignore_ascii_case(b"pt") {
                num * (96.0 / 72.0)
            } else if unit.eq_ignore_ascii_case(b"in") {
                num * 96.0
            } else if unit.eq_ignore_ascii_case(b"cm") {
                num * (96.0 / 2.54)
            } else if unit.eq_ignore_ascii_case(b"mm") {
                num * (96.0 / 25.4)
            } else if unit.eq_ignore_ascii_case(b"ch") {
                num * ctx.font_size_px * 0.5
            } else {
                let s = core::str::from_utf8(unit).unwrap_or("").to_ascii_lowercase();
                return Err(MathError::UnknownUnit(s));
            }
        }
        3 => {
            if unit.eq_ignore_ascii_case(b"rem") {
                num * ctx.root_font_size_px
            } else if unit.eq_ignore_ascii_case(b"dvh")
                || unit.eq_ignore_ascii_case(b"svh")
                || unit.eq_ignore_ascii_case(b"lvh")
            {
                num * ctx.dynamic_viewport_height_px / 100.0
            } else {
                let s = core::str::from_utf8(unit).unwrap_or("").to_ascii_lowercase();
                return Err(MathError::UnknownUnit(s));
            }
        }
        4 => {
            if unit.eq_ignore_ascii_case(b"vmin") {
                num * ctx.viewport_width_px.min(ctx.viewport_height_px) / 100.0
            } else if unit.eq_ignore_ascii_case(b"vmax") {
                num * ctx.viewport_width_px.max(ctx.viewport_height_px) / 100.0
            } else {
                let s = core::str::from_utf8(unit).unwrap_or("").to_ascii_lowercase();
                return Err(MathError::UnknownUnit(s));
            }
        }
        _ => {
            let s = core::str::from_utf8(unit).unwrap_or("").to_ascii_lowercase();
            return Err(MathError::UnknownUnit(s));
        }
    };
    if val.is_finite() { Ok(val) } else { Err(MathError::NonFiniteResult) }
}

// ===========================================================================
// 5. CSS Custom Properties (`CustomPropertyEnv`, `var()`, `@property`)
// ===========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PropertySyntax {
    Universal,
    Length,
    Color,
    Number,
    Integer,
    Percentage,
    Union(Vec<PropertySyntax>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PropertyRegistration {
    pub name: String,
    pub syntax: PropertySyntax,
    pub inherits: bool,
    pub initial_value: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CustomPropertyError {
    InvalidPropertyName(String),
    MissingDescriptor(&'static str),
    InvalidSyntaxDescriptor(String),
    InvalidInitialValue(String),
    ParseError(String),
}

impl PropertySyntax {
    pub fn parse(raw: &str) -> Result<Self, CustomPropertyError> {
        let trimmed = raw.trim().trim_matches('"').trim_matches('\'').trim();
        if trimmed == "*" { return Ok(Self::Universal); }
        let parts: Vec<&str> = trimmed.split('|').map(str::trim).collect();
        if parts.len() > 1 {
            let mut items = Vec::with_capacity(parts.len());
            for p in parts { items.push(Self::parse_atom(p)?); }
            return Ok(Self::Union(items));
        }
        Self::parse_atom(trimmed)
    }

    fn parse_atom(atom: &str) -> Result<Self, CustomPropertyError> {
        match atom.to_ascii_lowercase().as_str() {
            "*" => Ok(Self::Universal),
            "<length>" => Ok(Self::Length),
            "<color>" => Ok(Self::Color),
            "<number>" => Ok(Self::Number),
            "<integer>" => Ok(Self::Integer),
            "<percentage>" => Ok(Self::Percentage),
            "<length-percentage>" => Ok(Self::Union(vec![Self::Length, Self::Percentage])),
            other => Err(CustomPropertyError::InvalidSyntaxDescriptor(other.to_string())),
        }
    }

    pub fn validate_value(&self, value: &str) -> bool {
        let v = value.trim();
        if v.is_empty() { return false; }
        match self {
            Self::Universal => true,
            Self::Number => is_css_number(v),
            Self::Integer => is_css_integer(v),
            Self::Percentage => v.strip_suffix('%').map(is_css_number).unwrap_or(false),
            Self::Length => is_css_length(v),
            Self::Color => is_css_color(v),
            Self::Union(variants) => variants.iter().any(|s| s.validate_value(v)),
        }
    }
}

/// Parses a `@property --name { syntax: "..."; inherits: true|false; initial-value: ...; }` rule.
pub fn parse_at_property(rule: &str) -> Result<PropertyRegistration, CustomPropertyError> {
    let rest = rule
        .trim()
        .strip_prefix("@property")
        .ok_or_else(|| CustomPropertyError::ParseError("expected @property".into()))?
        .trim();
    let open = rest.find('{').ok_or_else(|| CustomPropertyError::ParseError("missing '{'".into()))?;
    let close = rest.rfind('}').ok_or_else(|| CustomPropertyError::ParseError("missing '}'".into()))?;
    if close <= open {
        return Err(CustomPropertyError::ParseError("malformed block".into()));
    }
    let name = rest[..open].trim().to_string();
    if !name.starts_with("--") || name.len() <= 2 {
        return Err(CustomPropertyError::InvalidPropertyName(name));
    }
    let (mut syntax, mut inherits, mut initial_value) = (None, None, None);
    for decl in rest[open + 1..close].split(';') {
        if let Some((k, v)) = split_declaration(decl.trim()) {
            match k.to_ascii_lowercase().as_str() {
                "syntax" => syntax = Some(PropertySyntax::parse(&v)?),
                "inherits" => {
                    inherits = match v.to_ascii_lowercase().as_str() {
                        "true" => Some(true),
                        "false" => Some(false),
                        _ => return Err(CustomPropertyError::ParseError(format!("invalid inherits: {}", v))),
                    };
                }
                "initial-value" => initial_value = Some(v),
                _ => {}
            }
        }
    }
    let syntax = syntax.ok_or(CustomPropertyError::MissingDescriptor("syntax"))?;
    let inherits = inherits.ok_or(CustomPropertyError::MissingDescriptor("inherits"))?;
    if syntax != PropertySyntax::Universal {
        let init = initial_value.as_deref().ok_or(CustomPropertyError::MissingDescriptor("initial-value"))?;
        if !syntax.validate_value(init) {
            return Err(CustomPropertyError::InvalidInitialValue(init.to_string()));
        }
    }
    Ok(PropertyRegistration { name, syntax, inherits, initial_value })
}

/// Scoped CSS custom property environment supporting inheritance, `@property` typed
/// registration, nested `var()` fallbacks, and cycle detection.
#[derive(Clone, Debug, Default)]
pub struct CustomPropertyEnv {
    values: BTreeMap<String, String>,
    registry: Rc<BTreeMap<String, PropertyRegistration>>,
    parent: Option<Rc<CustomPropertyEnv>>,
}

impl CustomPropertyEnv {
    pub fn new() -> Self { Self::default() }

    pub fn child_scope(&self) -> Self {
        Self {
            values: BTreeMap::new(),
            registry: Rc::clone(&self.registry),
            parent: Some(Rc::new(self.clone())),
        }
    }

    pub fn register_property(&mut self, reg: PropertyRegistration) -> Result<(), CustomPropertyError> {
        if !reg.name.starts_with("--") || reg.name.len() <= 2 {
            return Err(CustomPropertyError::InvalidPropertyName(reg.name));
        }
        if reg.syntax != PropertySyntax::Universal {
            let init = reg.initial_value.as_deref().ok_or(CustomPropertyError::MissingDescriptor("initial-value"))?;
            if !reg.syntax.validate_value(init) {
                return Err(CustomPropertyError::InvalidInitialValue(init.to_string()));
            }
        }
        Rc::make_mut(&mut self.registry).insert(reg.name.clone(), reg);
        Ok(())
    }

    pub fn register_at_property(&mut self, rule: &str) -> Result<(), CustomPropertyError> {
        self.register_property(parse_at_property(rule)?)
    }

    pub fn set(&mut self, name: &str, value: &str) {
        self.values.insert(name.to_string(), value.trim().to_string());
    }

    /// Computes `--name`, returning `None` if undefined or guaranteed-invalid (e.g. cyclic).
    pub fn get(&self, name: &str) -> Option<String> {
        let mut stack = Vec::new();
        self.resolve_property(name, &mut stack)
    }

    /// Resolves all `var(--name[, fallback])` references inside an arbitrary CSS value string.
    pub fn resolve_var(&self, input: &str) -> Option<String> {
        let mut stack = Vec::new();
        self.expand_vars(input, &mut stack)
    }

    fn lookup_reg(&self, name: &str) -> Option<&PropertyRegistration> {
        self.registry
            .get(name)
            .or_else(|| self.parent.as_deref().and_then(|p| p.lookup_reg(name)))
    }

    fn resolve_property(&self, name: &str, stack: &mut Vec<String>) -> Option<String> {
        if stack.iter().any(|s| s == name) {
            return None; // Cycle detected -> guaranteed-invalid.
        }
        let reg = self.lookup_reg(name);
        if let Some(raw) = self.values.get(name) {
            stack.push(name.to_string());
            let expanded = self.expand_vars(raw, stack);
            stack.pop();
            if let Some(val) = expanded {
                if let Some(r) = reg {
                    if r.syntax.validate_value(&val) {
                        return Some(val);
                    }
                    if r.inherits {
                        if let Some(pv) = self.parent.as_deref().and_then(|p| p.resolve_property(name, stack)) {
                            return Some(pv);
                        }
                    }
                    return r.initial_value.clone();
                }
                return Some(val);
            }
            return None;
        }
        if reg.map(|r| r.inherits).unwrap_or(true) {
            if let Some(pv) = self.parent.as_deref().and_then(|p| p.resolve_property(name, stack)) {
                return Some(pv);
            }
        }
        reg.and_then(|r| r.initial_value.clone())
    }

    fn expand_vars(&self, input: &str, stack: &mut Vec<String>) -> Option<String> {
        if !input.as_bytes().contains(&b'(') {
            return Some(input.to_string());
        }
        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut out = String::with_capacity(len);
        let mut span_start = 0usize;
        let mut i = 0usize;
        while i + 4 <= len {
            if bytes[i..i + 4].eq_ignore_ascii_case(b"var(")
                && (i == 0 || !is_ident_byte(bytes[i - 1]))
            {
                if i > span_start {
                    out.push_str(&input[span_start..i]);
                }
                let close = find_matching_paren(input, i + 3)?;
                let inner = &input[i + 4..close];
                let (prop, fb) = split_var_args(inner)?;
                if !prop.starts_with("--") || prop.len() <= 2 {
                    return None;
                }
                if let Some(resolved) = self.resolve_property(prop, stack) {
                    out.push_str(&resolved);
                } else if let Some(fallback) = fb {
                    out.push_str(&self.expand_vars(fallback, stack)?);
                } else {
                    return None;
                }
                i = close + 1;
                span_start = i;
            } else {
                i += 1;
            }
        }
        if span_start == 0 {
            return Some(input.to_string());
        }
        if span_start < len {
            out.push_str(&input[span_start..]);
        }
        Some(out)
    }
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'-' || b == b'_'
}

fn split_var_args(inner: &str) -> Option<(&str, Option<&str>)> {
    let (bytes, mut depth, mut quote, mut i) = (inner.as_bytes(), 0usize, None::<u8>, 0usize);
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() { i += 2; continue; }
            if b == q { quote = None; }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => return Some((inner[..i].trim(), Some(inner[i + 1..].trim()))),
            _ => {}
        }
        i += 1;
    }
    Some((inner.trim(), None))
}

fn is_css_integer(s: &str) -> bool {
    let s = s.strip_prefix('+').or_else(|| s.strip_prefix('-')).unwrap_or(s);
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_css_number(s: &str) -> bool {
    s.parse::<f64>().map(|v| v.is_finite()).unwrap_or(false)
}

fn is_css_length(s: &str) -> bool {
    let trimmed = s.trim();
    if matches!(trimmed, "0" | "+0" | "-0") {
        return true;
    }
    let b = trimmed.as_bytes();
    if (b.len() >= 5 && b[..5].eq_ignore_ascii_case(b"calc("))
        || (b.len() >= 4 && b[..4].eq_ignore_ascii_case(b"min("))
        || (b.len() >= 4 && b[..4].eq_ignore_ascii_case(b"max("))
        || (b.len() >= 6 && b[..6].eq_ignore_ascii_case(b"clamp("))
    {
        return eval_css_math(trimmed, &LengthContext::default()).is_ok();
    }
    let split = b.iter().position(|x| x.is_ascii_alphabetic()).unwrap_or(b.len());
    if !is_css_number(&trimmed[..split]) {
        return false;
    }
    let u = &b[split..];
    match u.len() {
        2 => {
            u.eq_ignore_ascii_case(b"px")
                || u.eq_ignore_ascii_case(b"em")
                || u.eq_ignore_ascii_case(b"vw")
                || u.eq_ignore_ascii_case(b"vh")
                || u.eq_ignore_ascii_case(b"pt")
                || u.eq_ignore_ascii_case(b"cm")
                || u.eq_ignore_ascii_case(b"mm")
                || u.eq_ignore_ascii_case(b"in")
                || u.eq_ignore_ascii_case(b"ch")
        }
        3 => {
            u.eq_ignore_ascii_case(b"rem")
                || u.eq_ignore_ascii_case(b"dvh")
                || u.eq_ignore_ascii_case(b"svh")
                || u.eq_ignore_ascii_case(b"lvh")
        }
        4 => u.eq_ignore_ascii_case(b"vmin") || u.eq_ignore_ascii_case(b"vmax"),
        _ => false,
    }
}

fn is_css_color(s: &str) -> bool {
    let trimmed = s.trim();
    if let Some(hex) = trimmed.strip_prefix('#') {
        return matches!(hex.len(), 3 | 4 | 6 | 8) && hex.bytes().all(|b| b.is_ascii_hexdigit());
    }
    let b = trimmed.as_bytes();
    if b.last() == Some(&b')')
        && ((b.len() >= 4 && b[..4].eq_ignore_ascii_case(b"rgb("))
            || (b.len() >= 5 && b[..5].eq_ignore_ascii_case(b"rgba("))
            || (b.len() >= 4 && b[..4].eq_ignore_ascii_case(b"hsl("))
            || (b.len() >= 5 && b[..5].eq_ignore_ascii_case(b"hsla("))
            || (b.len() >= 6 && b[..6].eq_ignore_ascii_case(b"oklch("))
            || (b.len() >= 4 && b[..4].eq_ignore_ascii_case(b"lab("))
            || (b.len() >= 6 && b[..6].eq_ignore_ascii_case(b"color(")))
    {
        return true;
    }
    if b.iter().any(|x| x.is_ascii_uppercase()) {
        is_named_css_color(&trimmed.to_ascii_lowercase())
    } else {
        is_named_css_color(trimmed)
    }
}

#[inline]
fn is_named_css_color(lower: &str) -> bool {
    matches!(
        lower,
        "transparent"
            | "currentcolor"
            | "black"
            | "white"
            | "red"
            | "green"
            | "blue"
            | "yellow"
            | "cyan"
            | "magenta"
            | "orange"
            | "purple"
            | "pink"
            | "gray"
            | "grey"
            | "silver"
            | "maroon"
            | "olive"
            | "lime"
            | "aqua"
            | "teal"
            | "navy"
            | "fuchsia"
            | "rebeccapurple"
            | "indigo"
            | "violet"
            | "gold"
            | "coral"
            | "crimson"
            | "tomato"
    )
}

// ===========================================================================
// 6. `@media` & `@supports` Conditional Rule Evaluator
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorScheme { Light, Dark }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReducedMotion { NoPreference, Reduce }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoverCapability { None, Hover }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerCapability { None, Coarse, Fine }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaType { All, Screen, Print }

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediaEnv {
    pub width_px: f64,
    pub height_px: f64,
    pub color_scheme: ColorScheme,
    pub reduced_motion: ReducedMotion,
    pub hover: HoverCapability,
    pub pointer: PointerCapability,
    pub media_type: MediaType,
    pub dppx: f64,
    pub root_font_size_px: f64,
}

impl Default for MediaEnv {
    fn default() -> Self {
        Self {
            width_px: 1280.0,
            height_px: 720.0,
            color_scheme: ColorScheme::Light,
            reduced_motion: ReducedMotion::NoPreference,
            hover: HoverCapability::Hover,
            pointer: PointerCapability::Fine,
            media_type: MediaType::Screen,
            dppx: 1.0,
            root_font_size_px: 16.0,
        }
    }
}

/// Evaluates a CSS `@media` query list (with or without leading `@media`).
pub fn eval_media_query(query: &str, env: &MediaEnv) -> bool {
    let q = query.trim().strip_prefix("@media").map(str::trim).unwrap_or(query.trim());
    if q.is_empty() { return true; }
    let Ok(parts) = split_top_level(q, ',') else { return false };
    parts.into_iter().any(|part| {
        let tokens = tokenize_condition(part.trim());
        let mut pos = 0usize;
        !tokens.is_empty()
            && eval_cond_or(&tokens, &mut pos, &|atom| eval_media_atom(atom, env))
            && pos == tokens.len()
    })
}

fn media_length_ctx(env: &MediaEnv) -> LengthContext {
    LengthContext {
        font_size_px: env.root_font_size_px,
        root_font_size_px: env.root_font_size_px,
        viewport_width_px: env.width_px,
        viewport_height_px: env.height_px,
        dynamic_viewport_height_px: env.height_px,
        percentage_base_px: env.width_px,
    }
}

fn eval_media_atom(atom: &str, env: &MediaEnv) -> bool {
    let lower = atom.trim().to_ascii_lowercase();
    match lower.as_str() {
        "all" | "only" => return true,
        "screen" => return matches!(env.media_type, MediaType::Screen | MediaType::All),
        "print" => return matches!(env.media_type, MediaType::Print | MediaType::All),
        _ => {}
    }
    if !lower.contains(':') {
        for (op, cmp) in [(">=", 2i8), ("<=", -2), (">", 1), ("<", -1), ("=", 0)] {
            if let Some(idx) = lower.find(op) {
                let (l, r) = (lower[..idx].trim(), lower[idx + op.len()..].trim());
                let (Some(lv), Some(rv)) = (media_num(l, env), media_num(r, env)) else { return false };
                return match cmp {
                    2 => lv >= rv,
                    -2 => lv <= rv,
                    1 => lv > rv,
                    -1 => lv < rv,
                    _ => (lv - rv).abs() < 1e-6,
                };
            }
        }
    }
    let Some((feature, value)) = split_declaration(&lower) else {
        return match lower.as_str() {
            "hover" => env.hover == HoverCapability::Hover,
            "prefers-reduced-motion" => env.reduced_motion == ReducedMotion::Reduce,
            "color" => true,
            _ => false,
        };
    };
    let ctx = media_length_ctx(env);
    match feature.as_str() {
        "min-width" => eval_css_math(&value, &ctx).map(|px| env.width_px >= px).unwrap_or(false),
        "max-width" => eval_css_math(&value, &ctx).map(|px| env.width_px <= px).unwrap_or(false),
        "width" => eval_css_math(&value, &ctx).map(|px| (env.width_px - px).abs() < 1e-6).unwrap_or(false),
        "min-height" => eval_css_math(&value, &ctx).map(|px| env.height_px >= px).unwrap_or(false),
        "max-height" => eval_css_math(&value, &ctx).map(|px| env.height_px <= px).unwrap_or(false),
        "height" => eval_css_math(&value, &ctx).map(|px| (env.height_px - px).abs() < 1e-6).unwrap_or(false),
        "prefers-color-scheme" => matches!(
            (value.as_str(), env.color_scheme),
            ("dark", ColorScheme::Dark) | ("light", ColorScheme::Light)
        ),
        "prefers-reduced-motion" => matches!(
            (value.as_str(), env.reduced_motion),
            ("reduce", ReducedMotion::Reduce) | ("no-preference", ReducedMotion::NoPreference)
        ),
        "hover" => matches!(
            (value.as_str(), env.hover),
            ("hover", HoverCapability::Hover) | ("none", HoverCapability::None)
        ),
        "pointer" => matches!(
            (value.as_str(), env.pointer),
            ("fine", PointerCapability::Fine)
                | ("coarse", PointerCapability::Coarse)
                | ("none", PointerCapability::None)
        ),
        "orientation" => match value.as_str() {
            "portrait" => env.height_px >= env.width_px,
            "landscape" => env.width_px > env.height_px,
            _ => false,
        },
        "min-resolution" => parse_dppx(&value).map(|r| env.dppx >= r).unwrap_or(false),
        "max-resolution" => parse_dppx(&value).map(|r| env.dppx <= r).unwrap_or(false),
        _ => false,
    }
}

fn media_num(tok: &str, env: &MediaEnv) -> Option<f64> {
    match tok {
        "width" => Some(env.width_px),
        "height" => Some(env.height_px),
        other => eval_css_math(other, &media_length_ctx(env)).ok(),
    }
}

fn parse_dppx(val: &str) -> Option<f64> {
    if let Some(n) = val.strip_suffix("dppx").or_else(|| val.strip_suffix('x')) {
        n.trim().parse::<f64>().ok()
    } else if let Some(n) = val.strip_suffix("dpi") {
        n.trim().parse::<f64>().ok().map(|d| d / 96.0)
    } else {
        None
    }
}

/// Registry of supported CSS properties & values for `@supports`.
#[derive(Clone, Debug, Default)]
pub struct SupportsRegistry {
    properties: BTreeMap<String, Option<Vec<String>>>,
}

impl SupportsRegistry {
    pub fn standard() -> Self {
        let mut reg = Self::default();
        reg.register_values(
            "display",
            &["block", "inline", "inline-block", "flex", "inline-flex", "grid", "inline-grid", "none", "contents", "flow-root", "table"],
        );
        reg.register_values("position", &["static", "relative", "absolute", "fixed", "sticky"]);
        reg.register_values("container-type", &["normal", "size", "inline-size"]);
        reg.register_values("overflow", &["visible", "hidden", "clip", "scroll", "auto"]);
        reg.register_values("box-sizing", &["content-box", "border-box"]);
        reg.register_values("grid-template-columns", &["subgrid", "none", "auto"]);
        for prop in [
            "color", "background", "background-color", "width", "height", "min-width", "max-width",
            "margin", "padding", "gap", "row-gap", "column-gap", "aspect-ratio", "transform",
            "opacity", "z-index", "backdrop-filter", "filter", "border", "border-radius",
            "font-size", "line-height",
        ] {
            reg.register_any(prop);
        }
        reg
    }

    pub fn register_any(&mut self, property: &str) {
        self.properties.insert(property.to_ascii_lowercase(), None);
    }

    pub fn register_values(&mut self, property: &str, values: &[&str]) {
        self.properties.insert(
            property.to_ascii_lowercase(),
            Some(values.iter().map(|v| v.to_ascii_lowercase()).collect()),
        );
    }

    pub fn supports_declaration(&self, property: &str, value: &str) -> bool {
        let (prop, val) = (property.trim().to_ascii_lowercase(), value.trim().to_ascii_lowercase());
        if prop.is_empty() || val.is_empty() { return false; }
        if prop.starts_with("--") && prop.len() > 2 { return true; }
        match self.properties.get(&prop) {
            Some(None) => true,
            Some(Some(allowed)) => {
                allowed.iter().any(|a| a == &val)
                    || matches!(val.as_str(), "inherit" | "initial" | "unset" | "revert")
            }
            None => false,
        }
    }
}

/// Evaluates a CSS `@supports` condition using `registry`.
pub fn eval_supports_query(query: &str, registry: &SupportsRegistry) -> bool {
    let q = query.trim().strip_prefix("@supports").map(str::trim).unwrap_or(query.trim());
    let tokens = tokenize_condition(q);
    let mut pos = 0usize;
    !tokens.is_empty()
        && eval_cond_or(&tokens, &mut pos, &|atom| eval_supports_atom(atom, registry))
        && pos == tokens.len()
}

/// Evaluates `@supports` against [`SupportsRegistry::standard`] without allocating a registry.
pub fn eval_supports_standard(query: &str) -> bool {
    let q = query.trim().strip_prefix("@supports").map(str::trim).unwrap_or(query.trim());
    let tokens = tokenize_condition(q);
    let mut pos = 0usize;
    !tokens.is_empty()
        && eval_cond_or(&tokens, &mut pos, &|atom| {
            let trimmed = atom.trim();
            if trimmed.len() >= 9 && trimmed.as_bytes()[..9].eq_ignore_ascii_case(b"selector(") {
                return trimmed
                    .strip_suffix(')')
                    .map(|inner| Selector4::parse(&inner[9..]).is_ok())
                    .unwrap_or(false);
            }
            split_declaration(trimmed)
                .map(|(p, v)| standard_supports_declaration(&p, &v))
                .unwrap_or(false)
        })
        && pos == tokens.len()
}

fn standard_supports_declaration(property: &str, value: &str) -> bool {
    let prop_t = property.trim();
    let val_t = value.trim();
    if prop_t.is_empty() || val_t.is_empty() {
        return false;
    }
    if prop_t.starts_with("--") && prop_t.len() > 2 {
        return true;
    }
    let prop = if prop_t.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(prop_t.to_ascii_lowercase())
    } else {
        Cow::Borrowed(prop_t)
    };
    let val = if val_t.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(val_t.to_ascii_lowercase())
    } else {
        Cow::Borrowed(val_t)
    };
    let is_global = matches!(val.as_ref(), "inherit" | "initial" | "unset" | "revert");
    match prop.as_ref() {
        "display" => {
            is_global
                || matches!(
                    val.as_ref(),
                    "block"
                        | "inline"
                        | "inline-block"
                        | "flex"
                        | "inline-flex"
                        | "grid"
                        | "inline-grid"
                        | "none"
                        | "contents"
                        | "flow-root"
                        | "table"
                )
        }
        "position" => {
            is_global
                || matches!(val.as_ref(), "static" | "relative" | "absolute" | "fixed" | "sticky")
        }
        "container-type" => {
            is_global || matches!(val.as_ref(), "normal" | "size" | "inline-size")
        }
        "overflow" => {
            is_global || matches!(val.as_ref(), "visible" | "hidden" | "clip" | "scroll" | "auto")
        }
        "box-sizing" => is_global || matches!(val.as_ref(), "content-box" | "border-box"),
        "grid-template-columns" => is_global || matches!(val.as_ref(), "subgrid" | "none" | "auto"),
        "color"
        | "background"
        | "background-color"
        | "width"
        | "height"
        | "min-width"
        | "max-width"
        | "margin"
        | "padding"
        | "gap"
        | "row-gap"
        | "column-gap"
        | "aspect-ratio"
        | "transform"
        | "opacity"
        | "z-index"
        | "backdrop-filter"
        | "filter"
        | "border"
        | "border-radius"
        | "font-size"
        | "line-height" => true,
        _ => false,
    }
}

fn eval_supports_atom(atom: &str, registry: &SupportsRegistry) -> bool {
    let trimmed = atom.trim();
    if trimmed.len() >= 9 && trimmed.as_bytes()[..9].eq_ignore_ascii_case(b"selector(") {
        return trimmed
            .strip_suffix(')')
            .map(|inner| Selector4::parse(&inner[9..]).is_ok())
            .unwrap_or(false);
    }
    split_declaration(trimmed)
        .map(|(p, v)| registry.supports_declaration(&p, &v))
        .unwrap_or(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CondToken<'a> {
    LParen,
    RParen,
    And,
    Or,
    Not,
    Atom(&'a str),
}

fn tokenize_condition(input: &str) -> Vec<CondToken<'_>> {
    let (bytes, mut tokens, mut i) = (input.as_bytes(), Vec::new(), 0usize);
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        if i >= bytes.len() { break; }
        if bytes[i] == b'(' {
            if let Some(close) = find_matching_paren(input, i) {
                let inner = input[i + 1..close].trim();
                if is_compound_group(inner) {
                    tokens.push(CondToken::LParen);
                    i += 1;
                } else {
                    tokens.push(CondToken::Atom(inner));
                    i = close + 1;
                }
            } else {
                tokens.push(CondToken::LParen);
                i += 1;
            }
            continue;
        }
        if bytes[i] == b')' {
            tokens.push(CondToken::RParen);
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && !matches!(bytes[i], b'(' | b')') {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'(' {
            if let Some(close) = find_matching_paren(input, i) {
                tokens.push(CondToken::Atom(&input[start..=close]));
                i = close + 1;
                continue;
            }
        }
        let word = &bytes[start..i];
        if word.eq_ignore_ascii_case(b"and") {
            tokens.push(CondToken::And);
        } else if word.eq_ignore_ascii_case(b"or") {
            tokens.push(CondToken::Or);
        } else if word.eq_ignore_ascii_case(b"not") {
            tokens.push(CondToken::Not);
        } else if word.eq_ignore_ascii_case(b"only") {
            // Skip "only" keyword.
        } else {
            tokens.push(CondToken::Atom(&input[start..i]));
        }
    }
    tokens
}

fn find_matching_paren(s: &str, open_idx: usize) -> Option<usize> {
    let (bytes, mut depth, mut quote, mut i) = (s.as_bytes(), 0usize, None::<u8>, open_idx);
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() { i += 2; continue; }
            if b == q { quote = None; }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 { return Some(i); }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn is_compound_group(inner: &str) -> bool {
    let trimmed = inner.trim();
    let bytes = trimmed.as_bytes();
    if bytes.starts_with(b"(")
        || (bytes.len() >= 4
            && bytes[..3].eq_ignore_ascii_case(b"not")
            && (bytes[3] == b' ' || bytes[3] == b'(' || bytes[3].is_ascii_whitespace()))
    {
        return true;
    }
    let mut depth = 0usize;
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth == 0 && i > 0 && bytes[i - 1].is_ascii_whitespace() {
            if bytes[i..].len() >= 3
                && bytes[i..i + 3].eq_ignore_ascii_case(b"and")
                && bytes.get(i + 3).map(|&b| b.is_ascii_whitespace() || b == b'(').unwrap_or(false)
            {
                return true;
            }
            if bytes[i..].len() >= 2
                && bytes[i..i + 2].eq_ignore_ascii_case(b"or")
                && bytes.get(i + 2).map(|&b| b.is_ascii_whitespace() || b == b'(').unwrap_or(false)
            {
                return true;
            }
        }
    }
    false
}

fn eval_cond_or<F: Fn(&str) -> bool>(tokens: &[CondToken<'_>], pos: &mut usize, eval: &F) -> bool {
    let mut lhs = eval_cond_and(tokens, pos, eval);
    while matches!(tokens.get(*pos), Some(CondToken::Or)) {
        *pos += 1;
        let rhs = eval_cond_and(tokens, pos, eval);
        lhs = lhs || rhs;
    }
    lhs
}

fn eval_cond_and<F: Fn(&str) -> bool>(tokens: &[CondToken<'_>], pos: &mut usize, eval: &F) -> bool {
    let mut lhs = eval_cond_not(tokens, pos, eval);
    while matches!(tokens.get(*pos), Some(CondToken::And)) {
        *pos += 1;
        let rhs = eval_cond_not(tokens, pos, eval);
        lhs = lhs && rhs;
    }
    lhs
}

fn eval_cond_not<F: Fn(&str) -> bool>(tokens: &[CondToken<'_>], pos: &mut usize, eval: &F) -> bool {
    if matches!(tokens.get(*pos), Some(CondToken::Not)) {
        *pos += 1;
        return !eval_cond_not(tokens, pos, eval);
    }
    match tokens.get(*pos) {
        Some(CondToken::LParen) => {
            *pos += 1;
            let v = eval_cond_or(tokens, pos, eval);
            if matches!(tokens.get(*pos), Some(CondToken::RParen)) { *pos += 1; }
            v
        }
        Some(CondToken::Atom(s)) => { *pos += 1; eval(s) }
        _ => false,
    }
}

// ===========================================================================
// 7. Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn test_has_child_descendant_and_sibling_matching() {
        let mut dom = DomTree::new();
        let root = dom.add_node(DomElement::new("main"));
        let card1 = dom.add_child(root, DomElement::new("article").with_class("card"));
        let _img = dom.add_child(card1, DomElement::new("img").with_attr("src", "hero.png"));
        let body1 = dom.add_child(card1, DomElement::new("div").with_class("body"));
        let _badge = dom.add_child(body1, DomElement::new("span").with_class("badge"));
        let card2 = dom.add_child(root, DomElement::new("article").with_class("card"));
        let _p = dom.add_child(card2, DomElement::new("p"));

        assert!(Selector4::parse("article.card:has(> img)").unwrap().matches(&dom, card1));
        assert!(!Selector4::parse("article.card:has(> img)").unwrap().matches(&dom, card2));
        assert!(Selector4::parse(".card:has(.badge)").unwrap().matches(&dom, card1));
        assert!(!Selector4::parse(".card:has(.badge)").unwrap().matches(&dom, card2));
        assert!(Selector4::parse(".card:has(> .body > .badge)").unwrap().matches(&dom, card1));
        assert!(Selector4::parse("article.card:has(+ article.card)").unwrap().matches(&dom, card1));
        assert!(!Selector4::parse("article.card:has(+ article.card)").unwrap().matches(&dom, card2));
    }

    #[test]
    fn test_is_where_not_has_specificity_rules() {
        assert_eq!(Selector4::parse(":is(#hero, .card, div)").unwrap().specificity(), Specificity(1, 0, 0));
        assert_eq!(Selector4::parse(":where(#hero, .card, div)").unwrap().specificity(), Specificity(0, 0, 0));
        assert_eq!(Selector4::parse("div:where(#hero, .card)").unwrap().specificity(), Specificity(0, 0, 1));
        assert_eq!(Selector4::parse("button:not(.disabled, #primary)").unwrap().specificity(), Specificity(1, 0, 1));
        assert_eq!(Selector4::parse("section:has(> img, #featured .badge)").unwrap().specificity(), Specificity(1, 1, 1));
        assert_eq!(Selector4::parse(":nth-child(2n+1 of .item, #special)").unwrap().specificity(), Specificity(1, 1, 0));
    }

    #[test]
    fn test_is_where_not_matching() {
        let mut dom = DomTree::new();
        let root = dom.add_node(DomElement::new("div"));
        let h1 = dom.add_child(root, DomElement::new("h1").with_class("title"));
        let h2 = dom.add_child(root, DomElement::new("h2").with_class("subtitle"));
        let p = dom.add_child(root, DomElement::new("p").with_class("muted"));

        let headings = Selector4::parse(":is(h1, h2)").unwrap();
        assert!(headings.matches(&dom, h1));
        assert!(headings.matches(&dom, h2));
        assert!(!headings.matches(&dom, p));

        let non_muted = Selector4::parse(":where(h1, h2, p):not(.muted, .hidden)").unwrap();
        assert!(non_muted.matches(&dom, h1));
        assert!(non_muted.matches(&dom, h2));
        assert!(!non_muted.matches(&dom, p));
    }

    #[test]
    fn test_nth_child_and_nth_last_child_of_selector() {
        let mut dom = DomTree::new();
        let ul = dom.add_node(DomElement::new("ul"));
        let li0 = dom.add_child(ul, DomElement::new("li").with_class("divider"));
        let li1 = dom.add_child(ul, DomElement::new("li").with_class("item"));
        let li2 = dom.add_child(ul, DomElement::new("li").with_class("item"));
        let li3 = dom.add_child(ul, DomElement::new("li").with_class("divider"));
        let li4 = dom.add_child(ul, DomElement::new("li").with_class("item"));
        let li5 = dom.add_child(ul, DomElement::new("li").with_class("item"));

        let odd_items = Selector4::parse("li:nth-child(2n+1 of .item)").unwrap();
        assert!(!odd_items.matches(&dom, li0));
        assert!(odd_items.matches(&dom, li1));
        assert!(!odd_items.matches(&dom, li2));
        assert!(!odd_items.matches(&dom, li3));
        assert!(odd_items.matches(&dom, li4));
        assert!(!odd_items.matches(&dom, li5));

        let first_two = Selector4::parse(":nth-child(-n+2 of .item)").unwrap();
        assert!(first_two.matches(&dom, li1));
        assert!(first_two.matches(&dom, li2));
        assert!(!first_two.matches(&dom, li4));

        let last_even = Selector4::parse(":nth-last-child(even of .item)").unwrap();
        assert!(last_even.matches(&dom, li1));
        assert!(!last_even.matches(&dom, li2));
        assert!(last_even.matches(&dom, li4));
        assert!(!last_even.matches(&dom, li5));
    }

    #[test]
    fn test_css_nesting_desugar_explicit_and_implicit() {
        let nested = r#"
            .card {
                padding: 16px;
                &.active { border-color: blue; }
                & > .item { margin: 4px; }
                .dark & { background: #111; }
                .title {
                    font-size: 20px;
                    &:hover { color: red; }
                }
            }
        "#;
        let flat = desugar_nested_css(nested).unwrap();
        let selectors: Vec<&str> = flat.iter().map(|r| r.selector.as_str()).collect();
        assert_eq!(
            selectors,
            vec![".card", ".card.active", ".card > .item", ".dark .card", ".card .title", ".card .title:hover"]
        );
        assert_eq!(flat[0].declarations, vec![("padding".into(), "16px".into())]);
        assert_eq!(flat[3].declarations, vec![("background".into(), "#111".into())]);
    }

    #[test]
    fn test_css_nesting_with_at_media_bubbling() {
        let nested = ".grid { display: grid; @media (min-width: 768px) { gap: 24px; } }";
        let flat = desugar_nested_css(nested).unwrap();
        assert_eq!(flat.len(), 2);
        assert_eq!(flat[1].selector, ".grid");
        assert_eq!(flat[1].at_rules, vec!["@media (min-width: 768px)".to_string()]);
        assert_eq!(flat[1].declarations, vec![("gap".into(), "24px".into())]);
    }

    #[test]
    fn test_css_math_calc_min_max_clamp_mixed_units() {
        let ctx = LengthContext {
            font_size_px: 20.0,
            root_font_size_px: 16.0,
            viewport_width_px: 1000.0,
            viewport_height_px: 800.0,
            dynamic_viewport_height_px: 750.0,
            percentage_base_px: 500.0,
        };
        assert!(approx_eq(eval_css_math("calc(10px + 2 * 3em)", &ctx).unwrap(), 130.0));
        assert!(approx_eq(eval_css_math("calc(50% + 1rem + 10vw - 10dvh)", &ctx).unwrap(), 291.0));
        assert!(approx_eq(eval_css_math("max(100px, min(100%, 40vh))", &ctx).unwrap(), 320.0));
        assert!(approx_eq(eval_css_math("clamp(1rem, 2vw + 0.5rem, 3rem)", &ctx).unwrap(), 28.0));
        assert!(approx_eq(eval_css_math("clamp(50px, 30px, 20px)", &ctx).unwrap(), 50.0));
    }

    #[test]
    fn test_css_math_divide_by_zero_guard() {
        let ctx = LengthContext::default();
        assert_eq!(eval_css_math("calc(100px / 0)", &ctx), Err(MathError::DivisionByZero));
        assert_eq!(eval_css_math("calc(100px / (5 - 5))", &ctx), Err(MathError::DivisionByZero));
    }

    #[test]
    fn test_custom_property_var_nested_fallback_and_inheritance() {
        let mut root = CustomPropertyEnv::new();
        root.set("--brand", "#3366ff");
        root.set("--space", "12px");

        let mut child = root.child_scope();
        child.set("--btn-bg", "var(--override, var(--brand, #000))");

        assert_eq!(child.get("--btn-bg").as_deref(), Some("#3366ff"));
        assert_eq!(
            child.resolve_var("padding: var(--missing, var(--also-missing, 16px))").as_deref(),
            Some("padding: 16px")
        );
        assert_eq!(child.resolve_var("1px solid var(--brand)").as_deref(), Some("1px solid #3366ff"));
    }

    #[test]
    fn test_custom_property_cycle_detection() {
        let mut env = CustomPropertyEnv::new();
        env.set("--a", "var(--b)");
        env.set("--b", "var(--a)");
        env.set("--self", "var(--self)");

        assert_eq!(env.get("--a"), None);
        assert_eq!(env.get("--b"), None);
        assert_eq!(env.get("--self"), None);
        assert_eq!(env.resolve_var("var(--a, 24px)").as_deref(), Some("24px"));
    }

    #[test]
    fn test_at_property_typed_validation_and_non_inheritance() {
        let mut root = CustomPropertyEnv::new();
        root.register_at_property(
            r#"@property --accent { syntax: "<color>"; inherits: true; initial-value: #ff0000; }"#,
        ).unwrap();
        root.register_at_property(
            r#"@property --gap { syntax: "<length>"; inherits: false; initial-value: 8px; }"#,
        ).unwrap();
        root.register_at_property(
            r#"@property --scale { syntax: "<number>"; inherits: true; initial-value: 1; }"#,
        ).unwrap();

        assert_eq!(root.get("--accent").as_deref(), Some("#ff0000"));
        assert_eq!(root.get("--gap").as_deref(), Some("8px"));

        root.set("--accent", "rebeccapurple");
        root.set("--gap", "24px");
        root.set("--scale", "1.5");

        let mut child = root.child_scope();
        assert_eq!(child.get("--accent").as_deref(), Some("rebeccapurple"));
        assert_eq!(child.get("--gap").as_deref(), Some("8px"));

        child.set("--accent", "not-a-color-123");
        child.set("--gap", "blue");
        child.set("--scale", "12px");
        assert_eq!(child.get("--accent").as_deref(), Some("rebeccapurple"));
        assert_eq!(child.get("--gap").as_deref(), Some("8px"));
        assert_eq!(child.get("--scale").as_deref(), Some("1.5"));
    }

    #[test]
    fn test_media_and_supports_evaluator() {
        let env = MediaEnv {
            width_px: 1024.0,
            height_px: 768.0,
            color_scheme: ColorScheme::Dark,
            reduced_motion: ReducedMotion::Reduce,
            hover: HoverCapability::Hover,
            pointer: PointerCapability::Fine,
            media_type: MediaType::Screen,
            dppx: 2.0,
            root_font_size_px: 16.0,
        };
        assert!(eval_media_query("(min-width: 768px) and (max-width: 1200px) and (prefers-color-scheme: dark)", &env));
        assert!(eval_media_query("(prefers-reduced-motion: reduce) and (hover: hover)", &env));
        assert!(!eval_media_query("(min-width: 1280px) or (prefers-color-scheme: light)", &env));
        assert!(eval_media_query("not (max-width: 600px)", &env));
        assert!(eval_media_query("(width >= 1024px)", &env));

        assert!(eval_supports_standard("(display: grid) and (not (foo: bar))"));
        assert!(!eval_supports_standard("(display: grid) and (foo: bar)"));
        assert!(eval_supports_standard("(foo: bar) or (display: flex)"));
        assert!(eval_supports_standard("selector(:has(> img))"));
    }

    #[test]
    fn test_attribute_prefix_suffix_on_multibyte_values_do_not_panic() {
        let mut dom = DomTree::new();
        let e = dom.add_node(DomElement::new("p").with_attr("title", "\u{e9}"));
        let f = dom.add_node(DomElement::new("p").with_attr("title", "caf\u{e9}-x"));
        for sel in ["[title^=a]", "[title$=a]", "[title|=a]", "[title^=a i]", "[title$=a i]"] {
            assert!(!Selector4::parse(sel).unwrap().matches(&dom, e), "{sel}");
        }
        assert!(Selector4::parse("[title^=\"caf\u{e9}\"]").unwrap().matches(&dom, f));
        assert!(Selector4::parse("[title$=X i]").unwrap().matches(&dom, f));
        assert!(Selector4::parse("[title|=\"caf\u{e9}\"]").unwrap().matches(&dom, f));
    }
}
