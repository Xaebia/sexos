// SPDX-License-Identifier: GPL-3.0-only
//! WHATWG HTML5 Tree Builder and Speculative Preload Scanner (`#![no_std]` + `alloc`).
//!
//! Implements:
//! - [`Html5Tokenizer`]: HTML5 tokenization for tags, attributes, character references,
//!   comments, doctypes, rawtext (`<script>`, `<style>`), and RCDATA (`<title>`, `<textarea>`).
//! - [`Html5TreeBuilder`]: WHATWG insertion modes, adoption agency algorithm for misnested
//!   formatting elements, foster parenting for stray table content, inert `<template>`
//!   document fragments, foreign `<svg>`/`<math>` namespaces with attribute fixups and
//!   breakout tags, and a configurable nesting depth cap ([`MAX_DOM_DEPTH`]).
//! - [`PreloadScanner`]: single-pass speculative subresource discovery for scripts,
//!   stylesheets, preload/modulepreload links, eager images, and `<base href>`.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::borrow::Cow;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

/// Maximum open-element nesting depth permitted by the tree builder.
pub const MAX_DOM_DEPTH: usize = 256;

// ===========================================================================
// 1. DOM Representation
// ===========================================================================

/// XML/HTML namespace of an element node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Namespace {
    Html,
    Svg,
    MathMl,
}

/// Element attribute key/value pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Html5Attr {
    pub name: String,
    pub value: String,
}

impl Html5Attr {
    pub fn new(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self { name: name.into(), value: value.into() }
    }
}

/// Discriminant and payload for an [`Html5Node`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Html5NodeKind {
    Document,
    DocumentFragment,
    Doctype { name: String, public_id: String, system_id: String },
    Element {
        tag: String,
        namespace: Namespace,
        attrs: Vec<Html5Attr>,
        /// For `<template>` elements, the node ID of the inert `DocumentFragment`.
        template_contents: Option<usize>,
    },
    Text(String),
    Comment(String),
}

/// Single node inside an [`Html5Doc`] arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Html5Node {
    pub id: usize,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub kind: Html5NodeKind,
}

impl Html5Node {
    /// Returns the tag name if this node is an element.
    pub fn tag_name(&self) -> Option<&str> {
        match &self.kind {
            Html5NodeKind::Element { tag, .. } => Some(tag.as_str()),
            _ => None,
        }
    }

    /// Returns the namespace if this node is an element.
    pub fn namespace(&self) -> Option<Namespace> {
        match &self.kind {
            Html5NodeKind::Element { namespace, .. } => Some(*namespace),
            _ => None,
        }
    }

    /// Looks up an attribute value by exact name.
    pub fn attr(&self, name: &str) -> Option<&str> {
        match &self.kind {
            Html5NodeKind::Element { attrs, .. } => attrs
                .iter()
                .find(|a| a.name == name)
                .map(|a| a.value.as_str()),
            _ => None,
        }
    }

    /// Returns the inert fragment ID if this node is a `<template>` element.
    pub fn template_contents(&self) -> Option<usize> {
        match &self.kind {
            Html5NodeKind::Element { template_contents, .. } => *template_contents,
            _ => None,
        }
    }
}

/// Arena-backed HTML5 document tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Html5Doc {
    pub nodes: Vec<Html5Node>,
    pub root: usize,
    pub quirks_mode: bool,
}

impl Default for Html5Doc {
    fn default() -> Self {
        Self::new()
    }
}

impl Html5Doc {
    /// Creates an empty document with a root `Document` node at index `0`.
    pub fn new() -> Self {
        let root_node = Html5Node { id: 0, parent: None, children: Vec::new(), kind: Html5NodeKind::Document };
        Self { nodes: vec![root_node], root: 0, quirks_mode: false }
    }

    /// Allocates a detached node in the arena and returns its ID.
    pub fn alloc_node(&mut self, kind: Html5NodeKind) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Html5Node { id, parent: None, children: Vec::new(), kind });
        id
    }

    /// Returns a shared reference to node `id`.
    pub fn node(&self, id: usize) -> Option<&Html5Node> {
        self.nodes.get(id)
    }

    /// Returns a mutable reference to node `id`.
    pub fn node_mut(&mut self, id: usize) -> Option<&mut Html5Node> {
        self.nodes.get_mut(id)
    }

    /// Detaches `child` from its current parent, if any.
    pub fn detach(&mut self, child: usize) {
        if let Some(old_parent) = self.nodes.get_mut(child).and_then(|n| n.parent.take()) {
            if let Some(p) = self.nodes.get_mut(old_parent) {
                p.children.retain(|&c| c != child);
            }
        }
    }

    /// Appends `child` to `parent`, detaching it from any previous parent first.
    pub fn append_child(&mut self, parent: usize, child: usize) {
        if parent == child || parent >= self.nodes.len() || child >= self.nodes.len() {
            return;
        }
        self.detach(child);
        self.nodes[child].parent = Some(parent);
        self.nodes[parent].children.push(child);
    }

    /// Inserts `child` immediately before `reference` in `parent`.
    /// Falls back to appending if `reference` is not found in `parent`.
    pub fn insert_before(&mut self, parent: usize, child: usize, reference: usize) {
        if parent == child || parent >= self.nodes.len() || child >= self.nodes.len() {
            return;
        }
        self.detach(child);
        self.nodes[child].parent = Some(parent);
        let pos = self.nodes[parent]
            .children
            .iter()
            .rposition(|&c| c == reference);
        match pos {
            Some(idx) => self.nodes[parent].children.insert(idx, child),
            None => self.nodes[parent].children.push(child),
        }
    }

    /// Finds the first element in live document order matching `tag`.
    /// Does not descend into inert `<template>` fragments.
    pub fn find_first_element(&self, tag: &str) -> Option<usize> {
        let mut stack = vec![self.root];
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            if node.tag_name() == Some(tag) {
                return Some(id);
            }
            for &child in node.children.iter().rev() {
                stack.push(child);
            }
        }
        None
    }

    /// Collects all elements in live document order matching `tag`.
    /// Does not descend into inert `<template>` fragments.
    pub fn find_all_elements(&self, tag: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut stack = vec![self.root];
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            if node.tag_name() == Some(tag) {
                out.push(id);
            }
            for &child in node.children.iter().rev() {
                stack.push(child);
            }
        }
        out
    }

    /// Concatenates descendant text nodes under `root_id` (excluding inert templates).
    pub fn text_content(&self, root_id: usize) -> String {
        let mut out = String::new();
        let mut stack = vec![root_id];
        while let Some(id) = stack.pop() {
            if let Some(node) = self.nodes.get(id) {
                match &node.kind {
                    Html5NodeKind::Text(t) => out.push_str(t),
                    _ => {
                        for &c in node.children.iter().rev() {
                            stack.push(c);
                        }
                    }
                }
            }
        }
        out
    }

    /// Computes the maximum element depth reachable from `self.root`.
    pub fn max_tree_depth(&self) -> usize {
        let mut max_d = 0usize;
        let mut stack = vec![(self.root, 0usize)];
        while let Some((id, depth)) = stack.pop() {
            if depth > max_d {
                max_d = depth;
            }
            if let Some(node) = self.nodes.get(id) {
                let next_d = if matches!(node.kind, Html5NodeKind::Element { .. }) { depth + 1 } else { depth };
                for &c in &node.children {
                    stack.push((c, next_d));
                }
            }
        }
        max_d
    }

    /// Serializes the subtree rooted at `id` to a compact HTML string for inspection.
    pub fn serialize(&self, id: usize) -> String {
        let mut out = String::new();
        self.serialize_into(id, &mut out);
        out
    }

    fn serialize_into(&self, root_id: usize, out: &mut String) {
        enum Frame {
            Visit(usize),
            Close(usize),
        }
        let mut stack = vec![Frame::Visit(root_id)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Close(id) => {
                    if let Some(Html5Node { kind: Html5NodeKind::Element { tag, .. }, .. }) =
                        self.nodes.get(id)
                    {
                        out.push_str("</");
                        out.push_str(tag);
                        out.push('>');
                    }
                }
                Frame::Visit(id) => {
                    let Some(node) = self.nodes.get(id) else {
                        continue;
                    };
                    match &node.kind {
                        Html5NodeKind::Document | Html5NodeKind::DocumentFragment => {
                            for &c in node.children.iter().rev() {
                                stack.push(Frame::Visit(c));
                            }
                        }
                        Html5NodeKind::Doctype { name, .. } => {
                            out.push_str("<!DOCTYPE ");
                            out.push_str(name);
                            out.push('>');
                        }
                        Html5NodeKind::Comment(data) => {
                            out.push_str("<!--");
                            out.push_str(data);
                            out.push_str("-->");
                        }
                        Html5NodeKind::Text(text) => {
                            out.push_str(text);
                        }
                        Html5NodeKind::Element { tag, namespace, attrs, .. } => {
                            out.push('<');
                            out.push_str(tag);
                            for a in attrs {
                                out.push(' ');
                                out.push_str(&a.name);
                                out.push_str("=\"");
                                out.push_str(&a.value);
                                out.push('"');
                            }
                            out.push('>');
                            if *namespace == Namespace::Html && is_void_element(tag) {
                                continue;
                            }
                            stack.push(Frame::Close(id));
                            for &c in node.children.iter().rev() {
                                stack.push(Frame::Visit(c));
                            }
                        }
                    }
                }
            }
        }
    }
}

// ===========================================================================
// 2. HTML5 Tokenizer & Character Reference Decoder
// ===========================================================================

/// Tokenizer lexical mode controlled by the tree builder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenizerState {
    Data,
    /// Rawtext mode (`<script>`, `<style>`): no entity decoding, closes on matching end tag.
    RawText(String),
    /// RCDATA mode (`<title>`, `<textarea>`): decodes entities, closes on matching end tag.
    RcData(String),
}

/// Token emitted by [`Html5Tokenizer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Html5Token {
    Doctype { name: String, public_id: String, system_id: String, force_quirks: bool },
    StartTag { name: String, attrs: Vec<Html5Attr>, self_closing: bool },
    EndTag { name: String },
    Comment(String),
    Text(String),
    Eof,
}

enum EntityReplacement {
    Static(&'static str),
    Char(char),
}

#[inline]
fn decode_entities_cow(input: &str) -> Cow<'_, str> {
    if !input.as_bytes().contains(&b'&') {
        return Cow::Borrowed(input);
    }
    Cow::Owned(decode_entities_slow(input))
}

/// Decodes HTML5 named and numeric character references in `input`.
pub fn decode_entities(input: &str) -> String {
    if !input.as_bytes().contains(&b'&') {
        return input.to_string();
    }
    decode_entities_slow(input)
}

fn decode_entities_slow(input: &str) -> String {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut span_start = 0usize;
    let mut i = 0usize;

    while i < len {
        let Some(rel) = bytes[i..].iter().position(|&b| b == b'&') else {
            break;
        };
        let amp = i + rel;
        if let Some((decoded, consumed)) = parse_entity_at(&input[amp..]) {
            if amp > span_start {
                out.push_str(&input[span_start..amp]);
            }
            match decoded {
                EntityReplacement::Static(s) => out.push_str(s),
                EntityReplacement::Char(ch) => out.push(ch),
            }
            i = amp + consumed;
            span_start = i;
        } else {
            i = amp + 1;
        }
    }
    if span_start < len {
        out.push_str(&input[span_start..]);
    }
    out
}

fn parse_entity_at(slice: &str) -> Option<(EntityReplacement, usize)> {
    let bytes = slice.as_bytes();
    if bytes.len() < 3 || bytes[0] != b'&' {
        return None;
    }

    // Numeric character reference: &#...; or &#x...; / &#X...;
    if bytes[1] == b'#' {
        let mut idx = 2;
        let is_hex = idx < bytes.len() && (bytes[idx] == b'x' || bytes[idx] == b'X');
        if is_hex {
            idx += 1;
        }
        let digits_start = idx;
        while idx < bytes.len() {
            let b = bytes[idx];
            let valid = if is_hex { b.is_ascii_hexdigit() } else { b.is_ascii_digit() };
            if valid {
                idx += 1;
            } else {
                break;
            }
        }
        if idx == digits_start {
            return None;
        }
        let digits = &slice[digits_start..idx];
        let consumed = if idx < bytes.len() && bytes[idx] == b';' { idx + 1 } else { idx };
        let radix = if is_hex { 16 } else { 10 };
        let cp = u32::from_str_radix(digits, radix).unwrap_or(0xFFFD);
        let ch = decode_numeric_codepoint(cp);
        return Some((EntityReplacement::Char(ch), consumed));
    }

    // Named character reference
    let mut idx = 1;
    while idx < bytes.len() && bytes[idx].is_ascii_alphanumeric() {
        idx += 1;
    }
    if idx == 1 {
        return None;
    }
    let has_semi = idx < bytes.len() && bytes[idx] == b';';
    let name = &slice[1..idx];
    let consumed = if has_semi { idx + 1 } else { idx };

    let resolved = match name {
        "amp" | "AMP" => "&",
        "lt" | "LT" => "<",
        "gt" | "GT" => ">",
        "quot" | "QUOT" => "\"",
        "apos" => "'",
        "nbsp" => "\u{00A0}",
        "copy" | "COPY" => "\u{00A9}",
        "reg" | "REG" => "\u{00AE}",
        "mdash" => "\u{2014}",
        "ndash" => "\u{2013}",
        "hellip" => "\u{2026}",
        "laquo" => "\u{00AB}",
        "raquo" => "\u{00BB}",
        _ => return None,
    };
    Some((EntityReplacement::Static(resolved), consumed))
}

fn decode_numeric_codepoint(cp: u32) -> char {
    if cp == 0 || cp > 0x10FFFF || (0xD800..=0xDFFF).contains(&cp) {
        return '\u{FFFD}';
    }
    // Common Windows-1252 C1 replacements (0x80..=0x9F)
    match cp {
        0x80 => '\u{20AC}',
        0x82 => '\u{201A}',
        0x83 => '\u{0192}',
        0x84 => '\u{201E}',
        0x85 => '\u{2026}',
        0x91 => '\u{2018}',
        0x92 => '\u{2019}',
        0x93 => '\u{201C}',
        0x94 => '\u{201D}',
        0x95 => '\u{2022}',
        0x96 => '\u{2013}',
        0x97 => '\u{2014}',
        0x99 => '\u{2122}',
        _ => char::from_u32(cp).unwrap_or('\u{FFFD}'),
    }
}

/// Streaming HTML5 tokenizer supporting Data, RawText, and RcData states.
pub struct Html5Tokenizer<'a> {
    input: &'a str,
    pos: usize,
    state: TokenizerState,
}

impl<'a> Html5Tokenizer<'a> {
    pub fn new(input: &'a str) -> Self {
        Self { input, pos: 0, state: TokenizerState::Data }
    }

    /// Switches tokenizer lexical state (called by tree builder on rawtext/rcdata elements).
    pub fn set_state(&mut self, state: TokenizerState) {
        self.state = state;
    }

    /// Returns the current tokenizer state.
    pub fn state(&self) -> &TokenizerState {
        &self.state
    }

    /// Convenience helper to collect all tokens in Data/RawText/RcData mode.
    pub fn tokenize_all(input: &'a str) -> Vec<Html5Token> {
        let mut tok = Self::new(input);
        let mut tokens = Vec::new();
        loop {
            let t = tok.next_token();
            if let Html5Token::StartTag {
                ref name,
                self_closing,
                ..
            } = t
            {
                if !self_closing {
                    if name == "script" || name == "style" {
                        tok.set_state(TokenizerState::RawText(name.clone()));
                    } else if name == "title" || name == "textarea" {
                        tok.set_state(TokenizerState::RcData(name.clone()));
                    }
                }
            }
            let is_eof = matches!(t, Html5Token::Eof);
            tokens.push(t);
            if is_eof {
                break;
            }
        }
        tokens
    }

    /// Reads the next token from the input stream.
    pub fn next_token(&mut self) -> Html5Token {
        if self.pos >= self.input.len() {
            return Html5Token::Eof;
        }
        let outcome = match &self.state {
            TokenizerState::Data => return self.next_data_token(),
            TokenizerState::RawText(end_tag) => {
                Self::scan_raw_or_rcdata(self.input, &mut self.pos, end_tag, false)
            }
            TokenizerState::RcData(end_tag) => {
                Self::scan_raw_or_rcdata(self.input, &mut self.pos, end_tag, true)
            }
        };
        match outcome {
            RawScanOutcome::Token(tok) => tok,
            RawScanOutcome::ResetAndToken(tok) => {
                self.state = TokenizerState::Data;
                tok
            }
            RawScanOutcome::EndTag => {
                self.state = TokenizerState::Data;
                self.scan_end_tag()
            }
        }
    }

    fn remaining(&self) -> &'a str {
        &self.input[self.pos..]
    }

    fn scan_raw_or_rcdata(
        input: &'a str,
        pos: &mut usize,
        end_tag: &str,
        decode: bool,
    ) -> RawScanOutcome {
        let start = *pos;
        let bytes = input.as_bytes();
        let len = bytes.len();
        let end_bytes = end_tag.as_bytes();

        while *pos < len {
            let Some(rel) = bytes[*pos..].iter().position(|&b| b == b'<') else {
                *pos = len;
                break;
            };
            *pos += rel;
            if *pos + 1 < len
                && bytes[*pos + 1] == b'/'
                && matches_end_tag_bytes(bytes, *pos + 2, end_bytes)
            {
                if *pos > start {
                    let raw = &input[start..*pos];
                    let text = if decode { decode_entities(raw) } else { raw.to_string() };
                    return RawScanOutcome::Token(Html5Token::Text(text));
                }
                return RawScanOutcome::EndTag;
            }
            *pos += 1;
        }

        let raw = &input[start..*pos];
        let text = if decode { decode_entities(raw) } else { raw.to_string() };
        if text.is_empty() {
            RawScanOutcome::ResetAndToken(Html5Token::Eof)
        } else {
            RawScanOutcome::ResetAndToken(Html5Token::Text(text))
        }
    }

    fn next_data_token(&mut self) -> Html5Token {
        let bytes = self.input.as_bytes();
        if bytes[self.pos] == b'<' {
            let rem = self.remaining();
            if rem.starts_with("<!--") {
                return self.scan_comment();
            }
            if rem.len() >= 9 && rem.as_bytes()[..9].eq_ignore_ascii_case(b"<!doctype") {
                return self.scan_doctype();
            }
            if rem.starts_with("<!") || rem.starts_with("<?") {
                return self.scan_bogus_comment();
            }
            if rem.starts_with("</") {
                if rem.len() >= 3 && rem.as_bytes()[2].is_ascii_alphabetic() {
                    return self.scan_end_tag();
                }
                return self.scan_bogus_comment();
            }
            if rem.len() >= 2 && rem.as_bytes()[1].is_ascii_alphabetic() {
                return self.scan_start_tag();
            }
            // Literal '<' not starting a tag: emit as text.
            let start = self.pos;
            self.pos += 1;
            self.pos += bytes[self.pos..]
                .iter()
                .position(|&b| b == b'<')
                .unwrap_or(bytes.len() - self.pos);
            return Html5Token::Text(decode_entities(&self.input[start..self.pos]));
        }

        let start = self.pos;
        self.pos += bytes[start..]
            .iter()
            .position(|&b| b == b'<')
            .unwrap_or(bytes.len() - start);
        Html5Token::Text(decode_entities(&self.input[start..self.pos]))
    }

    fn scan_comment(&mut self) -> Html5Token {
        self.pos += 4; // skip "<!--"
        let start = self.pos;
        if let Some(rel) = self.remaining().find("-->") {
            let data = self.input[start..start + rel].to_string();
            self.pos = start + rel + 3;
            Html5Token::Comment(data)
        } else {
            let data = self.input[start..].to_string();
            self.pos = self.input.len();
            Html5Token::Comment(data)
        }
    }

    fn scan_bogus_comment(&mut self) -> Html5Token {
        self.pos += 2; // skip "<!" or "<?" or "</"
        let start = self.pos;
        if let Some(rel) = self.remaining().find('>') {
            let data = self.input[start..start + rel].to_string();
            self.pos = start + rel + 1;
            Html5Token::Comment(data)
        } else {
            let data = self.input[start..].to_string();
            self.pos = self.input.len();
            Html5Token::Comment(data)
        }
    }

    fn scan_doctype(&mut self) -> Html5Token {
        self.pos += 9; // skip "<!doctype"
        self.skip_ascii_ws();
        let name_start = self.pos;
        let bytes = self.input.as_bytes();
        while self.pos < bytes.len()
            && !bytes[self.pos].is_ascii_whitespace()
            && bytes[self.pos] != b'>'
        {
            self.pos += 1;
        }
        let name = self.input[name_start..self.pos].to_ascii_lowercase();
        let mut public_id = String::new();
        let mut system_id = String::new();

        self.skip_ascii_ws();
        let rem = self.remaining();
        if rem.len() >= 6 && rem.as_bytes()[..6].eq_ignore_ascii_case(b"public") {
            self.pos += 6;
            self.skip_ascii_ws();
            public_id = self.scan_quoted_string();
            self.skip_ascii_ws();
            if self.pos < bytes.len() && (bytes[self.pos] == b'"' || bytes[self.pos] == b'\'') {
                system_id = self.scan_quoted_string();
            }
        } else if rem.len() >= 6 && rem.as_bytes()[..6].eq_ignore_ascii_case(b"system") {
            self.pos += 6;
            self.skip_ascii_ws();
            system_id = self.scan_quoted_string();
        }

        while self.pos < bytes.len() && bytes[self.pos] != b'>' {
            self.pos += 1;
        }
        if self.pos < bytes.len() && bytes[self.pos] == b'>' {
            self.pos += 1;
        }

        let force_quirks = name != "html";
        Html5Token::Doctype { name, public_id, system_id, force_quirks }
    }

    fn scan_quoted_string(&mut self) -> String {
        self.scan_quoted_slice().to_string()
    }

    fn scan_quoted_slice(&mut self) -> &'a str {
        let bytes = self.input.as_bytes();
        if self.pos >= bytes.len() {
            return "";
        }
        let quote = bytes[self.pos];
        if quote != b'"' && quote != b'\'' {
            return "";
        }
        self.pos += 1;
        let start = self.pos;
        let rel = bytes[start..]
            .iter()
            .position(|&b| b == quote)
            .unwrap_or(bytes.len() - start);
        self.pos = start + rel;
        let val = &self.input[start..self.pos];
        if self.pos < bytes.len() && bytes[self.pos] == quote {
            self.pos += 1;
        }
        val
    }

    fn scan_start_tag(&mut self) -> Html5Token {
        self.pos += 1; // skip '<'
        let bytes = self.input.as_bytes();
        let name_start = self.pos;
        while self.pos < bytes.len()
            && !bytes[self.pos].is_ascii_whitespace()
            && bytes[self.pos] != b'>'
            && bytes[self.pos] != b'/'
        {
            self.pos += 1;
        }
        let name = ascii_lower_string(&self.input[name_start..self.pos]);
        let mut attrs: Vec<Html5Attr> = Vec::new();
        let mut self_closing = false;

        loop {
            self.skip_ascii_ws();
            if self.pos >= bytes.len() {
                break;
            }
            if bytes[self.pos] == b'>' {
                self.pos += 1;
                break;
            }
            if bytes[self.pos] == b'/' {
                self.pos += 1;
                if self.pos < bytes.len() && bytes[self.pos] == b'>' {
                    self_closing = true;
                    self.pos += 1;
                    break;
                }
                continue;
            }

            // Attribute name
            let attr_start = self.pos;
            while self.pos < bytes.len()
                && !bytes[self.pos].is_ascii_whitespace()
                && bytes[self.pos] != b'='
                && bytes[self.pos] != b'>'
                && bytes[self.pos] != b'/'
            {
                self.pos += 1;
            }
            let raw_attr_name = &self.input[attr_start..self.pos];
            self.skip_ascii_ws();

            let raw_val = if self.pos < bytes.len() && bytes[self.pos] == b'=' {
                self.pos += 1;
                self.skip_ascii_ws();
                if self.pos < bytes.len() && (bytes[self.pos] == b'"' || bytes[self.pos] == b'\'')
                {
                    self.scan_quoted_slice()
                } else {
                    let val_start = self.pos;
                    while self.pos < bytes.len()
                        && !bytes[self.pos].is_ascii_whitespace()
                        && bytes[self.pos] != b'>'
                    {
                        self.pos += 1;
                    }
                    &self.input[val_start..self.pos]
                }
            } else {
                ""
            };

            // First attribute of a given name wins per HTML5 spec.
            if !raw_attr_name.is_empty() {
                let attr_name = ascii_lower_string(raw_attr_name);
                if !attrs.iter().any(|a| a.name == attr_name) {
                    attrs.push(Html5Attr {
                        name: attr_name,
                        value: if raw_val.is_empty() {
                            String::new()
                        } else {
                            decode_entities(raw_val)
                        },
                    });
                }
            }
        }

        Html5Token::StartTag { name, attrs, self_closing }
    }

    fn scan_end_tag(&mut self) -> Html5Token {
        self.pos += 2; // skip "</"
        let bytes = self.input.as_bytes();
        let name_start = self.pos;
        while self.pos < bytes.len()
            && !bytes[self.pos].is_ascii_whitespace()
            && bytes[self.pos] != b'>'
            && bytes[self.pos] != b'/'
        {
            self.pos += 1;
        }
        let name = ascii_lower_string(&self.input[name_start..self.pos]);
        if let Some(rel) = bytes[self.pos..].iter().position(|&b| b == b'>') {
            self.pos += rel + 1;
        } else {
            self.pos = bytes.len();
        }
        Html5Token::EndTag { name }
    }

    fn skip_ascii_ws(&mut self) {
        let bytes = self.input.as_bytes();
        while self.pos < bytes.len() && bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
}

enum RawScanOutcome {
    Token(Html5Token),
    ResetAndToken(Html5Token),
    EndTag,
}

#[inline]
fn matches_end_tag_bytes(bytes: &[u8], idx: usize, expected_lower: &[u8]) -> bool {
    let end = idx + expected_lower.len();
    if end > bytes.len() {
        return false;
    }
    if !bytes[idx..end].eq_ignore_ascii_case(expected_lower) {
        return false;
    }
    if end == bytes.len() {
        return true;
    }
    let next = bytes[end];
    next == b'>' || next == b'/' || next.is_ascii_whitespace()
}

#[inline]
fn ascii_lower_string(s: &str) -> String {
    if s.bytes().any(|b| b.is_ascii_uppercase()) {
        s.to_ascii_lowercase()
    } else {
        s.to_string()
    }
}

// ===========================================================================
// 3. Element Classification & Foreign Content Helpers
// ===========================================================================

#[inline]
fn is_void_element(tag: &str) -> bool {
    matches!(
        tag,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

#[inline]
fn is_formatting_tag(tag: &str) -> bool {
    matches!(
        tag,
        "a" | "b"
            | "big"
            | "code"
            | "em"
            | "font"
            | "i"
            | "nobr"
            | "s"
            | "small"
            | "strike"
            | "strong"
            | "tt"
            | "u"
    )
}

#[inline]
fn is_p_closing_tag(tag: &str) -> bool {
    matches!(
        tag,
        "address"
            | "article"
            | "aside"
            | "blockquote"
            | "details"
            | "dialog"
            | "div"
            | "dl"
            | "fieldset"
            | "figcaption"
            | "figure"
            | "footer"
            | "form"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "header"
            | "hgroup"
            | "hr"
            | "main"
            | "menu"
            | "nav"
            | "ol"
            | "p"
            | "pre"
            | "section"
            | "table"
            | "ul"
    )
}

#[inline]
fn is_special_tag(tag: &str) -> bool {
    matches!(
        tag,
        "address"
            | "applet"
            | "area"
            | "article"
            | "aside"
            | "base"
            | "blockquote"
            | "body"
            | "br"
            | "button"
            | "caption"
            | "col"
            | "colgroup"
            | "dd"
            | "details"
            | "dir"
            | "div"
            | "dl"
            | "dt"
            | "embed"
            | "fieldset"
            | "figcaption"
            | "figure"
            | "footer"
            | "form"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "head"
            | "header"
            | "hr"
            | "html"
            | "iframe"
            | "img"
            | "input"
            | "li"
            | "link"
            | "main"
            | "marquee"
            | "menu"
            | "meta"
            | "nav"
            | "noembed"
            | "noframes"
            | "noscript"
            | "object"
            | "ol"
            | "p"
            | "param"
            | "plaintext"
            | "pre"
            | "script"
            | "section"
            | "select"
            | "style"
            | "summary"
            | "table"
            | "tbody"
            | "td"
            | "template"
            | "textarea"
            | "tfoot"
            | "th"
            | "thead"
            | "title"
            | "tr"
            | "ul"
            | "wbr"
    )
}

#[inline]
fn is_foreign_breakout_tag(tag: &str) -> bool {
    matches!(
        tag,
        "b" | "big"
            | "blockquote"
            | "body"
            | "br"
            | "center"
            | "code"
            | "dd"
            | "div"
            | "dl"
            | "dt"
            | "em"
            | "embed"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "head"
            | "hr"
            | "i"
            | "img"
            | "li"
            | "listing"
            | "menu"
            | "meta"
            | "nobr"
            | "ol"
            | "p"
            | "pre"
            | "ruby"
            | "s"
            | "small"
            | "span"
            | "strong"
            | "strike"
            | "sub"
            | "sup"
            | "table"
            | "tt"
            | "u"
            | "ul"
            | "var"
    )
}

#[inline]
fn is_html_integration_point(ns: Namespace, tag: &str) -> bool {
    match ns {
        Namespace::Svg => matches!(tag, "foreignObject" | "desc" | "title"),
        Namespace::MathMl => matches!(tag, "mi" | "mo" | "mn" | "ms" | "mtext"),
        Namespace::Html => false,
    }
}

#[inline]
fn is_implied_end_tag(tag: &str) -> bool {
    matches!(
        tag,
        "dd" | "dt" | "li" | "optgroup" | "option" | "p" | "rb" | "rp" | "rt" | "rtc"
    )
}

#[inline]
fn adjusted_svg_tag_name(tag: &str) -> Option<&'static str> {
    Some(match tag {
        "altglyph" => "altGlyph",
        "altglyphdef" => "altGlyphDef",
        "altglyphitem" => "altGlyphItem",
        "animatecolor" => "animateColor",
        "animatemotion" => "animateMotion",
        "animatetransform" => "animateTransform",
        "clippath" => "clipPath",
        "feblend" => "feBlend",
        "fecolormatrix" => "feColorMatrix",
        "fecomposite" => "feComposite",
        "fegaussianblur" => "feGaussianBlur",
        "foreignobject" => "foreignObject",
        "lineargradient" => "linearGradient",
        "radialgradient" => "radialGradient",
        "textpath" => "textPath",
        _ => return None,
    })
}

#[inline]
fn adjusted_svg_attr_name(name: &str) -> Option<&'static str> {
    Some(match name {
        "viewbox" => "viewBox",
        "preserveaspectratio" => "preserveAspectRatio",
        "basefrequency" => "baseFrequency",
        "clippathunits" => "clipPathUnits",
        "gradienttransform" => "gradientTransform",
        "gradientunits" => "gradientUnits",
        "markerheight" => "markerHeight",
        "markerunits" => "markerUnits",
        "markerwidth" => "markerWidth",
        "maskunits" => "maskUnits",
        "patterncontentunits" => "patternContentUnits",
        "patterntransform" => "patternTransform",
        "patternunits" => "patternUnits",
        "refx" => "refX",
        "refy" => "refY",
        "spreadmethod" => "spreadMethod",
        "stddeviation" => "stdDeviation",
        "tablevalues" => "tableValues",
        _ => return None,
    })
}

#[inline]
fn adjust_foreign_attrs(ns: Namespace, attrs: &mut [Html5Attr]) {
    match ns {
        Namespace::Svg => {
            for a in attrs {
                if let Some(fixed) = adjusted_svg_attr_name(&a.name) {
                    a.name.clear();
                    a.name.push_str(fixed);
                }
            }
        }
        Namespace::MathMl => {
            for a in attrs {
                if a.name == "definitionurl" {
                    a.name.clear();
                    a.name.push_str("definitionURL");
                }
            }
        }
        Namespace::Html => {}
    }
}

/// Compact tag IDs for O(1) open-element stack metadata and scope-count short-circuiting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum TagId {
    Other = 0,
    Html,
    Head,
    Body,
    Template,
    Table,
    Tbody,
    Thead,
    Tfoot,
    Tr,
    Td,
    Th,
    Caption,
    Applet,
    Marquee,
    Object,
    Button,
    Ol,
    Ul,
    P,
    Li,
    Dd,
    Dt,
    H1,
    H2,
    H3,
    H4,
    H5,
    H6,
    Title,
    Style,
    Script,
    Textarea,
    Address,
    Div,
}

const TAG_ID_COUNT: usize = 35;

impl TagId {
    #[inline]
    fn from_str(tag: &str) -> Self {
        match tag {
            "html" => Self::Html,
            "head" => Self::Head,
            "body" => Self::Body,
            "template" => Self::Template,
            "table" => Self::Table,
            "tbody" => Self::Tbody,
            "thead" => Self::Thead,
            "tfoot" => Self::Tfoot,
            "tr" => Self::Tr,
            "td" => Self::Td,
            "th" => Self::Th,
            "caption" => Self::Caption,
            "applet" => Self::Applet,
            "marquee" => Self::Marquee,
            "object" => Self::Object,
            "button" => Self::Button,
            "ol" => Self::Ol,
            "ul" => Self::Ul,
            "p" => Self::P,
            "li" => Self::Li,
            "dd" => Self::Dd,
            "dt" => Self::Dt,
            "h1" => Self::H1,
            "h2" => Self::H2,
            "h3" => Self::H3,
            "h4" => Self::H4,
            "h5" => Self::H5,
            "h6" => Self::H6,
            "title" => Self::Title,
            "style" => Self::Style,
            "script" => Self::Script,
            "textarea" => Self::Textarea,
            "address" => Self::Address,
            "div" => Self::Div,
            _ => Self::Other,
        }
    }
}

const FLAG_SPECIAL: u8 = 1 << 0;
const FLAG_INTEGRATION_POINT: u8 = 1 << 1;
const FLAG_IMPLIED_END: u8 = 1 << 2;
const FLAG_DEFAULT_BARRIER: u8 = 1 << 3;
const FLAG_BUTTON_BARRIER: u8 = 1 << 4;
const FLAG_LIST_BARRIER: u8 = 1 << 5;
const FLAG_TABLE_BARRIER: u8 = 1 << 6;

#[derive(Clone, Copy, Debug)]
struct OpenMeta {
    tag: TagId,
    ns: Namespace,
    flags: u8,
}

impl OpenMeta {
    #[inline]
    fn from_elem(tag: &str, ns: Namespace) -> Self {
        let tag_id = TagId::from_str(tag);
        let mut flags = 0u8;
        if ns == Namespace::Html {
            if is_special_tag(tag) {
                flags |= FLAG_SPECIAL;
            }
            if is_implied_end_tag(tag) {
                flags |= FLAG_IMPLIED_END;
            }
            if matches!(
                tag_id,
                TagId::Applet
                    | TagId::Caption
                    | TagId::Html
                    | TagId::Table
                    | TagId::Td
                    | TagId::Th
                    | TagId::Marquee
                    | TagId::Object
                    | TagId::Template
            ) {
                flags |= FLAG_DEFAULT_BARRIER | FLAG_BUTTON_BARRIER | FLAG_LIST_BARRIER;
            }
            if tag_id == TagId::Button {
                flags |= FLAG_BUTTON_BARRIER;
            }
            if matches!(tag_id, TagId::Ol | TagId::Ul) {
                flags |= FLAG_LIST_BARRIER;
            }
            if matches!(tag_id, TagId::Html | TagId::Table | TagId::Template) {
                flags |= FLAG_TABLE_BARRIER;
            }
        } else if is_html_integration_point(ns, tag) {
            flags |= FLAG_INTEGRATION_POINT;
        }
        Self { tag: tag_id, ns, flags }
    }
}

#[inline]
fn is_ascii_whitespace_only(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_whitespace())
}

// ===========================================================================
// 4. WHATWG HTML5 Tree Builder
// ===========================================================================

/// WHATWG HTML5 tree-construction insertion modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertionMode {
    Initial,
    BeforeHtml,
    BeforeHead,
    InHead,
    AfterHead,
    InBody,
    InTable,
    InTableBody,
    InRow,
    InCell,
    InTemplate,
    AfterBody,
}

#[derive(Clone, Debug)]
enum FormattingEntry {
    Marker,
    Element { node_id: usize, tag: String, attrs: Vec<Html5Attr> },
}

/// Target location for inserting a newly created node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InsertLocation {
    Append { parent: usize },
    InsertBefore { parent: usize, reference: usize },
}

/// WHATWG HTML5 Tree Builder with adoption agency, foster parenting,
/// inert `<template>` fragments, foreign namespaces, and depth capping.
pub struct Html5TreeBuilder {
    doc: Html5Doc,
    mode: InsertionMode,
    template_modes: Vec<InsertionMode>,
    open_elements: Vec<usize>,
    open_meta: Vec<OpenMeta>,
    html_tag_counts: [usize; TAG_ID_COUNT],
    open_bits: Vec<u64>,
    active_formatting: Vec<FormattingEntry>,
    head_element: Option<usize>,
    foster_parenting: bool,
    max_depth: usize,
    pending_tokenizer_state: Option<TokenizerState>,
}

impl Default for Html5TreeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Html5TreeBuilder {
    /// Creates a new tree builder with the default [`MAX_DOM_DEPTH`] cap.
    pub fn new() -> Self {
        Self::with_max_depth(MAX_DOM_DEPTH)
    }

    /// Creates a new tree builder with a custom maximum open-element nesting depth.
    pub fn with_max_depth(max_depth: usize) -> Self {
        Self {
            doc: Html5Doc::new(),
            mode: InsertionMode::Initial,
            template_modes: Vec::new(),
            open_elements: Vec::new(),
            open_meta: Vec::new(),
            html_tag_counts: [0; TAG_ID_COUNT],
            open_bits: Vec::new(),
            active_formatting: Vec::new(),
            head_element: None,
            foster_parenting: false,
            max_depth: max_depth.max(4),
            pending_tokenizer_state: None,
        }
    }

    /// Parses an HTML5 document string end-to-end and returns the resulting [`Html5Doc`].
    pub fn parse(input: &str) -> Html5Doc {
        Self::parse_with_max_depth(input, MAX_DOM_DEPTH)
    }

    /// Parses an HTML5 document string with a custom depth limit.
    pub fn parse_with_max_depth(input: &str, max_depth: usize) -> Html5Doc {
        let mut builder = Self::with_max_depth(max_depth);
        let est_nodes = input.len().min(4 * 1024 * 1024) / 32;
        if est_nodes > 0 {
            builder.doc.nodes.reserve(est_nodes);
        }
        let mut tokenizer = Html5Tokenizer::new(input);
        loop {
            let token = tokenizer.next_token();
            let is_eof = matches!(token, Html5Token::Eof);
            builder.process_token(token);
            if let Some(next_state) = builder.pending_tokenizer_state.take() {
                tokenizer.set_state(next_state);
            }
            if is_eof {
                break;
            }
        }
        builder.finish()
    }

    /// Returns the current insertion mode.
    pub fn mode(&self) -> InsertionMode {
        self.mode
    }

    /// Consumes the builder and returns the constructed [`Html5Doc`].
    pub fn finish(self) -> Html5Doc {
        self.doc
    }

    /// Processes a single token according to the current insertion mode or foreign rules.
    pub fn process_token(&mut self, token: Html5Token) {
        if self.in_foreign_content(&token) {
            self.process_foreign_token(token);
            return;
        }
        self.process_in_mode(self.mode, token);
    }

    // -----------------------------------------------------------------------
    // Stack & Node Helpers
    // -----------------------------------------------------------------------

    #[inline]
    fn set_open_bit(&mut self, id: usize) {
        let word = id / 64;
        if word >= self.open_bits.len() {
            self.open_bits.resize(word + 1, 0);
        }
        self.open_bits[word] |= 1u64 << (id & 63);
    }

    #[inline]
    fn clear_open_bit(&mut self, id: usize) {
        let word = id / 64;
        if let Some(slot) = self.open_bits.get_mut(word) {
            *slot &= !(1u64 << (id & 63));
        }
    }

    #[inline]
    fn is_node_open(&self, id: usize) -> bool {
        self.open_bits
            .get(id / 64)
            .map(|&w| (w & (1u64 << (id & 63))) != 0)
            .unwrap_or(false)
    }

    #[inline]
    fn push_open_with_meta(&mut self, id: usize, meta: OpenMeta) {
        if meta.ns == Namespace::Html && meta.tag != TagId::Other {
            self.html_tag_counts[meta.tag as usize] += 1;
        }
        self.open_elements.push(id);
        self.open_meta.push(meta);
        self.set_open_bit(id);
    }

    #[inline]
    fn push_open_node(&mut self, id: usize) {
        let meta = match self.doc.nodes.get(id).map(|n| &n.kind) {
            Some(Html5NodeKind::Element { tag, namespace, .. }) => OpenMeta::from_elem(tag, *namespace),
            _ => OpenMeta { tag: TagId::Other, ns: Namespace::Html, flags: 0 },
        };
        self.push_open_with_meta(id, meta);
    }

    #[inline]
    fn pop_open(&mut self) -> Option<usize> {
        let id = self.open_elements.pop()?;
        if let Some(meta) = self.open_meta.pop() {
            if meta.ns == Namespace::Html && meta.tag != TagId::Other {
                self.html_tag_counts[meta.tag as usize] -= 1;
            }
        }
        self.clear_open_bit(id);
        Some(id)
    }

    #[inline]
    fn truncate_open(&mut self, len: usize) {
        while self.open_elements.len() > len {
            let _ = self.pop_open();
        }
    }

    #[inline]
    fn remove_open_at(&mut self, idx: usize) -> usize {
        let id = self.open_elements.remove(idx);
        let meta = self.open_meta.remove(idx);
        if meta.ns == Namespace::Html && meta.tag != TagId::Other {
            self.html_tag_counts[meta.tag as usize] -= 1;
        }
        self.clear_open_bit(id);
        id
    }

    #[inline]
    fn insert_open_at(&mut self, idx: usize, id: usize, meta: OpenMeta) {
        if meta.ns == Namespace::Html && meta.tag != TagId::Other {
            self.html_tag_counts[meta.tag as usize] += 1;
        }
        self.open_elements.insert(idx, id);
        self.open_meta.insert(idx, meta);
        self.set_open_bit(id);
    }

    #[inline]
    fn replace_open_at(&mut self, idx: usize, new_id: usize) {
        let old_id = self.open_elements[idx];
        self.open_elements[idx] = new_id;
        self.clear_open_bit(old_id);
        self.set_open_bit(new_id);
    }

    #[inline]
    fn remove_all_open_id(&mut self, target: usize) {
        let mut idx = self.open_elements.len();
        while idx > 0 {
            idx -= 1;
            if self.open_elements[idx] == target {
                let _ = self.remove_open_at(idx);
            }
        }
    }

    #[inline]
    fn current_node(&self) -> Option<usize> {
        self.open_elements.last().copied()
    }

    #[inline]
    fn current_meta(&self) -> Option<OpenMeta> {
        self.open_meta.last().copied()
    }

    #[inline]
    fn node_tag(&self, id: usize) -> Option<&str> {
        self.doc.node(id).and_then(|n| n.tag_name())
    }

    #[inline]
    fn node_ns(&self, id: usize) -> Option<Namespace> {
        self.doc.node(id).and_then(|n| n.namespace())
    }

    #[inline]
    fn in_foreign_content(&self, token: &Html5Token) -> bool {
        if matches!(token, Html5Token::Eof) {
            return false;
        }
        let Some(meta) = self.current_meta() else {
            return false;
        };
        if meta.ns == Namespace::Html {
            return false;
        }
        (meta.flags & FLAG_INTEGRATION_POINT) == 0
    }

    fn appropriate_insertion_location(&self, override_target: Option<usize>) -> InsertLocation {
        let target = override_target
            .or_else(|| self.current_node())
            .unwrap_or(self.doc.root);

        if self.foster_parenting {
            let is_table_part = if override_target.is_none() {
                self.current_meta()
                    .map(|m| {
                        m.ns == Namespace::Html
                            && matches!(
                                m.tag,
                                TagId::Table
                                    | TagId::Tbody
                                    | TagId::Tfoot
                                    | TagId::Thead
                                    | TagId::Tr
                            )
                    })
                    .unwrap_or(false)
            } else {
                matches!(
                    self.node_tag(target),
                    Some("table" | "tbody" | "tfoot" | "thead" | "tr")
                )
            };
            if is_table_part {
                return self.foster_parent_location();
            }
        }

        // If inserting into a `<template>`, target its inert DocumentFragment instead.
        if let Some(frag_id) = self.doc.node(target).and_then(|n| n.template_contents()) {
            return InsertLocation::Append { parent: frag_id };
        }

        InsertLocation::Append { parent: target }
    }

    fn foster_parent_location(&self) -> InsertLocation {
        let last_template_pos = if self.html_tag_counts[TagId::Template as usize] > 0 {
            self.open_meta
                .iter()
                .rposition(|m| m.ns == Namespace::Html && m.tag == TagId::Template)
        } else {
            None
        };
        let last_table_pos = if self.html_tag_counts[TagId::Table as usize] > 0 {
            self.open_meta
                .iter()
                .rposition(|m| m.ns == Namespace::Html && m.tag == TagId::Table)
        } else {
            None
        };

        if let Some(t_pos) = last_template_pos {
            if last_table_pos.is_none() || t_pos > last_table_pos.unwrap_or(0) {
                let tpl_id = self.open_elements[t_pos];
                if let Some(frag) = self.doc.node(tpl_id).and_then(|n| n.template_contents()) {
                    return InsertLocation::Append { parent: frag };
                }
            }
        }

        if let Some(tbl_pos) = last_table_pos {
            let tbl_id = self.open_elements[tbl_pos];
            if let Some(parent) = self.doc.node(tbl_id).and_then(|n| n.parent) {
                return InsertLocation::InsertBefore { parent, reference: tbl_id };
            }
            if tbl_pos > 0 {
                return InsertLocation::Append { parent: self.open_elements[tbl_pos - 1] };
            }
        }

        let fallback = self.open_elements.first().copied().unwrap_or(self.doc.root);
        InsertLocation::Append { parent: fallback }
    }

    fn attach_at(&mut self, loc: InsertLocation, child: usize) {
        match loc {
            InsertLocation::Append { parent } => self.doc.append_child(parent, child),
            InsertLocation::InsertBefore { parent, reference } => {
                self.doc.insert_before(parent, child, reference)
            }
        }
    }

    fn insert_element(
        &mut self,
        tag: &str,
        namespace: Namespace,
        attrs: Vec<Html5Attr>,
        push_to_stack: bool,
    ) -> usize {
        self.insert_element_owned(tag.to_string(), namespace, attrs, push_to_stack)
    }

    fn insert_element_owned(
        &mut self,
        tag: String,
        namespace: Namespace,
        attrs: Vec<Html5Attr>,
        push_to_stack: bool,
    ) -> usize {
        let meta = if push_to_stack {
            Some(OpenMeta::from_elem(&tag, namespace))
        } else {
            None
        };
        let template_contents = if namespace == Namespace::Html && tag == "template" {
            Some(self.doc.alloc_node(Html5NodeKind::DocumentFragment))
        } else {
            None
        };
        let node_id = self.doc.alloc_node(Html5NodeKind::Element {
            tag,
            namespace,
            attrs,
            template_contents,
        });
        let loc = self.appropriate_insertion_location(None);
        self.attach_at(loc, node_id);
        if let Some(m) = meta {
            if self.open_elements.len() < self.max_depth {
                self.push_open_with_meta(node_id, m);
            }
        }
        node_id
    }

    fn insert_text_owned(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        let loc = self.appropriate_insertion_location(None);
        if self.try_merge_text_at(loc, &text) {
            return;
        }
        let tid = self.doc.alloc_node(Html5NodeKind::Text(text));
        self.attach_at(loc, tid);
    }

    #[inline]
    fn try_merge_text_at(&mut self, loc: InsertLocation, text: &str) -> bool {
        match loc {
            InsertLocation::Append { parent } => {
                if let Some(&last_child) = self.doc.nodes[parent].children.last() {
                    if let Html5NodeKind::Text(ref mut existing) = self.doc.nodes[last_child].kind {
                        existing.push_str(text);
                        return true;
                    }
                }
            }
            InsertLocation::InsertBefore { parent, reference } => {
                if let Some(pos) = self.doc.nodes[parent]
                    .children
                    .iter()
                    .rposition(|&c| c == reference)
                {
                    if pos > 0 {
                        let prev = self.doc.nodes[parent].children[pos - 1];
                        if let Html5NodeKind::Text(ref mut existing) = self.doc.nodes[prev].kind {
                            existing.push_str(text);
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn insert_comment(&mut self, data: String, target_override: Option<usize>) {
        let cid = self.doc.alloc_node(Html5NodeKind::Comment(data));
        let loc = match target_override {
            Some(p) => InsertLocation::Append { parent: p },
            None => self.appropriate_insertion_location(None),
        };
        self.attach_at(loc, cid);
    }

    #[inline]
    fn has_in_scope_id(&self, target: TagId, barrier_mask: u8) -> bool {
        if self.html_tag_counts[target as usize] == 0 {
            return false;
        }
        for m in self.open_meta.iter().rev() {
            if m.ns == Namespace::Html {
                if m.tag == target {
                    return true;
                }
                if (m.flags & barrier_mask) != 0 {
                    return false;
                }
            } else if (m.flags & FLAG_INTEGRATION_POINT) != 0 {
                return false;
            }
        }
        false
    }

    fn has_in_scope_mask(&self, target: &str, barrier_mask: u8) -> bool {
        let target_id = TagId::from_str(target);
        if target_id != TagId::Other {
            return self.has_in_scope_id(target_id, barrier_mask);
        }
        for idx in (0..self.open_elements.len()).rev() {
            let m = self.open_meta[idx];
            if m.ns == Namespace::Html {
                if m.tag == TagId::Other && self.node_tag(self.open_elements[idx]) == Some(target) {
                    return true;
                }
                if (m.flags & barrier_mask) != 0 {
                    return false;
                }
            } else if (m.flags & FLAG_INTEGRATION_POINT) != 0 {
                return false;
            }
        }
        false
    }

    #[inline]
    fn has_in_default_scope(&self, target: &str) -> bool {
        self.has_in_scope_mask(target, FLAG_DEFAULT_BARRIER)
    }

    #[inline]
    fn has_in_default_scope_id(&self, target: TagId) -> bool {
        self.has_in_scope_id(target, FLAG_DEFAULT_BARRIER)
    }

    #[inline]
    fn has_in_button_scope_id(&self, target: TagId) -> bool {
        self.has_in_scope_id(target, FLAG_BUTTON_BARRIER)
    }

    #[inline]
    fn has_in_list_item_scope_id(&self, target: TagId) -> bool {
        self.has_in_scope_id(target, FLAG_LIST_BARRIER)
    }

    #[inline]
    fn has_in_table_scope_id(&self, target: TagId) -> bool {
        self.has_in_scope_id(target, FLAG_TABLE_BARRIER)
    }

    #[inline]
    fn has_in_table_scope(&self, target: &str) -> bool {
        self.has_in_scope_mask(target, FLAG_TABLE_BARRIER)
    }

    #[inline]
    fn has_any_heading_in_default_scope(&self) -> bool {
        let heading_count = self.html_tag_counts[TagId::H1 as usize]
            + self.html_tag_counts[TagId::H2 as usize]
            + self.html_tag_counts[TagId::H3 as usize]
            + self.html_tag_counts[TagId::H4 as usize]
            + self.html_tag_counts[TagId::H5 as usize]
            + self.html_tag_counts[TagId::H6 as usize];
        if heading_count == 0 {
            return false;
        }
        for m in self.open_meta.iter().rev() {
            if m.ns == Namespace::Html {
                if matches!(
                    m.tag,
                    TagId::H1 | TagId::H2 | TagId::H3 | TagId::H4 | TagId::H5 | TagId::H6
                ) {
                    return true;
                }
                if (m.flags & FLAG_DEFAULT_BARRIER) != 0 {
                    return false;
                }
            } else if (m.flags & FLAG_INTEGRATION_POINT) != 0 {
                return false;
            }
        }
        false
    }

    #[inline]
    fn pop_until_tag_id(&mut self, target: TagId) {
        while let Some(meta) = self.open_meta.last().copied() {
            let _ = self.pop_open();
            if meta.ns == Namespace::Html && meta.tag == target {
                break;
            }
        }
    }

    fn pop_until_tag(&mut self, target: &str) {
        let target_id = TagId::from_str(target);
        if target_id != TagId::Other {
            self.pop_until_tag_id(target_id);
            return;
        }
        while let Some(id) = self.open_elements.last().copied() {
            let meta = self.open_meta[self.open_meta.len() - 1];
            let matched = meta.ns == Namespace::Html
                && meta.tag == TagId::Other
                && self.node_tag(id) == Some(target);
            let _ = self.pop_open();
            if matched {
                break;
            }
        }
    }

    #[inline]
    fn pop_until_heading(&mut self) {
        while let Some(meta) = self.open_meta.last().copied() {
            let _ = self.pop_open();
            if meta.ns == Namespace::Html
                && matches!(
                    meta.tag,
                    TagId::H1 | TagId::H2 | TagId::H3 | TagId::H4 | TagId::H5 | TagId::H6
                )
            {
                break;
            }
        }
    }

    #[inline]
    fn pop_until_cell(&mut self) {
        while let Some(meta) = self.open_meta.last().copied() {
            let _ = self.pop_open();
            if meta.ns == Namespace::Html && matches!(meta.tag, TagId::Td | TagId::Th) {
                break;
            }
        }
    }

    #[inline]
    fn close_p_if_in_button_scope(&mut self) {
        if self.has_in_button_scope_id(TagId::P) {
            self.generate_implied_end_tags_id(Some(TagId::P));
            self.pop_until_tag_id(TagId::P);
        }
    }

    #[inline]
    fn generate_implied_end_tags_id(&mut self, except: Option<TagId>) {
        while let Some(meta) = self.open_meta.last().copied() {
            if meta.ns != Namespace::Html || (meta.flags & FLAG_IMPLIED_END) == 0 {
                break;
            }
            if except.is_some() && Some(meta.tag) == except {
                break;
            }
            let _ = self.pop_open();
        }
    }

    fn generate_implied_end_tags(&mut self, except: Option<&str>) {
        let except_id = except.map(TagId::from_str);
        if matches!(except_id, None | Some(TagId::Other)) && except.is_some() {
            while let Some(id) = self.current_node() {
                let meta = self.open_meta[self.open_meta.len() - 1];
                if meta.ns != Namespace::Html || (meta.flags & FLAG_IMPLIED_END) == 0 {
                    break;
                }
                if self.node_tag(id) == except {
                    break;
                }
                let _ = self.pop_open();
            }
            return;
        }
        self.generate_implied_end_tags_id(except_id);
    }

    #[inline]
    fn clear_stack_back_to_table(&mut self) {
        while let Some(meta) = self.open_meta.last().copied() {
            if matches!(meta.tag, TagId::Table | TagId::Template | TagId::Html) {
                break;
            }
            let _ = self.pop_open();
        }
    }

    #[inline]
    fn clear_stack_back_to_table_body(&mut self) {
        while let Some(meta) = self.open_meta.last().copied() {
            if matches!(
                meta.tag,
                TagId::Tbody | TagId::Tfoot | TagId::Thead | TagId::Template | TagId::Html
            ) {
                break;
            }
            let _ = self.pop_open();
        }
    }

    #[inline]
    fn clear_stack_back_to_row(&mut self) {
        while let Some(meta) = self.open_meta.last().copied() {
            if matches!(meta.tag, TagId::Tr | TagId::Template | TagId::Html) {
                break;
            }
            let _ = self.pop_open();
        }
    }

    fn reset_insertion_mode(&mut self) {
        for (idx, meta) in self.open_meta.iter().enumerate().rev() {
            let last = idx == 0;
            match meta.tag {
                TagId::Td | TagId::Th if !last => {
                    self.mode = InsertionMode::InCell;
                    return;
                }
                TagId::Tr => {
                    self.mode = InsertionMode::InRow;
                    return;
                }
                TagId::Tbody | TagId::Thead | TagId::Tfoot => {
                    self.mode = InsertionMode::InTableBody;
                    return;
                }
                TagId::Template => {
                    self.mode = self
                        .template_modes
                        .last()
                        .copied()
                        .unwrap_or(InsertionMode::InTemplate);
                    return;
                }
                TagId::Head if !last => {
                    self.mode = InsertionMode::InHead;
                    return;
                }
                TagId::Body => {
                    self.mode = InsertionMode::InBody;
                    return;
                }
                TagId::Table => {
                    self.mode = InsertionMode::InTable;
                    return;
                }
                TagId::Html => {
                    self.mode = if self.head_element.is_none() {
                        InsertionMode::BeforeHead
                    } else {
                        InsertionMode::AfterHead
                    };
                    return;
                }
                _ if last => {
                    self.mode = InsertionMode::InBody;
                    return;
                }
                _ => {}
            }
        }
        self.mode = InsertionMode::InBody;
    }

    // -----------------------------------------------------------------------
    // Active Formatting Elements & Adoption Agency Algorithm
    // -----------------------------------------------------------------------

    fn push_active_formatting(&mut self, node_id: usize, tag: &str, attrs: Vec<Html5Attr>) {
        // Noah's Ark clause: at most 3 identical formatting entries since last marker.
        let mut count = 0usize;
        let mut earliest_match = None;
        for (i, entry) in self.active_formatting.iter().enumerate().rev() {
            match entry {
                FormattingEntry::Marker => break,
                FormattingEntry::Element { tag: et, attrs: ea, .. } => {
                    if et == tag && ea == &attrs {
                        count += 1;
                        earliest_match = Some(i);
                    }
                }
            }
        }
        if count >= 3 {
            if let Some(rm_idx) = earliest_match {
                self.active_formatting.remove(rm_idx);
            }
        }
        self.active_formatting.push(FormattingEntry::Element { node_id, tag: tag.to_string(), attrs });
    }

    fn clear_active_formatting_to_marker(&mut self) {
        while let Some(entry) = self.active_formatting.pop() {
            if matches!(entry, FormattingEntry::Marker) {
                break;
            }
        }
    }

    fn reconstruct_active_formatting(&mut self) {
        if self.active_formatting.is_empty() {
            return;
        }
        let last_idx = self.active_formatting.len() - 1;
        match &self.active_formatting[last_idx] {
            FormattingEntry::Marker => return,
            FormattingEntry::Element { node_id, .. } => {
                if self.is_node_open(*node_id) {
                    return;
                }
            }
        }

        // Walk backwards to find the first entry that is not open and not a marker.
        let mut idx = last_idx;
        loop {
            if idx == 0 {
                break;
            }
            let prev = idx - 1;
            match &self.active_formatting[prev] {
                FormattingEntry::Marker => break,
                FormattingEntry::Element { node_id, .. } => {
                    if self.is_node_open(*node_id) {
                        break;
                    }
                }
            }
            idx = prev;
        }

        // Reopen formatting elements forward from `idx` to end.
        while idx < self.active_formatting.len() {
            let (tag, attrs) = match &self.active_formatting[idx] {
                FormattingEntry::Element { tag, attrs, .. } => (tag.clone(), attrs.clone()),
                FormattingEntry::Marker => {
                    idx += 1;
                    continue;
                }
            };
            let new_id = self.insert_element(&tag, Namespace::Html, attrs.clone(), true);
            self.active_formatting[idx] = FormattingEntry::Element { node_id: new_id, tag, attrs };
            idx += 1;
        }
    }

    /// WHATWG Adoption Agency Algorithm for misnested formatting end tags.
    fn run_adoption_agency(&mut self, subject: &str) {
        // Fast path: current node is the subject and not in active formatting.
        if let Some(cur) = self.current_node() {
            if self.node_tag(cur) == Some(subject) && self.node_ns(cur) == Some(Namespace::Html) {
                let in_afe = self.active_formatting.iter().any(|e| match e {
                    FormattingEntry::Element { node_id, .. } => *node_id == cur,
                    FormattingEntry::Marker => false,
                });
                if !in_afe {
                    let _ = self.pop_open();
                    return;
                }
            }
        }

        for _outer in 0..8 {
            // 1. Find last formatting element matching `subject` after the last marker.
            let mut afe_idx = None;
            for (i, entry) in self.active_formatting.iter().enumerate().rev() {
                match entry {
                    FormattingEntry::Marker => break,
                    FormattingEntry::Element { tag, .. } if tag == subject => {
                        afe_idx = Some(i);
                        break;
                    }
                    _ => {}
                }
            }
            let Some(fmt_afe_idx) = afe_idx else {
                // Fall back to generic end tag handling.
                self.any_other_end_tag(subject);
                return;
            };

            let fmt_node_id = match &self.active_formatting[fmt_afe_idx] {
                FormattingEntry::Element { node_id, .. } => *node_id,
                FormattingEntry::Marker => return,
            };

            // 2. If formatting element is not on open_elements, remove it from AFE and return.
            if !self.is_node_open(fmt_node_id) {
                self.active_formatting.remove(fmt_afe_idx);
                return;
            }
            let Some(fmt_open_idx) = self.open_elements.iter().rposition(|&id| id == fmt_node_id)
            else {
                self.active_formatting.remove(fmt_afe_idx);
                return;
            };

            // 3. If not in default scope, abort.
            if !self.has_in_default_scope(subject) {
                return;
            }

            // 4. Find furthest block (first special element strictly below fmt_node_id on stack).
            let furthest_block_open_idx = (fmt_open_idx + 1..self.open_elements.len()).find(|&i| {
                let m = self.open_meta[i];
                m.ns == Namespace::Html && (m.flags & FLAG_SPECIAL) != 0
            });

            let Some(fb_open_idx) = furthest_block_open_idx else {
                // No furthest block (e.g. `<b><i>hello</b> world</i>`):
                // Pop up to and including formatting element, remove it from AFE.
                self.truncate_open(fmt_open_idx);
                self.active_formatting.remove(fmt_afe_idx);
                return;
            };

            let (fmt_tag, fmt_attrs) = match &self.active_formatting[fmt_afe_idx] {
                FormattingEntry::Element { tag, attrs, .. } => (tag.clone(), attrs.clone()),
                FormattingEntry::Marker => return,
            };

            let furthest_block_id = self.open_elements[fb_open_idx];
            let common_ancestor_id = if fmt_open_idx > 0 {
                self.open_elements[fmt_open_idx - 1]
            } else {
                self.doc.root
            };

            let mut bookmark = fmt_afe_idx;
            let mut node_open_idx = fb_open_idx;
            let mut last_node_id = furthest_block_id;

            // Inner loop (capped at 3 iterations).
            for _inner_iter in 1..=3 {
                if node_open_idx == 0 {
                    break;
                }
                node_open_idx -= 1;
                let node_id = self.open_elements[node_open_idx];
                if node_id == fmt_node_id {
                    break;
                }

                let node_afe_pos = self.active_formatting.iter().position(|e| match e {
                    FormattingEntry::Element { node_id: nid, .. } => *nid == node_id,
                    FormattingEntry::Marker => false,
                });

                let Some(afe_pos) = node_afe_pos else {
                    let _ = self.remove_open_at(node_open_idx);
                    continue;
                };

                let (n_tag, n_attrs) = match &self.active_formatting[afe_pos] {
                    FormattingEntry::Element { tag, attrs, .. } => (tag.clone(), attrs.clone()),
                    FormattingEntry::Marker => break,
                };

                // Create a fresh clone of the formatting element.
                let clone_id = self.doc.alloc_node(Html5NodeKind::Element {
                    tag: n_tag.clone(),
                    namespace: Namespace::Html,
                    attrs: n_attrs.clone(),
                    template_contents: None,
                });
                self.active_formatting[afe_pos] =
                    FormattingEntry::Element { node_id: clone_id, tag: n_tag, attrs: n_attrs };
                self.replace_open_at(node_open_idx, clone_id);

                if last_node_id == furthest_block_id {
                    bookmark = afe_pos + 1;
                }

                self.doc.append_child(clone_id, last_node_id);
                last_node_id = clone_id;
            }

            // Attach `last_node_id` to `common_ancestor_id` (respecting foster parenting).
            let loc = self.appropriate_insertion_location(Some(common_ancestor_id));
            self.attach_at(loc, last_node_id);

            // Create a new clone of the subject formatting element and move furthest_block's children into it.
            let new_fmt_meta = OpenMeta::from_elem(&fmt_tag, Namespace::Html);
            let new_fmt_id = self.doc.alloc_node(Html5NodeKind::Element {
                tag: fmt_tag.clone(),
                namespace: Namespace::Html,
                attrs: fmt_attrs.clone(),
                template_contents: None,
            });
            let fb_children = core::mem::take(&mut self.doc.nodes[furthest_block_id].children);
            for &child in &fb_children {
                self.doc.nodes[child].parent = Some(new_fmt_id);
            }
            self.doc.nodes[new_fmt_id].children = fb_children;
            self.doc.append_child(furthest_block_id, new_fmt_id);

            // Update active_formatting: remove old fmt_node_id, insert new_fmt_id at bookmark.
            if let Some(old_pos) = self.active_formatting.iter().position(|e| match e {
                FormattingEntry::Element { node_id, .. } => *node_id == fmt_node_id,
                FormattingEntry::Marker => false,
            }) {
                self.active_formatting.remove(old_pos);
                if old_pos < bookmark {
                    bookmark = bookmark.saturating_sub(1);
                }
            }
            let ins_bookmark = bookmark.min(self.active_formatting.len());
            self.active_formatting.insert(
                ins_bookmark,
                FormattingEntry::Element { node_id: new_fmt_id, tag: fmt_tag, attrs: fmt_attrs },
            );

            // Update open_elements: remove old fmt_node_id, insert new_fmt_id right after furthest_block.
            if let Some(pos) = self.open_elements.iter().rposition(|&id| id == fmt_node_id) {
                let _ = self.remove_open_at(pos);
            }
            if let Some(fb_pos) = self
                .open_elements
                .iter()
                .rposition(|&id| id == furthest_block_id)
            {
                if self.open_elements.len() < self.max_depth {
                    self.insert_open_at(fb_pos + 1, new_fmt_id, new_fmt_meta);
                }
            }
        }
    }

    fn any_other_end_tag(&mut self, tag: &str) {
        let target_id = TagId::from_str(tag);
        let mut idx = self.open_elements.len();
        while idx > 0 {
            idx -= 1;
            let m = self.open_meta[idx];
            if m.ns == Namespace::Html {
                let matches = if target_id != TagId::Other {
                    m.tag == target_id
                } else {
                    m.tag == TagId::Other && self.node_tag(self.open_elements[idx]) == Some(tag)
                };
                if matches {
                    self.generate_implied_end_tags(Some(tag));
                    self.truncate_open(idx);
                    return;
                }
                if (m.flags & FLAG_SPECIAL) != 0 {
                    return;
                }
            }
        }
    }
}

// ===========================================================================
// 5. Insertion Mode Dispatch & Foreign Content Rules
// ===========================================================================

impl Html5TreeBuilder {
    fn process_foreign_token(&mut self, token: Html5Token) {
        match token {
            Html5Token::Text(t) => self.insert_text_owned(t),
            Html5Token::Comment(c) => self.insert_comment(c, None),
            Html5Token::Doctype { .. } => {}
            Html5Token::StartTag { name, mut attrs, self_closing } => {
                if is_foreign_breakout_tag(&name) {
                    // Break out of foreign content back to HTML namespace or integration point.
                    while let Some(meta) = self.current_meta() {
                        if meta.ns == Namespace::Html || (meta.flags & FLAG_INTEGRATION_POINT) != 0 {
                            break;
                        }
                        let _ = self.pop_open();
                    }
                    self.process_in_mode(
                        self.mode,
                        Html5Token::StartTag { name, attrs, self_closing },
                    );
                    return;
                }
                let cur_ns = self
                    .current_meta()
                    .map(|m| m.ns)
                    .unwrap_or(Namespace::Svg);
                let tag_owned = if cur_ns == Namespace::Svg {
                    match adjusted_svg_tag_name(&name) {
                        Some(fixed) => fixed.to_string(),
                        None => name,
                    }
                } else {
                    name
                };
                adjust_foreign_attrs(cur_ns, &mut attrs);
                self.insert_element_owned(tag_owned, cur_ns, attrs, !self_closing);
            }
            Html5Token::EndTag { name } => {
                // Walk open_elements from top looking for case-insensitive match in foreign ns.
                let mut idx = self.open_elements.len();
                while idx > 0 {
                    idx -= 1;
                    let m = self.open_meta[idx];
                    if m.ns == Namespace::Html {
                        self.process_in_mode(self.mode, Html5Token::EndTag { name });
                        return;
                    }
                    let id = self.open_elements[idx];
                    if let Some(tag) = self.node_tag(id) {
                        if tag.eq_ignore_ascii_case(&name) {
                            self.truncate_open(idx);
                            return;
                        }
                    }
                }
            }
            Html5Token::Eof => {}
        }
    }

    fn process_in_mode(&mut self, mode: InsertionMode, token: Html5Token) {
        match mode {
            InsertionMode::Initial => self.mode_initial(token),
            InsertionMode::BeforeHtml => self.mode_before_html(token),
            InsertionMode::BeforeHead => self.mode_before_head(token),
            InsertionMode::InHead => self.mode_in_head(token),
            InsertionMode::AfterHead => self.mode_after_head(token),
            InsertionMode::InBody => self.mode_in_body(token),
            InsertionMode::InTable => self.mode_in_table(token),
            InsertionMode::InTableBody => self.mode_in_table_body(token),
            InsertionMode::InRow => self.mode_in_row(token),
            InsertionMode::InCell => self.mode_in_cell(token),
            InsertionMode::InTemplate => self.mode_in_template(token),
            InsertionMode::AfterBody => self.mode_after_body(token),
        }
    }

    fn mode_initial(&mut self, token: Html5Token) {
        match token {
            Html5Token::Text(ref t) if is_ascii_whitespace_only(t) => {}
            Html5Token::Comment(c) => self.insert_comment(c, Some(self.doc.root)),
            Html5Token::Doctype { name, public_id, system_id, force_quirks } => {
                if force_quirks || name != "html" {
                    self.doc.quirks_mode = true;
                }
                let dt = self.doc.alloc_node(Html5NodeKind::Doctype { name, public_id, system_id });
                self.doc.append_child(self.doc.root, dt);
                self.mode = InsertionMode::BeforeHtml;
            }
            other => {
                self.doc.quirks_mode = true;
                self.mode = InsertionMode::BeforeHtml;
                self.process_in_mode(self.mode, other);
            }
        }
    }

    fn mode_before_html(&mut self, token: Html5Token) {
        match token {
            Html5Token::Doctype { .. } => {}
            Html5Token::Comment(c) => self.insert_comment(c, Some(self.doc.root)),
            Html5Token::Text(ref t) if is_ascii_whitespace_only(t) => {}
            Html5Token::StartTag { name, attrs, .. } if name == "html" => {
                let html_id = self.doc.alloc_node(Html5NodeKind::Element {
                    tag: name,
                    namespace: Namespace::Html,
                    attrs,
                    template_contents: None,
                });
                self.doc.append_child(self.doc.root, html_id);
                self.push_open_with_meta(html_id, OpenMeta::from_elem("html", Namespace::Html));
                self.mode = InsertionMode::BeforeHead;
            }
            Html5Token::EndTag { ref name }
                if !matches!(name.as_str(), "head" | "body" | "html" | "br") => {}
            other => {
                let html_id = self.doc.alloc_node(Html5NodeKind::Element {
                    tag: "html".to_string(),
                    namespace: Namespace::Html,
                    attrs: Vec::new(),
                    template_contents: None,
                });
                self.doc.append_child(self.doc.root, html_id);
                self.push_open_with_meta(html_id, OpenMeta::from_elem("html", Namespace::Html));
                self.mode = InsertionMode::BeforeHead;
                if !matches!(other, Html5Token::Eof) {
                    self.process_in_mode(self.mode, other);
                }
            }
        }
    }

    fn mode_before_head(&mut self, token: Html5Token) {
        match token {
            Html5Token::Text(ref t) if is_ascii_whitespace_only(t) => {}
            Html5Token::Comment(c) => self.insert_comment(c, None),
            Html5Token::Doctype { .. } => {}
            Html5Token::StartTag { name, attrs, .. } if name == "head" => {
                let head_id = self.insert_element_owned(name, Namespace::Html, attrs, true);
                self.head_element = Some(head_id);
                self.mode = InsertionMode::InHead;
            }
            Html5Token::EndTag { ref name }
                if !matches!(name.as_str(), "head" | "body" | "html" | "br") => {}
            other => {
                let head_id = self.insert_element("head", Namespace::Html, Vec::new(), true);
                self.head_element = Some(head_id);
                self.mode = InsertionMode::InHead;
                if !matches!(other, Html5Token::Eof) {
                    self.process_in_mode(self.mode, other);
                }
            }
        }
    }

    fn mode_in_head(&mut self, token: Html5Token) {
        match token {
            Html5Token::Text(t) if is_ascii_whitespace_only(&t) => {
                self.insert_text_owned(t);
            }
            Html5Token::Comment(c) => self.insert_comment(c, None),
            Html5Token::Doctype { .. } => {}
            Html5Token::StartTag { name, attrs, self_closing } => match name.as_str() {
                "base" | "basefont" | "bgsound" | "link" | "meta" => {
                    self.insert_element_owned(name, Namespace::Html, attrs, false);
                }
                "title" => {
                    self.insert_element_owned(name, Namespace::Html, attrs, true);
                    if !self_closing {
                        self.pending_tokenizer_state =
                            Some(TokenizerState::RcData("title".to_string()));
                    } else {
                        let _ = self.pop_open();
                    }
                }
                "style" | "script" => {
                    let raw_name = if !self_closing { Some(name.clone()) } else { None };
                    self.insert_element_owned(name, Namespace::Html, attrs, true);
                    if let Some(rn) = raw_name {
                        self.pending_tokenizer_state = Some(TokenizerState::RawText(rn));
                    } else {
                        let _ = self.pop_open();
                    }
                }
                "template" => {
                    self.insert_element_owned(name, Namespace::Html, attrs, true);
                    self.active_formatting.push(FormattingEntry::Marker);
                    self.template_modes.push(InsertionMode::InTemplate);
                    self.mode = InsertionMode::InTemplate;
                }
                "head" => {}
                _ => {
                    self.pop_until_tag_id(TagId::Head);
                    self.mode = InsertionMode::AfterHead;
                    self.process_in_mode(
                        self.mode,
                        Html5Token::StartTag { name, attrs, self_closing },
                    );
                }
            },
            Html5Token::EndTag { name } => match name.as_str() {
                "head" => {
                    self.pop_until_tag_id(TagId::Head);
                    self.mode = InsertionMode::AfterHead;
                }
                "title" | "style" | "script" => {
                    let target = TagId::from_str(&name);
                    if self.current_meta().map(|m| m.ns == Namespace::Html && m.tag == target).unwrap_or(false) {
                        let _ = self.pop_open();
                    }
                }
                "template" => {
                    if self.html_tag_counts[TagId::Template as usize] > 0 {
                        self.generate_implied_end_tags_id(None);
                        self.pop_until_tag_id(TagId::Template);
                        self.clear_active_formatting_to_marker();
                        self.template_modes.pop();
                        self.reset_insertion_mode();
                    }
                }
                "body" | "html" | "br" => {
                    self.pop_until_tag_id(TagId::Head);
                    self.mode = InsertionMode::AfterHead;
                    self.process_in_mode(self.mode, Html5Token::EndTag { name });
                }
                _ => {}
            },
            Html5Token::Text(t) => {
                // Non-whitespace text inside head ends head and opens body.
                let in_raw = self
                    .current_meta()
                    .map(|m| matches!(m.tag, TagId::Title | TagId::Style | TagId::Script))
                    .unwrap_or(false);
                if in_raw {
                    self.insert_text_owned(t);
                } else {
                    self.pop_until_tag_id(TagId::Head);
                    self.mode = InsertionMode::AfterHead;
                    self.process_in_mode(self.mode, Html5Token::Text(t));
                }
            }
            Html5Token::Eof => {
                self.pop_until_tag_id(TagId::Head);
                self.mode = InsertionMode::AfterHead;
            }
        }
    }

    fn mode_after_head(&mut self, token: Html5Token) {
        match token {
            Html5Token::Text(t) if is_ascii_whitespace_only(&t) => {
                self.insert_text_owned(t);
            }
            Html5Token::Comment(c) => self.insert_comment(c, None),
            Html5Token::Doctype { .. } => {}
            Html5Token::StartTag { name, attrs, .. } if name == "body" => {
                self.insert_element_owned(name, Namespace::Html, attrs, true);
                self.mode = InsertionMode::InBody;
            }
            Html5Token::StartTag { name, attrs, self_closing } if matches!(
                name.as_str(),
                "base" | "link" | "meta" | "script" | "style" | "template" | "title"
            ) =>
            {
                if let Some(head_id) = self.head_element {
                    self.push_open_node(head_id);
                    self.mode_in_head(Html5Token::StartTag { name, attrs, self_closing });
                    self.remove_all_open_id(head_id);
                }
            }
            Html5Token::EndTag { name } if name == "template" => {
                self.mode_in_head(Html5Token::EndTag { name });
            }
            Html5Token::Eof => {
                self.insert_element("body", Namespace::Html, Vec::new(), true);
                self.mode = InsertionMode::InBody;
            }
            other => {
                self.insert_element("body", Namespace::Html, Vec::new(), true);
                self.mode = InsertionMode::InBody;
                self.process_in_mode(self.mode, other);
            }
        }
    }

    fn mode_in_body(&mut self, token: Html5Token) {
        match token {
            Html5Token::Text(t) => {
                self.reconstruct_active_formatting();
                self.insert_text_owned(t);
            }
            Html5Token::Comment(c) => self.insert_comment(c, None),
            Html5Token::Doctype { .. } => {}
            Html5Token::StartTag { name, mut attrs, self_closing } => {
                match name.as_str() {
                    "html" | "head" | "body" => {}
                    "base" | "link" | "meta" | "title" | "style" | "script" | "template" => {
                        self.mode_in_head(Html5Token::StartTag { name, attrs, self_closing });
                    }
                    "textarea" => {
                        self.insert_element_owned(name, Namespace::Html, attrs, true);
                        if !self_closing {
                            self.pending_tokenizer_state =
                                Some(TokenizerState::RcData("textarea".to_string()));
                        } else {
                            let _ = self.pop_open();
                        }
                    }
                    "svg" => {
                        self.reconstruct_active_formatting();
                        adjust_foreign_attrs(Namespace::Svg, &mut attrs);
                        self.insert_element_owned(name, Namespace::Svg, attrs, !self_closing);
                    }
                    "math" => {
                        self.reconstruct_active_formatting();
                        adjust_foreign_attrs(Namespace::MathMl, &mut attrs);
                        self.insert_element_owned(name, Namespace::MathMl, attrs, !self_closing);
                    }
                    "table" => {
                        if !self.doc.quirks_mode {
                            self.close_p_if_in_button_scope();
                        }
                        self.insert_element_owned(name, Namespace::Html, attrs, true);
                        self.mode = InsertionMode::InTable;
                    }
                    "li" => {
                        if self.html_tag_counts[TagId::Li as usize] > 0 {
                            let mut idx = self.open_meta.len();
                            while idx > 0 {
                                idx -= 1;
                                let m = self.open_meta[idx];
                                if m.tag == TagId::Li {
                                    self.generate_implied_end_tags_id(Some(TagId::Li));
                                    self.pop_until_tag_id(TagId::Li);
                                    break;
                                }
                                if (m.flags & FLAG_SPECIAL) != 0
                                    && !matches!(m.tag, TagId::Address | TagId::Div | TagId::P)
                                {
                                    break;
                                }
                            }
                        }
                        self.close_p_if_in_button_scope();
                        self.insert_element_owned(name, Namespace::Html, attrs, true);
                    }
                    "dd" | "dt" => {
                        if self.html_tag_counts[TagId::Dd as usize] > 0
                            || self.html_tag_counts[TagId::Dt as usize] > 0
                        {
                            let mut idx = self.open_meta.len();
                            while idx > 0 {
                                idx -= 1;
                                let m = self.open_meta[idx];
                                if matches!(m.tag, TagId::Dd | TagId::Dt) {
                                    self.generate_implied_end_tags_id(Some(m.tag));
                                    self.pop_until_tag_id(m.tag);
                                    break;
                                }
                                if (m.flags & FLAG_SPECIAL) != 0
                                    && !matches!(m.tag, TagId::Address | TagId::Div | TagId::P)
                                {
                                    break;
                                }
                            }
                        }
                        self.close_p_if_in_button_scope();
                        self.insert_element_owned(name, Namespace::Html, attrs, true);
                    }
                    t if is_void_element(t) => {
                        if t == "hr" {
                            self.close_p_if_in_button_scope();
                        }
                        self.reconstruct_active_formatting();
                        self.insert_element_owned(name, Namespace::Html, attrs, false);
                    }
                    t if is_formatting_tag(t) => {
                        if t == "a" {
                            let existing_a = self.active_formatting.iter().rev().find_map(|e| {
                                match e {
                                    FormattingEntry::Marker => None,
                                    FormattingEntry::Element { tag, .. } if tag == "a" => {
                                        Some(true)
                                    }
                                    _ => None,
                                }
                            });
                            if existing_a.is_some() {
                                self.run_adoption_agency("a");
                            }
                        }
                        self.reconstruct_active_formatting();
                        let tag_copy = name.clone();
                        let id = self.insert_element_owned(name, Namespace::Html, attrs.clone(), true);
                        self.push_active_formatting(id, &tag_copy, attrs);
                    }
                    t if is_p_closing_tag(t) => {
                        self.close_p_if_in_button_scope();
                        if matches!(t, "h1" | "h2" | "h3" | "h4" | "h5" | "h6") {
                            if self
                                .current_meta()
                                .map(|m| {
                                    matches!(
                                        m.tag,
                                        TagId::H1
                                            | TagId::H2
                                            | TagId::H3
                                            | TagId::H4
                                            | TagId::H5
                                            | TagId::H6
                                    )
                                })
                                .unwrap_or(false)
                            {
                                let _ = self.pop_open();
                            }
                        }
                        self.insert_element_owned(name, Namespace::Html, attrs, !self_closing);
                    }
                    _ => {
                        self.reconstruct_active_formatting();
                        self.insert_element_owned(name, Namespace::Html, attrs, !self_closing);
                    }
                }
            }
            Html5Token::EndTag { name } => match name.as_str() {
                "body" => {
                    if self.has_in_default_scope_id(TagId::Body) {
                        self.mode = InsertionMode::AfterBody;
                    }
                }
                "html" => {
                    if self.has_in_default_scope_id(TagId::Body) {
                        self.mode = InsertionMode::AfterBody;
                        self.process_in_mode(self.mode, Html5Token::EndTag { name });
                    }
                }
                "template" => {
                    self.mode_in_head(Html5Token::EndTag { name });
                }
                "p" => {
                    if !self.has_in_button_scope_id(TagId::P) {
                        self.insert_element("p", Namespace::Html, Vec::new(), true);
                    }
                    self.close_p_if_in_button_scope();
                }
                "li" => {
                    if self.has_in_list_item_scope_id(TagId::Li) {
                        self.generate_implied_end_tags_id(Some(TagId::Li));
                        self.pop_until_tag_id(TagId::Li);
                    }
                }
                "dd" => {
                    if self.has_in_default_scope_id(TagId::Dd) {
                        self.generate_implied_end_tags_id(Some(TagId::Dd));
                        self.pop_until_tag_id(TagId::Dd);
                    }
                }
                "dt" => {
                    if self.has_in_default_scope_id(TagId::Dt) {
                        self.generate_implied_end_tags_id(Some(TagId::Dt));
                        self.pop_until_tag_id(TagId::Dt);
                    }
                }
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                    if self.has_any_heading_in_default_scope() {
                        self.generate_implied_end_tags_id(None);
                        self.pop_until_heading();
                    }
                }
                t if is_formatting_tag(t) => {
                    self.run_adoption_agency(t);
                }
                t if is_p_closing_tag(t) => {
                    if self.has_in_default_scope(t) {
                        self.generate_implied_end_tags_id(None);
                        self.pop_until_tag(t);
                    }
                }
                "br" => {
                    self.reconstruct_active_formatting();
                    self.insert_element("br", Namespace::Html, Vec::new(), false);
                }
                _ => self.any_other_end_tag(&name),
            },
            Html5Token::Eof => {}
        }
    }

    fn mode_in_table(&mut self, token: Html5Token) {
        match token {
            Html5Token::Text(t) if is_ascii_whitespace_only(&t) => {
                self.insert_text_owned(t);
            }
            Html5Token::Comment(c) => self.insert_comment(c, None),
            Html5Token::Doctype { .. } => {}
            Html5Token::StartTag { name, attrs, self_closing } => match name.as_str() {
                "tbody" | "tfoot" | "thead" => {
                    self.clear_stack_back_to_table();
                    self.insert_element_owned(name, Namespace::Html, attrs, true);
                    self.mode = InsertionMode::InTableBody;
                }
                "td" | "th" | "tr" => {
                    self.clear_stack_back_to_table();
                    self.insert_element("tbody", Namespace::Html, Vec::new(), true);
                    self.mode = InsertionMode::InTableBody;
                    self.process_in_mode(
                        self.mode,
                        Html5Token::StartTag { name, attrs, self_closing },
                    );
                }
                "table" => {
                    if self.has_in_table_scope_id(TagId::Table) {
                        self.pop_until_tag_id(TagId::Table);
                        self.reset_insertion_mode();
                        self.process_in_mode(
                            self.mode,
                            Html5Token::StartTag { name, attrs, self_closing },
                        );
                    }
                }
                "style" | "script" | "template" => {
                    self.mode_in_head(Html5Token::StartTag { name, attrs, self_closing });
                }
                _ => {
                    // Foster parenting for stray content inside <table>.
                    self.foster_parenting = true;
                    self.mode_in_body(Html5Token::StartTag { name, attrs, self_closing });
                    self.foster_parenting = false;
                }
            },
            Html5Token::EndTag { name } => match name.as_str() {
                "table" => {
                    if self.has_in_table_scope_id(TagId::Table) {
                        self.pop_until_tag_id(TagId::Table);
                        self.reset_insertion_mode();
                    }
                }
                "template" => {
                    self.mode_in_head(Html5Token::EndTag { name });
                }
                "body" | "caption" | "col" | "colgroup" | "html" | "tbody" | "td" | "tfoot"
                | "th" | "thead" | "tr" => {}
                _ => {
                    self.foster_parenting = true;
                    self.mode_in_body(Html5Token::EndTag { name });
                    self.foster_parenting = false;
                }
            },
            Html5Token::Text(t) => {
                // Non-whitespace stray text inside <table> is foster-parented.
                self.foster_parenting = true;
                self.mode_in_body(Html5Token::Text(t));
                self.foster_parenting = false;
            }
            Html5Token::Eof => {}
        }
    }

    fn mode_in_table_body(&mut self, token: Html5Token) {
        match token {
            Html5Token::StartTag { name, attrs, self_closing } => match name.as_str() {
                "tr" => {
                    self.clear_stack_back_to_table_body();
                    self.insert_element_owned(name, Namespace::Html, attrs, true);
                    self.mode = InsertionMode::InRow;
                }
                "td" | "th" => {
                    self.clear_stack_back_to_table_body();
                    self.insert_element("tr", Namespace::Html, Vec::new(), true);
                    self.mode = InsertionMode::InRow;
                    self.process_in_mode(
                        self.mode,
                        Html5Token::StartTag { name, attrs, self_closing },
                    );
                }
                "tbody" | "tfoot" | "thead" | "table" => {
                    if self.has_in_table_scope_id(TagId::Tbody)
                        || self.has_in_table_scope_id(TagId::Thead)
                        || self.has_in_table_scope_id(TagId::Tfoot)
                    {
                        self.clear_stack_back_to_table_body();
                        let _ = self.pop_open();
                        self.mode = InsertionMode::InTable;
                        self.process_in_mode(
                            self.mode,
                            Html5Token::StartTag { name, attrs, self_closing },
                        );
                    }
                }
                _ => self.mode_in_table(Html5Token::StartTag {
                    name,
                    attrs,
                    self_closing,
                }),
            },
            Html5Token::EndTag { name } => match name.as_str() {
                "tbody" | "tfoot" | "thead" => {
                    if self.has_in_table_scope(&name) {
                        self.clear_stack_back_to_table_body();
                        let _ = self.pop_open();
                        self.mode = InsertionMode::InTable;
                    }
                }
                "table" => {
                    if self.has_in_table_scope_id(TagId::Tbody)
                        || self.has_in_table_scope_id(TagId::Thead)
                        || self.has_in_table_scope_id(TagId::Tfoot)
                    {
                        self.clear_stack_back_to_table_body();
                        let _ = self.pop_open();
                        self.mode = InsertionMode::InTable;
                        self.process_in_mode(self.mode, Html5Token::EndTag { name });
                    }
                }
                _ => self.mode_in_table(Html5Token::EndTag { name }),
            },
            other => self.mode_in_table(other),
        }
    }

    fn mode_in_row(&mut self, token: Html5Token) {
        match token {
            Html5Token::StartTag { name, attrs, self_closing } => match name.as_str() {
                "td" | "th" => {
                    self.clear_stack_back_to_row();
                    self.insert_element_owned(name, Namespace::Html, attrs, true);
                    self.mode = InsertionMode::InCell;
                    self.active_formatting.push(FormattingEntry::Marker);
                }
                "tr" | "tbody" | "tfoot" | "thead" | "table" => {
                    if self.has_in_table_scope_id(TagId::Tr) {
                        self.clear_stack_back_to_row();
                        let _ = self.pop_open();
                        self.mode = InsertionMode::InTableBody;
                        self.process_in_mode(
                            self.mode,
                            Html5Token::StartTag { name, attrs, self_closing },
                        );
                    }
                }
                _ => self.mode_in_table(Html5Token::StartTag {
                    name,
                    attrs,
                    self_closing,
                }),
            },
            Html5Token::EndTag { name } => match name.as_str() {
                "tr" => {
                    if self.has_in_table_scope_id(TagId::Tr) {
                        self.clear_stack_back_to_row();
                        let _ = self.pop_open();
                        self.mode = InsertionMode::InTableBody;
                    }
                }
                "table" | "tbody" | "tfoot" | "thead" => {
                    if self.has_in_table_scope_id(TagId::Tr) {
                        self.clear_stack_back_to_row();
                        let _ = self.pop_open();
                        self.mode = InsertionMode::InTableBody;
                        self.process_in_mode(self.mode, Html5Token::EndTag { name });
                    }
                }
                _ => self.mode_in_table(Html5Token::EndTag { name }),
            },
            other => self.mode_in_table(other),
        }
    }

    fn mode_in_cell(&mut self, token: Html5Token) {
        match token {
            Html5Token::StartTag { name, attrs, self_closing } if matches!(
                name.as_str(),
                "td" | "th" | "tr" | "tbody" | "tfoot" | "thead" | "table"
            ) =>
            {
                self.close_cell();
                self.process_in_mode(
                    self.mode,
                    Html5Token::StartTag { name, attrs, self_closing },
                );
            }
            Html5Token::EndTag { ref name } if name == "td" || name == "th" => {
                let tid = if name == "td" { TagId::Td } else { TagId::Th };
                if self.has_in_table_scope_id(tid) {
                    self.generate_implied_end_tags_id(None);
                    self.pop_until_tag_id(tid);
                    self.clear_active_formatting_to_marker();
                    self.mode = InsertionMode::InRow;
                }
            }
            Html5Token::EndTag { name }
                if matches!(name.as_str(), "table" | "tbody" | "tfoot" | "thead" | "tr") =>
            {
                if self.has_in_table_scope(&name) {
                    self.close_cell();
                    self.process_in_mode(self.mode, Html5Token::EndTag { name });
                }
            }
            other => self.mode_in_body(other),
        }
    }

    fn close_cell(&mut self) {
        self.generate_implied_end_tags_id(None);
        self.pop_until_cell();
        self.clear_active_formatting_to_marker();
        self.mode = InsertionMode::InRow;
    }

    fn mode_in_template(&mut self, token: Html5Token) {
        match token {
            Html5Token::Text(_) | Html5Token::Comment(_) | Html5Token::Doctype { .. } => {
                self.mode_in_body(token);
            }
            Html5Token::StartTag { name, attrs, self_closing } => {
                let next_mode = match name.as_str() {
                    "base" | "link" | "meta" | "script" | "style" | "template" | "title" => {
                        self.mode_in_head(Html5Token::StartTag { name, attrs, self_closing });
                        return;
                    }
                    "tbody" | "tfoot" | "thead" => InsertionMode::InTable,
                    "tr" => InsertionMode::InTableBody,
                    "td" | "th" => InsertionMode::InRow,
                    _ => InsertionMode::InBody,
                };
                self.template_modes.pop();
                self.template_modes.push(next_mode);
                self.mode = next_mode;
                self.process_in_mode(
                    self.mode,
                    Html5Token::StartTag { name, attrs, self_closing },
                );
            }
            Html5Token::EndTag { name } if name == "template" => {
                self.mode_in_head(Html5Token::EndTag { name });
            }
            Html5Token::EndTag { .. } => {}
            Html5Token::Eof => {
                if self.html_tag_counts[TagId::Template as usize] > 0 {
                    self.pop_until_tag_id(TagId::Template);
                    self.clear_active_formatting_to_marker();
                    self.template_modes.pop();
                    self.reset_insertion_mode();
                }
            }
        }
    }

    fn mode_after_body(&mut self, token: Html5Token) {
        match token {
            Html5Token::Text(ref t) if is_ascii_whitespace_only(t) => {
                self.mode_in_body(token);
            }
            Html5Token::Comment(c) => {
                let target = self.open_elements.first().copied().or(Some(self.doc.root));
                self.insert_comment(c, target);
            }
            Html5Token::Doctype { .. } | Html5Token::Eof => {}
            Html5Token::EndTag { ref name } if name == "html" => {}
            other => {
                self.mode = InsertionMode::InBody;
                self.process_in_mode(self.mode, other);
            }
        }
    }
}

// ===========================================================================
// 6. Speculative Preload Scanner
// ===========================================================================

/// Category of subresource discovered by [`PreloadScanner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreloadKind {
    Script,
    Stylesheet,
    Preload,
    ModulePreload,
    Image,
}

/// Execution / loading scheduling hint for `<script>` resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScriptLoadKind {
    Classic,
    Async,
    Defer,
    Module,
}

/// A single subresource discovered during speculative HTML scanning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreloadResource {
    pub kind: PreloadKind,
    /// Raw URL as written in the HTML attribute.
    pub raw_url: String,
    /// URL resolved against the active `<base href>`, if any.
    pub resolved_url: String,
    /// For `<script>` elements, indicates classic/async/defer/module loading.
    pub script_kind: Option<ScriptLoadKind>,
    /// For `<link rel="preload" as="...">`, the `as` destination attribute.
    pub as_attr: Option<String>,
}

/// Result of running [`PreloadScanner::scan`] over a raw HTML document.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreloadScanResult {
    pub base_href: Option<String>,
    pub resources: Vec<PreloadResource>,
}

/// Fast single-pass speculative preload scanner for discovering subresources
/// before parser-blocking `<script>` execution stalls the main tree builder.
pub struct PreloadScanner;

impl PreloadScanner {
    /// Scans `html` in a single zero-allocation byte-slice pass and returns
    /// discovered subresources plus any `<base href>` encountered.
    ///
    /// - Respects `<base href>` (first occurrence wins per WHATWG HTML5).
    /// - Skips `<template>` subtrees because template contents are inert.
    /// - Skips `<img loading="lazy">` so lazy images are not eagerly preloaded.
    pub fn scan(html: &str) -> PreloadScanResult {
        let bytes = html.as_bytes();
        let len = bytes.len();
        let mut pos = 0usize;
        let mut result = PreloadScanResult::default();
        let mut template_depth = 0usize;
        let mut raw_end_tag: Option<&'static [u8]> = None;

        while pos < len {
            if let Some(end_tag) = raw_end_tag {
                let Some(rel) = bytes[pos..].iter().position(|&b| b == b'<') else {
                    break;
                };
                pos += rel;
                if pos + 1 < len
                    && bytes[pos + 1] == b'/'
                    && matches_end_tag_bytes(bytes, pos + 2, end_tag)
                {
                    raw_end_tag = None;
                    pos = skip_to_gt_after(bytes, pos + 2);
                } else {
                    pos += 1;
                }
                continue;
            }

            let Some(rel) = bytes[pos..].iter().position(|&b| b == b'<') else {
                break;
            };
            pos += rel;
            if pos + 1 >= len {
                break;
            }
            let b1 = bytes[pos + 1];
            if b1 == b'!' {
                if pos + 4 <= len && &bytes[pos + 2..pos + 4] == b"--" {
                    pos += 4;
                    if let Some(crel) = html[pos..].find("-->") {
                        pos += crel + 3;
                    } else {
                        break;
                    }
                } else if pos + 9 <= len && bytes[pos..pos + 9].eq_ignore_ascii_case(b"<!doctype") {
                    pos = skip_doctype_bytes(bytes, pos + 9);
                } else {
                    pos = skip_to_gt_after(bytes, pos + 2);
                }
                continue;
            }
            if b1 == b'?' {
                pos = skip_to_gt_after(bytes, pos + 2);
                continue;
            }
            if b1 == b'/' {
                if pos + 2 < len && bytes[pos + 2].is_ascii_alphabetic() {
                    let name_start = pos + 2;
                    let mut name_end = name_start;
                    while name_end < len
                        && !bytes[name_end].is_ascii_whitespace()
                        && bytes[name_end] != b'>'
                        && bytes[name_end] != b'/'
                    {
                        name_end += 1;
                    }
                    if template_depth > 0
                        && bytes[name_start..name_end].eq_ignore_ascii_case(b"template")
                    {
                        template_depth -= 1;
                    }
                    pos = skip_to_gt_after(bytes, name_end);
                } else {
                    pos = skip_to_gt_after(bytes, pos + 2);
                }
                continue;
            }
            if !b1.is_ascii_alphabetic() {
                pos += 1;
                continue;
            }

            // Start tag
            let name_start = pos + 1;
            let mut name_end = name_start;
            while name_end < len
                && !bytes[name_end].is_ascii_whitespace()
                && bytes[name_end] != b'>'
                && bytes[name_end] != b'/'
            {
                name_end += 1;
            }
            let tag_bytes = &bytes[name_start..name_end];
            pos = name_end;

            let tag_kind = classify_preload_tag(tag_bytes);
            if matches!(tag_kind, PreloadTag::Ignore) {
                pos = skip_tag_attrs(bytes, pos).0;
                continue;
            }

            if matches!(
                tag_kind,
                PreloadTag::Template | PreloadTag::Style | PreloadTag::Title | PreloadTag::Textarea
            ) {
                let (next_pos, self_closing) = skip_tag_attrs(bytes, pos);
                pos = next_pos;
                if !self_closing {
                    match tag_kind {
                        PreloadTag::Template => template_depth += 1,
                        PreloadTag::Style => raw_end_tag = Some(b"style"),
                        PreloadTag::Title => raw_end_tag = Some(b"title"),
                        PreloadTag::Textarea => raw_end_tag = Some(b"textarea"),
                        _ => {}
                    }
                }
                continue;
            }

            // If inside an inert `<template>`, still track rawtext `<script>` closing.
            if template_depth > 0 {
                let (next_pos, self_closing) = skip_tag_attrs(bytes, pos);
                pos = next_pos;
                if matches!(tag_kind, PreloadTag::Script) && !self_closing {
                    raw_end_tag = Some(b"script");
                }
                continue;
            }

            // Capture only the handful of attributes relevant to Base/Script/Link/Img.
            let (next_pos, self_closing, attrs) = scan_preload_attrs(html, bytes, pos);
            pos = next_pos;

            match tag_kind {
                PreloadTag::Base => {
                    if result.base_href.is_none() {
                        if let Some(raw_href) = attrs.href {
                            let decoded = decode_entities_cow(raw_href);
                            let trimmed = decoded.trim();
                            if !trimmed.is_empty() {
                                result.base_href = Some(trimmed.to_string());
                            }
                        }
                    }
                }
                PreloadTag::Script => {
                    if !self_closing {
                        raw_end_tag = Some(b"script");
                    }
                    if let Some(raw_src) = attrs.src {
                        let decoded = decode_entities_cow(raw_src);
                        let trimmed = decoded.trim();
                        if !trimmed.is_empty() {
                            let is_module = attrs
                                .type_attr
                                .map(|s| decode_entities_cow(s).trim().eq_ignore_ascii_case("module"))
                                .unwrap_or(false);
                            let script_kind = if is_module {
                                ScriptLoadKind::Module
                            } else if attrs.has_async {
                                ScriptLoadKind::Async
                            } else if attrs.has_defer {
                                ScriptLoadKind::Defer
                            } else {
                                ScriptLoadKind::Classic
                            };
                            let resolved =
                                resolve_with_base(result.base_href.as_deref(), trimmed);
                            result.resources.push(PreloadResource {
                                kind: PreloadKind::Script,
                                raw_url: trimmed.to_string(),
                                resolved_url: resolved,
                                script_kind: Some(script_kind),
                                as_attr: None,
                            });
                        }
                    }
                }
                PreloadTag::Link => {
                    let Some(raw_href) = attrs.href else {
                        continue;
                    };
                    let Some(raw_rel) = attrs.rel else {
                        continue;
                    };
                    let rel_decoded = decode_entities_cow(raw_rel);
                    let mut has_stylesheet = false;
                    let mut has_modulepreload = false;
                    let mut has_preload = false;
                    for tok in rel_decoded.split_ascii_whitespace() {
                        if tok.eq_ignore_ascii_case("stylesheet") {
                            has_stylesheet = true;
                            break;
                        } else if tok.eq_ignore_ascii_case("modulepreload") {
                            has_modulepreload = true;
                        } else if tok.eq_ignore_ascii_case("preload") {
                            has_preload = true;
                        }
                    }
                    let kind = if has_stylesheet {
                        Some(PreloadKind::Stylesheet)
                    } else if has_modulepreload {
                        Some(PreloadKind::ModulePreload)
                    } else if has_preload {
                        Some(PreloadKind::Preload)
                    } else {
                        None
                    };
                    if let Some(kind) = kind {
                        let href_decoded = decode_entities_cow(raw_href);
                        let href = href_decoded.trim();
                        if href.is_empty() {
                            continue;
                        }
                        let as_attr = attrs.as_attr.and_then(|s| {
                            let d = decode_entities_cow(s);
                            let t = d.trim();
                            if t.is_empty() {
                                None
                            } else {
                                Some(ascii_lower_string(t))
                            }
                        });
                        let resolved = resolve_with_base(result.base_href.as_deref(), href);
                        result.resources.push(PreloadResource {
                            kind,
                            raw_url: href.to_string(),
                            resolved_url: resolved,
                            script_kind: None,
                            as_attr,
                        });
                    }
                }
                PreloadTag::Img => {
                    let is_lazy = attrs
                        .loading
                        .map(|s| decode_entities_cow(s).trim().eq_ignore_ascii_case("lazy"))
                        .unwrap_or(false);
                    if is_lazy {
                        continue;
                    }
                    if let Some(raw_src) = attrs.src {
                        let decoded = decode_entities_cow(raw_src);
                        let trimmed = decoded.trim();
                        if !trimmed.is_empty() {
                            let resolved =
                                resolve_with_base(result.base_href.as_deref(), trimmed);
                            result.resources.push(PreloadResource {
                                kind: PreloadKind::Image,
                                raw_url: trimmed.to_string(),
                                resolved_url: resolved,
                                script_kind: None,
                                as_attr: None,
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        result
    }
}

#[derive(Clone, Copy)]
enum PreloadTag {
    Ignore,
    Base,
    Script,
    Link,
    Img,
    Template,
    Style,
    Title,
    Textarea,
}

#[inline]
fn classify_preload_tag(tag: &[u8]) -> PreloadTag {
    match tag.len() {
        3 if tag.eq_ignore_ascii_case(b"img") => PreloadTag::Img,
        4 => {
            if tag.eq_ignore_ascii_case(b"link") {
                PreloadTag::Link
            } else if tag.eq_ignore_ascii_case(b"base") {
                PreloadTag::Base
            } else {
                PreloadTag::Ignore
            }
        }
        5 => {
            if tag.eq_ignore_ascii_case(b"style") {
                PreloadTag::Style
            } else if tag.eq_ignore_ascii_case(b"title") {
                PreloadTag::Title
            } else {
                PreloadTag::Ignore
            }
        }
        6 if tag.eq_ignore_ascii_case(b"script") => PreloadTag::Script,
        8 => {
            if tag.eq_ignore_ascii_case(b"template") {
                PreloadTag::Template
            } else if tag.eq_ignore_ascii_case(b"textarea") {
                PreloadTag::Textarea
            } else {
                PreloadTag::Ignore
            }
        }
        _ => PreloadTag::Ignore,
    }
}

#[derive(Default)]
struct PreloadAttrs<'a> {
    href: Option<&'a str>,
    src: Option<&'a str>,
    rel: Option<&'a str>,
    as_attr: Option<&'a str>,
    type_attr: Option<&'a str>,
    loading: Option<&'a str>,
    has_async: bool,
    has_defer: bool,
}

#[inline]
fn skip_to_gt_after(bytes: &[u8], start: usize) -> usize {
    match bytes[start..].iter().position(|&b| b == b'>') {
        Some(rel) => start + rel + 1,
        None => bytes.len(),
    }
}

fn skip_doctype_bytes(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    while pos < len && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    while pos < len && !bytes[pos].is_ascii_whitespace() && bytes[pos] != b'>' {
        pos += 1;
    }
    while pos < len {
        let b = bytes[pos];
        if b == b'>' {
            return pos + 1;
        }
        if b == b'"' || b == b'\'' {
            pos += 1;
            let rel = bytes[pos..]
                .iter()
                .position(|&x| x == b)
                .unwrap_or(len - pos);
            pos = (pos + rel + 1).min(len);
        } else {
            pos += 1;
        }
    }
    len
}

fn skip_tag_attrs(bytes: &[u8], mut pos: usize) -> (usize, bool) {
    let len = bytes.len();
    let mut self_closing = false;
    loop {
        while pos < len && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let b = bytes[pos];
        if b == b'>' {
            pos += 1;
            break;
        }
        if b == b'/' {
            pos += 1;
            if pos < len && bytes[pos] == b'>' {
                self_closing = true;
                pos += 1;
                break;
            }
            continue;
        }
        while pos < len
            && !bytes[pos].is_ascii_whitespace()
            && bytes[pos] != b'='
            && bytes[pos] != b'>'
            && bytes[pos] != b'/'
        {
            pos += 1;
        }
        while pos < len && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < len && bytes[pos] == b'=' {
            pos += 1;
            while pos < len && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < len && (bytes[pos] == b'"' || bytes[pos] == b'\'') {
                let quote = bytes[pos];
                pos += 1;
                let rel = bytes[pos..]
                    .iter()
                    .position(|&x| x == quote)
                    .unwrap_or(len - pos);
                pos = (pos + rel + 1).min(len);
            } else {
                while pos < len && !bytes[pos].is_ascii_whitespace() && bytes[pos] != b'>' {
                    pos += 1;
                }
            }
        }
    }
    (pos, self_closing)
}

fn scan_preload_attrs<'a>(html: &'a str, bytes: &'a [u8], mut pos: usize) -> (usize, bool, PreloadAttrs<'a>) {
    let len = bytes.len();
    let mut self_closing = false;
    let mut out = PreloadAttrs::default();

    loop {
        while pos < len && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let b = bytes[pos];
        if b == b'>' {
            pos += 1;
            break;
        }
        if b == b'/' {
            pos += 1;
            if pos < len && bytes[pos] == b'>' {
                self_closing = true;
                pos += 1;
                break;
            }
            continue;
        }
        let attr_start = pos;
        while pos < len
            && !bytes[pos].is_ascii_whitespace()
            && bytes[pos] != b'='
            && bytes[pos] != b'>'
            && bytes[pos] != b'/'
        {
            pos += 1;
        }
        let attr_name = &bytes[attr_start..pos];
        while pos < len && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let val = if pos < len && bytes[pos] == b'=' {
            pos += 1;
            while pos < len && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < len && (bytes[pos] == b'"' || bytes[pos] == b'\'') {
                let quote = bytes[pos];
                pos += 1;
                let vs = pos;
                let rel = bytes[vs..]
                    .iter()
                    .position(|&x| x == quote)
                    .unwrap_or(len - vs);
                let ve = vs + rel;
                pos = if ve < len { ve + 1 } else { len };
                &html[vs..ve]
            } else {
                let vs = pos;
                while pos < len && !bytes[pos].is_ascii_whitespace() && bytes[pos] != b'>' {
                    pos += 1;
                }
                &html[vs..pos]
            }
        } else {
            ""
        };

        // First attribute of a given name wins per HTML5 spec.
        match attr_name.len() {
            2 if attr_name.eq_ignore_ascii_case(b"as") => {
                if out.as_attr.is_none() {
                    out.as_attr = Some(val);
                }
            }
            3 => {
                if attr_name.eq_ignore_ascii_case(b"src") {
                    if out.src.is_none() {
                        out.src = Some(val);
                    }
                } else if attr_name.eq_ignore_ascii_case(b"rel") {
                    if out.rel.is_none() {
                        out.rel = Some(val);
                    }
                }
            }
            4 => {
                if attr_name.eq_ignore_ascii_case(b"href") {
                    if out.href.is_none() {
                        out.href = Some(val);
                    }
                } else if attr_name.eq_ignore_ascii_case(b"type") {
                    if out.type_attr.is_none() {
                        out.type_attr = Some(val);
                    }
                }
            }
            5 => {
                if attr_name.eq_ignore_ascii_case(b"async") {
                    out.has_async = true;
                } else if attr_name.eq_ignore_ascii_case(b"defer") {
                    out.has_defer = true;
                }
            }
            7 if attr_name.eq_ignore_ascii_case(b"loading") => {
                if out.loading.is_none() {
                    out.loading = Some(val);
                }
            }
            _ => {}
        }
    }
    (pos, self_closing, out)
}

/// Resolves `url` against an optional `base_href` using lightweight `no_std` URL joining.
fn resolve_with_base(base_href: Option<&str>, url: &str) -> String {
    let Some(base) = base_href else {
        return url.to_string();
    };
    if url.contains("://")
        || url.starts_with("data:")
        || url.starts_with("blob:")
        || url.starts_with("javascript:")
    {
        return url.to_string();
    }
    if url.starts_with("//") {
        if let Some(scheme_end) = base.find("://") {
            let mut out = String::from(&base[..scheme_end + 1]);
            out.push_str(url);
            return out;
        }
        return url.to_string();
    }
    if url.starts_with('/') {
        if let Some(scheme_end) = base.find("://") {
            let after_scheme = scheme_end + 3;
            let origin_end = base[after_scheme..]
                .find('/')
                .map(|i| after_scheme + i)
                .unwrap_or(base.len());
            let mut out = String::from(&base[..origin_end]);
            out.push_str(url);
            return out;
        }
        return url.to_string();
    }

    // Relative path: strip filename after last '/' in base.
    let base_prefix = if base.ends_with('/') { base } else if let Some(last_slash) = base.rfind('/') {
        if let Some(scheme_end) = base.find("://") {
            if last_slash < scheme_end + 3 {
                // Base has no trailing slash after authority, e.g. "https://example.com"
                let mut out = String::from(base);
                out.push('/');
                out.push_str(url);
                return out;
            }
        }
        &base[..=last_slash]
    } else { "" };

    let mut out = String::from(base_prefix);
    out.push_str(url);
    out
}

// ===========================================================================
// 7. Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenizer_tags_attributes_comments_and_doctype() {
        let html = "<!DOCTYPE html><!-- hi --><div id=\"a\" class='b' data-x=42 disabled data-x=99><br/></div>";
        let tokens = Html5Tokenizer::tokenize_all(html);

        assert!(matches!(
            &tokens[0],
            Html5Token::Doctype { name, force_quirks: false, .. } if name == "html"
        ));
        assert_eq!(tokens[1], Html5Token::Comment(" hi ".to_string()));
        match &tokens[2] {
            Html5Token::StartTag { name, attrs, self_closing } => {
                assert_eq!(name, "div");
                assert!(!self_closing);
                assert_eq!(attrs.len(), 4);
                assert_eq!(attrs[0], Html5Attr::new("id", "a"));
                assert_eq!(attrs[1], Html5Attr::new("class", "b"));
                assert_eq!(attrs[2], Html5Attr::new("data-x", "42"));
                assert_eq!(attrs[3], Html5Attr::new("disabled", ""));
            }
            other => panic!("unexpected token: {:?}", other),
        }
        assert!(matches!(
            &tokens[3],
            Html5Token::StartTag { name, self_closing: true, .. } if name == "br"
        ));
    }

    #[test]
    fn test_character_entity_decoding_named_and_numeric() {
        let decoded = decode_entities(
            "&amp;&lt;&gt;&quot;&apos;&nbsp;&#65;&#x42;&#x1F600;&#0;",
        );
        assert_eq!(decoded, "&<>\"'\u{00A0}AB\u{1F600}\u{FFFD}");

        let doc = Html5TreeBuilder::parse("<!DOCTYPE html><p title=\"a &amp; b\">1 &lt; 2 &amp; &#x33; &gt; 2</p>");
        let p_id = doc.find_first_element("p").expect("p element");
        assert_eq!(doc.node(p_id).unwrap().attr("title"), Some("a & b"));
        assert_eq!(doc.text_content(p_id), "1 < 2 & 3 > 2");
    }

    #[test]
    fn test_rawtext_and_rcdata_elements() {
        let html = "<!DOCTYPE html><html><head><title>A &amp; B &lt;tag&gt;</title><style>a > b { content: '&amp;'; }</style></head><body><script>if (a < b && c > d) { var s = '<b>x</b>'; }</script><textarea>1 &lt; 2</textarea></body></html>";
        let doc = Html5TreeBuilder::parse(html);

        let title = doc.find_first_element("title").expect("title");
        assert_eq!(doc.text_content(title), "A & B <tag>");

        let style = doc.find_first_element("style").expect("style");
        assert_eq!(doc.text_content(style), "a > b { content: '&amp;'; }");

        let script = doc.find_first_element("script").expect("script");
        assert_eq!(
            doc.text_content(script),
            "if (a < b && c > d) { var s = '<b>x</b>'; }"
        );

        let textarea = doc.find_first_element("textarea").expect("textarea");
        assert_eq!(doc.text_content(textarea), "1 < 2");
    }

    #[test]
    fn test_adoption_agency_misnested_inline_formatting() {
        let doc = Html5TreeBuilder::parse("<!DOCTYPE html><p><b><i>hello</b> world</i></p>");
        let p_id = doc.find_first_element("p").expect("p");
        let serialized = doc.serialize(p_id);
        assert_eq!(serialized, "<p><b><i>hello</i></b><i> world</i></p>");
    }

    #[test]
    fn test_adoption_agency_with_furthest_block() {
        let doc = Html5TreeBuilder::parse("<!DOCTYPE html><b><p>one</b>two</p>");
        let body = doc.find_first_element("body").expect("body");
        let serialized = doc.serialize(body);
        assert_eq!(serialized, "<body><b></b><p><b>one</b>two</p></body>");
    }

    #[test]
    fn test_foster_parenting_in_table() {
        let doc = Html5TreeBuilder::parse(
            "<!DOCTYPE html><table><div>hi</div><tr><td>x</td></tr></table>",
        );
        let body = doc.find_first_element("body").expect("body");
        let body_children = &doc.node(body).unwrap().children;
        assert_eq!(body_children.len(), 2);
        assert_eq!(doc.node(body_children[0]).unwrap().tag_name(), Some("div"));
        assert_eq!(doc.text_content(body_children[0]), "hi");
        assert_eq!(doc.node(body_children[1]).unwrap().tag_name(), Some("table"));

        let td = doc.find_first_element("td").expect("td");
        assert_eq!(doc.text_content(td), "x");
    }

    #[test]
    fn test_template_inert_fragment_isolation() {
        let html = "<!DOCTYPE html><div>live</div><template id=\"tpl\"><span class=\"inert\">hidden</span><p>inside</p></template>";
        let doc = Html5TreeBuilder::parse(html);

        // Live document queries must NOT see elements inside `<template>`.
        assert!(doc.find_first_element("span").is_none());
        assert!(doc.find_first_element("p").is_none());

        let tpl_id = doc.find_first_element("template").expect("template");
        let tpl_node = doc.node(tpl_id).unwrap();
        assert!(tpl_node.children.is_empty());

        let frag_id = tpl_node.template_contents().expect("template_contents");
        assert_eq!(doc.node(frag_id).unwrap().kind, Html5NodeKind::DocumentFragment);
        assert_eq!(
            doc.serialize(frag_id),
            "<span class=\"inert\">hidden</span><p>inside</p>"
        );
    }

    #[test]
    fn test_foreign_svg_and_mathml_namespaces_and_fixups() {
        let html = "<!DOCTYPE html><div><svg viewBox=\"0 0 100 100\" preserveAspectRatio=\"xMidYMid\"><linearGradient gradientUnits=\"userSpaceOnUse\"/><circle cx=\"50\" cy=\"50\" r=\"40\"/></svg><math><mrow definitionURL=\"http://example.org\"><mi>x</mi></mrow></math></div>";
        let doc = Html5TreeBuilder::parse(html);

        let svg_id = doc.find_first_element("svg").expect("svg");
        let svg = doc.node(svg_id).unwrap();
        assert_eq!(svg.namespace(), Some(Namespace::Svg));
        assert_eq!(svg.attr("viewBox"), Some("0 0 100 100"));
        assert_eq!(svg.attr("preserveAspectRatio"), Some("xMidYMid"));

        let grad_id = doc.find_first_element("linearGradient").expect("linearGradient");
        let grad = doc.node(grad_id).unwrap();
        assert_eq!(grad.namespace(), Some(Namespace::Svg));
        assert_eq!(grad.attr("gradientUnits"), Some("userSpaceOnUse"));

        let math_id = doc.find_first_element("math").expect("math");
        assert_eq!(doc.node(math_id).unwrap().namespace(), Some(Namespace::MathMl));
        let mrow_id = doc.find_first_element("mrow").expect("mrow");
        assert_eq!(doc.node(mrow_id).unwrap().namespace(), Some(Namespace::MathMl));
        assert_eq!(
            doc.node(mrow_id).unwrap().attr("definitionURL"),
            Some("http://example.org")
        );
    }

    #[test]
    fn test_foreign_content_breakout_tag() {
        let html = "<!DOCTYPE html><svg><g><div id=\"escaped\">out</div></g></svg>";
        let doc = Html5TreeBuilder::parse(html);

        let div_id = doc.find_first_element("div").expect("div");
        let div = doc.node(div_id).unwrap();
        assert_eq!(div.namespace(), Some(Namespace::Html));
        let body_id = doc.find_first_element("body").expect("body");
        assert_eq!(div.parent, Some(body_id));
    }

    #[test]
    fn test_implicit_p_li_td_auto_closing() {
        let html = "<!DOCTYPE html><p>one<p>two<div>three</div><ul><li>a<li>b</ul><table><tr><td>c1<td>c2<tr><td>c3</table>";
        let doc = Html5TreeBuilder::parse(html);

        let ps = doc.find_all_elements("p");
        assert_eq!(ps.len(), 2);
        assert_eq!(doc.text_content(ps[0]), "one");
        assert_eq!(doc.text_content(ps[1]), "two");

        let lis = doc.find_all_elements("li");
        assert_eq!(lis.len(), 2);
        assert_eq!(doc.text_content(lis[0]), "a");
        assert_eq!(doc.text_content(lis[1]), "b");

        let trs = doc.find_all_elements("tr");
        assert_eq!(trs.len(), 2);
        let tds = doc.find_all_elements("td");
        assert_eq!(tds.len(), 3);
        assert_eq!(doc.text_content(tds[0]), "c1");
        assert_eq!(doc.text_content(tds[1]), "c2");
        assert_eq!(doc.text_content(tds[2]), "c3");
    }

    #[test]
    fn test_nesting_depth_cap_enforced() {
        let mut deep = String::from("<!DOCTYPE html>");
        for _ in 0..400 {
            deep.push_str("<div>");
        }
        deep.push_str("leaf");
        for _ in 0..400 {
            deep.push_str("</div>");
        }
        let doc = Html5TreeBuilder::parse(&deep);
        assert!(doc.max_tree_depth() <= MAX_DOM_DEPTH + 1);
        assert!(doc.text_content(doc.root).contains("leaf"));
    }

    #[test]
    fn test_preload_scanner_scripts_links_images_lazy_and_base_href() {
        let html = r#"<!DOCTYPE html>
        <html>
        <head>
            <base href="https://cdn.example.com/app/index.html">
            <base href="https://ignored.example.com/">
            <link rel="stylesheet" href="styles/main.css">
            <link rel="preload" href="/fonts/inter.woff2" as="font">
            <link rel="modulepreload" href="chunks/core.js">
            <script src="js/blocking.js"></script>
            <script src="js/analytics.js" async></script>
            <script src="js/deferred.js" defer></script>
            <script type="module" src="https://other.example.com/mod.mjs"></script>
        </head>
        <body>
            <img src="img/hero.png" loading="eager">
            <img src="img/default.png">
            <img src="img/below-fold.png" loading="lazy">
            <template>
                <img src="img/inert-template.png">
                <script src="js/inert.js"></script>
            </template>
        </body>
        </html>"#;

        let scan = PreloadScanner::scan(html);
        assert_eq!(
            scan.base_href.as_deref(),
            Some("https://cdn.example.com/app/index.html")
        );
        assert_eq!(scan.resources.len(), 9);

        assert_eq!(scan.resources[0].kind, PreloadKind::Stylesheet);
        assert_eq!(
            scan.resources[0].resolved_url,
            "https://cdn.example.com/app/styles/main.css"
        );

        assert_eq!(scan.resources[1].kind, PreloadKind::Preload);
        assert_eq!(scan.resources[1].as_attr.as_deref(), Some("font"));
        assert_eq!(
            scan.resources[1].resolved_url,
            "https://cdn.example.com/fonts/inter.woff2"
        );

        assert_eq!(scan.resources[2].kind, PreloadKind::ModulePreload);
        assert_eq!(
            scan.resources[2].resolved_url,
            "https://cdn.example.com/app/chunks/core.js"
        );

        assert_eq!(scan.resources[3].kind, PreloadKind::Script);
        assert_eq!(scan.resources[3].script_kind, Some(ScriptLoadKind::Classic));
        assert_eq!(
            scan.resources[3].resolved_url,
            "https://cdn.example.com/app/js/blocking.js"
        );

        assert_eq!(scan.resources[4].script_kind, Some(ScriptLoadKind::Async));
        assert_eq!(scan.resources[5].script_kind, Some(ScriptLoadKind::Defer));
        assert_eq!(scan.resources[6].script_kind, Some(ScriptLoadKind::Module));
        assert_eq!(
            scan.resources[6].resolved_url,
            "https://other.example.com/mod.mjs"
        );

        // Eager + default images included; lazy + template images excluded.
        assert_eq!(scan.resources[7].kind, PreloadKind::Image);
        assert_eq!(
            scan.resources[7].resolved_url,
            "https://cdn.example.com/app/img/hero.png"
        );
        assert_eq!(scan.resources[8].kind, PreloadKind::Image);
        assert_eq!(
            scan.resources[8].resolved_url,
            "https://cdn.example.com/app/img/default.png"
        );
    }

    #[test]
    fn test_quirks_mode_without_doctype() {
        let quirks_doc = Html5TreeBuilder::parse("<p>no doctype</p>");
        assert!(quirks_doc.quirks_mode);

        let std_doc = Html5TreeBuilder::parse("<!DOCTYPE html><p>standards</p>");
        assert!(!std_doc.quirks_mode);
    }

    #[test]
    fn test_non_ascii_after_markup_declaration_does_not_panic() {
        // Found by fuzz_html5_flex_stacking_css4: byte-slicing `<!doctype`, `public`
        // and `system` cut through a multi-byte character.
        let _ = Html5TreeBuilder::parse("<!do\u{20ac}type html><p>x</p>");
        let _ = Html5TreeBuilder::parse("<!DOCTYPE html pub\u{e9}ic \"x\"><p>x</p>");
        let _ = Html5TreeBuilder::parse("<!DOCTYPE html sy\u{df}tem \"x\"><p>x</p>");
        let doc = Html5TreeBuilder::parse("<!DOCTYPE html><p>standards</p>");
        assert!(!doc.quirks_mode);
    }
}
