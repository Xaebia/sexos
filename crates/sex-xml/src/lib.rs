// SPDX-License-Identifier: GPL-3.0-only
//! A small, forgiving XML reader for the documents SexOS readers meet: EPUB packages
//! and chapters (XHTML), FictionBook, RSS, Atom and OPML. It builds a tree of
//! [`Node`]s, decodes entities (the XML five, numeric ones and the common HTML names),
//! keeps CDATA verbatim, skips comments, processing instructions and the doctype, and
//! never fails: a stray end tag is dropped, an unclosed element is closed at the end,
//! and HTML's void elements (`br`, `img`, ...) need no `/`.
//!
//! Names are kept as written (`dc:title`); [`Node::is`] and [`Node::attr`] match a
//! local name too, so callers need not care which prefix a file chose.
//!
//! [`html`] turns XHTML or tag soup into paragraphs and headings of plain text.
#![no_std]

extern crate alloc;

pub mod html;

use alloc::collections::BTreeMap;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// One element.
#[derive(Default, Eq)]
pub struct Node {
    /// The name as written, prefix included.
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<Child>,
}

#[derive(Eq)]
pub enum Child {
    Element(Node),
    Text(String),
}

impl Clone for Node {
    fn clone(&self) -> Self {
        enum Op<'a> {
            EnterNode(&'a Node),
            EnterText(&'a str),
            Finish { name: &'a str, attrs: &'a [(String, String)], count: usize },
        }
        let mut ops: Vec<Op<'_>> = alloc::vec![Op::EnterNode(self)];
        let mut out: Vec<Child> = Vec::new();
        while let Some(op) = ops.pop() {
            match op {
                Op::EnterText(t) => out.push(Child::Text(String::from(t))),
                Op::EnterNode(n) => {
                    ops.push(Op::Finish { name: &n.name, attrs: &n.attrs, count: n.children.len() });
                    for c in n.children.iter().rev() {
                        match c {
                            Child::Element(e) => ops.push(Op::EnterNode(e)),
                            Child::Text(t) => ops.push(Op::EnterText(t)),
                        }
                    }
                }
                Op::Finish { name, attrs, count } => {
                    let children = out.split_off(out.len() - count);
                    out.push(Child::Element(Node {
                        name: String::from(name),
                        attrs: attrs.to_vec(),
                        children,
                    }));
                }
            }
        }
        match out.pop() {
            Some(Child::Element(n)) => n,
            _ => unreachable!("root op always yields one Node"),
        }
    }
}

impl Clone for Child {
    fn clone(&self) -> Self {
        match self {
            Child::Element(n) => Child::Element(n.clone()),
            Child::Text(t) => Child::Text(t.clone()),
        }
    }
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        let mut stack = alloc::vec![(self, other)];
        while let Some((a, b)) = stack.pop() {
            if a.name != b.name || a.attrs != b.attrs || a.children.len() != b.children.len() {
                return false;
            }
            for (ca, cb) in a.children.iter().zip(&b.children) {
                match (ca, cb) {
                    (Child::Text(ta), Child::Text(tb)) if ta == tb => {}
                    (Child::Element(ea), Child::Element(eb)) => stack.push((ea, eb)),
                    _ => return false,
                }
            }
        }
        true
    }
}

impl PartialEq for Child {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Child::Element(a), Child::Element(b)) => a == b,
            (Child::Text(a), Child::Text(b)) => a == b,
            _ => false,
        }
    }
}

impl fmt::Debug for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        enum Step<'a> {
            EnterNode(&'a Node),
            EnterText(&'a str),
            Str(&'static str),
        }
        let mut stack = alloc::vec![Step::EnterNode(self)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Str(s) => f.write_str(s)?,
                Step::EnterText(t) => {
                    f.write_str("Text(")?;
                    fmt::Debug::fmt(t, f)?;
                    f.write_str(")")?;
                }
                Step::EnterNode(n) => {
                    f.write_str("Node { name: ")?;
                    fmt::Debug::fmt(&n.name, f)?;
                    f.write_str(", attrs: ")?;
                    fmt::Debug::fmt(&n.attrs, f)?;
                    f.write_str(", children: [")?;
                    stack.push(Step::Str("] }"));
                    for (idx, c) in n.children.iter().enumerate().rev() {
                        match c {
                            Child::Element(e) => {
                                stack.push(Step::Str(")"));
                                stack.push(Step::EnterNode(e));
                                stack.push(Step::Str("Element("));
                            }
                            Child::Text(t) => stack.push(Step::EnterText(t)),
                        }
                        if idx > 0 {
                            stack.push(Step::Str(", "));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl fmt::Debug for Child {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Child::Element(n) => {
                f.write_str("Element(")?;
                fmt::Debug::fmt(n, f)?;
                f.write_str(")")
            }
            Child::Text(t) => {
                f.write_str("Text(")?;
                fmt::Debug::fmt(t, f)?;
                f.write_str(")")
            }
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        if self.children.is_empty() { return; }
        let mut stack = core::mem::take(&mut self.children);
        while let Some(child) = stack.pop() {
            if let Child::Element(mut node) = child {
                stack.append(&mut node.children);
            }
        }
    }
}

/// The part of `name` after any `prefix:`.
pub fn local(name: &str) -> &str { name.rsplit(':').next().unwrap_or(name) }

impl Node {
    /// True when the element's name, or its local name, is `name` (ASCII case-insensitive).
    pub fn is(&self, name: &str) -> bool {
        self.name.eq_ignore_ascii_case(name) || local(&self.name).eq_ignore_ascii_case(name)
    }
    /// The attribute `name`: an exact match first, then one whose local name matches.
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs.iter().find(|(k, _)| k.eq_ignore_ascii_case(name))
            .or_else(|| self.attrs.iter().find(|(k, _)| local(k).eq_ignore_ascii_case(local(name))))
            .map(|(_, v)| v.as_str())
    }
    /// The element children.
    pub fn elements(&self) -> impl Iterator<Item = &Node> {
        self.children.iter().filter_map(|c| match c { Child::Element(e) => Some(e), _ => None })
    }
    /// The first element child called `name`.
    pub fn child(&self, name: &str) -> Option<&Node> { self.elements().find(|e| e.is(name)) }
    /// Every element child called `name`.
    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Node> + 'a {
        self.elements().filter(move |e| e.is(name))
    }
    /// The first element called `name` at any depth below this one, in document order.
    pub fn find(&self, name: &str) -> Option<&Node> {
        let mut stack: Vec<&Node> = Vec::new();
        for c in self.children.iter().rev() {
            if let Child::Element(e) = c { stack.push(e); }
        }
        while let Some(e) = stack.pop() {
            if e.is(name) { return Some(e); }
            for c in e.children.iter().rev() {
                if let Child::Element(ch) = c { stack.push(ch); }
            }
        }
        None
    }
    /// Every element called `name` below this one, in document order (not below a match).
    pub fn find_all<'a>(&'a self, name: &str, out: &mut Vec<&'a Node>) {
        let mut stack: Vec<&'a Node> = Vec::new();
        for c in self.children.iter().rev() {
            if let Child::Element(e) = c { stack.push(e); }
        }
        while let Some(e) = stack.pop() {
            if e.is(name) {
                out.push(e);
            } else {
                for c in e.children.iter().rev() {
                    if let Child::Element(ch) = c { stack.push(ch); }
                }
            }
        }
    }
    /// All the text inside, concatenated.
    pub fn text(&self) -> String {
        let mut s = String::new();
        self.text_into(&mut s);
        s
    }
    fn text_into(&self, s: &mut String) {
        let mut stack: Vec<&Child> = self.children.iter().rev().collect();
        while let Some(c) = stack.pop() {
            match c {
                Child::Text(t) => s.push_str(t),
                Child::Element(e) => {
                    for ch in e.children.iter().rev() {
                        stack.push(ch);
                    }
                }
            }
        }
    }
    /// The text inside with runs of white space made one space and the ends trimmed.
    pub fn text_trim(&self) -> String { collapse(&self.text()) }
    /// The trimmed text of the child `name`, or "".
    pub fn child_text(&self, name: &str) -> String { self.child(name).map(Node::text_trim).unwrap_or_default() }
}

/// White space runs made one space; the ends trimmed.
pub fn collapse(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for word in s.split(|c: char| c.is_whitespace()).filter(|w| !w.is_empty()) {
        if !out.is_empty() { out.push(' '); }
        out.push_str(word);
    }
    out
}

/// HTML's elements without content. `link` and `meta` only with attributes: RSS has a
/// `<link>` holding text.
const VOID: &[&str] = &["br", "img", "hr", "input", "area", "base", "col", "embed", "wbr"];

/// The deepest the tree goes. Deeper elements are still read, but their contents land in
/// the element at this depth, so walking or dropping a tree never recurses further than
/// this however the input nests (issue #301: unclosed tags overflowed the stack).
pub const MAX_DEPTH: usize = 256;
/// Maximum attributes stored per element.
pub const MAX_ATTRS: usize = 1024;
/// Maximum child element nodes allocated per parse.
pub const MAX_NODES: usize = 250_000;
/// Maximum open flattened tags tracked by name before switching to O(1) depth counting.
pub const MAX_FLATTENED: usize = 65_536;
/// Maximum input bytes parsed (truncated cleanly on a UTF-8 char boundary).
pub const MAX_BYTES: usize = 64 * 1024 * 1024;

/// Resource limits enforced by [`parse_with_limits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_depth: usize,
    pub max_attrs: usize,
    pub max_nodes: usize,
    pub max_flattened: usize,
    pub max_bytes: usize,
}

impl Limits {
    pub const DEFAULT: Self = Self {
        max_depth: MAX_DEPTH,
        max_attrs: MAX_ATTRS,
        max_nodes: MAX_NODES,
        max_flattened: MAX_FLATTENED,
        max_bytes: MAX_BYTES,
    };
}

impl Default for Limits {
    fn default() -> Self { Self::DEFAULT }
}

/// Tracks open tag names in nesting order with O(log K) lookup and amortized O(1)
/// push/pop (K = distinct currently-open tag names). Uses `BTreeMap` for `#![no_std]`
/// compatibility and immunity to hash-flooding DoS.
struct TagStack {
    stack: Vec<u32>,
    ids: BTreeMap<Rc<str>, u32>,
    names: Vec<Option<Rc<str>>>,
    positions: Vec<Vec<usize>>,
    free_ids: Vec<u32>,
    scratch: String,
    overflow: usize,
    max_tracked: usize,
}

impl TagStack {
    fn new(max_tracked: usize) -> Self {
        Self {
            stack: Vec::new(),
            ids: BTreeMap::new(),
            names: Vec::new(),
            positions: Vec::new(),
            free_ids: Vec::new(),
            scratch: String::new(),
            overflow: 0,
            max_tracked: max_tracked.min(u32::MAX as usize),
        }
    }

    fn clear(&mut self) {
        self.stack.clear();
        self.ids.clear();
        self.names.clear();
        self.positions.clear();
        self.free_ids.clear();
        self.overflow = 0;
    }

    fn key_into<'a>(scratch: &'a mut String, name: &'a str) -> &'a str {
        if !name.bytes().any(|b| b.is_ascii_uppercase()) {
            return name;
        }
        scratch.clear();
        scratch.reserve(name.len());
        for c in name.chars() {
            scratch.push(c.to_ascii_lowercase());
        }
        scratch.as_str()
    }

    fn push(&mut self, name: &str) {
        if self.stack.len() >= self.max_tracked {
            self.overflow = self.overflow.saturating_add(1);
            return;
        }
        let key = Self::key_into(&mut self.scratch, name);
        let id = if let Some(&id) = self.ids.get(key) {
            id
        } else {
            let shared: Rc<str> = Rc::from(key);
            let id = if let Some(reused) = self.free_ids.pop() {
                self.names[reused as usize] = Some(Rc::clone(&shared));
                reused
            } else {
                let id = self.names.len() as u32;
                self.names.push(Some(Rc::clone(&shared)));
                self.positions.push(Vec::new());
                id
            };
            self.ids.insert(shared, id);
            id
        };
        let pos = self.stack.len();
        self.stack.push(id);
        self.positions[id as usize].push(pos);
    }

    fn close_matching(&mut self, name: &str) -> Option<usize> {
        if name.is_empty() {
            return None;
        }
        if self.overflow > 0 {
            self.overflow -= 1;
            return Some(self.stack.len());
        }
        if self.stack.is_empty() {
            return None;
        }
        let key = Self::key_into(&mut self.scratch, name);
        let id = *self.ids.get(key)?;
        let at = *self.positions[id as usize].last()?;
        while self.stack.len() > at {
            let popped = self.stack.pop().unwrap() as usize;
            self.positions[popped].pop();
            if self.positions[popped].is_empty() {
                if let Some(old_name) = self.names[popped].take() {
                    self.ids.remove(old_name.as_ref());
                }
                self.free_ids.push(popped as u32);
            }
        }
        Some(at)
    }
}

fn floor_char_boundary(s: &str, max: usize) -> usize {
    if max >= s.len() { return s.len(); }
    let mut i = max;
    while i > 0 && !s.is_char_boundary(i) { i -= 1; }
    i
}

fn push_text(stack: &mut [Node], t: &str) {
    if t.is_empty() { return; }
    let Some(top) = stack.last_mut() else { return; };
    if let Some(Child::Text(prev)) = top.children.last_mut() {
        prev.push_str(t);
    } else {
        top.children.push(Child::Text(String::from(t)));
    }
}

/// Reads `text` into a tree using [`Limits::DEFAULT`]. The returned node is a nameless
/// root holding the document's top-level elements (normally one).
pub fn parse(text: &str) -> Node { parse_with_limits(text, Limits::DEFAULT) }

/// Reads `text` into a tree while enforcing `limits`.
pub fn parse_with_limits(text: &str, limits: Limits) -> Node {
    let text = &text[..floor_char_boundary(text, limits.max_bytes)];
    let b = text.as_bytes();
    let mut stack: Vec<Node> = Vec::new();
    stack.push(Node::default());
    let mut kept = TagStack::new(limits.max_depth);
    // Names of elements opened past `limits.max_depth` (or past `limits.max_nodes`),
    // so their end tags close them and not an ancestor of the same name.
    let mut flattened = TagStack::new(limits.max_flattened);
    let mut nodes: usize = 0;
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'<' {
            let end = memchr(b'<', &b[i..]).map_or(b.len(), |n| i + n);
            let slice = &text[i..end];
            if slice.contains('&') {
                push_text(&mut stack, &decode(slice));
            } else {
                push_text(&mut stack, slice);
            }
            i = end;
            continue;
        }
        let rest = &text[i..];
        if rest.starts_with("<!--") {
            i = rest[4..].find("-->").map_or(b.len(), |n| i + 4 + n + 3);
        } else if rest.starts_with("<![CDATA[") {
            let end = rest[9..].find("]]>").map_or(rest.len(), |n| 9 + n);
            push_text(&mut stack, &rest[9..end]);
            i += end.saturating_add(3).min(rest.len());
        } else if rest.starts_with("<?") {
            i = rest[2..].find("?>").map_or(b.len(), |n| i + 2 + n + 2);
        } else if rest.starts_with("<!") {
            // A doctype, perhaps with an internal subset in brackets. Custom entities are
            // never expanded, so DTD billion-laughs payloads cannot amplify. Track quotes
            // and comments inside the declaration so `]`, `[`, or `>` inside them cannot
            // terminate the DOCTYPE early or swallow the rest of the document.
            let mut depth = 0usize;
            let mut quote: Option<u8> = None;
            let mut j = 2;
            let rb = rest.as_bytes();
            while j < rb.len() {
                if let Some(q) = quote {
                    if rb[j] == q {
                        quote = None;
                    }
                    j += 1;
                    continue;
                }
                if rb[j..].starts_with(b"<!--") {
                    j = rb[j + 4..].windows(3).position(|w| w == b"-->")
                        .map_or(rb.len(), |n| j + 4 + n + 3);
                    continue;
                }
                if rb[j..].starts_with(b"<?") {
                    j = rb[j + 2..].windows(2).position(|w| w == b"?>")
                        .map_or(rb.len(), |n| j + 2 + n + 2);
                    continue;
                }
                match rb[j] {
                    b'"' | b'\'' => quote = Some(rb[j]),
                    b'[' => depth = depth.saturating_add(1),
                    b']' => depth = depth.saturating_sub(1),
                    b'>' if depth == 0 => break,
                    _ => {}
                }
                j += 1;
            }
            i += j.saturating_add(1).min(rest.len());
        } else if rest.starts_with("</") {
            let end = memchr(b'>', &b[i..]).map_or(b.len(), |n| i + n);
            let name = text[i + 2..end].trim();
            i = (end + 1).min(b.len());
            if flattened.close_matching(name).is_some() {
                continue;
            }
            // Close up to the matching element, if it is open at all.
            if let Some(pos) = kept.close_matching(name) {
                flattened.clear();
                let at = pos + 1;
                while stack.len() > at {
                    let done = stack.pop().unwrap();
                    stack.last_mut().unwrap().children.push(Child::Element(done));
                }
            }
        } else {
            // A start tag: its name, attributes (quotes may hold `>`), and `/>`.
            let mut j = i + 1;
            while j < b.len() && !b[j].is_ascii_whitespace() && b[j] != b'>' && b[j] != b'/' { j += 1; }
            let name = &text[i + 1..j];
            if name.is_empty() || !(b[i + 1].is_ascii_alphabetic() || b[i + 1] == b'_' || b[i + 1] >= 0x80) {
                push_text(&mut stack, "<");
                i += 1;
                continue;
            }
            let lower = local(name);
            let keep_node = nodes < limits.max_nodes;
            let mut attrs = Vec::new();
            let mut has_attrs = false;
            let mut empty = false;
            loop {
                while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                if j >= b.len() { break; }
                if b[j] == b'>' { j += 1; break; }
                if b[j] == b'/' { empty = true; j += 1; continue; }
                let k0 = j;
                while j < b.len() && !b[j].is_ascii_whitespace() && b[j] != b'=' && b[j] != b'>' && b[j] != b'/' { j += 1; }
                let key = &text[k0..j];
                while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                let store = keep_node && !key.is_empty() && attrs.len() < limits.max_attrs;
                let mut value = String::new();
                if j < b.len() && b[j] == b'=' {
                    j += 1;
                    while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                    if j < b.len() && (b[j] == b'"' || b[j] == b'\'') {
                        let q = b[j];
                        let v0 = j + 1;
                        let v1 = memchr(q, &b[v0..]).map_or(b.len(), |n| v0 + n);
                        if store { value = decode(&text[v0..v1]); }
                        j = (v1 + 1).min(b.len());
                    } else {
                        let v0 = j;
                        while j < b.len() && !b[j].is_ascii_whitespace() && b[j] != b'>' { j += 1; }
                        if store { value = decode(&text[v0..j]); }
                    }
                }
                if !key.is_empty() {
                    empty = false;
                    has_attrs = true;
                    if store { attrs.push((String::from(key), value)); }
                } else if j < b.len() {
                    // Skip the stray character whole: stepping one byte could land inside
                    // a UTF-8 sequence and the next slice would panic (issue #261).
                    j += text[j..].chars().next().map_or(1, char::len_utf8);
                } else {
                    break;
                }
            }
            i = j.min(b.len());
            let void = VOID.iter().any(|v| v.eq_ignore_ascii_case(lower))
                || (has_attrs && (lower.eq_ignore_ascii_case("link") || lower.eq_ignore_ascii_case("meta")));
            if empty || void {
                if keep_node {
                    nodes += 1;
                    let node = Node { name: String::from(name), attrs, children: Vec::new() };
                    stack.last_mut().unwrap().children.push(Child::Element(node));
                }
            } else if lower.eq_ignore_ascii_case("script") || lower.eq_ignore_ascii_case("style") {
                // Raw text up to the end tag, kept so a caller may look but never parsed.
                let end = find_raw_end_tag(&text[i..], name).map_or(b.len(), |n| i + n);
                if keep_node {
                    nodes += 1;
                    let mut node = Node { name: String::from(name), attrs, children: Vec::new() };
                    if end > i { node.children.push(Child::Text(String::from(&text[i..end]))); }
                    stack.last_mut().unwrap().children.push(Child::Element(node));
                }
                i = memchr(b'>', &b[end.min(b.len())..]).map_or(b.len(), |n| end + n + 1);
            } else if stack.len() > limits.max_depth || !keep_node {
                // Too deep (or past max_nodes): keep the element empty if budget remains,
                // and track its name in `flattened` so its close tag balances cleanly.
                flattened.push(name);
                if keep_node {
                    nodes += 1;
                    let node = Node { name: String::from(name), attrs, children: Vec::new() };
                    stack.last_mut().unwrap().children.push(Child::Element(node));
                }
            } else {
                nodes += 1;
                kept.push(name);
                stack.push(Node { name: String::from(name), attrs, children: Vec::new() });
            }
        }
    }
    while stack.len() > 1 {
        let done = stack.pop().unwrap();
        stack.last_mut().unwrap().children.push(Child::Element(done));
    }
    stack.pop().unwrap()
}

fn memchr(c: u8, b: &[u8]) -> Option<usize> { b.iter().position(|x| *x == c) }
fn find_raw_end_tag(hay: &str, name: &str) -> Option<usize> {
    let h = hay.as_bytes();
    let n = name.as_bytes();
    let mut pos = 0;
    while let Some(rel) = memchr(b'<', &h[pos..]) {
        let start = pos + rel;
        let after_lt = start + 1;
        if after_lt >= h.len() { return None; }
        if h[after_lt] == b'/' {
            let name_start = after_lt + 1;
            if let Some(name_end) = name_start.checked_add(n.len()).filter(|&e| e <= h.len()) {
                if h[name_start..name_end].eq_ignore_ascii_case(n)
                    && (name_end == h.len()
                        || matches!(h[name_end], b'>' | b'/')
                        || h[name_end].is_ascii_whitespace())
                {
                    return Some(start);
                }
            }
        }
        pos = after_lt;
    }
    None
}

/// Entities replaced by their characters; an unknown one stays as written.
pub fn decode(s: &str) -> String {
    if !s.contains('&') { return String::from(s); }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest[1..].find(|c: char| c == ';' || c == '&' || c.is_whitespace() || c == '<').map(|n| n + 1);
        match end.filter(|e| rest.as_bytes().get(*e) == Some(&b';')) {
            Some(e) => {
                match entity(&rest[1..e]) {
                    Some(c) => { out.push(c); rest = &rest[e + 1..]; }
                    None => { out.push('&'); rest = &rest[1..]; }
                }
            }
            None => { out.push('&'); rest = &rest[1..]; }
        }
    }
    out.push_str(rest);
    out
}

fn entity(name: &str) -> Option<char> {
    if let Some(num) = name.strip_prefix('#') {
        let v = match num.strip_prefix('x').or_else(|| num.strip_prefix('X')) {
            Some(hex) => u32::from_str_radix(hex, 16).ok()?,
            None => num.parse::<u32>().ok()?,
        };
        return Some(char::from_u32(v).filter(|c| *c != '\0').unwrap_or('\u{FFFD}'));
    }
    Some(match name {
        "amp" => '&', "lt" => '<', "gt" => '>', "quot" => '"', "apos" => '\'',
        "nbsp" => '\u{A0}', "shy" => '\u{AD}', "copy" => '\u{A9}', "reg" => '\u{AE}', "trade" => '\u{2122}',
        "mdash" => '\u{2014}', "ndash" => '\u{2013}', "hellip" => '\u{2026}', "bull" => '\u{2022}', "middot" => '\u{B7}',
        "lsquo" => '\u{2018}', "rsquo" => '\u{2019}', "ldquo" => '\u{201C}', "rdquo" => '\u{201D}', "sbquo" => '\u{201A}', "bdquo" => '\u{201E}',
        "laquo" => '\u{AB}', "raquo" => '\u{BB}', "lsaquo" => '\u{2039}', "rsaquo" => '\u{203A}',
        "deg" => '\u{B0}', "times" => '\u{D7}', "divide" => '\u{F7}', "minus" => '\u{2212}', "plusmn" => '\u{B1}',
        "euro" => '\u{20AC}', "pound" => '\u{A3}', "yen" => '\u{A5}', "cent" => '\u{A2}', "sect" => '\u{A7}', "para" => '\u{B6}',
        "eacute" => '\u{E9}', "egrave" => '\u{E8}', "ecirc" => '\u{EA}', "euml" => '\u{EB}', "aacute" => '\u{E1}', "agrave" => '\u{E0}',
        "acirc" => '\u{E2}', "auml" => '\u{E4}', "aring" => '\u{E5}', "ccedil" => '\u{E7}', "iacute" => '\u{ED}', "iuml" => '\u{EF}',
        "oacute" => '\u{F3}', "ocirc" => '\u{F4}', "ouml" => '\u{F6}', "uacute" => '\u{FA}', "uuml" => '\u{FC}', "ntilde" => '\u{F1}',
        "szlig" => '\u{DF}', "Auml" => '\u{C4}', "Ouml" => '\u{D6}', "Uuml" => '\u{DC}', "Eacute" => '\u{C9}', "thinsp" => '\u{2009}',
        "ensp" => '\u{2002}', "emsp" => '\u{2003}', "zwnj" => '\u{200C}', "zwj" => '\u{200D}',
        _ => return None,
    })
}

/// A document's bytes as text: UTF-16 by its byte-order mark, windows-1251 or
/// ISO-8859-1 when the XML declaration says so, otherwise UTF-8 (bad bytes replaced).
pub fn text_of(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) { return String::from_utf8_lossy(rest).into_owned(); }
    let utf16 = |rest: &[u8], be: bool| {
        let mut chunks = rest.chunks_exact(2);
        let odd = !chunks.remainder().is_empty();
        let units = (&mut chunks)
            .map(|c| if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) });
        let mut out = char::decode_utf16(units).map(|r| r.unwrap_or('\u{FFFD}')).collect::<String>();
        if odd { out.push('\u{FFFD}'); }
        out
    };
    if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) { return utf16(rest, false); }
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) { return utf16(rest, true); }
    let head = &bytes[..bytes.len().min(200)];
    let trimmed_start = head.iter().position(|b| !b.is_ascii_whitespace()).map_or(&[][..], |p| &head[p..]);
    let encoding = if trimmed_start.starts_with(b"<?xml")
        && trimmed_start.get(5).is_some_and(u8::is_ascii_whitespace)
    {
        let decl_end = trimmed_start.windows(2).position(|w| w == b"?>").unwrap_or(0);
        let decl = String::from_utf8_lossy(&trimmed_start[..decl_end]).to_ascii_lowercase();
        decl_encoding(&decl).pipe_encoding()
    } else {
        Encoding::Utf8
    };
    match encoding {
        Encoding::Cp1251 => bytes.iter().map(|&b| cp1251(b)).collect(),
        Encoding::Latin1 => bytes.iter().map(|&b| char::from(b)).collect(),
        Encoding::Utf8 => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn decl_encoding(decl: &str) -> &str {
    let mut offset = 0;
    while let Some(rel) = decl[offset..].find("encoding") {
        let start = offset + rel;
        offset = start + "encoding".len();
        if start == 0 || !decl.as_bytes()[start - 1].is_ascii_whitespace() {
            continue;
        }
        let Some(rest) = decl[offset..].trim_start().strip_prefix('=') else { continue };
        let r = rest.trim_start();
        let Some(q) = r.chars().next().filter(|&c| c == '"' || c == '\'') else { continue };
        if let Some(val) = r[1..].split(q).next() {
            return val;
        }
    }
    ""
}

enum Encoding { Utf8, Cp1251, Latin1 }

trait EncodingStr {
    fn pipe_encoding(self) -> Encoding;
}
impl EncodingStr for &str {
    fn pipe_encoding(self) -> Encoding {
        match self {
            "windows-1251" | "cp1251" => Encoding::Cp1251,
            "iso-8859-1" | "latin1" | "latin-1" | "windows-1252" => Encoding::Latin1,
            _ => Encoding::Utf8,
        }
    }
}

fn cp1251(b: u8) -> char {
    const HIGH: [u16; 64] = [
        0x0402, 0x0403, 0x201A, 0x0453, 0x201E, 0x2026, 0x2020, 0x2021, 0x20AC, 0x2030, 0x0409, 0x2039, 0x040A, 0x040C, 0x040B, 0x040F,
        0x0452, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0xFFFD, 0x2122, 0x0459, 0x203A, 0x045A, 0x045C, 0x045B, 0x045F,
        0x00A0, 0x040E, 0x045E, 0x0408, 0x00A4, 0x0490, 0x00A6, 0x00A7, 0x0401, 0x00A9, 0x0404, 0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x0407,
        0x00B0, 0x00B1, 0x0406, 0x0456, 0x0491, 0x00B5, 0x00B6, 0x00B7, 0x0451, 0x2116, 0x0454, 0x00BB, 0x0458, 0x0405, 0x0455, 0x0457,
    ];
    match b {
        0..=0x7F => char::from(b),
        0x80..=0xBF => char::from_u32(HIGH[(b - 0x80) as usize] as u32).unwrap_or('\u{FFFD}'),
        _ => char::from_u32(0x0410 + (b - 0xC0) as u32).unwrap_or('\u{FFFD}'),
    }
}

/// `s` with `&`, `<`, `>`, `"` written as entities, for attribute values and text.
pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c { '&' => out.push_str("&amp;"), '<' => out.push_str("&lt;"), '>' => out.push_str("&gt;"), '"' => out.push_str("&quot;"), _ => out.push(c) }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_entities_and_cdata() {
        let doc = parse("<?xml version='1.0'?><!DOCTYPE x [<!ENTITY a 'b'>]><!-- hi --><a x=\"1 &amp; 2\" y='q>'><dc:b>t&lt;&#65;&#x42;&mdash;&bogus;</dc:b><c/><![CDATA[<raw>&amp;]]></a>");
        let a = doc.child("a").unwrap();
        assert_eq!(a.attr("x"), Some("1 & 2"));
        assert_eq!(a.attr("y"), Some("q>"));
        assert_eq!(a.child("b").unwrap().text(), "t<AB\u{2014}&bogus;");
        assert!(a.child("c").unwrap().children.is_empty());
        assert_eq!(a.text(), "t<AB\u{2014}&bogus;<raw>&amp;");
    }

    #[test]
    fn forgiving() {
        let doc = parse("<p>one<br>two</b><img src=x alt=\"pic\">three<p>four");
        let p = doc.child("p").unwrap();
        assert_eq!(p.text(), "onetwothreefour");
        assert!(p.find("img").is_some());
        assert_eq!(p.find("img").unwrap().attr("src"), Some("x"));
        let rss = parse("<channel><link>http://a/</link><link rel=x href=y><title>t</title></channel>");
        let ch = rss.child("channel").unwrap();
        assert_eq!(ch.child("link").unwrap().text(), "http://a/");
        assert_eq!(ch.child("title").unwrap().text(), "t");
        let s = parse("<script>if (a<b) x='</p>'</script><p>z</p>");
        assert_eq!(s.child("p").unwrap().text(), "z");
    }

    #[test]
    fn prefixed_attrs_and_escape() {
        let doc = parse("<nav epub:type=\"toc\" xml:lang=en></nav>");
        let n = doc.child("nav").unwrap();
        assert_eq!(n.attr("epub:type"), Some("toc"));
        assert_eq!(n.attr("type"), Some("toc"));
        assert_eq!(escape("a<b & \"c\""), "a&lt;b &amp; &quot;c&quot;");
        assert_eq!(collapse("  a \n\t b  "), "a b");
    }

    #[test]
    fn encodings() {
        assert_eq!(text_of(b"\xEF\xBB\xBFhi"), "hi");
        assert_eq!(text_of(&[0xFF, 0xFE, b'h', 0, b'i', 0]), "hi");
        assert_eq!(text_of(b"<?xml version=\"1.0\" encoding=\"windows-1251\"?>\xCF\xF0\xE8\xE2\xE5\xF2"), "<?xml version=\"1.0\" encoding=\"windows-1251\"?>\u{41F}\u{440}\u{438}\u{432}\u{435}\u{442}");
        assert_eq!(text_of(b"<?xml encoding='ISO-8859-1'?>caf\xE9"), "<?xml encoding='ISO-8859-1'?>caf\u{E9}");
    }
    #[test]
    fn empty_attribute_key_before_multibyte_text() {
        // Issue #261: `="""` then a non-ASCII character used to panic on a char boundary.
        let bytes: &[u8] = &[38, 60, 75, 10, 61, 34, 34, 255];
        let text = alloc::string::String::from_utf8_lossy(bytes);
        let _ = parse(&text);
        // Every prefix of markup full of multibyte characters and stray quotes parses.
        let messy = "<a =\"\"\"é ='x'ü \"ä\" b=ö/>текст<p 日本=\"語\" \"\"\"€>x</p>";
        for (n, _) in messy.char_indices() { let _ = parse(&messy[..n]); }
        let _ = parse(messy);
    }

    #[test]
    fn deep_nesting_is_capped() {
        // Issue #301: a million unclosed tags must neither overflow the stack while
        // parsing, walking or dropping the tree.
        let deep = "<a>".repeat(1_000_000) + "end";
        let root = parse(&deep);
        let mut depth = 0;
        let mut n = &root;
        while let Some(c) = n.elements().next() { n = c; depth += 1; }
        assert!(depth <= MAX_DEPTH + 1, "depth {depth}");
        assert!(root.text().ends_with("end"));
        assert!(root.find("missing").is_none());
        // End tags of flattened elements close those, not a kept ancestor of the same name.
        let n = MAX_DEPTH * 2;
        let doc = "<t>".repeat(n) + &"</t>".repeat(MAX_DEPTH) + "hidden" + &"</t>".repeat(n - MAX_DEPTH) + "after";
        let root = parse(&doc);
        let mut depth = 0;
        let mut node = &root;
        while let Some(c) = node.elements().find(|c| !c.children.is_empty()) { node = c; depth += 1; }
        assert!(node.text().contains("hidden"), "hidden text stays in the deepest kept <t> (depth {depth})");
        assert_eq!(root.children.iter().filter(|c| matches!(c, Child::Element(_))).count(), 1);
        assert!(matches!(root.children.last(), Some(Child::Text(t)) if t == "after"));
        let repro = include_bytes!("../../../fuzz/repros/round3/gossip-xml-unbounded-depth-stack-overflow.bin");
        let _ = parse(&alloc::string::String::from_utf8_lossy(repro)).text();
    }

}
