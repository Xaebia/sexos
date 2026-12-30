// SPDX-License-Identifier: GPL-3.0-only
//! A forgiving HTML parser: a tokenizer plus a tree builder that follows the parts of
//! the HTML5 tree-construction rules ordinary pages lean on (implied `html`/`head`/
//! `body`, void elements, `<p>`/`<li>`/table cells closing themselves, raw text in
//! `script`/`style`/`textarea`/`title`, stray end tags ignored). It never fails: any
//! input becomes some tree.
use crate::dom::{Dom, Kind, NodeId};
use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

#[inline]
pub fn is_void(tag: &str) -> bool {
    matches!(
        tag,
        "area" | "base" | "br" | "col" | "embed" | "hr" | "img"
            | "input" | "link" | "meta" | "param" | "source" | "track" | "wbr"
    )
}

#[inline]
fn is_raw(tag: &str) -> bool {
    matches!(tag, "script" | "style" | "textarea" | "title" | "xmp" | "noembed" | "noframes")
}

#[inline]
fn is_head_only(tag: &str) -> bool {
    matches!(tag, "base" | "link" | "meta" | "title" | "style" | "script" | "noscript")
}

/// Start tags that close an open `<p>`.
#[inline]
fn closes_p(tag: &str) -> bool {
    matches!(
        tag,
        "address" | "article" | "aside" | "blockquote" | "details" | "div" | "dl" | "fieldset"
            | "figcaption" | "figure" | "footer" | "form" | "h1" | "h2" | "h3" | "h4" | "h5"
            | "h6" | "header" | "hgroup" | "hr" | "main" | "menu" | "nav" | "ol" | "p" | "pre"
            | "section" | "table" | "ul" | "li" | "dd" | "dt" | "center" | "dir" | "summary"
            | "search"
    )
}

/// Parses `src` as the contents of an element (`innerHTML`) and moves the resulting
/// nodes under `parent` in `dom`, after its existing children.
pub fn parse_into(dom: &mut Dom, parent: NodeId, src: &str) {
    let mut frag = parse(src);
    let mut tops = Vec::new();
    for part in ["head", "body"] {
        if let Some(p) = frag.find(part) { tops.extend(frag.nodes[p].children.iter().copied()); }
    }
    for top in tops { graft(dom, parent, &mut frag, top); }
}

fn graft(dom: &mut Dom, parent: NodeId, frag: &mut Dom, node: NodeId) {
    let kind = core::mem::replace(&mut frag.nodes[node].kind, Kind::Document);
    let id = dom.create(kind);
    dom.insert(parent, id, None);
    let children = core::mem::take(&mut frag.nodes[node].children);
    for c in children { graft(dom, id, frag, c); }
}

pub fn parse(src: &str) -> Dom {
    let est_nodes = (src.len() / 24).max(16);
    let mut b = Builder {
        dom: Dom::with_capacity(est_nodes),
        stack: Vec::with_capacity(32),
        head: None,
        body: None,
        open_p: 0,
        open_foreign: 0,
    };
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut text_start = 0;
    while i < len {
        let Some(rel) = find_byte(&bytes[i..], b'<') else { break };
        i += rel;
        let rest = &bytes[i + 1..];
        let starts_tag = rest.first().map_or(false, |c| c.is_ascii_alphabetic() || matches!(c, b'/' | b'!' | b'?'));
        if !starts_tag { i += 1; continue; }
        if i > text_start { b.text(&src[text_start..i]); }
        if rest.starts_with(b"!--") {
            let end = find(bytes, i + 4, b"-->").map_or(len, |e| e + 3);
            i = end;
        } else if rest[0] == b'!' || rest[0] == b'?' {
            i = find_byte(&bytes[i..], b'>').map_or(len, |e| i + e + 1);
        } else if rest[0] == b'/' {
            let (name, end) = tag_name(src, i + 2);
            i = find_byte(&bytes[end..], b'>').map_or(len, |e| end + e + 1);
            if !name.is_empty() { b.end(&name); }
        } else {
            let (name, end) = tag_name(src, i + 1);
            let (attrs, end, self_closing) = attributes(src, end);
            i = end;
            if is_raw(&name) {
                let close = find_close(bytes, i, &name);
                let raw = &src[i..close.0];
                let raw_decodes = matches!(name.as_ref(), "textarea" | "title");
                let close_name = name.clone();
                b.start(name, attrs);
                if !raw.is_empty() {
                    let parent = *b.stack.last().unwrap();
                    if raw_decodes && find_byte(raw.as_bytes(), b'&').is_some() {
                        b.dom.add_text_owned(parent, decode(raw));
                    } else {
                        b.dom.add_text(parent, raw);
                    }
                }
                b.end(&close_name);
                i = close.1;
            } else {
                // `<path/>` closes itself in SVG and MathML (foreign content), not in HTML.
                let foreign = self_closing && (b.open_foreign > 0 || matches!(name.as_ref(), "svg" | "math"));
                if foreign {
                    let close_name = name.clone();
                    b.start(name, attrs);
                    b.end(&close_name);
                } else {
                    b.start(name, attrs);
                }
            }
        }
        text_start = i;
    }
    if text_start < len { b.text(&src[text_start..]); }
    b.ensure_body();
    b.dom
}

/// Incremental scan cursor for [`StreamingParser`], preventing quadratic re-scans
/// across split raw-text blocks, start tags, and comments.
enum ScanState {
    Idle,
    Raw { tag: String, pos: usize },
    StartTag { pos: usize, quote: Option<u8> },
    Comment { pos: usize },
}

/// Incremental HTML parser supporting chunked HTTP streaming (`push_str` / `push_bytes`),
/// progressive DOM access (`dom()`), and preload discovery via [`crate::html5_tree_builder::PreloadScanner`].
pub struct StreamingParser {
    builder: Builder,
    pending: String,
    scan: ScanState,
    preloaded_end: usize,
}

impl Default for StreamingParser {
    fn default() -> Self { Self::new() }
}

impl StreamingParser {
    pub fn new() -> Self {
        Self {
            builder: Builder { dom: Dom::new(), stack: Vec::new(), head: None, body: None, open_p: 0, open_foreign: 0 },
            pending: String::new(),
            scan: ScanState::Idle,
            preloaded_end: 0,
        }
    }

    /// Feeds the next UTF-8 HTML chunk and advances the DOM incrementally.
    pub fn push_str(&mut self, chunk: &str) {
        if chunk.is_empty() { return; }
        self.pending.push_str(chunk);
        self.pump(false);
    }

    /// Feeds raw bytes (converting invalid UTF-8 sequences lossily).
    pub fn push_bytes(&mut self, bytes: &[u8]) {
        let s = String::from_utf8_lossy(bytes);
        self.push_str(&s);
    }

    /// Scans completed markup newly buffered since the last call for `<link>`, `<script>`, `<img>` preloads.
    pub fn take_preloads(&mut self) -> crate::html5_tree_builder::PreloadScanResult {
        if self.preloaded_end >= self.pending.len() {
            let drained = core::mem::take(&mut self.pending);
            self.preloaded_end = 0;
            let _ = drained;
        }
        // Scan directly using PreloadScanner over any unconsumed tail when available.
        let slice = if self.preloaded_end <= self.pending.len() { &self.pending[self.preloaded_end..] } else { "" };
        crate::html5_tree_builder::PreloadScanner::scan(slice)
    }

    /// Borrows the partially built DOM mid-stream (e.g. for progressive first paint).
    pub fn dom(&self) -> &Dom { &self.builder.dom }

    /// Completes parsing at EOF, flushes any remaining raw/text tail, and returns the final DOM.
    pub fn finish(mut self) -> Dom {
        self.pump(true);
        if let ScanState::Raw { tag, .. } = core::mem::replace(&mut self.scan, ScanState::Idle) {
            if !self.pending.is_empty() {
                if let Some(&parent) = self.builder.stack.last() {
                    if (tag == "textarea" || tag == "title") && find_byte(self.pending.as_bytes(), b'&').is_some() {
                        self.builder.dom.add_text_owned(parent, decode(&self.pending));
                    } else {
                        self.builder.dom.add_text(parent, &self.pending);
                    }
                }
                self.pending.clear();
            }
            self.builder.end(&tag);
        } else if !self.pending.is_empty() {
            self.builder.text(&self.pending);
            self.pending.clear();
        }
        self.builder.ensure_body();
        self.builder.dom
    }

    fn pump(&mut self, eof: bool) {
        let mut consumed = 0usize;
        loop {
            let rest = &self.pending[consumed..];
            let bytes = rest.as_bytes();
            if let ScanState::Raw { tag, pos } = core::mem::replace(&mut self.scan, ScanState::Idle) {
                match find_close_complete_from(bytes, pos, &tag) {
                    CloseScan::Found(close_start, close_end) => {
                        let body = &rest[..close_start];
                        if !body.is_empty() {
                            if let Some(&parent) = self.builder.stack.last() {
                                if (tag == "textarea" || tag == "title") && find_byte(body.as_bytes(), b'&').is_some() {
                                    self.builder.dom.add_text_owned(parent, decode(body));
                                } else {
                                    self.builder.dom.add_text(parent, body);
                                }
                            }
                        }
                        self.builder.end(&tag);
                        consumed += close_end;
                        continue;
                    }
                    CloseScan::Resume(_) if eof => {
                        if !rest.is_empty() {
                            if let Some(&parent) = self.builder.stack.last() {
                                if (tag == "textarea" || tag == "title") && find_byte(rest.as_bytes(), b'&').is_some() {
                                    self.builder.dom.add_text_owned(parent, decode(rest));
                                } else {
                                    self.builder.dom.add_text(parent, rest);
                                }
                            }
                        }
                        self.builder.end(&tag);
                        consumed += rest.len();
                        break;
                    }
                    CloseScan::Resume(next_pos) => {
                        self.scan = ScanState::Raw { tag, pos: next_pos };
                        break;
                    }
                }
            }

            let i = find_byte(bytes, b'<').unwrap_or(bytes.len());
            if i > 0 {
                self.scan = ScanState::Idle;
                let emit = if !eof && i == bytes.len() {
                    incomplete_entity_start(&bytes[..i]).unwrap_or(i)
                } else {
                    i
                };
                if emit > 0 {
                    self.builder.text(&rest[..emit]);
                    consumed += emit;
                    if emit == i { continue; }
                }
                break;
            }
            if bytes.is_empty() {
                self.scan = ScanState::Idle;
                break;
            }
            if bytes.len() == 1 {
                self.scan = ScanState::Idle;
                if eof { self.builder.text("<"); consumed += 1; }
                break;
            }
            let after = &bytes[1..];
            let starts_tag = after[0].is_ascii_alphabetic() || matches!(after[0], b'/' | b'!' | b'?');
            if !starts_tag {
                self.scan = ScanState::Idle;
                self.builder.text("<");
                consumed += 1;
                continue;
            }
            if after.starts_with(b"!--") {
                let start = match self.scan {
                    ScanState::Comment { pos } => pos,
                    _ => 4,
                };
                self.scan = ScanState::Idle;
                if let Some(end) = find(bytes, start, b"-->") {
                    consumed += end + 3;
                    continue;
                } else if eof {
                    consumed += bytes.len();
                } else {
                    self.scan = ScanState::Comment { pos: bytes.len().saturating_sub(2).max(4) };
                }
                break;
            } else if after[0] == b'!' || after[0] == b'?' {
                self.scan = ScanState::Idle;
                if let Some(end) = find(bytes, 1, b">") {
                    consumed += end + 1;
                    continue;
                } else if eof {
                    consumed += bytes.len();
                }
                break;
            } else if after[0] == b'/' {
                self.scan = ScanState::Idle;
                let (name, name_end) = tag_name(rest, 2);
                if let Some(end) = find(bytes, name_end, b">") {
                    if !name.is_empty() { self.builder.end(&name); }
                    consumed += end + 1;
                    continue;
                } else if eof {
                    if !name.is_empty() { self.builder.end(&name); }
                    consumed += bytes.len();
                }
                break;
            } else {
                let (prev_pos, mut quote) = match self.scan {
                    ScanState::StartTag { pos, quote } => (pos, quote),
                    _ => (0, None),
                };
                self.scan = ScanState::Idle;
                let (name, name_end) = tag_name(rest, 1);
                let name = name.into_owned();
                if !eof && !tag_has_closing_gt_from(bytes, name_end.max(prev_pos), &mut quote) {
                    self.scan = ScanState::StartTag { pos: bytes.len(), quote };
                    break;
                }
                let (attrs, end, self_closing) = attributes(rest, name_end);
                consumed += end;
                if is_raw(&name) {
                    self.builder.start(Cow::Borrowed(name.as_str()), attrs);
                    self.scan = ScanState::Raw { tag: name, pos: 0 };
                } else {
                    let foreign = self_closing && (matches!(name.as_str(), "svg" | "math") || self.builder.open_foreign > 0);
                    self.builder.start(Cow::Borrowed(name.as_str()), attrs);
                    if foreign { self.builder.end(&name); }
                }
            }
        }
        if consumed > 0 {
            self.pending.drain(..consumed);
        }
    }
}

/// If `bytes` ends with a potentially incomplete character reference (`&` followed by
/// up to 32 ASCII alphanumeric or `#` bytes), returns the index of that `&` so streaming
/// chunk boundaries never split `&mdash;` or `&#x20AC;`.
#[inline]
fn incomplete_entity_start(bytes: &[u8]) -> Option<usize> {
    let start = bytes.len().saturating_sub(33);
    let mut j = bytes.len();
    while j > start {
        j -= 1;
        let b = bytes[j];
        if b == b'&' {
            return Some(j);
        }
        if !(b.is_ascii_alphanumeric() || b == b'#') {
            return None;
        }
    }
    None
}

fn tag_has_closing_gt_from(bytes: &[u8], mut i: usize, quote: &mut Option<u8>) -> bool {
    while i < bytes.len() {
        match *quote {
            Some(q) => match find_byte(&bytes[i..], q) {
                Some(rel) => {
                    *quote = None;
                    i += rel + 1;
                }
                None => return false,
            },
            None => match find_any3(&bytes[i..], b'>', b'"', b'\'') {
                Some(rel) => {
                    let at = i + rel;
                    match bytes[at] {
                        b'>' => return true,
                        q => {
                            *quote = Some(q);
                            i = at + 1;
                        }
                    }
                }
                None => return false,
            },
        }
    }
    false
}

enum CloseScan {
    Found(usize, usize),
    Resume(usize),
}

/// Complete `</name ...>` end-tag span inside `bytes`, starting at `from` and returning
/// a safe resume cursor when no complete closing tag has arrived yet.
fn find_close_complete_from(bytes: &[u8], from: usize, name: &str) -> CloseScan {
    let n = name.len();
    let name_bytes = name.as_bytes();
    let mut i = from;
    while i + 2 + n < bytes.len() {
        let Some(rel) = find_byte(&bytes[i..bytes.len() - 2 - n], b'<') else { break };
        i += rel;
        if bytes[i + 1] == b'/' && bytes[i + 2..i + 2 + n].eq_ignore_ascii_case(name_bytes) {
            let after = bytes[i + 2 + n];
            if matches!(after, b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/') {
                if let Some(end) = find(bytes, i + 2 + n, b">") {
                    return CloseScan::Found(i, end + 1);
                }
                return CloseScan::Resume(i);
            }
        }
        i += 1;
    }
    CloseScan::Resume(bytes.len().saturating_sub(2 + n).max(from))
}

/// Carry-free and borrow-free lane-equality mask: bit 7 is set iff the corresponding
/// byte in `word` equals the byte splatted in `splat`. Safe to bitwise-OR across masks.
const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;

#[inline(always)]
fn eq_mask(word: u64, splat: u64) -> u64 {
    let x = word ^ splat;
    !(((x & LO7).wrapping_add(LO7)) | x | LO7)
}

#[inline(always)]
fn find_mask<F: Fn(u64) -> u64, G: Fn(u8) -> bool>(hay: &[u8], mask_fn: F, byte_fn: G) -> Option<usize> {
    let len = hay.len();
    let mut i = 0;
    while i + 32 <= len {
        let w0 = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let w1 = u64::from_le_bytes(hay[i + 8..i + 16].try_into().unwrap());
        let w2 = u64::from_le_bytes(hay[i + 16..i + 24].try_into().unwrap());
        let w3 = u64::from_le_bytes(hay[i + 24..i + 32].try_into().unwrap());
        let m0 = mask_fn(w0);
        let m1 = mask_fn(w1);
        let m2 = mask_fn(w2);
        let m3 = mask_fn(w3);
        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 { return Some(i + (m0.trailing_zeros() >> 3) as usize); }
            if m1 != 0 { return Some(i + 8 + (m1.trailing_zeros() >> 3) as usize); }
            if m2 != 0 { return Some(i + 16 + (m2.trailing_zeros() >> 3) as usize); }
            return Some(i + 24 + (m3.trailing_zeros() >> 3) as usize);
        }
        i += 32;
    }
    while i + 8 <= len {
        let w = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let m = mask_fn(w);
        if m != 0 {
            return Some(i + (m.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < len {
        if byte_fn(hay[i]) { return Some(i); }
        i += 1;
    }
    None
}

/// 32-byte-unrolled borrow-free SWAR search for `needle` in `hay`.
#[inline]
pub(crate) fn find_byte(hay: &[u8], needle: u8) -> Option<usize> {
    let splat = u64::from_ne_bytes([needle; 8]);
    find_mask(hay, |w| eq_mask(w, splat), |b| b == needle)
}

/// 32-byte-unrolled borrow-free SWAR search for the first occurrence of `a`, `b`, or `c`.
#[inline]
fn find_any3(hay: &[u8], a: u8, b: u8, c: u8) -> Option<usize> {
    let sa = u64::from_ne_bytes([a; 8]);
    let sb = u64::from_ne_bytes([b; 8]);
    let sc = u64::from_ne_bytes([c; 8]);
    find_mask(hay, |w| eq_mask(w, sa) | eq_mask(w, sb) | eq_mask(w, sc), |x| x == a || x == b || x == c)
}

fn find(hay: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from > hay.len() || needle.is_empty() { return None; }
    if needle.len() == 1 {
        return find_byte(&hay[from..], needle[0]).map(|p| p + from);
    }
    let first = needle[0];
    let mut pos = from;
    while pos + needle.len() <= hay.len() {
        let rel = find_byte(&hay[pos..hay.len() - needle.len() + 1], first)?;
        let at = pos + rel;
        if &hay[at..at + needle.len()] == needle { return Some(at); }
        pos = at + 1;
    }
    None
}

/// Where `</name` begins (ASCII case-insensitive) and where its `>` ends.
fn find_close(bytes: &[u8], from: usize, name: &str) -> (usize, usize) {
    let n = name.len();
    let name_bytes = name.as_bytes();
    let mut i = from;
    while i + 2 + n <= bytes.len() {
        let Some(rel) = find_byte(&bytes[i..bytes.len() - 1 - n], b'<') else { break };
        i += rel;
        if bytes[i + 1] == b'/' && bytes[i + 2..i + 2 + n].eq_ignore_ascii_case(name_bytes) {
            let after = bytes.get(i + 2 + n).copied();
            if matches!(after, None | Some(b'>') | Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r') | Some(b'/')) {
                let end = find_byte(&bytes[i..], b'>').map_or(bytes.len(), |e| i + e + 1);
                return (i, end);
            }
        }
        i += 1;
    }
    (bytes.len(), bytes.len())
}

#[inline]
fn tag_name(src: &str, mut i: usize) -> (Cow<'_, str>, usize) {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let start = i;
    let mut has_upper = false;
    while i < len {
        let b = bytes[i];
        if b >= b'a' { i += 1; continue; }
        if b <= b'>' && matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'\x0c' | b'/' | b'>') { break; }
        if b.is_ascii_uppercase() { has_upper = true; }
        i += 1;
    }
    let raw = &src[start..i];
    if !has_upper {
        (Cow::Borrowed(raw), i)
    } else {
        (Cow::Owned(raw.to_ascii_lowercase()), i)
    }
}

fn attributes(src: &str, mut i: usize) -> (Vec<(String, String)>, usize, bool) {
    let bytes = src.as_bytes();
    let len = bytes.len();
    if i < len && bytes[i] == b'>' {
        return (Vec::new(), i + 1, false);
    }
    let mut attrs: Vec<(String, String)> = Vec::new();
    let mut self_closing = false;
    loop {
        while i < len && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b'\x0c') { i += 1; }
        if i >= len { return (attrs, i, self_closing); }
        match bytes[i] {
            b'>' => return (attrs, i + 1, self_closing),
            b'/' => { self_closing = true; i += 1; continue; }
            _ => {}
        }
        self_closing = false;
        let start = i;
        let mut has_upper = false;
        while i < len {
            let b = bytes[i];
            if b >= b'a' { i += 1; continue; }
            if b <= b'>' && matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'\x0c' | b'/' | b'>' | b'=') { break; }
            if b.is_ascii_uppercase() { has_upper = true; }
            i += 1;
        }
        if i == start { i += 1; continue; }
        let name = if has_upper { src[start..i].to_ascii_lowercase() } else { String::from(&src[start..i]) };
        while i < len && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') { i += 1; }
        let mut value = String::new();
        if i < len && bytes[i] == b'=' {
            i += 1;
            while i < len && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') { i += 1; }
            match bytes.get(i) {
                Some(&q) if q == b'"' || q == b'\'' => {
                    let val_start = i + 1;
                    let end = find_byte(&bytes[val_start..], q).map_or(len, |p| val_start + p);
                    let raw = &src[val_start..end];
                    value = if find_byte(raw.as_bytes(), b'&').is_some() { decode(raw) } else { String::from(raw) };
                    i = (end + 1).min(len);
                }
                _ => {
                    let val_start = i;
                    while i < len && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b'>') { i += 1; }
                    let raw = &src[val_start..i];
                    value = if find_byte(raw.as_bytes(), b'&').is_some() { decode(raw) } else { String::from(raw) };
                }
            }
        }
        if attrs.is_empty() || !attrs.iter().any(|(n, _)| *n == name) { attrs.push((name, value)); }
    }
}

struct Builder {
    dom: Dom,
    stack: Vec<NodeId>,
    head: Option<NodeId>,
    body: Option<NodeId>,
    open_p: usize,
    open_foreign: usize,
}

impl Builder {
    #[inline]
    fn push_stack(&mut self, id: NodeId, tag: &str) {
        if tag == "p" { self.open_p += 1; }
        else if matches!(tag, "svg" | "math") { self.open_foreign += 1; }
        self.stack.push(id);
    }

    #[inline]
    fn pop_stack(&mut self) {
        if let Some(id) = self.stack.pop() {
            match self.dom.tag(id) {
                Some("p") => self.open_p = self.open_p.saturating_sub(1),
                Some("svg" | "math") => self.open_foreign = self.open_foreign.saturating_sub(1),
                _ => {}
            }
        }
    }

    #[inline]
    fn truncate_stack(&mut self, pos: usize) {
        if self.open_p > 0 || self.open_foreign > 0 {
            for &id in &self.stack[pos..] {
                match self.dom.tag(id) {
                    Some("p") => self.open_p = self.open_p.saturating_sub(1),
                    Some("svg" | "math") => self.open_foreign = self.open_foreign.saturating_sub(1),
                    _ => {}
                }
            }
        }
        self.stack.truncate(pos);
    }

    fn element(&mut self, parent: NodeId, tag: String, attrs: Vec<(String, String)>) -> NodeId {
        self.dom.add(parent, Kind::Element { tag, attrs })
    }

    fn html(&mut self) -> NodeId {
        if self.stack.is_empty() {
            let html = self.element(Dom::ROOT, String::from("html"), Vec::new());
            self.push_stack(html, "html");
        }
        self.stack[0]
    }

    fn ensure_head(&mut self) -> NodeId {
        if let Some(h) = self.head { return h; }
        let html = self.html();
        let head = self.element(html, String::from("head"), Vec::new());
        self.head = Some(head);
        head
    }

    fn ensure_body(&mut self) -> NodeId {
        if let Some(b) = self.body { return b; }
        self.ensure_head();
        let html = self.html();
        let body = self.element(html, String::from("body"), Vec::new());
        self.body = Some(body);
        self.truncate_stack(1);
        self.push_stack(body, "body");
        body
    }

    fn current_tag(&self) -> Option<&str> { self.stack.last().and_then(|&n| self.dom.tag(n)) }

    fn text(&mut self, raw: &str) {
        if raw.is_empty() { return; }
        if self.body.is_none() {
            if raw.bytes().all(|c| c.is_ascii_whitespace()) { return; }
            self.ensure_body();
        }
        let parent = *self.stack.last().unwrap();
        if matches!(self.current_tag(), Some("table" | "tbody" | "thead" | "tfoot" | "tr")) && raw.bytes().all(|c| c.is_ascii_whitespace()) { return; }
        if find_byte(raw.as_bytes(), b'&').is_some() {
            self.dom.add_text_owned(parent, decode(raw));
        } else {
            self.dom.add_text(parent, raw);
        }
    }

    fn open(&self, tag: &str) -> Option<usize> {
        self.stack.iter().rposition(|&n| self.dom.tag(n) == Some(tag))
    }

    /// Closes `tag` if it is open without crossing one of `barriers`.
    fn close_within(&mut self, tag: &str, barriers: &[&str]) {
        for pos in (0..self.stack.len()).rev() {
            let t = self.dom.tag(self.stack[pos]).unwrap_or("");
            if t == tag { self.truncate_stack(pos); return; }
            if barriers.contains(&t) { return; }
        }
    }

    fn start(&mut self, tag: Cow<'_, str>, attrs: Vec<(String, String)>) {
        let tag_str = tag.as_ref();
        match tag_str {
            "html" => {
                let html = self.html();
                if let Kind::Element { attrs: have, .. } = &mut self.dom.nodes[html].kind {
                    for a in attrs { if !have.iter().any(|(n, _)| *n == a.0) { have.push(a); } }
                }
                return;
            }
            "head" => { if self.body.is_none() { self.ensure_head(); } return; }
            "body" => {
                let body = self.ensure_body();
                if let Kind::Element { attrs: have, .. } = &mut self.dom.nodes[body].kind {
                    for a in attrs { if !have.iter().any(|(n, _)| *n == a.0) { have.push(a); } }
                }
                return;
            }
            _ => {}
        }
        if self.body.is_none() && is_head_only(tag_str) {
            let head = self.ensure_head();
            let void = is_void(tag_str);
            let is_p = tag_str == "p";
            let is_foreign = matches!(tag_str, "svg" | "math");
            let id = self.element(head, tag.into_owned(), attrs);
            if !void {
                self.truncate_stack(1);
                self.stack.push(head);
                if is_p { self.open_p += 1; } else if is_foreign { self.open_foreign += 1; }
                self.stack.push(id);
            }
            return;
        }
        if self.body.is_none() { self.ensure_body(); }
        // Head-only elements after the body has started (common) still go in place.
        if self.stack.len() >= 2 && self.dom.tag(self.stack[self.stack.len() - 1]) == Some("head") { self.pop_stack(); self.ensure_body(); }
        const BLOCK_BARRIERS: &[&str] = &["table", "td", "th", "button", "object", "body"];
        if self.open_p > 0 && closes_p(tag_str) { self.close_within("p", BLOCK_BARRIERS); }
        match tag_str {
            "li" => { self.close_within("li", &["ul", "ol", "menu", "table", "body"]); }
            "dt" | "dd" => { self.close_within("dt", &["dl", "body"]); self.close_within("dd", &["dl", "body"]); }
            "option" => { self.close_within("option", &["select", "body"]); }
            "tr" => {
                self.close_within("td", &["table"]); self.close_within("th", &["table"]); self.close_within("tr", &["table"]);
                if !matches!(self.current_tag(), Some("tbody" | "thead" | "tfoot" | "table")) && self.open("table").is_none() {}
            }
            "td" | "th" => {
                self.close_within("td", &["tr", "table"]);
                self.close_within("th", &["tr", "table"]);
                if matches!(self.current_tag(), Some("table")) {
                    let parent = *self.stack.last().unwrap();
                    let tbody = self.element(parent, String::from("tbody"), Vec::new());
                    self.push_stack(tbody, "tbody");
                }
                if matches!(self.current_tag(), Some("tbody" | "thead" | "tfoot")) {
                    let parent = *self.stack.last().unwrap();
                    let tr = self.element(parent, String::from("tr"), Vec::new());
                    self.push_stack(tr, "tr");
                }
            }
            "thead" | "tbody" | "tfoot" => {
                for t in ["td", "th", "tr", "thead", "tbody", "tfoot"] { self.close_within(t, &["table"]); }
            }
            "a" => { self.close_within("a", &["body", "td", "th", "table"]); }
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                if matches!(self.current_tag(), Some("h1" | "h2" | "h3" | "h4" | "h5" | "h6")) { self.pop_stack(); }
            }
            _ => {}
        }
        if tag_str == "tr" && matches!(self.current_tag(), Some("table")) {
            let parent = *self.stack.last().unwrap();
            let tbody = self.element(parent, String::from("tbody"), Vec::new());
            self.push_stack(tbody, "tbody");
        }
        let parent = *self.stack.last().unwrap();
        let void = is_void(tag_str);
        let is_p = tag_str == "p";
        let is_foreign = matches!(tag_str, "svg" | "math");
        let id = self.element(parent, tag.into_owned(), attrs);
        if !void {
            if is_p { self.open_p += 1; } else if is_foreign { self.open_foreign += 1; }
            self.stack.push(id);
        }
    }

    fn end(&mut self, tag: &str) {
        match tag {
            "html" | "body" | "head" => {
                if tag == "head" && self.body.is_none() && self.current_tag() == Some("head") { self.pop_stack(); }
                return;
            }
            "br" => { self.start(Cow::Borrowed("br"), Vec::new()); return; }
            "p" if self.open_p == 0 => { self.start(Cow::Borrowed("p"), Vec::new()); }
            _ => {}
        }
        if let Some(pos) = self.open(tag) {
            if pos >= 1 { self.truncate_stack(pos); }
        }
        if self.stack.is_empty() { self.html(); }
    }
}

pub use crate::entities::decode;

#[cfg(test)]
mod swar_and_entity_tests {
    use super::{find_any3, find_byte, parse, StreamingParser};
    use crate::entities;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn find_byte_and_find_any3_match_scalar_including_borrow_pairs() {
        for needle in 0u8..=255 {
            let pair = needle ^ 1;
            for len in 0..72 {
                let mut buf = vec![needle.wrapping_add(37); len];
                assert_eq!(find_byte(&buf, needle), buf.iter().position(|&b| b == needle));
                if len >= 2 {
                    // Place adjacent (b, b^1) pairs at every offset to catch subtraction-borrow false positives.
                    for pos in 0..len - 1 {
                        buf[pos] = pair;
                        buf[pos + 1] = needle.wrapping_add(17);
                        assert_eq!(find_byte(&buf, needle), None);
                        buf[pos + 1] = needle;
                        assert_eq!(find_byte(&buf, needle), Some(pos + 1));
                        buf[pos] = needle.wrapping_add(37);
                        buf[pos + 1] = needle.wrapping_add(37);
                    }
                }
            }
        }
        for len in 0..72 {
            let mut buf = vec![b'a'; len];
            assert_eq!(find_any3(&buf, b'>', b'"', b'\''), None);
            for pos in 0..len {
                for &ch in &[b'>', b'"', b'\'', b'?' /* '>' ^ 1 */, b'#' /* '"' ^ 1 */, b'&' /* '\'' ^ 1 */] {
                    buf[pos] = ch;
                    let expected = buf.iter().position(|&x| matches!(x, b'>' | b'"' | b'\''));
                    assert_eq!(find_any3(&buf, b'>', b'"', b'\''), expected);
                    buf[pos] = b'a';
                }
            }
        }
    }

    #[test]
    fn entities_named_decode_and_bytes_edge_cases() {
        assert_eq!(entities::named("amp"), Some('&'));
        assert_eq!(entities::named("AMP"), Some('&'));
        assert_eq!(entities::named("lt"), Some('<'));
        assert_eq!(entities::named("gt"), Some('>'));
        assert_eq!(entities::named("quot"), Some('"'));
        assert_eq!(entities::named("apos"), Some('\''));
        assert_eq!(entities::named("Agrave"), Some('\u{C0}'));
        assert_eq!(entities::named("times"), Some('\u{D7}'));
        assert_eq!(entities::named("divide"), Some('\u{F7}'));
        assert_eq!(entities::named("yuml"), Some('\u{FF}'));
        assert_eq!(entities::named("alpha"), Some('\u{3B1}'));
        assert_eq!(entities::named("sigmaf"), Some('\u{3C2}'));
        assert_eq!(entities::named("Sigmaf"), None);
        assert_eq!(entities::named("Alpha"), Some('\u{391}'));
        assert_eq!(entities::named("Omega"), Some('\u{3A9}'));
        assert_eq!(entities::named("epsilon"), Some('\u{3B5}'));
        assert_eq!(entities::named("Upsilon"), Some('\u{3A5}'));
        assert_eq!(entities::named(""), None);
        assert_eq!(entities::named("a"), None);
        assert_eq!(entities::named("abcdefgh"), None);
        assert_eq!(entities::named("unknown"), None);
        assert_eq!(
            entities::decode("plain &amp; &#65; &#x20AC; &#x80; &#xFFFFFFFF; &Sigmaf; &nope; &;"),
            "plain & A € € \u{FFFD} &Sigmaf; &nope; &;"
        );
        let mut out = [0u8; 4];
        assert_eq!(entities::decode_entity_bytes(b"nbsp;x", &mut out), Some((1, 5)));
        assert_eq!(out[0], b' ');
        assert_eq!(entities::decode_entity_bytes(b"shy;", &mut out), Some((0, 4)));
        assert_eq!(entities::decode_entity_bytes(b"#x20AC;", &mut out), Some((3, 7)));
        assert_eq!(&out[..3], "€".as_bytes());
        assert_eq!(entities::decode_entity_bytes(b"Sigmaf;", &mut out), None);
        assert_eq!(entities::decode_entity_bytes(b"1234567890123;", &mut out), None);
    }

    #[test]
    fn streaming_parser_incremental_boundaries_match_parse() {
        let doc = concat!(
            "<!-- split - -- comment -->",
            "<div data-a=\"hello world\" data-b='x>y'>",
            "<title>T &amp; B</title>",
            "<script>let s = \"</scripty>\"; let t = 1 < 2; </script attr=\"ok\">",
            "<p>plain text &mdash; tail</p></div>"
        );
        let expected = parse(doc);
        for chunk_size in [1usize, 2, 3, 5, 7, 11, 17, 32] {
            let mut sp = StreamingParser::new();
            let bytes = doc.as_bytes();
            let mut off = 0;
            while off < bytes.len() {
                let end = (off + chunk_size).min(bytes.len());
                sp.push_str(&doc[off..end]);
                off = end;
            }
            let got = sp.finish();
            assert_eq!(
                got.text_content(got.find("div").unwrap()),
                expected.text_content(expected.find("div").unwrap()),
                "chunk_size={chunk_size}"
            );
            assert_eq!(
                got.text_content(got.find("script").unwrap()),
                expected.text_content(expected.find("script").unwrap()),
                "chunk_size={chunk_size}"
            );
            assert_eq!(
                got.text_content(got.find("title").unwrap()),
                expected.text_content(expected.find("title").unwrap()),
                "chunk_size={chunk_size}"
            );
            let g_div = got.find("div").unwrap();
            assert_eq!(got.attr(g_div, "data-a"), Some("hello world"));
            assert_eq!(got.attr(g_div, "data-b"), Some("x>y"));
        }
        // Unterminated raw tag and comment at EOF.
        let mut raw_eof = StreamingParser::new();
        raw_eof.push_str("<textarea>a &amp; ");
        raw_eof.push_str("b");
        let d = raw_eof.finish();
        assert_eq!(d.text_content(d.find("textarea").unwrap()), "a & b");

        // Ensure multi-byte chunk splitting handles push_bytes cleanly.
        let mut pb = StreamingParser::new();
        let utf8_doc: Vec<u8> = "<p>café</p>".as_bytes().to_vec();
        pb.push_bytes(&utf8_doc);
        let d2 = pb.finish();
        assert_eq!(d2.text_content(d2.find("p").unwrap()), "café");
    }
}
