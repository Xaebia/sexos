// SPDX-License-Identifier: GPL-3.0-only
//! A forgiving HTML parser: a tokenizer plus a tree builder that follows the parts of
//! the HTML5 tree-construction rules ordinary pages lean on (implied `html`/`head`/
//! `body`, void elements, `<p>`/`<li>`/table cells closing themselves, raw text in
//! `script`/`style`/`textarea`/`title`, stray end tags ignored). It never fails: any
//! input becomes some tree.
use crate::dom::{Dom, Kind, NodeId};
use alloc::string::String;
use alloc::vec::Vec;

const VOID: &[&str] = &["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"];
const RAW: &[&str] = &["script", "style", "textarea", "title", "xmp", "noembed", "noframes"];
const HEAD_ONLY: &[&str] = &["base", "link", "meta", "title", "style", "script", "noscript"];
/// Start tags that close an open `<p>`.
const CLOSES_P: &[&str] = &[
    "address", "article", "aside", "blockquote", "details", "div", "dl", "fieldset", "figcaption", "figure", "footer",
    "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr", "main", "menu", "nav", "ol", "p", "pre",
    "section", "table", "ul", "li", "dd", "dt", "figure", "center", "dir", "summary", "search",
];

pub fn is_void(tag: &str) -> bool { VOID.contains(&tag) }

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
    let mut sp = StreamingParser::new();
    sp.push_str(src);
    sp.finish()
}

/// Incremental HTML parser supporting chunked HTTP streaming (`push_str` / `push_bytes`),
/// progressive DOM access (`dom()`), and preload discovery via [`crate::html5_tree_builder::PreloadScanner`].
pub struct StreamingParser {
    builder: Builder,
    pending: String,
    raw_tag: Option<String>,
    preloaded_end: usize,
}

impl Default for StreamingParser {
    fn default() -> Self { Self::new() }
}

impl StreamingParser {
    pub fn new() -> Self {
        Self {
            builder: Builder { dom: Dom::new(), stack: Vec::new(), head: None, body: None },
            pending: String::new(),
            raw_tag: None,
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
        if let Some(tag) = self.raw_tag.take() {
            if !self.pending.is_empty() {
                if let Some(&parent) = self.builder.stack.last() {
                    if tag == "textarea" || tag == "title" {
                        self.builder.dom.add_text(parent, &decode(&self.pending));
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
            if let Some(raw) = self.raw_tag.clone() {
                if let Some((close_start, close_end)) = find_close_complete(bytes, 0, &raw) {
                    let body = &rest[..close_start];
                    if !body.is_empty() {
                        if let Some(&parent) = self.builder.stack.last() {
                            if raw == "textarea" || raw == "title" {
                                self.builder.dom.add_text(parent, &decode(body));
                            } else {
                                self.builder.dom.add_text(parent, body);
                            }
                        }
                    }
                    self.builder.end(&raw);
                    self.raw_tag = None;
                    consumed += close_end;
                    continue;
                } else if eof {
                    if !rest.is_empty() {
                        if let Some(&parent) = self.builder.stack.last() {
                            if raw == "textarea" || raw == "title" {
                                self.builder.dom.add_text(parent, &decode(rest));
                            } else {
                                self.builder.dom.add_text(parent, rest);
                            }
                        }
                    }
                    self.builder.end(&raw);
                    self.raw_tag = None;
                    consumed += rest.len();
                    break;
                } else {
                    break;
                }
            }

            let mut i = 0;
            while i < bytes.len() && bytes[i] != b'<' { i += 1; }
            if i > 0 {
                self.builder.text(&rest[..i]);
                consumed += i;
                continue;
            }
            if bytes.is_empty() { break; }
            if bytes.len() == 1 {
                if eof { self.builder.text("<"); consumed += 1; }
                break;
            }
            let after = &bytes[1..];
            let starts_tag = after[0].is_ascii_alphabetic() || matches!(after[0], b'/' | b'!' | b'?');
            if !starts_tag {
                self.builder.text("<");
                consumed += 1;
                continue;
            }
            if after.starts_with(b"!--") {
                if let Some(end) = find(bytes, 4, b"-->") {
                    consumed += end + 3;
                    continue;
                } else if eof {
                    consumed += bytes.len();
                }
                break;
            } else if after[0] == b'!' || after[0] == b'?' {
                if let Some(end) = find(bytes, 1, b">") {
                    consumed += end + 1;
                    continue;
                } else if eof {
                    consumed += bytes.len();
                }
                break;
            } else if after[0] == b'/' {
                let (name, name_end) = tag_name(bytes, 2);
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
                let (name, name_end) = tag_name(bytes, 1);
                if !eof && !tag_has_closing_gt(bytes, name_end) {
                    break;
                }
                let (attrs, end, self_closing) = attributes(rest, name_end);
                consumed += end;
                if RAW.contains(&name.as_str()) {
                    self.builder.start(&name, attrs);
                    self.raw_tag = Some(name);
                } else {
                    let foreign = self_closing && (matches!(name.as_str(), "svg" | "math")
                        || self.builder.stack.iter().any(|&n| matches!(self.builder.dom.tag(n), Some("svg" | "math"))));
                    self.builder.start(&name, attrs);
                    if foreign { self.builder.end(&name); }
                }
            }
        }
        if consumed > 0 {
            self.pending.drain(..consumed);
        }
    }
}

fn tag_has_closing_gt(bytes: &[u8], mut i: usize) -> bool {
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        match quote {
            Some(q) => if bytes[i] == q { quote = None; },
            None => match bytes[i] {
                b'"' | b'\'' => quote = Some(bytes[i]),
                b'>' => return true,
                _ => {}
            }
        }
        i += 1;
    }
    false
}

/// Complete `</name ...>` end-tag span inside `bytes` when both `</name` and its `>` have arrived.
fn find_close_complete(bytes: &[u8], from: usize, name: &str) -> Option<(usize, usize)> {
    let n = name.len();
    let mut i = from;
    while i + 2 + n < bytes.len() {
        if bytes[i] == b'<' && bytes[i + 1] == b'/' && bytes[i + 2..i + 2 + n].eq_ignore_ascii_case(name.as_bytes()) {
            let after = bytes[i + 2 + n];
            if matches!(after, b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/') {
                if let Some(end) = find(bytes, i + 2 + n, b">") {
                    return Some((i, end + 1));
                }
                return None;
            }
        }
        i += 1;
    }
    None
}

fn find(hay: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from > hay.len() { return None; }
    hay[from..].windows(needle.len()).position(|w| w == needle).map(|p| p + from)
}

fn tag_name(bytes: &[u8], mut i: usize) -> (String, usize) {
    let mut name = String::new();
    while i < bytes.len() && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b'\x0c' | b'/' | b'>') {
        name.push(bytes[i].to_ascii_lowercase() as char);
        i += 1;
    }
    (name, i)
}

fn attributes(src: &str, mut i: usize) -> (Vec<(String, String)>, usize, bool) {
    let bytes = src.as_bytes();
    let mut attrs: Vec<(String, String)> = Vec::new();
    let mut self_closing = false;
    loop {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b'\x0c') { i += 1; }
        if i >= bytes.len() { return (attrs, i, self_closing); }
        match bytes[i] {
            b'>' => return (attrs, i + 1, self_closing),
            b'/' => { self_closing = true; i += 1; continue; }
            _ => {}
        }
        self_closing = false;
        let start = i;
        while i < bytes.len() && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b'\x0c' | b'/' | b'>' | b'=') { i += 1; }
        if i == start { i += 1; continue; }
        let name = src[start..i].to_ascii_lowercase();
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') { i += 1; }
        let mut value = String::new();
        if bytes.get(i) == Some(&b'=') {
            i += 1;
            while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') { i += 1; }
            match bytes.get(i) {
                Some(&q) if q == b'"' || q == b'\'' => {
                    let end = bytes[i + 1..].iter().position(|&c| c == q).map_or(bytes.len(), |p| p + i + 1);
                    value = decode(&src[i + 1..end]);
                    i = (end + 1).min(bytes.len());
                }
                _ => {
                    let start = i;
                    while i < bytes.len() && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b'>') { i += 1; }
                    value = decode(&src[start..i]);
                }
            }
        }
        if !attrs.iter().any(|(n, _)| *n == name) { attrs.push((name, value)); }
    }
}

struct Builder {
    dom: Dom,
    stack: Vec<NodeId>,
    head: Option<NodeId>,
    body: Option<NodeId>,
}

impl Builder {
    fn element(&mut self, parent: NodeId, tag: &str, attrs: Vec<(String, String)>) -> NodeId {
        self.dom.add(parent, Kind::Element { tag: String::from(tag), attrs })
    }

    fn html(&mut self) -> NodeId {
        if self.stack.is_empty() {
            let html = self.element(Dom::ROOT, "html", Vec::new());
            self.stack.push(html);
        }
        self.stack[0]
    }

    fn ensure_head(&mut self) -> NodeId {
        if let Some(h) = self.head { return h; }
        let html = self.html();
        let head = self.element(html, "head", Vec::new());
        self.head = Some(head);
        head
    }

    fn ensure_body(&mut self) -> NodeId {
        if let Some(b) = self.body { return b; }
        self.ensure_head();
        let html = self.html();
        let body = self.element(html, "body", Vec::new());
        self.body = Some(body);
        self.stack.truncate(1);
        self.stack.push(body);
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
        self.dom.add_text(parent, &decode(raw));
    }

    fn open(&self, tag: &str) -> Option<usize> {
        self.stack.iter().rposition(|&n| self.dom.tag(n) == Some(tag))
    }

    /// Closes `tag` if it is open without crossing one of `barriers`.
    fn close_within(&mut self, tag: &str, barriers: &[&str]) {
        for pos in (0..self.stack.len()).rev() {
            let t = self.dom.tag(self.stack[pos]).unwrap_or("");
            if t == tag { self.stack.truncate(pos); return; }
            if barriers.contains(&t) { return; }
        }
    }

    fn start(&mut self, tag: &str, attrs: Vec<(String, String)>) {
        self.dom.invalidate_queries();
        match tag {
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
        if self.body.is_none() && HEAD_ONLY.contains(&tag) {
            let head = self.ensure_head();
            let id = self.element(head, tag, attrs);
            if !is_void(tag) { self.stack.truncate(1); self.stack.push(head); self.stack.push(id); }
            return;
        }
        if self.body.is_none() { self.ensure_body(); }
        // Head-only elements after the body has started (common) still go in place.
        if self.stack.len() >= 2 && self.dom.tag(self.stack[self.stack.len() - 1]) == Some("head") { self.stack.pop(); self.ensure_body(); }
        const BLOCK_BARRIERS: &[&str] = &["table", "td", "th", "button", "object", "body"];
        if CLOSES_P.contains(&tag) { self.close_within("p", BLOCK_BARRIERS); }
        match tag {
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
                    let tbody = self.element(parent, "tbody", Vec::new());
                    self.stack.push(tbody);
                }
                if matches!(self.current_tag(), Some("tbody" | "thead" | "tfoot")) {
                    let parent = *self.stack.last().unwrap();
                    let tr = self.element(parent, "tr", Vec::new());
                    self.stack.push(tr);
                }
            }
            "thead" | "tbody" | "tfoot" => {
                for t in ["td", "th", "tr", "thead", "tbody", "tfoot"] { self.close_within(t, &["table"]); }
            }
            "a" => { self.close_within("a", &["body", "td", "th", "table"]); }
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                if matches!(self.current_tag(), Some("h1" | "h2" | "h3" | "h4" | "h5" | "h6")) { self.stack.pop(); }
            }
            _ => {}
        }
        if tag == "tr" && matches!(self.current_tag(), Some("table")) {
            let parent = *self.stack.last().unwrap();
            let tbody = self.element(parent, "tbody", Vec::new());
            self.stack.push(tbody);
        }
        let parent = *self.stack.last().unwrap();
        let id = self.element(parent, tag, attrs);
        if !is_void(tag) { self.stack.push(id); }
    }

    fn end(&mut self, tag: &str) {
        match tag {
            "html" | "body" | "head" => {
                if tag == "head" && self.body.is_none() && self.current_tag() == Some("head") { self.stack.pop(); }
                return;
            }
            "br" => { self.start("br", Vec::new()); return; }
            "p" if self.open("p").is_none() => { self.start("p", Vec::new()); }
            _ => {}
        }
        if let Some(pos) = self.open(tag) {
            if pos >= 1 { self.stack.truncate(pos); }
        }
        if self.stack.is_empty() { self.html(); }
    }
}

pub use crate::entities::decode;

