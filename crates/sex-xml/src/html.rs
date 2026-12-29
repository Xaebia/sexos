// SPDX-License-Identifier: GPL-3.0-only
//! HTML as plain text in blocks: paragraphs, headings, list items, quotes and
//! preformatted runs, white space collapsed outside `pre`. Enough for a reader that
//! reflows text itself; layout, styles and scripts are ignored.
use crate::{parse, Child, Node};
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Para,
    /// `h1` is 1 ... `h6` is 6.
    Heading(u8),
    Item,
    Quote,
    Pre,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub kind: Kind,
    pub text: String,
}

const SKIP: &[&str] = &["head", "script", "style", "title", "noscript", "template", "svg", "math", "iframe", "object"];
const BLOCK: &[&str] = &["p", "div", "section", "article", "aside", "header", "footer", "main", "nav", "figure", "figcaption",
    "table", "tr", "ul", "ol", "dl", "dt", "dd", "form", "fieldset", "address", "center", "body", "html", "hr", "caption", "details", "summary"];

struct Walk { blocks: Vec<Block>, cur: String, kind: Kind, space: bool }

impl Walk {
    fn flush(&mut self) {
        let text = if self.kind == Kind::Pre { String::from(self.cur.trim_end_matches(['\n', ' '])) } else { String::from(self.cur.trim_end()) };
        if !text.trim().is_empty() { self.blocks.push(Block { kind: self.kind, text }); }
        self.cur.clear();
        self.space = false;
    }
    fn text(&mut self, t: &str) {
        if self.kind == Kind::Pre { self.cur.push_str(t); return; }
        for c in t.chars() {
            if c.is_whitespace() && c != '\u{A0}' {
                self.space = true;
            } else {
                if self.space && !self.cur.is_empty() { self.cur.push(' '); }
                self.space = false;
                self.cur.push(if c == '\u{A0}' { ' ' } else { c });
            }
        }
    }
}

/// The blocks of text in an HTML document or fragment.
pub fn blocks(html: &str) -> Vec<Block> { blocks_of(&parse(html)) }

/// The blocks of text under an already parsed node.
pub fn blocks_of(root: &Node) -> Vec<Block> {
    enum Frame<'a> {
        Child(&'a Child),
        Exit(Kind),
    }
    let mut w = Walk { blocks: Vec::new(), cur: String::new(), kind: Kind::Para, space: false };
    let mut stack: Vec<Frame<'_>> = root.children.iter().rev().map(Frame::Child).collect();
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Exit(outer) => {
                w.flush();
                w.kind = outer;
            }
            Frame::Child(Child::Text(t)) => w.text(t),
            Frame::Child(Child::Element(n)) => {
                let name = crate::local(&n.name);
                if SKIP.iter().any(|s| s.eq_ignore_ascii_case(name)) { continue; }
                let kind = if name.len() == 2
                    && matches!(name.as_bytes()[0], b'h' | b'H')
                    && (b'1'..=b'6').contains(&name.as_bytes()[1])
                {
                    Some(Kind::Heading(name.as_bytes()[1] - b'0'))
                } else if name.eq_ignore_ascii_case("li") {
                    Some(Kind::Item)
                } else if name.eq_ignore_ascii_case("blockquote") {
                    Some(Kind::Quote)
                } else if name.eq_ignore_ascii_case("pre") {
                    Some(Kind::Pre)
                } else if BLOCK.iter().any(|s| s.eq_ignore_ascii_case(name)) {
                    Some(Kind::Para)
                } else {
                    None
                };
                if name.eq_ignore_ascii_case("br") {
                    w.flush();
                    continue;
                } else if name.eq_ignore_ascii_case("img") || name.eq_ignore_ascii_case("image") {
                    if let Some(alt) = n.attr("alt").filter(|a| !a.trim().is_empty()) {
                        w.space = true;
                        w.text("[");
                        w.cur.push_str(alt.trim());
                        w.cur.push(']');
                    }
                    continue;
                }
                let outer = w.kind;
                if let Some(k) = kind {
                    w.flush();
                    // A paragraph inside a quote or list item stays a quote or item.
                    w.kind = if k == Kind::Para && outer != Kind::Para { outer } else { k };
                }
                if (name.eq_ignore_ascii_case("td") || name.eq_ignore_ascii_case("th")) && !w.cur.is_empty() {
                    w.cur.push_str("  ");
                }
                if kind.is_some() {
                    stack.push(Frame::Exit(outer));
                }
                for c in n.children.iter().rev() {
                    stack.push(Frame::Child(c));
                }
            }
        }
    }
    w.flush();
    w.blocks
}

/// The document as plain text, blocks separated by blank lines.
pub fn to_text(html: &str) -> String {
    let mut out = String::new();
    for b in blocks(html) {
        if !out.is_empty() { out.push_str("\n\n"); }
        if b.kind == Kind::Item { out.push_str("* "); }
        out.push_str(&b.text);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paragraphs_headings_lists() {
        let b = blocks("<html><head><title>x</title><style>p{}</style></head><body><h2>Chapter  One</h2><p>Hello <em>big</em>\n world.</p><ul><li><p>a</p></li><li>b</li></ul><pre>  x\n  y\n</pre><p>a<br/>b <img alt='cat' src='c.png'/></p></body></html>");
        let got: Vec<(Kind, &str)> = b.iter().map(|b| (b.kind, b.text.as_str())).collect();
        assert_eq!(got, [
            (Kind::Heading(2), "Chapter One"), (Kind::Para, "Hello big world."), (Kind::Item, "a"), (Kind::Item, "b"),
            (Kind::Pre, "  x\n  y"), (Kind::Para, "a"), (Kind::Para, "b [cat]"),
        ]);
    }

    #[test]
    fn soup_to_text() {
        assert_eq!(to_text("Some <b>bold</b> &amp; <a href=x>linked</a> text<p>Next&nbsp;one"), "Some bold & linked text\n\nNext one");
    }
}
