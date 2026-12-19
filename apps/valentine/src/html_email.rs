// SPDX-License-Identifier: GPL-3.0-only
//! Safe, sanitized HTML email rendering via `sex-html` into Weft widgets.
//!
//! Security & privacy invariants:
//! - Strips executable/active subtrees (`script`, `iframe`, `object`, `embed`, `form`, `svg`, `math`).
//! - Strips all `on*` event attributes, `javascript:`/`vbscript:`/`data:` links, and CSS `url(...)`/`@import`.
//! - Never loads remote `<img>` resources (prevents tracking pixels); renders `[Image blocked]` placeholder.
//! - Computes CSS cascade via `sex_html::styles` and maps headings, paragraphs, emphasis, colors,
//!   blockquotes, lists, rules, code blocks, tables, and safe links to Weft widgets.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use sex_html::dom::{Dom, Kind, NodeId};
use sex_html::style::{Display, Style};
use weft::{ButtonStyle, Color, Fill, FontStyle, Id, Layout, TextStyle, Ui};

const MAX_DEPTH: usize = 32;
const MAX_WIDGETS: usize = 260;

/// Returns `true` if `tag` and its entire subtree must be dropped during sanitization.
fn is_forbidden_tag(tag: &str) -> bool {
    matches!(
        tag,
        "script"
            | "noscript"
            | "iframe"
            | "frame"
            | "frameset"
            | "object"
            | "embed"
            | "applet"
            | "base"
            | "meta"
            | "link"
            | "form"
            | "input"
            | "button"
            | "textarea"
            | "select"
            | "option"
            | "svg"
            | "math"
            | "audio"
            | "video"
            | "source"
            | "track"
            | "canvas"
            | "template"
            | "title"
            | "head"
    )
}

/// Keeps only `http://`, `https://`, `mailto:`, and `#fragment` URLs.
pub fn sanitize_href(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with('#')
        || lower.starts_with("https://")
        || lower.starts_with("http://")
        || lower.starts_with("mailto:")
    {
        Some(trimmed.to_string())
    } else {
        None
    }
}

/// Strips `@import`, `url(...)`, `expression(...)`, `behavior:`, `-moz-binding` from CSS.
pub fn sanitize_css(css: &str) -> String {
    let mut out = String::with_capacity(css.len());
    for part in css.split(';') {
        let lower = part.to_ascii_lowercase();
        if lower.contains("url(")
            || lower.contains("@import")
            || lower.contains("expression(")
            || lower.contains("behavior:")
            || lower.contains("-moz-binding")
        {
            continue;
        }
        if !out.is_empty() {
            out.push(';');
        }
        out.push_str(part);
    }
    out
}

/// Parses `raw_html` via `sex_html` and produces a sanitized `Dom` safe for offline rendering.
pub fn sanitize_email_dom(raw_html: &str) -> Dom {
    let parsed = sex_html::parse::parse(raw_html);
    let mut clean = Dom::new();
    for &child in &parsed.nodes[Dom::ROOT].children {
        copy_sanitized(&parsed, child, &mut clean, Dom::ROOT, 0);
    }
    clean
}

fn copy_sanitized(src: &Dom, node: NodeId, dst: &mut Dom, parent: NodeId, depth: usize) {
    if depth > MAX_DEPTH || dst.nodes.len() > 8192 {
        return;
    }
    match &src.nodes[node].kind {
        Kind::Document => {
            for &c in &src.nodes[node].children {
                copy_sanitized(src, c, dst, parent, depth + 1);
            }
        }
        Kind::Text(t) => {
            dst.add_text(parent, t);
        }
        Kind::Element { tag, attrs } => {
            let tag_l = tag.to_ascii_lowercase();
            if tag_l == "style" {
                let css_text = sanitize_css(&src.text_content(node));
                if !css_text.trim().is_empty() {
                    let s_id = dst.add(
                        parent,
                        Kind::Element {
                            tag: String::from("style"),
                            attrs: Vec::new(),
                        },
                    );
                    dst.add_text(s_id, &css_text);
                }
                return;
            }
            if is_forbidden_tag(&tag_l) {
                return;
            }
            let mut clean_attrs: Vec<(String, String)> = Vec::new();
            for (k, v) in attrs {
                let kl = k.to_ascii_lowercase();
                if kl.starts_with("on")
                    || matches!(
                        kl.as_str(),
                        "srcdoc" | "formaction" | "ping" | "integrity" | "poster" | "background" | "srcset"
                    )
                {
                    continue;
                }
                match kl.as_str() {
                    "href" | "xlink:href" => {
                        if let Some(safe) = sanitize_href(v) {
                            clean_attrs.push((String::from("href"), safe));
                        }
                    }
                    "src" => {
                        // Never allow remote fetches or active schemes in email images.
                        let vl = v.trim().to_ascii_lowercase();
                        if vl.starts_with("cid:") {
                            clean_attrs.push((String::from("data-cid"), v.trim().to_string()));
                        } else if !v.trim().is_empty() {
                            clean_attrs.push((String::from("data-blocked-src"), v.trim().to_string()));
                        }
                    }
                    "style" => {
                        let safe_css = sanitize_css(v);
                        if !safe_css.trim().is_empty() {
                            clean_attrs.push((String::from("style"), safe_css));
                        }
                    }
                    "alt" | "title" | "align" | "colspan" | "rowspan" | "class" | "id" | "start" => {
                        clean_attrs.push((kl, v.clone()));
                    }
                    _ => {}
                }
            }
            let dst_id = dst.add(
                parent,
                Kind::Element {
                    tag: tag_l,
                    attrs: clean_attrs,
                },
            );
            for &c in &src.nodes[node].children {
                copy_sanitized(src, c, dst, dst_id, depth + 1);
            }
        }
    }
}

/// Renders a sanitized HTML email using `sex_html` DOM + computed CSS `Style`s into `Ui`
/// under `body_id`. Returns clickable link buttons `(button_id, safe_href)`.
pub fn render_html_email(raw_html: &str, ui: &mut Ui, body_id: Id) -> Vec<(Id, String)> {
    let dom = sanitize_email_dom(raw_html);
    let styles = sex_html::styles(&dom, &[], 640, 800);
    let mut ctx = RenderCtx {
        dom: &dom,
        styles: &styles,
        ui,
        links: Vec::new(),
        widgets: 0,
        ol_counter: 0,
    };
    let mut inline_buf = String::new();
    for &c in &dom.nodes[Dom::ROOT].children {
        ctx.walk(c, body_id, &mut inline_buf, 0);
    }
    ctx.flush_inline(body_id, &mut inline_buf, None, None);
    if ctx.widgets == 0 {
        let plain = sex_mail::store::strip_html(raw_html);
        if !plain.trim().is_empty() {
            ctx.ui.paragraph(body_id, plain.trim());
        }
    }
    ctx.links
}

struct RenderCtx<'a> {
    dom: &'a Dom,
    styles: &'a [Option<Style>],
    ui: &'a mut Ui,
    links: Vec<(Id, String)>,
    widgets: usize,
    ol_counter: usize,
}

impl<'a> RenderCtx<'a> {
    fn at_limit(&self) -> bool {
        self.widgets >= MAX_WIDGETS
    }

    fn style_of(&self, id: NodeId) -> Option<&Style> {
        self.styles.get(id).and_then(|s| s.as_ref())
    }

    fn emphasis_for(&self, id: NodeId, tag: &str) -> Option<FontStyle> {
        let s = self.style_of(id);
        let bold = s.is_some_and(|st| st.bold) || matches!(tag, "b" | "strong" | "th" | "h1" | "h2" | "h3");
        let italic = s.is_some_and(|st| st.italic) || matches!(tag, "i" | "em" | "cite");
        match (bold, italic) {
            (true, true) => Some(FontStyle::BOLD_ITALIC),
            (true, false) => Some(FontStyle::BOLD),
            (false, true) => Some(FontStyle::ITALIC),
            (false, false) => None,
        }
    }

    fn readable_color(&self, id: NodeId) -> Option<Color> {
        let s = self.style_of(id)?;
        let rgb = s.color & 0x00FF_FFFF;
        // Skip default black/white CSS text colors so dark/light Weft theme stays readable,
        // unless the author picked a distinct accent/semantic color.
        if rgb == 0x0000_0000 || rgb == 0x00FF_FFFF {
            return None;
        }
        let r = ((rgb >> 16) & 0xFF) as u32;
        let g = ((rgb >> 8) & 0xFF) as u32;
        let b = (rgb & 0xFF) as u32;
        // Perceived luminance: avoid unreadable dark-on-dark colors on dark theme.
        let luma = (r * 299 + g * 587 + b * 114) / 1000;
        if luma < 70 {
            return None;
        }
        Some(Color::hex(rgb))
    }

    fn flush_inline(&mut self, parent: Id, buf: &mut String, color: Option<Color>, emph: Option<FontStyle>) {
        let text = collapse_ws(buf);
        buf.clear();
        if text.is_empty() || self.at_limit() {
            return;
        }
        let p = self.ui.paragraph(parent, &text);
        if let Some(c) = color {
            self.ui.set_color(p, Some(c));
        }
        if let Some(e) = emph {
            self.ui.set_emphasis(p, Some(e));
        }
        self.widgets += 1;
    }

    fn walk(&mut self, node: NodeId, parent: Id, inline: &mut String, depth: usize) {
        if depth > MAX_DEPTH || self.at_limit() {
            return;
        }
        match &self.dom.nodes[node].kind {
            Kind::Document => {
                for &c in &self.dom.nodes[node].children {
                    self.walk(c, parent, inline, depth + 1);
                }
            }
            Kind::Text(t) => {
                inline.push_str(t);
            }
            Kind::Element { tag, .. } => {
                if self.style_of(node).is_some_and(|s| s.display == Display::None) {
                    return;
                }
                let tag = tag.as_str();
                match tag {
                    "style" => {}
                    "br" => inline.push('\n'),
                    "hr" => {
                        self.flush_inline(parent, inline, None, None);
                        if !self.at_limit() {
                            self.ui.separator(parent);
                            self.widgets += 1;
                        }
                    }
                    "img" => {
                        self.flush_inline(parent, inline, None, None);
                        if !self.at_limit() {
                            let alt = self.dom.attr(node, "alt").unwrap_or("").trim();
                            let label = if let Some(cid) = self.dom.attr(node, "data-cid") {
                                if alt.is_empty() { format!("[Inline image: {cid}]") } else { format!("[Inline image: {alt}]") }
                            } else if alt.is_empty() {
                                String::from("[Image blocked]")
                            } else {
                                format!("[Image blocked: {alt}]")
                            };
                            let cap = self.ui.text(parent, &label, TextStyle::Caption);
                            self.ui.set_color(cap, Some(Color::hex(0x8A8580)));
                            self.widgets += 1;
                        }
                    }
                    "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                        self.flush_inline(parent, inline, None, None);
                        let text = collapse_ws(&self.dom.text_content(node));
                        if !text.is_empty() && !self.at_limit() {
                            let ts = if matches!(tag, "h1" | "h2") { TextStyle::Title } else { TextStyle::Heading };
                            let h = self.ui.text(parent, &text, ts);
                            self.ui.set_emphasis(h, Some(FontStyle::BOLD));
                            if let Some(c) = self.readable_color(node) {
                                self.ui.set_color(h, Some(c));
                            }
                            self.widgets += 1;
                        }
                    }
                    "blockquote" => {
                        self.flush_inline(parent, inline, None, None);
                        if !self.at_limit() {
                            let card = self.ui.card(parent, Layout::column().gap(4.0).padding(10.0).fill_width());
                            let mut inner = String::new();
                            for &c in &self.dom.nodes[node].children {
                                self.walk(c, card, &mut inner, depth + 1);
                            }
                            self.flush_inline(card, &mut inner, Some(Color::hex(0x9E9993)), None);
                            self.widgets += 1;
                        }
                    }
                    "pre" => {
                        self.flush_inline(parent, inline, None, None);
                        let raw = self.dom.text_content(node);
                        let trimmed = raw.trim_matches('\n');
                        if !trimmed.is_empty() && !self.at_limit() {
                            let panel = self.ui.panel(parent, Fill::Surface, Layout::column().padding(10.0).fill_width());
                            let p = self.ui.paragraph(panel, trimmed);
                            self.ui.set_color(p, Some(Color::hex(0xD6D3CE)));
                            self.widgets += 2;
                        }
                    }
                    "ul" | "ol" => {
                        self.flush_inline(parent, inline, None, None);
                        let prev = self.ol_counter;
                        self.ol_counter = if tag == "ol" {
                            self.dom.attr(node, "start").and_then(|s| s.parse().ok()).unwrap_or(1)
                        } else {
                            0
                        };
                        for &c in &self.dom.nodes[node].children {
                            self.walk(c, parent, inline, depth + 1);
                        }
                        self.flush_inline(parent, inline, None, None);
                        self.ol_counter = prev;
                    }
                    "li" => {
                        self.flush_inline(parent, inline, None, None);
                        if !self.at_limit() {
                            let bullet = if self.ol_counter > 0 {
                                let n = self.ol_counter;
                                self.ol_counter += 1;
                                format!("{n}.")
                            } else {
                                String::from("•")
                            };
                            let row = self.ui.group(parent, Layout::row().gap(6.0).fill_width());
                            let b = self.ui.text(row, &bullet, TextStyle::Body);
                            self.ui.set_color(b, Some(Color::hex(0x8A8580)));
                            let col = self.ui.group(row, Layout::column().gap(2.0).grow(1.0));
                            let mut inner = String::new();
                            for &c in &self.dom.nodes[node].children {
                                self.walk(c, col, &mut inner, depth + 1);
                            }
                            self.flush_inline(col, &mut inner, None, None);
                            self.widgets += 1;
                        }
                    }
                    "tr" => {
                        self.flush_inline(parent, inline, None, None);
                        if !self.at_limit() {
                            let row = self.ui.group(parent, Layout::row().gap(10.0).fill_width());
                            for &c in &self.dom.nodes[node].children {
                                self.walk(c, row, inline, depth + 1);
                            }
                            self.flush_inline(row, inline, None, None);
                            self.widgets += 1;
                        }
                    }
                    "td" | "th" => {
                        self.flush_inline(parent, inline, None, None);
                        if !self.at_limit() {
                            let cell = self.ui.group(parent, Layout::column().gap(2.0).grow(1.0));
                            let mut inner = String::new();
                            for &c in &self.dom.nodes[node].children {
                                self.walk(c, cell, &mut inner, depth + 1);
                            }
                            let emph = if tag == "th" { Some(FontStyle::BOLD) } else { None };
                            self.flush_inline(cell, &mut inner, None, emph);
                        }
                    }
                    "a" => {
                        if let Some(href) = self.dom.attr(node, "href").map(String::from) {
                            let label = collapse_ws(&self.dom.text_content(node));
                            let shown = if label.is_empty() { href.clone() } else { label };
                            self.flush_inline(parent, inline, None, None);
                            if !self.at_limit() {
                                let btn = self.ui.button(parent, &format!("{shown}  ↗"));
                                self.ui.set_button_style(btn, ButtonStyle::Flat);
                                self.ui.set_tooltip(btn, &href);
                                self.links.push((btn, href));
                                self.widgets += 1;
                            }
                        } else {
                            for &c in &self.dom.nodes[node].children {
                                self.walk(c, parent, inline, depth + 1);
                            }
                        }
                    }
                    "p" | "div" | "section" | "article" | "header" | "footer" | "main" | "aside" | "table" | "tbody" | "thead" | "tfoot" => {
                        self.flush_inline(parent, inline, None, None);
                        let color = self.readable_color(node);
                        let emph = self.emphasis_for(node, tag);
                        let mut inner = String::new();
                        for &c in &self.dom.nodes[node].children {
                            self.walk(c, parent, &mut inner, depth + 1);
                        }
                        self.flush_inline(parent, &mut inner, color, emph);
                    }
                    "b" | "strong" | "i" | "em" | "u" | "s" | "del" | "span" | "code" | "font" => {
                        let color = self.readable_color(node);
                        let emph = self.emphasis_for(node, tag);
                        if color.is_some() || emph.is_some() {
                            self.flush_inline(parent, inline, None, None);
                            let mut inner = String::new();
                            for &c in &self.dom.nodes[node].children {
                                self.walk(c, parent, &mut inner, depth + 1);
                            }
                            self.flush_inline(parent, &mut inner, color, emph);
                        } else {
                            for &c in &self.dom.nodes[node].children {
                                self.walk(c, parent, inline, depth + 1);
                            }
                        }
                    }
                    _ => {
                        for &c in &self.dom.nodes[node].children {
                            self.walk(c, parent, inline, depth + 1);
                        }
                    }
                }
            }
        }
    }
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_space = true;
    let mut nl_run = 0u8;
    for c in s.chars() {
        if c == '\n' {
            if nl_run < 2 && !out.is_empty() {
                out.push('\n');
                nl_run += 1;
            }
            last_space = true;
        } else if c.is_whitespace() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else {
            out.push(c);
            last_space = false;
            nl_run = 0;
        }
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use weft::{Strings, Theme};

    #[test]
    fn sanitizer_strips_scripts_events_and_remote_images() {
        let dirty = r#"
            <html><head><script>alert(1)</script><style>body{background:url(https://evil/track.png);color:#38bdf8}</style></head>
            <body>
                <h1 onclick="steal()">Monthly Report</h1>
                <p>Hello <b>Ada</b>, click <a href="javascript:alert(2)">bad</a> or <a href="https://sexos.org/docs">docs</a>.</p>
                <img src="https://tracker.example/pixel.gif" alt="Logo">
                <iframe src="https://evil.example/frame"></iframe>
            </body></html>
        "#;
        let dom = sanitize_email_dom(dirty);
        for n in dom.descendants(Dom::ROOT) {
            if let Some(tag) = dom.tag(n) {
                assert!(!is_forbidden_tag(tag), "forbidden tag {tag} survived");
            }
            if let Kind::Element { attrs, .. } = &dom.nodes[n].kind {
                for (k, v) in attrs {
                    assert!(!k.starts_with("on"), "event attr {k} survived");
                    assert!(!v.to_ascii_lowercase().contains("javascript:"), "js url survived");
                }
            }
        }

        let mut ui = Ui::new(800, 600, Theme::dark(), Strings::new("en"));
        let root = ui.root();
        let body = ui.group(root, Layout::column());
        let links = render_html_email(dirty, &mut ui, body);
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].1, "https://sexos.org/docs");
    }
}
