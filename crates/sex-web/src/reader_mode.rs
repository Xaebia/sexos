// SPDX-License-Identifier: GPL-3.0-only
//! Reader Mode article extractor (`#![no_std]` + `alloc`).
//!
//! Parses arbitrary HTML via [`sex_html::parse::parse`], strips navigation, chrome,
//! scripts, styles, hidden subtrees, and ad/sidebar boilerplate, scores candidate
//! content containers by text density, paragraph count, link density, and semantic
//! cues, and emits clean structured [`ReaderBlock`]s with an estimated reading time.

use alloc::string::String;
use alloc::vec::Vec;
use sex_html::dom::{Dom, Kind, NodeId};

/// Structured block inside an extracted reader article.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReaderBlock {
    /// Article title (emitted at most once at the start of `blocks`).
    Title(String),
    /// Section heading (`level` in `1..=6`).
    Heading { level: u8, text: String },
    /// Body paragraph.
    Paragraph(String),
    /// Block quotation.
    Quote(String),
    /// Preformatted code block (internal newlines and indentation preserved).
    Code(String),
    /// List item text.
    ListItem(String),
}

/// Clean reader-mode representation of an HTML article.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReaderArticle {
    /// Extracted article title.
    pub title: String,
    /// Optional author / byline if detected in metadata or article chrome.
    pub byline: Option<String>,
    /// Ordered structured content blocks.
    pub blocks: Vec<ReaderBlock>,
    /// Total word count across extracted content blocks (excluding duplicate title).
    pub word_count: usize,
    /// Estimated reading time in whole minutes (at ~225 words/minute, minimum 1).
    pub reading_time_min: u32,
}

/// Substring hints for multi-word boilerplate class/id names.
const BAD_SUBSTRINGS: &[&[u8]] = &[
    b"side-bar",
    b"ad-slot",
    b"ad-unit",
    b"ad-container",
    b"ad-banner",
    b"cookie-banner",
    b"social-share",
    b"related-posts",
];

/// Minimum body words required to treat a document as a readable article.
const MIN_ARTICLE_WORDS: usize = 30;
/// Assumed reading speed in words per minute (Safari/standard reader baseline).
const WORDS_PER_MINUTE: usize = 225;

/// Associative monoid for computing normalized-whitespace byte length and comma count
/// of concatenated text descendants in a single bottom-up pass without allocating.
#[derive(Clone, Copy, Default)]
struct WsSummary {
    len: usize,
    commas: usize,
    starts_ws: bool,
    ends_ws: bool,
    any_ws: bool,
}

impl WsSummary {
    #[inline]
    fn from_str(s: &str) -> Self {
        if s.is_ascii() {
            let mut len = 0usize;
            let mut commas = 0usize;
            let mut starts_ws = false;
            let mut in_ws = false;
            let mut any_ws = false;
            let mut started = false;
            for &b in s.as_bytes() {
                if b == b' ' || (0x09..=0x0D).contains(&b) {
                    any_ws = true;
                    if !started {
                        starts_ws = true;
                    }
                    in_ws = true;
                } else {
                    if started && in_ws {
                        len += 1;
                    }
                    started = true;
                    in_ws = false;
                    len += 1;
                    if b == b',' {
                        commas += 1;
                    }
                }
            }
            return Self {
                len,
                commas,
                starts_ws,
                ends_ws: in_ws,
                any_ws,
            };
        }

        let mut len = 0usize;
        let mut commas = 0usize;
        let mut starts_ws = false;
        let mut in_ws = false;
        let mut any_ws = false;
        let mut started = false;
        for ch in s.chars() {
            if ch.is_whitespace() {
                any_ws = true;
                if !started {
                    starts_ws = true;
                }
                in_ws = true;
            } else {
                if started && in_ws {
                    len += 1;
                }
                started = true;
                in_ws = false;
                len += ch.len_utf8();
                if ch == ',' {
                    commas += 1;
                }
            }
        }
        Self {
            len,
            commas,
            starts_ws,
            ends_ws: in_ws,
            any_ws,
        }
    }

    #[inline]
    fn combine(self, rhs: Self) -> Self {
        if self.len == 0 {
            if rhs.len == 0 {
                let any_ws = self.any_ws || rhs.any_ws;
                return Self {
                    len: 0,
                    commas: 0,
                    starts_ws: any_ws,
                    ends_ws: any_ws,
                    any_ws,
                };
            }
            return Self {
                len: rhs.len,
                commas: rhs.commas,
                starts_ws: self.any_ws || rhs.starts_ws,
                ends_ws: rhs.ends_ws,
                any_ws: self.any_ws || rhs.any_ws,
            };
        }
        if rhs.len == 0 {
            return Self {
                len: self.len,
                commas: self.commas,
                starts_ws: self.starts_ws,
                ends_ws: self.ends_ws || rhs.any_ws,
                any_ws: self.any_ws || rhs.any_ws,
            };
        }
        let gap = usize::from(self.ends_ws || rhs.starts_ws);
        Self {
            len: self.len + gap + rhs.len,
            commas: self.commas + rhs.commas,
            starts_ws: self.starts_ws,
            ends_ws: rhs.ends_ws,
            any_ws: self.any_ws || rhs.any_ws,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct SubtreeMetrics {
    text_chars: usize,
    link_chars: usize,
    tag_count: usize,
}

/// Extracts a clean structured [`ReaderArticle`] from raw `html`, or `None` if the
/// document does not contain a readable article (e.g. navigation-only, stub, or empty).
pub fn extract_reader_article(html: &str) -> Option<ReaderArticle> {
    if html.trim().is_empty() {
        return None;
    }
    let dom = sex_html::parse::parse(html);
    extract_reader_article_from_dom(&dom)
}

/// Extracts a [`ReaderArticle`] from an already-parsed [`sex_html::dom::Dom`].
pub fn extract_reader_article_from_dom(dom: &Dom) -> Option<ReaderArticle> {
    let all = dom.descendants(Dom::ROOT);
    if all.is_empty() {
        return None;
    }

    let n_nodes = dom.nodes.len();
    // Bit 0: self is boilerplate
    // Bit 1: self or an element ancestor is boilerplate
    // Bit 2: self or an ancestor is a non-boilerplate prose tag (p|blockquote|pre|td|li)
    let mut bp_flags = alloc::vec![0u8; n_nodes];

    // Pass 1 (pre-order top-down): compute boilerplate + prose-ancestor flags once per node.
    for &n in &all {
        let self_bp = is_boilerplate_node(dom, n);
        let p_flags = element_parent(dom, n).map_or(0, |p| bp_flags[p]);
        let inside_bp = self_bp || (p_flags & 2) != 0;
        let is_prose_root = !inside_bp
            && matches!(dom.tag(n), Some("p" | "blockquote" | "pre" | "td" | "li"));
        let need_ws = is_prose_root || (p_flags & 4) != 0;
        bp_flags[n] = u8::from(self_bp) | (u8::from(inside_bp) << 1) | (u8::from(need_ws) << 2);
    }

    // Pass 2 (post-order bottom-up): aggregate raw text summaries + non-boilerplate metrics
    // in a single linear pass over the DOM (O(N) total instead of O(depth * N)).
    let mut ws = alloc::vec![WsSummary::default(); n_nodes];
    let mut metrics = alloc::vec![SubtreeMetrics::default(); n_nodes];

    for &n in all.iter().rev() {
        let flags = bp_flags[n];
        let need_ws = (flags & 4) != 0;
        let inside_bp = (flags & 2) != 0;
        if inside_bp && !need_ws {
            // Pure boilerplate outside any prose tag contributes (0, 0, 0) and needs no ws summary.
            continue;
        }
        match &dom.nodes[n].kind {
            Kind::Text(t) => {
                let s = WsSummary::from_str(t);
                if need_ws {
                    ws[n] = s;
                }
                if !inside_bp {
                    metrics[n] = SubtreeMetrics {
                        text_chars: s.len,
                        link_chars: 0,
                        tag_count: 0,
                    };
                }
            }
            Kind::Element { tag, .. } => {
                let self_bp = (flags & 1) != 0;
                if self_bp {
                    if need_ws {
                        let mut acc_ws = WsSummary::default();
                        for &c in &dom.nodes[n].children {
                            acc_ws = acc_ws.combine(ws[c]);
                        }
                        ws[n] = acc_ws;
                    }
                    // Boilerplate subtrees contribute (0, 0, 0) to container metrics.
                } else {
                    let mut acc_ws = WsSummary::default();
                    let mut text_chars = 0usize;
                    let mut link_chars = 0usize;
                    let mut tag_count = 1usize;
                    for &c in &dom.nodes[n].children {
                        if need_ws {
                            acc_ws = acc_ws.combine(ws[c]);
                        }
                        let cm = metrics[c];
                        text_chars += cm.text_chars;
                        link_chars += cm.link_chars;
                        tag_count += cm.tag_count;
                    }
                    if need_ws {
                        ws[n] = acc_ws;
                    }
                    if tag == "a" {
                        link_chars = text_chars;
                    }
                    metrics[n] = SubtreeMetrics {
                        text_chars,
                        link_chars,
                        tag_count,
                    };
                }
            }
            Kind::Document => {
                let mut text_chars = 0usize;
                let mut link_chars = 0usize;
                let mut tag_count = 0usize;
                for &c in &dom.nodes[n].children {
                    let cm = metrics[c];
                    text_chars += cm.text_chars;
                    link_chars += cm.link_chars;
                    tag_count += cm.tag_count;
                }
                metrics[n] = SubtreeMetrics {
                    text_chars,
                    link_chars,
                    tag_count,
                };
            }
        }
    }

    // O(1) indexed score table preserving exact insertion order for deterministic tie-breaks.
    let mut scores: Vec<(NodeId, i64, usize)> = Vec::new(); // (node, score, paragraph_count)
    let mut score_idx = alloc::vec![u32::MAX; n_nodes];

    for &n in &all {
        if (bp_flags[n] & 2) != 0 {
            continue;
        }
        let Some(tag) = dom.tag(n) else { continue };
        if !matches!(tag, "p" | "blockquote" | "pre" | "td" | "li") {
            continue;
        }
        let summary = ws[n];
        if summary.len < 20 {
            continue;
        }
        let is_para = tag == "p";
        let commas = summary.commas as i64;
        let len_pts = ((summary.len as i64) / 80).min(5);
        let base_pts = if is_para { 4 } else { 2 } + commas + len_pts;

        if let Some(p) = element_parent(dom, n) {
            add_score(dom, &mut scores, &mut score_idx, p, base_pts, usize::from(is_para));
            if let Some(g) = element_parent(dom, p) {
                add_score(dom, &mut scores, &mut score_idx, g, base_pts / 2, usize::from(is_para));
            }
        }
    }

    // Also seed semantic <article> / <main> containers directly in case prose is
    // structured with headings/quotes/code/lists rather than only <p> tags.
    for &n in &all {
        if (bp_flags[n] & 2) == 0 && matches!(dom.tag(n), Some("article" | "main")) {
            add_score(dom, &mut scores, &mut score_idx, n, 15, 0);
        }
    }

    if scores.is_empty() {
        return None;
    }

    // Adjust each candidate score by text density, paragraph count bonus, and link density penalty.
    for (node, score, para_count) in scores.iter_mut() {
        let m = metrics[*node];
        let text_chars = m.text_chars;
        let link_chars = m.link_chars;
        let tag_count = m.tag_count;
        if text_chars < 60 {
            *score = i64::MIN / 4;
            continue;
        }

        // Text density: characters per element tag (capped to avoid runaway scores).
        let density = (text_chars / tag_count.max(1)).min(120) as i64;
        // Paragraph count bonus encourages multi-paragraph prose containers.
        let para_bonus = (*para_count as i64) * 6;
        let combined = *score + (density / 4) + para_bonus;

        // Link density penalty: scale score down proportionally to non-link ratio.
        let non_link = text_chars.saturating_sub(link_chars.min(text_chars)) as i64;
        let scaled = combined * non_link / (text_chars as i64);

        // Heavily penalize link farms (>60% links).
        *score = if link_chars * 10 > text_chars * 6 {
            scaled / 4
        } else {
            scaled
        };
    }

    let (best_node, best_score, _) = scores
        .iter()
        .copied()
        .max_by_key(|(_, s, _)| *s)?;

    if best_score < 8 {
        return None;
    }

    // Gather sibling containers that also score strongly (split-section articles),
    // already in document order via `element_children(parent)` + O(1) `score_idx`.
    let mut parts = Vec::new();
    if let Some(parent) = element_parent(dom, best_node) {
        if !matches!(dom.tag(best_node), Some("article" | "main" | "body")) {
            let threshold = (best_score / 4).max(12);
            for sib in dom.element_children(parent) {
                if sib == best_node {
                    parts.push(best_node);
                    continue;
                }
                if (bp_flags[sib] & 1) != 0 {
                    continue;
                }
                let sidx = score_idx[sib];
                if sidx != u32::MAX && scores[sidx as usize].1 >= threshold {
                    parts.push(sib);
                }
            }
        }
    }
    if parts.is_empty() {
        parts.push(best_node);
    }

    let title = extract_title(dom, &all, &bp_flags);
    let byline = extract_byline(dom, &all, &bp_flags);

    let mut blocks = Vec::new();
    if !title.is_empty() {
        blocks.push(ReaderBlock::Title(title.clone()));
    }

    let mut body_words = 0usize;
    for part in parts {
        collect_blocks(dom, part, &bp_flags, &title, &mut blocks, &mut body_words);
    }

    if body_words < MIN_ARTICLE_WORDS {
        return None;
    }

    let reading_time_min = ((body_words + WORDS_PER_MINUTE - 1) / WORDS_PER_MINUTE).max(1) as u32;

    Some(ReaderArticle {
        title,
        byline,
        blocks,
        word_count: body_words,
        reading_time_min,
    })
}

#[inline]
fn add_score(
    dom: &Dom,
    scores: &mut Vec<(NodeId, i64, usize)>,
    score_idx: &mut [u32],
    node: NodeId,
    pts: i64,
    paras: usize,
) {
    let idx = score_idx[node];
    if idx != u32::MAX {
        let entry = &mut scores[idx as usize];
        entry.1 += pts;
        entry.2 += paras;
    } else {
        score_idx[node] = scores.len() as u32;
        scores.push((node, pts + semantic_weight(dom, node), paras));
    }
}

#[inline]
fn element_parent(dom: &Dom, n: NodeId) -> Option<NodeId> {
    dom.nodes[n]
        .parent
        .filter(|&p| matches!(dom.nodes[p].kind, Kind::Element { .. }))
}

#[inline]
fn split_tokens(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
}

#[inline]
fn contains_ascii_ci_lower(haystack: &[u8], needle_lower: &[u8]) -> bool {
    let nlen = needle_lower.len();
    if nlen == 0 || haystack.len() < nlen {
        return false;
    }
    let first = needle_lower[0];
    let first_alpha = first.is_ascii_lowercase();
    let limit = haystack.len() - nlen;
    let mut i = 0;
    while i <= limit {
        let b = haystack[i];
        let ok = if first_alpha {
            (b | 0x20) == first
        } else {
            b == first
        };
        if ok {
            let mut j = 1;
            while j < nlen {
                let nc = needle_lower[j];
                let hb = haystack[i + j];
                let eq = if nc.is_ascii_lowercase() {
                    (hb | 0x20) == nc
                } else {
                    hb == nc
                };
                if !eq {
                    break;
                }
                j += 1;
            }
            if j == nlen {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[inline]
fn is_bad_token(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    if bytes.len() < 2 || bytes.len() > 13 {
        return false;
    }
    match bytes[0].to_ascii_lowercase() {
        b'a' => {
            tok.eq_ignore_ascii_case("ad")
                || tok.eq_ignore_ascii_case("ads")
                || tok.eq_ignore_ascii_case("adv")
                || tok.eq_ignore_ascii_case("advert")
                || tok.eq_ignore_ascii_case("advertisement")
                || tok.eq_ignore_ascii_case("adslot")
                || tok.eq_ignore_ascii_case("adbox")
        }
        b'b' => {
            tok.eq_ignore_ascii_case("banner")
                || tok.eq_ignore_ascii_case("breadcrumb")
                || tok.eq_ignore_ascii_case("breadcrumbs")
        }
        b'c' => {
            tok.eq_ignore_ascii_case("comment")
                || tok.eq_ignore_ascii_case("comments")
                || tok.eq_ignore_ascii_case("cookie")
                || tok.eq_ignore_ascii_case("consent")
        }
        b'd' => tok.eq_ignore_ascii_case("disqus"),
        b'f' => tok.eq_ignore_ascii_case("footer") || tok.eq_ignore_ascii_case("footnote"),
        b'h' => tok.eq_ignore_ascii_case("header"),
        b'm' => {
            tok.eq_ignore_ascii_case("masthead")
                || tok.eq_ignore_ascii_case("menu")
                || tok.eq_ignore_ascii_case("modal")
        }
        b'n' => {
            tok.eq_ignore_ascii_case("nav")
                || tok.eq_ignore_ascii_case("navbar")
                || tok.eq_ignore_ascii_case("navigation")
                || tok.eq_ignore_ascii_case("newsletter")
        }
        b'o' => tok.eq_ignore_ascii_case("outbrain"),
        b'p' => {
            tok.eq_ignore_ascii_case("promo")
                || tok.eq_ignore_ascii_case("popup")
                || tok.eq_ignore_ascii_case("paywall")
        }
        b'r' => tok.eq_ignore_ascii_case("related") || tok.eq_ignore_ascii_case("recommended"),
        b's' => {
            tok.eq_ignore_ascii_case("sidebar")
                || tok.eq_ignore_ascii_case("sidenav")
                || tok.eq_ignore_ascii_case("share")
                || tok.eq_ignore_ascii_case("social")
                || tok.eq_ignore_ascii_case("sponsor")
                || tok.eq_ignore_ascii_case("sponsored")
                || tok.eq_ignore_ascii_case("subscribe")
        }
        b't' => tok.eq_ignore_ascii_case("taboola") || tok.eq_ignore_ascii_case("toolbar"),
        b'w' => tok.eq_ignore_ascii_case("widget"),
        _ => false,
    }
}

#[inline]
fn is_good_token(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    if bytes.len() < 4 || bytes.len() > 8 {
        return false;
    }
    match bytes[0].to_ascii_lowercase() {
        b'a' => tok.eq_ignore_ascii_case("article"),
        b'b' => tok.eq_ignore_ascii_case("body") || tok.eq_ignore_ascii_case("blog"),
        b'c' => tok.eq_ignore_ascii_case("content"),
        b'e' => tok.eq_ignore_ascii_case("entry"),
        b'm' => tok.eq_ignore_ascii_case("main") || tok.eq_ignore_ascii_case("markdown"),
        b'p' => {
            tok.eq_ignore_ascii_case("page")
                || tok.eq_ignore_ascii_case("post")
                || tok.eq_ignore_ascii_case("prose")
        }
        b'r' => tok.eq_ignore_ascii_case("readable"),
        b's' => tok.eq_ignore_ascii_case("story"),
        b't' => tok.eq_ignore_ascii_case("text"),
        _ => false,
    }
}

#[inline]
fn str_has_bad_hint(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.contains(&b'-')
        && BAD_SUBSTRINGS
            .iter()
            .any(|sub| contains_ascii_ci_lower(bytes, sub))
    {
        return true;
    }
    split_tokens(s).any(is_bad_token)
}

#[inline]
fn str_has_good_hint(s: &str) -> bool {
    split_tokens(s).any(is_good_token)
}

#[inline]
fn is_strip_tag(tag: &str) -> bool {
    matches!(
        tag,
        "script"
            | "style"
            | "noscript"
            | "nav"
            | "header"
            | "footer"
            | "aside"
            | "form"
            | "button"
            | "iframe"
            | "svg"
            | "template"
            | "select"
            | "input"
            | "textarea"
            | "canvas"
            | "dialog"
    )
}

fn semantic_weight(dom: &Dom, n: NodeId) -> i64 {
    let Kind::Element { tag, attrs } = &dom.nodes[n].kind else {
        return 0;
    };
    let mut w = match tag.as_str() {
        "article" => 35,
        "main" => 30,
        "section" => 10,
        "div" => 5,
        "ul" | "ol" | "table" => -5,
        _ => 0,
    };
    let mut class_val: Option<&str> = None;
    let mut id_val: Option<&str> = None;
    for (k, v) in attrs {
        if class_val.is_none() && k == "class" {
            class_val = Some(v.as_str());
        } else if id_val.is_none() && k == "id" {
            id_val = Some(v.as_str());
        }
    }
    if class_val.is_some() || id_val.is_some() {
        let has_good = class_val.is_some_and(str_has_good_hint)
            || id_val.is_some_and(str_has_good_hint);
        let has_bad = class_val.is_some_and(str_has_bad_hint)
            || id_val.is_some_and(str_has_bad_hint);
        if has_good {
            w += 25;
        }
        if has_bad {
            w -= 30;
        }
    }
    w
}

fn is_hidden_style(style: &str) -> bool {
    const D_NONE: &[u8] = b"display:none";
    const V_HIDDEN: &[u8] = b"visibility:hidden";
    let mut d = 0usize;
    let mut v = 0usize;
    for &raw in style.as_bytes() {
        if raw.is_ascii_whitespace() {
            continue;
        }
        let b = raw.to_ascii_lowercase();
        if b == D_NONE[d] {
            d += 1;
            if d == D_NONE.len() {
                return true;
            }
        } else {
            d = usize::from(b == D_NONE[0]);
        }
        if b == V_HIDDEN[v] {
            v += 1;
            if v == V_HIDDEN.len() {
                return true;
            }
        } else {
            v = usize::from(b == V_HIDDEN[0]);
        }
    }
    false
}

fn is_boilerplate_node(dom: &Dom, n: NodeId) -> bool {
    let Kind::Element { tag, attrs } = &dom.nodes[n].kind else {
        return false;
    };
    let tag_s = tag.as_str();
    if is_strip_tag(tag_s) {
        return true;
    }
    let mut has_hidden = false;
    let mut aria_hidden: Option<&str> = None;
    let mut role: Option<&str> = None;
    let mut style: Option<&str> = None;
    let mut class_val: Option<&str> = None;
    let mut id_val: Option<&str> = None;
    for (k, v) in attrs {
        match k.as_str() {
            "hidden" => {
                has_hidden = true;
            }
            "aria-hidden" if aria_hidden.is_none() => {
                aria_hidden = Some(v.as_str());
            }
            "role" if role.is_none() => {
                role = Some(v.as_str());
            }
            "style" if style.is_none() => {
                style = Some(v.as_str());
            }
            "class" if class_val.is_none() => {
                class_val = Some(v.as_str());
            }
            "id" if id_val.is_none() => {
                id_val = Some(v.as_str());
            }
            _ => {}
        }
    }
    if has_hidden || aria_hidden == Some("true") {
        return true;
    }
    if let Some(r) = role {
        if r.eq_ignore_ascii_case("navigation")
            || r.eq_ignore_ascii_case("banner")
            || r.eq_ignore_ascii_case("contentinfo")
            || r.eq_ignore_ascii_case("complementary")
            || r.eq_ignore_ascii_case("search")
            || r.eq_ignore_ascii_case("dialog")
        {
            return true;
        }
    }
    if let Some(st) = style {
        if is_hidden_style(st) {
            return true;
        }
    }
    if matches!(tag_s, "html" | "body" | "article" | "main") {
        return false;
    }
    let has_bad =
        class_val.is_some_and(str_has_bad_hint) || id_val.is_some_and(str_has_bad_hint);
    if !has_bad {
        return false;
    }
    let has_good =
        class_val.is_some_and(str_has_good_hint) || id_val.is_some_and(str_has_good_hint);
    !has_good
}

fn extract_title(dom: &Dom, all: &[NodeId], bp_flags: &[u8]) -> String {
    // Prefer an <h1> outside boilerplate, then <meta property="og:title">, then <title>.
    if let Some(h1) = all
        .iter()
        .copied()
        .find(|&n| (bp_flags[n] & 2) == 0 && dom.tag(n) == Some("h1"))
    {
        let (t, _) = visible_text_normalized(dom, h1, bp_flags);
        if !t.is_empty() {
            return t;
        }
    }
    for &n in all {
        if dom.tag(n) == Some("meta") {
            let is_og = dom
                .attr(n, "property")
                .map(|v| v.eq_ignore_ascii_case("og:title"))
                .unwrap_or(false);
            if is_og {
                if let Some(c) = dom.attr(n, "content") {
                    let t = normalize_whitespace(c);
                    if !t.is_empty() {
                        return t;
                    }
                }
            }
        }
    }
    if let Some(title_node) = all.iter().copied().find(|&n| dom.tag(n) == Some("title")) {
        let t = normalize_whitespace(&dom.text_content(title_node));
        if !t.is_empty() {
            return t;
        }
    }
    String::new()
}

fn has_byline_token(s: &str) -> bool {
    split_tokens(s).any(|t| t.eq_ignore_ascii_case("byline") || t.eq_ignore_ascii_case("author"))
}

fn extract_byline(dom: &Dom, all: &[NodeId], bp_flags: &[u8]) -> Option<String> {
    for &n in all {
        if dom.tag(n) == Some("meta") {
            let is_author = dom
                .attr(n, "name")
                .map(|v| v.eq_ignore_ascii_case("author"))
                .unwrap_or(false);
            if is_author {
                if let Some(c) = dom.attr(n, "content") {
                    let t = normalize_whitespace(c);
                    if !t.is_empty() {
                        return Some(t);
                    }
                }
            }
        }
    }
    for &n in all {
        if (bp_flags[n] & 2) != 0 {
            continue;
        }
        let Kind::Element { attrs, .. } = &dom.nodes[n].kind else {
            continue;
        };
        let mut class_val: Option<&str> = None;
        let mut id_val: Option<&str> = None;
        for (k, v) in attrs {
            if class_val.is_none() && k == "class" {
                class_val = Some(v.as_str());
            } else if id_val.is_none() && k == "id" {
                id_val = Some(v.as_str());
            }
        }
        if class_val.is_some_and(has_byline_token) || id_val.is_some_and(has_byline_token) {
            let (t, _) = visible_text_normalized(dom, n, bp_flags);
            if !t.is_empty() && t.len() <= 120 {
                return Some(t);
            }
        }
    }
    None
}

fn collect_blocks(
    dom: &Dom,
    n: NodeId,
    bp_flags: &[u8],
    article_title: &str,
    blocks: &mut Vec<ReaderBlock>,
    words: &mut usize,
) {
    match &dom.nodes[n].kind {
        Kind::Element { tag, .. } => {
            if (bp_flags[n] & 1) != 0 {
                return;
            }
            match tag.as_str() {
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                    let (text, wc) = visible_text_normalized(dom, n, bp_flags);
                    if text.is_empty() {
                        return;
                    }
                    // Avoid duplicating the article's main Title block.
                    if tag == "h1" && text == article_title {
                        return;
                    }
                    let level = tag.as_bytes()[1].saturating_sub(b'0').clamp(1, 6);
                    *words += wc;
                    blocks.push(ReaderBlock::Heading { level, text });
                }
                "p" => {
                    let (text, wc) = visible_text_normalized(dom, n, bp_flags);
                    if !text.is_empty() {
                        *words += wc;
                        blocks.push(ReaderBlock::Paragraph(text));
                    }
                }
                "blockquote" => {
                    let (text, wc) = visible_text_normalized(dom, n, bp_flags);
                    if !text.is_empty() {
                        *words += wc;
                        blocks.push(ReaderBlock::Quote(text));
                    }
                }
                "pre" => {
                    let code = normalize_code(&raw_visible_text(dom, n, bp_flags));
                    if !code.is_empty() {
                        *words += count_words(&code);
                        blocks.push(ReaderBlock::Code(code));
                    }
                }
                "li" => {
                    let (text, wc) = visible_text_normalized(dom, n, bp_flags);
                    if !text.is_empty() {
                        *words += wc;
                        blocks.push(ReaderBlock::ListItem(text));
                    }
                }
                _ => {
                    for &c in &dom.nodes[n].children {
                        collect_blocks(dom, c, bp_flags, article_title, blocks, words);
                    }
                }
            }
        }
        Kind::Text(t) => {
            let text = normalize_whitespace(t);
            if text.len() >= 25 {
                *words += count_words(&text);
                blocks.push(ReaderBlock::Paragraph(text));
            }
        }
        Kind::Document => {
            for &c in &dom.nodes[n].children {
                collect_blocks(dom, c, bp_flags, article_title, blocks, words);
            }
        }
    }
}

/// Collects whitespace-normalized text and word count from non-boilerplate descendants
/// of `n` in a single allocation, preserving exact `<br>` and text-boundary semantics.
fn visible_text_normalized(dom: &Dom, n: NodeId, bp_flags: &[u8]) -> (String, usize) {
    let mut out = String::new();
    let mut pending_space = false;
    let mut word_count = 0usize;
    collect_visible_normalized(dom, n, bp_flags, &mut out, &mut pending_space, &mut word_count);
    (out, word_count)
}

fn collect_visible_normalized(
    dom: &Dom,
    n: NodeId,
    bp_flags: &[u8],
    out: &mut String,
    pending_space: &mut bool,
    word_count: &mut usize,
) {
    match &dom.nodes[n].kind {
        Kind::Element { tag, .. } => {
            if (bp_flags[n] & 1) != 0 {
                return;
            }
            if tag == "br" {
                if !out.is_empty() {
                    *pending_space = true;
                }
                return;
            }
            for &c in &dom.nodes[n].children {
                collect_visible_normalized(dom, c, bp_flags, out, pending_space, word_count);
            }
        }
        Kind::Text(t) => {
            if t.is_empty() {
                return;
            }
            let mut chars = t.char_indices().peekable();
            while let Some((start, ch)) = chars.next() {
                if ch.is_whitespace() {
                    if !out.is_empty() {
                        *pending_space = true;
                    }
                    continue;
                }
                // Consume a contiguous non-whitespace run in one slice copy.
                let mut end = start + ch.len_utf8();
                while let Some(&(idx, next_ch)) = chars.peek() {
                    if next_ch.is_whitespace() {
                        break;
                    }
                    end = idx + next_ch.len_utf8();
                    chars.next();
                }
                if *pending_space {
                    out.push(' ');
                    *pending_space = false;
                    *word_count += 1;
                } else if out.is_empty() {
                    *word_count += 1;
                }
                out.push_str(&t[start..end]);
            }
        }
        Kind::Document => {
            for &c in &dom.nodes[n].children {
                collect_visible_normalized(dom, c, bp_flags, out, pending_space, word_count);
            }
        }
    }
}

/// Collects raw text (preserving newlines/spaces for `<pre>` code blocks) skipping boilerplate.
fn raw_visible_text(dom: &Dom, n: NodeId, bp_flags: &[u8]) -> String {
    let mut out = String::new();
    collect_raw_text(dom, n, bp_flags, &mut out);
    out
}

fn collect_raw_text(dom: &Dom, n: NodeId, bp_flags: &[u8], out: &mut String) {
    match &dom.nodes[n].kind {
        Kind::Element { tag, .. } => {
            if (bp_flags[n] & 1) != 0 {
                return;
            }
            if tag == "br" {
                out.push('\n');
                return;
            }
            for &c in &dom.nodes[n].children {
                collect_raw_text(dom, c, bp_flags, out);
            }
        }
        Kind::Text(t) => out.push_str(t),
        Kind::Document => {
            for &c in &dom.nodes[n].children {
                collect_raw_text(dom, c, bp_flags, out);
            }
        }
    }
}

fn normalize_whitespace(text: &str) -> String {
    let mut out = String::new();
    for word in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

fn normalize_code(text: &str) -> String {
    let trimmed = text.trim_matches(|c| c == '\n' || c == '\r');
    trimmed.replace("\r\n", "\n")
}

fn count_words(text: &str) -> usize {
    text.split_whitespace().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_structured_article_and_strips_boilerplate() {
        let html = r#"<!doctype html>
        <html>
          <head>
            <title>Fallback Title</title>
            <meta name="author" content="Ada Lovelace">
            <style>body { color: black; }</style>
            <script>console.log("tracking beacon");</script>
          </head>
          <body>
            <header>
              <nav><a href="/">Home</a> <a href="/news">News</a> <a href="/about">About</a></nav>
            </header>
            <div class="top-ad-banner">Buy our widgets now! Special limited time offer!</div>
            <main>
              <article class="post-content">
                <h1>Designing Zero-Copy Kernel IPC</h1>
                <p>Inter-process communication defines the latency floor of a microkernel operating system. When every service runs in its own address space, message passing must remain fast and predictable.</p>
                <h2>Ring Buffer Layout</h2>
                <p>A single-producer, single-consumer ring buffer avoids lock contention completely. Cache-line padding between head and tail indices prevents false sharing across cores.</p>
                <blockquote>Simplicity is prerequisite for reliability in systems engineering.</blockquote>
                <pre><code>let head = ring.head.load(Ordering::Acquire);
let tail = ring.tail.load(Ordering::Relaxed);</code></pre>
                <ul>
                  <li>Bounded memory footprint with static capacity</li>
                  <li>Deterministic wake-up latency under load</li>
                </ul>
                <div class="ad-slot">Sponsored: Cloud hosting deals</div>
                <div style="display: none">Hidden SEO spam text that must never appear</div>
              </article>
            </main>
            <aside class="sidebar">
              <p>Related stories and newsletter signup links here.</p>
            </aside>
            <footer>Copyright 2026 Example Corp</footer>
          </body>
        </html>"#;

        let article = extract_reader_article(html).expect("should extract article");
        assert_eq!(article.title, "Designing Zero-Copy Kernel IPC");
        assert_eq!(article.byline.as_deref(), Some("Ada Lovelace"));
        assert!(article.reading_time_min >= 1);
        assert!(article.word_count >= 50);

        assert_eq!(
            article.blocks[0],
            ReaderBlock::Title(String::from("Designing Zero-Copy Kernel IPC"))
        );
        assert!(article.blocks.iter().any(|b| matches!(
            b,
            ReaderBlock::Heading { level: 2, text } if text == "Ring Buffer Layout"
        )));
        assert!(article.blocks.iter().any(|b| matches!(
            b,
            ReaderBlock::Paragraph(p) if p.contains("Inter-process communication")
        )));
        assert!(article.blocks.iter().any(|b| matches!(
            b,
            ReaderBlock::Quote(q) if q.contains("Simplicity is prerequisite")
        )));
        assert!(article.blocks.iter().any(|b| matches!(
            b,
            ReaderBlock::Code(c) if c.contains('\n') && c.contains("Ordering::Acquire")
        )));
        assert_eq!(
            article
                .blocks
                .iter()
                .filter(|b| matches!(b, ReaderBlock::ListItem(_)))
                .count(),
            2
        );

        // Ensure stripped boilerplate never leaked into any block.
        for block in &article.blocks {
            let text = match block {
                ReaderBlock::Title(s)
                | ReaderBlock::Heading { text: s, .. }
                | ReaderBlock::Paragraph(s)
                | ReaderBlock::Quote(s)
                | ReaderBlock::Code(s)
                | ReaderBlock::ListItem(s) => s.as_str(),
            };
            assert!(!text.contains("tracking beacon"));
            assert!(!text.contains("Buy our widgets"));
            assert!(!text.contains("Sponsored: Cloud"));
            assert!(!text.contains("Hidden SEO spam"));
            assert!(!text.contains("Copyright 2026"));
        }
    }

    #[test]
    fn token_boundary_ad_matching_preserves_legitimate_classes() {
        let html = r#"<!doctype html>
        <html>
          <body>
            <div class="article-lead reading-thread">
              <h1>Understanding Shadow DOM</h1>
              <p>Shadow trees encapsulate markup and styles so components do not leak selectors across boundaries. This keeps large web applications maintainable and modular over time.</p>
              <p>Browser engines resolve style rules inside each shadow scope independently, while still allowing inherited properties like font family and text color to flow cleanly downward.</p>
              <div id="ads_wrapper">Click here for 99% off!</div>
              <div class="promo-box">Subscribe to our daily digest!</div>
            </div>
          </body>
        </html>"#;

        let article = extract_reader_article(html).expect("should keep article-lead/reading-thread");
        assert_eq!(article.title, "Understanding Shadow DOM");
        assert!(article.blocks.iter().any(|b| matches!(
            b,
            ReaderBlock::Paragraph(p) if p.contains("Shadow trees encapsulate")
        )));
        assert!(!article.blocks.iter().any(|b| matches!(
            b,
            ReaderBlock::Paragraph(p) if p.contains("99% off") || p.contains("daily digest")
        )));
    }

    #[test]
    fn rejects_nav_only_link_farm_and_empty_pages() {
        assert!(extract_reader_article("").is_none());
        assert!(extract_reader_article("   \n\t  ").is_none());

        let nav_only = r#"<!doctype html>
        <html><body>
          <nav>
            <a href="/1">First link with many words in navigation bar</a>
            <a href="/2">Second link with many words in navigation bar</a>
          </nav>
          <div class="links">
            <p><a href="/a">Story one headline that is entirely a link</a></p>
            <p><a href="/b">Story two headline that is entirely a link</a></p>
            <p><a href="/c">Story three headline that is entirely a link</a></p>
          </div>
        </body></html>"#;
        assert!(extract_reader_article(nav_only).is_none());
    }

    #[test]
    fn picks_denser_multi_paragraph_container_over_short_blurb() {
        let html = r#"<!doctype html>
        <html><body>
          <div class="card">
            <p>Short teaser text with just a couple of words.</p>
          </div>
          <div class="story">
            <h1>Why Integer Layout Matters</h1>
            <p>Integer pixel coordinates eliminate subpixel jitter when scrolling long technical documents. Every glyph baseline snaps predictably to the display grid, keeping crisp stems at standard DPI.</p>
            <p>Furthermore, integer arithmetic requires no floating-point state save across kernel boundaries, which simplifies deterministic testing and guarantees identical frames on every CPU architecture.</p>
            <p>Combining cached text widths with dirty-rectangle culling allows smooth sixty-frames-per-second scrolling even on modest embedded hardware without a dedicated GPU.</p>
          </div>
        </body></html>"#;

        let article = extract_reader_article(html).expect("should select dense story container");
        assert_eq!(article.title, "Why Integer Layout Matters");
        assert_eq!(
            article
                .blocks
                .iter()
                .filter(|b| matches!(b, ReaderBlock::Paragraph(_)))
                .count(),
            3
        );
        assert!(!article.blocks.iter().any(|b| matches!(
            b,
            ReaderBlock::Paragraph(p) if p.contains("Short teaser")
        )));
    }
}
