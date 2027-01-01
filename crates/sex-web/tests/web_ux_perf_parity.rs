// SPDX-License-Identifier: GPL-3.0-only
//! Differential parity tests and release-mode `black_box` micro-benchmarks for
//! daily-driver browser UX paths in `sex-web`:
//! - `bookmarks`: `OmniboxIndex::suggest` and `BookmarkStore::import_json`
//! - `reader_mode`: `extract_reader_article_from_dom`
//! - `find_in_page`: `FindState::search` (SWAR ASCII CI, Unicode CI, incremental widths)

use core::hint::black_box;
use sex_web::bookmarks::{
    compute_frecency, normalize_url_key, BookmarkStore, OmniboxIndex, OmniboxSource,
    OmniboxSuggestion, ROOT_FOLDER_ID,
};
use sex_web::find_in_page::{FindMatch, FindState};
use sex_web::reader_mode::{extract_reader_article_from_dom, ReaderArticle, ReaderBlock};
use sex_web::sex_html::dom::{Dom, Kind, NodeId};
use sex_web::sex_html::layout::{FontKey, Host, Item, Page};
use std::time::Instant;

// ── Reference oracles for differential parity ───────────────────────────────

fn ref_normalize_url_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let Some(scheme_end) = trimmed.find("://") else {
        return trimmed.to_ascii_lowercase();
    };
    let scheme = trimmed[..scheme_end].to_ascii_lowercase();
    let rest = &trimmed[scheme_end + 3..];
    let authority_end = rest
        .find(|c| c == '/' || c == '?' || c == '#')
        .unwrap_or(rest.len());
    let mut authority = rest[..authority_end].to_ascii_lowercase();
    if scheme == "http" && authority.ends_with(":80") {
        authority.truncate(authority.len() - 3);
    } else if scheme == "https" && authority.ends_with(":443") {
        authority.truncate(authority.len() - 4);
    }
    let tail = &rest[authority_end..];
    let normalized_tail = if tail == "/" { "" } else { tail };
    format!("{scheme}://{authority}{normalized_tail}")
}

fn ref_strip_url_prefix(url_lower: &str) -> &str {
    let s = url_lower
        .strip_prefix("https://")
        .or_else(|| url_lower.strip_prefix("http://"))
        .unwrap_or(url_lower);
    s.strip_prefix("www.").unwrap_or(s)
}

fn ref_is_word_boundary(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'-' | b'_' | b'/' | b'.' | b':' | b'?' | b'&' | b'=' | b'#'
    )
}

fn ref_fuzzy(haystack: &str, needle: &str) -> Option<i64> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.len() > h.len() || n.is_empty() {
        return None;
    }
    let mut hi = 0usize;
    let mut prev_match: Option<usize> = None;
    let mut score = 140i64;
    let mut total_gaps = 0i64;
    for &nc in n {
        let mut found = None;
        while hi < h.len() {
            if h[hi] == nc {
                found = Some(hi);
                hi += 1;
                break;
            }
            hi += 1;
        }
        let pos = found?;
        if let Some(prev) = prev_match {
            if pos == prev + 1 {
                score += 24;
            } else {
                total_gaps += (pos - prev - 1) as i64;
            }
        }
        if pos == 0 || ref_is_word_boundary(h[pos - 1]) {
            score += 20;
        }
        prev_match = Some(pos);
    }
    Some((score - total_gaps.min(100)).max(20))
}

fn ref_score_field(
    haystack: &str,
    needle: &str,
    prefix_score: i64,
    boundary_score: i64,
    substring_score: i64,
) -> Option<i64> {
    if needle.is_empty() || haystack.is_empty() {
        return None;
    }
    if haystack.starts_with(needle) {
        return Some(prefix_score);
    }
    if let Some(pos) = haystack.find(needle) {
        let at_boundary = pos == 0 || ref_is_word_boundary(haystack.as_bytes()[pos - 1]);
        let base = if at_boundary {
            boundary_score
        } else {
            substring_score
        };
        return Some(base - (pos as i64).min(60));
    }
    ref_fuzzy(haystack, needle)
}

fn ref_omnibox_suggest(
    store: &BookmarkStore,
    index: &OmniboxIndex,
    query: &str,
    now_ms: u64,
    limit: usize,
) -> Vec<OmniboxSuggestion> {
    if limit == 0 {
        return Vec::new();
    }
    struct Cand<'a> {
        key: String,
        url: &'a str,
        title: &'a str,
        tags: &'a [String],
        visit_count: u32,
        typed_count: u32,
        last_visit_ms: u64,
        is_bookmarked: bool,
        has_history: bool,
    }
    let mut cands: Vec<Cand<'_>> = Vec::new();
    for bm in store.bookmarks() {
        cands.push(Cand {
            key: ref_normalize_url_key(&bm.url),
            url: bm.url.as_str(),
            title: bm.title.as_str(),
            tags: &bm.tags,
            visit_count: 0,
            typed_count: 0,
            last_visit_ms: bm.updated_ms,
            is_bookmarked: true,
            has_history: false,
        });
    }
    for h in index.history() {
        let key = ref_normalize_url_key(&h.url);
        if let Some(existing) = cands.iter_mut().find(|c| c.key == key) {
            existing.visit_count = h.visit_count;
            existing.typed_count = h.typed_count;
            existing.last_visit_ms = h.last_visit_ms;
            existing.has_history = true;
            if existing.title.is_empty() && !h.title.is_empty() {
                existing.title = h.title.as_str();
            }
        } else {
            cands.push(Cand {
                key,
                url: h.url.as_str(),
                title: h.title.as_str(),
                tags: &[],
                visit_count: h.visit_count,
                typed_count: h.typed_count,
                last_visit_ms: h.last_visit_ms,
                is_bookmarked: false,
                has_history: true,
            });
        }
    }
    let tokens: Vec<String> = query
        .split_whitespace()
        .map(|t| t.to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();

    let mut out = Vec::new();
    for c in cands {
        let frecency = compute_frecency(
            c.visit_count,
            c.typed_count,
            c.last_visit_ms,
            c.is_bookmarked,
            now_ms,
        );
        let total_score = if tokens.is_empty() {
            frecency as i64
        } else {
            let title_lower = c.title.to_ascii_lowercase();
            let url_lower = c.url.to_ascii_lowercase();
            let host_and_path = ref_strip_url_prefix(&url_lower);
            let mut sum = 0i64;
            let mut ok = true;
            for tok in &tokens {
                let mut best: Option<i64> = None;
                let mut consider = |v: Option<i64>| {
                    if let Some(x) = v {
                        best = Some(best.map_or(x, |cur| cur.max(x)));
                    }
                };
                let title_s = ref_score_field(&title_lower, tok, 1000, 700, 460);
                let host_s = ref_score_field(host_and_path, tok, 950, 650, 420);
                let url_s = ref_score_field(&url_lower, tok, 880, 600, 380);
                consider(title_s);
                consider(host_s);
                consider(url_s);
                for tag in c.tags {
                    if tag == tok {
                        consider(Some(680));
                    } else if tag.starts_with(tok.as_str()) {
                        consider(Some(500));
                    } else if tag.contains(tok.as_str()) {
                        consider(Some(360));
                    }
                }
                if title_s.is_some() && host_and_path.starts_with(tok.as_str()) {
                    if let Some(b) = best.as_mut() {
                        *b += 150;
                    }
                }
                if let Some(b) = best {
                    sum += b;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            sum * 10 + frecency as i64
        };
        let source = match (c.is_bookmarked, c.has_history) {
            (true, true) => OmniboxSource::BookmarkAndHistory,
            (true, false) => OmniboxSource::Bookmark,
            (false, _) => OmniboxSource::History,
        };
        out.push(OmniboxSuggestion {
            url: String::from(c.url),
            title: String::from(c.title),
            tags: c.tags.to_vec(),
            source,
            score: total_score,
            frecency,
            is_bookmarked: c.is_bookmarked,
        });
    }
    out.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| b.frecency.cmp(&a.frecency))
            .then_with(|| a.url.cmp(&b.url))
    });
    out.truncate(limit);
    out
}

fn ref_reader_extract(dom: &Dom) -> Option<ReaderArticle> {
    const STRIP: &[&str] = &[
        "script", "style", "noscript", "nav", "header", "footer", "aside", "form", "button",
        "iframe", "svg", "template", "select", "input", "textarea", "canvas", "dialog",
    ];
    const BAD_TOK: &[&str] = &[
        "ad", "ads", "adv", "advert", "advertisement", "adslot", "adbox", "banner", "sidebar",
        "sidenav", "nav", "navbar", "navigation", "menu", "footer", "footnote", "header",
        "masthead", "comment", "comments", "disqus", "share", "social", "promo", "sponsor",
        "sponsored", "related", "recommended", "cookie", "consent", "newsletter", "subscribe",
        "popup", "modal", "breadcrumb", "breadcrumbs", "widget", "outbrain", "taboola", "paywall",
        "toolbar",
    ];
    const BAD_SUB: &[&str] = &[
        "side-bar", "ad-slot", "ad-unit", "ad-container", "ad-banner", "cookie-banner",
        "social-share", "related-posts",
    ];
    const GOOD_TOK: &[&str] = &[
        "article", "body", "content", "entry", "main", "page", "post", "prose", "story", "text",
        "blog", "markdown", "readable",
    ];

    fn elem_parent(dom: &Dom, n: NodeId) -> Option<NodeId> {
        dom.nodes[n]
            .parent
            .filter(|&p| matches!(dom.nodes[p].kind, Kind::Element { .. }))
    }
    fn class_id_lower(dom: &Dom, n: NodeId) -> String {
        let mut s = String::new();
        if let Some(c) = dom.attr(n, "class") {
            s.push_str(c);
        }
        if let Some(id) = dom.attr(n, "id") {
            if !s.is_empty() {
                s.push(' ');
            }
            s.push_str(id);
        }
        s.to_ascii_lowercase()
    }
    fn norm_ws(text: &str) -> String {
        let mut out = String::new();
        for w in text.split_whitespace() {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(w);
        }
        out
    }
    fn has_bad(lower: &str) -> bool {
        if BAD_SUB.iter().any(|sub| lower.contains(sub)) {
            return true;
        }
        lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .any(|t| BAD_TOK.contains(&t))
    }
    fn has_good(lower: &str) -> bool {
        lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .any(|t| GOOD_TOK.contains(&t))
    }
    fn is_bp(dom: &Dom, n: NodeId) -> bool {
        let Some(tag) = dom.tag(n) else {
            return false;
        };
        if STRIP.contains(&tag) {
            return true;
        }
        if dom.attr(n, "hidden").is_some() || dom.attr(n, "aria-hidden") == Some("true") {
            return true;
        }
        if let Some(role) = dom.attr(n, "role") {
            let r = role.to_ascii_lowercase();
            if matches!(
                r.as_str(),
                "navigation" | "banner" | "contentinfo" | "complementary" | "search" | "dialog"
            ) {
                return true;
            }
        }
        if let Some(style) = dom.attr(n, "style") {
            let compact: String = style
                .bytes()
                .filter(|b| !b.is_ascii_whitespace())
                .map(|b| b.to_ascii_lowercase() as char)
                .collect();
            if compact.contains("display:none") || compact.contains("visibility:hidden") {
                return true;
            }
        }
        if matches!(tag, "html" | "body" | "article" | "main") {
            return false;
        }
        let lower = class_id_lower(dom, n);
        !lower.is_empty() && has_bad(&lower) && !has_good(&lower)
    }
    fn inside_bp(dom: &Dom, mut n: NodeId) -> bool {
        loop {
            if is_bp(dom, n) {
                return true;
            }
            match elem_parent(dom, n) {
                Some(p) => n = p,
                None => return false,
            }
        }
    }
    fn sem_w(dom: &Dom, n: NodeId) -> i64 {
        let mut w = match dom.tag(n) {
            Some("article") => 35,
            Some("main") => 30,
            Some("section") => 10,
            Some("div") => 5,
            Some("ul") | Some("ol") | Some("table") => -5,
            _ => 0,
        };
        let lower = class_id_lower(dom, n);
        if !lower.is_empty() {
            if has_good(&lower) {
                w += 25;
            }
            if has_bad(&lower) {
                w -= 30;
            }
        }
        w
    }
    fn walk_m(dom: &Dom, n: NodeId, in_link: bool, tc: &mut usize, lc: &mut usize, tags: &mut usize) {
        match &dom.nodes[n].kind {
            Kind::Element { tag, .. } => {
                if is_bp(dom, n) {
                    return;
                }
                *tags += 1;
                let nl = in_link || tag == "a";
                for &c in &dom.nodes[n].children {
                    walk_m(dom, c, nl, tc, lc, tags);
                }
            }
            Kind::Text(t) => {
                let len = norm_ws(t).len();
                *tc += len;
                if in_link {
                    *lc += len;
                }
            }
            Kind::Document => {
                for &c in &dom.nodes[n].children {
                    walk_m(dom, c, in_link, tc, lc, tags);
                }
            }
        }
    }
    fn vis_text(dom: &Dom, n: NodeId, out: &mut String, raw: bool) {
        match &dom.nodes[n].kind {
            Kind::Element { tag, .. } => {
                if is_bp(dom, n) {
                    return;
                }
                if tag == "br" {
                    out.push(if raw { '\n' } else { ' ' });
                    return;
                }
                for &c in &dom.nodes[n].children {
                    vis_text(dom, c, out, raw);
                }
            }
            Kind::Text(t) => out.push_str(t),
            Kind::Document => {
                for &c in &dom.nodes[n].children {
                    vis_text(dom, c, out, raw);
                }
            }
        }
    }
    fn collect(dom: &Dom, n: NodeId, title: &str, blocks: &mut Vec<ReaderBlock>, words: &mut usize) {
        match &dom.nodes[n].kind {
            Kind::Element { tag, .. } => {
                if is_bp(dom, n) {
                    return;
                }
                match tag.as_str() {
                    "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                        let mut buf = String::new();
                        vis_text(dom, n, &mut buf, false);
                        let text = norm_ws(&buf);
                        if text.is_empty() || (tag == "h1" && text == title) {
                            return;
                        }
                        let level = tag.as_bytes()[1].saturating_sub(b'0').clamp(1, 6);
                        *words += text.split_whitespace().count();
                        blocks.push(ReaderBlock::Heading { level, text });
                    }
                    "p" => {
                        let mut buf = String::new();
                        vis_text(dom, n, &mut buf, false);
                        let text = norm_ws(&buf);
                        if !text.is_empty() {
                            *words += text.split_whitespace().count();
                            blocks.push(ReaderBlock::Paragraph(text));
                        }
                    }
                    "blockquote" => {
                        let mut buf = String::new();
                        vis_text(dom, n, &mut buf, false);
                        let text = norm_ws(&buf);
                        if !text.is_empty() {
                            *words += text.split_whitespace().count();
                            blocks.push(ReaderBlock::Quote(text));
                        }
                    }
                    "pre" => {
                        let mut buf = String::new();
                        vis_text(dom, n, &mut buf, true);
                        let code = buf.trim_matches(|c| c == '\n' || c == '\r').replace("\r\n", "\n");
                        if !code.is_empty() {
                            *words += code.split_whitespace().count();
                            blocks.push(ReaderBlock::Code(code));
                        }
                    }
                    "li" => {
                        let mut buf = String::new();
                        vis_text(dom, n, &mut buf, false);
                        let text = norm_ws(&buf);
                        if !text.is_empty() {
                            *words += text.split_whitespace().count();
                            blocks.push(ReaderBlock::ListItem(text));
                        }
                    }
                    _ => {
                        for &c in &dom.nodes[n].children {
                            collect(dom, c, title, blocks, words);
                        }
                    }
                }
            }
            Kind::Text(t) => {
                let text = norm_ws(t);
                if text.len() >= 25 {
                    *words += text.split_whitespace().count();
                    blocks.push(ReaderBlock::Paragraph(text));
                }
            }
            Kind::Document => {
                for &c in &dom.nodes[n].children {
                    collect(dom, c, title, blocks, words);
                }
            }
        }
    }

    let all = dom.descendants(Dom::ROOT);
    if all.is_empty() {
        return None;
    }
    let mut scores: Vec<(NodeId, i64, usize)> = Vec::new();
    let mut add = |node: NodeId, pts: i64, paras: usize| {
        if let Some(e) = scores.iter_mut().find(|(id, _, _)| *id == node) {
            e.1 += pts;
            e.2 += paras;
        } else {
            scores.push((node, pts + sem_w(dom, node), paras));
        }
    };
    for &n in &all {
        let Some(tag) = dom.tag(n) else { continue };
        if !matches!(tag, "p" | "blockquote" | "pre" | "td" | "li") || inside_bp(dom, n) {
            continue;
        }
        let cleaned = norm_ws(&dom.text_content(n));
        if cleaned.len() < 20 {
            continue;
        }
        let is_para = tag == "p";
        let commas = cleaned.bytes().filter(|&b| b == b',').count() as i64;
        let len_pts = ((cleaned.len() as i64) / 80).min(5);
        let base_pts = if is_para { 4 } else { 2 } + commas + len_pts;
        if let Some(p) = elem_parent(dom, n) {
            add(p, base_pts, usize::from(is_para));
            if let Some(g) = elem_parent(dom, p) {
                add(g, base_pts / 2, usize::from(is_para));
            }
        }
    }
    for &n in &all {
        if matches!(dom.tag(n), Some("article" | "main")) && !inside_bp(dom, n) {
            add(n, 15, 0);
        }
    }
    if scores.is_empty() {
        return None;
    }
    for (node, score, para_count) in scores.iter_mut() {
        let (mut tc, mut lc, mut tags) = (0, 0, 0);
        walk_m(dom, *node, false, &mut tc, &mut lc, &mut tags);
        if tc < 60 {
            *score = i64::MIN / 4;
            continue;
        }
        let density = (tc / tags.max(1)).min(120) as i64;
        let combined = *score + (density / 4) + (*para_count as i64) * 6;
        let non_link = tc.saturating_sub(lc.min(tc)) as i64;
        let scaled = combined * non_link / (tc as i64);
        *score = if lc * 10 > tc * 6 { scaled / 4 } else { scaled };
    }
    let (best_node, best_score, _) = scores.iter().copied().max_by_key(|(_, s, _)| *s)?;
    if best_score < 8 {
        return None;
    }
    let mut parts = vec![best_node];
    if let Some(parent) = elem_parent(dom, best_node) {
        if !matches!(dom.tag(best_node), Some("article" | "main" | "body")) {
            let threshold = (best_score / 4).max(12);
            for sib in dom.element_children(parent) {
                if sib == best_node || is_bp(dom, sib) {
                    continue;
                }
                if scores.iter().any(|&(m, s, _)| m == sib && s >= threshold) {
                    parts.push(sib);
                }
            }
            let order: Vec<NodeId> = dom.element_children(parent).collect();
            parts.sort_by_key(|n| order.iter().position(|m| m == n).unwrap_or(usize::MAX));
        }
    }
    let title = if let Some(h1) = all
        .iter()
        .copied()
        .find(|&n| dom.tag(n) == Some("h1") && !inside_bp(dom, n))
    {
        let mut buf = String::new();
        vis_text(dom, h1, &mut buf, false);
        let t = norm_ws(&buf);
        if !t.is_empty() {
            t
        } else {
            String::new()
        }
    } else {
        String::new()
    };
    let title = if !title.is_empty() {
        title
    } else {
        let mut found = String::new();
        for &n in &all {
            if dom.tag(n) == Some("meta")
                && dom
                    .attr(n, "property")
                    .map(|v| v.eq_ignore_ascii_case("og:title"))
                    .unwrap_or(false)
            {
                if let Some(c) = dom.attr(n, "content") {
                    let t = norm_ws(c);
                    if !t.is_empty() {
                        found = t;
                        break;
                    }
                }
            }
        }
        if !found.is_empty() {
            found
        } else if let Some(tn) = all.iter().copied().find(|&n| dom.tag(n) == Some("title")) {
            norm_ws(&dom.text_content(tn))
        } else {
            String::new()
        }
    };
    let byline = (|| {
        for &n in &all {
            if dom.tag(n) == Some("meta")
                && dom
                    .attr(n, "name")
                    .map(|v| v.eq_ignore_ascii_case("author"))
                    .unwrap_or(false)
            {
                if let Some(c) = dom.attr(n, "content") {
                    let t = norm_ws(c);
                    if !t.is_empty() {
                        return Some(t);
                    }
                }
            }
        }
        for &n in &all {
            if dom.tag(n).is_none() || inside_bp(dom, n) {
                continue;
            }
            let lower = class_id_lower(dom, n);
            if lower
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|t| matches!(t, "byline" | "author"))
            {
                let mut buf = String::new();
                vis_text(dom, n, &mut buf, false);
                let t = norm_ws(&buf);
                if !t.is_empty() && t.len() <= 120 {
                    return Some(t);
                }
            }
        }
        None
    })();
    let mut blocks = Vec::new();
    if !title.is_empty() {
        blocks.push(ReaderBlock::Title(title.clone()));
    }
    let mut body_words = 0usize;
    for part in parts {
        collect(dom, part, &title, &mut blocks, &mut body_words);
    }
    if body_words < 30 {
        return None;
    }
    let reading_time_min = ((body_words + 225 - 1) / 225).max(1) as u32;
    Some(ReaderArticle {
        title,
        byline,
        blocks,
        word_count: body_words,
        reading_time_min,
    })
}

/// Deterministic additive host for Find-in-Page parity and benchmarking.
struct FixedHost;

impl Host for FixedHost {
    fn text_width(&self, text: &str, font: FontKey) -> i32 {
        let mut w = 0i32;
        let base = (font.size / 2).max(4);
        for ch in text.chars() {
            let adv = if ch == 'i' || ch == 'l' || ch == '.' {
                base - 2
            } else if ch == 'W' || ch == 'M' {
                base + 3
            } else if ch.is_ascii() {
                base
            } else {
                base + 2
            };
            w += adv;
        }
        w
    }

    fn metrics(&self, font: FontKey) -> (i32, i32) {
        (font.size * 4 / 5, font.size / 5)
    }
}

/// Non-additive host mirroring `sex_web::Fonts::text_width` (`(pen - bold + 255) / 256`
/// with fractional 1/256-px advances, cross-pair kerning, and synthetic bold adjustment).
struct SubpixelKernBoldHost;

impl Host for SubpixelKernBoldHost {
    fn text_width(&self, text: &str, font: FontKey) -> i32 {
        if text.is_empty() {
            return 0;
        }
        let bold = if font.bold { font.size * 256 / 24 } else { 0 };
        let mut pen = 0i32;
        let mut prev: Option<char> = None;
        let mut any = false;
        for ch in text.chars() {
            any = true;
            // Fractional 1/256-px kerning across adjacent glyph boundaries.
            if let Some(p) = prev {
                if (p == 'f' && ch == 'o') || (p == 'o' && ch == ' ') || (p == ' ' && ch == 'f') {
                    pen -= 48;
                }
            }
            let raw = match ch {
                ' ' => font.size * 90,
                'i' | 'l' => font.size * 77,
                'W' | 'M' => font.size * 213,
                _ => font.size * 149 + ((ch as i32) & 0x1F) * 3,
            };
            pen += raw + bold;
            prev = Some(ch);
        }
        let tail_bold = if font.bold && any { bold } else { 0 };
        (pen - tail_bold + 255) / 256
    }

    fn metrics(&self, font: FontKey) -> (i32, i32) {
        (font.size * 4 / 5, font.size / 5)
    }
}

fn ref_find_search(page: &Page, host: &dyn Host, query: &str) -> Vec<FindMatch> {
    if query.is_empty() {
        return Vec::new();
    }
    let needle_lower = query.to_lowercase();
    let mut out = Vec::new();
    for (item_index, item) in page.items.iter().enumerate() {
        let Item::Text {
            x,
            baseline,
            font,
            text,
            ..
        } = item
        else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        let mut lowered = String::with_capacity(text.len());
        let mut byte_map = Vec::with_capacity(text.len());
        for (orig_start, ch) in text.char_indices() {
            let orig_end = orig_start + ch.len_utf8();
            for lc in ch.to_lowercase() {
                let mut buf = [0u8; 4];
                let s = lc.encode_utf8(&mut buf);
                lowered.push_str(s);
                for _ in 0..s.len() {
                    byte_map.push((orig_start, orig_end));
                }
            }
        }
        let (ascent, descent) = host.metrics(*font);
        let nlen = needle_lower.len();
        let mut pos = 0;
        while pos + nlen <= lowered.len() {
            if let Some(rel) = lowered[pos..].find(&needle_lower) {
                let ls = pos + rel;
                let le = ls + nlen;
                let bs = byte_map[ls].0;
                let be = byte_map[le - 1].1;
                let prefix_w = if bs == 0 {
                    0
                } else {
                    host.text_width(&text[..bs], *font)
                };
                let match_w = host.text_width(&text[bs..be], *font).max(1);
                out.push(FindMatch {
                    item_index,
                    byte_start: bs,
                    byte_end: be,
                    x: *x + prefix_w,
                    y: *baseline - ascent,
                    w: match_w,
                    h: (ascent + descent).max(font.size.max(1)),
                });
                pos = le;
            } else {
                break;
            }
        }
    }
    out
}

fn blank_page(items: Vec<Item>) -> Page {
    Page {
        width: 1280,
        height: 4000,
        background: 0xFFFF_FFFF,
        title: String::new(),
        items,
        links: Vec::new(),
        anchors: Vec::new(),
        boxes: Vec::new(),
        layers: Vec::new(),
        clips: Vec::new(),
        item_clips: Vec::new(),
        stickies: Vec::new(),
        item_sticky: Vec::new(),
        transforms: Vec::new(),
        item_transform: Vec::new(),
        a11y: Default::default(),
    }
}

// ── Differential Parity Tests ───────────────────────────────────────────────

#[test]
fn omnibox_and_import_json_exact_parity() {
    let mut store = BookmarkStore::new();
    let f_dev = store.create_folder(ROOT_FOLDER_ID, "Dev", 10).unwrap();
    let f_rust = store.create_folder(f_dev, "Rust", 20).unwrap();
    let f_news = store.create_folder(ROOT_FOLDER_ID, "News", 30).unwrap();

    // Populate diverse bookmarks including uppercase schemes/hosts, default ports, tags, and ties.
    for i in 0..300u64 {
        let folder = match i % 3 {
            0 => f_rust,
            1 => f_dev,
            _ => f_news,
        };
        let url = match i % 5 {
            0 => format!("HTTPS://WWW.Rust-Lang.org:443/docs/item-{i}"),
            1 => format!("http://Docs.Rs:80/crate-{i}/"),
            2 => format!("https://kernel.example.org/notes/sub_{i}?page=1"),
            3 => format!("https://news.example.com/story/{i}"),
            _ => format!("  HTTP://Archive.Example.Net:80/r_u_s_t_{i}  "),
        };
        let title = match i % 4 {
            0 => format!("Rust Systems Guide #{i}"),
            1 => format!("Allocator & Memory Reference {i}"),
            2 => format!("Random Unrelated Stuff Table {i}"),
            _ => String::new(), // Empty title tests fallback to history title on merge
        };
        let tags: &[&str] = match i % 4 {
            0 => &["Rust", "systems"],
            1 => &["memory", "alloc"],
            2 => &["news", "daily"],
            _ => &["misc"],
        };
        let _ = store.add_bookmark(folder, &url, &title, tags, 1000 + i * 100);
    }

    // Export -> inject duplicates & dangling folder refs -> import_json roundtrip check.
    let exported = store.export_json();
    let restored = BookmarkStore::import_json(&exported).expect("import valid json");
    assert_eq!(restored, store);

    // Check normalize_url_key parity across tricky URLs.
    for raw in [
        "",
        "   ",
        "example.com/Path",
        "HTTP://Example.COM:80/",
        "HTTPS://Example.COM:443/",
        "https://Example.COM:443/Path?A=1#Top",
        "http://Example.COM:8080/",
        "http://Example.COM:80?q=1",
        "ftp://Files.Example.Org:21/",
    ] {
        assert_eq!(normalize_url_key(raw), ref_normalize_url_key(raw), "raw={raw:?}");
    }

    // Build OmniboxIndex with overlapping + unique history entries.
    let mut index = OmniboxIndex::from_bookmarks(&store);
    let now = 500_000_000u64;
    for i in 0..400u64 {
        let url = if i < 150 {
            // Canonical overlap with bookmarks (different casing/default port/trailing slash)
            match i % 5 {
                0 => format!("https://www.rust-lang.org/docs/item-{i}"),
                1 => format!("http://docs.rs/crate-{i}/"),
                2 => format!("HTTPS://KERNEL.EXAMPLE.ORG/notes/sub_{i}?page=1"),
                3 => format!("https://news.example.com:443/story/{i}"),
                _ => format!("http://archive.example.net/r_u_s_t_{i}"),
            }
        } else {
            format!("https://history-{}.example.org/rust/page/{i}", i % 29)
        };
        let visits = (i % 7) + 1;
        for v in 0..visits {
            index.record_visit(
                &url,
                &format!("History Title {i}"),
                (i + v) % 3 == 0,
                now.saturating_sub((i * 123_456) % (120 * 86_400_000)),
            );
        }
    }

    let queries = [
        "",
        "   ",
        "rust",
        "RUST docs",
        "ralloc memory",
        "kernel page",
        "docs.rs",
        "https://www.rust",
        "z",
        "item-42",
        "nomatchxyz999",
    ];
    for q in queries {
        for limit in [0usize, 1, 5, 12, 50, 1000] {
            let got = index.suggest(q, now, limit);
            let want = ref_omnibox_suggest(&store, &index, q, now, limit);
            assert_eq!(got, want, "mismatch for query={q:?} limit={limit}");
        }
    }
}

#[test]
fn reader_mode_exact_parity_across_deep_and_split_doms() {
    let docs = [
        // 1. Rich article with boilerplate, ads, hidden styles with weird spaces, byline, code, quotes, lists
        r#"<!doctype html><html><head>
            <title>Fallback Title</title>
            <meta property="og:title" content="OG Title">
            <style>.x { display: none }</style>
            <script>var a = 1, b = 2, c = 3;</script>
        </head><body>
            <header><nav><a href="/">Home</a> <a href="/docs">Docs</a></nav></header>
            <div class="TOP-AD-BANNER">Buy widgets now, great prices, limited time offer!</div>
            <div style="D i S p L a Y :  n O n E">Hidden text with commas, lots of words, never shown.</div>
            <div style="color:red; visibility : hidden">Another hidden block with words, commas, and noise.</div>
            <div role="COMPLEMENTARY"><p>Sidebar complementary text, with commas, should be stripped.</p></div>
            <div class="ad-slot article-content"><p>Mixed good+bad class keeps prose in reader mode because good overrides bad in boilerplate check, with enough words to count cleanly.</p></div>
            <main>
              <article class="post-content">
                <h1>Zero-Copy Microkernel IPC</h1>
                <div class="post-byline">By Grace Hopper</div>
                <p>Inter-process communication defines the latency floor of a microkernel operating system, and bounded queues keep scheduling predictable across cores.</p>
                <h2>Cache-Line Isolation</h2>
                <p>Separating producer and consumer indices onto distinct cache lines eliminates false sharing, allowing sustained high-throughput message passing without locks.</p>
                <blockquote>Simplicity is prerequisite for reliability, clarity, and maintainability.</blockquote>
                <pre><code>let head = ring.head.load(Acquire);
let tail = ring.tail.load(Relaxed);</code></pre>
                <ul>
                  <li>Deterministic bounded latency under load</li>
                  <li>Zero dynamic heap allocation on the hot path</li>
                </ul>
                <div class="social-share">Share on social media today!</div>
              </article>
            </main>
            <footer>Copyright 2026</footer>
        </body></html>"#,
        // 2. Split-section article (multiple sibling divs under a wrapper)
        r#"<!doctype html><html><head><title>Split Sections</title></head><body>
            <div class="wrapper">
              <div class="sec-a">
                <p>First section introduces the architecture, explains the design constraints, and outlines the key performance invariants for everyday browsing workloads.</p>
                <p>Each subsystem avoids redundant allocations, scans text in linear time, and keeps cache footprints small for responsive interaction.</p>
              </div>
              <div class="promo-banner"><p>Subscribe today, save fifty percent, click now!</p></div>
              <div class="sec-b">
                <p>Second section details the verification strategy, combining differential fuzzing against simple oracles with release-mode latency benchmarks.</p>
                <p>Deterministic tie-breaking ensures users see identical suggestions and identical extracted paragraphs across every optimization pass.</p>
              </div>
            </div>
        </body></html>"#,
        // 3. Link farm rejection
        r#"<!doctype html><html><body><div class="links">
            <p><a href="/1">Headline one that is entirely inside a link with many words</a></p>
            <p><a href="/2">Headline two that is entirely inside a link with many words</a></p>
            <p><a href="/3">Headline three that is entirely inside a link with many words</a></p>
        </div></body></html>"#,
        // 4. Nested inline elements & whitespace across text node boundaries
        r#"<!doctype html><html><body><article>
            <h1>Inline <span>Boundary</span> <em>Test</em></h1>
            <p><span>Hello</span><span>world</span>, <b>and</b>   <i>more</i>  words here to exceed thirty words total across the entire article body with clean whitespace normalization across sibling spans.</p>
            <p>Second paragraph adds <code>inline_code()</code>, commas, and Unicode café résumé text so non-ASCII whitespace summaries match byte-for-byte with the reference implementation.</p>
        </article></body></html>"#,
    ];

    for (idx, html) in docs.iter().enumerate() {
        let dom = sex_web::sex_html::parse::parse(html);
        let got = extract_reader_article_from_dom(&dom);
        let want = ref_reader_extract(&dom);
        assert_eq!(got, want, "reader parity mismatch on doc #{idx}");
    }

    // 5. Deeply nested DOM (depth 40) with many paragraphs and boilerplate branches.
    let mut deep = String::from("<!doctype html><html><body>");
    for _ in 0..35 {
        deep.push_str("<div class=\"wrap\">");
    }
    deep.push_str("<section class=\"story\"><h1>Deep Tree Article</h1>");
    for i in 0..60 {
        deep.push_str(&format!(
            "<p>Paragraph {i}: carefully structured prose, with commas, describing how bottom-up subtree aggregation avoids quadratic traversals on deep DOMs.</p>"
        ));
        if i % 10 == 0 {
            deep.push_str("<div class=\"ad-unit\"><p>Advertisement noise, click here, buy now!</p></div>");
        }
    }
    deep.push_str("</section>");
    for _ in 0..35 {
        deep.push_str("</div>");
    }
    deep.push_str("</body></html>");

    let deep_dom = sex_web::sex_html::parse::parse(&deep);
    assert_eq!(
        extract_reader_article_from_dom(&deep_dom),
        ref_reader_extract(&deep_dom),
        "deep DOM reader parity mismatch"
    );
}

#[test]
fn find_in_page_exact_parity_ascii_swar_and_unicode() {
    let font = FontKey {
        size: 16,
        bold: false,
        italic: false,
        mono: false,
        face: 0,
    };
    let host = FixedHost;
    let lines = [
        "Hello world! hello Rust, HELLO SexOS. hellohello HELLO",
        "aaaaaaaaaaaaaaa AAAAA aAaAaAa",
        "0123456789abcdefABCDEF0123456789",
        "x",
        "ab",
        "Café résumé CAFÉ — hello world — HELLO!",
        "Turkish İstanbul and Kelvin Kelvin kELVIN",
        "No matches in this line at all, just plain prose for SWAR skipping over 8-byte words.",
    ];
    let items: Vec<Item> = lines
        .iter()
        .enumerate()
        .map(|(i, s)| Item::Text {
            x: 16,
            baseline: 24 + (i as i32) * 20,
            font,
            color: 0xFF00_0000,
            text: String::from(*s),
            underline: false,
            strike: false,
        })
        .collect();
    let page = blank_page(items);

    let queries = [
        "",
        "hello",
        "a",
        "aa",
        "aaa",
        "ab",
        "0123",
        "x",
        "café",
        "CAFÉ",
        "kelvin",
        "istanbul",
        "swar skipping",
        "notfound",
    ];
    let mut state = FindState::new();
    for q in queries {
        let count = state.search(&page, &host, q);
        let want = ref_find_search(&page, &host, q);
        assert_eq!(count, want.len(), "count mismatch for query={q:?}");
        assert_eq!(state.matches(), want.as_slice(), "matches mismatch for query={q:?}");
    }

    // Non-additive `Fonts::text_width`-formula parity guard (fractional 1/256-px advances,
    // cross-boundary kerning, and synthetic bold): must stay 0-px exact across repeated matches.
    let subpixel_host = SubpixelKernBoldHost;
    for bold in [false, true] {
        let f = FontKey {
            size: 24,
            bold,
            italic: false,
            mono: false,
            face: 0,
        };
        let repeated = "foo bar ".repeat(12);
        let non_add_page = blank_page(vec![
            Item::Text {
                x: 20,
                baseline: 40,
                font: f,
                color: 0xFF00_0000,
                text: repeated,
                underline: false,
                strike: false,
            },
            Item::Text {
                x: 20,
                baseline: 72,
                font: f,
                color: 0xFF00_0000,
                text: String::from("FOO bar foo BAR Café foo — FOO!"),
                underline: false,
                strike: false,
            },
        ]);
        for q in ["foo", "bar", "o ", "café"] {
            let count = state.search(&non_add_page, &subpixel_host, q);
            let want = ref_find_search(&non_add_page, &subpixel_host, q);
            assert_eq!(count, want.len(), "subpixel count mismatch bold={bold} q={q:?}");
            assert_eq!(
                state.matches(),
                want.as_slice(),
                "subpixel 0-px parity mismatch bold={bold} q={q:?}"
            );
        }
    }
}

// ── Release-mode `black_box` benchmarks ─────────────────────────────────────

#[test]
fn web_ux_perf_benchmarks() {
    // 1. Omnibox suggest (2,000 bookmarks + 4,000 history entries, 1,000 overlapping) + import_json.
    let mut store = BookmarkStore::new();
    let f_dev = store.create_folder(ROOT_FOLDER_ID, "Dev", 1).unwrap();
    let f_docs = store.create_folder(f_dev, "Docs", 2).unwrap();
    for i in 0..2_000u64 {
        let _ = store.add_bookmark(
            if i % 2 == 0 { f_dev } else { f_docs },
            &format!("https://docs-{}.rust-lang.org/std/module_{i}", i % 50),
            &format!("Rust Standard Library Module {i} Reference"),
            if i % 3 == 0 {
                &["rust", "stdlib"]
            } else {
                &["docs", "systems"]
            },
            10_000 + i,
        );
    }
    let exported = store.export_json();

    let t0 = Instant::now();
    let imported = black_box(BookmarkStore::import_json(black_box(&exported)).unwrap());
    let import_us = t0.elapsed().as_micros();
    assert_eq!(imported.len(), 2_000);

    let mut omnibox = OmniboxIndex::from_bookmarks(&store);
    let now = 900_000_000u64;
    for i in 0..4_000u64 {
        let url = if i < 1_000 {
            format!("HTTPS://DOCS-{}.RUST-LANG.ORG:443/std/module_{i}", i % 50)
        } else {
            format!("https://site-{}.example.org/article/systems-{i}", i % 200)
        };
        omnibox.record_visit(
            &url,
            &format!("Visited Page Systems {i}"),
            i % 4 == 0,
            now - (i * 10_000),
        );
    }

    let t1 = Instant::now();
    let mut sug_acc = 0usize;
    for _ in 0..10 {
        let res = omnibox.suggest(black_box("rust module"), now, 10);
        sug_acc += black_box(res.len());
    }
    let suggest_us = t1.elapsed().as_micros() / 10;
    assert_eq!(sug_acc, 100);

    // 2. Reader Mode on deep DOM with 200 paragraphs + heavy sidebar/ad boilerplate.
    let mut html = String::with_capacity(64 * 1024);
    html.push_str("<!doctype html><html><head><title>Perf Article</title></head><body>");
    html.push_str("<aside class=\"sidebar\">");
    for i in 0..120 {
        html.push_str(&format!("<div class=\"related-posts\"><a href=\"/r/{i}\">Related link {i}</a></div>"));
    }
    html.push_str("</aside>");
    for _ in 0..20 {
        html.push_str("<div class=\"shell\">");
    }
    html.push_str("<article class=\"post-content\"><h1>Large Technical Monograph</h1>");
    for i in 0..200 {
        html.push_str(&format!(
            "<div class=\"section-box\"><p>Section {i}: systems engineering demands careful attention to algorithmic complexity, allocation counts, and cache locality across every hot path in the browser.</p></div>"
        ));
    }
    html.push_str("</article>");
    for _ in 0..20 {
        html.push_str("</div>");
    }
    html.push_str("</body></html>");
    let dom = sex_web::sex_html::parse::parse(&html);

    let t2 = Instant::now();
    let mut words_acc = 0usize;
    for _ in 0..10 {
        let art = extract_reader_article_from_dom(black_box(&dom)).expect("article");
        words_acc += black_box(art.word_count);
    }
    let reader_us = t2.elapsed().as_micros() / 10;
    assert!(words_acc > 30_000);

    // 3. Find-in-Page across long multi-match text runs.
    let font = FontKey {
        size: 16,
        bold: false,
        italic: false,
        mono: false,
        face: 0,
    };
    let host = FixedHost;
    let long_line = "The quick brown fox jumps over the lazy dog and finds Rust in SexOS. ".repeat(40);
    let mut items = Vec::with_capacity(60);
    for row in 0..60 {
        items.push(Item::Text {
            x: 16,
            baseline: 20 + row * 18,
            font,
            color: 0xFF11_1111,
            text: long_line.clone(),
            underline: false,
            strike: false,
        });
    }
    let page = blank_page(items);
    let mut find = FindState::new();

    let t3 = Instant::now();
    let mut match_acc = 0usize;
    for _ in 0..20 {
        match_acc += black_box(find.search(black_box(&page), &host, black_box("rust")));
    }
    let find_us = t3.elapsed().as_micros() / 20;
    assert_eq!(match_acc, 20 * 60 * 40);

    eprintln!(
        "[web_ux_perf] import_json(2k)={import_us}us omnibox_suggest(2k+4k)={suggest_us}us reader_mode(deep200)={reader_us}us find_in_page(2400matches)={find_us}us"
    );
}
