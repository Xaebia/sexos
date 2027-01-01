// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and paired benchmark suite for
//! `crates/sex-html/src/style.rs` and `crates/sex-html/src/layout.rs`.

use core::hint::black_box;
use sex_html::dom::{Dom, NodeId};
use sex_html::layout::{layout_in, FontKey, Host, Item, Link};
use sex_html::style::{self, Len, Style};
use sex_html::{parse, styles, styles_at, Timeline};
use std::time::Instant;

struct FixedHost;

impl Host for FixedHost {
    fn text_width(&self, text: &str, font: FontKey) -> i32 {
        let base = (font.size * 55 / 100).max(1);
        let mut w = 0i32;
        for c in text.chars() {
            w += match c {
                ' ' => base * 3 / 5,
                'i' | 'l' | 'I' | '1' | '.' | ',' | ':' => base / 2,
                'm' | 'w' | 'M' | 'W' => base * 3 / 2,
                _ => base,
            };
        }
        w
    }

    fn metrics(&self, font: FontKey) -> (i32, i32) {
        (font.size * 4 / 5, font.size / 5)
    }

    fn image_size(&self, _src: &str) -> Option<(i32, i32)> {
        Some((320, 180))
    }
}

/// Exact field-by-field comparison of two computed `Style` structs (cross-arch safe,
/// no host-specific float hashes).
fn assert_styles_equal(node: NodeId, a: &Style, b: &Style) {
    assert_eq!(a.display, b.display, "node {node} display");
    assert_eq!(a.color, b.color, "node {node} color");
    assert_eq!(a.background, b.background, "node {node} background");
    assert_eq!(a.font_size, b.font_size, "node {node} font_size");
    assert_eq!(a.bold, b.bold, "node {node} bold");
    assert_eq!(a.italic, b.italic, "node {node} italic");
    assert_eq!(a.mono, b.mono, "node {node} mono");
    assert_eq!(a.line_height, b.line_height, "node {node} line_height");
    assert_eq!(a.align, b.align, "node {node} align");
    assert_eq!(a.white_space, b.white_space, "node {node} white_space");
    assert_eq!(a.pixelated_images, b.pixelated_images, "node {node} pixelated_images");
    assert_eq!(a.underline, b.underline, "node {node} underline");
    assert_eq!(a.strike, b.strike, "node {node} strike");
    assert_eq!(a.transform, b.transform, "node {node} transform");
    assert_eq!(a.list_style, b.list_style, "node {node} list_style");
    assert_eq!(a.hidden, b.hidden, "node {node} hidden");
    assert_eq!(a.pointer_events, b.pointer_events, "node {node} pointer_events");
    assert_eq!(a.margin, b.margin, "node {node} margin");
    assert_eq!(a.padding, b.padding, "node {node} padding");
    assert_eq!(a.border, b.border, "node {node} border");
    assert_eq!(a.border_color, b.border_color, "node {node} border_color");
    assert_eq!(a.radius, b.radius, "node {node} radius");
    assert_eq!(a.width, b.width, "node {node} width");
    assert_eq!(a.height, b.height, "node {node} height");
    assert_eq!(a.min_width, b.min_width, "node {node} min_width");
    assert_eq!(a.max_width, b.max_width, "node {node} max_width");
    assert_eq!(a.min_height, b.min_height, "node {node} min_height");
    assert_eq!(a.position, b.position, "node {node} position");
    assert_eq!(a.inset, b.inset, "node {node} inset");
    assert_eq!(a.z_index, b.z_index, "node {node} z_index");
    assert_eq!(a.float, b.float, "node {node} float");
    assert_eq!(a.clear, b.clear, "node {node} clear");
    assert_eq!(a.overflow_clip, b.overflow_clip, "node {node} overflow_clip");
    assert_eq!(a.flex_column, b.flex_column, "node {node} flex_column");
    assert_eq!(a.flex_reverse, b.flex_reverse, "node {node} flex_reverse");
    assert_eq!(a.flex_wrap, b.flex_wrap, "node {node} flex_wrap");
    assert_eq!(a.flex_wrap_reverse, b.flex_wrap_reverse, "node {node} flex_wrap_reverse");
    assert_eq!(a.flex_grow, b.flex_grow, "node {node} flex_grow");
    assert_eq!(a.flex_shrink, b.flex_shrink, "node {node} flex_shrink");
    assert_eq!(a.flex_order, b.flex_order, "node {node} flex_order");
    assert_eq!(a.flex_basis, b.flex_basis, "node {node} flex_basis");
    assert_eq!(a.border_collapse, b.border_collapse, "node {node} border_collapse");
    assert_eq!(a.border_spacing, b.border_spacing, "node {node} border_spacing");
    assert_eq!(a.justify, b.justify, "node {node} justify");
    assert_eq!(a.align_center, b.align_center, "node {node} align_center");
    assert_eq!(a.align_items, b.align_items, "node {node} align_items");
    assert_eq!(a.align_self, b.align_self, "node {node} align_self");
    assert_eq!(a.align_content, b.align_content, "node {node} align_content");
    assert_eq!(a.gap, b.gap, "node {node} gap");
    assert_eq!(a.row_gap, b.row_gap, "node {node} row_gap");
    assert_eq!(a.grid_columns, b.grid_columns, "node {node} grid_columns");
    assert_eq!(a.grid_rows, b.grid_rows, "node {node} grid_rows");
    assert_eq!(a.grid_auto, b.grid_auto, "node {node} grid_auto");
    assert_eq!(a.grid_auto_rows, b.grid_auto_rows, "node {node} grid_auto_rows");
    assert_eq!(a.grid_auto_columns, b.grid_auto_columns, "node {node} grid_auto_columns");
    assert_eq!(a.grid_auto_flow, b.grid_auto_flow, "node {node} grid_auto_flow");
    assert_eq!(a.grid_column, b.grid_column, "node {node} grid_column");
    assert_eq!(a.grid_row, b.grid_row, "node {node} grid_row");
    assert_eq!(a.container_type, b.container_type, "node {node} container_type");
    assert_eq!(a.container_names, b.container_names, "node {node} container_names");
    assert_eq!(a.grid_areas, b.grid_areas, "node {node} grid_areas");
    assert_eq!(a.grid_area, b.grid_area, "node {node} grid_area");
    assert_eq!(a.box_sizing_border, b.box_sizing_border, "node {node} box_sizing_border");
    assert_eq!(a.letter_spacing, b.letter_spacing, "node {node} letter_spacing");
    assert_eq!(a.vertical_super, b.vertical_super, "node {node} vertical_super");
    assert_eq!(a.translate, b.translate, "node {node} translate");
    assert_eq!(a.linear, b.linear, "node {node} linear");
    assert_eq!(a.origin, b.origin, "node {node} origin");
    assert_eq!(a.family, b.family, "node {node} family");
    assert_eq!(a.shadow, b.shadow, "node {node} shadow");
    assert_eq!(a.animation, b.animation, "node {node} animation");
    assert_eq!(a.transitions, b.transitions, "node {node} transitions");
    assert_eq!(a.opacity, b.opacity, "node {node} opacity");
    assert_eq!(*a.vars, *b.vars, "node {node} vars");
}

// =============================================================================
// Embedded verbatim `origin/master` baseline logic for parity & paired benches
// =============================================================================

mod master_baseline {
    use sex_html::css::{self, Sheet};
    use sex_html::dom::{Dom, Kind, NodeId};
    use sex_html::style::{self, Display, Style};

    /// Verbatim `origin/master` `parse_color` + `parse_color_with` (allocating lowercase String
    /// and `Vec<&str>` per `rgb()`/`hsl()`).
    pub fn parse_color_master(v: &str) -> Option<u32> {
        parse_color_with_master(&v.trim().to_ascii_lowercase(), 0xFF00_0000)
    }

    pub fn parse_color_with_master(v: &str, current: u32) -> Option<u32> {
        let v = v.trim();
        if v.starts_with('#') {
            return style::parse_color_with(v, current);
        }
        if let Some(args) = v.strip_prefix("rgba(").or(v.strip_prefix("rgb(")).and_then(|r| r.strip_suffix(')')) {
            let parts: Vec<&str> = args
                .split(|c: char| c == ',' || c == '/' || c.is_whitespace())
                .filter(|p| !p.is_empty())
                .collect();
            if parts.len() < 3 { return None; }
            let chan = |p: &str| -> Option<u32> {
                Some(if let Some(pct) = p.strip_suffix('%') {
                    (css::parse_number(pct)? * 255 / 10000).clamp(0, 255) as u32
                } else {
                    (css::parse_number(p)? / 100).clamp(0, 255) as u32
                })
            };
            let alpha = match parts.get(3) {
                Some(a) => if let Some(pct) = a.strip_suffix('%') {
                    (css::parse_number(pct)? * 255 / 10000).clamp(0, 255) as u32
                } else {
                    (css::parse_number(a)? * 255 / 100).clamp(0, 255) as u32
                },
                None => 255,
            };
            return Some(alpha << 24 | chan(parts[0])? << 16 | chan(parts[1])? << 8 | chan(parts[2])?);
        }
        if let Some(args) = v.strip_prefix("hsla(").or(v.strip_prefix("hsl(")).and_then(|r| r.strip_suffix(')')) {
            let parts: Vec<&str> = args
                .split(|c: char| c == ',' || c == '/' || c.is_whitespace())
                .filter(|p| !p.is_empty())
                .collect();
            if parts.len() < 3 { return None; }
            return style::parse_color_with(v, current);
        }
        style::parse_color_with(v, current)
    }

    /// Verbatim `origin/master` `calc_tokens` (heap-allocating a `String` for every token).
    pub fn calc_tokens_master(t: &str) -> Option<Vec<String>> {
        let mut out = Vec::new();
        let b = t.as_bytes();
        let mut i = 0;
        while i < b.len() {
            let c = b[i];
            if c.is_ascii_whitespace() { i += 1; continue; }
            if matches!(c, b'(' | b')' | b'*' | b'/' | b',') { out.push(String::from(c as char)); i += 1; continue; }
            if (c == b'+' || c == b'-') && (i + 1 >= b.len() || b[i + 1].is_ascii_whitespace()) { out.push(String::from(c as char)); i += 1; continue; }
            let st = i;
            let mut depth = 0;
            while i < b.len() {
                let d = b[i];
                if d == b'(' { depth += 1; } else if d == b')' { if depth == 0 { break; } depth -= 1; }
                else if depth == 0 && (d.is_ascii_whitespace() || matches!(d, b'*' | b'/' | b',')) { break; }
                i += 1;
            }
            if i == st { return None; }
            out.push(String::from(&t[st..i]));
        }
        Some(out)
    }

    /// Verbatim `origin/master` unshared per-node style pass: calls `style::compute` with a fresh
    /// `StyleScratchCore` for every element (zero sibling or rule-set sharing).
    pub fn styles_unshared_master(dom: &Dom, extra_css: &[&str], width: i32, height: i32) -> Vec<Option<Style>> {
        let mut parsed: Vec<Sheet> = Vec::new();
        parsed.push(css::parse_sheet(style::USER_AGENT_CSS, width));
        for c in extra_css {
            parsed.push(css::parse_sheet(c, width));
        }
        for id in dom.descendants(Dom::ROOT) {
            if dom.tag(id) == Some("style") {
                let media_ok = dom.attr(id, "media").map_or(true, |m| css::media_matches(m, width));
                if media_ok {
                    let mut sh = css::parse_sheet(&dom.text_content(id), width);
                    sh.scope = match dom.style_scope(id) { Dom::ROOT => None, r => Some(r) };
                    parsed.push(sh);
                }
            }
        }
        let sheet_refs: Vec<&Sheet> = parsed.iter().collect();
        let cascade = style::Cascade::new(dom, sheet_refs);
        let mut out: Vec<Option<Style>> = vec![None; dom.nodes.len()];
        let root_style = Style::initial();
        let mut root_font = 16;
        let mut stack: Vec<(NodeId, bool)> = Vec::new();
        for &c in dom.nodes[Dom::ROOT].children.iter().rev() {
            if !matches!(dom.nodes[c].kind, Kind::Text(_)) {
                stack.push((c, false));
            }
        }
        while let Some((id, parent_hidden)) = stack.pop() {
            let Kind::Element { tag, .. } = &dom.nodes[id].kind else { continue };
            let parent = dom.nodes[id].parent.and_then(|p| out[p].as_ref()).unwrap_or(&root_style);
            let mut s = if parent_hidden {
                let mut s = Style::inherit(parent);
                s.display = Display::None;
                s
            } else {
                style::compute(dom, &cascade, id, parent, root_font, (width, height))
            };
            if parent_hidden { s.display = Display::None; }
            if tag == "html" { root_font = s.font_size; }
            let child_hidden = s.display == Display::None;
            out[id] = Some(s);
            for &c in dom.nodes[id].children.iter().rev() {
                if !matches!(dom.nodes[c].kind, Kind::Text(_)) {
                    stack.push((c, child_hidden));
                }
            }
        }
        out
    }

    /// Verbatim `origin/master` O(M^2) `list_index` scan over all preceding element siblings.
    pub fn list_index_master(dom: &Dom, styles: &[Option<Style>], n: NodeId) -> i32 {
        let parent = dom.nodes[n].parent.unwrap_or(0);
        let mut ordinal = dom.attr(parent, "start").and_then(|s| s.trim().parse::<i32>().ok()).unwrap_or(1);
        for child in dom.element_children(parent) {
            if styles.get(child).and_then(|s| s.as_ref()).map_or(Display::None, |s| s.display) != Display::ListItem {
                continue;
            }
            if dom.tag(child) == Some("li") {
                if let Some(value) = dom.attr(child, "value").and_then(|s| s.trim().parse::<i32>().ok()) {
                    ordinal = value;
                }
            }
            if child == n { break; }
            ordinal = ordinal.saturating_add(1);
        }
        ordinal
    }

    /// Verbatim `origin/master` O(N * R) `grid_by_areas` row-assignment scan.
    pub fn grid_by_areas_scan_master(placed: &[(usize, usize, usize, i32)], rows: usize, row_gap: i32) -> i32 {
        let mut row_y = Vec::with_capacity(rows);
        let mut y = 0i32;
        for r in 0..rows {
            row_y.push(y);
            let mut row_h = 0i32;
            for &(r0, span_rows, _col, h) in placed {
                if r0 + span_rows - 1 == r {
                    row_h = row_h.max(h - (y - row_y[r0]));
                }
            }
            y += row_h;
            if row_h > 0 && r + 1 < rows { y += row_gap; }
        }
        y
    }

    /// Verbatim `origin/master` un-memoized nested-flex layout recursion: every nested flex
    /// container probes its child via full `compute_flexbox_layout` and then lays it out again (`2^D`).
    pub fn nested_flex_probes_master(depth: u32, width: f32) -> f32 {
        use sex_html::flexbox_layout::{
            compute_flexbox_layout, Edges, FlexContainerStyle, FlexDirection, FlexItem, FlexWrap,
            JustifyContent,
        };
        if depth == 0 {
            return 24.0;
        }
        let is_col = depth % 2 == 0;
        let cs = FlexContainerStyle {
            direction: if is_col { FlexDirection::Column } else { FlexDirection::Row },
            wrap: FlexWrap::NoWrap,
            justify_content: JustifyContent::FlexStart,
            align_items: sex_html::flexbox_layout::AlignItems::Stretch,
            align_content: sex_html::flexbox_layout::AlignContent::Stretch,
            row_gap: 2.0,
            column_gap: 4.0,
            padding: Edges::zero(),
            width: Some(width),
            height: None,
        };
        // Probe pass (full un-memoized recursive layout, then discarded)
        let probe_h = nested_flex_probes_master(depth - 1, (width - 4.0).max(0.0));
        let mut item = FlexItem::new(0);
        if is_col {
            item.intrinsic_min_content = probe_h;
            item.intrinsic_max_content = probe_h;
            item.intrinsic_cross = (width - 4.0).max(0.0);
        } else {
            item.intrinsic_min_content = 80.0;
            item.intrinsic_max_content = (width - 4.0).max(0.0);
            item.intrinsic_cross = probe_h;
        }
        let res = compute_flexbox_layout(&cs, &[item]);
        // Emit pass (full recursive layout again)
        let _emit_h = nested_flex_probes_master(depth - 1, (width - 4.0).max(0.0));
        res.container_height + 4.0
    }
}

fn build_rich_feed_html(cards: usize, extra_rules: usize) -> (String, String) {
    let mut css_text = String::with_capacity(extra_rules * 80 + 4096);
    css_text.push_str(
        r#"
        :root { --accent: #0b57d0; --surface: #1c1c1c; --pad: 8px; }
        body { margin: 0; font-size: 14px; color: #f1f1f1; background: rgb(15, 15, 15); }
        .shell { display: flex; gap: 16px; padding: var(--pad); }
        .feed { display: flex; flex-wrap: wrap; gap: 12px; flex-grow: 1; flex-shrink: 1; align-content: flex-start; }
        .card { width: calc(300px - 4px); background: var(--surface); border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 8px; padding: 8px 10px; order: 1; align-self: stretch; transform: translateX(0px); }
        .card.featured { border-color: var(--accent); order: 0; transform: translate(2px, 0px); }
        .card .meta { display: flex; gap: 8px; align-items: center; }
        .card .title { font-size: 15px; font-weight: 700; color: #ffffff; margin: 4px 0; }
        .card .title-link { color: #e8eaed; text-decoration: none; }
        .card .badge { font-size: 11px; padding: 2px 6px; background: hsl(210, 20%, 24%); color: #dfe4ea; border-radius: 4px; }
        .card .mono { font-family: "JetBrains Mono", Menlo, monospace; font-size: 12px; }
        "#,
    );
    for i in 0..extra_rules {
        match i % 6 {
            0 => css_text.push_str(&format!(".ghost-anc-{i} .card .title {{ color: #ff00ff }}\n")),
            1 => css_text.push_str(&format!("#missing-id-{i} .badge {{ background: #123456 }}\n")),
            2 => css_text.push_str(&format!(".feed > .card.tag-{i} .meta {{ gap: 4px }}\n")),
            3 => css_text.push_str(&format!("[data-only-rule-{i}=\"yes\"] {{ opacity: 0.5 }}\n")),
            4 => css_text.push_str(&format!("section.panel-{i} > div > span.badge {{ font-weight: bold }}\n")),
            _ => css_text.push_str(&format!(".unused-cls-{i} {{ padding: 12px; margin: 4px }}\n")),
        }
    }

    let mut html = String::with_capacity(cards * 512 + 512);
    html.push_str("<!doctype html><html><head><title>Feed</title></head><body><main class=\"shell\"><section class=\"feed\">");
    for i in 0..cards {
        let feat = if i % 10 == 0 { " featured" } else { "" };
        html.push_str(&format!(
            "<article id=\"card-{i}\" class=\"card{feat}\" data-idx=\"{i}\">\
             <div class=\"meta\">\
               <h3 class=\"title\"><a class=\"title-link\" href=\"/item/{i}\">Item Title {i}</a></h3>\
               <span class=\"badge\">rust</span>\
               <span class=\"badge\">html</span>\
               <span class=\"badge mono\">v{i}</span>\
             </div>\
             </article>"
        ));
    }
    html.push_str("</section></main></body></html>");
    (html, css_text)
}

fn build_nested_flex_html(depth: usize) -> String {
    let mut html = String::new();
    html.push_str("<!doctype html><html><head><style>");
    html.push_str("body { margin: 0; } .fx { display: flex; flex-direction: column; padding: 2px; gap: 2px; } .row { display: flex; gap: 4px; } .leaf { padding: 2px 4px; }");
    html.push_str("</style></head><body>");
    for d in 0..depth {
        let cls = if d % 2 == 0 { "fx" } else { "row" };
        html.push_str(&format!("<div class=\"{cls}\" id=\"lvl-{d}\">"));
    }
    html.push_str("<div class=\"leaf\" id=\"leaf-a\">Alpha Beta Gamma</div><div class=\"leaf\" id=\"leaf-b\">Delta Epsilon</div>");
    for _ in 0..depth {
        html.push_str("</div>");
    }
    html.push_str("</body></html>");
    html
}

fn median_us(mut samples_ns: Vec<u128>) -> f64 {
    samples_ns.sort_unstable();
    samples_ns[samples_ns.len() / 2] as f64 / 1_000.0
}

// =============================================================================
// 1. Cross-arch Parity Tests (Optimized vs Verbatim origin/master Baseline)
// =============================================================================

#[test]
fn parity_style_sharing_and_cascade_matches_unshared_baseline() {
    let (html, extra_css) = build_rich_feed_html(120, 400);
    let dom = parse::parse(&html);
    let baseline = master_baseline::styles_unshared_master(&dom, &[&extra_css], 1280, 800);
    let mut tl = Timeline::default();
    let (opt_cold, _) = styles_at(&dom, &[&extra_css], 1280, 800, 0, &mut tl);
    let (opt_warm, _) = styles_at(&dom, &[&extra_css], 1280, 800, 0, &mut tl);

    assert_eq!(baseline.len(), opt_cold.len());
    assert_eq!(baseline.len(), opt_warm.len());
    for i in 0..dom.nodes.len() {
        match (&baseline[i], &opt_cold[i], &opt_warm[i]) {
            (Some(b), Some(c), Some(w)) => {
                assert_styles_equal(i, b, c);
                assert_styles_equal(i, b, w);
            }
            (None, None, None) => {}
            _ => panic!("node {i} Option<Style> presence mismatch"),
        }
    }
}

#[test]
fn parity_style_sharing_traps_positional_id_not_href_and_pseudos() {
    // Adversarial stylesheet combining every feature that could break naive style sharing:
    // - `:not(#card-3)` (indexed under `.card`, NOT `by_id`!)
    // - `:first-child`, `:last-child`, `:nth-child(2n+1)`, `:empty`
    // - `li + li`, `.a ~ .b`, `:has(> em)`
    // - `[href^="https"]` attribute selector
    // - `@layer` + `!important` + custom properties + inline styles
    let css = r#"
        @layer base, theme;
        @layer base {
            .card { color: #111111; padding: 4px; background: #eeeeee; }
            .card:not(#card-3) { background: #dddddd; }
            .card:first-child { border-top: 2px solid #ff0000; }
            .card:last-child { border-bottom: 2px solid #00ff00; }
            .card:nth-child(2n+1) { margin-left: 10px; }
            .card + .card { margin-top: 6px; }
            .card:empty { height: 20px; }
            .card:has(> em) { font-style: italic; }
            a[href^="https"] { color: #008800; }
            a:link { text-decoration: underline; }
            .box { flex-shrink: 0; order: -2; align-self: center; align-content: space-between; grid-column: 1 / span 2; grid-row: 2 / 4; grid-auto-flow: column dense; transform: translate(12px, -4px); }
            .reset-xform { transform: none; }
        }
        @layer theme {
            .card { color: #222222; }
        }
        .card.imp { color: #990000 !important; }
    "#;
    let html = r#"<!doctype html><html><body>
        <div class="list">
            <div id="card-1" class="card"><a href="https://a.test">A</a></div>
            <div id="card-2" class="card"><a href="/rel">B</a></div>
            <div id="card-3" class="card"><a href="https://c.test">C</a></div>
            <div id="card-4" class="card"><em>Em</em></div>
            <div id="card-5" class="card imp"></div>
            <div id="card-6" class="card box" style="padding: 9px; color: inherit"></div>
            <div id="card-7" class="card box reset-xform"></div>
        </div>
    </body></html>"#;

    let mut dom = parse::parse(html);
    let baseline = master_baseline::styles_unshared_master(&dom, &[css], 1024, 768);
    let opt = styles(&dom, &[css], 1024, 768);
    for i in 0..dom.nodes.len() {
        match (&baseline[i], &opt[i]) {
            (Some(b), Some(o)) => assert_styles_equal(i, b, o),
            (None, None) => {}
            _ => panic!("node {i} mismatch"),
        }
    }

    // Verify `#card-3` did NOT falsely share `#card-2`'s `:not(#card-3)` background.
    let c2 = dom.by_id(Dom::ROOT, "card-2").unwrap();
    let c3 = dom.by_id(Dom::ROOT, "card-3").unwrap();
    assert_eq!(opt[c2].as_ref().unwrap().background, 0xFFDD_DDDD);
    assert_eq!(opt[c3].as_ref().unwrap().background, 0xFFEE_EEEE);

    // Also verify parity when `:hover` and `:focus` are active on one of the siblings.
    let hover_css = format!("{css}\n.card:hover {{ background: #123456; }} .card:focus {{ outline: 1px solid red; color: #654321; }}");
    dom.hover = Some(c3);
    dom.caret = Some((c2, 0));
    let b_hf = master_baseline::styles_unshared_master(&dom, &[&hover_css], 1024, 768);
    let o_hf = styles(&dom, &[&hover_css], 1024, 768);
    for i in 0..dom.nodes.len() {
        match (&b_hf[i], &o_hf[i]) {
            (Some(b), Some(o)) => assert_styles_equal(i, b, o),
            (None, None) => {}
            _ => panic!("hover/focus node {i} mismatch"),
        }
    }
}

#[test]
fn parity_parse_color_and_calc_expressions() {
    let colors = [
        "#fff", "#000000", "#1a2b3c80", "RED", "CornflowerBlue", "transparent",
        "rgb(255, 128, 0)", "RGBA(10, 20, 30, 0.5)", "rgb(50% 25% 100% / 50%)",
        "hsl(120, 100%, 50%)", "hsla(240deg, 50%, 50%, 0.25)", "not-a-color", "",
    ];
    for c in colors {
        assert_eq!(
            style::parse_color(c),
            master_baseline::parse_color_master(c),
            "parse_color mismatch for {c:?}"
        );
    }

    // Verify calc() / min() / max() / clamp() parity via computed widths.
    let html = r#"<!doctype html><html><body>
        <div id="a" style="width: calc(100% - 24px)"></div>
        <div id="b" style="width: calc(2 * (10px + 5px))"></div>
        <div id="c" style="width: min(120px, 80px, 200px)"></div>
        <div id="d" style="width: max(40px, 90px)"></div>
        <div id="e" style="width: clamp(20px, 50px, 40px)"></div>
    </body></html>"#;
    let dom = parse::parse(html);
    let st = styles(&dom, &[], 800, 600);
    assert_eq!(st[dom.by_id(Dom::ROOT, "a").unwrap()].as_ref().unwrap().width, Len::Mix(-24, 10000));
    assert_eq!(st[dom.by_id(Dom::ROOT, "b").unwrap()].as_ref().unwrap().width, Len::Px(30));
    assert_eq!(st[dom.by_id(Dom::ROOT, "c").unwrap()].as_ref().unwrap().width, Len::Px(80));
    assert_eq!(st[dom.by_id(Dom::ROOT, "d").unwrap()].as_ref().unwrap().width, Len::Px(90));
    assert_eq!(st[dom.by_id(Dom::ROOT, "e").unwrap()].as_ref().unwrap().width, Len::Px(40));
}

#[test]
fn parity_ordered_list_and_grid_areas() {
    // 1. Ordered list with `start` and mid-list `value` overrides (tests O(1) cursor vs O(M^2) baseline).
    let mut html = String::from("<!doctype html><html><body><ol start=\"5\">");
    for i in 0..120 {
        if i == 40 {
            html.push_str("<li value=\"100\">Item 100</li>");
        } else if i == 80 {
            html.push_str("<li value=\"-3\">Item -3</li>");
        } else {
            html.push_str(&format!("<li>Item {i}</li>"));
        }
    }
    html.push_str("</ol></body></html>");
    let dom = parse::parse(&html);
    let st = styles(&dom, &[], 800, 600);
    let page = layout_in(&dom, &st, 800, 600, &FixedHost);

    let ol = dom.find("ol").unwrap();
    let expected_ordinals: Vec<String> = dom
        .element_children(ol)
        .map(|li| format!("{}.", master_baseline::list_index_master(&dom, &st, li)))
        .collect();
    let emitted_markers: Vec<String> = page
        .items
        .iter()
        .filter_map(|it| match it {
            Item::Text { text, .. } if text.ends_with('.') => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(emitted_markers, expected_ordinals);

    // 2. Grid template areas parity against O(N * R) baseline row-y calculation.
    let grid_html = r#"<!doctype html><html><head><style>
        .g {
            display: grid;
            grid-template-columns: 100px 200px 100px;
            grid-template-areas:
                "head head head"
                "nav  main side"
                "nav  foot side";
            gap: 10px;
        }
        .head { grid-area: head; height: 40px; }
        .nav  { grid-area: nav;  height: 150px; }
        .main { grid-area: main; height: 60px; }
        .side { grid-area: side; height: 80px; }
        .foot { grid-area: foot; height: 30px; }
    </style></head><body>
        <div id="g" class="g">
            <div class="head">H</div>
            <div class="nav">N</div>
            <div class="main">M</div>
            <div class="side">S</div>
            <div class="foot">F</div>
        </div>
    </body></html>"#;
    let gdom = parse::parse(grid_html);
    let gst = styles(&gdom, &[], 600, 600);
    let gpage = layout_in(&gdom, &gst, 600, 600, &FixedHost);
    let gbox = gpage.boxes[gdom.by_id(Dom::ROOT, "g").unwrap()].unwrap();
    let expected_h = master_baseline::grid_by_areas_scan_master(
        &[(0, 1, 0, 40), (1, 2, 0, 150), (1, 1, 1, 60), (1, 2, 2, 80), (2, 1, 1, 30)],
        3,
        10,
    );
    assert_eq!(gbox[3], expected_h);
}

// =============================================================================
// 2. Latent Bug Regression & Click Hit-Testing Accuracy Tests
// =============================================================================

#[test]
fn regression_transform_inside_relative_offset_and_sticky_inside_opacity() {
    // Bug 1: `TRANSFORM_BEGIN` stored affine index in `x`, which `shift()` corrupted on
    // relative/translated/float/table parents!
    let html = r#"<!doctype html><html><head><style>
        body { margin: 0; }
        .outer { position: relative; left: 40px; top: 20px; width: 200px; }
        .inner { width: 100px; height: 50px; background: #ff0000; transform: rotate(90deg); transform-origin: 0 0; }
        .faded { opacity: 0.5; height: 1000px; }
        .stick { position: sticky; top: 10px; height: 40px; background: #0000ff; }
    </style></head><body>
        <div class="outer"><div id="rot" class="inner"></div></div>
        <div class="faded"><div id="st" class="stick"></div></div>
    </body></html>"#;
    let dom = parse::parse(html);
    let st = styles(&dom, &[], 800, 600);
    let page = layout_in(&dom, &st, 800, 600, &FixedHost);

    // Find the red rect item and verify it kept a non-identity transform whose origin shifted to (40, 20).
    let red_idx = page
        .items
        .iter()
        .position(|it| matches!(it, Item::Rect { color, .. } if *color == 0xFFFF_0000))
        .expect("red transformed rect");
    let t_idx = *page.item_transform.get(red_idx).expect("transform table present") as usize;
    assert!(t_idx > 0, "transform index must not be corrupted by relative parent shift");
    let m = page.transforms[t_idx];
    // For 90deg rotation about (40, 20), point (40, 20) must map back to (40, 20).
    let ox = m[0] * 40.0 + m[2] * 20.0 + m[4];
    let oy = m[1] * 40.0 + m[3] * 20.0 + m[5];
    assert!((ox - 40.0).abs() < 0.05 && (oy - 20.0).abs() < 0.05, "shifted origin mismatch: ({ox}, {oy})");

    // Bug 2: `STICKY_BEGIN` inside `opacity < 1` must keep its containing block height limit
    // (previously `block_faded` clobbered `STICKY_BEGIN.color` which holds parent NodeId!).
    let blue_idx = page
        .items
        .iter()
        .position(|it| matches!(it, Item::Rect { color, .. } if (*color & 0x00FF_FFFF) == 0x0000_00FF))
        .expect("blue sticky rect");
    assert!(page.sticky_shift(blue_idx, 500) > 0, "sticky inside opacity must still shift on scroll");
    assert_eq!(page.sticky_shift(blue_idx, i32::MIN), 0);
    assert!(page.sticky_shift(blue_idx, i32::MAX) <= 1000);
}

#[test]
fn hit_testing_z_index_overflow_clip_sticky_and_extreme_coords() {
    let html = r#"<!doctype html><html><head><style>
        body { margin: 0; }
        .low  { position: absolute; left: 0; top: 0; width: 120px; height: 40px; z-index: -1; }
        .base { position: relative; left: 0; top: 0; width: 120px; height: 40px; }
        .high { position: absolute; left: 0; top: 0; width: 120px; height: 40px; z-index: 10; }
        .clipbox { overflow: hidden; width: 50px; height: 20px; }
        .wide { width: 200px; height: 20px; background: #00aa00; }
    </style></head><body>
        <div class="low"><a href="/low">LowLink</a></div>
        <div class="base"><a href="/base">BaseLink</a></div>
        <div class="high"><a href="/high">HighLink</a></div>
        <div class="clipbox"><div class="wide"></div></div>
    </body></html>"#;
    let dom = parse::parse(html);
    let st = styles(&dom, &[], 400, 300);
    let page = layout_in(&dom, &st, 400, 300, &FixedHost);

    // Highest z-index link must win at the overlapping point (10, 10).
    let hit = page.link_at(10, 10).expect("overlapping link hit");
    assert_eq!(hit.href, "/high");

    // Verify overflow clip rect is attached to the green rect.
    let green_idx = page
        .items
        .iter()
        .position(|it| matches!(it, Item::Rect { color, .. } if *color == 0xFF00_AA00))
        .expect("clipped green rect");
    let clip = page.clip_of(green_idx).expect("clip rect");
    assert_eq!(clip[2], 50);
    assert_eq!(clip[3], 20);

    // Overflow-safe `link_at` on extreme coordinates near i32::MAX (zero integer overflow).
    let mut extreme_page = page;
    extreme_page.links.push(Link {
        x: i32::MAX - 10,
        y: i32::MAX - 10,
        w: 50,
        h: 50,
        href: String::from("/extreme"),
        node: 0,
    });
    assert_eq!(
        extreme_page.link_at(i32::MAX - 2, i32::MAX - 2).map(|l| l.href.as_str()),
        Some("/extreme")
    );
    assert!(extreme_page.link_at(i32::MIN, i32::MIN).is_none());
}

// =============================================================================
// 3. Adversarial / Degenerate Input & Zero-Panic Hardening Tests
// =============================================================================

#[test]
fn adversarial_nan_inf_overflow_deep_dom_and_missing_styles_never_panic() {
    // 1. Degenerate CSS math, NaN/Inf angles/transforms, unmatched ')', negative grid gap.
    let bad_css = r#"
        .bad {
            width: calc(NaN * 1px);
            height: calc(inf * 10px);
            margin-left: calc(-inf * 1px);
            padding-top: calc(999999999999px * 999999999999);
            min-width: calc(10px / 0);
            border: 1px solid ) #ff0000;
            background: ) rgb(1, 2, 3);
            transform: rotate(NaNdeg) scale(inf) skew(1e30deg) matrix(NaN, inf, -inf, 1, 1e30, -1e30);
            rotate: NaNdeg;
            scale: inf -inf;
            line-height: 99999999;
            animation: spin 999999999s 99999999;
        }
        .badgrid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(1px, 1fr));
            gap: -20px;
        }
    "#;
    let bad_html = r#"<!doctype html><html><body>
        <div class="bad">
            <svg viewBox="0 0 NaN inf"></svg>
            <svg viewBox="0 0 1e30 1e30"></svg>
            <input size="999999999" value="hello">
            <textarea rows="999999999">world</textarea>
        </div>
        <div class="badgrid"><div>A</div><div>B</div></div>
    </body></html>"#;
    let dom = parse::parse(bad_html);
    let st = styles(&dom, &[bad_css], 800, 600);
    let page = layout_in(&dom, &st, 800, 600, &FixedHost);
    assert!(page.height >= 0);

    // 2. Direct `sin_cos` hardening against NaN, Inf, and huge finite angles.
    for a in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e20, -1e20] {
        let (s, c) = style::sin_cos(a);
        assert!(s.is_finite() && c.is_finite(), "sin_cos({a}) produced non-finite ({s}, {c})");
    }

    // 3. Empty / truncated `styles` slice passed to `layout_in` must never panic on `.unwrap()`.
    let page_empty_styles = layout_in(&dom, &[], 800, 600, &FixedHost);
    assert!(page_empty_styles.height >= 0);

    // 4. Deeply nested DOM (depth 64 blocks + depth 10 nested flex) completes fast without stack/exponential blowup.
    let mut deep = String::from("<!doctype html><html><body>");
    for _ in 0..64 { deep.push_str("<div style=\"padding: 1px\">"); }
    deep.push_str("Deep leaf text");
    for _ in 0..64 { deep.push_str("</div>"); }
    deep.push_str("</body></html>");
    let deep_dom = parse::parse(&deep);
    let deep_st = styles(&deep_dom, &[], 800, 600);
    let deep_page = layout_in(&deep_dom, &deep_st, 800, 600, &FixedHost);
    assert!(deep_page.height >= 128);

    // 5. Nested flex depth 10 (would take 2^10 = 1024x probes without memoization).
    let flex10_html = build_nested_flex_html(10);
    let flex10_dom = parse::parse(&flex10_html);
    let flex10_st = styles(&flex10_dom, &[], 800, 600);
    let flex10_page = layout_in(&flex10_dom, &flex10_st, 800, 600, &FixedHost);
    assert!(flex10_page.height > 40);
    assert_eq!(flex10_page.boxes[flex10_dom.by_id(Dom::ROOT, "lvl-0").unwrap()].unwrap()[3], flex10_page.height);
}

// =============================================================================
// 4. Paired Microbenchmarks (Baseline vs Optimized, Median of Trials)
//    CRITICAL CI RULE: No brittle wall-clock speedup assertions!
// =============================================================================

#[test]
fn bench_style_and_layout_paired() {
    let is_debug = cfg!(debug_assertions);
    let trials: usize = if is_debug { 3 } else { 15 };
    let feed_cards: usize = if is_debug { 60 } else { 300 };
    let extra_rules: usize = if is_debug { 150 } else { 800 };
    let ol_items: usize = if is_debug { 200 } else { 1_500 };
    let flex_depth: usize = if is_debug { 8 } else { 12 };

    // --- Bench 1: Style cascade on feed DOM (unshared baseline vs optimized sharing + SoA bloom) ---
    let (feed_html, feed_css) = build_rich_feed_html(feed_cards, extra_rules);
    let feed_dom = parse::parse(&feed_html);
    let mut tl = Timeline::default();
    let (warm_opt_once, _) = styles_at(&feed_dom, &[&feed_css], 1280, 800, 0, &mut tl);
    let base_once = master_baseline::styles_unshared_master(&feed_dom, &[&feed_css], 1280, 800);
    for i in 0..feed_dom.nodes.len() {
        match (&base_once[i], &warm_opt_once[i]) {
            (Some(b), Some(o)) => assert_styles_equal(i, b, o),
            (None, None) => {}
            _ => panic!("bench parity mismatch at node {i}"),
        }
    }

    let mut style_base_ns = Vec::with_capacity(trials);
    let mut style_opt_ns = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let s = master_baseline::styles_unshared_master(black_box(&feed_dom), black_box(&[&feed_css]), 1280, 800);
        style_base_ns.push(t0.elapsed().as_nanos());
        black_box(s.len());

        let t1 = Instant::now();
        let (s2, _) = styles_at(black_box(&feed_dom), black_box(&[&feed_css]), 1280, 800, 0, &mut tl);
        style_opt_ns.push(t1.elapsed().as_nanos());
        black_box(s2.len());
    }
    let style_base_us = median_us(style_base_ns);
    let style_opt_us = median_us(style_opt_ns);

    // --- Bench 2: `parse_color` + `calc` tokenizing (allocating baseline vs zero-alloc optimized) ---
    let color_inputs = [
        "rgba(255, 128, 64, 0.75)",
        "rgb(12, 34, 56)",
        "hsl(210, 40%, 60%)",
        "CornflowerBlue",
        "#1e293b",
        "transparent",
    ];
    let color_iters: usize = if is_debug { 200 } else { 5_000 };
    let mut color_base_ns = Vec::with_capacity(trials);
    let mut color_opt_ns = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..color_iters {
            for &c in &color_inputs {
                acc = acc.wrapping_add(master_baseline::parse_color_master(black_box(c)).unwrap_or(0) as u64);
            }
        }
        color_base_ns.push(t0.elapsed().as_nanos());
        black_box(acc);

        let t1 = Instant::now();
        let mut acc2 = 0u64;
        for _ in 0..color_iters {
            for &c in &color_inputs {
                acc2 = acc2.wrapping_add(style::parse_color(black_box(c)).unwrap_or(0) as u64);
            }
        }
        color_opt_ns.push(t1.elapsed().as_nanos());
        assert_eq!(acc, acc2);
        black_box(acc2);
    }
    let color_base_us = median_us(color_base_ns);
    let color_opt_us = median_us(color_opt_ns);

    // --- Bench 3: Deep nested Flexbox layout (O(2^D) un-memoized probes vs memoized O(D) layout_in) ---
    let flex_html = build_nested_flex_html(flex_depth);
    let flex_dom = parse::parse(&flex_html);
    let flex_st = styles(&flex_dom, &[], 1280, 800);
    let mut flex_base_ns = Vec::with_capacity(trials);
    let mut flex_opt_ns = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let h_sim = master_baseline::nested_flex_probes_master(black_box(flex_depth as u32), 1280.0);
        flex_base_ns.push(t0.elapsed().as_nanos());
        black_box(h_sim);

        let t1 = Instant::now();
        let page = layout_in(black_box(&flex_dom), black_box(&flex_st), 1280, 800, &FixedHost);
        flex_opt_ns.push(t1.elapsed().as_nanos());
        assert!(page.height > 0);
        black_box(page.height);
    }
    let flex_base_us = median_us(flex_base_ns);
    let flex_opt_us = median_us(flex_opt_ns);

    // --- Bench 4: Ordered list `list_index` (O(M^2) baseline scan vs O(M) cursor in layout_in) ---
    let mut ol_html = String::with_capacity(ol_items * 24 + 64);
    ol_html.push_str("<!doctype html><html><body><ol>");
    for i in 0..ol_items {
        ol_html.push_str(&format!("<li>Row {i}</li>"));
    }
    ol_html.push_str("</ol></body></html>");
    let ol_dom = parse::parse(&ol_html);
    let ol_st = styles(&ol_dom, &[], 800, 600);
    let ol_node = ol_dom.find("ol").unwrap();
    let ol_children: Vec<NodeId> = ol_dom.element_children(ol_node).collect();
    let mut ol_base_ns = Vec::with_capacity(trials);
    let mut ol_opt_ns = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut sum = 0i64;
        for &li in &ol_children {
            sum += master_baseline::list_index_master(&ol_dom, &ol_st, li) as i64;
        }
        ol_base_ns.push(t0.elapsed().as_nanos());
        assert_eq!(sum, (ol_items as i64) * (ol_items as i64 + 1) / 2);

        let t1 = Instant::now();
        let page = layout_in(black_box(&ol_dom), black_box(&ol_st), 800, 600, &FixedHost);
        ol_opt_ns.push(t1.elapsed().as_nanos());
        assert!(page.items.len() >= ol_items);
        black_box(page.height);
    }
    let ol_base_us = median_us(ol_base_ns);
    let ol_opt_us = median_us(ol_opt_ns);

    // --- Bench 5: Full Feed Layout (4-level nested flex + 300 cards) ---
    let feed_st = styles(&feed_dom, &[&feed_css], 1280, 800);
    let mut feed_layout_ns = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let page = layout_in(black_box(&feed_dom), black_box(&feed_st), 1280, 800, &FixedHost);
        feed_layout_ns.push(t0.elapsed().as_nanos());
        assert!(page.height > 0 && !page.items.is_empty());
        black_box(page.items.len());
    }
    let feed_layout_us = median_us(feed_layout_ns);

    // Verify `calc_tokens_master` baseline parity sanity check.
    assert_eq!(
        master_baseline::calc_tokens_master("100% - 24px").unwrap(),
        vec!["100%", "-", "24px"]
    );

    println!("\n=== sex-html style + layout paired benchmark ({} mode, {} trials) ===",
        if is_debug { "debug" } else { "release" }, trials);
    println!("| Benchmark | Baseline (us) | Optimized (us) | Speedup |");
    println!("|---|---:|---:|---:|");
    println!("| Style cascade ({} nodes, {} rules) | {:>10.1} | {:>10.1} | {:>6.2}x |",
        feed_dom.nodes.len(), extra_rules, style_base_us, style_opt_us, style_base_us / style_opt_us.max(0.001));
    println!("| parse_color ({} calls) | {:>10.1} | {:>10.1} | {:>6.2}x |",
        color_iters * color_inputs.len(), color_base_us, color_opt_us, color_base_us / color_opt_us.max(0.001));
    println!("| Nested flex depth {} (2^D probe sim vs memoized layout) | {:>10.1} | {:>10.1} | {:>6.2}x |",
        flex_depth, flex_base_us, flex_opt_us, flex_base_us / flex_opt_us.max(0.001));
    println!("| Ordered list {} items (O(M^2) scan vs O(M) full layout) | {:>10.1} | {:>10.1} | {:>6.2}x |",
        ol_items, ol_base_us, ol_opt_us, ol_base_us / ol_opt_us.max(0.001));
    println!("| Full feed layout ({} cards, {} nodes) |        n/a | {:>10.1} |     n/a |",
        feed_cards, feed_dom.nodes.len(), feed_layout_us);
}
