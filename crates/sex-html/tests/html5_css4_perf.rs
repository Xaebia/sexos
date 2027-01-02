// SPDX-License-Identifier: GPL-3.0-only
//! Integration, adversarial edge-case, and release benchmark suite for
//! `sex_html::html5_tree_builder` and `sex_html::css4_selectors_funcs`.

use core::hint::black_box;
use sex_html::css4_selectors_funcs::{
    desugar_nested_css, eval_css_math, eval_media_query, eval_supports_query,
    eval_supports_standard, parse_an_plus_b, AnPlusB, ColorScheme, CustomPropertyEnv, DomElement,
    DomTree, ElementState, HoverCapability, LengthContext, MathError, MediaEnv, MediaType,
    PointerCapability, ReducedMotion, Selector4, SelectorError, Specificity, SupportsRegistry,
};
use sex_html::html5_tree_builder::{
    decode_entities, Html5Token, Html5Tokenizer, Html5TreeBuilder, Namespace, PreloadKind,
    PreloadScanner, ScriptLoadKind, MAX_DOM_DEPTH,
};
use std::time::Instant;

// ===========================================================================
// Realistic Heavy Workload Builders
// ===========================================================================

/// Builds a realistic YouTube/X.com/SPA-scale HTML5 document (~220 KB, ~4,000+ elements)
/// with deep wrapper nesting, preloadable `<head>` assets, rawtext `<script>`/`<style>`,
/// entity-heavy text, formatting elements (including misnested adoption agency cases),
/// `<svg>` icons, `<math>`, `<template>` fragments, and data tables.
fn build_spa_html5_doc() -> String {
    let mut html = String::with_capacity(260 * 1024);
    html.push_str(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Feed &amp; Analytics &mdash; SexOS Browser</title>
  <base href="https://cdn.example.com/app/v2/index.html">
  <link rel="stylesheet" href="assets/base.css">
  <link rel="stylesheet" href="/assets/theme.css">
  <link rel="preload" href="/fonts/inter-var.woff2" as="font">
  <link rel="modulepreload" href="chunks/runtime.mjs">
  <link rel="modulepreload" href="chunks/feed.mjs">
  <style>
    .feed-card { display: flex; gap: 12px; }
    .feed-card > .title { font-weight: 700; content: "<b>not a tag</b> &amp;"; }
  </style>
  <script src="js/boot.js"></script>
  <script src="js/telemetry.js" async></script>
  <script src="js/hydration.js" defer></script>
  <script type="module" src="https://static.example.com/app.mjs"></script>
</head>
<body>
<!-- App shell with deep wrapper hierarchy -->
<div id="app" class="shell"><div class="layout"><div class="chrome"><div class="viewport"><div class="scroll-area"><main class="feed">
"#,
    );

    // 180 rich feed cards (~3,000+ elements with nesting, formatting, SVG icons, links, images)
    for i in 0..180 {
        html.push_str(&format!(
            "<article class=\"card\" data-id=\"{i}\" data-kind=\"post\">\
             <div class=\"card-outer\"><div class=\"card-inner\"><div class=\"card-pad\">\
             <header class=\"card-hdr\">\
               <a class=\"author\" href=\"/u/user{i}\"><b>User #{i}</b> &middot; <em>@handle{i}</em></a>\
               <span class=\"meta\">10 &lt; 20 &amp; &#x2014; verified</span>\
             </header>\
             <div class=\"card-body\">\
               <p class=\"lead\">Post <b><i>misnested {i}</b> tail</i> with <code>fn main() &amp;&amp; ok</code> and &quot;quotes&quot;.</p>\
               <p class=\"second\">Implicit paragraph closure test item {i}\
             </div>\
             <div class=\"card-media\">\
               <img src=\"img/thumb-{i}.webp\" loading=\"{loading}\" alt=\"thumb &amp; preview\">\
               <svg viewBox=\"0 0 24 24\" preserveAspectRatio=\"xMidYMid\">\
                 <linearGradient gradientUnits=\"userSpaceOnUse\" id=\"g{i}\"/>\
                 <g><path d=\"M0 0L24 24\" fill=\"currentColor\"/></g>\
               </svg>\
             </div>\
             <ul class=\"tags\"><li>rust<li>html5<li>css4</ul>\
             </div></div></div></article>\n",
            loading = if i % 4 == 0 { "eager" } else { "lazy" }
        ));
    }

    // Inert template with resources that PreloadScanner must ignore
    for i in 0..10 {
        html.push_str(&format!(
            "<template id=\"tpl-{i}\">\
               <div class=\"modal\"><img src=\"img/inert-{i}.png\"><script src=\"js/inert-{i}.js\"></script>\
               <script>var x = '</template>';</script></div>\
             </template>\n"
        ));
    }

    // Embedded inline script + math + table with foster-parented stray content
    html.push_str("<script>for (let i = 0; i < 100 && i >= 0; i++) { const s = '<img src=\"fake.png\">'; }</script>\n");
    html.push_str("<math><mrow definitionURL=\"https://example.org/def\"><mi>x</mi><mo>+</mo><mn>1</mn></mrow></math>\n");
    html.push_str("<table class=\"metrics\"><thead><tr><th>Key</th><th>Val</th><th>Delta</th></tr></thead><tbody>");
    for r in 0..80 {
        if r % 20 == 0 {
            html.push_str("<span>foster-stray</span>");
        }
        html.push_str(&format!(
            "<tr><td>metric-{r}<td><b>{val}</b><td>+{r}%\n",
            val = r * 17
        ));
    }
    html.push_str("</tbody></table>\n");
    html.push_str("</main></div></div></div></div></div></body></html>");
    html
}

/// Builds a deeply nested HTML document (`depth` levels of `<div>`).
fn build_deep_nesting_html(depth: usize) -> String {
    let mut html = String::with_capacity(depth * 12 + 64);
    html.push_str("<!DOCTYPE html><html><body>");
    for _ in 0..depth {
        html.push_str("<div>");
    }
    html.push_str("leaf-text");
    for _ in 0..depth {
        html.push_str("</div>");
    }
    html.push_str("</body></html>");
    html
}

/// Builds a heavy table + formatting workload (250 rows x 5 cols).
fn build_heavy_table_formatting_html() -> String {
    let mut html = String::with_capacity(96 * 1024);
    html.push_str("<!DOCTYPE html><html><body><table>");
    for r in 0..250 {
        html.push_str("<tr>");
        for c in 0..5 {
            html.push_str(&format!(
                "<td><p><b><i>R{r}C{c}</b> end</i><p>next-{c}"
            ));
        }
    }
    html.push_str("</table></body></html>");
    html
}

/// Builds a realistic SPA `DomTree` (~1,800 elements) for CSS4 selector matching benchmarks.
fn build_spa_css4_dom() -> (DomTree, Vec<usize>) {
    let mut dom = DomTree::new();
    let mut all_nodes = Vec::with_capacity(2000);

    let html = dom.add_node(DomElement::new("html").with_attr("lang", "en"));
    all_nodes.push(html);
    let body = dom.add_child(html, DomElement::new("body").with_class("theme-dark"));
    all_nodes.push(body);
    let app = dom.add_child(body, DomElement::new("div").with_id("app").with_class("shell"));
    all_nodes.push(app);

    // Sidebar with deep navigation tree
    let sidebar = dom.add_child(app, DomElement::new("aside").with_class("sidebar"));
    all_nodes.push(sidebar);
    let nav = dom.add_child(sidebar, DomElement::new("nav").with_class("nav-list"));
    all_nodes.push(nav);
    for i in 0..60 {
        let item = dom.add_child(
            nav,
            DomElement::new("div")
                .with_class("nav-item")
                .with_attr("data-index", &i.to_string()),
        );
        all_nodes.push(item);
        let a = dom.add_child(
            item,
            DomElement::new("a")
                .with_class(if i % 5 == 0 { "nav-link active" } else { "nav-link" })
                .with_attr("href", if i % 2 == 0 { "https://example.com/item" } else { "/local/item" })
                .with_state(ElementState {
                    hover: i % 7 == 0,
                    link: true,
                    ..ElementState::default()
                }),
        );
        all_nodes.push(a);
    }

    // Main feed with 150 cards (deep nesting + :has targets)
    let main = dom.add_child(app, DomElement::new("main").with_class("feed"));
    all_nodes.push(main);
    for i in 0..150 {
        let card = dom.add_child(
            main,
            DomElement::new("article")
                .with_class(if i % 10 == 0 { "card featured" } else { "card" })
                .with_attr("data-role", if i % 3 == 0 { "Primary-Card" } else { "secondary-item" }),
        );
        all_nodes.push(card);
        if i % 2 == 0 {
            let img = dom.add_child(
                card,
                DomElement::new("img").with_attr("src", "https://cdn.example.com/hero.webp"),
            );
            all_nodes.push(img);
        }
        let wrap = dom.add_child(card, DomElement::new("div").with_class("body"));
        all_nodes.push(wrap);
        let h2 = dom.add_child(wrap, DomElement::new("h2").with_class("title"));
        all_nodes.push(h2);
        let p = dom.add_child(
            wrap,
            DomElement::new("p").with_class(if i % 4 == 0 { "muted" } else { "copy" }),
        );
        all_nodes.push(p);
        if i % 3 == 0 {
            let badge = dom.add_child(wrap, DomElement::new("span").with_class("badge"));
            all_nodes.push(badge);
        }
    }

    // Wide list of 350 siblings for ~, +, :nth-child(An+B of S), :nth-last-child(An+B of S)
    let ul = dom.add_child(main, DomElement::new("ul").with_id("big-list").with_class("items"));
    all_nodes.push(ul);
    for i in 0..350 {
        let cls = if i == 175 {
            "item marker"
        } else if i % 5 == 0 {
            "divider"
        } else {
            "item"
        };
        let li = dom.add_child(
            ul,
            DomElement::new("li")
                .with_class(cls)
                .with_attr("data-lang", if i % 2 == 0 { "en-US" } else { "de-DE" }),
        );
        all_nodes.push(li);
    }

    (dom, all_nodes)
}

fn css4_benchmark_selectors() -> Vec<&'static str> {
    vec![
        "#app .sidebar .nav-list .nav-item > a.active",
        "main.feed article.card .body .title",
        "article.card:has(> img)",
        ".card:has(.badge)",
        ".card:has(> .body > .badge)",
        "article.card:has(+ article.card.featured)",
        "main:has(> .does-not-exist)",
        ":is(h1, h2, h3).title",
        ":where(article, section).card:not(.featured, .archived)",
        "li:nth-child(2n+1)",
        "li:nth-child(2n+1 of .item)",
        "li:nth-last-child(-n+5 of .item)",
        "li.marker ~ li.item",
        "li.divider + li.item",
        "[data-role*=\"card\" i]",
        "[href^=\"HTTPS://\" i]",
        "[data-lang|=\"en\"]",
        "a.nav-link:hover",
    ]
}

fn build_nested_css_corpus() -> String {
    let mut css = String::with_capacity(48 * 1024);
    css.push_str("/* Top-level design system stylesheet — café & typography */\n");
    for i in 0..80 {
        css.push_str(&format!(
            "/* Component {i} */\n\
             .comp-{i} {{\n\
               display: flex;\n\
               padding: 12px;\n\
               &.is-active {{ border-color: #3366ff; }}\n\
               & > .header {{ font-weight: 700; &:hover {{ color: #ff3366; }} }}\n\
               .body {{\n\
                 margin: 4px;\n\
                 .badge {{ font-size: 12px; }}\n\
               }}\n\
               @media (min-width: 768px) {{\n\
                 gap: 24px;\n\
                 & > .header {{ font-size: 18px; }}\n\
               }}\n\
             }}\n"
        ));
    }
    css
}

fn stats_us(mut samples_ns: Vec<u128>) -> (f64, f64, f64) {
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let min = samples_ns[0] as f64 / 1000.0;
    let p50 = samples_ns[n / 2] as f64 / 1000.0;
    let p99 = samples_ns[(n * 99) / 100] as f64 / 1000.0;
    (min, p50, p99)
}

fn bench_us<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> (f64, f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos());
    }
    stats_us(samples)
}

// ===========================================================================
// Default CI Tests: Deterministic Correctness, Parity & Adversarial Hardening
// ===========================================================================

#[test]
fn html5_spa_roundtrip_and_structural_parity() {
    let html = build_spa_html5_doc();
    let doc = Html5TreeBuilder::parse(&html);
    assert!(!doc.quirks_mode);
    assert_eq!(doc.find_all_elements("article").len(), 180);
    assert_eq!(doc.find_all_elements("template").len(), 10);
    assert_eq!(doc.find_all_elements("tr").len(), 81); // 1 header + 80 body rows
    assert_eq!(doc.find_all_elements("td").len(), 240);
    // Live tree must NOT see inert template children
    assert_eq!(doc.find_all_elements("img").len(), 180);

    // SVG namespace & camelCase attribute/tag fixups preserved
    let svgs = doc.find_all_elements("svg");
    assert_eq!(svgs.len(), 180);
    let first_svg = doc.node(svgs[0]).expect("first svg");
    assert_eq!(first_svg.namespace(), Some(Namespace::Svg));
    assert_eq!(first_svg.attr("viewBox"), Some("0 0 24 24"));
    assert_eq!(first_svg.attr("preserveAspectRatio"), Some("xMidYMid"));
    assert_eq!(doc.find_all_elements("linearGradient").len(), 180);

    // MathML namespace & fixup preserved
    let mrow = doc.find_first_element("mrow").expect("mrow");
    assert_eq!(doc.node(mrow).unwrap().namespace(), Some(Namespace::MathMl));
    assert_eq!(
        doc.node(mrow).unwrap().attr("definitionURL"),
        Some("https://example.org/def")
    );

    // PreloadScanner finds all head resources + eager images (180/4 = 45), skipping lazy & templates
    let scan = PreloadScanner::scan(&html);
    assert_eq!(
        scan.base_href.as_deref(),
        Some("https://cdn.example.com/app/v2/index.html")
    );
    // 2 stylesheets + 1 preload + 2 modulepreload + 4 scripts + 45 eager images = 54
    assert_eq!(scan.resources.len(), 54);
    assert_eq!(
        scan.resources
            .iter()
            .filter(|r| r.kind == PreloadKind::Image)
            .count(),
        45
    );
    assert_eq!(
        scan.resources
            .iter()
            .filter(|r| r.kind == PreloadKind::Script)
            .count(),
        4
    );
    assert!(scan
        .resources
        .iter()
        .all(|r| !r.raw_url.contains("inert") && !r.raw_url.contains("fake.png")));
}

#[test]
fn html5_adversarial_deep_10k_tags_and_malformed_inputs() {
    // 10,000 deeply nested <div> tags with default MAX_DOM_DEPTH cap
    let deep_10k = build_deep_nesting_html(10_000);
    let doc_capped = Html5TreeBuilder::parse(&deep_10k);
    assert!(doc_capped.max_tree_depth() <= MAX_DOM_DEPTH + 1);
    assert!(doc_capped.text_content(doc_capped.root).contains("leaf-text"));
    let serialized = doc_capped.serialize(doc_capped.root);
    assert!(serialized.contains("leaf-text"));

    // Custom high depth cap (2,000) — must not stack-overflow in parse or serialize
    let deep_2k = build_deep_nesting_html(2_000);
    let doc_deep = Html5TreeBuilder::parse_with_max_depth(&deep_2k, 2_500);
    assert!(doc_deep.max_tree_depth() >= 2_000);
    assert!(doc_deep.serialize(doc_deep.root).contains("leaf-text"));

    // Malformed / corrupt HTML inputs: must never panic or loop infinitely
    let malformed_cases = [
        "",
        "<<<>>>",
        "</></><div ===>",
        "<div a=\"unclosed",
        "<!-- unclosed comment",
        "<script>unclosed script",
        "<style>unclosed style",
        "<title>&amp; unclosed title",
        "<textarea>&#x41; unclosed",
        "<svg><g><p>breakout</p></g></svg>",
        "<table>text<tr><td><b><i>a</b>b</i></table>",
        "<!DOCTYPE><p><p><p></b></i></a></div></table>",
        "<div>\u{1F680}<!-- \u{20AC} --><span data-x=\"\u{00E9}&amp;\">&#999999999999999;&#xZZ;&#;&#0;&unknown;&</span></div>",
        "<div a=1 a=2 a=3>first wins</div>",
    ];
    for case in malformed_cases {
        let doc = Html5TreeBuilder::parse(case);
        let _ = doc.serialize(doc.root);
        let _ = PreloadScanner::scan(case);
        let _ = Html5Tokenizer::tokenize_all(case);
    }
}

#[test]
fn html5_adoption_agency_noahs_ark_and_entities_edge_cases() {
    // Noah's Ark: >3 identical formatting elements cap active list
    let doc = Html5TreeBuilder::parse(
        "<!DOCTYPE html><p><b class=\"x\"><b class=\"x\"><b class=\"x\"><b class=\"x\"><b class=\"x\">hi</b></b></b></b></b></p>",
    );
    let p = doc.find_first_element("p").expect("p");
    assert_eq!(doc.text_content(p), "hi");

    // Nested <a> auto-closes prior <a> via adoption agency
    let doc_a = Html5TreeBuilder::parse("<!DOCTYPE html><p><a href=\"1\">one<a href=\"2\">two</a></p>");
    let links = doc_a.find_all_elements("a");
    assert_eq!(links.len(), 2);
    assert_eq!(doc_a.text_content(links[0]), "one");
    assert_eq!(doc_a.text_content(links[1]), "two");

    // Windows-1252 C1 + surrogate + out-of-range + named entities
    assert_eq!(
        decode_entities("&#x80;&#x96;&#x97;&#x99;&#xD800;&#x110000;&mdash;&ndash;&hellip;&copy;&reg;&laquo;&raquo;&amp"),
        "\u{20AC}\u{2013}\u{2014}\u{2122}\u{FFFD}\u{FFFD}\u{2014}\u{2013}\u{2026}\u{00A9}\u{00AE}\u{00AB}\u{00BB}&"
    );

    // PreloadScanner edge cases: protocol-relative, data:, blob:, javascript:, entities in URL, uppercase tags
    let scan = PreloadScanner::scan(
        r#"<!DOCTYPE html><HEAD>
        <BASE HREF="https://host.test/dir/page.html">
        <LINK REL="PRELOAD stylesheet" HREF="a.css?x=1&amp;y=2">
        <LINK REL="preload" HREF="//cdn.test/f.woff2" AS="FONT">
        <SCRIPT TYPE="MODULE" SRC="javascript:void(0)"></SCRIPT>
        <IMG SRC="data:image/png;base64,AA==">
        <IMG SRC="blob:https://host.test/123">
        <IMG SRC="lazy.png" LOADING="LAZY">
        <TEMPLATE><SCRIPT>var s = "</template>";</SCRIPT><IMG SRC="still-inert.png"></TEMPLATE>
        <IMG SRC="after-template.png">
        </HEAD>"#,
    );
    assert_eq!(scan.resources.len(), 6);
    assert_eq!(scan.resources[0].kind, PreloadKind::Stylesheet);
    assert_eq!(scan.resources[0].resolved_url, "https://host.test/dir/a.css?x=1&y=2");
    assert_eq!(scan.resources[1].resolved_url, "https://cdn.test/f.woff2");
    assert_eq!(scan.resources[1].as_attr.as_deref(), Some("font"));
    assert_eq!(scan.resources[2].script_kind, Some(ScriptLoadKind::Module));
    assert_eq!(scan.resources[2].resolved_url, "javascript:void(0)");
    assert_eq!(scan.resources[3].resolved_url, "data:image/png;base64,AA==");
    assert_eq!(scan.resources[4].resolved_url, "blob:https://host.test/123");
    assert_eq!(scan.resources[5].resolved_url, "https://host.test/dir/after-template.png");
}

#[test]
fn html5_process_token_matches_parse_parity() {
    let html = build_heavy_table_formatting_html();
    let doc_parse = Html5TreeBuilder::parse(&html);

    let mut builder = Html5TreeBuilder::new();
    let mut tok = Html5Tokenizer::new(&html);
    loop {
        let t = tok.next_token();
        let eof = matches!(t, Html5Token::Eof);
        builder.process_token(t);
        if eof {
            break;
        }
    }
    let doc_tok = builder.finish();
    assert_eq!(doc_parse.serialize(doc_parse.root), doc_tok.serialize(doc_tok.root));
}

#[test]
fn css4_selector_matching_parity_and_mutation_soundness() {
    let (mut dom, all_nodes) = build_spa_css4_dom();
    let selectors: Vec<Selector4> = css4_benchmark_selectors()
        .into_iter()
        .map(|s| Selector4::parse(s).expect(s))
        .collect();

    // Verify exact match counts on deterministic SPA DOM
    let counts: Vec<usize> = selectors
        .iter()
        .map(|sel| all_nodes.iter().filter(|&&id| sel.matches(&dom, id)).count())
        .collect();

    // 60 nav items, i % 5 == 0 -> 12 active links
    assert_eq!(counts[0], 12);
    // 150 cards -> 150 titles
    assert_eq!(counts[1], 150);
    // i % 2 == 0 -> 75 cards with > img
    assert_eq!(counts[2], 75);
    // i % 3 == 0 -> 50 cards with .badge
    assert_eq!(counts[3], 50);
    assert_eq!(counts[4], 50);
    // cards before featured (i=10,20,...,140 => 14 cards have + featured)
    assert_eq!(counts[5], 14);
    // main:has(> .does-not-exist) => 0
    assert_eq!(counts[6], 0);
    // :is(h1,h2,h3).title => 150
    assert_eq!(counts[7], 150);
    // non-featured cards: 150 - 15 = 135
    assert_eq!(counts[8], 135);
    // li:nth-child(2n+1) over 350 lis => 175
    assert_eq!(counts[9], 175);
    // 350 lis: divider when i % 5 == 0 && i != 175 => 69 dividers, 281 .item
    // odd of 281 => 141
    assert_eq!(counts[10], 141);
    // last 5 of .item => 5
    assert_eq!(counts[11], 5);
    // li.marker (at i=175) ~ li.item: indices 176..350 excluding i%5==0 (180,185,...,345 => 34 dividers): 174 - 34 = 140
    assert_eq!(counts[12], 140);
    // li.divider + li.item: every divider (i=0,5,...,345 except 175 => 69 dividers) is followed by an .item => 69
    assert_eq!(counts[13], 69);
    // [data-role*="card" i]: 50 cards
    assert_eq!(counts[14], 50);
    // [href^="HTTPS://" i]: 30 links
    assert_eq!(counts[15], 30);
    // [data-lang|="en"]: 175 lis
    assert_eq!(counts[16], 175);
    // a.nav-link:hover: i in 0..60 with i % 7 == 0 => 9
    assert_eq!(counts[17], 9);

    // Mutate DomTree via get_mut (must invalidate any internal bloom/sibling cache cleanly!)
    let app_id = all_nodes[2];
    dom.get_mut(app_id).unwrap().classes.push("mutated-anc".into());
    let mut_sel = Selector4::parse(".mutated-anc .title").unwrap();
    assert_eq!(
        all_nodes.iter().filter(|&&id| mut_sel.matches(&dom, id)).count(),
        150
    );

    // Reorder children via get_mut and verify sibling_pos fallback works
    let ul_id = all_nodes.iter().copied().find(|&id| dom.get(id).unwrap().id.as_deref() == Some("big-list")).unwrap();
    dom.get_mut(ul_id).unwrap().children.reverse();
    let first_li = dom.get(ul_id).unwrap().children[0];
    let second_li = dom.get(ul_id).unwrap().children[1];
    assert_eq!(dom.prev_sibling(second_li), Some(first_li));
    assert_eq!(dom.next_sibling(first_li), Some(second_li));
}

#[test]
fn css4_adversarial_selectors_math_nesting_and_overflow_guards() {
    // Empty & corrupt selectors
    assert_eq!(Selector4::parse(""), Err(SelectorError::Empty));
    assert_eq!(Selector4::parse("   "), Err(SelectorError::Empty));
    assert!(Selector4::parse("div, ").is_err());
    assert!(Selector4::parse("div:is(").is_err());
    assert!(Selector4::parse("div[attr=\"unclosed").is_err());
    assert!(Selector4::parse("div)").is_err());
    assert!(Selector4::parse("div]").is_err());
    assert!(Selector4::parse(":not()").is_err());
    assert!(Selector4::parse(":has()").is_err());
    assert!(Selector4::parse(":nth-child(2n+1 of )").is_err());
    assert!(Selector4::parse(":nth-child(bogus)").is_err());

    // Deeply nested :is(:is(...)) must not stack overflow
    let mut deep_sel = String::new();
    for _ in 0..120 {
        deep_sel.push_str(":is(");
    }
    deep_sel.push_str("div");
    for _ in 0..120 {
        deep_sel.push(')');
    }
    let _ = Selector4::parse(&deep_sel);

    // AnPlusB extreme i32::MIN / i32::MAX must not panic on negation or subtraction
    assert!(AnPlusB { a: i32::MIN, b: 1 }.matches_index(1));
    assert!(!AnPlusB { a: i32::MIN, b: 1 }.matches_index(2));
    assert!(AnPlusB { a: i32::MIN, b: 5 }.matches_index(5));
    assert!(!AnPlusB { a: i32::MIN, b: 5 }.matches_index(1));
    assert!(!AnPlusB { a: 2, b: i32::MIN }.matches_index(1));
    assert!(AnPlusB { a: 2, b: i32::MIN }.matches_index(2));
    assert!(!AnPlusB { a: 2, b: i32::MAX }.matches_index(1));
    assert_eq!(parse_an_plus_b("  -2N + 5 "), Ok(AnPlusB { a: -2, b: 5 }));
    assert_eq!(parse_an_plus_b("ODD"), Ok(AnPlusB { a: 2, b: 1 }));
    assert_eq!(parse_an_plus_b("EVEN"), Ok(AnPlusB { a: 2, b: 0 }));

    // CSS math NaN / Inf / div-by-zero / overflow / deep recursion guards
    let ctx = LengthContext::default();
    assert_eq!(eval_css_math("", &ctx), Err(MathError::Empty));
    assert_eq!(eval_css_math("calc(10px / 0)", &ctx), Err(MathError::DivisionByZero));
    assert_eq!(eval_css_math("calc(10px / -0.0)", &ctx), Err(MathError::DivisionByZero));
    assert_eq!(eval_css_math("calc(1e308 * 10)", &ctx), Err(MathError::NonFiniteResult));
    assert_eq!(eval_css_math("calc(1e308 + 1e308)", &ctx), Err(MathError::NonFiniteResult));
    assert_eq!(eval_css_math("calc(1px / 1e-320)", &ctx), Err(MathError::NonFiniteResult));
    let nan_ctx = LengthContext { viewport_width_px: f64::NAN, ..ctx };
    assert_eq!(eval_css_math("calc(10vw + 1px)", &nan_ctx), Err(MathError::NonFiniteResult));
    let inf_ctx = LengthContext { font_size_px: f64::INFINITY, ..ctx };
    assert_eq!(eval_css_math("min(1em, 10px)", &inf_ctx), Err(MathError::NonFiniteResult));

    let mut deep_calc = String::new();
    for _ in 0..80 {
        deep_calc.push_str("calc(");
    }
    deep_calc.push_str("1px");
    for _ in 0..80 {
        deep_calc.push(')');
    }
    assert_eq!(eval_css_math(&deep_calc, &ctx), Err(MathError::RecursionLimitExceeded));

    // UTF-8 preservation through desugar_nested_css (with and without comments)
    let utf8_css = r#"/* café */ .card { content: "café → 🚀"; &:hover { content: "日本語"; } }"#;
    let rules = desugar_nested_css(utf8_css).unwrap();
    assert_eq!(rules.len(), 2);
    assert_eq!(rules[0].declarations[0].1, "\"café → 🚀\"");
    assert_eq!(rules[1].declarations[0].1, "\"日本語\"");

    // Deeply nested CustomPropertyEnv chain (depth 32)
    let mut env = CustomPropertyEnv::new();
    env.register_at_property(
        r#"@property --gap { syntax: "<length>"; inherits: false; initial-value: 4px; }"#,
    )
    .unwrap();
    env.set("--root-color", "#112233");
    for level in 0..32 {
        env = env.child_scope();
        if level == 16 {
            env.set("--mid", "var(--root-color)");
        }
    }
    assert_eq!(env.get("--root-color").as_deref(), Some("#112233"));
    assert_eq!(env.get("--mid").as_deref(), Some("#112233"));
    assert_eq!(env.get("--gap").as_deref(), Some("4px"));
    assert_eq!(
        env.resolve_var("border: 1px solid var(--mid, #000)").as_deref(),
        Some("border: 1px solid #112233")
    );

    // Media & supports edge cases
    let menv = MediaEnv {
        width_px: 1440.0,
        height_px: 900.0,
        color_scheme: ColorScheme::Dark,
        reduced_motion: ReducedMotion::Reduce,
        hover: HoverCapability::Hover,
        pointer: PointerCapability::Fine,
        media_type: MediaType::Screen,
        dppx: 2.0,
        root_font_size_px: 16.0,
    };
    assert!(eval_media_query("only screen and (min-width: 1024px) and (prefers-color-scheme: dark)", &menv));
    assert!(eval_media_query("(width >= 1000px) and (min-resolution: 192dpi)", &menv));
    assert!(!eval_media_query("print and (min-width: 100px)", &menv));
    assert!(eval_supports_standard("(display: grid) and (container-type: inline-size)"));
    assert!(eval_supports_standard("selector(:has(> .badge))"));
    let reg = SupportsRegistry::standard();
    assert!(eval_supports_query("(--custom: anything)", &reg));
    assert!(!eval_supports_query("(display: nonexistent-mode)", &reg));

    // Specificity check sanity
    assert_eq!(
        Selector4::parse("#id.cls:where(#ignored):is(div, .a)").unwrap().specificity(),
        Specificity(1, 2, 0)
    );
}

// ===========================================================================
// Release Benchmarks (run with `--release -- --ignored --nocapture`)
// ===========================================================================

#[test]
#[ignore]
fn bench_html5_tree_and_css4_suite() {
    let spa_html = build_spa_html5_doc();
    let deep_html_2k = build_deep_nesting_html(2_000);
    let deep_html_10k = build_deep_nesting_html(10_000);
    let table_html = build_heavy_table_formatting_html();

    let (dom, all_nodes) = build_spa_css4_dom();
    let sel_strs = css4_benchmark_selectors();
    let parsed_sels: Vec<Selector4> = sel_strs
        .iter()
        .map(|s| Selector4::parse(s).unwrap())
        .collect();
    let nested_css = build_nested_css_corpus();

    let math_exprs = [
        "calc(10px + 2 * 3em)",
        "calc(50% + 1rem + 10vw - 10dvh)",
        "max(100px, min(100%, 40vh))",
        "clamp(1rem, 2vw + 0.5rem, 3rem)",
        "calc((100vw - 32px) / 12 + 0.5rem)",
        "min(clamp(12px, 1.5vw, 24px), calc(2em - 4px))",
        "calc(100% - 2 * (16px + 1rem))",
        "max(10vmin, 5vmax, 48px)",
    ];
    let math_ctx = LengthContext::default();

    let menv = MediaEnv {
        width_px: 1280.0,
        height_px: 800.0,
        color_scheme: ColorScheme::Dark,
        reduced_motion: ReducedMotion::NoPreference,
        hover: HoverCapability::Hover,
        pointer: PointerCapability::Fine,
        media_type: MediaType::Screen,
        dppx: 2.0,
        root_font_size_px: 16.0,
    };
    let media_queries = [
        "screen and (min-width: 768px) and (max-width: 1440px)",
        "(prefers-color-scheme: dark) and (hover: hover)",
        "(width >= 1024px) and (min-resolution: 2dppx)",
        "not (max-width: 600px)",
        "print, (orientation: landscape) and (pointer: fine)",
    ];
    let supports_queries = [
        "(display: grid) and (not (foo: bar))",
        "(container-type: inline-size) or (display: flex)",
        "selector(:has(> img))",
        "(position: sticky) and (overflow: clip)",
    ];

    println!("\n=== HTML5 Tree Builder & CSS4 Selectors/Functions Benchmarks ===");
    println!(
        "{:<34} | {:>10} | {:>10} | {:>10}",
        "Benchmark", "min (us)", "p50 (us)", "p99 (us)"
    );
    println!("{}", "-".repeat(74));

    let (min, p50, p99) = bench_us(3, 15, || {
        let doc = Html5TreeBuilder::parse(black_box(&spa_html));
        black_box(doc.nodes.len());
    });
    println!("{:<34} | {:>10.1} | {:>10.1} | {:>10.1}", "html5_spa_parse (220KB)", min, p50, p99);

    let (min, p50, p99) = bench_us(3, 15, || {
        let doc = Html5TreeBuilder::parse_with_max_depth(black_box(&deep_html_2k), 2_500);
        black_box(doc.nodes.len());
    });
    println!("{:<34} | {:>10.1} | {:>10.1} | {:>10.1}", "html5_deep_2k_uncapped", min, p50, p99);

    let (min, p50, p99) = bench_us(3, 15, || {
        let doc = Html5TreeBuilder::parse(black_box(&deep_html_10k));
        black_box(doc.nodes.len());
    });
    println!("{:<34} | {:>10.1} | {:>10.1} | {:>10.1}", "html5_deep_10k_capped", min, p50, p99);

    let (min, p50, p99) = bench_us(3, 25, || {
        let res = PreloadScanner::scan(black_box(&spa_html));
        black_box(res.resources.len());
    });
    println!("{:<34} | {:>10.1} | {:>10.1} | {:>10.1}", "html5_preload_scan (220KB)", min, p50, p99);

    let (min, p50, p99) = bench_us(3, 15, || {
        let doc = Html5TreeBuilder::parse(black_box(&table_html));
        black_box(doc.nodes.len());
    });
    println!("{:<34} | {:>10.1} | {:>10.1} | {:>10.1}", "html5_table_formatting", min, p50, p99);

    let (min, p50, p99) = bench_us(2, 10, || {
        let mut hits = 0usize;
        for sel in &parsed_sels {
            for &id in &all_nodes {
                if sel.matches(black_box(&dom), black_box(id)) {
                    hits += 1;
                }
            }
        }
        black_box(hits);
    });
    println!("{:<34} | {:>10.1} | {:>10.1} | {:>10.1}", "css4_selector_match_all", min, p50, p99);

    let (min, p50, p99) = bench_us(5, 30, || {
        let mut total = 0usize;
        for _ in 0..10 {
            for &s in &sel_strs {
                let parsed = Selector4::parse(black_box(s)).unwrap();
                total += parsed.selectors.len();
            }
        }
        black_box(total);
    });
    println!("{:<34} | {:>10.1} | {:>10.1} | {:>10.1}", "css4_selector_parse (180x)", min, p50, p99);

    let (min, p50, p99) = bench_us(5, 30, || {
        let mut sum = 0.0f64;
        for _ in 0..50 {
            for &e in &math_exprs {
                sum += eval_css_math(black_box(e), black_box(&math_ctx)).unwrap();
            }
        }
        black_box(sum);
    });
    println!("{:<34} | {:>10.1} | {:>10.1} | {:>10.1}", "css4_math_eval (400x)", min, p50, p99);

    let (min, p50, p99) = bench_us(3, 20, || {
        let flat = desugar_nested_css(black_box(&nested_css)).unwrap();
        black_box(flat.len());
    });
    println!("{:<34} | {:>10.1} | {:>10.1} | {:>10.1}", "css4_nesting_desugar (80 comp)", min, p50, p99);

    let (min, p50, p99) = bench_us(5, 30, || {
        let mut root = CustomPropertyEnv::new();
        root.register_at_property(
            r#"@property --accent { syntax: "<color>"; inherits: true; initial-value: #3366ff; }"#,
        )
        .unwrap();
        root.set("--brand", "#123456");
        root.set("--pad", "16px");
        let mut cur = root;
        for d in 0..16 {
            cur = cur.child_scope();
            if d % 4 == 0 {
                cur.set("--local", "var(--brand, #000)");
            }
        }
        let mut len_sum = 0usize;
        for _ in 0..20 {
            len_sum += cur.resolve_var(black_box("1px solid var(--local, var(--accent))")).unwrap().len();
            len_sum += cur.get(black_box("--pad")).unwrap().len();
        }
        for &mq in &media_queries {
            len_sum += eval_media_query(black_box(mq), black_box(&menv)) as usize;
        }
        for &sq in &supports_queries {
            len_sum += eval_supports_standard(black_box(sq)) as usize;
        }
        black_box(len_sum);
    });
    println!("{:<34} | {:>10.1} | {:>10.1} | {:>10.1}", "css4_vars_media_supports", min, p50, p99);
}
