// SPDX-License-Identifier: GPL-3.0-only
use core::hint::black_box;
use sex_html::a11y_tree::A11yTree;
use sex_html::dom::Dom;
use sex_html::layout::{layout_in, FontKey, Host};
use sex_html::{parse, styles};
use std::time::Instant;

struct BenchHost;

impl Host for BenchHost {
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
}

fn fnv1a_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn digest_str(s: &str) -> u64 {
    fnv1a_bytes(FNV_OFFSET, s.as_bytes())
}

fn digest_u32s(vals: &[u32]) -> u64 {
    let mut h = FNV_OFFSET;
    for &v in vals {
        h = fnv1a_bytes(h, &v.to_le_bytes());
    }
    h
}

fn stats_us(mut samples_ns: Vec<u128>) -> (f64, f64, f64) {
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let min = samples_ns[0] as f64 / 1000.0;
    let p50 = samples_ns[n / 2] as f64 / 1000.0;
    let p99 = samples_ns[(n * 99) / 100] as f64 / 1000.0;
    (min, p50, p99)
}

/// 1,000 `<li>` siblings styled with subsequent-sibling (`~`), adjacent-sibling (`+`),
/// and structural pseudo-classes (`:nth-child`, `:nth-last-child`, `:first-of-type`, `:last-of-type`).
fn build_1000_li_sibling_corpus() -> Dom {
    let mut html = String::with_capacity(64 * 1024);
    html.push_str(
        r#"<!DOCTYPE html><html><head><title>Sibling Bench</title><style>
.sel ~ li { color: #cc2244; padding-left: 6px; }
li:nth-child(2n+1) { background: #f4f4f4; }
li:nth-last-child(3) { font-weight: bold; }
li:first-of-type { margin-top: 8px; }
li:last-of-type { margin-bottom: 8px; }
li + li { border-top: 1px solid #dddddd; }
</style></head><body><ul id="list">"#,
    );
    for i in 0..1000 {
        if i == 500 {
            html.push_str(&format!("<li class=\"sel\" id=\"i{i}\">Item {i}</li>"));
        } else {
            html.push_str(&format!("<li id=\"i{i}\">Item {i}</li>"));
        }
    }
    html.push_str("</ul></body></html>");
    parse::parse(&html)
}

/// ~4,200-node page containing:
/// - 400 `<input id="fN">` controls
/// - 200 `<label for="fN">` elements (including multi-label association)
/// - 200 positioned z-index layers (negative, zero, positive, and nested stacking contexts)
fn build_4k_a11y_layers_corpus() -> Dom {
    let mut html = String::with_capacity(192 * 1024);
    html.push_str(
        r#"<!DOCTYPE html><html><head><title>Forms &amp; Layers Bench</title><style>
body { margin: 0; font-size: 14px; }
.form-row { display: block; padding: 2px; }
.field-wrap { display: inline-block; margin: 2px; }
.layer { position: relative; padding: 4px; background: #fafafa; }
.layer-inner { position: relative; padding: 2px; }
.badge { color: #333333; }
</style></head><body><main id="app"><form id="big-form">"#,
    );

    // 400 form rows -> ~2,800 nodes (400 inputs + 200 <label for="fN"> + wrappers + text)
    for i in 0..400 {
        html.push_str(&format!("<div class=\"form-row\" data-row=\"{i}\">"));
        if i < 200 {
            html.push_str(&format!("<label for=\"f{i}\">Field Label {i}</label>"));
        }
        html.push_str(&format!(
            "<span class=\"field-wrap\"><input id=\"f{i}\" type=\"text\" value=\"v{i}\"><span class=\"badge\">#{i}</span></span>"
        ));
        html.push_str("</div>");
    }
    html.push_str("</form><section id=\"layers\">");

    // 200 positioned z-index layers (160 top-level with mixed negative/zero/positive z-index
    // + 40 nested stacking contexts) -> ~1,400 nodes
    for i in 0..160 {
        let z = ((i as i32 * 37) % 81) - 20;
        html.push_str(&format!(
            "<div class=\"layer\" id=\"L{i}\" style=\"z-index:{z}\"><span class=\"badge\">Layer {i}</span>"
        ));
        if i < 40 {
            let cz = ((i as i32 * 13) % 21) - 10;
            html.push_str(&format!(
                "<div class=\"layer-inner\" id=\"LI{i}\" style=\"z-index:{cz}\"><span>Nested {i}</span></div>"
            ));
        }
        html.push_str("<p><span>Content</span> <span>Block</span> <em>Meta</em></p></div>");
    }
    html.push_str("</section></main></body></html>");
    parse::parse(&html)
}

#[test]
fn bench_sibling_selectors_1000_li() {
    let mut dom = build_1000_li_sibling_corpus();
    let warmup = if cfg!(debug_assertions) { 1 } else { 2 };
    let iters = if cfg!(debug_assertions) { 1 } else { 11 };

    // Verify correctness on first run and assert exact BEFORE Style digest parity.
    let first = styles(&dom, &[], 1280, 720);
    let styles_digest = digest_str(&format!("{:?}", first));
    assert_eq!(
        styles_digest, 0x440e27bde4ee5926,
        "Style digest drifted from BEFORE baseline"
    );

    // Spot-check key semantic invariants:
    // i0 is 1st li (odd -> bg #f4f4f4, first-of-type -> mt 8px, no .sel ~ li, no li + li)
    let i0 = dom.by_id(Dom::ROOT, "i0").unwrap();
    let i500 = dom.by_id(Dom::ROOT, "i500").unwrap();
    let i501 = dom.by_id(Dom::ROOT, "i501").unwrap();
    let i997 = dom.by_id(Dom::ROOT, "i997").unwrap();
    let i999 = dom.by_id(Dom::ROOT, "i999").unwrap();
    assert_eq!(first[i0].as_ref().unwrap().background, 0xFF_F4F4F4);
    assert_eq!(first[i0].as_ref().unwrap().border[0], 0);
    assert_ne!(first[i500].as_ref().unwrap().color, 0xFF_CC2244);
    assert_eq!(first[i501].as_ref().unwrap().color, 0xFF_CC2244);
    assert_eq!(first[i501].as_ref().unwrap().border[0], 1);
    assert!(first[i997].as_ref().unwrap().bold); // 998th of 1000 == 3rd from end
    assert!(!first[i999].as_ref().unwrap().bold);

    for _ in 0..warmup {
        dom.invalidate_queries();
        black_box(styles(black_box(&dom), &[], 1280, 720));
    }

    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        dom.invalidate_queries();
        let t0 = Instant::now();
        let res = styles(black_box(&dom), &[], 1280, 720);
        samples.push(t0.elapsed().as_nanos());
        black_box(res);
    }

    let (min, p50, p99) = stats_us(samples);
    eprintln!(
        "[bench_1000_li_siblings] nodes={} min={:.1}us p50={:.1}us p99={:.1}us styles_digest=0x{:016x}",
        dom.nodes.len(),
        min,
        p50,
        p99,
        styles_digest
    );
}

#[test]
fn bench_layout_4k_a11y_and_layers() {
    let mut dom = build_4k_a11y_layers_corpus();
    assert!(
        dom.nodes.len() >= 4000,
        "expected >=4000 nodes, got {}",
        dom.nodes.len()
    );
    let computed = styles(&dom, &[], 1280, 720);
    let host = BenchHost;

    let first_page = layout_in(&dom, &computed, 1280, 720, &host);
    let layers_digest = digest_u32s(&first_page.layers);
    let a11y_json = first_page.a11y.to_json();
    let a11y_digest = digest_str(&a11y_json);
    let items_digest = digest_str(&format!("{:?}", first_page.items));
    let boxes_digest = digest_str(&format!("{:?}", first_page.boxes));
    assert_eq!(
        layers_digest, 0x89b5e595d2d5afb6,
        "Page.layers digest drifted from BEFORE baseline"
    );
    assert_eq!(
        a11y_digest, 0x725b8525985e6ba3,
        "Page.a11y digest drifted from BEFORE baseline"
    );
    assert_eq!(
        items_digest, 0x4a71035001d693bd,
        "Page.items digest drifted from BEFORE baseline"
    );
    assert_eq!(
        boxes_digest, 0xc1ace77d8847c716,
        "Page.boxes digest drifted from BEFORE baseline"
    );
    assert_eq!(first_page.a11y.nodes.len(), 2002);

    // Spot-check that label[for] actually resolved for f0 and f199, and f200 has no label.
    let f0 = dom.by_id(Dom::ROOT, "f0").unwrap();
    let f199 = dom.by_id(Dom::ROOT, "f199").unwrap();
    let f200 = dom.by_id(Dom::ROOT, "f200").unwrap();
    assert_eq!(first_page.a11y.find_by_dom_id(f0).unwrap().name, "Field Label 0");
    assert_eq!(first_page.a11y.find_by_dom_id(f199).unwrap().name, "Field Label 199");
    assert_eq!(first_page.a11y.find_by_dom_id(f200).unwrap().name, "");
    assert_eq!(first_page.layers.len(), dom.nodes.len());

    let warmup = if cfg!(debug_assertions) { 1 } else { 2 };
    let iters = if cfg!(debug_assertions) { 1 } else { 11 };

    // 1. Full layout_in benchmark (includes layout + layer ranking + A11yTree::build_from_nodes)
    for _ in 0..warmup {
        dom.invalidate_queries();
        black_box(layout_in(black_box(&dom), black_box(&computed), 1280, 720, &host));
    }
    let mut layout_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        dom.invalidate_queries();
        let t0 = Instant::now();
        let page = layout_in(black_box(&dom), black_box(&computed), 1280, 720, &host);
        layout_samples.push(t0.elapsed().as_nanos());
        black_box(page);
    }
    let (l_min, l_p50, l_p99) = stats_us(layout_samples);

    // 2. Isolated A11yTree::build_from_nodes benchmark
    for _ in 0..warmup {
        dom.invalidate_queries();
        black_box(A11yTree::build_from_nodes(black_box(&dom), Some(black_box(&computed))));
    }
    let mut a11y_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        dom.invalidate_queries();
        let t0 = Instant::now();
        let tree = A11yTree::build_from_nodes(black_box(&dom), Some(black_box(&computed)));
        a11y_samples.push(t0.elapsed().as_nanos());
        black_box(tree);
    }
    let (a_min, a_p50, a_p99) = stats_us(a11y_samples);

    eprintln!(
        "[bench_4k_layout_in] nodes={} min={:.1}us p50={:.1}us p99={:.1}us layers_digest=0x{:016x} a11y_digest=0x{:016x} items_digest=0x{:016x} boxes_digest=0x{:016x} a11y_nodes={}",
        dom.nodes.len(),
        l_min,
        l_p50,
        l_p99,
        layers_digest,
        a11y_digest,
        items_digest,
        boxes_digest,
        first_page.a11y.nodes.len()
    );
    eprintln!(
        "[bench_4k_a11y_only] nodes={} min={:.1}us p50={:.1}us p99={:.1}us",
        dom.nodes.len(),
        a_min,
        a_p50,
        a_p99
    );
}

#[test]
fn a11y_multiple_label_for_and_nested_wrapping_label() {
    let html = r#"
        <!DOCTYPE html><html><head><title>Labels Test</title></head><body>
        <label for="multi">First   Part</label>
        <div><label for="multi">Second <span>Part</span></label></div>
        <input id="multi" type="text">
        <label for="multi">Third</label>

        <label for="empty_for">   </label>
        <label>Wrapper Fallback <input id="empty_for" type="checkbox"></label>

        <label>Outer <em>Emphasis</em> <input id="nested" type="text"> Tail</label>

        <label for="indirect">Indirect Label</label>
        <input id="indirect" type="text">
        <button id="ref_btn" aria-labelledby="indirect">Ignored</button>
        <div id="self_cyc" aria-labelledby="self_cyc">Self</div>
        </body></html>
    "#;
    let dom = parse::parse(html);
    let tree = A11yTree::build_from_nodes(&dom, None);

    let multi = dom.by_id(Dom::ROOT, "multi").unwrap();
    let empty_for = dom.by_id(Dom::ROOT, "empty_for").unwrap();
    let nested = dom.by_id(Dom::ROOT, "nested").unwrap();
    let ref_btn = dom.by_id(Dom::ROOT, "ref_btn").unwrap();
    let self_cyc = dom.by_id(Dom::ROOT, "self_cyc").unwrap();

    // Exact match between indexed A11yTree build and standalone compute_accessible_name.
    for &(id, expected) in &[
        (multi, "First Part Second Part Third"),
        (empty_for, "Wrapper Fallback"),
        (nested, "Outer Emphasis Tail"),
        (ref_btn, "Indirect Label"),
    ] {
        assert_eq!(sex_html::compute_accessible_name(&dom, id), expected);
        assert_eq!(tree.find_by_dom_id(id).unwrap().name, expected);
    }
    // Self-cycle in aria-labelledby must fall back cleanly without recursing infinitely.
    assert_eq!(sex_html::compute_accessible_name(&dom, self_cyc), "");
}

#[test]
fn structural_pseudos_and_sibling_combinators_small_and_large() {
    use sex_html::css;

    // Build both a small parent (<= 8 children) and a large parent (> 8 children, indexed)
    // mixing tags and text nodes.
    let mut html = String::from("<div><section id=\"small\">");
    html.push_str("text<i id=\"s0\"></i><span id=\"s1\" class=\"a\"></span><span id=\"s2\" class=\"b\"></span><b id=\"s3\"></b>");
    html.push_str("</section><section id=\"large\">");
    for i in 0..24 {
        if i % 3 == 0 {
            html.push_str(" txt ");
        }
        let (tag, cls) = match i {
            0 => ("h2", "onlyh"),
            5 => ("li", "a"),
            12 => ("li", "b"),
            19 => ("li", "c"),
            _ if i % 4 == 0 => ("span", "s"),
            _ => ("li", "item"),
        };
        html.push_str(&format!("<{tag} id=\"l{i}\" class=\"{cls}\">{i}</{tag}>"));
    }
    html.push_str("</section><div id=\"only_wrap\"><em id=\"alone\">x</em></div></div>");

    let dom = parse::parse(&html);
    let ids = |root_id: &str, sel_text: &str| -> Vec<String> {
        let root = dom.by_id(Dom::ROOT, root_id).unwrap();
        let sels = css::parse_selector_list(sel_text);
        dom.query(root, &sels, true)
            .into_iter()
            .filter_map(|n| dom.attr(n, "id").map(String::from))
            .collect()
    };

    // Small parent checks
    assert_eq!(ids("small", ":first-child"), ["s0"]);
    assert_eq!(ids("small", ":last-child"), ["s3"]);
    assert_eq!(ids("small", ":only-of-type"), ["s0", "s3"]);
    assert_eq!(ids("small", "span:first-of-type"), ["s1"]);
    assert_eq!(ids("small", "span:last-of-type"), ["s2"]);
    assert_eq!(ids("small", ".a + span"), ["s2"]);
    assert_eq!(ids("small", ".a ~ b"), ["s3"]);
    assert_eq!(ids("only_wrap", ":only-child"), ["alone"]);
    assert_eq!(ids("only_wrap", ":only-of-type"), ["alone"]);

    // Large parent (> 8 children, exercises SiblingCache + SubMemo)
    assert_eq!(ids("large", ":first-child"), ["l0"]);
    assert_eq!(ids("large", ":last-child"), ["l23"]);
    assert_eq!(ids("large", ":only-child"), Vec::<String>::new());
    assert_eq!(ids("large", ":only-of-type"), ["l0"]);
    assert_eq!(ids("large", "h2:only-of-type"), ["l0"]);
    assert_eq!(ids("large", "li:first-of-type"), ["l1"]);
    assert_eq!(ids("large", "li:last-of-type"), ["l23"]);
    assert_eq!(ids("large", "span:first-of-type"), ["l4"]);
    assert_eq!(ids("large", "span:last-of-type"), ["l20"]);
    assert_eq!(ids("large", ":nth-child(3n+1)"), ["l0", "l3", "l6", "l9", "l12", "l15", "l18", "l21"]);
    assert_eq!(ids("large", ":nth-last-child(-n+3)"), ["l21", "l22", "l23"]);
    assert_eq!(ids("large", ".a + li"), ["l6"]);
    assert_eq!(ids("large", ".a ~ .b"), ["l12"]);
    assert_eq!(ids("large", ".a ~ .b ~ .c"), ["l19"]);
    assert_eq!(ids("large", ".absent ~ li"), Vec::<String>::new());
    assert_eq!(ids("large", "li:has(+ .b)"), ["l11"]);
    assert_eq!(ids("large", "h2:has(~ .c)"), ["l0"]);

    // Reverse-order matching against `.a ~ .b ~ .c` and `.a ~ li` (verifies order independence of SubMemo)
    let large = dom.by_id(Dom::ROOT, "large").unwrap();
    let sel_chain = css::parse_selector(".a ~ .b ~ .c").unwrap();
    let sel_sub = css::parse_selector(".a ~ li").unwrap();
    let kids: Vec<_> = dom.element_children(large).collect();
    for (idx, &kid) in kids.iter().enumerate().rev() {
        assert_eq!(css::matches(&dom, kid, &sel_chain), idx == 19, "idx={idx}");
        let is_li = dom.tag(kid) == Some("li");
        assert_eq!(css::matches(&dom, kid, &sel_sub), is_li && idx > 5, "idx={idx}");
    }
}

#[test]
fn dynamic_dom_mutations_with_query_selector_and_sibling_cache() {
    use sex_html::{css, dom::Kind};

    let mut html = String::from("<html><style>.sel ~ li { color: #aa0000; } li:hover ~ li { background: #112233; }</style><body><ul id=\"u1\">");
    for i in 0..20 {
        html.push_str(&format!("<li id=\"m{i}\">{i}</li>"));
    }
    html.push_str("</ul><ul id=\"u2\">");
    for i in 0..12 {
        let cls = if i == 3 { " class=\"sel\"" } else { "" };
        html.push_str(&format!("<li id=\"n{i}\"{cls}>{i}</li>"));
    }
    html.push_str("</ul></body></html>");

    let mut dom = parse::parse(&html);
    let u1 = dom.by_id(Dom::ROOT, "u1").unwrap();
    let u2 = dom.by_id(Dom::ROOT, "u2").unwrap();
    let sel_sub = css::parse_selector_list(".sel ~ li");
    let sel_scope = css::parse_selector_list(":scope > .sel ~ li");
    let sel_hover = css::parse_selector_list("li:hover ~ li");
    let sel_focus = css::parse_selector_list("li:focus ~ li");

    // 1. Initially u1 has no .sel, u2 has .sel at index 3 (n4..n11 = 8 matches).
    assert_eq!(dom.query(u1, &sel_sub, true).len(), 0);
    assert_eq!(dom.query(u2, &sel_sub, true).len(), 8);
    assert_eq!(dom.query(u1, &sel_scope, true).len(), 0);
    assert_eq!(dom.query(u2, &sel_scope, true).len(), 8);

    // 2. set_attr adds class="sel" on m10 -> m11..m19 (9 matches) must update immediately!
    let m10 = dom.by_id(Dom::ROOT, "m10").unwrap();
    let m2 = dom.by_id(Dom::ROOT, "m2").unwrap();
    let m19 = dom.by_id(Dom::ROOT, "m19").unwrap();
    dom.set_attr(m10, "class", "sel");
    assert_eq!(dom.query(u1, &sel_sub, true).len(), 9);
    let s1 = styles(&dom, &[], 800, 600);
    assert_ne!(s1[m10].as_ref().unwrap().color, 0xFF_AA0000);
    assert_eq!(s1[m19].as_ref().unwrap().color, 0xFF_AA0000);

    // 3. Move m10 before m2 -> now at index 2, so 17 following <li> siblings match!
    dom.insert(u1, m10, Some(m2));
    assert_eq!(dom.query(u1, &sel_sub, true).len(), 17);

    // 4. remove_attr("class") on m10 -> 0 matches again!
    dom.remove_attr(m10, "class");
    assert_eq!(dom.query(u1, &sel_sub, true).len(), 0);

    // 5. Dynamic hover & focus state transitions invalidate SubMemo without any Dom method call!
    dom.hover = Some(m2);
    // m2 is now at index 3 (after m10 was moved before it), so 16 siblings follow m2.
    assert_eq!(dom.query(u1, &sel_hover, true).len(), 16);
    let s_hov = styles(&dom, &[], 800, 600);
    assert_eq!(s_hov[m19].as_ref().unwrap().background, 0xFF_112233);
    dom.hover = None;
    assert_eq!(dom.query(u1, &sel_hover, true).len(), 0);

    dom.caret = Some((m10, 0));
    assert_eq!(dom.query(u1, &sel_focus, true).len(), 17);
    dom.caret = None;
    assert_eq!(dom.query(u1, &sel_focus, true).len(), 0);

    // 6. Detach & prepend new element -> :first-child / :nth-child / :last-child stay exact!
    let fresh = dom.create(Kind::Element {
        tag: String::from("li"),
        attrs: vec![(String::from("id"), String::from("prep")), (String::from("class"), String::from("sel"))],
    });
    let first_u1 = dom.nodes[u1].children[0];
    dom.insert(u1, fresh, Some(first_u1));
    assert_eq!(dom.query(u1, &css::parse_selector_list(":first-child"), true), [fresh]);
    assert_eq!(dom.query(u1, &sel_sub, true).len(), 20);
    dom.detach(fresh);
    assert_eq!(dom.query(u1, &sel_sub, true).len(), 0);
}

#[test]
fn nested_z_index_stacking_contexts_and_detached_layer_inheritance() {
    let html = r#"
        <!DOCTYPE html><html><head><style>
        .neg { position: relative; z-index: -10; }
        .flow { display: block; }
        .ctx1 { position: relative; z-index: 1; }
        .ctx1-high { position: relative; z-index: 999; }
        .ctx2 { position: relative; z-index: 2; }
        .ctx2-neg { position: relative; z-index: -5; }
        .auto { position: relative; }
        </style></head><body>
            <div id="neg" class="neg"><span id="neg_child">Neg</span></div>
            <div id="flow" class="flow"><span id="flow_child">Flow</span></div>
            <div id="ctx2" class="ctx2">
                <div id="ctx2_neg" class="ctx2-neg"><span id="ctx2_neg_child">C2Neg</span></div>
            </div>
            <div id="ctx1" class="ctx1">
                <div id="ctx1_high" class="ctx1-high"><span id="ctx1_high_child">C1High</span></div>
                <div id="ctx1_auto" class="auto"><span id="ctx1_auto_child">C1Auto</span></div>
            </div>
        </body></html>
    "#;
    let mut dom = parse::parse(html);
    // Add a detached subtree to verify detached roots safely inherit flow_rank.
    let detached = dom.create(sex_html::dom::Kind::Element {
        tag: String::from("div"),
        attrs: vec![(String::from("id"), String::from("det"))],
    });
    let det_child = dom.add(
        detached,
        sex_html::dom::Kind::Element {
            tag: String::from("span"),
            attrs: vec![],
        },
    );

    let computed = styles(&dom, &[], 800, 600);
    let page = layout_in(&dom, &computed, 800, 600, &BenchHost);

    let layer_of = |id: &str| page.layers[dom.by_id(Dom::ROOT, id).unwrap()];

    // Static descendants must inherit their nearest positioned ancestor's layer rank.
    assert_eq!(layer_of("neg"), layer_of("neg_child"));
    assert_eq!(layer_of("flow"), layer_of("flow_child"));
    assert_eq!(layer_of("ctx1_high"), layer_of("ctx1_high_child"));
    assert_eq!(layer_of("ctx1_auto"), layer_of("ctx1_auto_child"));
    assert_eq!(layer_of("ctx2_neg"), layer_of("ctx2_neg_child"));

    // Detached subtree inherits normal-flow layer rank cleanly.
    assert_eq!(page.layers[detached], layer_of("flow"));
    assert_eq!(page.layers[det_child], layer_of("flow"));

    // Paint order: neg < flow < ctx1 < ctx1_auto < ctx1_high < ctx2 < ctx2_neg
    // (ctx1's z-index:999 child stays inside ctx1's stacking context, below ctx2!)
    assert!(layer_of("neg") < layer_of("flow"));
    assert!(layer_of("flow") < layer_of("ctx1"));
    assert!(layer_of("ctx1") < layer_of("ctx1_auto"));
    assert!(layer_of("ctx1_auto") < layer_of("ctx1_high"));
    assert!(layer_of("ctx1_high") < layer_of("ctx2"));
    assert!(layer_of("ctx2") < layer_of("ctx2_neg"));
}
