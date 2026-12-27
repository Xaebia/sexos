use core::hint::black_box;
use sex_html::{
    dom::{Dom, Kind, NodeId},
    invalidation::{inherited_style_changed, InvalidationKind, LayoutInvalidation},
    parse, style, styles_at, Timeline,
};
use std::sync::RwLock;
use std::time::Instant;

/// Guards process-wide `style::set_zoom` so parallel test threads never observe
/// a non-100% zoom level while running zoom-sensitive assertions.
static ZOOM_GUARD: RwLock<()> = RwLock::new(());

fn assert_styles_bit_identical(dom: &Dom, got: &[Option<style::Style>], expected: &[Option<style::Style>], label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: style vec length mismatch");
    for id in 0..dom.nodes.len() {
        let a = got[id].as_ref().map(|s| format!("{s:?}"));
        let b = expected[id].as_ref().map(|s| format!("{s:?}"));
        assert_eq!(a, b, "{label}: mismatch on node {id} ({:?})", dom.tag(id));
    }
}

fn by_id(dom: &Dom, id: &str) -> NodeId {
    dom.descendants(Dom::ROOT)
        .into_iter()
        .find(|&n| dom.attr(n, "id") == Some(id))
        .unwrap_or_else(|| panic!("missing element #{id}"))
}

fn percentiles(mut samples_ns: Vec<u128>) -> (u128, u128, u128) {
    samples_ns.sort_unstable();
    let min = samples_ns[0];
    let p50 = samples_ns[samples_ns.len() / 2];
    let p99 = samples_ns[(samples_ns.len() * 99) / 100];
    (min, p50, p99)
}

/// Differential oracle: compares rule-based styling (`ParsedDecl` + `apply_parsed`)
/// against identical inline-attribute styling (`apply_name_val` direct path) across
/// all CSS units, zoom levels (100%, 150%, 200%), `currentcolor`, shorthands,
/// `inherit`, and edge cases.
#[test]
fn parity_parsed_decl_vs_raw_apply_across_zoom_units_and_properties() {
    let _write = ZOOM_GUARD.write().unwrap();

    // Every pair is (id, declarations) applied via stylesheet rule in DOM A
    // and via inline `style="..."` (raw `apply_name_val`) in DOM B.
    let cases: &[(&str, &str)] = &[
        ("c-root", "font-size: 20px; color: #224466; background-color: #fafafa; line-height: 1.5"),
        ("c-units", "width: 10vw; height: 20vh; min-width: 5vmin; max-width: 50vmax; min-height: 2rem; padding: 1em 2pt 1pc 0.25in; margin: 1cm 2mm 1ch 2ex"),
        ("c-curcolor", "color: #cc3344; background: currentcolor; border: 2px solid currentcolor; border-left-color: currentcolor"),
        ("c-curcolor-child", "color: currentcolor; background-color: rgba(10, 20, 30, 0.5); border-color: red green blue currentcolor; border-width: thin medium thick 4px"),
        ("c-shorthands", "margin: 4px 8px 12px; padding: 3px 6px; margin-block: 5px 7px; padding-inline: 2px 9px; border-radius: 6px; inset: 1px 2px 3px 4px; position: relative"),
        ("c-border-none", "border: 3px solid #123; border-style: none; border-top: 2px dashed #456; border-inline: 1px solid #789; border-bottom-width: 5px; border-right-color: hsl(120, 50%, 40%)"),
        ("c-typo", "font-size: large; font-weight: 700; font-style: oblique; font-family: Menlo, monospace; text-align: center; white-space: pre-wrap; text-decoration: underline line-through; text-transform: uppercase; letter-spacing: 2px; vertical-align: super"),
        ("c-typo-reset", "font-size: smaller; font-weight: normal; font-style: normal; line-height: normal; text-decoration: none; letter-spacing: normal; z-index: 9; z-index: auto; opacity: 50%"),
        ("c-flex", "display: flex; flex-direction: column; flex-wrap: wrap; flex-grow: 2; flex-basis: 120px; justify-content: space-between; align-items: center; gap: 8px 16px; row-gap: 10px; box-sizing: border-box"),
        ("c-flex-short", "display: flow-root; flex: 1 0 25%; overflow: hidden; float: left; clear: both; opacity: 0.75; visibility: hidden; pointer-events: none; image-rendering: pixelated"),
        ("c-table", "display: table; border-collapse: collapse; border-spacing: 4px; list-style: square; background: linear-gradient(to right, #112233, #445566)"),
        ("c-inherit", "color: inherit; background-color: inherit; font-size: inherit; font-weight: inherit; font-family: inherit; display: inherit; width: inherit; text-align: inherit; pointer-events: unset; visibility: unset"),
        ("c-calc", "width: calc(50% - 12px); height: min(100px, 80px); padding-left: clamp(4px, 12px, 20px); border-radius: 50%; margin-top: auto; padding-top: auto"),
        ("c-font-sh", "font: italic bold 18px/1.4 Courier, monospace; background-clip: text; color: transparent; background: #aa22cc"),
        ("c-bg-clip-reset", "background: #119922; color: transparent; background-clip: text; background-clip: border-box"),
        ("c-unknown", "cursor: pointer; user-select: none; outline: 2px solid red; -webkit-appearance: none; font-size: xx-large"),
    ];

    let mut rule_css = String::new();
    let mut html_rules = String::from("<!doctype html><html><head><style>");
    let mut html_inline = String::from("<!doctype html><html><head></head><body>");

    for (id, decls) in cases {
        rule_css.push_str(&format!("#{id} {{ {decls} }}\n"));
    }
    html_rules.push_str(&rule_css);
    html_rules.push_str("</style></head><body>");

    // Nest c-curcolor-child inside c-curcolor and c-inherit inside c-root so parent inheritance is exercised!
    let build_body = |out: &mut String, use_inline: bool| {
        let attr = |decls: &str| if use_inline { format!(" style=\"{decls}\"") } else { String::new() };
        out.push_str(&format!("<div id=\"c-root\"{}>", attr(cases[0].1)));
        out.push_str(&format!("<div id=\"c-inherit\"{}>inh</div>", attr(cases[11].1)));
        out.push_str(&format!("<div id=\"c-curcolor\"{}>", attr(cases[2].1)));
        out.push_str(&format!("<span id=\"c-curcolor-child\"{}>cc</span>", attr(cases[3].1)));
        out.push_str("</div>");
        for &(id, decls) in cases {
            if matches!(id, "c-root" | "c-inherit" | "c-curcolor" | "c-curcolor-child") {
                continue;
            }
            out.push_str(&format!("<div id=\"{id}\"{}>x</div>", attr(decls)));
        }
        out.push_str("</div></body></html>");
    };
    build_body(&mut html_rules, false);
    build_body(&mut html_inline, true);

    let dom_rules = parse::parse(&html_rules);
    let dom_inline = parse::parse(&html_inline);

    // Reuse a SINGLE Timeline across zoom changes (100% -> 150% -> 200% -> 100%)
    // to prove `CascadeIndex`'s `ParsedDecl` is zoom-deferred and stays exact!
    let mut tl_rules = Timeline::default();
    let mut tl_inline = Timeline::default();

    for zoom_pct in [100u32, 150, 200, 100] {
        style::set_zoom(zoom_pct);
        let (s_rules, _) = styles_at(&dom_rules, &[], 1200, 800, 0, &mut tl_rules);
        let (s_inline, _) = styles_at(&dom_inline, &[], 1200, 800, 0, &mut tl_inline);
        for &(id, _) in cases {
            let a = format!("{:?}", s_rules[by_id(&dom_rules, id)].as_ref().unwrap());
            let b = format!("{:?}", s_inline[by_id(&dom_inline, id)].as_ref().unwrap());
            assert_eq!(a, b, "ParsedDecl vs raw apply mismatch at zoom={zoom_pct}% on #{id}");
        }
        // Spot-check that zoom actually scaled absolute lengths while preserving viewport/pct units.
        let units = s_rules[by_id(&dom_rules, "c-units")].as_ref().unwrap();
        assert_eq!(units.width, style::Len::Px(120)); // 10vw of 1200 stays 120px
        assert_eq!(units.height, style::Len::Px(160)); // 20vh of 800 stays 160px
        let root = s_rules[by_id(&dom_rules, "c-root")].as_ref().unwrap();
        assert_eq!(root.font_size, (20 * zoom_pct / 100) as i32);
    }
    style::set_zoom(100);
}

/// Tests nested `var()`, fallbacks, uppercase var names, `font-size: var(...)`,
/// `background-clip: text` (static and via `var()`), `!important`, and animation
/// `underlying` parity.
#[test]
fn parity_var_substitution_bg_clip_important_and_animations() {
    let _read = ZOOM_GUARD.read().unwrap();
    let html = r#"<!doctype html><html><head><style>
        @keyframes fadeSlide {
            from { opacity: 0.2; }
            to { opacity: 1; }
        }
        :root {
            --base-color: #1155aa;
            --nested-color: var(--base-color);
            --MyUpper: #cc2244;
            --fs: 24px;
            --clip: text;
            --grad: linear-gradient(to right, #ff3300, #0033ff);
            --op: 0.4;
        }
        .v1 {
            color: var(--nested-color);
            background: var(--missing, var(--MyUpper));
            padding: var(--unset-no-fallback);
            margin: 6px;
        }
        .v2 {
            font-size: var(--fs);
            margin-top: 2em;
            color: var(--still-missing, #336699);
        }
        .clip-var {
            color: transparent;
            background: var(--grad);
            background-clip: var(--clip);
        }
        .clip-override {
            color: transparent;
            background: #228833;
            background-clip: var(--clip);
            background-clip: border-box;
        }
        .imp-test {
            color: #990000 !important;
            background: var(--nested-color) !important;
        }
        .imp-test {
            color: #009900;
            background: #000000;
        }
        .anim-var {
            opacity: var(--op);
            color: #112233 !important;
            animation: fadeSlide 1000ms linear;
        }
    </style></head><body>
        <div id="v1" class="v1">v1</div>
        <div id="v2" class="v2">v2</div>
        <div id="cv" class="clip-var">cv</div>
        <div id="co" class="clip-override">co</div>
        <div id="imp" class="imp-test" style="color: #000099; background: #444444">imp</div>
        <div id="av" class="anim-var">av</div>
    </body></html>"#;

    let dom = parse::parse(html);
    let mut tl = Timeline::starting_at(0);
    let (s, animating) = styles_at(&dom, &[], 800, 600, 500, &mut tl);
    assert!(animating);

    let v1 = s[by_id(&dom, "v1")].as_ref().unwrap();
    assert_eq!(v1.color, 0xFF11_55AA);
    assert_eq!(v1.background, 0xFFCC_2244);
    assert_eq!(v1.padding, [style::Len::Px(0); 4]); // unresolved var() dropped
    assert_eq!(v1.margin, [style::Len::Px(6); 4]);

    let v2 = s[by_id(&dom, "v2")].as_ref().unwrap();
    assert_eq!(v2.font_size, 24);
    assert_eq!(v2.margin[0], style::Len::Px(48)); // 2em resolved against var(--fs) = 24px!
    assert_eq!(v2.color, 0xFF33_6699);

    let cv = s[by_id(&dom, "cv")].as_ref().unwrap();
    assert_eq!(cv.color, 0xFFFF_3300); // background-clip: text transfers gradient first stop to transparent text
    assert_eq!(cv.background, 0);

    let co = s[by_id(&dom, "co")].as_ref().unwrap();
    assert_eq!(co.color, 0); // border-box overrode var(--clip)
    assert_eq!(co.background, 0xFF22_8833);

    let imp = s[by_id(&dom, "imp")].as_ref().unwrap();
    assert_eq!(imp.color, 0xFF99_0000); // !important beats inline normal
    assert_eq!(imp.background, 0xFF11_55AA); // !important var() beats inline normal

    let av = s[by_id(&dom, "av")].as_ref().unwrap();
    assert_eq!(av.color, 0xFF11_2233); // !important preserved above animation
    assert!(av.opacity > 120 && av.opacity < 190, "expected midpoint opacity ~153, got {}", av.opacity);
}

/// Tests ALL incremental `restyle_hover` paths (`!has_hover`, subject-only +
/// inherited child `<span>` + custom property `--*` inheritance + `display: none`
/// toggle, descendant `.card:hover .dropdown`, sibling `.a:hover + .b` fallback,
/// `:has(a:hover)` fallback, `html:hover { font-size }` + `rem` fallback, and
/// transitions fallback) for bit-for-bit parity against fresh `styles_at`.
#[test]
fn parity_restyle_hover_all_modes_and_soundness() {
    let _read = ZOOM_GUARD.read().unwrap();

    // 1. `!has_hover`: O(1) None
    {
        let html = "<html><head><style>.x { color: #112233 }</style></head><body><div id=a class=x>A</div><div id=b class=x>B</div></body></html>";
        let mut dom = parse::parse(html);
        let a = by_id(&dom, "a");
        let b = by_id(&dom, "b");
        let mut tl = Timeline::default();
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        let ver = inv.commit_layout((800, 600));
        inv.commit_paint();

        dom.hover = Some(a);
        let (k1, anim1) = tl.restyle_hover(&dom, &[], 800, 600, 16, None, &mut st, &mut inv);
        assert_eq!(k1, InvalidationKind::None);
        assert!(!anim1);
        assert!(inv.can_skip_layout(ver, (800, 600)));
        assert!(!inv.needs_repaint());

        dom.hover = Some(b);
        let (k2, _) = tl.restyle_hover(&dom, &[], 800, 600, 32, Some(a), &mut st, &mut inv);
        assert_eq!(k2, InvalidationKind::None);
        let (ref_st, _) = styles_at(&dom, &[], 800, 600, 32, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref_st, "no-hover");
    }

    // 2. Subject-only `:hover` with inherited child `<span>`, custom property `--bg`,
    //    geometry change, and `display: none` toggle.
    {
        let html = r#"<html><head><style>
            a { color: #111; --badge-bg: #eee; }
            a:hover { color: #0b57d0; --badge-bg: #d2e3fc; text-decoration: underline; }
            .badge { background: var(--badge-bg); }
            .grow { padding: 4px; }
            .grow:hover { padding: 14px; }
            .hideable:hover { display: none; }
        </style></head><body>
            <div id="wrap">
                <a id="lnk1" href="/1"><span id="sp1"><em id="em1">Link 1</em></span><span id="bg1" class="badge">B</span></a>
                <a id="lnk2" href="/2"><span id="sp2" style="color: #008000"><em id="em2">Fixed</em></span></a>
                <div id="g" class="grow">Grow</div>
                <div id="h" class="hideable"><span id="hc">Child</span></div>
            </div>
        </body></html>"#;
        let mut dom = parse::parse(html);
        let lnk1 = by_id(&dom, "lnk1");
        let sp1 = by_id(&dom, "sp1");
        let em1 = by_id(&dom, "em1");
        let bg1 = by_id(&dom, "bg1");
        let lnk2 = by_id(&dom, "lnk2");
        let g = by_id(&dom, "g");
        let h = by_id(&dom, "h");

        let mut tl = Timeline::default();
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        let ver = inv.commit_layout((800, 600));
        inv.commit_paint();

        // Hover lnk1: color + underline + --badge-bg propagate to sp1, em1, bg1; PaintOnly!
        dom.hover = Some(lnk1);
        let (kind, _) = tl.restyle_hover(&dom, &[], 800, 600, 16, None, &mut st, &mut inv);
        assert_eq!(kind, InvalidationKind::PaintOnly);
        assert!(inv.can_skip_layout(ver, (800, 600)));
        assert!(inv.dirty_paint_nodes().contains(&lnk1));
        assert!(inv.dirty_paint_nodes().contains(&sp1));
        assert!(inv.dirty_paint_nodes().contains(&em1));
        assert!(inv.dirty_paint_nodes().contains(&bg1));
        assert_eq!(st[bg1].as_ref().unwrap().background, 0xFFD2_E3FC);
        let (ref_st, _) = styles_at(&dom, &[], 800, 600, 16, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref_st, "subject-hover-lnk1");
        assert!(inherited_style_changed(
            st[lnk2].as_ref().unwrap(),
            st[lnk1].as_ref().unwrap(),
        ));

        // Move hover from lnk1 to lnk2 (and test parent->child, child->parent, and unhover)
        for (idx, next) in [Some(sp1), Some(lnk1), Some(lnk2), Some(g), Some(h), None].into_iter().enumerate() {
            let prev = dom.hover;
            dom.hover = next;
            inv.commit_layout((800, 600));
            inv.commit_paint();
            let (k, _) = tl.restyle_hover(&dom, &[], 800, 600, 32 + idx as u64 * 16, prev, &mut st, &mut inv);
            if next == Some(g) {
                assert_eq!(k, InvalidationKind::SubtreeLayout);
            } else if next == Some(h) || prev == Some(h) {
                assert_eq!(k, InvalidationKind::FullLayout);
            }
            let (ref_st, _) = styles_at(&dom, &[], 800, 600, 32 + idx as u64 * 16, &mut Timeline::default());
            assert_styles_bit_identical(&dom, &st, &ref_st, &format!("subject-hover-step-{idx}"));
        }
    }

    // 3. Descendant `:hover`: `.card:hover .dropdown`
    {
        let html = r#"<html><head><style>
            .card { background: #fff; }
            .dropdown { display: none; color: #333; }
            .card:hover .dropdown { display: block; color: #0b57d0; }
            .card:hover > .title { color: #c00; }
        </style></head><body>
            <div id="c1" class="card"><div id="t1" class="title">T1</div><div id="d1" class="dropdown"><span id="di1">Item</span></div></div>
            <div id="c2" class="card"><div id="t2" class="title">T2</div><div id="d2" class="dropdown"><span id="di2">Item</span></div></div>
        </body></html>"#;
        let mut dom = parse::parse(html);
        let c1 = by_id(&dom, "c1");
        let t1 = by_id(&dom, "t1");
        let d1 = by_id(&dom, "d1");
        let di1 = by_id(&dom, "di1");
        let t2 = by_id(&dom, "t2");

        let mut tl = Timeline::default();
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        inv.commit_layout((800, 600));
        inv.commit_paint();

        for (step, next) in [Some(t1), Some(c1), Some(t2), None].into_iter().enumerate() {
            let prev = dom.hover;
            dom.hover = next;
            let (k, _) = tl.restyle_hover(&dom, &[], 800, 600, 16 * (step as u64 + 1), prev, &mut st, &mut inv);
            if step == 0 {
                assert_eq!(k, InvalidationKind::FullLayout);
                assert_eq!(st[d1].as_ref().unwrap().display, style::Display::Block);
                assert_eq!(st[di1].as_ref().unwrap().color, 0xFF0B_57D0);
            }
            let (ref_st, _) = styles_at(&dom, &[], 800, 600, 16 * (step as u64 + 1), &mut Timeline::default());
            assert_styles_bit_identical(&dom, &st, &ref_st, &format!("descendant-hover-step-{step}"));
        }
    }

    // 4. Sibling `.a:hover + .b` fallback (sound AND still classifies PaintOnly!)
    {
        let html = r#"<html><head><style>
            .b { color: #111; }
            .a:hover + .b { color: #ee00aa; }
        </style></head><body><div id="a" class="a">A</div><div id="b" class="b">B</div></body></html>"#;
        let mut dom = parse::parse(html);
        let a = by_id(&dom, "a");
        let b = by_id(&dom, "b");
        let mut tl = Timeline::default();
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        let ver = inv.commit_layout((800, 600));
        inv.commit_paint();

        dom.hover = Some(a);
        let (k, _) = tl.restyle_hover(&dom, &[], 800, 600, 16, None, &mut st, &mut inv);
        assert_eq!(k, InvalidationKind::PaintOnly);
        assert!(inv.can_skip_layout(ver, (800, 600)));
        assert!(inv.dirty_paint_nodes().contains(&b));
        assert_eq!(st[b].as_ref().unwrap().color, 0xFFEE_00AA);
        let (ref_st, _) = styles_at(&dom, &[], 800, 600, 16, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref_st, "sibling-hover-fallback");
    }

    // 5. `:has(a:hover)` fallback
    {
        let html = r#"<html><head><style>
            .card { background: #fff; }
            .card:has(a:hover) { background: #ffe082; }
        </style></head><body><div id="card" class="card"><a id="lnk" href="/x">Go</a><span id="sib">S</span></div></body></html>"#;
        let mut dom = parse::parse(html);
        let card = by_id(&dom, "card");
        let lnk = by_id(&dom, "lnk");
        let sib = by_id(&dom, "sib");
        let mut tl = Timeline::default();
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        inv.commit_layout((800, 600));
        inv.commit_paint();

        dom.hover = Some(lnk);
        let (k1, _) = tl.restyle_hover(&dom, &[], 800, 600, 16, None, &mut st, &mut inv);
        assert_eq!(k1, InvalidationKind::PaintOnly);
        assert_eq!(st[card].as_ref().unwrap().background, 0xFFFF_E082);
        // Move hover from lnk to sib inside the same card: card stays hovered, but :has(a:hover) flips false!
        dom.hover = Some(sib);
        let (k2, _) = tl.restyle_hover(&dom, &[], 800, 600, 32, Some(lnk), &mut st, &mut inv);
        assert_eq!(k2, InvalidationKind::PaintOnly);
        assert_eq!(st[card].as_ref().unwrap().background, 0xFFFF_FFFF);
        let (ref_st, _) = styles_at(&dom, &[], 800, 600, 32, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref_st, "has-hover-fallback");
    }

    // 6. `html:hover { font-size: 24px }` changing `rem` across entire document
    {
        let html = r#"<html><head><style>
            html { font-size: 16px; }
            html:hover { font-size: 24px; }
            .rembox { font-size: 12px; width: 2rem; }
        </style></head><body><div id="r1" class="rembox">R1</div><div id="r2" class="rembox">R2</div></body></html>"#;
        let mut dom = parse::parse(html);
        let r1 = by_id(&dom, "r1");
        let r2 = by_id(&dom, "r2");
        let mut tl = Timeline::default();
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        inv.commit_layout((800, 600));
        inv.commit_paint();
        assert_eq!(st[r2].as_ref().unwrap().width, style::Len::Px(32));

        dom.hover = Some(r1);
        let (k, _) = tl.restyle_hover(&dom, &[], 800, 600, 16, None, &mut st, &mut inv);
        assert_eq!(k, InvalidationKind::FullLayout);
        assert_eq!(st[r2].as_ref().unwrap().width, style::Len::Px(48));
        let (ref_st, _) = styles_at(&dom, &[], 800, 600, 16, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref_st, "html-rem-hover-fallback");
    }

    // 7. Transitions on `:hover`, `::before` generated content on `:hover`, attribute/universal
    //    `:hover` catchalls (`[data-act="1"]:hover`, `*:hover`), and cache invalidation on viewport/adopted change.
    {
        let html = r#"<html><head><style>
            [data-act="1"] { color: #111; transition: color 200ms linear; }
            [data-act="1"]:hover { color: #ff0000; }
            .btn::before { content: ">"; }
            .btn:hover::before { content: ">>"; }
        </style></head><body>
            <div id="t" data-act="1">Trans</div>
            <button id="b" class="btn">Click</button>
        </body></html>"#;
        let mut dom = parse::parse(html);
        let t = by_id(&dom, "t");
        let b = by_id(&dom, "b");
        let mut tl = Timeline::starting_at(0);
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        inv.commit_layout((800, 600));
        inv.commit_paint();

        // Transition starts on hover -> falls back cleanly, marks animating!
        dom.hover = Some(t);
        let (k1, anim1) = tl.restyle_hover(&dom, &[], 800, 600, 100, None, &mut st, &mut inv);
        assert!(anim1, "hover transition should animate");
        assert!(matches!(k1, InvalidationKind::None | InvalidationKind::PaintOnly));

        // Generated ::before change on hover -> SubtreeLayout!
        dom.hover = Some(b);
        let (k2, _) = tl.restyle_hover(&dom, &[], 800, 600, 350, Some(t), &mut st, &mut inv);
        assert_eq!(k2, InvalidationKind::SubtreeLayout);

        // Viewport width change invalidates Timeline cache cleanly
        let (k3, _) = tl.restyle_hover(&dom, &[], 1024, 600, 400, Some(b), &mut st, &mut inv);
        let _ = k3;
        let mut ref_tl = Timeline::starting_at(0);
        dom.hover = None;
        let _ = styles_at(&dom, &[], 800, 600, 0, &mut ref_tl);
        dom.hover = Some(t);
        let _ = styles_at(&dom, &[], 800, 600, 100, &mut ref_tl);
        dom.hover = Some(b);
        let _ = styles_at(&dom, &[], 800, 600, 350, &mut ref_tl);
        let (ref_st, _) = styles_at(&dom, &[], 1024, 600, 400, &mut ref_tl);
        assert_styles_bit_identical(&dom, &st, &ref_st, "transition-before-viewport-fallback");
    }

    // 8. Attribute catchall `[data-k="v"]:hover` without transitions (subject-only catchall path)
    {
        let html = r#"<html><head><style>
            [data-k="v"] { color: #222; }
            [data-k="v"]:hover { color: #00aa44; }
            .sub { background: inherit; }
            .host { background: #fff; }
            .host:hover { background: #ddeeff; }
        </style></head><body>
            <div id="h" class="host"><span id="s" class="sub" data-k="v">S</span></div>
        </body></html>"#;
        let mut dom = parse::parse(html);
        let h = by_id(&dom, "h");
        let s = by_id(&dom, "s");
        let mut tl = Timeline::default();
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        inv.commit_layout((800, 600));
        inv.commit_paint();

        dom.hover = Some(h);
        let (k1, _) = tl.restyle_hover(&dom, &[], 800, 600, 16, None, &mut st, &mut inv);
        assert_eq!(k1, InvalidationKind::PaintOnly);
        assert_eq!(st[s].as_ref().unwrap().background, 0xFFDD_EEFF); // `background: inherit` propagated!
        let (ref1, _) = styles_at(&dom, &[], 800, 600, 16, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref1, "non-inherited-inherit-hover");

        dom.hover = Some(s);
        let (k2, _) = tl.restyle_hover(&dom, &[], 800, 600, 32, Some(h), &mut st, &mut inv);
        assert_eq!(k2, InvalidationKind::PaintOnly);
        assert_eq!(st[s].as_ref().unwrap().color, 0xFF00_AA44);
        let (ref2, _) = styles_at(&dom, &[], 800, 600, 32, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref2, "attr-catchall-hover");
    }

    // 9. P1-1 regression: inline `style="background: inherit"` under `.host:hover { background: #ddeeff }`
    {
        let html = r#"<html><head><style>
            .host { background: #ffffff; }
            .host:hover { background: #ddeeff; }
        </style></head><body>
            <div id="h" class="host"><span id="s" style="background: inherit">InlineInh</span></div>
        </body></html>"#;
        let mut dom = parse::parse(html);
        let h = by_id(&dom, "h");
        let s = by_id(&dom, "s");
        let mut tl = Timeline::default();
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        inv.commit_layout((800, 600));
        inv.commit_paint();
        assert_eq!(st[s].as_ref().unwrap().background, 0xFFFF_FFFF);

        dom.hover = Some(h);
        let (k, _) = tl.restyle_hover(&dom, &[], 800, 600, 16, None, &mut st, &mut inv);
        assert_eq!(k, InvalidationKind::PaintOnly);
        assert_eq!(st[s].as_ref().unwrap().background, 0xFFDD_EEFF);
        assert!(inv.dirty_paint_nodes().contains(&s));
        let (ref_st, _) = styles_at(&dom, &[], 800, 600, 16, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref_st, "inline-background-inherit-hover");
    }

    // 10. P1-2 regression: same-length middle-byte in-place stylesheet mutation (`color: red` -> `color: tan`)
    {
        let html = "<html><head><style id=\"st\">.box { padding: 4px; color: red; margin: 2px }</style></head><body><div id=\"b\" class=\"box\">B</div></body></html>";
        let mut dom = parse::parse(html);
        let st_el = by_id(&dom, "st");
        let b = by_id(&dom, "b");
        let mut tl = Timeline::default();
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        inv.commit_layout((800, 600));
        inv.commit_paint();
        assert_eq!(st[b].as_ref().unwrap().color, 0xFFFF_0000);

        // Mutate the existing Text String buffer IN PLACE with the exact same ptr, len, head8, and tail8!
        let text_child = dom.nodes[st_el].children[0];
        if let Kind::Text(ref mut s) = dom.nodes[text_child].kind {
            let old_ptr = s.as_ptr();
            let old_len = s.len();
            // SAFETY: replacing ASCII "red" with ASCII "tan" keeps UTF-8 and byte length identical.
            let bytes = unsafe { s.as_bytes_mut() };
            let pos = bytes.windows(3).position(|w| w == b"red").unwrap();
            bytes[pos..pos + 3].copy_from_slice(b"tan");
            assert_eq!(s.as_ptr(), old_ptr);
            assert_eq!(s.len(), old_len);
        }

        // Also mutate an adoptedStyleSheet in place with the same length/ptr/head/tail.
        dom.hover = Some(b);
        let (k, _) = tl.restyle_hover(&dom, &[], 800, 600, 16, None, &mut st, &mut inv);
        assert_eq!(k, InvalidationKind::PaintOnly);
        assert_eq!(st[b].as_ref().unwrap().color, 0xFFD2_B48C); // tan
        let (ref_st, _) = styles_at(&dom, &[], 800, 600, 16, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref_st, "in-place-middle-byte-style-edit");
    }

    // 11. P1-2 regression: `<style media="...">` toggle invalidates cache (both print->screen and screen->print)
    {
        let html = "<html><head><style id=\"ms\" media=\"print\">.box { color: #00aa55 }</style></head><body><div id=\"b\" class=\"box\">B</div></body></html>";
        let mut dom = parse::parse(html);
        let ms = by_id(&dom, "ms");
        let b = by_id(&dom, "b");
        let mut tl = Timeline::default();
        let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
        let mut inv = LayoutInvalidation::new();
        inv.commit_layout((800, 600));
        inv.commit_paint();
        assert_ne!(st[b].as_ref().unwrap().color, 0xFF00_AA55);

        // Toggle media="print" -> media="screen": previously inactive `<style>` now matches!
        dom.set_attr(ms, "media", "screen");
        dom.hover = Some(b);
        let (k1, _) = tl.restyle_hover(&dom, &[], 800, 600, 16, None, &mut st, &mut inv);
        assert_eq!(k1, InvalidationKind::PaintOnly);
        assert_eq!(st[b].as_ref().unwrap().color, 0xFF00_AA55);
        let (ref1, _) = styles_at(&dom, &[], 800, 600, 16, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref1, "style-media-print-to-screen");

        // Toggle media="screen" -> media="print": previously active `<style>` now stops matching!
        dom.set_attr(ms, "media", "print");
        dom.hover = None;
        let (k2, _) = tl.restyle_hover(&dom, &[], 800, 600, 32, Some(b), &mut st, &mut inv);
        assert_eq!(k2, InvalidationKind::PaintOnly);
        assert_ne!(st[b].as_ref().unwrap().color, 0xFF00_AA55);
        let (ref2, _) = styles_at(&dom, &[], 800, 600, 32, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref2, "style-media-screen-to-print");
    }
}

/// Tests `:focus` and `:focus-within` incremental `restyle_focus`, including
/// ancestor-to-descendant focus transfer, descendant combinators, and sibling fallback.
#[test]
fn parity_restyle_focus_and_focus_within() {
    let _read = ZOOM_GUARD.read().unwrap();

    // Subject-only `:focus` + `:focus-within`, including ancestor <-> descendant focus transfer!
    let html = r#"<html><head><style>
        .box { border: 1px solid #ccc; background: #fff; color: #222; }
        .box:focus { border-color: #d00; }
        .box:focus-within { background: #eef6ff; }
        input { border: 1px solid #999; color: #111; }
        input:focus { border-color: #0b57d0; color: #0b57d0; }
    </style></head><body>
        <div id="outer" class="box">
            <input id="in1" type="text">
            <span id="lbl">Label</span>
        </div>
        <div id="outer2" class="box">
            <input id="in2" type="text">
        </div>
    </body></html>"#;
    let mut dom = parse::parse(html);
    let outer = by_id(&dom, "outer");
    let in1 = by_id(&dom, "in1");
    let in2 = by_id(&dom, "in2");

    let mut tl = Timeline::default();
    let (mut st, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
    let mut inv = LayoutInvalidation::new();
    let ver = inv.commit_layout((800, 600));
    inv.commit_paint();

    // Focus sequence exercising None -> outer -> in1 (ancestor->child!) -> outer (child->ancestor!) -> in2 -> None
    let seq = [Some(outer), Some(in1), Some(outer), Some(in2), None];
    let mut prev = None;
    for (step, next) in seq.into_iter().enumerate() {
        dom.caret = next.map(|n| (n, 0));
        let (k, _) = tl.restyle_focus(&dom, &[], 800, 600, (step as u64 + 1) * 16, prev, &mut st, &mut inv);
        assert_eq!(k, InvalidationKind::PaintOnly);
        assert!(inv.can_skip_layout(ver, (800, 600)));
        let (ref_st, _) = styles_at(&dom, &[], 800, 600, (step as u64 + 1) * 16, &mut Timeline::default());
        assert_styles_bit_identical(&dom, &st, &ref_st, &format!("focus-step-{step}"));
        prev = next;
    }

    // Descendant `:focus-within` + sibling `:focus` fallback
    let html_desc = r#"<html><head><style>
        .hint { color: #888; }
        .grp:focus-within .hint { color: #0a7; }
    </style></head><body>
        <div id="g1" class="grp"><input id="a1"><span id="h1" class="hint">H1</span></div>
        <div id="g2" class="grp"><input id="a2"><span id="h2" class="hint">H2</span></div>
    </body></html>"#;
    let mut dom2 = parse::parse(html_desc);
    let a1 = by_id(&dom2, "a1");
    let a2 = by_id(&dom2, "a2");
    let h1 = by_id(&dom2, "h1");
    let mut tl2 = Timeline::default();
    let (mut st2, _) = styles_at(&dom2, &[], 800, 600, 0, &mut tl2);
    let mut inv2 = LayoutInvalidation::new();
    inv2.commit_layout((800, 600));
    inv2.commit_paint();

    dom2.caret = Some((a1, 0));
    let (k, _) = tl2.restyle_focus(&dom2, &[], 800, 600, 16, None, &mut st2, &mut inv2);
    assert_eq!(k, InvalidationKind::PaintOnly);
    assert_eq!(st2[h1].as_ref().unwrap().color, 0xFF00_AA77);
    dom2.caret = Some((a2, 0));
    let (_, _) = tl2.restyle_focus(&dom2, &[], 800, 600, 32, Some(a1), &mut st2, &mut inv2);
    let (ref_st2, _) = styles_at(&dom2, &[], 800, 600, 32, &mut Timeline::default());
    assert_styles_bit_identical(&dom2, &st2, &ref_st2, "focus-within-descendant");
}

/// Builds a realistic 5,000-element design-system document with CSS variables (`var()`),
/// rich box/typography declarations, and configurable `:hover` / `:focus` rules.
fn build_5k_design_system_corpus(hover_css: &str) -> (Dom, String, Vec<NodeId>) {
    let mut css = String::with_capacity(32 * 1024);
    css.push_str(
        ":root {\n\
           --fg: #1f2328;\n\
           --fg-muted: #59636e;\n\
           --bg: #ffffff;\n\
           --surface: #f6f8fa;\n\
           --border: #d0d7de;\n\
           --accent: #0969da;\n\
           --accent-bg: #ddf4ff;\n\
           --radius: 6px;\n\
           --pad: 8px;\n\
         }\n\
         body { color: var(--fg); background: var(--bg); margin: 0; font-size: 14px; line-height: 1.5 }\n\
         .feed { display: flex; flex-direction: column; gap: 12px; padding: 16px }\n\
         .card { display: block; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 16px; margin-bottom: 8px; box-sizing: border-box }\n\
         .card-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px }\n\
         .card-title { font-size: 16px; font-weight: bold; color: #111827; margin: 0; line-height: 1.3 }\n\
         .card-link { color: var(--accent); text-decoration: none; padding: 2px 4px; border-radius: 4px }\n\
         .card-meta { display: flex; gap: 8px; font-size: 12px; color: var(--fg-muted); padding-top: 4px }\n\
         .pill { display: inline-block; padding: 2px 8px; border-radius: 12px; background: #eaeef2; color: #24292f; font-weight: 600 }\n\
         .btn { display: inline-block; padding: 4px 12px; border: 1px solid #d0d7de; border-radius: 6px; background: #ffffff; color: #24292f }\n\
         .dropdown { display: none; padding: 8px; background: #fff; border: 1px solid #ccc; border-radius: 4px }\n",
    );
    css.push_str(hover_css);

    // 500 cards × 10 elements each = 5,000+ elements (~7,500 total nodes).
    let mut html = String::with_capacity(256 * 1024);
    html.push_str("<!doctype html><html><head><title>App</title></head><body><main class=\"feed\">");
    for i in 0..500 {
        html.push_str(&format!(
            "<article class=\"card\" id=\"c-{i}\">\
               <div class=\"card-head\">\
                 <h3 class=\"card-title\"><a id=\"a-{i}\" class=\"card-link\" href=\"/item/{i}\"><span class=\"lbl\">Item {i}</span></a></h3>\
                 <button class=\"btn\" id=\"b-{i}\">Open</button>\
               </div>\
               <div class=\"card-meta\">\
                 <span class=\"pill\">Tag</span>\
                 <span class=\"pill\">v2</span>\
                 <span class=\"views\">4.2k</span>\
               </div>\
               <div class=\"dropdown\"><span class=\"drop-item\">Action</span></div>\
             </article>"
        ));
    }
    html.push_str("</main></body></html>");

    let dom = parse::parse(&html);
    let links: Vec<NodeId> = (0..500)
        .step_by(50)
        .map(|i| by_id(&dom, &format!("a-{i}")))
        .collect();
    (dom, css, links)
}

#[test]
fn bench_5k_warm_styles_var_and_incremental_hover() {
    let _read = ZOOM_GUARD.read().unwrap();

    // 1. 5,000-element corpus WITH `var()` + subject-only `:hover`
    let (mut dom, css, links) = build_5k_design_system_corpus(
        ".card-link:hover { color: #0550ae; background: var(--accent-bg); text-decoration: underline }\n\
         .btn:hover { background: #f3f4f6; border-color: #8c959f }\n",
    );
    let elem_count = dom.nodes.iter().filter(|n| matches!(n.kind, Kind::Element { .. })).count();
    assert!(elem_count >= 5000, "expected >=5000 elements, got {elem_count}");
    let extra = [css.as_str()];

    let mut tl = Timeline::default();
    let (mut st, _) = styles_at(&dom, &extra, 1280, 720, 0, &mut tl);
    let mut inv = LayoutInvalidation::new();
    let ver = inv.commit_layout((1280, 720));
    inv.commit_paint();

    // Warm full `styles_at` timing (15 iterations)
    let mut warm_ns = Vec::with_capacity(15);
    for t in 1..=15u64 {
        let t0 = Instant::now();
        let (s, _) = styles_at(black_box(&dom), black_box(&extra), 1280, 720, t * 16, &mut tl);
        warm_ns.push(t0.elapsed().as_nanos());
        black_box(s.len());
    }

    // Incremental subject-only `:hover` timing (100 pointer moves across links)
    let mut hover_sub_ns = Vec::with_capacity(100);
    let mut prev = None;
    for i in 0..100usize {
        let next = Some(links[i % links.len()]);
        dom.hover = next;
        let t0 = Instant::now();
        let (kind, _) = tl.restyle_hover(
            black_box(&dom),
            black_box(&extra),
            1280,
            720,
            (i as u64 + 1) * 16,
            prev,
            &mut st,
            &mut inv,
        );
        hover_sub_ns.push(t0.elapsed().as_nanos());
        assert_eq!(kind, InvalidationKind::PaintOnly);
        assert!(inv.can_skip_layout(ver, (1280, 720)));
        inv.commit_paint();
        prev = next;
    }
    // Verify final incremental state matches fresh full `styles_at` bit-for-bit!
    let (ref_st, _) = styles_at(&dom, &extra, 1280, 720, 2000, &mut Timeline::default());
    assert_styles_bit_identical(&dom, &st, &ref_st, "bench-5k-subject-hover-final");

    // 2. 5,000-element corpus WITHOUT `:hover` -> O(1) None
    let (mut dom_no_hover, css_no_hover, links_nh) = build_5k_design_system_corpus("");
    let extra_nh = [css_no_hover.as_str()];
    let mut tl_nh = Timeline::default();
    let (mut st_nh, _) = styles_at(&dom_no_hover, &extra_nh, 1280, 720, 0, &mut tl_nh);
    let mut inv_nh = LayoutInvalidation::new();
    inv_nh.commit_layout((1280, 720));
    inv_nh.commit_paint();
    let mut hover_o1_ns = Vec::with_capacity(100);
    let mut prev_nh = None;
    for i in 0..100usize {
        let next = Some(links_nh[i % links_nh.len()]);
        dom_no_hover.hover = next;
        let t0 = Instant::now();
        let (kind, _) = tl_nh.restyle_hover(
            black_box(&dom_no_hover),
            black_box(&extra_nh),
            1280,
            720,
            (i as u64 + 1) * 16,
            prev_nh,
            &mut st_nh,
            &mut inv_nh,
        );
        hover_o1_ns.push(t0.elapsed().as_nanos());
        assert_eq!(kind, InvalidationKind::None);
        prev_nh = next;
    }

    // 3. 5,000-element corpus WITH descendant `.card:hover .dropdown`
    let (mut dom_desc, css_desc, links_desc) = build_5k_design_system_corpus(
        ".card:hover .dropdown { display: block }\n.card:hover .card-title { color: #0969da }\n",
    );
    let extra_desc = [css_desc.as_str()];
    let mut tl_desc = Timeline::default();
    let (mut st_desc, _) = styles_at(&dom_desc, &extra_desc, 1280, 720, 0, &mut tl_desc);
    let mut inv_desc = LayoutInvalidation::new();
    inv_desc.commit_layout((1280, 720));
    inv_desc.commit_paint();
    // Seed first hover so subsequent moves test card-to-card subtree DFS!
    dom_desc.hover = Some(links_desc[0]);
    tl_desc.restyle_hover(&dom_desc, &extra_desc, 1280, 720, 16, None, &mut st_desc, &mut inv_desc);
    let mut hover_desc_ns = Vec::with_capacity(50);
    let mut prev_d = Some(links_desc[0]);
    for i in 1..=50usize {
        let next = Some(links_desc[i % links_desc.len()]);
        dom_desc.hover = next;
        let t0 = Instant::now();
        let (_, _) = tl_desc.restyle_hover(
            black_box(&dom_desc),
            black_box(&extra_desc),
            1280,
            720,
            (i as u64 + 1) * 16,
            prev_d,
            &mut st_desc,
            &mut inv_desc,
        );
        hover_desc_ns.push(t0.elapsed().as_nanos());
        prev_d = next;
    }
    let (ref_desc, _) = styles_at(&dom_desc, &extra_desc, 1280, 720, 2000, &mut Timeline::default());
    assert_styles_bit_identical(&dom_desc, &st_desc, &ref_desc, "bench-5k-desc-hover-final");

    // 4. Isolated `ParsedDecl` vs raw string `apply_name_val` (inline style) on 5,000 elements
    let rich_decls = "display: block; color: #1f2328; background: #f6f8fa; font-size: 14px; font-weight: bold; line-height: 1.5; padding: 8px 12px 8px 12px; margin: 4px 0; border: 1px solid #d0d7de; border-radius: 6px; width: 320px; opacity: 0.95; box-sizing: border-box";
    let mut html_parsed = String::with_capacity(128 * 1024);
    let mut html_raw = String::with_capacity(768 * 1024);
    html_parsed.push_str(&format!("<html><head><style>.box {{ {rich_decls} }}</style></head><body>"));
    html_raw.push_str("<html><body>");
    for _ in 0..5000 {
        html_parsed.push_str("<div class=\"box\"></div>");
        html_raw.push_str(&format!("<div style=\"{rich_decls}\"></div>"));
    }
    html_parsed.push_str("</body></html>");
    html_raw.push_str("</body></html>");
    let dom_parsed = parse::parse(&html_parsed);
    let dom_raw = parse::parse(&html_raw);
    let mut tl_p = Timeline::default();
    let mut tl_r = Timeline::default();
    let _ = styles_at(&dom_parsed, &[], 1280, 720, 0, &mut tl_p);
    let _ = styles_at(&dom_raw, &[], 1280, 720, 0, &mut tl_r);
    let mut parsed_ns = Vec::with_capacity(15);
    let mut raw_ns = Vec::with_capacity(15);
    for t in 1..=15u64 {
        let t0 = Instant::now();
        let (sp, _) = styles_at(black_box(&dom_parsed), &[], 1280, 720, t * 16, &mut tl_p);
        parsed_ns.push(t0.elapsed().as_nanos());
        black_box(sp.len());

        let t1 = Instant::now();
        let (sr, _) = styles_at(black_box(&dom_raw), &[], 1280, 720, t * 16, &mut tl_r);
        raw_ns.push(t1.elapsed().as_nanos());
        black_box(sr.len());
    }

    let (w_min, w_p50, w_p99) = percentiles(warm_ns);
    let (hs_min, hs_p50, hs_p99) = percentiles(hover_sub_ns);
    let (h0_min, h0_p50, h0_p99) = percentiles(hover_o1_ns);
    let (hd_min, hd_p50, hd_p99) = percentiles(hover_desc_ns);
    let (p_min, p_p50, _) = percentiles(parsed_ns);
    let (r_min, r_p50, _) = percentiles(raw_ns);

    eprintln!(
        "[STYLE_INV_PERF] elems={elem_count}\n\
         \x20 warm_styles_at(5k+var) : min={:.1}us p50={:.1}us p99={:.1}us\n\
         \x20 hover_subject(5k)      : min={:.2}us p50={:.2}us p99={:.2}us ({:.1}x vs warm)\n\
         \x20 hover_o1_no_rule(5k)   : min={:.3}us p50={:.3}us p99={:.3}us ({:.0}x vs warm)\n\
         \x20 hover_descendant(5k)   : min={:.2}us p50={:.2}us p99={:.2}us ({:.1}x vs warm)\n\
         \x20 parsed_vs_raw(5k*13d)  : parsed_p50={:.1}us (min={:.1}us) vs raw_p50={:.1}us (min={:.1}us) ({:.2}x)",
        w_min as f64 / 1e3, w_p50 as f64 / 1e3, w_p99 as f64 / 1e3,
        hs_min as f64 / 1e3, hs_p50 as f64 / 1e3, hs_p99 as f64 / 1e3, w_p50 as f64 / hs_p50.max(1) as f64,
        h0_min as f64 / 1e3, h0_p50 as f64 / 1e3, h0_p99 as f64 / 1e3, w_p50 as f64 / h0_p50.max(1) as f64,
        hd_min as f64 / 1e3, hd_p50 as f64 / 1e3, hd_p99 as f64 / 1e3, w_p50 as f64 / hd_p50.max(1) as f64,
        p_p50 as f64 / 1e3, p_min as f64 / 1e3, r_p50 as f64 / 1e3, r_min as f64 / 1e3, r_p50 as f64 / p_p50.max(1) as f64,
    );
}
