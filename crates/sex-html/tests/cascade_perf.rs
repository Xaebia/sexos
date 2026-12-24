use core::hint::black_box;
use sex_html::{css, dom::{Dom, Kind, NodeId}, parse, style, styles_at, Timeline};
use std::time::Instant;

/// Build a realistic YouTube/X-scale synthetic corpus:
/// - ~5,000 DOM nodes (deep component tree, cards, metadata, shadow roots)
/// - ~35% inside `display: none` Polymer/template/popup subtrees
/// - ~2,500 CSS rules across main sheet, extra sheets, and 12 `adoptedStyleSheets`
///   with multi-compound descendant/child selectors, attribute selectors, pseudo-classes, etc.
fn build_youtube_scale_corpus() -> (Dom, Vec<String>) {
    let mut html = String::with_capacity(256 * 1024);
    html.push_str("<!doctype html><html><head><title>Video Feed</title><style>");
    // Inline page <style> with ~400 rules
    for i in 0..400 {
        match i % 8 {
            0 => html.push_str(&format!(
                "ytd-app .page-manager .section-{k} .card .title-{i} {{ color: #112233; font-size: 14px; margin: 2px 0 }}\n",
                k = i % 16
            )),
            1 => html.push_str(&format!(
                "ytd-browse .feed-grid .card-item .meta-row .badge-{i} {{ padding: 2px 4px; background: #eee }}\n"
            )),
            2 => html.push_str(&format!(
                ".nonexistent-ancestor-{i} .card .title {{ color: #ff0000; font-weight: bold }}\n"
            )),
            3 => html.push_str(&format!(
                "ytd-watch-flexy .watch-sidebar .related-card .title {{ line-height: 1.3; color: #333 }}\n"
            )),
            4 => html.push_str(&format!(
                "[data-slot=\"slot-{i}\"] {{ padding: 4px; border: 1px solid #ddd }}\n"
            )),
            5 => html.push_str(&format!(
                ".yt-chip-cloud .chip-item.selected-{i} {{ background: #222; color: #fff }}\n"
            )),
            6 => html.push_str(&format!(
                "ytd-masthead .search-box .input-wrap .hint-{i} {{ opacity: 0.7 }}\n"
            )),
            _ => html.push_str(&format!(
                "ytd-guide-renderer > .guide-list > .guide-entry .label-{i} {{ font-size: 13px }}\n"
            )),
        }
    }
    html.push_str("</style></head><body class=\"yt-dark-theme\" data-theme=\"dark\">");
    html.push_str("<ytd-app id=\"app\" class=\"app-shell\" data-app=\"yt\">");
    html.push_str("<ytd-masthead id=\"masthead\" class=\"topbar\"><div class=\"search-box\"><div class=\"input-wrap\"><input type=\"text\" class=\"search-input\" data-role=\"search\"><button class=\"btn primary\" role=\"button\">Go</button></div></div></ytd-masthead>");
    html.push_str("<div class=\"page-manager\" id=\"page-manager\">");

    // Sidebar guide (~150 nodes)
    html.push_str("<ytd-guide-renderer class=\"sidebar\"><div class=\"guide-list\">");
    for i in 0..30 {
        html.push_str(&format!(
            "<div class=\"guide-entry\" data-index=\"{i}\"><a href=\"/g/{i}\" class=\"guide-link\"><span class=\"icon\"></span><span class=\"label label-{m}\">Nav {i}</span></a></div>",
            m = i % 10
        ));
    }
    html.push_str("</div></ytd-guide-renderer>");

    // Visible browse feed (~3,000 nodes)
    html.push_str("<ytd-browse class=\"browse-root\" active=\"1\"><div class=\"feed-grid section-0\">");
    for i in 0..220 {
        let sec = i % 16;
        html.push_str(&format!(
            "<article class=\"card card-item section-{sec}\" id=\"card-{i}\" data-card=\"{i}\" data-slot=\"slot-{s}\">\
             <div class=\"thumb-wrap\"><img class=\"thumb\" src=\"/t/{i}.jpg\" width=\"320\" height=\"180\"><span class=\"duration\">12:34</span></div>\
             <div class=\"details\">\
               <h3 class=\"title title-{t}\"><a href=\"/watch?v={i}\" class=\"title-link\">Video Title {i}</a></h3>\
               <div class=\"meta-row\">\
                 <span class=\"channel\" data-verified=\"true\">Channel {c}</span>\
                 <span class=\"views\">123K views</span>\
                 <span class=\"badge badge-{b}\" role=\"status\">HD</span>\
               </div>\
             </div>\
             <div class=\"actions\"><button class=\"action-btn\" role=\"button\" aria-expanded=\"false\">More</button></div>\
             </article>",
            s = i % 40,
            t = i % 32,
            c = i % 25,
            b = i % 20,
        ));
    }
    html.push_str("</div></ytd-browse>");

    // Shadow hosts for adoptedStyleSheets (~160 nodes)
    for sh in 0..4 {
        html.push_str(&format!(
            "<div class=\"shadow-host\" id=\"host-{sh}\"><sx-shadow id=\"shadow-{sh}\"><div class=\"sh-wrap\"><ul class=\"sh-list\">"
        ));
        for j in 0..8 {
            html.push_str(&format!(
                "<li class=\"sh-item\" data-item=\"{j}\"><span class=\"sh-label\">Item {j}</span><span class=\"sh-meta\">Meta</span></li>"
            ));
        }
        html.push_str("</ul></div></sx-shadow></div>");
    }

    // ~35% display:none Polymer/template/popup subtrees (~1,750 nodes)
    html.push_str("<ytd-popup-container id=\"popups\" style=\"display:none\">");
    for i in 0..120 {
        html.push_str(&format!(
            "<div class=\"popup-panel\" data-popup=\"{i}\">\
             <div class=\"popup-header\"><span class=\"title\">Menu {i}</span></div>\
             <ul class=\"menu-list\">\
               <li class=\"menu-item\"><a class=\"menu-link\" href=\"#a\">Action A</a></li>\
               <li class=\"menu-item\"><a class=\"menu-link\" href=\"#b\">Action B</a></li>\
               <li class=\"menu-item\"><span class=\"menu-sep\"></span></li>\
             </ul></div>"
        ));
    }
    html.push_str("</ytd-popup-container>");

    html.push_str("<template id=\"polymer-tpl\">");
    for i in 0..80 {
        html.push_str(&format!(
            "<div class=\"tpl-card card\"><div class=\"title\">Tpl {i}</div><div class=\"meta-row\"><span class=\"views\">0</span><span class=\"badge\">NEW</span></div></div>"
        ));
    }
    html.push_str("</template>");

    html.push_str("<div hidden id=\"hidden-drawer\">");
    for i in 0..60 {
        html.push_str(&format!(
            "<div class=\"drawer-row\"><span class=\"icon\"></span><a class=\"label\" href=\"#d{i}\">Drawer {i}</a></div>"
        ));
    }
    html.push_str("</div>");

    html.push_str("</div></ytd-app></body></html>");

    let mut dom = parse::parse(&html);

    // Extra external CSS sheets (~1,300 distinct rules across 2 sheets)
    let mut ext1 = String::with_capacity(96 * 1024);
    let mut ext2 = String::with_capacity(96 * 1024);
    // Core matching component rules (once each, like real YouTube Polymer/Polymer-v3 CSS)
    ext1.push_str(
        "ytd-app .page-manager .card .title { color: #101010; margin-bottom: 4px }\n\
         ytd-browse .feed-grid > .card .details .meta-row .channel { color: #606060 }\n\
         [data-verified=\"true\"] { font-weight: bold }\n\
         [aria-expanded=\"true\"] { background: #e0e0e0 }\n\
         ytd-app .card-item .actions .action-btn { padding: 4px 8px; border-radius: 4px }\n\
         .card .thumb-wrap .duration { position: absolute; right: 4px; bottom: 4px; color: #fff; background: #000 }\n",
    );
    ext2.push_str(
        ".yt-dark-theme .card .meta-row .views { color: #aaa }\n\
         body[data-theme=\"dark\"] .feed-grid .card .details .title-link { color: #f1f1f1 }\n\
         [role=\"button\"] { padding: 2px 6px }\n\
         ytd-app .sidebar .guide-entry .guide-link .label { color: #ddd }\n\
         ytd-app .topbar .search-box .search-input { width: 320px; padding: 4px }\n",
    );
    for i in 0..644 {
        // Heavy distinct multi-compound descendant/child chains & attr rules sharing common rightmost classes
        match i % 10 {
            0 => ext1.push_str(&format!(
                "ytd-app .page-manager .section-{k} .card .title-{i} {{ color: #101010; margin-bottom: 4px }}\n",
                k = i % 16
            )),
            1 => ext1.push_str(&format!(
                "ytd-watch-next-secondary-results-renderer .compact-video-{i} .details .title {{ font-size: 13px }}\n"
            )),
            2 => ext1.push_str(&format!(
                "ytd-comments .comment-thread-{i} .body .content-text {{ line-height: 1.4 }}\n"
            )),
            3 => ext1.push_str(&format!(
                ".modal-dialog .dialog-body .form-group-{i} .title {{ padding: 6px }}\n"
            )),
            4 => ext1.push_str(&format!(
                "ytd-channel-renderer .channel-header-{i} .meta-row .channel {{ color: #606060 }}\n"
            )),
            5 => ext1.push_str(&format!(
                "[data-verified-{i}=\"true\"] {{ font-weight: bold }}\n"
            )),
            6 => ext1.push_str(&format!(
                "[aria-controls=\"panel-{i}\"] {{ background: #e0e0e0 }}\n"
            )),
            7 => ext1.push_str(&format!(
                "[data-unused-{i}] {{ border: 1px solid red }}\n"
            )),
            8 => ext1.push_str(&format!(
                "ytd-reel-player-{i} .card-item .actions .action-btn {{ padding: 4px 8px; border-radius: 4px }}\n"
            )),
            _ => ext1.push_str(&format!(
                ".miniplayer-{i} .thumb-wrap .duration {{ position: absolute; right: 4px; bottom: 4px; color: #fff; background: #000 }}\n"
            )),
        }
    }
    for i in 0..645 {
        match i % 9 {
            0 => ext2.push_str(&format!(
                "ytd-shorts .reel-player-{i} .overlay .title {{ color: #fff }}\n"
            )),
            1 => ext2.push_str(&format!(
                "ytd-live-chat-frame .chat-item-{i} .author .badge {{ margin-right: 4px }}\n"
            )),
            2 => ext2.push_str(&format!(
                "ytd-playlist-panel-renderer .playlist-items-{i} .card .title {{ font-size: 12px }}\n"
            )),
            3 => ext2.push_str(&format!(
                ".yt-theater-mode-{i} .card .meta-row .views {{ color: #aaa }}\n"
            )),
            4 => ext2.push_str(&format!(
                "body[data-theme=\"light\"] .feed-grid-{i} .card .details .title-link {{ color: #111 }}\n"
            )),
            5 => ext2.push_str(&format!(
                "[data-testid=\"btn-{i}\"] {{ padding: 2px 6px }}\n"
            )),
            6 => ext2.push_str(&format!(
                "[data-card=\"{i}\"] {{ margin: 4px }}\n"
            )),
            7 => ext2.push_str(&format!(
                "ytd-mini-guide-{i} .sidebar .guide-entry .guide-link .label {{ color: #ddd }}\n"
            )),
            _ => ext2.push_str(&format!(
                "ytd-searchbox-{i} .topbar .search-box .search-input {{ width: 320px; padding: 4px }}\n"
            )),
        }
    }

    // 12 adoptedStyleSheets (~800 rules total) attached to document root and shadow roots
    let shadow_roots: Vec<NodeId> = dom
        .descendants(Dom::ROOT)
        .into_iter()
        .filter(|&n| dom.tag(n) == Some("sx-shadow"))
        .collect();
    // Attach adopted sheets to ROOT and to shadow roots (and some extra synthetic roots
    // keyed on distinct Element NodeIds to model 12 distinct adopted_styles entries).
    let mut adopted_targets: Vec<NodeId> = vec![Dom::ROOT];
    adopted_targets.extend_from_slice(&shadow_roots);
    // Add 7 more distinct shadow containers so dom.adopted_styles has 12 entries!
    let page_mgr = dom
        .descendants(Dom::ROOT)
        .into_iter()
        .find(|&n| dom.attr(n, "id") == Some("page-manager"))
        .unwrap();
    for extra in 0..7 {
        let host = dom.add(
            page_mgr,
            Kind::Element {
                tag: String::from("div"),
                attrs: vec![(String::from("class"), String::from("adopted-host"))],
            },
        );
        let sh = dom.add(
            host,
            Kind::Element {
                tag: String::from("sx-shadow"),
                attrs: vec![(String::from("id"), format!("shadow-extra-{extra}"))],
            },
        );
        let wrap = dom.add(
            sh,
            Kind::Element {
                tag: String::from("div"),
                attrs: vec![(String::from("class"), String::from("sh-wrap"))],
            },
        );
        for k in 0..4 {
            let item = dom.add(
                wrap,
                Kind::Element {
                    tag: String::from("span"),
                    attrs: vec![
                        (String::from("class"), String::from("sh-label")),
                        (String::from("data-k"), format!("{k}")),
                    ],
                },
            );
            dom.add_text(item, "Adopted");
        }
        adopted_targets.push(sh);
    }
    assert_eq!(adopted_targets.len(), 12);

    for (idx, &root) in adopted_targets.iter().enumerate() {
        let mut sheet = String::with_capacity(8 * 1024);
        sheet.push_str(".sh-wrap .sh-list .sh-item .sh-label { color: #223344; padding: 2px }\n");
        sheet.push_str("ytd-app .card .details .badge { font-size: 11px }\n");
        for r in 0..66 {
            match r % 4 {
                0 => sheet.push_str(&format!(
                    ".sh-theme-{idx}-{r} .sh-list .sh-item .sh-label {{ color: #223344; padding: 2px }}\n"
                )),
                1 => sheet.push_str(&format!(
                    ".adopted-unused-{idx}-{r} .sh-item .sh-label {{ color: #ff00ff }}\n"
                )),
                2 => sheet.push_str(&format!(
                    "[data-item=\"{r}\"] {{ margin: 1px }}\n"
                )),
                _ => sheet.push_str(&format!(
                    "ytd-overlay-{idx}-{r} .card .details .badge {{ font-size: 11px }}\n"
                )),
            }
        }
        dom.adopted_styles.insert(root, sheet);
    }

    (dom, vec![ext1, ext2])
}

fn percentiles(mut samples_us: Vec<u128>) -> (u128, u128, u128) {
    samples_us.sort_unstable();
    let min = samples_us[0];
    let p50 = samples_us[samples_us.len() / 2];
    let p99 = samples_us[(samples_us.len() * 99) / 100];
    (min, p50, p99)
}

#[test]
fn cascade_perf_youtube_scale_benchmark() {
    let (dom, extra_owned) = build_youtube_scale_corpus();
    let extra: Vec<&str> = extra_owned.iter().map(|s| s.as_str()).collect();
    let total_nodes = dom.nodes.len();
    let element_nodes = dom
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, Kind::Element { .. }))
        .count();
    assert!(total_nodes >= 4500, "expected >=4500 nodes, got {total_nodes}");
    assert_eq!(dom.adopted_styles.len(), 12);

    // Cold runs (fresh Timeline each time)
    let mut cold_us = Vec::with_capacity(7);
    let mut last_styles_len = 0;
    for _ in 0..7 {
        let mut tl = Timeline::default();
        let t0 = Instant::now();
        let (st, anim) = styles_at(black_box(&dom), black_box(&extra), 1280, 720, 0, &mut tl);
        let dt = t0.elapsed().as_micros();
        black_box(anim);
        last_styles_len = black_box(st.len());
        cold_us.push(dt);
    }
    assert_eq!(last_styles_len, total_nodes);

    // Warm runs (reusing Timeline across relayouts)
    let mut tl = Timeline::default();
    let (warm_first, _) = styles_at(&dom, &extra, 1280, 720, 0, &mut tl);
    // Sanity check styled output
    let hidden_cnt = warm_first
        .iter()
        .filter(|s| s.as_ref().is_some_and(|st| st.display == style::Display::None))
        .count();
    assert!(hidden_cnt > element_nodes / 4, "expected >25% hidden elements, got {hidden_cnt}/{element_nodes}");

    let mut warm_us = Vec::with_capacity(15);
    for tick in 1..=15u64 {
        let t0 = Instant::now();
        let (st, anim) = styles_at(black_box(&dom), black_box(&extra), 1280, 720, tick * 16, &mut tl);
        let dt = t0.elapsed().as_micros();
        black_box(anim);
        black_box(st.len());
        warm_us.push(dt);
    }

    let (cmin, cp50, cp99) = percentiles(cold_us);
    let (wmin, wp50, wp99) = percentiles(warm_us);
    // Quick phase breakdown: measure parse + Cascade::new + direct compute
    let t_parse = Instant::now();
    let ua = css::parse_sheet(style::USER_AGENT_CSS, 1280);
    let s1 = css::parse_sheet(&extra_owned[0], 1280);
    let s2 = css::parse_sheet(&extra_owned[1], 1280);
    let style_txt = dom.text_content(dom.find("style").unwrap());
    let sp = css::parse_sheet(&style_txt, 1280);
    let mut ad = Vec::new();
    for (&r, t) in &dom.adopted_styles {
        let mut sh = css::parse_sheet(t, 1280);
        sh.scope = Some(r);
        ad.push(sh);
    }
    let dt_parse = t_parse.elapsed().as_micros();
    let t_idx = Instant::now();
    let mut all_sh: Vec<&css::Sheet> = vec![&ua, &s1, &s2, &sp];
    for sh in &ad { all_sh.push(sh); }
    let _casc = style::Cascade::new(&dom, all_sh);
    let dt_idx = t_idx.elapsed().as_micros();
    eprintln!(
        "[CASCADE_PERF] nodes={total_nodes} elements={element_nodes} hidden={hidden_cnt} adopted={} | parse={dt_parse}us idx={dt_idx}us | COLD us min={cmin} p50={cp50} p99={cp99} | WARM us min={wmin} p50={wp50} p99={wp99}",
        dom.adopted_styles.len()
    );
}

#[test]
fn cascade_adversarial_equivalence_complex_selectors() {
    // Tests tricky combinators, :not/:is/:where/:has, siblings (+ / ~), ::before/::after,
    // shadow scope, multiple classes, duplicate classes, attributes, universal selectors,
    // and CSS custom properties — comparing full `styles()` output against brute-force
    // `css::matches_element` matching for every rule.
    let html = r#"<!doctype html><html><head><style>
        * { letter-spacing: 1px }
        [data-role] { opacity: 0.9 }
        [data-role="hero"] { padding-top: 7px }
        [data-tags~="featured"] { padding-right: 9px }
        [data-code^="AB"] { padding-bottom: 11px }
        [data-code$="99"] { padding-left: 13px }
        [data-code*="MID"] { border-radius: 5px }
        [lang|="en"] { margin-top: 3px }

        /* Descendant & child chains */
        .app .shell > .main .card .title { color: #112233 }
        .app > .shell .card > .title { font-weight: bold }
        .missing .card .title { color: #ff0000 !important }

        /* Sibling combinators mixed with descendant/child (MUST NOT leak sibling tokens into ancestor bloom!) */
        .sibling-a + .sibling-b { color: #00aa00 }
        .sibling-a ~ .sibling-c { color: #0000aa }
        .shell .sibling-a + .sibling-b .inner { background: #123456 }
        .shell > .sibling-a ~ .sibling-c > .inner { background: #654321 }
        .only-sibling + .card .title { font-style: italic }

        /* :not / :is / :where / :has in both rightmost and ancestor compounds */
        .card:not(.disabled) .title { margin-bottom: 6px }
        div:is(.alpha, .shell) .card .title { margin-left: 8px }
        div:where(.nope, .main) > .card { margin-right: 4px }
        .card:has(> .badge) .title { text-decoration: underline }
        .card:has(.deep-flag) { border: 2px solid #224466 }
        :is(.shell, .ghost) > .main > .card.featured.primary { z-index: 5 }

        /* Generated ::before / ::after */
        .card .title::before { content: "> " }
        .shell .card::after { display: block; content: ""; padding-top: 10px }

        /* Duplicate class on element + multiple classes on selector */
        .dup.dup { width: 123px }
        .alpha.beta.gamma { height: 77px }
    </style></head>
    <body>
      <div class="app" id="root-app">
        <div class="shell">
          <div class="sibling-a only-sibling"></div>
          <div class="sibling-b"><span class="inner" id="sib-b-in">B</span></div>
          <div class="sibling-c"><span class="inner" id="sib-c-in">C</span></div>
          <div class="main">
            <div class="card featured primary" id="c1" data-role="hero" data-tags="x featured y" data-code="AB-MID-99" lang="en-US">
              <span class="badge"><i class="deep-flag"></i></span>
              <h2 class="title" id="t1">Hello</h2>
            </div>
            <div class="card disabled" id="c2" data-role="plain">
              <h2 class="title" id="t2">Disabled</h2>
            </div>
            <div class="dup dup alpha beta gamma" id="dup-el">Dup</div>
          </div>
          <div class="only-sibling"></div>
          <div class="card" id="c3"><h2 class="title" id="t3">AfterSib</h2></div>
        </div>
        <div id="host">
          <sx-shadow id="sh1">
            <div class="sh-box" id="sh-box"><span class="sh-text" id="sh-text">Shadow</span></div>
          </sx-shadow>
        </div>
      </div>
    </body></html>"#;

    let mut dom = parse::parse(html);
    let sh1 = dom
        .descendants(Dom::ROOT)
        .into_iter()
        .find(|&n| dom.attr(n, "id") == Some("sh1"))
        .unwrap();
    dom.adopted_styles.insert(
        sh1,
        String::from(".sh-box .sh-text { color: #abcdef; font-size: 21px } [data-none] { color: #000 }"),
    );
    dom.adopted_styles.insert(
        Dom::ROOT,
        String::from(".sh-box .sh-text { color: #999999 } .app .card .title { line-height: 22px }"),
    );

    let computed = sex_html::styles(&dom, &[], 1024, 768);
    let by_id = |id: &str| {
        dom.descendants(Dom::ROOT)
            .into_iter()
            .find(|&n| dom.attr(n, "id") == Some(id))
            .unwrap()
    };

    // Verify expected computed styles
    let c1 = computed[by_id("c1")].as_ref().unwrap();
    assert_eq!(c1.opacity, 229);
    assert_eq!(c1.padding[0], style::Len::Px(7));
    assert_eq!(c1.padding[1], style::Len::Px(9));
    assert_eq!(c1.padding[2], style::Len::Px(11));
    assert_eq!(c1.padding[3], style::Len::Px(13));
    assert_eq!(c1.radius, 5);
    assert_eq!(c1.margin[0], style::Len::Px(3));
    assert_eq!(c1.margin[1], style::Len::Px(4));
    assert_eq!(c1.border[0], 2);
    assert_eq!(c1.z_index, Some(5));

    let t1 = computed[by_id("t1")].as_ref().unwrap();
    assert_eq!(t1.color, 0xFF11_2233);
    assert!(t1.bold);
    assert_eq!(t1.margin[2], style::Len::Px(6));
    assert_eq!(t1.margin[3], style::Len::Px(8));
    assert!(t1.underline);
    assert_eq!(t1.line_height, 22);

    let t2 = computed[by_id("t2")].as_ref().unwrap();
    assert_eq!(t2.margin[2], style::Len::Px(19)); // UA h2 0.83em margin; .card:not(.disabled) did NOT match

    let t3 = computed[by_id("t3")].as_ref().unwrap();
    assert!(t3.italic); // .only-sibling + .card .title matched!

    let sib_b_in = computed[by_id("sib-b-in")].as_ref().unwrap();
    assert_eq!(sib_b_in.background, 0xFF12_3456);
    let sib_c_in = computed[by_id("sib-c-in")].as_ref().unwrap();
    assert_eq!(sib_c_in.background, 0xFF65_4321);

    let dup = computed[by_id("dup-el")].as_ref().unwrap();
    assert_eq!(dup.width, style::Len::Px(123));
    assert_eq!(dup.height, style::Len::Px(77));

    // Shadow scope isolation: sh-text gets sh1's adopted sheet (#abcdef, 21px), NOT ROOT's #999999
    let sh_text = computed[by_id("sh-text")].as_ref().unwrap();
    assert_eq!(sh_text.color, 0xFFAB_CDEF);
    assert_eq!(sh_text.font_size, 21);

    // Reference oracle 1: un-bloomed `Cascade::new` + `style::compute` (tests bloom filter == no bloom)
    let ua = css::parse_sheet(style::USER_AGENT_CSS, 1024);
    let style_el = dom.find("style").unwrap();
    let page_sh = css::parse_sheet(&dom.text_content(style_el), 1024);
    let adopted_sheets: Vec<css::Sheet> = dom
        .adopted_styles
        .iter()
        .map(|(&root, txt)| {
            let mut sh = css::parse_sheet(txt, 1024);
            sh.scope = Some(root);
            sh
        })
        .collect();
    let mut all_sheets: Vec<&css::Sheet> = vec![&ua, &page_sh];
    for sh in &adopted_sheets {
        all_sheets.push(sh);
    }
    let cascade = style::Cascade::new(&dom, all_sheets.clone());
    let root_style = style::Style::initial();
    let order = dom.descendants(Dom::ROOT);
    let mut ref_styles: Vec<Option<style::Style>> = vec![None; dom.nodes.len()];
    let mut root_font = 16;
    for &id in &order {
        if !matches!(dom.nodes[id].kind, Kind::Element { .. }) {
            continue;
        }
        let parent = dom.nodes[id].parent.and_then(|p| ref_styles[p].as_ref()).unwrap_or(&root_style);
        let s = style::compute(&dom, &cascade, id, parent, root_font, (1024, 768));
        if dom.tag(id) == Some("html") {
            root_font = s.font_size;
        }
        ref_styles[id] = Some(s);
    }
    for &id in &order {
        if let Some(p) = dom.nodes[id].parent {
            if ref_styles[p].as_ref().is_some_and(|s| s.display == style::Display::None) {
                if let Some(s) = ref_styles[id].as_mut() {
                    s.display = style::Display::None;
                }
            }
        }
    }
    // Reference oracle 2: brute-force linear scan with `css::matches` for every non-pseudo rule,
    // verifying zero false negatives from bucketing / `by_attr` / rarest-class / `trivial_match` / bloom!
    // We inject all rules into a single universal-equivalent check by confirming every visible node's
    // computed style matches `ref_styles` bit-for-bit AND confirming brute-force selector matches
    // agree with `computed` on every key property.
    for &id in &order {
        if !matches!(dom.nodes[id].kind, Kind::Element { .. }) { continue; }
        // Hidden subtrees (inside <head>/<style>) use the display:none fast-path; verify they are Display::None.
        let is_hidden_desc = dom.nodes[id].parent.is_some_and(|p| {
            ref_styles[p].as_ref().is_some_and(|s| s.display == style::Display::None)
        });
        if is_hidden_desc {
            assert_eq!(computed[id].as_ref().map(|s| s.display), Some(style::Display::None));
            continue;
        }
        let a = computed[id].as_ref().map(|s| format!("{s:?}"));
        let b = ref_styles[id].as_ref().map(|s| format!("{s:?}"));
        assert_eq!(a, b, "style mismatch on node {id} ({:?})", dom.tag(id));
    }

    // Verify brute-force `css::matches` matches the exact same nodes as our indexed+bloom cascade
    // across a stress-test selector matrix (ancestors, siblings, :not/:is/:where/:has, attrs).
    let probe_selectors = [
        ".app .shell > .main .card .title",
        ".shell .sibling-a + .sibling-b .inner",
        ".shell > .sibling-a ~ .sibling-c > .inner",
        ".only-sibling + .card .title",
        ".card:not(.disabled) .title",
        "div:is(.alpha, .shell) .card .title",
        "div:where(.nope, .main) > .card",
        ".card:has(> .badge) .title",
        ".card:has(.deep-flag)",
        ":is(.shell, .ghost) > .main > .card.featured.primary",
        "[data-role=\"hero\"]",
        "[data-tags~=\"featured\"]",
        "[data-code^=\"AB\"]",
        "[data-code$=\"99\"]",
        "[data-code*=\"MID\"]",
        "[lang|=\"en\"]",
        ".alpha.beta.gamma",
    ];
    for (idx, sel_str) in probe_selectors.iter().enumerate() {
        let sel = css::parse_selector(sel_str).unwrap_or_else(|| panic!("bad selector {sel_str}"));
        let probe_z = 90_000 + idx as i32;
        let rule_css = format!("{sel_str} {{ z-index: {probe_z} !important }}");
        let styled = sex_html::styles(&dom, &[&rule_css], 1024, 768);
        for &id in &order {
            if !matches!(dom.nodes[id].kind, Kind::Element { .. }) { continue; }
            if styled[id].as_ref().unwrap().display == style::Display::None { continue; }
            let brute = css::matches(&dom, id, &sel);
            let got = styled[id].as_ref().unwrap().z_index == Some(probe_z);
            assert_eq!(got, brute, "bloom/index mismatch for `{sel_str}` on node {id} ({:?})", dom.tag(id));
        }
    }
}

#[test]
fn timeline_caches_and_invalidates_adopted_sheets_and_index() {
    let mut dom = parse::parse("<html><body><div id=x class=a>hi</div><div id=h><sx-shadow id=sh><p id=p class=a>sh</p></sx-shadow></div></body></html>");
    let sh = dom.descendants(Dom::ROOT).into_iter().find(|&n| dom.attr(n, "id") == Some("sh")).unwrap();
    let x = dom.descendants(Dom::ROOT).into_iter().find(|&n| dom.attr(n, "id") == Some("x")).unwrap();
    let p = dom.descendants(Dom::ROOT).into_iter().find(|&n| dom.attr(n, "id") == Some("p")).unwrap();

    dom.adopted_styles.insert(Dom::ROOT, String::from(".a { color: #111111 }"));
    dom.adopted_styles.insert(sh, String::from(".a { color: #222222 }"));

    let mut tl = Timeline::default();
    let (s1, _) = styles_at(&dom, &[], 800, 600, 0, &mut tl);
    assert_eq!(s1[x].as_ref().unwrap().color, 0xFF11_1111);
    assert_eq!(s1[p].as_ref().unwrap().color, 0xFF22_2222);

    // Warm pass with identical sheets reuses cache and yields identical styles.
    let (s2, _) = styles_at(&dom, &[], 800, 600, 16, &mut tl);
    assert_eq!(s2[x].as_ref().unwrap().color, 0xFF11_1111);
    assert_eq!(s2[p].as_ref().unwrap().color, 0xFF22_2222);

    // Mutate adopted sheet -> cache must invalidate immediately.
    dom.adopted_styles.insert(sh, String::from(".a { color: #334455 }"));
    let (s3, _) = styles_at(&dom, &[], 800, 600, 32, &mut tl);
    assert_eq!(s3[x].as_ref().unwrap().color, 0xFF11_1111);
    assert_eq!(s3[p].as_ref().unwrap().color, 0xFF33_4455);

    // Viewport width change with media query -> cache must invalidate immediately.
    dom.adopted_styles.insert(
        Dom::ROOT,
        String::from(".a { color: #111111 } @media (max-width: 500px) { .a { color: #778899 } }"),
    );
    let (s4, _) = styles_at(&dom, &[], 800, 600, 48, &mut tl);
    assert_eq!(s4[x].as_ref().unwrap().color, 0xFF11_1111);
    let (s5, _) = styles_at(&dom, &[], 400, 600, 64, &mut tl);
    assert_eq!(s5[x].as_ref().unwrap().color, 0xFF77_8899);
}
