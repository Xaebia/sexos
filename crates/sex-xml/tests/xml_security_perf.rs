// SPDX-License-Identifier: GPL-3.0-only
//! Security, DoS-cap, and linear-time scaling regression tests for `sex-xml`.

use sex_xml::{parse, parse_with_limits, Child, Limits, MAX_ATTRS, MAX_DEPTH, MAX_NODES};
use std::hint::black_box;
use std::time::Instant;

fn count_nodes(node: &sex_xml::Node) -> usize {
    let mut total = 0usize;
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        for c in &n.children {
            if let Child::Element(e) = c {
                total += 1;
                stack.push(e);
            }
        }
    }
    total
}

#[test]
fn billion_laughs_and_numeric_entities_do_not_amplify_or_panic() {
    let payload = r#"<?xml version="1.0"?>
<!DOCTYPE lolz [
  <!ENTITY lol "lol">
  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
  <!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">
  <!ENTITY lol4 "&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;">
  <!ENTITY lol9 "&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;">
]>
<lolz>&lol9;&#0;&#x0;&#xD800;&#xFFFFFFFFFFFFFFFFFFFFFFFF;&#999999999;</lolz>"#;
    let root = parse(payload);
    let lolz = root.child("lolz").expect("lolz root");
    let text = lolz.text();
    assert!(text.contains("&lol9;"), "custom entity must stay literal: {text:?}");
    assert!(!text.contains('\0'), "null entity must be replaced");
    assert!(text.contains('\u{FFFD}'), "invalid numeric entity must become U+FFFD");
    assert!(text.len() < payload.len(), "zero amplification expected");
}

#[test]
fn doctype_stray_brackets_and_unterminated_constructs_terminate() {
    let doc = parse("<!DOCTYPE a ] [ <!ENTITY x 'y'> ]><ok>1</ok>");
    assert_eq!(doc.child("ok").map(|n| n.text()).as_deref(), Some("1"));

    for bad in [
        "<!-->",
        "<!--->",
        "<!-- unclosed",
        "<?>",
        "<?unclosed",
        "<![CDATA[",
        "<![CDATA[]]>",
        "<![CDATA[]]]>",
        "<!DOCTYPE x [",
        "<!DOCTYPE x [[[[[[[[[[[[[[[[[[[",
        "</",
        "<",
        "<a b=",
        "<a b='",
        "<a =\"\"\"é",
    ] {
        let _ = parse(bad);
    }

    // Comment/PI opening delimiters must not match themselves as closing delimiters.
    let c = parse("<!-->hidden--><ok>yes</ok>");
    assert_eq!(c.child("ok").map(|n| n.text()).as_deref(), Some("yes"));
    assert!(!c.text().contains("hidden"));
    let pi = parse("<?>hidden?><ok>yes</ok>");
    assert_eq!(pi.child("ok").map(|n| n.text()).as_deref(), Some("yes"));
    assert!(!pi.text().contains("hidden"));
}

#[test]
fn script_raw_end_tag_requires_delimiter() {
    let doc = parse("<script>const x = '</scripting>';</script><p>after</p>");
    let s = doc.child("script").expect("script");
    assert!(s.text().contains("</scripting>"));
    assert_eq!(doc.child("p").map(|n| n.text()).as_deref(), Some("after"));
}

#[test]
fn case_insensitive_flattened_close_and_overflow_balance() {
    let n = MAX_DEPTH * 2;
    let mut doc = String::new();
    for i in 0..n {
        doc.push_str(if i % 2 == 0 { "<TaG>" } else { "<tAg>" });
    }
    doc.push_str(&"</TAG>".repeat(MAX_DEPTH));
    doc.push_str("mid");
    doc.push_str(&"</tag>".repeat(n - MAX_DEPTH));
    doc.push_str("after");

    let root = parse(&doc);
    assert_eq!(root.children.iter().filter(|c| matches!(c, Child::Element(_))).count(), 1);
    assert!(matches!(root.children.last(), Some(Child::Text(t)) if t == "after"));
    assert!(root.text().contains("mid"));

    // Verify overflow tracking with small max_flattened keeps nesting balanced in O(1) space.
    let lim = Limits { max_depth: 4, max_flattened: 8, ..Limits::DEFAULT };
    let deep = format!("{}{}{}{}", "<x>".repeat(50), "mid", "</x>".repeat(50), "after");
    let root = parse_with_limits(&deep, lim);
    assert_eq!(root.children.iter().filter(|c| matches!(c, Child::Element(_))).count(), 1);
    assert!(matches!(root.children.last(), Some(Child::Text(t)) if t == "after"));
    assert!(root.text().contains("mid"));
}

#[test]
fn attr_node_and_byte_caps_are_enforced() {
    let mut many_attrs = String::from("<a");
    for i in 0..(MAX_ATTRS + 500) {
        many_attrs.push_str(&format!(" k{i}='v{i}'"));
    }
    many_attrs.push_str(">ok</a>");
    let root = parse(&many_attrs);
    let a = root.child("a").expect("a");
    assert_eq!(a.attrs.len(), MAX_ATTRS);
    assert_eq!(a.text(), "ok");

    let many_nodes = "<i/>".repeat(MAX_NODES + 5_000) + "<tail>done</tail>";
    let root = parse(&many_nodes);
    assert_eq!(count_nodes(&root), MAX_NODES);

    // Byte cap truncates on a UTF-8 char boundary without panicking.
    let utf8_doc = "<p>éééééé</p>";
    let lim = Limits { max_bytes: 5, ..Limits::DEFAULT };
    let _ = parse_with_limits(utf8_doc, lim);
}

#[test]
fn truncated_raw_tag_attrs_and_max_bytes_sweep_do_not_panic() {
    for bad in [
        "<script =",
        "<style =",
        "<script =\"\"",
        "<SCRIPT =''",
        "<style ='x",
    ] {
        let _ = parse(bad);
    }

    let sample = "<script =\"foo\">alert(1)</script><style ='bar'>body{}</style>";
    for max_bytes in 0..=sample.len() {
        let lim = Limits { max_bytes, ..Limits::DEFAULT };
        let _ = parse_with_limits(sample, lim);
    }
}

#[test]
fn closing_kept_ancestor_clears_stale_flattened_tags() {
    let lim = Limits { max_depth: 2, ..Limits::DEFAULT };
    let doc = "<r><a><b><stale></b></a></r><after>ok</after>";
    let root = parse_with_limits(doc, lim);
    assert_eq!(root.child("after").map(|n| n.text()).as_deref(), Some("ok"));
    // Verify a subsequent </stale> does not get swallowed by stale state from inside <r>.
    let doc2 = "<r><a><b><stale></r><outer><inner></stale><done>yes</done></inner></outer>";
    let root2 = parse_with_limits(doc2, lim);
    assert!(root2.find("done").is_some());
}

#[test]
fn deep_flattened_stray_close_is_linear_not_quadratic() {
    let small_n = 10_000usize;
    let large_n = 40_000usize;
    let small = format!("{}{}", "<a>".repeat(small_n), "</z>".repeat(small_n));
    let large = format!("{}{}", "<a>".repeat(large_n), "</z>".repeat(large_n));

    // Warm up to stabilize allocator/caches before taking the minimum across 5 runs.
    black_box(parse(black_box(&small)));
    black_box(parse(black_box(&large)));

    let min_ms = |input: &str| -> f64 {
        (0..5)
            .map(|_| {
                let t0 = Instant::now();
                black_box(parse(black_box(input)));
                t0.elapsed().as_secs_f64() * 1000.0
            })
            .fold(f64::INFINITY, f64::min)
    };

    let small_ms = min_ms(&small);
    let large_ms = min_ms(&large);

    // 4x input must NOT scale by 16x (O(N^2)); take min-of-5 after warmup to resist jitter.
    #[cfg(not(debug_assertions))]
    {
        let ratio = large_ms / small_ms.max(0.1);
        assert!(
            ratio < 8.0,
            "expected linear scaling (4x input), got small={small_ms:.2}ms large={large_ms:.2}ms ratio={ratio:.2}x (limit 8.0x)"
        );
        // Old O(N^2) cliff took ~3.5s at 20k (~14s at 40k); new TagStack finishes in ~3.5ms.
        assert!(
            large_ms < 250.0,
            "expected deep_40k_stray_close < 250ms in release, got {large_ms:.2}ms"
        );
    }
    #[cfg(debug_assertions)]
    {
        // Under heavy CPU contention debug ratios jitter between P/E cores, so guard against
        // the O(N^2) blowup (>30s in debug) with a generous wall-clock ceiling instead.
        let _ = small_ms;
        assert!(
            large_ms < 2_500.0,
            "expected deep_40k_stray_close < 2500ms in debug, got {large_ms:.2}ms"
        );
    }
}

#[test]
fn doctype_quotes_and_comments_do_not_break_out() {
    let doc = parse("<!DOCTYPE x [ <!ENTITY a \"]>leak\"> <!ENTITY b \"[\"> <!-- ]> --> ]><ok>1</ok>");
    assert_eq!(doc.child("ok").map(|n| n.text()).as_deref(), Some("1"));
    assert!(!doc.text().contains("leak"), "quoted ]> broke out of DOCTYPE: {:?}", doc.text());

    // Processing instruction containing `]>` must not terminate DOCTYPE early.
    let doc_pi = parse("<!DOCTYPE x [ <?pi ]>leak?> ]><ok>2</ok>");
    assert_eq!(doc_pi.child("ok").map(|n| n.text()).as_deref(), Some("2"));
    assert!(!doc_pi.text().contains("leak"), "PI ]> broke out of DOCTYPE: {:?}", doc_pi.text());

    // Processing instruction containing an unquoted apostrophe must not swallow the document.
    let doc_apos = parse("<!DOCTYPE x [ <?pi don't ?> ]><ok>3</ok>");
    assert_eq!(doc_apos.child("ok").map(|n| n.text()).as_deref(), Some("3"));
}

#[test]
fn empty_close_tag_does_not_desync_flattened_overflow() {
    let lim = Limits { max_depth: 1, max_flattened: 1, ..Limits::DEFAULT };
    // 1 kept <a>, 1 tracked <b>, 2 overflow <c><d>. Bogus </> tags must NOT decrement overflow.
    let doc = "<a><b><c><d></></></d></c></b><inside>yes</inside></a>";
    let root = parse_with_limits(doc, lim);
    let a = root.child("a").expect("a");
    assert!(a.text().contains("yes"), "bogus </> closed <a> early: {root:?}");
}

#[test]
fn deep_tree_walk_and_drop_are_iterative() {
    // Run on a constrained 2 MiB stack so recursive Clone/PartialEq/Debug/Drop/text/find/blocks_of overflow immediately.
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let depth = 15_000;
            let deep = format!("{}{}{}", "<a>".repeat(depth), "<p>leaf</p>", "</a>".repeat(depth));
            let lim = Limits { max_depth: depth + 16, max_nodes: depth + 16, ..Limits::DEFAULT };
            let root = parse_with_limits(&deep, lim);
            assert_eq!(root.text(), "leaf");
            assert_eq!(root.find("p").map(|n| n.text()).as_deref(), Some("leaf"));
            let mut found = Vec::new();
            root.find_all("p", &mut found);
            assert_eq!(found.len(), 1);
            let blocks = sex_xml::html::blocks_of(&root);
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0].text, "leaf");
            let cloned = root.clone();
            assert_eq!(root, cloned);
            let dbg = format!("{root:?}");
            assert!(dbg.contains("leaf"));
            assert!(dbg.starts_with("Node { name: \"\", attrs: [], children: [Element(Node { name: \"a\""));
            drop(cloned);
            drop(root);
        })
        .expect("spawn");
    handle.join().expect("deep tree walk/clone/eq/debug/drop must not stack overflow");
}

#[test]
fn text_of_utf16_odd_byte_and_body_encoding_guard() {
    // Odd trailing byte in UTF-16LE/BE becomes U+FFFD rather than being silently dropped.
    assert_eq!(sex_xml::text_of(&[0xFF, 0xFE, b'a', 0, 0x41]), "a\u{FFFD}");
    assert_eq!(sex_xml::text_of(&[0xFE, 0xFF, 0, b'a', 0x41]), "a\u{FFFD}");
    // Body text mentioning encoding="windows-1251" before `?>` must not hijack UTF-8 decoding.
    let body = "<doc encoding=\"windows-1251\">café ?></doc>".as_bytes();
    assert_eq!(sex_xml::text_of(body), "<doc encoding=\"windows-1251\">café ?></doc>");
    // `<?xml-stylesheet ...` is not an XML declaration.
    let pi = "<?xml-stylesheet href=\"a.xsl\" encoding=\"windows-1251\"?><doc>café</doc>".as_bytes();
    assert_eq!(sex_xml::text_of(pi), "<?xml-stylesheet href=\"a.xsl\" encoding=\"windows-1251\"?><doc>café</doc>");
    // `myencoding=` must not match `encoding=`.
    let custom = "<?xml version=\"1.0\" myencoding=\"windows-1251\"?><doc>café</doc>".as_bytes();
    assert_eq!(sex_xml::text_of(custom), "<?xml version=\"1.0\" myencoding=\"windows-1251\"?><doc>café</doc>");
}
