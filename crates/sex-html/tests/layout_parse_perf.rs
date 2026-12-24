use core::hint::black_box;
use sex_html::css;
use sex_html::dom::Dom;
use sex_html::layout::{layout_in, CachingHost, FontKey, Host};
use sex_html::{parse, styles};
use std::time::Instant;

struct BenchHost;

impl Host for BenchHost {
    fn text_width(&self, text: &str, font: FontKey) -> i32 {
        // Simulate realistic glyph measurement cost (walking chars + kerning-like math).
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

/// Builds a realistic ~5,000-node YouTube/X-style feed document with nested flex rows,
/// cards, metadata badges, links, IDs, multi-class elements, and rich text.
fn build_corpus(card_count: usize) -> String {
    let mut html = String::with_capacity(card_count * 900);
    html.push_str(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Hyperion   Feed  —  Trending   Videos &amp; Posts</title>
<style>
  body { margin: 0; font-size: 14px; background: #0f0f0f; color: #f1f1f1; }
  .topbar { display: flex; gap: 12px; padding: 10px 16px; background: #181818; border-bottom: 1px solid #303030; }
  .brand { font-size: 18px; font-weight: bold; color: #ffffff; }
  .nav-link { color: #aaaaaa; padding: 4px 8px; }
  .shell { display: flex; gap: 16px; padding: 16px; }
  .sidebar { width: 200px; background: #141414; padding: 8px; }
  .sidebar-item { display: block; padding: 6px 8px; color: #dddddd; }
  .feed { flex-grow: 1; display: flex; flex-wrap: wrap; gap: 16px; }
  .card { width: 300px; background: #1c1c1c; border: 1px solid #2a2a2a; border-radius: 8px; padding: 8px; }
  .card.featured { border-color: #ff4444; }
  .thumb-wrap { margin-bottom: 8px; }
  .meta { display: flex; gap: 8px; }
  .title { font-size: 15px; font-weight: bold; color: #ffffff; margin-bottom: 4px; }
  .channel { font-size: 12px; color: #aaaaaa; }
  .stats { font-size: 12px; color: #888888; margin-top: 2px; }
  .tags { display: flex; gap: 6px; margin-top: 6px; }
  .badge { font-size: 11px; padding: 2px 6px; background: #2d2d2d; border-radius: 4px; color: #cccccc; }
</style>
</head>
<body>
<header id="masthead" class="topbar sticky-nav">
  <div id="logo" class="brand"><a href="/">HyperionStream</a></div>
  <nav id="primary-nav" class="nav-row">
    <a class="nav-link active" href="/home">Home</a>
    <a class="nav-link" href="/trending">Trending</a>
    <a class="nav-link" href="/subscriptions">Subscriptions</a>
    <a class="nav-link" href="/library">Library</a>
    <a class="nav-link" href="/history">History</a>
  </nav>
</header>
<main id="app-shell" class="shell">
  <aside id="guide" class="sidebar">
    <a class="sidebar-item active" href="/feed/home">For You</a>
    <a class="sidebar-item" href="/feed/following">Following</a>
    <a class="sidebar-item" href="/feed/live">Live Now</a>
    <a class="sidebar-item" href="/feed/rust">Systems &amp; Rust</a>
    <a class="sidebar-item" href="/feed/browsers">Browser Engines</a>
    <a class="sidebar-item" href="/feed/graphics">GPU &amp; Shaders</a>
  </aside>
  <section id="feed-grid" class="feed">
"#,
    );

    let adjectives = [
        "Blazing", "Zero-Copy", "Lock-Free", "Deterministic", "Native", "Vectorized",
        "Minimal", "Clean-Room", "High-Throughput", "Ultra-Low-Latency",
    ];
    let topics = [
        "HTML Tokenizer", "CSS Cascade", "Flexbox Engine", "Text Layout",
        "DOM Query Index", "GPU Compositor", "Kernel Scheduler", "Font Rasterizer",
    ];
    let channels = [
        "SystemsCraft", "KernelLab", "BrowserForge", "SiliconNotes", "BareMetalDev",
        "RenderPipeline", "RustFoundry", "PacketStream",
    ];

    for i in 0..card_count {
        let adj = adjectives[i % adjectives.len()];
        let topic = topics[(i / 3) % topics.len()];
        let chan = channels[i % channels.len()];
        let featured = if i % 11 == 0 { " featured" } else { "" };
        let live = if i % 17 == 0 { " live-badge" } else { "" };
        let views = 12 + (i * 37) % 980;
        let mins = 4 + (i * 7) % 52;
        html.push_str(&format!(
            r#"<article id="card-{i}" class="card item{featured}" data-idx="{i}" data-channel="{chan}">
  <div class="thumb-wrap"><a class="thumb-link" href="/watch?v=vid{i}"><img src="https://cdn.example/t/{i}.jpg" alt="Thumbnail {i}" width="284" height="160"></a></div>
  <div class="meta">
    <div class="details">
      <h3 class="title"><a class="title-link" href="/watch?v=vid{i}">{adj} {topic} Deep Dive #{i}: Architecture &amp; Benchmarks</a></h3>
      <div class="channel"><span class="author-name">{chan}</span> · <span class="duration">{mins}:24</span></div>
      <div class="stats"><span class="views">{views}K views</span> · <span class="age">3 hours ago</span></div>
      <div class="tags"><span class="badge{live}">rust</span><span class="badge">perf</span><span class="badge">web-engine</span></div>
    </div>
  </div>
</article>
"#,
        ));
    }

    html.push_str("</section></main></body></html>");
    html
}

fn stats_us(mut samples: Vec<u128>) -> (f64, f64, f64) {
    samples.sort_unstable();
    let n = samples.len();
    let min = samples[0] as f64 / 1000.0;
    let p50 = samples[n / 2] as f64 / 1000.0;
    let p99 = samples[(n * 99) / 100] as f64 / 1000.0;
    (min, p50, p99)
}

#[test]
fn perf_parse_layout_query_5k_nodes() {
    // 180 cards * ~28 nodes/card ≈ 5,050+ DOM nodes.
    let html = build_corpus(180);
    let dom = parse::parse(&html);
    assert!(
        dom.nodes.len() >= 4800,
        "expected ~5000 nodes, got {}",
        dom.nodes.len()
    );

    // 1. HTML Parse benchmark
    for _ in 0..5 {
        black_box(parse::parse(black_box(&html)));
    }
    let mut parse_ns = Vec::with_capacity(50);
    for _ in 0..50 {
        let t0 = Instant::now();
        let d = parse::parse(black_box(&html));
        parse_ns.push(t0.elapsed().as_nanos());
        black_box(d.nodes.len());
    }
    let (p_min, p_p50, p_p99) = stats_us(parse_ns);

    // 2. Layout benchmark (1280x800)
    let st = styles(&dom, &[], 1280, 800);
    let host = BenchHost;
    for _ in 0..5 {
        black_box(layout_in(black_box(&dom), black_box(&st), 1280, 800, &host));
    }
    let mut layout_ns = Vec::with_capacity(50);
    let mut item_count = 0;
    let mut page_h = 0;
    for _ in 0..50 {
        let t0 = Instant::now();
        let page = layout_in(black_box(&dom), black_box(&st), 1280, 800, &host);
        layout_ns.push(t0.elapsed().as_nanos());
        item_count = page.items.len();
        page_h = page.height;
        black_box(page.items.len());
    }
    assert!(
        item_count > 500 && page_h > 400,
        "unexpected item_count={item_count} page_h={page_h}"
    );
    let (l_min, l_p50, l_p99) = stats_us(layout_ns);

    // 3. Query benchmark: 2,000 querySelector / querySelectorAll calls
    let query_specs: Vec<(Vec<css::Selector>, bool)> = vec![
        (css::parse_selector_list("#card-0"), false),
        (css::parse_selector_list("#card-89"), false),
        (css::parse_selector_list("#card-179"), false),
        (css::parse_selector_list("#masthead"), false),
        (css::parse_selector_list("#nonexistent-id"), false),
        (css::parse_selector_list(".featured"), false),
        (css::parse_selector_list(".featured"), true),
        (css::parse_selector_list(".live-badge"), false),
        (css::parse_selector_list(".live-badge"), true),
        (css::parse_selector_list(".card"), false),
        (css::parse_selector_list(".card"), true),
        (css::parse_selector_list(".badge"), false),
        (css::parse_selector_list(".badge"), true),
        (css::parse_selector_list("article"), false),
        (css::parse_selector_list("article"), true),
        (css::parse_selector_list("span"), false),
        (css::parse_selector_list("a"), true),
        (css::parse_selector_list(".card .title-link"), false),
        (css::parse_selector_list(".card.featured > .meta .author-name"), true),
        (css::parse_selector_list("article.featured, .live-badge"), true),
    ];

    // Verify correctness of every query against naive descendant scan.
    let feed_root = dom.by_id(Dom::ROOT, "feed-grid").unwrap();
    for &(ref sels, all) in &query_specs {
        for &root in &[Dom::ROOT, feed_root] {
            let expected: Vec<_> = dom
                .descendants(root)
                .into_iter()
                .skip(1)
                .filter(|&n| sels.iter().any(|s| css::matches(&dom, n, s)))
                .collect();
            let got = dom.query(root, sels, all);
            if all {
                assert_eq!(got, expected);
            } else {
                assert_eq!(got, expected.into_iter().take(1).collect::<Vec<_>>());
            }
        }
    }

    // Warm up query cache
    for (sels, all) in &query_specs {
        black_box(dom.query(Dom::ROOT, sels, *all));
    }

    // Measure 2,000 queries per batch across 25 batches
    let mut query_ns = Vec::with_capacity(25);
    for _ in 0..25 {
        let t0 = Instant::now();
        let mut total = 0usize;
        for step in 0..2000 {
            let (ref sels, all) = query_specs[step % query_specs.len()];
            let root = if step % 5 == 0 { feed_root } else { Dom::ROOT };
            let res = dom.query(black_box(root), black_box(sels), black_box(all));
            total += res.len();
        }
        query_ns.push(t0.elapsed().as_nanos());
        black_box(total);
    }
    let (q_min, q_p50, q_p99) = stats_us(query_ns);

    // 4. CachingHost throughput with > 512 unique tokens (tests 2048-slot table benefit)
    let tokens: Vec<String> = (0..1024).map(|i| format!("token_{i}_word")).collect();
    let f_reg = FontKey { size: 14, bold: false, italic: false, mono: false, face: 0 };
    let f_bold = FontKey { size: 15, bold: true, italic: false, mono: false, face: 0 };
    for _ in 0..5 {
        let ch = CachingHost::new(&host);
        for tok in &tokens {
            black_box(ch.text_width(tok, f_reg));
        }
    }
    let mut cache_ns = Vec::with_capacity(50);
    for _ in 0..50 {
        let ch = CachingHost::new(&host);
        let t0 = Instant::now();
        let mut sum = 0i64;
        for pass in 0..4 {
            let f = if pass % 2 == 0 { f_reg } else { f_bold };
            for tok in &tokens {
                sum += ch.text_width(black_box(tok), black_box(f)) as i64;
            }
        }
        cache_ns.push(t0.elapsed().as_nanos());
        black_box(sum);
    }
    let (c_min, c_p50, c_p99) = stats_us(cache_ns);

    eprintln!(
        "[S2-LAYOUT PERF] nodes={} items={} height={}",
        dom.nodes.len(),
        item_count,
        page_h
    );
    eprintln!(
        "  parse(5k)      : min={p_min:.1}us  p50={p_p50:.1}us  p99={p_p99:.1}us"
    );
    eprintln!(
        "  layout_in(5k)  : min={l_min:.1}us  p50={l_p50:.1}us  p99={l_p99:.1}us"
    );
    eprintln!(
        "  query(2000x)   : min={q_min:.1}us  p50={q_p50:.1}us  p99={q_p99:.1}us"
    );
    eprintln!(
        "  cache(4096tok) : min={c_min:.1}us  p50={c_p50:.1}us  p99={c_p99:.1}us"
    );
}

#[test]
fn caching_host_2048_slots_and_utf8_exactness() {
    use core::cell::Cell;

    struct CountHost(Cell<usize>);
    impl Host for CountHost {
        fn text_width(&self, text: &str, font: FontKey) -> i32 {
            self.0.set(self.0.get() + 1);
            text.chars().count() as i32 * font.size
        }
        fn metrics(&self, font: FontKey) -> (i32, i32) {
            (font.size, 0)
        }
    }

    let inner = CountHost(Cell::new(0));
    let cache = CachingHost::new(&inner);
    let f = FontKey { size: 16, bold: false, italic: false, mono: false, face: 0 };

    // 700 distinct tokens exceeds the old 512-slot table; with 2048 slots the vast majority
    // remain resident on the second pass.
    let words: Vec<String> = (0..700).map(|i| format!("word_{i}_é")).collect();
    for w in &words {
        assert_eq!(cache.text_width(w, f), w.chars().count() as i32 * 16);
    }
    let after_first = inner.0.get();
    assert_eq!(after_first, 700);
    for w in &words {
        assert_eq!(cache.text_width(w, f), w.chars().count() as i32 * 16);
    }
    let second_misses = inner.0.get() - after_first;
    assert!(
        second_misses < 250,
        "expected low collision rate with 2048 slots, got {second_misses} misses on 700 tokens"
    );

    // Boundary lengths: 0, 64 (cached), 65 (bypassed).
    assert_eq!(cache.text_width("", f), 0);
    let s64 = "x".repeat(64);
    let s65 = "x".repeat(65);
    let before = inner.0.get();
    assert_eq!(cache.text_width(&s64, f), 64 * 16);
    assert_eq!(cache.text_width(&s64, f), 64 * 16);
    assert_eq!(inner.0.get() - before, 1);
    assert_eq!(cache.text_width(&s65, f), 65 * 16);
    assert_eq!(cache.text_width(&s65, f), 65 * 16);
    assert_eq!(inner.0.get() - before, 3);
}

#[test]
fn parser_uppercase_entities_raw_and_svg_semantics() {
    let html = r#"<!DOCTYPE html>
<HTML LANG="en"><HEAD><TITLE>A &amp; B</TITLE><STYLE>.x > .y { color: red; }</STYLE></HEAD>
<BODY><DIV ID="box" CLASS="Foo Bar" DATA-V="1&lt;2"><P>first<DIV>closes-p</DIV>
<SVG><PATH D="M0 0"/><RECT WIDTH="10"/></SVG><!-- comment --><SCRIPT>if (a < b && c > d) {}</SCRIPT>
</DIV></BODY></HTML>"#;
    let dom = parse::parse(html);
    let title = dom.find("title").unwrap();
    assert_eq!(dom.text_content(title), "A & B");
    let box_id = dom.by_id(Dom::ROOT, "box").unwrap();
    assert_eq!(dom.attr(box_id, "class"), Some("Foo Bar"));
    assert_eq!(dom.attr(box_id, "data-v"), Some("1<2"));
    let svg = dom.find("svg").unwrap();
    let svg_tags: Vec<_> = dom.element_children(svg).filter_map(|c| dom.tag(c)).collect();
    assert_eq!(svg_tags, vec!["path", "rect"]);
    let script = dom.find("script").unwrap();
    assert_eq!(dom.text_content(script), "if (a < b && c > d) {}");
}

#[test]
fn has_class_rejects_empty_and_whitespace_tokens() {
    let dom = parse::parse(r#"<div id="empty" class=""></div><div id="multi" class="foo bar"></div><div id="single" class="solo"></div>"#);
    let empty = dom.by_id(Dom::ROOT, "empty").unwrap();
    let multi = dom.by_id(Dom::ROOT, "multi").unwrap();
    let single = dom.by_id(Dom::ROOT, "single").unwrap();

    // Without match index
    assert!(!dom.has_class(empty, ""));
    assert!(!dom.has_class(multi, ""));
    assert!(!dom.has_class(multi, "foo bar"));
    assert!(!dom.has_class(multi, "foo "));
    assert!(dom.has_class(multi, "foo"));
    assert!(dom.has_class(multi, "bar"));
    assert!(dom.has_class(single, "solo"));
    assert!(!dom.has_class(single, "sol"));

    // With match index active (must agree 100%)
    let order = dom.descendants(Dom::ROOT);
    let _guard = dom.index_for_matching(&order);
    assert!(!dom.has_class(empty, ""));
    assert!(!dom.has_class(multi, "foo bar"));
    assert!(dom.has_class(multi, "foo"));
    assert!(dom.has_class(multi, "bar"));
    assert!(dom.has_class(single, "solo"));
}


