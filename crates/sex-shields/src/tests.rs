// SPDX-License-Identifier: GPL-3.0-only
//! Filter matching goldens. `SEXOS_SHIELDS_LISTS=dir` also loads that folder's
//! easylist.txt and easyprivacy.txt (the real lists) and checks them.
extern crate std;

use super::*;
use alloc::vec;
use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::hint::black_box;
use std::alloc::System;

struct CountingAlloc;

std::thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = THREAD_ALLOCS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = THREAD_ALLOCS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = THREAD_ALLOCS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    THREAD_ALLOCS.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let r = f();
    COUNTING.with(|c| c.set(false));
    let n = THREAD_ALLOCS.with(|n| n.get());
    (r, n)
}

fn engine(list: &str) -> Engine { let mut e = Engine::new(); e.add_list(list); e }
fn blocked(e: &Engine, url: &str, page: &str, kind: Kind) -> bool { e.check(&Request { url, page, kind }).blocked() }

#[test]
fn host_anchor_and_separator() {
    let e = engine("||ads.example.com^");
    let page = "https://news.site/";
    assert!(blocked(&e, "https://ads.example.com/x.js", page, Kind::Script));
    assert!(blocked(&e, "http://cdn.ads.example.com:8080/x", page, Kind::Image));
    assert!(blocked(&e, "https://ads.example.com", page, Kind::Image));
    assert!(!blocked(&e, "https://badads.example.com/x", page, Kind::Image));
    assert!(!blocked(&e, "https://ads.example.community/x", page, Kind::Image));
    assert!(!blocked(&e, "https://site/?u=ads.example.com", page, Kind::Image));
}

#[test]
fn plain_wildcards_and_anchors() {
    let e = engine("/banner/*/img^\n|https://evil.\nswf|\n&adid=*&");
    let p = "https://a.b/";
    assert!(blocked(&e, "https://x.com/banner/foo/img?x", p, Kind::Image));
    assert!(blocked(&e, "https://x.com/banner/foo/img", p, Kind::Image));
    assert!(!blocked(&e, "https://x.com/banner/foo/imgs", p, Kind::Image));
    assert!(blocked(&e, "https://evil.net/", p, Kind::Other));
    assert!(!blocked(&e, "http://x.com/?https://evil.", p, Kind::Other));
    assert!(blocked(&e, "https://x.com/a.swf", p, Kind::Object));
    assert!(!blocked(&e, "https://x.com/a.swf?x", p, Kind::Object));
    assert!(blocked(&e, "https://x.com/?a=1&adid=9&b", p, Kind::Xhr));
}

#[test]
fn types_and_party() {
    let e = engine("||track.net^$script,third-party\n/pixel.$image,~third-party\n||cdn.net^$~script");
    assert!(blocked(&e, "https://track.net/t.js", "https://shop.com/", Kind::Script));
    assert!(!blocked(&e, "https://track.net/t.png", "https://shop.com/", Kind::Image));
    assert!(!blocked(&e, "https://track.net/t.js", "https://www.track.net/", Kind::Script), "first-party");
    assert!(blocked(&e, "https://shop.com/pixel.gif", "https://www.shop.com/", Kind::Image));
    assert!(!blocked(&e, "https://other.com/pixel.gif", "https://www.shop.com/", Kind::Image));
    assert!(blocked(&e, "https://cdn.net/a.png", "https://x.org/", Kind::Image));
    assert!(!blocked(&e, "https://cdn.net/a.js", "https://x.org/", Kind::Script));
    // co.uk is a public suffix: these two are different sites.
    let e = engine("||a.co.uk^$third-party");
    assert!(blocked(&e, "https://a.co.uk/x", "https://b.co.uk/", Kind::Image));
    assert!(!blocked(&e, "https://a.co.uk/x", "https://www.a.co.uk/", Kind::Image));
}

#[test]
fn exceptions_and_important() {
    let e = engine("||ads.net^\n@@||ads.net/ok/$image\n||bad.net^$important\n@@||bad.net^");
    let p = "https://site.org/";
    assert!(blocked(&e, "https://ads.net/x.png", p, Kind::Image));
    assert!(matches!(e.check(&Request { url: "https://ads.net/ok/x.png", page: p, kind: Kind::Image }), Verdict::Excepted(_)));
    assert!(blocked(&e, "https://ads.net/ok/x.js", p, Kind::Script));
    assert!(blocked(&e, "https://bad.net/x", p, Kind::Script), "important beats exceptions");
    match e.check(&Request { url: "https://ads.net/x.png", page: p, kind: Kind::Image }) {
        Verdict::Block(id) => assert_eq!(e.filter_text(id), "||ads.net^"),
        v => panic!("{:?}", v),
    }
}

#[test]
fn domain_option() {
    let e = engine("/promo.js$domain=news.com|~sports.news.com\n||cdn.x^$domain=google.*");
    assert!(blocked(&e, "https://cdn.y/promo.js", "https://www.news.com/a", Kind::Script));
    assert!(!blocked(&e, "https://cdn.y/promo.js", "https://sports.news.com/a", Kind::Script));
    assert!(!blocked(&e, "https://cdn.y/promo.js", "https://other.com/", Kind::Script));
    assert!(blocked(&e, "https://cdn.x/a", "https://www.google.co.uk/", Kind::Script));
    assert!(blocked(&e, "https://cdn.x/a", "https://google.de/", Kind::Script));
    assert!(!blocked(&e, "https://cdn.x/a", "https://notgoogle.de/", Kind::Script));
}

#[test]
fn page_exceptions_and_documents() {
    let e = engine("||ads.net^\n||shop.com^$image\n@@||trusted.org^$document\n@@||shop.com^$generichide\n||site.com^$document");
    assert_eq!(e.page_exceptions("https://www.trusted.org/x"), (true, true, false));
    assert_eq!(e.page_exceptions("https://shop.com/"), (false, false, true));
    assert_eq!(e.page_exceptions("https://other.com/"), (false, false, false));
    assert!(!blocked(&e, "https://ads.net/x", "https://trusted.org/", Kind::Script));
    // `$generichide` is about hiding only: requests from and to the site are judged as usual.
    assert!(blocked(&e, "https://ads.net/x", "https://shop.com/", Kind::Script));
    assert!(!blocked(&e, "https://shop.com/x", "https://a.b/", Kind::Script));
    // `$document` blocking filters are left out: tabs are never blocked.
    assert_eq!(e.counts().skipped, 1);
}

#[test]
fn unsupported_filters_are_skipped() {
    let mut e = Engine::new();
    for f in ["/ads[0-9]+\\.js/", "||x.com^$csp=script-src 'none'", "||y.com^$removeparam=utm", "example.com##+js(nobab)", "x.com#?#div:has-text(Ad)", "##div:has(> .ad)", "||z.com^$popup", "x.com#$#body { overflow: auto }"] {
        assert!(!e.add_filter(f), "{}", f);
    }
    assert_eq!(e.counts(), Counts { network: 0, cosmetic: 0, skipped: 8 });
    assert!(e.add_filter("! comment") == false && e.counts().skipped == 8);
}

#[test]
fn to_option() {
    let e = engine("/collect$to=stats.net|~ok.stats.net");
    assert!(blocked(&e, "https://a.stats.net/collect", "https://x.org/", Kind::Xhr));
    assert!(!blocked(&e, "https://ok.stats.net/collect", "https://x.org/", Kind::Xhr));
    assert!(!blocked(&e, "https://other.net/collect", "https://x.org/", Kind::Xhr));
}

#[test]
fn hosts_and_badfilter() {
    let e = engine("0.0.0.0 tracker.io\n127.0.0.1 localhost\n||ads.net^$script\n||ads.net^$script,badfilter");
    assert!(blocked(&e, "https://tracker.io/x", "https://a.b/", Kind::Image));
    assert!(!blocked(&e, "https://ads.net/x.js", "https://a.b/", Kind::Script));
    assert_eq!(e.counts().network, 1);
}

#[test]
fn cosmetic() {
    let e = engine("##.ad-box\n##div[id^=\"gpt-\"]\n##.promo > a.x\n##.rare\nnews.com##.paywall\n~shop.news.com##.subscribe\nnews.com#@#.ad-box\ngoogle.*##.g-ad\n#@#.rare\n@@||clean.org^$elemhide");
    let classes = ["ad-box", "promo", "rare", "subscribe", "g-ad"];
    let has_class = |c: &str| classes.contains(&c);
    let no_id = |_: &str| false;
    let h = e.hidden("https://www.news.com/a", &has_class, &no_id);
    assert_eq!(h, vec![".paywall", ".promo > a.x", ".subscribe", "div[id^=\"gpt-\"]"]);
    let h = e.hidden("https://shop.news.com/", &has_class, &no_id);
    assert_eq!(h, vec![".paywall", ".promo > a.x", "div[id^=\"gpt-\"]"]);
    let h = e.hidden("https://other.net/", &|_: &str| false, &no_id);
    assert_eq!(h, vec![".subscribe", "div[id^=\"gpt-\"]"]);
    let h = e.hidden("https://images.google.fr/", &has_class, &no_id);
    assert!(h.contains(&".g-ad") && h.contains(&".ad-box"));
    assert!(e.hidden("https://clean.org/", &has_class, &no_id).is_empty());
    let css = e.css("https://other.net/", &has_class, &no_id);
    assert!(css.contains(".ad-box{display:none!important}\n"));
}

#[test]
fn selector_keys() {
    assert_eq!(selector_key(".ad").as_deref(), Some(".ad"));
    assert_eq!(selector_key("div#top-ad > span").as_deref(), Some("#top-ad"));
    assert_eq!(selector_key("a[href*=\".x\"]"), None);
    assert_eq!(selector_key("div:not(.a)"), None);
    assert_eq!(selector_key("[data-x] .b").as_deref(), Some(".b"));
}

#[test]
fn guesses() {
    assert_eq!(Kind::guess("https://a/b/c.JS?x=1"), Kind::Script);
    assert_eq!(Kind::guess("https://a/b.png#f"), Kind::Image);
    assert_eq!(Kind::guess("https://a/collect"), Kind::Other);
    assert_eq!(Kind::guess("https://a.com/"), Kind::Other);
}

#[test]
fn starter_list_blocks_the_usual_trackers() {
    let e = engine(STARTER_LIST);
    assert_eq!(e.counts().skipped, 0);
    let page = "https://news.example/";
    for u in ["https://www.google-analytics.com/analytics.js", "https://www.googletagmanager.com/gtag/js?id=G-1", "https://securepubads.g.doubleclick.net/tag/js/gpt.js",
              "https://connect.facebook.net/en_US/fbevents.js", "https://static.hotjar.com/c/hotjar-1.js", "https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js"] {
        assert!(blocked(&e, u, page, Kind::Script), "{}", u);
    }
    assert!(!blocked(&e, "https://news.example/app.js", page, Kind::Script));
    assert!(!blocked(&e, "https://fonts.googleapis.com/css2?family=Inter", page, Kind::Stylesheet));
}

#[test]
fn real_lists() {
    let Ok(dir) = std::env::var("SEXOS_SHIELDS_LISTS") else { return };
    let mut e = Engine::new();
    let t0 = std::time::Instant::now();
    for name in ["easylist.txt", "easyprivacy.txt"] {
        let text = std::fs::read_to_string(std::format!("{}/{}", dir, name)).unwrap();
        e.add_list(&text);
    }
    let parse = t0.elapsed();
    let c = e.counts();
    std::println!("real lists: {:?} parsed in {:?}", c, parse);
    assert!(c.network > 30_000 && c.cosmetic > 10_000);
    let page = "https://www.example-news.com/article";
    let t1 = std::time::Instant::now();
    let trackers = ["https://www.google-analytics.com/analytics.js", "https://www.googletagmanager.com/gtm.js?id=GTM-X", "https://securepubads.g.doubleclick.net/tag/js/gpt.js",
        "https://connect.facebook.net/en_US/fbevents.js", "https://static.hotjar.com/c/hotjar-1.js", "https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js",
        "https://sb.scorecardresearch.com/beacon.js", "https://cdn.taboola.com/libtrc/x/loader.js", "https://c.amazon-adsystem.com/aax2/apstag.js",
        "https://bat.bing.com/bat.js", "https://www.clarity.ms/tag/abc", "https://cdn.segment.com/analytics.js/v1/x/analytics.min.js"];
    for u in trackers { assert!(blocked(&e, u, page, Kind::Script), "{}", u); }
    let fine = ["https://www.example-news.com/static/app.js", "https://fonts.googleapis.com/css2?family=Inter", "https://cdn.jsdelivr.net/npm/react@18.3.1/umd/react.production.min.js",
        "https://upload.wikimedia.org/wikipedia/commons/a/a9/Example.jpg", "https://github.githubassets.com/assets/app.js"];
    for u in fine { assert!(!blocked(&e, u, page, Kind::guess(u)), "{}", u); }
    let mut n = 0;
    for _ in 0..1000 { for u in trackers.iter().chain(fine.iter()) { n += e.check(&Request { url: u, page, kind: Kind::Script }).blocked() as usize; } }
    std::println!("17000 checks in {:?} ({} blocked)", t1.elapsed(), n);
    let h = e.hidden(page, &|c: &str| c == "adsbygoogle" || c == "ad-slot", &|_: &str| false);
    assert!(h.iter().any(|s| s.contains("adsbygoogle")), "{:?}", &h[..h.len().min(20)]);
    std::println!("generic always-on selectors: {}", e.generic_always.len());
}

fn realistic_200_workload() -> Vec<(String, &'static str, Kind)> {
    const YT_PAGE: &str = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
    const X_PAGE: &str = "https://x.com/home";
    const WIKI_PAGE: &str = "https://en.wikipedia.org/wiki/Rust_(programming_language)";

    let yt_base: &[(&str, Kind)] = &[
        ("https://www.youtube.com/youtubei/v1/player?key=AIzaSyTestKey&prettyPrint=false", Kind::Xhr),
        ("https://www.youtube.com/youtubei/v1/next?key=AIzaSyTestKey&prettyPrint=false", Kind::Xhr),
        ("https://rr1---sn-4g5e6nze.googlevideo.com/videoplayback?expire=1735000000&itag=248&mime=video%2Fwebm&range=0-1048575", Kind::Media),
        ("https://rr3---sn-4g5e6nzz.googlevideo.com/videoplayback?expire=1735000000&itag=251&mime=audio%2Fwebm&range=0-262143", Kind::Media),
        ("https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg?sqp=-oaymwEcCNACELwBSFXyq4qpAw4IARUAAIhCGAFwAcABBg==", Kind::Image),
        ("https://yt3.ggpht.com/ytc/AIdro_kExampleAvatarHash=s68-c-k-c0x00ffffff-no-rj", Kind::Image),
        ("https://www.youtube.com/s/desktop/a1b2c3d4/jsbin/desktop_polymer.vflset/desktop_polymer.js", Kind::Script),
        ("https://www.youtube.com/s/player/f9e8d7c6/player_ias.vflset/en_US/base.js", Kind::Script),
        ("https://www.youtube.com/s/desktop/a1b2c3d4/cssbin/www-main-desktop-watch-page-skeleton.css", Kind::Stylesheet),
        ("https://fonts.gstatic.com/s/roboto/v30/KFOmCnqEu92Fr1Mu4mxK.woff2", Kind::Font),
        ("https://www.youtube.com/api/stats/ads?ns=yt&el=detailpage&cpn=abc123", Kind::Ping),
        ("https://www.youtube.com/pagead/interaction/?ai=Ctest&label=videoplaytime", Kind::Ping),
        ("https://www.youtube.com/ptracking?html5=1&video_id=dQw4w9WgXcQ&cpn=abc123", Kind::Xhr),
        ("https://www.youtube.com/pcs/activeview?xai=AKAOjsTest&sig=Cg0ArKJSz", Kind::Ping),
        ("https://googleads.g.doubleclick.net/pagead/id?slf_rd=1", Kind::Xhr),
        ("https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js", Kind::Script),
        ("https://adservice.google.com/adsid/integrator.js?domain=www.youtube.com", Kind::Script),
        ("https://www.google-analytics.com/analytics.js", Kind::Script),
        ("https://www.googletagmanager.com/gtag/js?id=G-YT12345", Kind::Script),
        ("https://www.youtube.com/generate_204?conn2", Kind::Ping),
    ];

    let x_base: &[(&str, Kind)] = &[
        ("https://x.com/i/api/graphql/AbCdEf123456/HomeTimeline?variables=%7B%22count%22%3A20%7D", Kind::Xhr),
        ("https://api.x.com/graphql/XyZ987654/TweetDetail?variables=%7B%22focalTweetId%22%3A%22123%22%7D", Kind::Xhr),
        ("https://abs.twimg.com/responsive-web/client-web/main.8a7b6c5d.js", Kind::Script),
        ("https://abs.twimg.com/responsive-web/client-web/vendor.1a2b3c4d.js", Kind::Script),
        ("https://pbs.twimg.com/media/GTestMediaImage01.jpg?format=jpg&name=medium", Kind::Image),
        ("https://pbs.twimg.com/profile_images/1234567890/avatar_normal.jpg", Kind::Image),
        ("https://video.twimg.com/ext_tw_video/1234567890/pu/pl/playlist.m3u8", Kind::Media),
        ("https://abs.twimg.com/fonts/v2/chirp-regular-web.woff2", Kind::Font),
        ("https://ads-api.x.com/0/measurement/events", Kind::Xhr),
        ("https://ads-api.twitter.com/0/measurement/events", Kind::Xhr),
        ("https://analytics.x.com/i/adsct?bci=3&eci=2", Kind::Image),
        ("https://analytics.twitter.com/i/adsct?bci=3&eci=2", Kind::Image),
        ("https://static.ads-twitter.com/uwt.js", Kind::Script),
        ("https://syndication.twitter.com/i/jot?l=%7B%22widget%22%3A1%7D", Kind::Ping),
        ("https://sb.scorecardresearch.com/beacon.js", Kind::Script),
        ("https://securepubads.g.doubleclick.net/tag/js/gpt.js", Kind::Script),
        ("https://t.co/abc123XYZ", Kind::Subdocument),
    ];

    let wiki_base: &[(&str, Kind)] = &[
        ("https://en.wikipedia.org/w/load.php?lang=en&modules=startup&only=scripts&raw=1", Kind::Script),
        ("https://en.wikipedia.org/w/load.php?lang=en&modules=skins.vector.styles&only=styles", Kind::Stylesheet),
        ("https://upload.wikimedia.org/wikipedia/commons/thumb/d/d5/Rust_programming_language_black_logo.svg/220px-Rust_programming_language_black_logo.svg.png", Kind::Image),
        ("https://upload.wikimedia.org/wikipedia/commons/thumb/a/a9/Example.jpg/330px-Example.jpg", Kind::Image),
        ("https://en.wikipedia.org/api/rest_v1/page/summary/Rust_(programming_language)", Kind::Xhr),
        ("https://meta.wikimedia.org/w/index.php?title=Special:BannerLoader", Kind::Script),
        ("https://cdn.segment.com/analytics.js/v1/abc/analytics.min.js", Kind::Script),
        ("https://api.mixpanel.com/track/?data=eyJldmVudCI6InZpZXcifQ==", Kind::Xhr),
        ("https://cdn.amplitude.com/libs/amplitude-8.21.4-min.gz.js", Kind::Script),
        ("https://static.hotjar.com/c/hotjar-123456.js?sv=6", Kind::Script),
        ("https://cdn.taboola.com/libtrc/publisher/loader.js", Kind::Script),
        ("https://widgets.outbrain.com/outbrain.js", Kind::Script),
        ("https://static.criteo.net/js/ld/publishertag.js", Kind::Script),
        ("https://c.amazon-adsystem.com/aax2/apstag.js", Kind::Script),
        ("https://bat.bing.com/bat.js", Kind::Script),
        ("https://www.clarity.ms/tag/test1234", Kind::Script),
        ("https://edge.fullstory.com/s/fs.js", Kind::Script),
        ("https://pixel.quantserve.com/pixel/p-test123.gif", Kind::Image),
    ];

    let mut out = Vec::with_capacity(200);
    // 80 YouTube + 70 X.com + 50 Wikipedia = 200 realistic subresource requests
    for i in 0..80 {
        let (u, k) = yt_base[i % yt_base.len()];
        out.push((alloc::format!("{}{}{}", u, if u.contains('?') { "&n=" } else { "?n=" }, i), YT_PAGE, k));
    }
    for i in 0..70 {
        let (u, k) = x_base[i % x_base.len()];
        out.push((alloc::format!("{}{}{}", u, if u.contains('?') { "&n=" } else { "?n=" }, i), X_PAGE, k));
    }
    for i in 0..50 {
        let (u, k) = wiki_base[i % wiki_base.len()];
        out.push((alloc::format!("{}{}{}", u, if u.contains('?') { "&n=" } else { "?n=" }, i), WIKI_PAGE, k));
    }
    assert_eq!(out.len(), 200);
    out
}

#[test]
fn bench_check_200_realistic_workload() {
    let e = engine(STARTER_LIST);
    let workload = realistic_200_workload();

    // Warmup
    let mut blocked_count = 0usize;
    for (u, p, k) in &workload {
        blocked_count += e.check(&Request { url: u, page: p, kind: *k }).blocked() as usize;
    }

    // Measure allocations across all 200 requests
    let (_, total_allocs) = count_allocs(|| {
        let mut b = 0usize;
        for (u, p, k) in &workload {
            b += black_box(e.check(black_box(&Request { url: u, page: p, kind: *k })).blocked()) as usize;
        }
        b
    });
    assert_eq!(total_allocs, 0, "Engine::check must do 0 heap allocations on the hot path");

    // Measure per-batch latency across 500 samples (each sample = full 200-URL pass -> ns/req)
    let mut samples_ns = Vec::with_capacity(500);
    let mut sink = 0usize;
    for _ in 0..500 {
        let t0 = std::time::Instant::now();
        for (u, p, k) in &workload {
            sink += black_box(e.check(black_box(&Request { url: u, page: p, kind: *k })).blocked()) as usize;
        }
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        samples_ns.push(elapsed_ns / workload.len() as u64);
    }
    samples_ns.sort_unstable();
    let min = samples_ns[0];
    let p50 = samples_ns[samples_ns.len() / 2];
    let p99 = samples_ns[(samples_ns.len() * 99) / 100];
    std::println!(
        "BENCH_200: blocked={}/200 allocs_200={} allocs_per_req={:.2} min={}ns/req p50={}ns/req p99={}ns/req sink={}",
        blocked_count,
        total_allocs,
        total_allocs as f64 / workload.len() as f64,
        min,
        p50,
        p99,
        sink
    );
    assert!(blocked_count >= 90, "expected curated YouTube/X/tracker rules to block >=90/200, got {}", blocked_count);
}

#[test]
fn starter_zero_false_positives_critical_sites() {
    let e = engine(STARTER_LIST);
    assert_eq!(e.counts().skipped, 0, "starter.txt must have 0 skipped rules");

    let yt_page = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
    let yt_allowed = [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", Kind::Document),
        ("https://www.youtube.com/youtubei/v1/player?key=AIzaSyTestKey&prettyPrint=false", Kind::Xhr),
        ("https://www.youtube.com/youtubei/v1/next?key=AIzaSyTestKey&prettyPrint=false", Kind::Xhr),
        ("https://www.youtube.com/youtubei/v1/browse?key=AIzaSyTestKey", Kind::Xhr),
        ("https://rr1---sn-4g5e6nze.googlevideo.com/videoplayback?expire=1735000000&itag=248&range=0-65535", Kind::Media),
        ("https://rr5---sn-ab5l6nzy.googlevideo.com/videoplayback?itag=251&mime=audio%2Fwebm", Kind::Media),
        ("https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg", Kind::Image),
        ("https://i.ytimg.com/vi_webp/dQw4w9WgXcQ/maxresdefault.webp", Kind::Image),
        ("https://yt3.ggpht.com/ytc/AIdro_kExample=s68-c-k-c0x00ffffff-no-rj", Kind::Image),
        ("https://www.youtube.com/s/desktop/a1b2c3d4/jsbin/desktop_polymer.vflset/desktop_polymer.js", Kind::Script),
        ("https://www.youtube.com/s/player/f9e8d7c6/player_ias.vflset/en_US/base.js", Kind::Script),
        ("https://jnn-pa.googleapis.com/$rpc/google.internal.waa.v1.Waa/Create", Kind::Xhr),
        ("https://www.youtube.com/generate_204?conn2", Kind::Ping),
        ("https://fonts.googleapis.com/css2?family=Roboto:wght@400;500&display=swap", Kind::Stylesheet),
        ("https://fonts.gstatic.com/s/roboto/v30/KFOmCnqEu92Fr1Mu4mxK.woff2", Kind::Font),
    ];
    for (url, kind) in yt_allowed {
        assert_eq!(e.check(&Request { url, page: yt_page, kind }), Verdict::Pass, "YouTube critical URL must Pass: {}", url);
    }

    let x_page = "https://x.com/home";
    let x_allowed = [
        ("https://x.com/home", Kind::Document),
        ("https://x.com/i/api/graphql/AbCdEf123456/HomeTimeline?variables=%7B%7D", Kind::Xhr),
        ("https://api.x.com/graphql/XyZ987654/TweetDetail?variables=%7B%7D", Kind::Xhr),
        ("https://abs.twimg.com/responsive-web/client-web/main.8a7b6c5d.js", Kind::Script),
        ("https://abs.twimg.com/fonts/v2/chirp-regular-web.woff2", Kind::Font),
        ("https://pbs.twimg.com/media/GTestMediaImage01.jpg?format=jpg&name=medium", Kind::Image),
        ("https://pbs.twimg.com/profile_images/1234567890/avatar_normal.jpg", Kind::Image),
        ("https://video.twimg.com/ext_tw_video/1234567890/pu/pl/playlist.m3u8", Kind::Media),
        ("https://t.co/abc123XYZ", Kind::Subdocument),
    ];
    for (url, kind) in x_allowed {
        assert_eq!(e.check(&Request { url, page: x_page, kind }), Verdict::Pass, "X.com critical URL must Pass: {}", url);
    }

    let wiki_page = "https://en.wikipedia.org/wiki/Rust_(programming_language)";
    let wiki_allowed = [
        ("https://en.wikipedia.org/wiki/Rust_(programming_language)", Kind::Document),
        ("https://en.wikipedia.org/w/load.php?lang=en&modules=startup&only=scripts", Kind::Script),
        ("https://en.wikipedia.org/w/load.php?lang=en&modules=skins.vector.styles&only=styles", Kind::Stylesheet),
        ("https://upload.wikimedia.org/wikipedia/commons/d/d5/Rust_programming_language_black_logo.svg", Kind::Image),
        ("https://en.wikipedia.org/api/rest_v1/page/summary/Rust_(programming_language)", Kind::Xhr),
    ];
    for (url, kind) in wiki_allowed {
        assert_eq!(e.check(&Request { url, page: wiki_page, kind }), Verdict::Pass, "Wikipedia critical URL must Pass: {}", url);
    }

    let gh_page = "https://github.com/rust-lang/rust";
    let gh_allowed = [
        ("https://github.com/rust-lang/rust", Kind::Document),
        ("https://api.github.com/repos/rust-lang/rust", Kind::Xhr),
        ("https://github.githubassets.com/assets/app-123456.js", Kind::Script),
        ("https://avatars.githubusercontent.com/u/5430905?v=4", Kind::Image),
        ("https://raw.githubusercontent.com/rust-lang/rust/master/README.md", Kind::Xhr),
    ];
    for (url, kind) in gh_allowed {
        assert_eq!(e.check(&Request { url, page: gh_page, kind }), Verdict::Pass, "GitHub critical URL must Pass: {}", url);
    }
}

#[test]
fn starter_blocks_youtube_x_and_modern_telemetry() {
    let e = engine(STARTER_LIST);

    let yt_page = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
    let yt_blocked = [
        ("https://www.youtube.com/api/stats/ads?ns=yt&el=detailpage", Kind::Ping),
        ("https://www.youtube.com/pagead/interaction/?ai=Ctest", Kind::Ping),
        ("https://www.youtube.com/ptracking?html5=1&video_id=dQw4w9WgXcQ", Kind::Xhr),
        ("https://www.youtube.com/pcs/activeview?xai=AKAOjsTest", Kind::Ping),
        ("https://www.youtube.com/get_midroll_info?v=dQw4w9WgXcQ", Kind::Xhr),
        ("https://www.youtube.com/youtubei/v1/log_event?alt=json", Kind::Xhr),
        ("https://googleads.g.doubleclick.net/pagead/id?slf_rd=1", Kind::Xhr),
        ("https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js", Kind::Script),
        ("https://adservice.google.com/adsid/integrator.js", Kind::Script),
        ("https://imasdk.googleapis.com/js/sdkloader/ima3.js", Kind::Script),
        ("https://fundingchoicesmessages.google.com/i/pub-123", Kind::Script),
    ];
    for (url, kind) in yt_blocked {
        assert!(blocked(&e, url, yt_page, kind), "YouTube ad/telemetry URL must Block: {}", url);
    }

    let x_page = "https://x.com/home";
    let x_blocked = [
        ("https://ads-api.x.com/0/measurement/events", Kind::Xhr),
        ("https://ads-api.twitter.com/0/measurement/events", Kind::Xhr),
        ("https://analytics.x.com/i/adsct?bci=3", Kind::Image),
        ("https://analytics.twitter.com/i/adsct?bci=3", Kind::Image),
        ("https://static.ads-twitter.com/uwt.js", Kind::Script),
        ("https://syndication.twitter.com/i/jot?l=%7B%7D", Kind::Ping),
        ("https://x.com/i/api/1.1/jot/client_event.json", Kind::Xhr),
    ];
    for (url, kind) in x_blocked {
        assert!(blocked(&e, url, x_page, kind), "X.com ad/telemetry URL must Block: {}", url);
    }

    let news_page = "https://news.example/article";
    let cross_site_blocked = [
        ("https://www.datadoghq-browser-agent.com/us1/v5/datadog-rum.js", Kind::Script),
        ("https://rum.browser-intake-datadoghq.com/api/v2/rum", Kind::Ping),
        ("https://us.i.posthog.com/static/array.js", Kind::Script),
        ("https://cdn.pendo.io/agent/static/abc/pendo.js", Kind::Script),
        ("https://analytics.tiktok.com/i18n/pixel/events.js", Kind::Script),
        ("https://ct.pinterest.com/v3/?tid=123", Kind::Image),
        ("https://alb.reddit.com/rp.gif", Kind::Image),
        ("https://assets.adobedtm.com/launch-123.min.js", Kind::Script),
        ("https://tags.tiqcdn.com/utag/site/prod/utag.js", Kind::Script),
        ("https://id5-sync.com/g/v2/123.json", Kind::Xhr),
    ];
    for (url, kind) in cross_site_blocked {
        assert!(blocked(&e, url, news_page, kind), "Tracker URL must Block: {}", url);
    }

    // YouTube cosmetic hiding works without affecting unrelated sites.
    let yt_hidden = e.hidden(yt_page, &|_| false, &|_| false);
    assert!(yt_hidden.contains(&".ytp-ad-module"));
    assert!(yt_hidden.contains(&"ytd-ad-slot-renderer"));
    assert!(yt_hidden.contains(&"#player-ads"));
    let wiki_hidden = e.hidden("https://en.wikipedia.org/wiki/Rust", &|_| false, &|_| false);
    assert!(!wiki_hidden.contains(&".ytp-ad-module"));
}

#[test]
fn check_zero_alloc_on_mixed_case_long_urls_and_exceptions() {
    let e = engine(
        "||ads.example.com^\n\
         ||track.net^$script,third-party\n\
         /promo.js$domain=news.com|~sports.news.com\n\
         /collect$to=stats.net\n\
         @@||trusted.org^$document\n\
         @@||ads.example.com/ok/$image\n",
    );
    // Construct a >1 KiB mixed-case URL to verify zero heap allocations even past 1 KiB.
    let mut long_url = String::from("HTTPS://CDN.ADS.EXAMPLE.COM/Path/With/UPPERCASE?");
    for i in 0..80 {
        long_url.push_str(&alloc::format!("Param{}=ValueABCDEF0123456789&", i));
    }
    assert!(long_url.len() > 1500);
    let long_pass = long_url.replace("ADS.EXAMPLE.COM", "CLEAN.EXAMPLE.ORG");

    let cases: &[(&str, &str, Kind, bool)] = &[
        (&long_url, "HTTPS://WWW.NEWS.COM/Article", Kind::Script, true),
        (&long_pass, "HTTPS://WWW.NEWS.COM/Article", Kind::Script, false),
        ("HTTPS://TRACK.NET/T.JS", "HTTPS://SHOP.COM/", Kind::Script, true),
        ("HTTPS://TRACK.NET/T.JS", "HTTPS://WWW.TRACK.NET/", Kind::Script, false),
        ("https://cdn.y/PROMO.JS", "HTTPS://WWW.NEWS.COM/a", Kind::Script, true),
        ("https://cdn.y/PROMO.JS", "HTTPS://SPORTS.NEWS.COM/a", Kind::Script, false),
        ("HTTPS://A.STATS.NET/COLLECT", "https://x.org/", Kind::Xhr, true),
        ("https://ads.example.com/x.js", "https://trusted.org/page", Kind::Script, false),
        ("https://ads.example.com/ok/a.png", "https://news.com/", Kind::Image, false),
    ];

    let (_, allocs) = count_allocs(|| {
        for &(url, page, kind, expect_blocked) in cases {
            assert_eq!(e.check(&Request { url, page, kind }).blocked(), expect_blocked, "{}", url);
        }
    });
    assert_eq!(allocs, 0, "Engine::check allocated {} times on mixed-case/long/exception cases", allocs);
}

#[test]
fn repeated_token_dos_is_linear_and_zero_alloc() {
    // P1-1 regression: 20 KiB URLs repeating matching tokens must run in <5ms with 0 heap allocs.
    let e_glob = engine("/banner/*/img^");
    let mut banner_url = String::from("https://x.com");
    for _ in 0..2500 { banner_url.push_str("/banner/"); }
    assert!(banner_url.len() >= 20_000);

    let e_starter = engine(STARTER_LIST);
    let mut ads_url = String::from("https://x.com");
    for _ in 0..4000 { ads_url.push_str("/ads/"); }
    assert!(ads_url.len() >= 20_000);

    let page = "https://news.example/";
    let ((v1, v2, elapsed), allocs) = count_allocs(|| {
        let t0 = std::time::Instant::now();
        let v1 = e_glob.check(&Request { url: &banner_url, page, kind: Kind::Image });
        let v2 = e_starter.check(&Request { url: &ads_url, page, kind: Kind::Script });
        (v1, v2, t0.elapsed())
    });
    assert_eq!(v1, Verdict::Pass);
    assert_eq!(v2, Verdict::Pass);
    assert_eq!(allocs, 0, "20 KiB repeated-token checks must allocate 0 times");
    assert!(
        elapsed < std::time::Duration::from_millis(5),
        "20 KiB repeated-token DoS checks took {:?} (must be <5ms)",
        elapsed
    );

    // Ensure unanchored `*` and end-anchored `|` still match accurately with Kraus glob.
    let mut banner_hit = banner_url.clone();
    banner_hit.push_str("img?ok=1");
    assert!(blocked(&e_glob, &banner_hit, page, Kind::Image));
    let e_end = engine("swf|");
    assert!(blocked(&e_end, "https://x.com/swf.swf", page, Kind::Object));
    assert!(!blocked(&e_end, "https://x.com/swf.swf?q=1", page, Kind::Object));
}

#[test]
fn duplicate_badfilter_across_lists_does_not_underflow() {
    // P1-2 regression: repeated $badfilter across add_list calls must not double-decrement counts.network.
    let mut e = Engine::new();
    e.add_list("||ads.net^$script\n||ads.net^$script,badfilter");
    assert_eq!(e.counts().network, 0);
    e.add_list("||ads.net^$script,badfilter");
    assert_eq!(e.counts().network, 0);
    assert!(!blocked(&e, "https://ads.net/a.js", "https://site.org/", Kind::Script));

    e.add_list("||tracker.example^\n||other.example^");
    assert_eq!(e.counts().network, 2);
    e.add_list("||tracker.example^$badfilter");
    assert_eq!(e.counts().network, 1);
    e.add_list("||tracker.example^$badfilter");
    assert_eq!(e.counts().network, 1);
    assert!(!blocked(&e, "https://tracker.example/x", "https://site.org/", Kind::Script));
    assert!(blocked(&e, "https://other.example/x", "https://site.org/", Kind::Script));
}

#[test]
fn trailing_dot_fqdn_and_audit_p2_edge_cases() {
    // P2-1: trailing-dot FQDN must not bypass ||domain.tld^ pure-domain blocking.
    let e = engine(STARTER_LIST);
    let page = "https://news.example/";
    assert!(blocked(&e, "https://doubleclick.net./ad.js", page, Kind::Script));
    assert!(blocked(&e, "https://googleads.g.doubleclick.net./pagead/id", page, Kind::Xhr));
    assert!(!blocked(&e, "https://notdoubleclick.net./ad.js", page, Kind::Script));

    // P2-2: leading `*` after `||` or `|` anchor must be preserved.
    let e_wild = engine("||*ads.example.com^\n|*evil.com/");
    assert!(blocked(&e_wild, "https://myads.example.com/x", page, Kind::Script));
    assert!(blocked(&e_wild, "https://evil.com/x", page, Kind::Script));

    // P2-3: combined $document,elemhide preserves both $document and $elemhide effects.
    let e_doc = engine("||ads.net^\n@@||site.com^$document,elemhide\n@@||other.com^$document,generichide");
    assert_eq!(e_doc.page_exceptions("https://site.com/"), (true, true, false));
    assert_eq!(e_doc.page_exceptions("https://other.com/"), (true, true, true));
    assert!(!blocked(&e_doc, "https://ads.net/x.js", "https://site.com/", Kind::Script));

    // P2-4: comma-separated generic cosmetic selectors must not key solely on the first selector.
    assert_eq!(selector_key(".ad, .banner"), None);
    let e_cos = engine("##.ad, .banner");
    let h = e_cos.hidden("https://news.example/", &|c| c == "banner", &|_| false);
    assert_eq!(h, vec![".ad, .banner"]);

    // P3-1: $all blocking rule never blocks Kind::Document.
    let e_all = engine("||bad.example^$all");
    assert!(!blocked(&e_all, "https://bad.example/", page, Kind::Document));
    assert!(blocked(&e_all, "https://bad.example/a.js", page, Kind::Script));
}
