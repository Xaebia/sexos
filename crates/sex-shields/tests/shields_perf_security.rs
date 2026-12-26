// SPDX-License-Identifier: GPL-3.0-only
//! Performance, parity, and security (DoS / malformed / non-ASCII) tests for `sex-shields`.
use core::hint::black_box;
use sex_shields::{Engine, Kind, Request, Verdict};
use std::time::{Duration, Instant};

/// Builds a realistic EasyList-scale filter list:
/// - `net_count` network rules (mix of `||domain^`, paths, options, exceptions)
/// - `bad_count` `$badfilter` overrides disabling a subset of the network rules
/// - `generic_cosmetic` generic class/id hiding selectors (`##.ad-slot-N`, `###ad-id-N`)
/// - `generic_off` global cosmetic exceptions (`#@#.exempt-N`)
/// - `specific_cosmetic` domain-specific cosmetic rules (`siteN.example##.promo-N`)
fn build_easylist_scale(
    net_count: usize,
    bad_count: usize,
    generic_cosmetic: usize,
    generic_off: usize,
    specific_cosmetic: usize,
) -> String {
    let mut s = String::with_capacity((net_count + bad_count + generic_cosmetic + specific_cosmetic) * 36);
    for i in 0..net_count {
        match i % 5 {
            0 => s.push_str(&format!("||tracker{i}.adnet{}.example^\n", i % 97)),
            1 => s.push_str(&format!("||cdn{i}.metrics{}.org^$script,third-party\n", i % 53)),
            2 => s.push_str(&format!("/banner/slot_{i}/img.gif$image\n")),
            3 => s.push_str(&format!(
                "||pixel{i}.telemetry.net/collect?$ping,domain=news{}.com|~clean.news{}.com\n",
                i % 41,
                i % 41
            )),
            _ => s.push_str(&format!("@@||tracker{i}.adnet{}.example/safe/$image\n", i % 97)),
        }
    }
    for i in 0..bad_count {
        let target_idx = (i * 17) % net_count;
        match target_idx % 5 {
            0 => s.push_str(&format!("||tracker{target_idx}.adnet{}.example^$badfilter\n", target_idx % 97)),
            1 => s.push_str(&format!(
                "||cdn{target_idx}.metrics{}.org^$script,third-party,badfilter\n",
                target_idx % 53
            )),
            2 => s.push_str(&format!("/banner/slot_{target_idx}/img.gif$image,badfilter\n")),
            3 => s.push_str(&format!(
                "||pixel{target_idx}.telemetry.net/collect?$ping,domain=news{}.com|~clean.news{}.com,badfilter\n",
                target_idx % 41,
                target_idx % 41
            )),
            _ => s.push_str(&format!(
                "@@||tracker{target_idx}.adnet{}.example/safe/$image,badfilter\n",
                target_idx % 97
            )),
        }
    }
    for i in 0..generic_cosmetic {
        if i % 4 == 0 {
            s.push_str(&format!("###ad-banner-slot-{i}\n"));
        } else if i % 4 == 1 {
            s.push_str(&format!("##.ad-widget-box-{i}\n"));
        } else if i % 4 == 2 {
            s.push_str(&format!("##div.sponsored-card-{i} > a.cta\n"));
        } else {
            s.push_str(&format!("##section#promo-rail-{i} .inner\n"));
        }
    }
    for i in 0..generic_off {
        s.push_str(&format!("#@#.ad-widget-box-{}\n", i * 4 + 1));
    }
    for i in 0..specific_cosmetic {
        let dom = i % 500;
        if i % 10 == 0 {
            s.push_str(&format!("site{dom}.example#@#.ad-widget-box-1\n"));
        } else {
            s.push_str(&format!("site{dom}.example##.site-promo-{i}\n"));
        }
    }
    s
}

#[test]
fn bench_easylist_scale_load_and_cosmetic() {
    let list_net_bad = build_easylist_scale(25_000, 1_000, 0, 0, 0);
    let list_cosmetic = build_easylist_scale(0, 0, 15_000, 100, 5_000);
    let list_full = build_easylist_scale(25_000, 1_000, 15_000, 100, 5_000);

    // 1. Network + badfilters load time (best of 3)
    let mut best_bad_us = u128::MAX;
    for _ in 0..3 {
        let t0 = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&list_net_bad));
        best_bad_us = best_bad_us.min(t0.elapsed().as_micros());
        assert_eq!(e.counts().network, 24_000);
    }

    // 2. Cosmetic load time (best of 3)
    let mut best_cos_load_us = u128::MAX;
    for _ in 0..3 {
        let t0 = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&list_cosmetic));
        best_cos_load_us = best_cos_load_us.min(t0.elapsed().as_micros());
        assert_eq!(e.counts().cosmetic, 20_100);
    }

    // 3. Full EasyList-scale load time (best of 3)
    let mut best_full_us = u128::MAX;
    let mut full = Engine::new();
    for _ in 0..3 {
        let t0 = Instant::now();
        let mut e = Engine::new();
        e.add_list(black_box(&list_full));
        best_full_us = best_full_us.min(t0.elapsed().as_micros());
        full = e;
    }

    // 4. Per-page cosmetic hiding: realistic page with 200 active classes & 50 active IDs
    let mut page_classes: Vec<String> = (0..195).map(|i| format!("app-layout-class-{i}")).collect();
    page_classes.extend([
        "ad-widget-box-1".into(),
        "ad-widget-box-5".into(),
        "ad-widget-box-9997".into(),
        "sponsored-card-4002".into(),
        "sponsored-card-14002".into(),
    ]);
    page_classes.sort();
    let page_class_refs: Vec<&str> = page_classes.iter().map(String::as_str).collect();

    let mut page_ids: Vec<String> = (0..47).map(|i| format!("app-root-node-{i}")).collect();
    page_ids.extend([
        "ad-banner-slot-0".into(),
        "ad-banner-slot-8000".into(),
        "promo-rail-12003".into(),
    ]);
    page_ids.sort();
    let page_id_refs: Vec<&str> = page_ids.iter().map(String::as_str).collect();

    let page = "https://www.site42.example/article/123";
    let has_class = |c: &str| page_class_refs.binary_search(&c).is_ok();
    let has_id = |i: &str| page_id_refs.binary_search(&i).is_ok();

    // Parity check between `hidden` and `hidden_for` (and `css` vs `css_for`)
    let res_closure = full.hidden(page, &has_class, &has_id);
    let res_direct = full.hidden_for(page, &page_class_refs, &page_id_refs);
    assert_eq!(res_direct, res_closure);
    assert_eq!(
        full.css_for(page, &page_class_refs, &page_id_refs),
        full.css(page, &has_class, &has_id)
    );
    assert!(!res_direct.is_empty());

    let iters = 100;
    let t1 = Instant::now();
    let mut hidden_sum = 0usize;
    for _ in 0..iters {
        hidden_sum += black_box(full.hidden(black_box(page), &has_class, &has_id)).len();
    }
    let hidden_closure_ns = t1.elapsed().as_nanos() / iters as u128;

    let direct_iters = 5_000;
    let t_dir = Instant::now();
    let mut direct_sum = 0usize;
    for _ in 0..direct_iters {
        direct_sum += black_box(full.hidden_for(
            black_box(page),
            black_box(&page_class_refs),
            black_box(&page_id_refs),
        ))
        .len();
    }
    let hidden_for_ns = t_dir.elapsed().as_nanos() / direct_iters as u128;

    // 5. Network check throughput on 25k-rule engine
    let urls = [
        ("https://tracker100.adnet3.example/x.js", Kind::Script),
        ("https://cdn501.metrics24.org/app.js", Kind::Script),
        ("https://clean.example.org/assets/main.bundle.js", Kind::Script),
        ("https://cdn.jsdelivr.net/npm/lib/index.min.js", Kind::Script),
        ("https://static.example.org/images/hero-banner.webp", Kind::Image),
        ("https://pixel303.telemetry.net/collect?v=2", Kind::Ping),
    ];
    let check_iters = 5_000;
    let t2 = Instant::now();
    let mut blocked_sum = 0usize;
    for _ in 0..check_iters {
        for &(u, k) in &urls {
            blocked_sum += black_box(full.check(black_box(&Request { url: u, page, kind: k })).blocked()) as usize;
        }
    }
    let check_ns = t2.elapsed().as_nanos() / (check_iters * urls.len()) as u128;

    println!(
        "EASYLIST_BENCH: load_25k_1kbad={}us load_20k_cosmetic={}us load_full={}us hidden_closure={}ns/page hidden_for={}ns/page check_25k={}ns/req hidden_len={} direct_len={} blocked_sum={}",
        best_bad_us,
        best_cos_load_us,
        best_full_us,
        hidden_closure_ns,
        hidden_for_ns,
        check_ns,
        hidden_sum / iters,
        direct_sum / direct_iters,
        blocked_sum,
    );
    assert_eq!(hidden_sum / iters, direct_sum / direct_iters);
}

#[test]
fn parity_hidden_for_and_css_for_all_cosmetic_modes() {
    let mut e = Engine::new();
    e.add_list(
        "##.ad-box\n\
         ###top-ad\n\
         ##div[id^=\"gpt-\"]\n\
         ##.promo > a.x\n\
         ##.rare\n\
         news.com##.paywall\n\
         www.news.com##.sub-only\n\
         ~shop.news.com##.subscribe\n\
         news.com#@#.ad-box\n\
         google.*,bing.com##.search-ad\n\
         #@#.rare\n\
         @@||clean.org^$elemhide\n\
         @@||nogen.org^$generichide\n\
         nogen.org##.site-only\n",
    );

    let cases: &[(&str, &[&str], &[&str])] = &[
        ("https://www.news.com/a", &["ad-box", "promo", "rare", "ad-box", ""], &["top-ad", ""]),
        ("https://shop.news.com/", &["ad-box", "promo"], &["top-ad"]),
        ("https://other.net/", &[], &[]),
        ("https://images.google.co.uk/search", &["ad-box"], &["top-ad"]),
        ("https://www.bing.com/search", &["ad-box"], &[]),
        ("https://clean.org/home", &["ad-box"], &["top-ad"]),
        ("https://nogen.org/page", &["ad-box"], &["top-ad"]),
        ("not-a-valid-url", &["ad-box"], &["top-ad"]),
    ];
    for &(page, classes, ids) in cases {
        let has_c = |c: &str| classes.contains(&c);
        let has_i = |i: &str| ids.contains(&i);
        assert_eq!(
            e.hidden_for(page, classes, ids),
            e.hidden(page, &has_c, &has_i),
            "hidden parity failed on {page}"
        );
        assert_eq!(
            e.css_for(page, classes, ids),
            e.css(page, &has_c, &has_i),
            "css parity failed on {page}"
        );
    }
    // Verify multi-domain entity rule `google.*,bing.com##.search-ad` works on BOTH!
    assert!(e.hidden_for("https://images.google.co.uk/", &[], &[]).contains(&".search-ad"));
    assert!(e.hidden_for("https://www.bing.com/", &[], &[]).contains(&".search-ad"));
    assert!(!e.hidden_for("https://yahoo.com/", &[], &[]).contains(&".search-ad"));
}

#[test]
fn badfilter_order_independence_and_exception_cleanup() {
    // 1. `$badfilter` loaded BEFORE target rule suppresses it cleanly.
    let mut e = Engine::new();
    e.add_list("||ads.example^$script,badfilter\n@@||trust.example^$document,badfilter");
    assert_eq!(e.counts().network, 0);
    e.add_list("||ads.example^$script\n||keep.example^$script\n@@||trust.example^$document");
    assert_eq!(e.counts().network, 1);
    assert!(!e.check(&Request { url: "https://ads.example/a.js", page: "https://p.org/", kind: Kind::Script }).blocked());
    assert!(e.check(&Request { url: "https://keep.example/a.js", page: "https://p.org/", kind: Kind::Script }).blocked());
    assert_eq!(e.page_exceptions("https://trust.example/"), (false, false, false));

    // 2. `$badfilter` killing an existing `$document` exception restores blocking on that page.
    let mut e2 = Engine::new();
    e2.add_list("||tracker.example^\n@@||site.example^$document\n@@||tracker.example/ok/$script");
    assert!(!e2.check(&Request { url: "https://tracker.example/x.js", page: "https://site.example/", kind: Kind::Script }).blocked());
    assert!(matches!(
        e2.check(&Request { url: "https://tracker.example/ok/x.js", page: "https://other.example/", kind: Kind::Script }),
        Verdict::Excepted(_)
    ));
    e2.add_list("@@||site.example^$document,badfilter\n@@||tracker.example/ok/$script,badfilter");
    assert_eq!(e2.counts().network, 1);
    assert_eq!(e2.page_exceptions("https://site.example/"), (false, false, false));
    assert!(e2.check(&Request { url: "https://tracker.example/x.js", page: "https://site.example/", kind: Kind::Script }).blocked());
    assert!(e2.check(&Request { url: "https://tracker.example/ok/x.js", page: "https://other.example/", kind: Kind::Script }).blocked());
}

#[test]
fn dos_wildcard_backtracking_and_host_dotflood_are_linear() {
    let page = "https://p.com/";
    let mut evil_url = String::from("https://x.com/");
    evil_url.extend(std::iter::repeat('a').take(20_000));

    // 1. Multi-star glob `a*a*a*...*b` + consecutive star storm `*****`
    let mut e1 = Engine::new();
    e1.add_list("a*a*a*a*a*a*a*a*a*a*a*a*b\na********************a********************b");
    let t0 = Instant::now();
    assert_eq!(e1.check(&Request { url: &evil_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_multistar = t0.elapsed();

    // 2. Long repetitive glob segment `*aaaa...aaba*` (was 376.7ms quadratic!)
    let mut pat_glob = String::from("https://x.com/*");
    pat_glob.extend(std::iter::repeat('a').take(2_000));
    pat_glob.push_str("ba");
    let mut e2 = Engine::new();
    e2.add_list(&pat_glob);
    let t1 = Instant::now();
    assert_eq!(e2.check(&Request { url: &evil_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_longseg = t1.elapsed();
    // And verify true match succeeds!
    let mut evil_hit = evil_url.clone();
    evil_hit.push_str("ba");
    assert!(e2.check(&Request { url: &evil_hit, page, kind: Kind::Script }).blocked());

    // 3. Long repetitive PureSubstr needle `aaaa...aaba`
    let mut pat_sub = String::new();
    pat_sub.extend(std::iter::repeat('a').take(2_000));
    pat_sub.push_str("ba");
    let mut e_sub = Engine::new();
    e_sub.add_list(&pat_sub);
    let t_sub = Instant::now();
    assert_eq!(e_sub.check(&Request { url: &evil_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_puresub = t_sub.elapsed();
    assert!(e_sub.check(&Request { url: &evil_hit, page, kind: Kind::Script }).blocked());

    // 4. Host-anchor dot flood `||a*zzzzzzzz` against 1,000-dot host (was 129.4ms!)
    let mut e3 = Engine::new();
    e3.add_list("||a*zzzzzzzz");
    let mut dot_url = String::from("https://");
    for _ in 0..1_000 { dot_url.push_str("a."); }
    dot_url.push_str("com/");
    dot_url.extend(std::iter::repeat('x').take(10_000));
    let t2 = Instant::now();
    assert_eq!(e3.check(&Request { url: &dot_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_dotflood = t2.elapsed();
    let mut dot_hit = dot_url.clone();
    dot_hit.push_str("zzzzzzzz");
    assert!(e3.check(&Request { url: &dot_hit, page, kind: Kind::Script }).blocked());

    println!(
        "DOS_BENCH: multistar={:?} longseg={:?} puresub={:?} dotflood={:?}",
        d_multistar, d_longseg, d_puresub, d_dotflood
    );

    // Guard against regressions (generous 20ms ceiling covers debug + contended CI)
    let limit = Duration::from_millis(20);
    assert!(d_multistar < limit, "multistar too slow: {:?}", d_multistar);
    assert!(d_longseg < limit, "longseg too slow: {:?}", d_longseg);
    assert!(d_puresub < limit, "puresub too slow: {:?}", d_puresub);
    assert!(d_dotflood < limit, "dotflood too slow: {:?}", d_dotflood);
}

#[test]
fn two_way_and_glob_differential_parity() {
    // Verify Two-Way (>32B) and short (<=32B) substring + glob matching across periodic & tricky patterns.
    let periodic_40 = "ab".repeat(20); // 40 bytes, periodic!
    let periodic_42_end = format!("{}cd", "xy".repeat(20));
    let case_40 = format!("{}XyZ", "pQ".repeat(19));
    let host_periodic = "mn".repeat(20);

    let rules = format!(
        "{periodic_40}\n\
         {periodic_42_end}|\n\
         |https://case.example/{case_40}$match-case\n\
         ||host.example/*{host_periodic}^end|\n\
         /path/*/item^$script\n\
         ^mid^$image\n"
    );
    let mut e = Engine::new();
    e.add_list(&rules);
    let p = "https://p.example/";

    assert!(e.check(&Request { url: &format!("https://x.com/zz{}zz", periodic_40.to_uppercase()), page: p, kind: Kind::Other }).blocked());
    assert!(!e.check(&Request { url: &format!("https://x.com/{}", "ab".repeat(19)), page: p, kind: Kind::Other }).blocked());

    assert!(e.check(&Request { url: &format!("https://x.com/xyx{}", periodic_42_end), page: p, kind: Kind::Other }).blocked());
    assert!(!e.check(&Request { url: &format!("https://x.com/{}z", periodic_42_end), page: p, kind: Kind::Other }).blocked());

    assert!(e.check(&Request { url: &format!("https://case.example/{}", case_40), page: p, kind: Kind::Other }).blocked());
    assert!(!e.check(&Request { url: &format!("https://case.example/{}", case_40.to_lowercase()), page: p, kind: Kind::Other }).blocked());

    assert!(e.check(&Request { url: &format!("https://sub.host.example/foo/{}/end", host_periodic), page: p, kind: Kind::Other }).blocked());
    assert!(!e.check(&Request { url: &format!("https://sub.host.example/foo/{}xend", host_periodic), page: p, kind: Kind::Other }).blocked());
    assert!(!e.check(&Request { url: &format!("https://sub.host.example/foo/{}/end?q=1", host_periodic), page: p, kind: Kind::Other }).blocked());

    assert!(e.check(&Request { url: "https://x.com/path/a/b/item", page: p, kind: Kind::Script }).blocked());
    assert!(e.check(&Request { url: "https://x.com/path/a/b/item?k=1", page: p, kind: Kind::Script }).blocked());
    assert!(!e.check(&Request { url: "https://x.com/path/a/b/items", page: p, kind: Kind::Script }).blocked());

    assert!(e.check(&Request { url: "https://x.com/mid/", page: p, kind: Kind::Image }).blocked());
    assert!(e.check(&Request { url: "https://x.com/mid", page: p, kind: Kind::Image }).blocked());
    assert!(!e.check(&Request { url: "https://x.com/amid/", page: p, kind: Kind::Image }).blocked());
}

#[test]
fn malformed_filters_and_non_ascii_domains_never_panic() {
    let weird_lines = [
        "",
        "   ",
        "!",
        "[Adblock Plus 2.0]",
        "$",
        "$$$",
        "$badfilter",
        "@@$badfilter",
        "~badfilter",
        "||",
        "|",
        "|||",
        "*",
        "*****",
        "||*",
        "||^",
        "||münchen.de^",
        "||日本語.jp^$domain=ÜBER.DE|~sub.münchen.de",
        "||💩.example^$to=💩.example",
        "münchen.de##.広告-バナー",
        "日本語.jp###réclame",
        ".*##.bad-entity",
        "~##.bad-neg",
        "https://example.com/a.*##not-cosmetic",
        "##.unclosed[attr=\"foo",
        "##.trailing-escape\\",
        "##.escape\\é.after",
        "##] .unmatched-bracket",
        "##",
        "#@#",
        "0.0.0.0 ",
        "0.0.0.0 # comment",
        "0.0.0.0 münchen.de # inline",
        "||a.com^$domain=~|~|.*|",
        "||a.com^$unknownopt=1",
        "/regex$with/slash",
    ];
    let mut e = Engine::new();
    for line in weird_lines {
        let _ = e.add_filter(line);
    }
    e.add_list(&weird_lines.join("\n"));

    // Out-of-bounds filter_text must not panic.
    assert_eq!(e.filter_text(u32::MAX), "");

    // Non-ASCII and malformed URLs must never panic in check/hidden/hidden_for/page_exceptions.
    let weird_urls = [
        "",
        "://",
        "http://",
        "http:///",
        "http://user@",
        "http://user@:80/",
        "http://[::1",
        "http://[::1]:8080/path#frag",
        "http://a..b./path",
        "https://münchen.de/track.js",
        "https://MÜNCHEN.DE/track.js",
        "https://日本語.jp/a.js",
        "https://💩.example/x",
        "https://example.com/null\0byte/\x01\x7f",
    ];
    for &u in &weird_urls {
        let _ = e.check(&Request { url: u, page: u, kind: Kind::Script });
        let _ = e.page_exceptions(u);
        let h1 = e.hidden(u, &|c| c == "広告-バナー", &|i| i == "réclame");
        let h2 = e.hidden_for(u, &["広告-バナー"], &["réclame"]);
        assert_eq!(h1, h2, "non-ascii parity failed on {u:?}");
    }

    // Verify `https://example.com/a.*##not-cosmetic` was NOT parsed as a cosmetic rule
    let ex_hidden = e.hidden_for("https://example.com/", &[], &[]);
    assert!(!ex_hidden.contains(&"not-cosmetic"));
    // Verify malformed `~##.bad-neg` did NOT escalate to a global generic selector
    assert!(!ex_hidden.contains(&".bad-neg"));
    // Verify `.*##.bad-entity` does not match arbitrary domains
    assert!(!e.hidden_for("https://any.com/", &[], &[]).contains(&".bad-entity"));
    // Verify non-ASCII cosmetic rule works cleanly
    assert!(e.hidden_for("https://münchen.de/", &[], &[]).contains(&".広告-バナー"));
    assert!(e.hidden_for("https://日本語.jp/", &[], &[]).contains(&"#réclame"));
    // Verify non-ASCII network rule works cleanly
    assert!(e.check(&Request { url: "https://münchen.de/x.js", page: "https://other.org/", kind: Kind::Script }).blocked());
}

#[test]
fn url_scheme_backslash_userinfo_and_domain_anchor_spoofing() {
    let mut e = Engine::new();
    e.add_list(
        "||evil.com^\n\
         ||evil.com^$match-case\n\
         ||good.com^\n\
         @@||trusted.org^$document\n\
         @@||ok.evil.com^\n\
         @@||evil.com/allowed/$script\n\
         ||forced.evil.com^$important\n\
         @@||forced.evil.com^\n\
         ||a.co.uk^$third-party\n\
         ||tracker.example^$script,third-party\n",
    );
    let p = "https://news.example/";

    // 1. Domain-anchor boundary checks.
    assert!(e.check(&Request { url: "https://evil.com/x.js", page: p, kind: Kind::Script }).blocked());
    assert!(e.check(&Request { url: "https://sub.evil.com:8443/x.js", page: p, kind: Kind::Script }).blocked());
    assert!(e.check(&Request { url: "https://evil.com./x.js", page: p, kind: Kind::Script }).blocked());
    assert!(!e.check(&Request { url: "https://not-evil.com/x.js", page: p, kind: Kind::Script }).blocked());
    assert!(!e.check(&Request { url: "https://evil.com.attacker.org/x.js", page: p, kind: Kind::Script }).blocked());
    assert!(!e.check(&Request { url: "https://evil.com%2eattacker.org/x.js", page: p, kind: Kind::Script }).blocked());

    // 2. Exception & $important precedence.
    assert!(matches!(
        e.check(&Request { url: "https://ok.evil.com/x.js", page: p, kind: Kind::Script }),
        Verdict::Excepted(_)
    ));
    assert!(matches!(
        e.check(&Request { url: "https://evil.com/allowed/a.js", page: p, kind: Kind::Script }),
        Verdict::Excepted(_)
    ));
    assert!(e.check(&Request { url: "https://forced.evil.com/x.js", page: p, kind: Kind::Script }).blocked());

    // 3. First-party / third-party eTLD checks.
    assert!(e.check(&Request { url: "https://a.co.uk/x.js", page: "https://b.co.uk/", kind: Kind::Script }).blocked());
    assert!(!e.check(&Request { url: "https://a.co.uk/x.js", page: "https://www.a.co.uk/", kind: Kind::Script }).blocked());
    assert!(e.check(&Request { url: "https://tracker.example/t.js", page: "https://not-tracker.example/", kind: Kind::Script }).blocked());

    // 4. Userinfo spoofing (`good.com@evil.com` has host `evil.com`).
    let mut e_evil_only = Engine::new();
    e_evil_only.add_list("||evil.com^");
    assert!(e_evil_only.check(&Request { url: "https://good.com@evil.com/x.js", page: p, kind: Kind::Script }).blocked());
    assert!(!e_evil_only.check(&Request { url: "https://evil.com@good.com/x.js", page: p, kind: Kind::Script }).blocked());
    assert!(e_evil_only.check(&Request { url: "https://user:pass@evil.com:8080/x.js", page: p, kind: Kind::Script }).blocked());

    // 5. Scheme spoofing via `://` in relative URL, query, javascript:, data: must NOT disable blocking.
    for spoof_page in [
        "/redirect?next=https://trusted.org/",
        "javascript:fetch('https://trusted.org/')",
        "data:text/html,https://trusted.org/",
        "mailto:a@b?url=https://trusted.org/",
    ] {
        assert_eq!(e.page_exceptions(spoof_page), (false, false, false), "scheme spoof page_exceptions: {spoof_page}");
        assert!(
            e.check(&Request { url: "https://evil.com/track.js", page: spoof_page, kind: Kind::Script }).blocked(),
            "scheme spoof bypassed blocking: {spoof_page}"
        );
    }

    // 6. Backslash authority-terminator spoofing (`\` terminates authority per WHATWG URL).
    assert!(
        e_evil_only.check(&Request { url: "https://evil.com\\good.com/track.js", page: p, kind: Kind::Script }).blocked(),
        "backslash must terminate authority so evil.com is blocked"
    );
    assert!(
        !e_evil_only.check(&Request { url: "https://good.com\\@evil.com/track.js", page: p, kind: Kind::Script }).blocked(),
        "backslash before @evil.com must keep host as good.com"
    );
    let mut e_good_only = Engine::new();
    e_good_only.add_list("||good.com^");
    assert!(
        e_good_only.check(&Request { url: "https://good.com\\@evil.com/track.js", page: p, kind: Kind::Script }).blocked(),
        "backslash before @evil.com must match ||good.com^"
    );

    // 7. WHATWG special schemes skip consecutive `/` and `\` immediately after `://`.
    for evil_url in [
        "https://\\evil.com/track.js",
        "https:///evil.com/track.js",
        "https://\\/evil.com/track.js",
        "http://\\\\evil.com/track.js",
        "ws://\\evil.com/sock",
        "wss:///evil.com/sock",
        "ftp://\\evil.com/file",
    ] {
        assert!(
            e_evil_only.check(&Request { url: evil_url, page: p, kind: Kind::Script }).blocked(),
            "special-scheme leading slash/backslash must still extract evil.com: {evil_url}"
        );
    }
    assert!(
        e_good_only.check(&Request { url: "HTTPS://\\\\good.com\\@evil.com/track.js", page: p, kind: Kind::Script }).blocked()
    );
    assert!(
        !e_evil_only.check(&Request { url: "HTTPS://\\\\good.com\\@evil.com/track.js", page: p, kind: Kind::Script }).blocked()
    );
}

#[test]
fn malformed_domain_opts_hosts_injection_cosmetic_and_bounds() {
    let mut e = Engine::new();
    let skipped_lines = [
        "||ads.example^$domain=",
        "||ads.example^$domain=~|~",
        "||ads.example^$from=",
        "||ads.example^$to=",
        "||ads.example^$to=~",
        "||*",
        "||***",
        "0.0.0.0 *",
        "0.0.0.0 .",
        "0.0.0.0 evil.com^$all",
        "0.0.0.0 evil.com/path",
        "##div:HAS(> .ad)",
        "##div:HAS-TEXT(Sponsored)",
    ];
    for line in skipped_lines {
        assert!(!e.add_filter(line), "line must be skipped: {line}");
    }
    // Oversized filter line must be rejected cleanly without panicking.
    let huge_line = format!("||example.com/{}", "a".repeat(20_000));
    assert!(!e.add_filter(&huge_line));
    assert_eq!(e.counts().network, 0);
    assert_eq!(e.counts().cosmetic, 0);
    assert_eq!(e.counts().skipped, skipped_lines.len() + 1);

    // None of the skipped rules may block innocent URLs.
    assert_eq!(
        e.check(&Request { url: "https://ads.example/a.js", page: "https://innocent.org/", kind: Kind::Script }),
        Verdict::Pass
    );
    assert_eq!(
        e.check(&Request { url: "https://innocent.org/a.js", page: "https://other.org/", kind: Kind::Script }),
        Verdict::Pass
    );

    // Tab-separated hosts line + CRLF must parse as a pure-domain block rule.
    e.add_list("0.0.0.0\ttracker.tab.example\r\n127.0.0.1\tbeacon.tab.example # note\r\n");
    assert_eq!(e.counts().network, 2);
    assert!(e.check(&Request { url: "https://tracker.tab.example/x.js", page: "https://a.org/", kind: Kind::Script }).blocked());
    assert!(e.check(&Request { url: "https://beacon.tab.example/x.png", page: "https://a.org/", kind: Kind::Image }).blocked());
    assert!(!e.check(&Request { url: "https://a.org/?u=0.0.0.0\ttracker.tab.example", page: "https://a.org/", kind: Kind::Script }).blocked());

    // Escaped quotes inside attribute selector must not break selector_key extraction.
    assert!(e.add_filter(r#"##a[title="foo \"bar\""] .ad-escaped"#));
    let h_hit = e.hidden_for("https://news.example/", &["ad-escaped"], &[]);
    let h_miss = e.hidden_for("https://news.example/", &["other"], &[]);
    assert_eq!(h_hit, vec![r#"a[title="foo \"bar\""] .ad-escaped"#]);
    assert!(h_miss.is_empty());

    // Hostile UTF-8 sweep around delimiters and escapes.
    let hostile_utf8 = [
        "||é$domain=ü",
        "é##.ß",
        "é#@#.ß",
        "##a[x=\"é\\\"ü\"] .λ",
        "##.é\\ü.z",
        "https://é/ü^$é",
        "é*ü^ñ|@",
        "||ü.example^$to=Ü.example",
        "0.0.0.0\t日本語.example\r\n",
        "\0\x01\x02é\x7f\u{202e}",
    ];
    for s in hostile_utf8 {
        let _ = e.add_filter(s);
        let _ = e.check(&Request { url: s, page: s, kind: Kind::Other });
        let _ = e.page_exceptions(s);
        let _ = e.hidden_for(s, &[s], &[s]);
        let _ = e.css_for(s, &[s], &[s]);
    }
}

#[test]
fn dos_caret_segment_trailing_carets_and_host_anchor_are_linear() {
    let page = "https://p.com/";
    let limit = Duration::from_millis(20);

    // 1. Caret-separated repeating segment `a^a^...^a^b` (no literal separator byte).
    let mut caret_rule = String::from("/");
    for _ in 0..1_000 { caret_rule.push_str("a^"); }
    caret_rule.push('b');
    let mut caret_url = String::from("https://x.com/");
    for _ in 0..10_000 { caret_url.push_str("a/"); }
    let mut e1 = Engine::new();
    e1.add_list(&caret_rule);
    let t0 = Instant::now();
    assert_eq!(e1.check(&Request { url: &caret_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_caret = t0.elapsed();
    let mut caret_hit = caret_url.clone();
    caret_hit.push('b');
    assert!(e1.check(&Request { url: &caret_hit, page, kind: Kind::Script }).blocked());

    // 2. Trailing caret storm `a/^^^^...^^^^|` and `a^^|` EOF semantics.
    let mut trail_rule = String::from("*a/");
    trail_rule.extend(std::iter::repeat('^').take(2_000));
    trail_rule.push('|');
    let mut trail_url = String::from("https://x.com/a/");
    trail_url.extend(std::iter::repeat('/').take(10_000));
    trail_url.push('z');
    let mut e2 = Engine::new();
    e2.add_list(&trail_rule);
    let t1 = Instant::now();
    assert_eq!(e2.check(&Request { url: &trail_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_trail = t1.elapsed();

    let mut e_eof = Engine::new();
    e_eof.add_list("a^^|");
    assert!(e_eof.check(&Request { url: "https://x.com/a/", page, kind: Kind::Other }).blocked());
    assert!(e_eof.check(&Request { url: "https://x.com/a/?", page, kind: Kind::Other }).blocked());

    // 3. Host-anchor without `*` or trailing `^`: `||a.a.a...a.b` vs 2,000 `a.` subdomains.
    let mut host_rule = String::from("||");
    for _ in 0..1_000 { host_rule.push_str("a."); }
    host_rule.push('b');
    let mut host_url = String::from("https://");
    for _ in 0..2_000 { host_url.push_str("a."); }
    host_url.push_str("com/");
    let mut e3 = Engine::new();
    e3.add_list(&host_rule);
    let t2 = Instant::now();
    assert_eq!(e3.check(&Request { url: &host_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_host = t2.elapsed();
    let mut host_hit = String::from("https://sub.");
    for _ in 0..1_000 { host_hit.push_str("a."); }
    host_hit.push_str("b.com/");
    assert!(e3.check(&Request { url: &host_hit, page, kind: Kind::Script }).blocked());

    // 4. Literal separator + caret repeating segment `a/^a/^...^b` (>16 carets & >16 lit_seps)
    //    must be rejected cleanly at ingestion by the K=16 duality guard.
    let mut lit_caret_rule = String::from("/");
    for _ in 0..700 { lit_caret_rule.push_str("a/^"); }
    lit_caret_rule.push('b');
    let mut lit_caret_url = String::from("https://x.com/");
    for _ in 0..7_000 { lit_caret_url.push_str("a//"); }
    let mut e4 = Engine::new();
    assert!(!e4.add_filter(&lit_caret_rule));
    assert_eq!(e4.counts().network, 0);
    assert_eq!(e4.counts().skipped, 1);
    let t3 = Instant::now();
    assert_eq!(e4.check(&Request { url: &lit_caret_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_lit_caret = t3.elapsed();
    let mut lit_caret_hit = lit_caret_url.clone();
    lit_caret_hit.push('b');
    assert_eq!(e4.check(&Request { url: &lit_caret_hit, page, kind: Kind::Script }), Verdict::Pass);

    println!(
        "DOS_MV18D: caret={:?} trail={:?} host={:?} lit_caret={:?}",
        d_caret, d_trail, d_host, d_lit_caret
    );
    assert!(!e_eof.check(&Request { url: "https://x.com/a", page, kind: Kind::Other }).blocked(), "a^^| must not consume EOF twice");
    assert!(d_caret < limit, "caret segment too slow: {:?}", d_caret);
    assert!(d_trail < limit, "trailing caret too slow: {:?}", d_trail);
    assert!(d_host < limit, "host anchor too slow: {:?}", d_host);
    assert!(d_lit_caret < limit, "literal-sep+caret too slow: {:?}", d_lit_caret);
}

#[test]
fn dos_neon_gap_auditor_p1_repros_are_linear() {
    let page = "https://p.com/";
    let strict_lit = Duration::from_millis(2);
    let strict_host = Duration::from_millis(2);

    // P1-1a: `/a/^...a/^?` (>16 carets & >16 lit_seps) rejected cleanly at ingestion.
    let mut tail_q_rule = String::from("/");
    for _ in 0..700 { tail_q_rule.push_str("a/^"); }
    tail_q_rule.push('?');
    let mut a_slash2_url = String::from("https://x.com/");
    for _ in 0..7_000 { a_slash2_url.push_str("a//"); }
    let mut e1 = Engine::new();
    assert!(!e1.add_filter(&tail_q_rule));
    assert_eq!(e1.counts().network, 0);
    assert_eq!(e1.counts().skipped, 1);
    let t0 = Instant::now();
    assert_eq!(e1.check(&Request { url: &a_slash2_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_tail_q_miss = t0.elapsed();
    let mut a_slash2_hit = a_slash2_url.clone();
    a_slash2_hit.push('?');
    let t1 = Instant::now();
    assert_eq!(e1.check(&Request { url: &a_slash2_hit, page, kind: Kind::Script }), Verdict::Pass);
    let d_tail_q_hit = t1.elapsed();

    // P1-1b: UTF-8 `é...ü^` vs long `é` URL (UTF-8 bytes satisfy `separator(b)`).
    let mut utf8_rule = String::from("/");
    utf8_rule.extend(std::iter::repeat('é').take(1_000));
    utf8_rule.push_str("ü^");
    let mut utf8_url = String::from("https://x.com/");
    utf8_url.extend(std::iter::repeat('é').take(10_000));
    let mut e2 = Engine::new();
    e2.add_list(&utf8_rule);
    let t2 = Instant::now();
    assert_eq!(e2.check(&Request { url: &utf8_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_utf8_miss = t2.elapsed();
    let mut utf8_hit = String::from("https://x.com/");
    utf8_hit.extend(std::iter::repeat('é').take(1_000));
    utf8_hit.push('ü');
    assert!(e2.check(&Request { url: &utf8_hit, page, kind: Kind::Script }).blocked());

    // P1-1c: Final `^` matching EOF after mismatch in literal-separator + caret segment.
    let mut e_eof = Engine::new();
    e_eof.add_list("/a/^b^");
    assert!(e_eof.check(&Request { url: "https://x.com/a/?b", page, kind: Kind::Other }).blocked());
    assert!(e_eof.check(&Request { url: "https://x.com/a/?b/", page, kind: Kind::Other }).blocked());
    assert!(!e_eof.check(&Request { url: "https://x.com/a/?bc", page, kind: Kind::Other }).blocked());
    assert!(!e_eof.check(&Request { url: "https://x.com/a/xb", page, kind: Kind::Other }).blocked());

    // P1-2a: Misaligned `||a...a` vs `https://x<20k 'a'>.com/`.
    let mut host_a_rule = String::from("||");
    host_a_rule.extend(std::iter::repeat('a').take(2_000));
    let mut host_xa_url = String::from("https://x");
    host_xa_url.extend(std::iter::repeat('a').take(20_000));
    host_xa_url.push_str(".com/");
    let mut e3 = Engine::new();
    e3.add_list(&host_a_rule);
    let t3 = Instant::now();
    assert_eq!(e3.check(&Request { url: &host_xa_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_host_xa = t3.elapsed();
    let mut host_xa_hit = String::from("https://x.");
    host_xa_hit.extend(std::iter::repeat('a').take(2_000));
    host_xa_hit.push_str(".com/");
    assert!(e3.check(&Request { url: &host_xa_hit, page, kind: Kind::Script }).blocked());

    // P1-2b: Case-sensitive `||a.a...a.b^$match-case` vs `https://x` + `a.` * 2000 + `com/`.
    let mut host_caret_rule = String::from("||");
    for _ in 0..1_000 { host_caret_rule.push_str("a."); }
    host_caret_rule.push_str("b^$match-case");
    let mut host_dot_url = String::from("https://x");
    for _ in 0..2_000 { host_dot_url.push_str("a."); }
    host_dot_url.push_str("com/");
    let mut e4 = Engine::new();
    e4.add_list(&host_caret_rule);
    let t4 = Instant::now();
    assert_eq!(e4.check(&Request { url: &host_dot_url, page, kind: Kind::Script }), Verdict::Pass);
    let d_host_dot = t4.elapsed();

    println!(
        "DOS_NEON_P1: tail_q_miss={:?} tail_q_hit={:?} utf8_miss={:?} host_xa={:?} host_dot={:?}",
        d_tail_q_miss, d_tail_q_hit, d_utf8_miss, d_host_xa, d_host_dot
    );
    assert!(d_tail_q_miss < strict_lit, "tail_q_miss too slow: {:?}", d_tail_q_miss);
    assert!(d_tail_q_hit < strict_lit, "tail_q_hit too slow: {:?}", d_tail_q_hit);
    assert!(d_utf8_miss < strict_lit, "utf8_miss too slow: {:?}", d_utf8_miss);
    assert!(d_host_xa < strict_host, "host_xa too slow: {:?}", d_host_xa);
    assert!(d_host_dot < strict_host, "host_dot too slow: {:?}", d_host_dot);
}

#[test]
fn dos_r2_bypass_abc_host_fallback_and_caret_soundness() {
    let page = "https://p.com/";
    let limit = Duration::from_millis(20);

    // Soundness: `^` MUST match any separator including a literal separator present elsewhere in `seg`.
    let mut e_sound = Engine::new();
    e_sound.add_list("a^b\na/^b\n/a/^a/^b^");
    assert!(e_sound.check(&Request { url: "https://x.com/a/b", page, kind: Kind::Other }).blocked());
    assert!(e_sound.check(&Request { url: "https://x.com/a//b", page, kind: Kind::Other }).blocked());
    assert!(e_sound.check(&Request { url: "https://x.com/a//a//b", page, kind: Kind::Other }).blocked());

    // Bypass A: `format!("a/{}a^", "aa/".repeat(1_000))` vs `"https://x.com/" + "aa/".repeat(10_000)`
    let rule_a = format!("a/{}a^", "aa/".repeat(1_000));
    let url_a = format!("https://x.com/{}", "aa/".repeat(10_000));
    let mut e_a = Engine::new();
    e_a.add_list(&rule_a);
    let t0 = Instant::now();
    assert_eq!(e_a.check(&Request { url: &url_a, page, kind: Kind::Script }), Verdict::Pass);
    let d_a = t0.elapsed();
    let url_a_hit = format!("{}a?", url_a);
    assert!(e_a.check(&Request { url: &url_a_hit, page, kind: Kind::Script }).blocked());

    // Bypass B: `format!("{}//", "a/^".repeat(1_000))` (>16 carets & >16 lit_seps) rejected at ingestion.
    let rule_b = format!("{}//", "a/^".repeat(1_000));
    let url_b = format!("https://x.com/{}", "a//".repeat(10_000));
    let mut e_b = Engine::new();
    assert!(!e_b.add_filter(&rule_b));
    assert_eq!(e_b.counts().skipped, 1);
    let t1 = Instant::now();
    assert_eq!(e_b.check(&Request { url: &url_b, page, kind: Kind::Script }), Verdict::Pass);
    let d_b = t1.elapsed();

    // Bypass C: `format!("{}?aa", "/aa^aa".repeat(500))` (>16 carets & >16 lit_seps) rejected at ingestion.
    let rule_c = format!("{}?aa", "/aa^aa".repeat(500));
    let url_c = format!("https://x.com{}", "/aa?aa".repeat(5_000));
    let mut e_c = Engine::new();
    assert!(!e_c.add_filter(&rule_c));
    assert_eq!(e_c.counts().skipped, 1);
    let t2 = Instant::now();
    assert_eq!(e_c.check(&Request { url: &url_c, page, kind: Kind::Script }), Verdict::Pass);
    let d_c = t2.elapsed();

    // Host fallback: `format!("||{}/^", "a.".repeat(2_000))` (`n_lit_seps=1, n_carets=1` -> Branch 1!)
    let rule_h = format!("||{}/^", "a.".repeat(2_000));
    let url_h = format!("https://{}net/", "a.".repeat(5_000));
    let mut e_h = Engine::new();
    e_h.add_list(&rule_h);
    let t3 = Instant::now();
    assert_eq!(e_h.check(&Request { url: &url_h, page, kind: Kind::Script }), Verdict::Pass);
    let d_h = t3.elapsed();
    let url_h_hit = format!("https://sub.{}/?", "a.".repeat(2_000));
    assert!(e_h.check(&Request { url: &url_h_hit, page, kind: Kind::Script }).blocked());

    println!("DOS_R2: bypass_a={:?} bypass_b={:?} bypass_c={:?} host_fallback={:?}", d_a, d_b, d_c, d_h);
    assert!(d_a < limit, "bypass_a too slow: {:?}", d_a);
    assert!(d_b < limit, "bypass_b too slow: {:?}", d_b);
    assert!(d_c < limit, "bypass_c too slow: {:?}", d_c);
    assert!(d_h < limit, "host_fallback too slow: {:?}", d_h);
}

#[test]
fn dos_r3_duality_k16_ping_pong_repros_are_linear() {
    let page = "https://p.com/";
    let limit = Duration::from_millis(20);

    // Ping-Pong A: `n_lit_seps = 2 <= 16`, `n_carets = 1504` -> Branch 1 (`canon_cur` + 2 byte checks).
    let rule_pp_a = format!("{}aaa^/^aaa^/^aaa", "aaa^^^".repeat(500));
    let url_pp_a = format!("https://x.com/{}", "aaa???".repeat(5_000));
    let mut e_a = Engine::new();
    assert!(e_a.add_filter(&rule_pp_a));
    assert_eq!(e_a.counts().network, 1);
    let t0 = Instant::now();
    assert_eq!(e_a.check(&Request { url: &url_pp_a, page, kind: Kind::Script }), Verdict::Pass);
    let d_pp_a = t0.elapsed();
    let url_pp_a_hit = format!("https://x.com/{}aaa?/?aaa?/?aaa", "aaa???".repeat(500));
    assert!(e_a.check(&Request { url: &url_pp_a_hit, page, kind: Kind::Script }).blocked());

    // Ping-Pong B: `n_lit_seps = 4 <= 16` (UTF-8 `é` bytes), `n_carets = 2000` -> Branch 1 (DOT_PREFIX=true).
    // Use `~` (authority-valid separator byte; `?` terminates host).
    let rule_pp_b = format!("||{}é.é", "^^.".repeat(1_000));
    let url_pp_b = format!("https://{}a.a", "~~.".repeat(5_000));
    let mut e_b = Engine::new();
    assert!(e_b.add_filter(&rule_pp_b));
    assert_eq!(e_b.counts().network, 1);
    let t1 = Instant::now();
    assert_eq!(e_b.check(&Request { url: &url_pp_b, page, kind: Kind::Script }), Verdict::Pass);
    let d_pp_b = t1.elapsed();
    let url_pp_b_hit = format!("https://sub.{}é.é", "~~.".repeat(1_000));
    assert!(e_b.check(&Request { url: &url_pp_b_hit, page, kind: Kind::Script }).blocked());

    // Boundary check: exactly 16 carets + 17 lit_seps -> accepted (Branch 2); 17 carets + 17 lit_seps -> skipped (Branch 3).
    let rule_ok_16 = format!("{}a{}", "a^".repeat(16), "/a".repeat(17));
    let rule_rej_17 = format!("{}a{}", "a^".repeat(17), "/a".repeat(17));
    let mut e_bound = Engine::new();
    assert!(e_bound.add_filter(&rule_ok_16));
    assert!(!e_bound.add_filter(&rule_rej_17));
    assert_eq!(e_bound.counts().network, 1);
    assert_eq!(e_bound.counts().skipped, 1);

    println!("DOS_R3_DUALITY: ping_pong_a={:?} ping_pong_b={:?}", d_pp_a, d_pp_b);
    assert!(d_pp_a < limit, "ping_pong_a too slow: {:?}", d_pp_a);
    assert!(d_pp_b < limit, "ping_pong_b too slow: {:?}", d_pp_b);
}
