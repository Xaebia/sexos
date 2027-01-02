// SPDX-License-Identifier: GPL-3.0-only
//! Correctness, security, adversarial edge-case, and `--release` microbenchmark suite
//! for `sex_web::spa_navigation` and `sex_web::collar_web_permissions`.

use std::collections::VecDeque;
use std::hint::black_box;
use std::time::{Duration, Instant};

use sex_web::collar_web_permissions::{
    is_secure_context, normalize_origin, AuditAction, CollarWebPermissionsBroker, DenyReason,
    GrantScope, MediaStreamKind, PermissionAuditRing, PermissionDecision, PermissionState,
    StreamStartError, StreamState, TabVisibility, TokenError, WebPermission,
};
use sex_web::spa_navigation::{
    BfCache, BfCacheSignals, BfCacheSnapshot, HistoryBehavior, HistoryState, NavError,
    NavigateOptions, NavigationController, NavigationOutcome, Origin, ParsedUrl, ScrollPosition,
    SessionHistory, UrlPattern, UrlPatternRouter,
};

// ===========================================================================
// SPA Navigation: Correctness, Security & Adversarial Edge-Case Tests
// ===========================================================================

#[test]
fn spa_url_edge_cases_and_spoofing_defense() {
    // Reject empty / malformed / spoofing URLs
    let bad_urls = [
        "",
        "   ",
        "no-scheme/path",
        "1http://example.com/",
        "ht!tp://example.com/",
        "https:///missing-host",
        "https://user@/empty-host-after-userinfo",
        "https://:443/empty-host",
        "https://example.com:80:443/double-colon",
        "https://example.com:99999/port-overflow",
        "https://example.com:80a/bad-port",
        "https://good.com evil.com/space-in-host",
        "https://good.com\r\n",
        "https://good.com\r\n/crlf",
        "https://good.com\0/nul",
        "https://good.com\\@evil.com/backslash",
        "https://[]/empty-ipv6",
        "https://[::1/unclosed-ipv6",
        "https://[::1]trailing/bad-ipv6",
        "https://[zzzz]/invalid-ipv6-hex",
        "https://exa[mple.com/stray-bracket",
    ];
    for u in bad_urls {
        assert!(
            matches!(ParsedUrl::parse_absolute(u), Err(NavError::SyntaxError(_))),
            "expected SyntaxError for malformed URL: {:?}",
            u
        );
    }

    // Default port canonicalization & case normalization
    let a = ParsedUrl::parse_absolute("HTTPS://APP.EXAMPLE.COM:443/v1/items?k=1#top").unwrap();
    let b = ParsedUrl::parse_absolute("https://app.example.com/v1/items?k=1#top").unwrap();
    assert_eq!(a.origin, b.origin);
    assert!(a.origin.is_same_origin(&b.origin));
    assert_eq!(a.serialize(), "https://app.example.com/v1/items?k=1#top");

    // Non-default port preserved & distinct origin
    let c = ParsedUrl::parse_absolute("https://app.example.com:8443/v1/items").unwrap();
    assert!(!a.origin.is_same_origin(&c.origin));
    assert_eq!(c.serialize(), "https://app.example.com:8443/v1/items");

    // IPv6 host + port handling
    let v6 = ParsedUrl::parse_absolute("http://[::1]:80/api").unwrap();
    let v6_def = ParsedUrl::parse_absolute("http://[::1]/api").unwrap();
    assert!(v6.origin.is_same_origin(&v6_def.origin));
    assert_eq!(v6.serialize(), "http://[::1]/api");

    // file:// produces opaque origin (never same-origin with itself)
    let f = ParsedUrl::parse_absolute("file:///tmp/index.html").unwrap();
    assert_eq!(f.origin, Origin::Opaque);
    assert!(!f.origin.is_same_origin(&f.origin));

    // Dot-segment clamping at root + deep path (> 32 segments exercises heap spillover)
    let deep_in = format!(
        "/{}/../../tail/./end/",
        (0..45).map(|i| format!("s{}", i)).collect::<Vec<_>>().join("/")
    );
    let resolved_deep = b.resolve(&deep_in).unwrap();
    assert!(resolved_deep.path.starts_with("/s0/s1/"));
    assert!(resolved_deep.path.ends_with("/s42/tail/end/"));
    assert!(!resolved_deep.path.contains("/./"));
    assert!(!resolved_deep.path.contains("/../"));

    let root_clamp = b.resolve("/../../../../../../secret").unwrap();
    assert_eq!(root_clamp.path, "/secret");

    // Protocol-relative resolution inherits scheme without format! corruption
    let proto_rel = b.resolve("//CDN.EXAMPLE.COM:443/js/app.js").unwrap();
    assert_eq!(proto_rel.serialize(), "https://cdn.example.com/js/app.js");
    assert!(!b.origin.is_same_origin(&proto_rel.origin));
}

#[test]
fn spa_url_pattern_matching_and_router_parity() {
    let mut router = UrlPatternRouter::new();
    let mut linear: Vec<(UrlPattern, usize)> = Vec::new();

    let specs = [
        "/",
        "/login",
        "/settings/profile",
        "/users/:id",
        "/users/:id/posts/:post_id?",
        "/assets/chunk-*.js",
        "/files/**",
        "https://*.tenant.example.com/dashboard/:tab",
        "https://admin.example.com:8443/audit/**",
        "/:org/repos/:repo/blob/**",
        "/**",
    ];
    for (i, pat_str) in specs.iter().enumerate() {
        let compiled = UrlPattern::compile(pat_str).unwrap();
        linear.push((compiled.clone(), i));
        router.add_compiled(compiled, i);
    }

    // Add 100 more static & segment-indexed routes to test index scaling
    for i in 0..50usize {
        let s = format!("/svc-{}/v1/health", i);
        let c = UrlPattern::compile(&s).unwrap();
        linear.push((c.clone(), 100 + i));
        router.add_compiled(c, 100 + i);

        let d = format!("/svc-{}/v1/items/:item_id", i);
        let cd = UrlPattern::compile(&d).unwrap();
        linear.push((cd.clone(), 200 + i));
        router.add_compiled(cd, 200 + i);
    }

    let test_urls = [
        "https://app.example.com/",
        "https://app.example.com/login",
        "https://app.example.com/login/",
        "https://app.example.com/settings/profile",
        "https://app.example.com/users/42",
        "https://app.example.com/users/42/posts",
        "https://app.example.com/users/42/posts/99",
        "https://app.example.com/assets/chunk-main-abc123.js",
        "https://app.example.com/files/a/b/c/d.txt",
        "https://acme.tenant.example.com/dashboard/billing",
        "https://tenant.example.com/dashboard/billing",
        "https://admin.example.com:8443/audit/2027/01",
        "https://admin.example.com/audit/2027/01",
        "https://app.example.com/xaebia/repos/sexos/blob/master/README.md",
        "https://app.example.com/svc-37/v1/health",
        "https://app.example.com/svc-37/v1/items/9001",
        "https://app.example.com/unknown/deep/path",
    ];

    for raw in test_urls {
        let url = ParsedUrl::parse_absolute(raw).unwrap();
        let indexed = router.match_url(&url).copied();
        let brute = linear.iter().find(|(p, _)| p.matches_url(&url)).map(|(_, id)| *id);
        assert_eq!(indexed, brute, "router parity mismatch for {}", raw);
    }

    // Verify borrowed parameter extraction & query-string stripping on patterns
    let pat = UrlPattern::compile("/users/:uid/posts/:pid?").unwrap();
    let caps_both = pat.exec_path("/users/alice/posts/77").unwrap();
    assert_eq!(caps_both, vec![("uid", "alice"), ("pid", "77")]);
    let caps_opt = pat.exec_path("/users/alice/posts").unwrap();
    assert_eq!(caps_opt, vec![("uid", "alice")]);
    let pat_with_query = UrlPattern::compile("/search/:term?foo=bar").unwrap();
    assert_eq!(pat_with_query.exec_path("/search/rust").unwrap(), vec![("term", "rust")]);
    let mid_opt = UrlPattern::compile("/users/:id?/profile").unwrap();
    assert_eq!(mid_opt.exec_path("/users/profile").unwrap(), vec![]);
    assert_eq!(mid_opt.exec_path("/users/42/profile").unwrap(), vec![("id", "42")]);

    // Reject invalid patterns
    assert!(UrlPattern::compile("").is_err());
    assert!(UrlPattern::compile("relative/no-slash").is_err());
    assert!(UrlPattern::compile("/users/:").is_err());
}

#[test]
fn spa_url_pattern_redos_immunity() {
    // Pathological inline glob: 16 stars followed by mismatching 'b' against 512 'a's + 'c'
    let glob_pat = UrlPattern::compile("/a*a*a*a*a*a*a*a*a*a*a*a*a*a*a*a*b").unwrap();
    let mut bad_txt = String::from("/");
    for _ in 0..512 {
        bad_txt.push('a');
    }
    bad_txt.push('c');
    assert!(!glob_pat.matches_path(&bad_txt));

    let mut good_txt = String::from("/");
    for _ in 0..512 {
        good_txt.push('a');
    }
    good_txt.push('b');
    assert!(glob_pat.matches_path(&good_txt));

    // Pathological multi-segment wildcard: repeated ** with non-matching tail over 48 segments
    let multi_pat = UrlPattern::compile("/**/**/**/**/**/x/**/**/y/**/**/target").unwrap();
    let deep_miss = format!("/{}", (0..48).map(|_| "x").collect::<Vec<_>>().join("/"));
    assert!(!multi_pat.matches_path(&deep_miss));
    let deep_hit = format!("{}/y/z/target", deep_miss);
    assert!(multi_pat.matches_path(&deep_hit));
}

#[test]
fn spa_history_key_lookup_after_truncation_and_delta_overflow() {
    let mut hist = SessionHistory::new("https://app.example.com/0").unwrap();
    let mut dropped_keys = Vec::new();

    for i in 1..=60usize {
        hist.push_state(HistoryState::Int(i as i64), Some(&format!("/{}", i))).unwrap();
    }
    // Jump back and truncate 3 times to create multiple gaps in keys
    hist.go(-25).unwrap();
    for e in &hist.entries()[hist.current_index() + 1..] {
        dropped_keys.push(e.key);
    }
    for i in 100..=115usize {
        hist.push_state(HistoryState::Int(i as i64), Some(&format!("/b/{}", i))).unwrap();
    }
    hist.go(-10).unwrap();
    for e in &hist.entries()[hist.current_index() + 1..] {
        dropped_keys.push(e.key);
    }
    for i in 200..=210usize {
        hist.push_state(HistoryState::Int(i as i64), Some(&format!("/c/{}", i))).unwrap();
    }

    // Verify O(1)/O(log N) index_of_key matches brute-force for every live & dropped key
    for (expected_idx, entry) in hist.entries().iter().enumerate() {
        assert_eq!(hist.index_of_key(entry.key), Some(expected_idx));
    }
    for k in dropped_keys {
        assert_eq!(hist.index_of_key(k), None);
    }
    assert_eq!(hist.index_of_key(0), None);
    assert_eq!(hist.index_of_key(u64::MAX), None);

    // Overflow deltas safely return None
    assert!(hist.go(isize::MIN).is_none());
    assert!(hist.go(isize::MAX).is_none());
    assert!(hist.go(0).is_none());
}

#[test]
fn spa_bfcache_lru_model_parity_and_quote_aware_cache_control() {
    // Quote-aware RFC 9111 Cache-Control no-store parsing
    assert!(!BfCacheSignals::header_has_no_store("public, ext=\"foo, no-store\", max-age=60"));
    assert!(!BfCacheSignals::header_has_no_store("private=\"no-store\", max-age=0"));
    assert!(BfCacheSignals::header_has_no_store("public, ext=\"a\\\"b\", No-Store"));
    assert!(BfCacheSignals::header_has_no_store("no-cache, no-store, must-revalidate"));

    // Reference LRU VecDeque model (front = LRU, back = MRU)
    let cap = 5usize;
    let mut cache = BfCache::with_limits(cap, 5 * 100);
    let mut model: VecDeque<u64> = VecDeque::new();
    let clean = BfCacheSignals::clean();

    for step in 1..=80u64 {
        let id = (step * 7) % 13 + 1;
        match step % 4 {
            0 => {
                // Touch
                let got = cache.peek_mut_touch(id).is_some();
                let pos = model.iter().position(|&x| x == id);
                assert_eq!(got, pos.is_some());
                if let Some(p) = pos {
                    let v = model.remove(p).unwrap();
                    model.push_back(v);
                }
            }
            1 => {
                // Restore
                let got = cache.restore(id).is_some();
                let pos = model.iter().position(|&x| x == id);
                assert_eq!(got, pos.is_some());
                if let Some(p) = pos {
                    model.remove(p);
                }
            }
            _ => {
                // Store (possibly overwriting existing id)
                let snap = BfCacheSnapshot::new(
                    id,
                    id,
                    format!("https://site.test/{}", id),
                    vec![0u8; 100],
                    ScrollPosition::ZERO,
                );
                let evicted = cache.store(snap, &clean).unwrap();
                if let Some(p) = model.iter().position(|&x| x == id) {
                    model.remove(p);
                }
                let mut exp_evicted = Vec::new();
                while model.len() >= cap {
                    exp_evicted.push(model.pop_front().unwrap());
                }
                model.push_back(id);
                assert_eq!(evicted, exp_evicted, "LRU eviction mismatch at step {}", step);
            }
        }
        assert_eq!(cache.len(), model.len());
        assert_eq!(cache.total_bytes(), model.len() * 100);
        for &m_id in &model {
            assert!(cache.contains(m_id));
        }
    }
}

// ===========================================================================
// Collar Web Permissions: Security, Crypto Parity & Edge-Case Tests
// ===========================================================================

#[test]
fn perms_origin_canonicalization_port_normalization_and_spoofing() {
    // Default port canonicalization prevents Deny bypass via :443 / :80 / :0443 / trailing ':'
    assert_eq!(normalize_origin("HTTPS://Example.COM:443/path?x=1#h"), "https://example.com");
    assert_eq!(normalize_origin("https://example.com:0443/"), "https://example.com");
    assert_eq!(normalize_origin("https://example.com:/"), "https://example.com");
    assert_eq!(normalize_origin("HTTP://LOCALHOST:80/app"), "http://localhost");
    assert_eq!(normalize_origin("http://[::1]:80/app"), "http://[::1]");
    assert_eq!(normalize_origin("http://[::1]:5173/app"), "http://[::1]:5173");
    assert_eq!(normalize_origin("https://example.com:8443/"), "https://example.com:8443");

    // Long origin (> 256 bytes exercises heap fallback in StackOrigin)
    let long_host = format!("https://{}.example.com:443/path", "a".repeat(260));
    let expected_long = format!("https://{}.example.com", "a".repeat(260));
    assert_eq!(normalize_origin(&long_host), expected_long);
    assert!(is_secure_context(&long_host));

    // Origin spoofing & malformed secure context rejection
    let insecure_cases = [
        "",
        "not-a-url",
        "http://example.com",
        "http://localhost.evil.com",
        "http://.localhost",
        "http://..localhost",
        "http://user@localhost:8080",
        "https://user:pass@example.com",
        "https://example.com:80:443",
        "https://example.com:99999",
        "https://example.com:abc",
        "https://good.com\\@evil.com",
        "https://good.com\r\n",
        "https://good.com evil.com",
        "https://[]",
        "https://[::1]junk",
        "ftp://example.com",
        "file:///etc/passwd",
    ];
    for c in insecure_cases {
        assert!(!is_secure_context(c), "expected insecure context for {:?}", c);
    }

    let secure_cases = [
        "https://example.com",
        "HTTPS://EXAMPLE.COM:443/x",
        "http://localhost",
        "http://LOCALHOST:8080/dev",
        "http://sub.app.localhost:3000",
        "http://127.0.0.1",
        "http://127.0.0.1:8080",
        "http://[::1]",
        "http://[::1]:5173",
    ];
    for c in secure_cases {
        assert!(is_secure_context(c), "expected secure context for {:?}", c);
    }

    // Deny bypass prevention via default port or uppercase spoofing
    let mut broker = CollarWebPermissionsBroker::new(*b"Port-Norm-Security-Test-Key-32B!");
    broker
        .set_grant("https://tracker.example.com", WebPermission::Camera, GrantScope::Deny, None, 1_000)
        .unwrap();
    assert_eq!(
        broker.query_permission("https://TRACKER.EXAMPLE.COM:443/frame", WebPermission::Camera, 1),
        PermissionState::Denied
    );
    assert_eq!(
        broker.request_permission("https://tracker.example.com:0443/", WebPermission::Camera, 1, 1_010),
        PermissionDecision::Denied(DenyReason::ExplicitlyDenied)
    );
}

#[test]
fn perms_token_ring_eviction_epoch_revocation_and_clock_edges() {
    let key = *b"Token-Ring-Epoch-Test-Key-32Byte";
    let mut broker = CollarWebPermissionsBroker::with_config(key, 10_000, 8, 16);
    let origin = "https://app.example.com";
    broker.set_grant(origin, WebPermission::Camera, GrantScope::AllowAlways, None, 1_000).unwrap();
    broker.set_grant(origin, WebPermission::Microphone, GrantScope::AllowAlways, None, 1_000).unwrap();

    // Mint 24 tokens (capacity = 16): first 8 must be evicted -> Revoked, last 16 valid
    let mut tokens = Vec::new();
    for i in 0..24u64 {
        let PermissionDecision::Granted(tok) =
            broker.request_permission(origin, WebPermission::Camera, 1, 2_000 + i)
        else {
            panic!("expected Granted");
        };
        tokens.push(tok);
    }
    for old_tok in &tokens[..8] {
        assert_eq!(
            broker.verify_token(old_tok, origin, WebPermission::Camera, 1, 2_100),
            Err(TokenError::Revoked)
        );
    }
    for live_tok in &tokens[8..] {
        assert_eq!(
            broker.verify_token(live_tok, origin, WebPermission::Camera, 1, 2_100),
            Ok(())
        );
    }

    // Tab close revokes prior tokens on tab 1, but reusing tab 1 later mints valid tokens
    broker.on_tab_closed(1, 2_200);
    assert_eq!(
        broker.verify_token(&tokens[23], origin, WebPermission::Camera, 1, 2_210),
        Err(TokenError::Revoked)
    );
    let PermissionDecision::Granted(reopened_tok) =
        broker.request_permission(origin, WebPermission::Camera, 1, 2_220)
    else {
        panic!("expected Granted after tab reopen");
    };
    assert_eq!(
        broker.verify_token(&reopened_tok, origin, WebPermission::Camera, 1, 2_230),
        Ok(())
    );

    // Camera-only shutter revokes camera tokens but NOT microphone tokens
    let PermissionDecision::Granted(mic_tok) =
        broker.request_permission(origin, WebPermission::Microphone, 2, 2_240)
    else {
        panic!("expected Granted mic token");
    };
    broker.set_camera_shutter(true, 2_250);
    broker.set_camera_shutter(false, 2_260);
    assert_eq!(
        broker.verify_token(&reopened_tok, origin, WebPermission::Camera, 1, 2_270),
        Err(TokenError::Revoked)
    );
    assert_eq!(
        broker.verify_token(&mic_tok, origin, WebPermission::Microphone, 2, 2_270),
        Ok(())
    );

    // Clock saturation / wraparound edge (now_ms == u64::MAX fails closed as Expired)
    let PermissionDecision::Granted(max_tok) =
        broker.request_permission_with_ttl(origin, WebPermission::Camera, 3, 1_000, u64::MAX)
    else {
        panic!("expected Granted");
    };
    assert_eq!(max_tok.expires_at_ms, u64::MAX);
    assert_eq!(
        broker.verify_token(&max_tok, origin, WebPermission::Camera, 3, u64::MAX),
        Err(TokenError::Expired)
    );
    assert_eq!(
        broker.verify_token(&max_tok, origin, WebPermission::Camera, 3, u64::MAX - 1),
        Err(TokenError::Expired)
    );

    // Long origin (> 200 bytes) token signing & audit hashing parity
    let long_origin = format!("https://{}.example.com", "b".repeat(210));
    broker.set_grant(&long_origin, WebPermission::Camera, GrantScope::AllowAlways, None, 3_000).unwrap();
    let PermissionDecision::Granted(long_tok) =
        broker.request_permission(&long_origin, WebPermission::Camera, 4, 3_010)
    else {
        panic!("expected Granted for long origin");
    };
    assert_eq!(
        broker.verify_token(&long_tok, &long_origin, WebPermission::Camera, 4, 3_020),
        Ok(())
    );

    // Audit ring integrity holds through heavy wraparound + long origins
    assert_eq!(broker.audit_ring().verify_chain(), Ok(()));
    assert_eq!(broker.audit_ring().len(), 8);

    // Capacity=1 audit ring wraparound edge case
    let mut tiny_ring = PermissionAuditRing::new(1);
    for i in 0..5u64 {
        tiny_ring.record(100 + i, "https://one.example.com", Some(i), Some(WebPermission::Usb), AuditAction::Prompt);
        assert_eq!(tiny_ring.len(), 1);
        assert_eq!(tiny_ring.latest().unwrap().seq, i + 1);
        assert_eq!(tiny_ring.verify_chain(), Ok(()));
    }

    // Browser close revokes streams, tokens, and session grants while keeping AllowAlways
    let PermissionDecision::Granted(stream_tok) =
        broker.request_permission(origin, WebPermission::Microphone, 2, 4_000)
    else {
        panic!("expected Granted");
    };
    let sid = broker
        .start_media_stream(origin, 2, MediaStreamKind::Microphone, Some(&stream_tok), false, 4_010)
        .unwrap();
    assert_eq!(broker.stream(sid).unwrap().state, StreamState::Active);
    broker.on_browser_close(4_100);
    assert_eq!(broker.stream(sid).unwrap().state, StreamState::Stopped);
    assert!(!broker.privacy_indicator_state().mic_active);
    assert_eq!(
        broker.verify_token(&stream_tok, origin, WebPermission::Microphone, 2, 4_110),
        Err(TokenError::Revoked)
    );
    assert_eq!(
        broker.query_permission(origin, WebPermission::Microphone, 2),
        PermissionState::Granted
    );
    assert_eq!(
        broker.start_media_stream("http://insecure.example.com", 2, MediaStreamKind::ScreenShare, None, false, 4_120),
        Err(StreamStartError::InsecureContext)
    );
    assert_eq!(broker.audit_ring().verify_chain(), Ok(()));
}

#[test]
fn spa_navigation_controller_full_lifecycle_parity() {
    let mut nav = NavigationController::new("https://app.example.com/start").unwrap();
    let k0 = nav.current_entry().key;
    // Hash-only navigation triggers SoftNavigation + hashchange event
    let h = nav.navigate("#sec1", NavigateOptions::default(), |_| {}).unwrap();
    match h {
        NavigationOutcome::SoftNavigation { entry, hashchange, .. } => {
            assert_eq!(entry.url, "https://app.example.com/start#sec1");
            let hc = hashchange.unwrap();
            assert_eq!(hc.old_hash, "");
            assert_eq!(hc.new_hash, "#sec1");
        }
        other => panic!("expected SoftNavigation, got {:?}", other),
    }
    // Auto history behavior on identical URL chooses Replace
    let same = nav
        .navigate("/start#sec1", NavigateOptions::default(), |ev| {
            ev.intercept().unwrap();
        })
        .unwrap();
    assert_eq!(nav.entries().len(), 2);
    assert!(matches!(same, NavigationOutcome::SoftNavigation { .. }));
    // Traverse back to initial key
    let back = nav.traverse_to(k0, |_| {}).unwrap();
    assert!(matches!(back, NavigationOutcome::SoftNavigation { .. }));
    assert_eq!(nav.current_entry().key, k0);
}

// ===========================================================================
// `--release` Microbenchmark Suite (run with `-- --ignored --nocapture`)
// ===========================================================================

fn bench_stats<F: FnMut()>(name: &str, warmup: usize, iters: usize, mut f: F) -> (u64, u64, u64) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    let min = samples[0];
    let p50 = samples[samples.len() / 2];
    let p99 = samples[(samples.len() * 99) / 100];
    eprintln!(
        "BENCH {:<44} min={:>8} ns  p50={:>8} ns  p99={:>8} ns",
        name, min, p50, p99
    );
    (min, p50, p99)
}

#[test]
#[ignore]
fn bench_spa_and_perms_suite() {
    // 1. SPA URL parse / resolve / serialize
    let rel_urls: Vec<String> = (0..250)
        .map(|i| match i % 5 {
            0 => format!("/app/v2/workspaces/{}/projects/{}?tab=overview&sort=asc#panel-{}", i, i * 3, i % 7),
            1 => format!("../items/{}/./details?ref={}", i, i),
            2 => format!("#section-{}", i),
            3 => format!("https://APP.EXAMPLE.COM:443/users/{}/profile?view=full", i),
            _ => format!("//app.example.com/assets/chunk-{}.js", i),
        })
        .collect();
    let base = ParsedUrl::parse_absolute("https://app.example.com/app/v2/home?init=1#top").unwrap();
    bench_stats("spa_url_parse_resolve_serialize", 5, 40, || {
        let mut acc = 0usize;
        for u in &rel_urls {
            let resolved = base.resolve(black_box(u.as_str())).unwrap();
            let s = resolved.serialize();
            acc ^= s.len();
            acc ^= usize::from(base.origin.is_same_origin(&resolved.origin));
            acc ^= usize::from(base.is_hash_only_change(&resolved));
        }
        black_box(acc);
    });

    // 2. SessionHistory push + key lookup + back/forward traversal
    let paths: Vec<String> = (0..300)
        .map(|i| format!("/workspace/doc/{}/section/{}?rev={}", i / 10, i, i % 5))
        .collect();
    let payload = HistoryState::Json(
        "{\"cursor\":1240,\"selection\":[12,48],\"panel\":\"inspector\",\"filters\":[\"a\",\"b\",\"c\"]}".to_string(),
    );
    bench_stats("spa_history_push_traverse_key_lookup", 5, 30, || {
        let mut hist = SessionHistory::new("https://app.example.com/workspace").unwrap();
        let mut keys = Vec::with_capacity(paths.len());
        for p in &paths {
            let e = hist.push_state(payload.clone(), Some(p.as_str())).unwrap();
            keys.push(e.key);
        }
        let mut acc = 0usize;
        for &k in keys.iter().rev() {
            acc ^= hist.index_of_key(black_box(k)).unwrap_or(0);
        }
        for _ in 0..100 {
            if let Some(t) = hist.back() {
                acc ^= t.to_index;
            }
        }
        for _ in 0..100 {
            if let Some(t) = hist.forward() {
                acc ^= t.to_index;
            }
        }
        let evs = hist.drain_events();
        black_box(acc ^ evs.len());
    });

    // 3. NavigationController intercept + traverse_to + BfCache
    bench_stats("spa_nav_controller_intercept_bfcache", 5, 30, || {
        let mut nav = NavigationController::with_bfcache_capacity("https://spa.example.com/home", 64).unwrap();
        let mut keys = Vec::with_capacity(150);
        keys.push(nav.current_entry().key);
        for (i, p) in paths.iter().take(150).enumerate() {
            let opts = NavigateOptions {
                state: if i % 4 == 0 { payload.clone() } else { HistoryState::Int(i as i64) },
                history: HistoryBehavior::Push,
                info: None,
                user_initiated: true,
            };
            let out = nav.navigate(p.as_str(), opts, |ev| {
                let _ = ev.intercept();
            }).unwrap();
            black_box(&out);
            keys.push(nav.current_entry().key);
        }
        for &k in keys.iter().step_by(3) {
            let out = nav.traverse_to(k, |_| {}).unwrap();
            black_box(out);
        }
        let mut cache = BfCache::with_limits(64, 16 * 1024 * 1024);
        let clean = BfCacheSignals::clean();
        for id in 1..=120u64 {
            let snap = BfCacheSnapshot::new(
                id,
                id,
                "https://spa.example.com/page",
                vec![0u8; 64],
                ScrollPosition::new(0.0, id as f64),
            );
            let _ = cache.store(snap, &clean);
            if id > 10 {
                black_box(cache.peek_mut_touch(id - 5));
            }
        }
        for id in 80..=120u64 {
            black_box(cache.restore(id));
        }
        black_box(cache.stats());
    });

    // 4. High-frequency permission queries (mixed origins, tabs, permissions)
    let key = *b"Bench-Collar-Permissions-Key-32B";
    let origins: Vec<String> = (0..100)
        .map(|i| match i % 4 {
            0 => format!("https://App-{}.Example.COM/path/to/page?q=1", i),
            1 => format!("https://service-{}.example.org/", i),
            2 => format!("http://localhost:{}", 3000 + i),
            _ => format!("http://insecure-{}.example.net/", i),
        })
        .collect();
    let perms = [
        WebPermission::Camera,
        WebPermission::Microphone,
        WebPermission::Geolocation,
        WebPermission::Notifications,
        WebPermission::ClipboardRead,
        WebPermission::Usb,
    ];
    let mut query_broker = CollarWebPermissionsBroker::new(key);
    for (i, o) in origins.iter().enumerate() {
        let p = perms[i % perms.len()];
        let scope = match i % 3 {
            0 => GrantScope::AllowAlways,
            1 => GrantScope::AllowSession,
            _ => GrantScope::Deny,
        };
        let tab = if scope == GrantScope::AllowSession { Some((i % 20) as u64 + 1) } else { None };
        let _ = query_broker.set_grant(o, p, scope, tab, 1_000 + i as u64);
    }
    bench_stats("perms_query_high_freq_5000", 5, 40, || {
        let mut acc = 0usize;
        for step in 0..5_000usize {
            let o = &origins[step % origins.len()];
            let p = perms[step % perms.len()];
            let tab = (step % 20) as u64 + 1;
            let st = query_broker.query_permission(black_box(o.as_str()), p, tab);
            acc += usize::from(st == PermissionState::Granted);
        }
        black_box(acc);
    });

    // 5. Token mint + HMAC verify + audit ring steady-state wraparound
    bench_stats("perms_mint_verify_500_steady_audit", 5, 30, || {
        let mut broker = CollarWebPermissionsBroker::new(key);
        for (i, o) in origins.iter().take(20).enumerate() {
            let _ = broker.set_grant(o, WebPermission::Camera, GrantScope::AllowAlways, None, 1_000 + i as u64);
        }
        let mut ok_count = 0usize;
        let mut now = 10_000u64;
        for i in 0..500usize {
            now += 1;
            let o = &origins[(i * 4) % 20]; // secure https origins
            let tab = (i % 10) as u64 + 1;
            if let PermissionDecision::Granted(tok) = broker.request_permission(o, WebPermission::Camera, tab, now) {
                if broker.verify_token(&tok, o, WebPermission::Camera, tab, now + 5).is_ok() {
                    ok_count += 1;
                }
                if broker.verify_token(&tok, "https://evil.example.com", WebPermission::Camera, tab, now + 6).is_err() {
                    ok_count += 1;
                }
            }
        }
        black_box(ok_count);
    });

    // 6. Lifecycle: 1500 tracked tokens + 50 streams + shutter/tab-close/LED polls
    bench_stats("perms_lifecycle_tokens_streams_shutter", 5, 25, || {
        let mut broker = CollarWebPermissionsBroker::new(key);
        let o = "https://meet.example.com";
        broker.set_grant(o, WebPermission::Camera, GrantScope::AllowAlways, None, 1_000).unwrap();
        broker.set_grant(o, WebPermission::Microphone, GrantScope::AllowAlways, None, 1_001).unwrap();
        let mut now = 2_000u64;
        let mut last_cam_tok = None;
        for i in 0..1_500u64 {
            now += 1;
            let tab = (i % 50) + 1;
            if let PermissionDecision::Granted(tok) = broker.request_permission(o, WebPermission::Camera, tab, now) {
                if i < 50 {
                    let _ = broker.start_media_stream(o, tab, MediaStreamKind::Camera, Some(&tok), false, now);
                }
                last_cam_tok = Some(tok);
            }
        }
        for sid in 1..=25u64 {
            let _ = broker.stop_media_stream(sid, now + sid);
        }
        let mut acc = 0usize;
        for _ in 0..100 {
            let led = broker.privacy_indicator_state();
            acc += led.active_origins.len() + usize::from(led.camera_active);
        }
        for tab in 1..=25u64 {
            let susp = broker.on_tab_visibility_change(tab, TabVisibility::Background, now + 100 + tab);
            acc += susp.len();
        }
        let cut = broker.set_hardware_privacy_shutter(true, now + 200);
        acc += cut.len();
        let _ = broker.set_hardware_privacy_shutter(false, now + 201);
        for tab in 26..=50u64 {
            broker.on_tab_closed(tab, now + 300 + tab);
        }
        black_box((acc, last_cam_tok, Duration::from_nanos(1)));
    });

    // 7. URLPatternRouter (200 routes) indexed vs linear scan
    let mut router = UrlPatternRouter::new();
    let mut linear = Vec::with_capacity(200);
    for i in 0..100usize {
        let s = format!("/svc-{}/v1/static", i);
        let c = UrlPattern::compile(&s).unwrap();
        linear.push((c.clone(), i * 2));
        router.add_compiled(c, i * 2);

        let d = format!("/svc-{}/v1/items/:id/details", i);
        let cd = UrlPattern::compile(&d).unwrap();
        linear.push((cd.clone(), i * 2 + 1));
        router.add_compiled(cd, i * 2 + 1);
    }
    let query_urls: Vec<ParsedUrl> = (0..200usize)
        .map(|i| {
            let path = if i % 2 == 0 {
                format!("https://app.example.com/svc-{}/v1/static", (i / 2) % 100)
            } else {
                format!("https://app.example.com/svc-{}/v1/items/{}/details", (i / 2) % 100, i * 17)
            };
            ParsedUrl::parse_absolute(&path).unwrap()
        })
        .collect();
    bench_stats("spa_url_pattern_200_routes_linear_scan", 5, 40, || {
        let mut acc = 0usize;
        for u in &query_urls {
            if let Some((_, id)) = linear.iter().find(|(p, _)| p.matches_url(black_box(u))) {
                acc += *id;
            }
        }
        black_box(acc);
    });
    bench_stats("spa_url_pattern_200_routes_indexed", 5, 40, || {
        let mut acc = 0usize;
        for u in &query_urls {
            if let Some(&id) = router.match_url(black_box(u)) {
                acc += id;
            }
        }
        black_box(acc);
    });
}
