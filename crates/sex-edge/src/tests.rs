// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive unit & integration test suite for `crates/sex-edge`.

use crate::acme::{
    compute_dns01_txt_value, compute_key_authorization, AcmeEngine, AcmeOrderState, CertEntry,
    CertStore, ChallengeKind, DEFAULT_RENEW_BEFORE_SECS,
};
use crate::coord::{
    derive_wg_public_key, AclDecision, AclPolicy, AclProto, AclRule, CidrV4, DerpNode, DerpRegion,
    PortSpec, Principal, TailnetCoordinator, TurnAction, TurnServer,
};
use crate::dns::{
    decode_doh_get_param, decode_dot_frame, encode_doh_get_param, encode_dot_frame, BlockAction,
    DnsEngine, DnsError, DnsHeader, DnsMessage, DnsOutcome, DnsRecord, RData, Rcode, RecordClass,
    RecordType, ZoneScope,
};
use crate::router::{
    AuthMode, HeaderOp, HmacShibariVerifier, HtmlCssTransform, HttpRequest, HttpResponse,
    ProtocolUpgrade, RateLimitConfig, RouteDecision, RouteRule, Router, TlsMode, UpstreamTarget,
};
use crate::EdgeEngine;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use core::net::{IpAddr, Ipv4Addr, SocketAddr};
use sex_http::tls13_trust_hsts::AlpnProtocol;
use sex_ice::stun::{self, attr, code, method, Class, Message as StunMessage};

// ============================================================================
// 1. DNS (`sexdns`) Tests
// ============================================================================

#[test]
fn dns_wire_roundtrip_all_record_types() {
    let mut msg = DnsMessage::new_query(0xBEEF, "media.narwallagram.com", RecordType::Any);
    msg.header = DnsHeader::response_for(&msg.header, true, Rcode::NoError);
    msg.answers = vec![
        DnsRecord {
            name: "media.narwallagram.com".to_string(),
            rtype: RecordType::A,
            rclass: RecordClass::In,
            ttl: 300,
            rdata: RData::A([100, 64, 0, 10]),
        },
        DnsRecord {
            name: "media.narwallagram.com".to_string(),
            rtype: RecordType::Aaaa,
            rclass: RecordClass::In,
            ttl: 300,
            rdata: RData::Aaaa([0xfd, 0x7a, 0x11, 0x5c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]),
        },
        DnsRecord {
            name: "alias.narwallagram.com".to_string(),
            rtype: RecordType::Cname,
            rclass: RecordClass::In,
            ttl: 120,
            rdata: RData::Cname("media.narwallagram.com".to_string()),
        },
        DnsRecord {
            name: "10.0.64.100.in-addr.arpa".to_string(),
            rtype: RecordType::Ptr,
            rclass: RecordClass::In,
            ttl: 600,
            rdata: RData::Ptr("zima.ts.net".to_string()),
        },
        DnsRecord {
            name: "narwallagram.com".to_string(),
            rtype: RecordType::Mx,
            rclass: RecordClass::In,
            ttl: 600,
            rdata: RData::Mx {
                preference: 10,
                exchange: "mail.narwallagram.com".to_string(),
            },
        },
        DnsRecord {
            name: "_acme-challenge.narwallagram.com".to_string(),
            rtype: RecordType::Txt,
            rclass: RecordClass::In,
            ttl: 60,
            rdata: RData::txt_from_str("v=spf1 include:narwallagram.com ~all"),
        },
        DnsRecord {
            name: "_stun._udp.narwallagram.com".to_string(),
            rtype: RecordType::Srv,
            rclass: RecordClass::In,
            ttl: 180,
            rdata: RData::Srv {
                priority: 10,
                weight: 5,
                port: 3478,
                target: "narwal.narwallagram.com".to_string(),
            },
        },
        DnsRecord {
            name: "media.narwallagram.com".to_string(),
            rtype: RecordType::Https,
            rclass: RecordClass::In,
            ttl: 300,
            rdata: RData::Svcb {
                priority: 1,
                target: "".to_string(),
                params: vec![(1, b"\x02h3\x02h2".to_vec())],
            },
        },
    ];

    let wire = msg.encode().expect("encode");
    let decoded = DnsMessage::decode(&wire).expect("decode");
    assert_eq!(decoded, msg);
}

#[test]
fn dns_compression_pointer_and_loop_protection() {
    // Construct a minimal query packet with a self-referential compression pointer at offset 12.
    let mut bad = vec![0u8; 18];
    bad[0] = 0x12;
    bad[1] = 0x34;
    bad[5] = 1; // qdcount = 1
    bad[12] = 0xC0;
    bad[13] = 0x0C; // points to offset 12 (infinite loop!)
    assert_eq!(DnsMessage::decode(&bad), Err(DnsError::PointerLoop));
}

#[test]
fn dns_split_horizon_tailnet_lan_public() {
    let mut dns = DnsEngine::new(64, 64);
    dns.zones.add_a(ZoneScope::Tailnet, "zima.ts.net", [100, 64, 0, 2], 60);
    dns.zones.add_a(ZoneScope::Tailnet, "*.narwallagram.com", [100, 64, 0, 1], 60);
    dns.zones.add_a(ZoneScope::Lan, "*.narwallagram.com", [192, 168, 1, 50], 60);
    dns.zones.add_a(ZoneScope::Public, "*.narwallagram.com", [203, 0, 113, 7], 300);

    let q_wire = DnsMessage::new_query(1, "jellyfin.narwallagram.com", RecordType::A)
        .encode()
        .unwrap();

    // Tailnet client sees 100.64.0.1
    let DnsOutcome::Respond { wire, local_zone, .. } =
        dns.handle_query(&q_wire, ZoneScope::Tailnet, None, 1_000).unwrap()
    else {
        panic!("expected local response");
    };
    assert!(local_zone);
    let resp = DnsMessage::decode(&wire).unwrap();
    assert_eq!(resp.answers[0].rdata, RData::A([100, 64, 0, 1]));

    // LAN client sees 192.168.1.50
    let DnsOutcome::Respond { wire, .. } =
        dns.handle_query(&q_wire, ZoneScope::Lan, None, 2_000).unwrap()
    else {
        panic!("expected local response");
    };
    let resp = DnsMessage::decode(&wire).unwrap();
    assert_eq!(resp.answers[0].rdata, RData::A([192, 168, 1, 50]));

    // Public client sees 203.0.113.7
    let DnsOutcome::Respond { wire, .. } =
        dns.handle_query(&q_wire, ZoneScope::Public, None, 3_000).unwrap()
    else {
        panic!("expected local response");
    };
    let resp = DnsMessage::decode(&wire).unwrap();
    assert_eq!(resp.answers[0].rdata, RData::A([203, 0, 113, 7]));
}

#[test]
fn dns_blocklist_trie_allowlist_shields_and_cname_cloaking() {
    let mut dns = DnsEngine::new(64, 64);
    dns.block_action = BlockAction::NullIp;
    dns.blocker.block_domain("doubleclick.net");
    dns.blocker.allow_domain("ok.doubleclick.net");
    dns.blocker
        .load_filter_list("0.0.0.0 metrics.tracker.example\n||ads.evil.test^\n");

    // 1. Suffix blocked via domain trie -> 0.0.0.0
    let q_ad = DnsMessage::new_query(10, "pixel.doubleclick.net", RecordType::A)
        .encode()
        .unwrap();
    let DnsOutcome::Respond { wire, blocked, .. } =
        dns.handle_query(&q_ad, ZoneScope::Lan, None, 10_000).unwrap()
    else {
        panic!("expected blocked response");
    };
    assert!(blocked);
    let resp = DnsMessage::decode(&wire).unwrap();
    assert_eq!(resp.answers[0].rdata, RData::A([0, 0, 0, 0]));

    // 2. Allowlist override passes through to ForwardUpstream
    let q_ok = DnsMessage::new_query(11, "ok.doubleclick.net", RecordType::A)
        .encode()
        .unwrap();
    assert!(matches!(
        dns.handle_query(&q_ok, ZoneScope::Lan, None, 11_000).unwrap(),
        DnsOutcome::ForwardUpstream { .. }
    ));

    // 3. Blocked via sex-shields hosts/ABP filter list
    let q_sh = DnsMessage::new_query(12, "metrics.tracker.example", RecordType::A)
        .encode()
        .unwrap();
    let DnsOutcome::Respond { blocked, .. } =
        dns.handle_query(&q_sh, ZoneScope::Lan, None, 12_000).unwrap()
    else {
        panic!("expected shields-blocked response");
    };
    assert!(blocked);

    // 4. CNAME cloaking: first-party subdomain CNAMEs to blocked tracker
    let mut cloaked_upstream = DnsMessage::new_query(13, "t.shop.example", RecordType::A);
    cloaked_upstream.header = DnsHeader::response_for(&cloaked_upstream.header, false, Rcode::NoError);
    cloaked_upstream.answers = vec![
        DnsRecord {
            name: "t.shop.example".to_string(),
            rtype: RecordType::Cname,
            rclass: RecordClass::In,
            ttl: 300,
            rdata: RData::Cname("collect.doubleclick.net".to_string()),
        },
        DnsRecord {
            name: "collect.doubleclick.net".to_string(),
            rtype: RecordType::A,
            rclass: RecordClass::In,
            ttl: 300,
            rdata: RData::A([198, 51, 100, 99]),
        },
    ];
    let up_wire = cloaked_upstream.encode().unwrap();
    let (final_wire, was_blocked) = dns.ingest_upstream_response(&up_wire, 13_000, 420).unwrap();
    assert!(was_blocked);
    let final_msg = DnsMessage::decode(&final_wire).unwrap();
    assert_eq!(final_msg.answers[0].rdata, RData::A([0, 0, 0, 0]));
}

#[test]
fn dns_cache_ttl_expiry_lru_and_telemetry() {
    let mut dns = DnsEngine::new(2, 16);
    dns.blocker.block_domain("ads.example");

    // Ingest clean upstream answer for a.example (TTL=60s) at t=100s
    let mut up1 = DnsMessage::new_query(1, "a.example", RecordType::A);
    up1.header = DnsHeader::response_for(&up1.header, false, Rcode::NoError);
    up1.answers.push(DnsRecord {
        name: "a.example".to_string(),
        rtype: RecordType::A,
        rclass: RecordClass::In,
        ttl: 60,
        rdata: RData::A([1, 1, 1, 1]),
    });
    let (_, blocked) = dns.ingest_upstream_response(&up1.encode().unwrap(), 100_000, 500).unwrap();
    assert!(!blocked);

    // Query at t=125s -> cache hit with remaining TTL = 35s
    let q_a = DnsMessage::new_query(2, "a.example", RecordType::A).encode().unwrap();
    let DnsOutcome::Respond { wire, cached, .. } =
        dns.handle_query(&q_a, ZoneScope::Lan, None, 125_000).unwrap()
    else {
        panic!("expected cache hit");
    };
    assert!(cached);
    let resp = DnsMessage::decode(&wire).unwrap();
    assert_eq!(resp.answers[0].ttl, 35);

    // Query at t=161s -> expired -> ForwardUpstream
    assert!(matches!(
        dns.handle_query(&q_a, ZoneScope::Lan, None, 161_000).unwrap(),
        DnsOutcome::ForwardUpstream { .. }
    ));

    // Trigger a blocked query and verify telemetry metrics
    let q_ad = DnsMessage::new_query(3, "ads.example", RecordType::A).encode().unwrap();
    let _ = dns.handle_query(&q_ad, ZoneScope::Lan, None, 162_000).unwrap();

    assert_eq!(dns.telemetry.total_queries(), 3);
    assert_eq!(dns.telemetry.blocked_queries(), 1);
    assert_eq!(dns.telemetry.blocked_permille(), 333);
    assert!(dns.telemetry.avg_latency_us() > 0);
    assert_eq!(dns.telemetry.top_blocked_domains(1)[0].0, "ads.example");
}

#[test]
fn dns_dot_and_doh_framing_roundtrip() {
    let q = DnsMessage::new_query(0x4242, "sexos.org", RecordType::A)
        .encode()
        .unwrap();

    // DoT framing
    let framed = encode_dot_frame(&q).unwrap();
    assert_eq!(decode_dot_frame(&framed[..1]).unwrap(), None);
    let (payload, consumed) = decode_dot_frame(&framed).unwrap().unwrap();
    assert_eq!(payload, q.as_slice());
    assert_eq!(consumed, framed.len());

    // DoH GET ?dns=<base64url>
    let b64 = encode_doh_get_param(&q);
    assert!(!b64.contains('='));
    assert!(!b64.contains('+'));
    assert!(!b64.contains('/'));
    let decoded = decode_doh_get_param(&b64).unwrap();
    assert_eq!(decoded, q);
}

// ============================================================================
// 2. Reverse Proxy & Ingress Router Tests
// ============================================================================

#[test]
fn router_upstream_parsing_ring_and_tcp() {
    let ring = UpstreamTarget::parse("ring://sex-acquire/rpc").unwrap();
    assert!(ring.is_zero_copy_ring());
    assert_eq!(ring.to_string(), "ring://sex-acquire/rpc");

    let tcp = UpstreamTarget::parse("tcp://10.0.2.15:8096").unwrap();
    assert!(!tcp.is_zero_copy_ring());
    assert_eq!(tcp.to_string(), "tcp://10.0.2.15:8096");

    let tcp6 = UpstreamTarget::parse("tcp://[::1]:9000").unwrap();
    assert_eq!(tcp6.to_string(), "tcp://[::1]:9000");

    assert!(UpstreamTarget::parse("http://bad:80").is_err());
    assert!(UpstreamTarget::parse("ring://no-endpoint").is_err());
}

#[test]
fn router_host_prefix_websocket_sse_and_transforms() {
    let mut router = Router::new();

    let mut jellyfin = RouteRule::new(
        "jellyfin",
        "jellyfin.narwallagram.com",
        UpstreamTarget::parse("ring://sex-media-srv/jellyfin").unwrap(),
    );
    jellyfin.request_headers.push(HeaderOp::Set {
        name: "X-SexOS-Engine".to_string(),
        value: "sex-edge".to_string(),
    });
    jellyfin.response_headers.push(HeaderOp::Remove {
        name: "X-Powered-By".to_string(),
    });
    jellyfin.transform = Some(HtmlCssTransform {
        inject_css: Some("body{background:#0b0b0e}".to_string()),
        inject_head_html: Some("<meta name=\"theme-color\" content=\"#0b0b0e\">".to_string()),
        replace_literal: vec![("Jellyfin".to_string(), "SexOS Media".to_string())],
    });
    router.add_route(jellyfin).unwrap();

    // More specific API route with prefix stripping and WS forbidden
    let mut api = RouteRule::new(
        "jellyfin-api",
        "jellyfin.narwallagram.com",
        UpstreamTarget::parse("tcp://127.0.0.1:8096").unwrap(),
    );
    api.path_prefix = "/legacy".to_string();
    api.strip_prefix = true;
    api.allow_websocket = false;
    router.add_route(api).unwrap();

    let ip = IpAddr::V4(Ipv4Addr::new(100, 64, 0, 5));

    // WebSocket to main route -> allowed
    let ws_req = HttpRequest {
        method: "GET".to_string(),
        host: "jellyfin.narwallagram.com".to_string(),
        sni: Some("jellyfin.narwallagram.com".to_string()),
        path: "/socket".to_string(),
        headers: vec![
            ("Upgrade".to_string(), "websocket".to_string()),
            ("Connection".to_string(), "keep-alive, Upgrade".to_string()),
        ],
        client_ip: ip,
    };
    let RouteDecision::Proxy(proxied) = router.route(&ws_req, None, None, 1_000) else {
        panic!("expected Proxy");
    };
    assert_eq!(proxied.route_id, "jellyfin");
    assert_eq!(proxied.upgrade, ProtocolUpgrade::WebSocket);
    assert!(proxied
        .headers
        .iter()
        .any(|(k, v)| k == "X-SexOS-Engine" && v == "sex-edge"));

    // WebSocket to /legacy -> 403 forbidden
    let ws_legacy = HttpRequest {
        path: "/legacy/ws".to_string(),
        ..ws_req.clone()
    };
    assert_eq!(
        router.route(&ws_legacy, None, None, 1_001),
        RouteDecision::Rejected {
            status: 403,
            reason: "websocket upgrade forbidden on route",
        }
    );

    // SSE to /legacy/events -> allowed & prefix stripped to /events
    let sse_req = HttpRequest {
        method: "GET".to_string(),
        host: "jellyfin.narwallagram.com".to_string(),
        sni: None,
        path: "/legacy/events".to_string(),
        headers: vec![("Accept".to_string(), "text/event-stream".to_string())],
        client_ip: ip,
    };
    let RouteDecision::Proxy(sse_proxied) = router.route(&sse_req, None, None, 1_002) else {
        panic!("expected Proxy");
    };
    assert_eq!(sse_proxied.route_id, "jellyfin-api");
    assert_eq!(sse_proxied.path, "/events");
    assert_eq!(sse_proxied.upgrade, ProtocolUpgrade::Sse);

    // Native HTML/CSS response middleware (replaces jellyfin-proxy sidecar!)
    let mut resp = HttpResponse {
        status: 200,
        headers: vec![
            ("Content-Type".to_string(), "text/html; charset=utf-8".to_string()),
            ("X-Powered-By".to_string(), "ASP.NET".to_string()),
        ],
        body: b"<html><head><title>Jellyfin</title></head><body>Hi</body></html>".to_vec(),
    };
    assert!(router.apply_response_middleware("jellyfin", &mut resp));
    assert!(resp.header("X-Powered-By").is_none());
    assert!(resp.header("Strict-Transport-Security").is_some());
    let body_str = core::str::from_utf8(&resp.body).unwrap();
    assert!(body_str.contains("<title>SexOS Media</title>"));
    assert!(body_str.contains("<style data-sex-edge=\"1\">body{background:#0b0b0e}</style>"));
    assert!(body_str.contains("<meta name=\"theme-color\" content=\"#0b0b0e\">"));
    assert_eq!(resp.header("Content-Length"), Some(resp.body.len().to_string().as_str()));
}

#[test]
fn router_rate_limit_and_bearer_shibari_auth() {
    let mut router = Router::new();
    let verifier = HmacShibariVerifier::new(b"super-secret-shibari-key");

    let mut rule = RouteRule::new(
        "torrent",
        "torrent.narwallagram.com",
        UpstreamTarget::parse("ring://sex-acquire/rpc").unwrap(),
    );
    rule.auth = AuthMode::Shibari {
        policy: "server-admin".to_string(),
        required_scope: Some("acquire:write".to_string()),
    };
    rule.rate_limit = Some(RateLimitConfig {
        burst: 2,
        refill_per_sec: 1,
        max_clients: 16,
    });
    router.add_route(rule).unwrap();

    let ip = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10));
    let good_tok = verifier.mint("server-admin", "acquire:write");
    let bad_scope_tok = verifier.mint("server-admin", "media:read");

    let make_req = |tok: Option<&str>| HttpRequest {
        method: "POST".to_string(),
        host: "torrent.narwallagram.com".to_string(),
        sni: None,
        path: "/rpc".to_string(),
        headers: tok
            .map(|t| vec![("X-Shibari-Token".to_string(), t.to_string())])
            .unwrap_or_default(),
        client_ip: ip,
    };

    // Wrong scope -> 403 (consumes 1 token)
    assert_eq!(
        router.route(&make_req(Some(&bad_scope_tok)), None, Some(&verifier), 0),
        RouteDecision::Rejected {
            status: 403,
            reason: "shibari policy denied",
        }
    );

    // Valid token -> Proxy (consumes 2nd token)
    assert!(matches!(
        router.route(&make_req(Some(&good_tok)), None, Some(&verifier), 0),
        RouteDecision::Proxy(_)
    ));

    // 3rd request at t=0 -> 429 rate limit exceeded
    assert_eq!(
        router.route(&make_req(Some(&good_tok)), None, Some(&verifier), 0),
        RouteDecision::Rejected {
            status: 429,
            reason: "rate limit exceeded",
        }
    );

    // After 1000ms refill -> 1 token available again -> Proxy
    assert!(matches!(
        router.route(&make_req(Some(&good_tok)), None, Some(&verifier), 1_000),
        RouteDecision::Proxy(_)
    ));

    // Bearer auth route check
    let mut bearer_rule = RouteRule::new(
        "metrics",
        "metrics.narwallagram.com",
        UpstreamTarget::parse("ring://sex-ops/metrics").unwrap(),
    );
    bearer_rule.auth = AuthMode::bearer_from_secret("top-secret-bearer");
    router.add_route(bearer_rule).unwrap();

    let bearer_ok = HttpRequest {
        method: "GET".to_string(),
        host: "metrics.narwallagram.com".to_string(),
        sni: None,
        path: "/".to_string(),
        headers: vec![("Authorization".to_string(), "Bearer top-secret-bearer".to_string())],
        client_ip: ip,
    };
    assert!(matches!(
        router.route(&bearer_ok, None, None, 2_000),
        RouteDecision::Proxy(_)
    ));
}

// ============================================================================
// 3. TLS 1.3 SNI & ACME v2 Auto-Cert Tests
// ============================================================================

#[test]
fn acme_http01_integrated_with_router_and_cert_hotswap() {
    let mut certs = CertStore::new();
    let mut acme = AcmeEngine::new("https://acme-v02.api.letsencrypt.org/directory", "JWK_THUMB_1");
    let mut router = Router::new();

    // Create HTTP-01 order
    let order_id = acme
        .create_order(vec!["dash.narwallagram.com".to_string()], ChallengeKind::Http01, 1_000)
        .unwrap();
    acme.set_challenge_token(order_id, "dash.narwallagram.com", "TOKEN_ABC_123", 1_001)
        .unwrap();

    // Router immediately answers /.well-known/acme-challenge/TOKEN_ABC_123!
    let challenge_req = HttpRequest {
        method: "GET".to_string(),
        host: "dash.narwallagram.com".to_string(),
        sni: None,
        path: "/.well-known/acme-challenge/TOKEN_ABC_123".to_string(),
        headers: Vec::new(),
        client_ip: IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)),
    };
    let decision = router.route(&challenge_req, Some(&acme), None, 1_002_000);
    assert_eq!(
        decision,
        RouteDecision::AcmeChallenge {
            token: "TOKEN_ABC_123".to_string(),
            key_authorization: compute_key_authorization("TOKEN_ABC_123", "JWK_THUMB_1"),
        }
    );

    // Validate -> Ready -> Finalize -> Complete & install cert
    let state = acme
        .mark_challenge_valid(order_id, "dash.narwallagram.com", 1_005)
        .unwrap();
    assert_eq!(state, AcmeOrderState::Ready);
    acme.finalize_order(order_id, 1_006).unwrap();

    let cert_v1 = CertEntry {
        primary_domain: "dash.narwallagram.com".to_string(),
        san_dns: vec!["dash.narwallagram.com".to_string()],
        cert_chain_der: vec![vec![0x30, 0x82, 0x01]],
        key_material: vec![0xAA; 32],
        not_before: 1_000,
        not_after: 1_000 + 90 * 24 * 3600,
        alpn: vec![AlpnProtocol::H2, AlpnProtocol::Http11],
        ocsp_staple: None,
        generation: 0,
    };
    let gen1 = acme.complete_order(order_id, cert_v1.clone(), &mut certs, 1_010).unwrap();
    assert_eq!(gen1, 1);
    assert_eq!(acme.active_http01_count(), 0);
    assert_eq!(certs.resolve_valid_sni(Some("dash.narwallagram.com"), 2_000).unwrap().generation, 1);

    // Schedule renewal 20 days before expiry -> opens order #2 and hot-swaps to generation 2
    let near_expiry = cert_v1.not_after - (20 * 24 * 3600);
    let renewed = acme.schedule_renewals(&certs, ChallengeKind::Http01, near_expiry, DEFAULT_RENEW_BEFORE_SECS);
    assert_eq!(renewed.len(), 1);
    let r_id = renewed[0];
    acme.mark_challenge_valid(r_id, "dash.narwallagram.com", near_expiry + 1).unwrap();
    acme.finalize_order(r_id, near_expiry + 2).unwrap();
    let mut cert_v2 = cert_v1;
    cert_v2.not_before = near_expiry;
    cert_v2.not_after = near_expiry + 90 * 24 * 3600;
    let gen2 = acme.complete_order(r_id, cert_v2, &mut certs, near_expiry + 3).unwrap();
    assert_eq!(gen2, 2);
    assert_eq!(certs.hot_swap_count(), 1);
}

#[test]
fn acme_dns01_wildcard_integrated_with_sexdns() {
    let mut certs = CertStore::new();
    let mut acme = AcmeEngine::new("https://acme-v02.api.letsencrypt.org/directory", "JWK_THUMB_2");
    let mut dns = DnsEngine::new(32, 32);

    // Wildcard domain automatically uses DNS-01
    let order_id = acme
        .create_order(vec!["*.narwallagram.com".to_string()], ChallengeKind::Http01, 5_000)
        .unwrap();
    acme.set_challenge_token(order_id, "*.narwallagram.com", "DNS_TOK_99", 5_001)
        .unwrap();

    let expected_txt = compute_dns01_txt_value(&compute_key_authorization("DNS_TOK_99", "JWK_THUMB_2"));

    // Query _acme-challenge.narwallagram.com TXT directly through DnsEngine!
    let q_wire = DnsMessage::new_query(77, "_acme-challenge.narwallagram.com", RecordType::Txt)
        .encode()
        .unwrap();
    let DnsOutcome::Respond { wire, local_zone, .. } =
        dns.handle_query(&q_wire, ZoneScope::Public, Some(&acme), 5_002_000).unwrap()
    else {
        panic!("expected authoritative ACME DNS-01 TXT response");
    };
    assert!(local_zone);
    let resp = DnsMessage::decode(&wire).unwrap();
    assert!(resp.header.aa);
    assert_eq!(resp.answers[0].rdata.txt_as_string().as_deref(), Some(expected_txt.as_str()));

    // Complete order -> wildcard cert resolves arbitrary subdomains via SNI
    acme.mark_challenge_valid(order_id, "*.narwallagram.com", 5_010).unwrap();
    acme.finalize_order(order_id, 5_011).unwrap();
    let wild_cert = CertEntry {
        primary_domain: "*.narwallagram.com".to_string(),
        san_dns: vec!["*.narwallagram.com".to_string()],
        cert_chain_der: vec![vec![0x30, 0x82]],
        key_material: vec![0xBB; 32],
        not_before: 5_000,
        not_after: 5_000 + 90 * 24 * 3600,
        alpn: vec![AlpnProtocol::H3, AlpnProtocol::H2, AlpnProtocol::Http11],
        ocsp_staple: None,
        generation: 0,
    };
    acme.complete_order(order_id, wild_cert, &mut certs, 5_012).unwrap();
    assert_eq!(acme.active_dns01_count(), 0);
    assert!(certs.resolve_valid_sni(Some("photos.narwallagram.com"), 6_000).is_some());
    assert!(certs.resolve_valid_sni(Some("deep.sub.narwallagram.com"), 6_000).is_none());
}

// ============================================================================
// 4. Multi-Tailnet Coordinator & STUN/TURN (`coturn`) Tests
// ============================================================================

#[test]
fn coord_multi_tailnet_peermap_derp_and_acl_isolation() {
    let mut coord = TailnetCoordinator::new();
    coord.derp_map.upsert_region(DerpRegion {
        region_id: 900,
        region_code: "narwal".to_string(),
        region_name: "Narwal VPS Primary".to_string(),
        nodes: vec![DerpNode {
            name: "900a".to_string(),
            hostname: "derp.narwallagram.com".to_string(),
            ipv4: [203, 0, 113, 1],
            stun_port: 3478,
            derp_port: 443,
        }],
    });

    // ACL for "primary" tailnet: group:admins can reach tag:nas on TCP 445 & 8096
    let mut policy = AclPolicy::new();
    policy.add_group("group:admins", vec!["alice@narwallagram.com".to_string()]);
    policy.add_rule(AclRule {
        srcs: vec![Principal::Group("group:admins".to_string())],
        dsts: vec![
            (Principal::Tag("tag:nas".to_string()), PortSpec::Single(445)),
            (Principal::Tag("tag:nas".to_string()), PortSpec::Range(8000, 8100)),
        ],
        proto: AclProto::Tcp,
    });
    coord.set_policy("primary", policy);

    let pk_alice = derive_wg_public_key(&[1u8; 32]);
    let pk_zima = derive_wg_public_key(&[2u8; 32]);
    let pk_guest = derive_wg_public_key(&[3u8; 32]);
    let pk_sexos = derive_wg_public_key(&[4u8; 32]);

    let alice = coord
        .register_node(
            "primary",
            "macbook",
            "alice@narwallagram.com",
            vec![],
            pk_alice,
            vec![SocketAddr::new(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 1)), 41641)],
            900,
            1_000,
        )
        .unwrap();
    let zima = coord
        .register_node(
            "primary",
            "zima",
            "infra@narwallagram.com",
            vec!["tag:nas".to_string()],
            pk_zima,
            vec![SocketAddr::new(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 2)), 41641)],
            900,
            1_000,
        )
        .unwrap();
    let guest = coord
        .register_node(
            "primary",
            "guest-phone",
            "guest@external.example",
            vec![],
            pk_guest,
            vec![],
            900,
            1_000,
        )
        .unwrap();
    let sexos_node = coord
        .register_node(
            "sexos",
            "sexos-vm",
            "alice@narwallagram.com",
            vec!["tag:nas".to_string()],
            pk_sexos,
            vec![],
            900,
            1_000,
        )
        .unwrap();

    coord
        .approve_routes(zima.id, vec![CidrV4::new([192, 168, 1, 0], 24)])
        .unwrap();

    assert_eq!(alice.tailnet_ipv4, [100, 64, 0, 1]);
    assert_eq!(zima.tailnet_ipv4, [100, 64, 0, 2]);
    assert_eq!(sexos_node.tailnet_ipv4, [100, 64, 0, 1]); // separate IP pool per tailnet!

    // ACL checks
    assert_eq!(
        coord.check_acl(alice.id, zima.id, AclProto::Tcp, 8096).unwrap(),
        AclDecision::Allow
    );
    assert_eq!(
        coord.check_acl(alice.id, zima.id, AclProto::Tcp, 22).unwrap(),
        AclDecision::Deny
    );
    assert_eq!(
        coord.check_acl(guest.id, zima.id, AclProto::Tcp, 8096).unwrap(),
        AclDecision::Deny
    );
    // Cross-tailnet always denied
    assert_eq!(
        coord.check_acl(alice.id, sexos_node.id, AclProto::Tcp, 8096).unwrap(),
        AclDecision::Deny
    );

    // Alice's NetMap sees zima (with approved subnet route) but NOT guest or sexos_node
    let nm = coord.build_netmap(alice.id).unwrap();
    assert_eq!(nm.dns_suffix, "primary.ts.net");
    assert_eq!(nm.peers.len(), 1);
    assert_eq!(nm.peers[0].name, "zima");
    assert_eq!(nm.peers[0].allowed_ips.len(), 2);
    assert_eq!(nm.derp_map.regions.len(), 1);
}

#[test]
fn turn_server_stun_binding_allocate_permission_channel_and_relay() {
    let relay_ip = IpAddr::V4(Ipv4Addr::new(203, 0, 113, 10));
    let mut turn = TurnServer::new("narwallagram.com", "nonce-001", relay_ip, 50000, 50010);
    turn.add_user("webrtc", "s3cr3t");

    let client = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 42)), 54321);
    let peer = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 77)), 40000);
    let key = stun::long_term_key("webrtc", "narwallagram.com", "s3cr3t");

    // 1. STUN Binding request -> XOR-MAPPED-ADDRESS == client
    let bind_req = StunMessage::request(method::BINDING, [1u8; 12]).encode(None, true);
    let TurnAction::SendToClient { wire, .. } = turn.handle_client_datagram(client, &bind_req, 1_000) else {
        panic!("expected Binding Success");
    };
    let bind_resp = StunMessage::decode(&wire).unwrap();
    assert_eq!(bind_resp.class, Class::Success);
    assert_eq!(bind_resp.mapped(), Some(client));

    // 2. Unauthenticated TURN Allocate -> 401 Unauthorized with REALM + NONCE
    let mut alloc1 = StunMessage::request(method::ALLOCATE, [2u8; 12]);
    alloc1.add_u32(attr::REQUESTED_TRANSPORT, 17 << 24);
    let TurnAction::SendToClient { wire, .. } =
        turn.handle_client_datagram(client, &alloc1.encode(None, false), 1_000)
    else {
        panic!("expected 401 challenge");
    };
    let err_resp = StunMessage::decode(&wire).unwrap();
    assert_eq!(err_resp.class, Class::Error);
    assert_eq!(err_resp.error_code().unwrap().0, code::UNAUTHORIZED);
    assert_eq!(err_resp.get_str(attr::REALM), Some("narwallagram.com"));

    // 3. Authenticated TURN Allocate -> Success with XOR-RELAYED-ADDRESS
    let mut alloc2 = StunMessage::request(method::ALLOCATE, [3u8; 12]);
    alloc2.add_u32(attr::REQUESTED_TRANSPORT, 17 << 24);
    alloc2.add_str(attr::USERNAME, "webrtc");
    alloc2.add_str(attr::REALM, "narwallagram.com");
    alloc2.add_str(attr::NONCE, "nonce-001");
    let TurnAction::SendToClient { wire, .. } =
        turn.handle_client_datagram(client, &alloc2.encode(Some(&key), false), 2_000)
    else {
        panic!("expected Allocate Success");
    };
    let ok_resp = StunMessage::decode(&wire).unwrap();
    assert_eq!(ok_resp.class, Class::Success);
    let relayed = ok_resp.xor_address(attr::XOR_RELAYED_ADDRESS).unwrap();
    assert_eq!(relayed.ip(), relay_ip);
    assert_eq!(turn.allocation_count(), 1);

    // 4. CreatePermission + Send Indication relay
    let mut perm = StunMessage::request(method::CREATE_PERMISSION, [4u8; 12]);
    perm.add_xor_address(attr::XOR_PEER_ADDRESS, peer);
    perm.add_str(attr::USERNAME, "webrtc");
    perm.add_str(attr::REALM, "narwallagram.com");
    perm.add_str(attr::NONCE, "nonce-001");
    let TurnAction::SendToClient { wire, .. } =
        turn.handle_client_datagram(client, &perm.encode(Some(&key), false), 3_000)
    else {
        panic!("expected CreatePermission Success");
    };
    assert_eq!(StunMessage::decode(&wire).unwrap().class, Class::Success);

    let mut send_ind = StunMessage::new(Class::Indication, method::SEND, [5u8; 12]);
    send_ind.add_xor_address(attr::XOR_PEER_ADDRESS, peer);
    send_ind.add(attr::DATA, b"hello-peer");
    assert_eq!(
        turn.handle_client_datagram(client, &send_ind.encode(None, false), 3_500),
        TurnAction::RelayToPeer {
            from_relayed: relayed,
            to_peer: peer,
            payload: b"hello-peer".to_vec(),
        }
    );

    // 5. ChannelBind + bidirectional ChannelData relay
    let mut bind = StunMessage::request(method::CHANNEL_BIND, [6u8; 12]);
    bind.add_u32(attr::CHANNEL_NUMBER, 0x4001 << 16);
    bind.add_xor_address(attr::XOR_PEER_ADDRESS, peer);
    bind.add_str(attr::USERNAME, "webrtc");
    bind.add_str(attr::REALM, "narwallagram.com");
    bind.add_str(attr::NONCE, "nonce-001");
    let TurnAction::SendToClient { wire, .. } =
        turn.handle_client_datagram(client, &bind.encode(Some(&key), false), 4_000)
    else {
        panic!("expected ChannelBind Success");
    };
    assert_eq!(StunMessage::decode(&wire).unwrap().class, Class::Success);

    // Client -> Peer via ChannelData
    let ch_frame = stun::channel_data(0x4001, b"rtp-packet", false);
    assert_eq!(
        turn.handle_client_datagram(client, &ch_frame, 4_100),
        TurnAction::RelayToPeer {
            from_relayed: relayed,
            to_peer: peer,
            payload: b"rtp-packet".to_vec(),
        }
    );

    // Peer -> Client via ChannelData
    let TurnAction::SendToClient { to_client, wire } =
        turn.handle_peer_datagram(relayed, peer, b"rtp-reply", 4_200)
    else {
        panic!("expected ChannelData to client");
    };
    assert_eq!(to_client, client);
    assert_eq!(stun::read_channel_data(&wire), Some((0x4001, b"rtp-reply".as_slice())));

    // 6. Refresh(0) deallocates cleanly
    let mut rel = StunMessage::request(method::REFRESH, [7u8; 12]);
    rel.add_u32(attr::LIFETIME, 0);
    rel.add_str(attr::USERNAME, "webrtc");
    rel.add_str(attr::REALM, "narwallagram.com");
    rel.add_str(attr::NONCE, "nonce-001");
    let _ = turn.handle_client_datagram(client, &rel.encode(Some(&key), false), 5_000);
    assert_eq!(turn.allocation_count(), 0);
}

// ============================================================================
// 5. Unified EdgeEngine Integration Test
// ============================================================================

#[test]
fn edge_engine_register_service_route_wires_router_dns_and_acme() {
    let mut edge = EdgeEngine::new(
        "https://acme-v02.api.letsencrypt.org/directory",
        "THUMB_EDGE",
        "narwallagram.com",
        "nonce-edge",
        IpAddr::V4(Ipv4Addr::new(203, 0, 113, 1)),
        128,
        128,
    );

    let mut rule = RouteRule::new(
        "arr",
        "arr.narwallagram.com",
        UpstreamTarget::parse("ring://sex-acquire/arr").unwrap(),
    );
    rule.tls_mode = TlsMode::Acme;

    let order_id = edge
        .register_service_route(rule, Some([100, 64, 0, 1]), 10_000)
        .unwrap()
        .expect("should auto-open ACME order");

    // 1. Split-horizon Tailnet DNS resolves arr.narwallagram.com -> 100.64.0.1
    let q = DnsMessage::new_query(99, "arr.narwallagram.com", RecordType::A)
        .encode()
        .unwrap();
    let DnsOutcome::Respond { wire, local_zone, .. } =
        edge.handle_dns_query(&q, ZoneScope::Tailnet, 10_001_000).unwrap()
    else {
        panic!("expected Tailnet split-horizon response");
    };
    assert!(local_zone);
    assert_eq!(
        DnsMessage::decode(&wire).unwrap().answers[0].rdata,
        RData::A([100, 64, 0, 1])
    );

    // 2. ACME HTTP-01 token is immediately live on EdgeEngine::route_request
    let tok = edge.acme.order(order_id).unwrap().challenges[0].token.clone();
    let req = HttpRequest {
        method: "GET".to_string(),
        host: "arr.narwallagram.com".to_string(),
        sni: None,
        path: alloc::format!("/.well-known/acme-challenge/{tok}"),
        headers: Vec::new(),
        client_ip: IpAddr::V4(Ipv4Addr::new(192, 0, 2, 9)),
    };
    assert!(matches!(
        edge.route_request(&req, None, 10_002_000),
        RouteDecision::AcmeChallenge { .. }
    ));
}

#[test]
fn dns_long_txt_chunking_and_lru_eviction() {
    // 1. TXT > 255 bytes must split into multiple wire character-strings and reassemble cleanly.
    let long_txt: alloc::string::String = "a".repeat(310);
    let mut msg = DnsMessage::new_query(0x99, "dkim.narwallagram.com", RecordType::Txt);
    msg.header = DnsHeader::response_for(&msg.header, true, Rcode::NoError);
    msg.answers.push(DnsRecord {
        name: "dkim.narwallagram.com".to_string(),
        rtype: RecordType::Txt,
        rclass: RecordClass::In,
        ttl: 300,
        rdata: RData::txt_from_str(&long_txt),
    });
    let wire = msg.encode().unwrap();
    let decoded = DnsMessage::decode(&wire).unwrap();
    assert_eq!(decoded.answers[0].rdata.txt_as_string(), Some(long_txt));

    // 2. Bounded LRU cache of capacity 2 evicts least-recently-used entry.
    let mut cache = crate::dns::DnsCache::new(2);
    let mk_rec = |name: &str, ip: [u8; 4]| {
        vec![DnsRecord {
            name: name.to_string(),
            rtype: RecordType::A,
            rclass: RecordClass::In,
            ttl: 300,
            rdata: RData::A(ip),
        }]
    };
    cache.insert("one.test", RecordType::A, mk_rec("one.test", [1, 1, 1, 1]), 10);
    cache.insert("two.test", RecordType::A, mk_rec("two.test", [2, 2, 2, 2]), 11);
    // Touch one.test so two.test becomes LRU
    assert!(cache.get("one.test", RecordType::A, 12).is_some());
    cache.insert("three.test", RecordType::A, mk_rec("three.test", [3, 3, 3, 3]), 13);
    assert_eq!(cache.len(), 2);
    assert!(cache.get("one.test", RecordType::A, 14).is_some());
    assert!(cache.get("three.test", RecordType::A, 14).is_some());
    assert!(cache.get("two.test", RecordType::A, 14).is_none());
}

#[test]
fn router_exact_host_beats_wildcard_and_unknown_host_returns_404() {
    let mut router = Router::new();
    router
        .add_route(RouteRule::new(
            "wild",
            "*.narwallagram.com",
            UpstreamTarget::parse("tcp://10.0.0.2:8080").unwrap(),
        ))
        .unwrap();
    router
        .add_route(RouteRule::new(
            "exact",
            "photos.narwallagram.com",
            UpstreamTarget::parse("ring://sex-vault/gaze").unwrap(),
        ))
        .unwrap();

    let ip = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 99));
    let req_exact = HttpRequest {
        method: "GET".to_string(),
        host: "photos.narwallagram.com:443".to_string(),
        sni: None,
        path: "/timeline".to_string(),
        headers: Vec::new(),
        client_ip: ip,
    };
    let RouteDecision::Proxy(p1) = router.route(&req_exact, None, None, 100) else {
        panic!("expected exact match");
    };
    assert_eq!(p1.route_id, "exact");

    let req_wild = HttpRequest {
        host: "music.narwallagram.com".to_string(),
        ..req_exact.clone()
    };
    let RouteDecision::Proxy(p2) = router.route(&req_wild, None, None, 101) else {
        panic!("expected wildcard match");
    };
    assert_eq!(p2.route_id, "wild");

    let req_404 = HttpRequest {
        host: "unknown.other.org".to_string(),
        ..req_exact
    };
    assert_eq!(
        router.route(&req_404, None, None, 102),
        RouteDecision::Rejected {
            status: 404,
            reason: "no matching route",
        }
    );
}

#[test]
fn acme_fail_order_cleans_up_http01_and_dns01_challenges() {
    let mut acme = AcmeEngine::new("https://acme-staging.example/dir", "THUMB_FAIL");
    let id = acme
        .create_order(
            vec!["a.example.com".to_string(), "*.example.com".to_string()],
            ChallengeKind::Http01,
            100,
        )
        .unwrap();
    assert_eq!(acme.active_http01_count(), 1);
    assert_eq!(acme.active_dns01_count(), 1);

    acme.fail_order(id, "DNS propagation timeout", 120).unwrap();
    assert_eq!(acme.order(id).unwrap().state, AcmeOrderState::Invalid);
    assert_eq!(acme.active_http01_count(), 0);
    assert_eq!(acme.active_dns01_count(), 0);
}

#[test]
fn coord_duplicate_key_rejected_and_offline_sweep_works() {
    let mut coord = TailnetCoordinator::new();
    let pk = derive_wg_public_key(&[9u8; 32]);
    let n1 = coord
        .register_node("sexos", "node1", "root", vec![], pk, vec![], 900, 1_000)
        .unwrap();
    assert!(coord
        .register_node("sexos", "node2", "root", vec![], pk, vec![], 900, 1_100)
        .is_err());

    assert_eq!(coord.sweep_offline(5_000, 10_000), 0);
    assert!(coord.node(n1.id).unwrap().online);
    assert_eq!(coord.sweep_offline(15_000, 10_000), 1);
    assert!(!coord.node(n1.id).unwrap().online);
}

#[test]
fn turn_gc_expired_reclaims_allocations_and_blocks_unpermitted_peers() {
    let relay_ip = IpAddr::V4(Ipv4Addr::new(203, 0, 113, 20));
    let mut turn = TurnServer::new("sexos.local", "n1", relay_ip, 51000, 51005);
    turn.add_user("u1", "p1");
    let key = stun::long_term_key("u1", "sexos.local", "p1");
    let client = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 2)), 12345);
    let peer = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 55)), 9999);

    let mut alloc = StunMessage::request(method::ALLOCATE, [8u8; 12]);
    alloc.add_u32(attr::REQUESTED_TRANSPORT, 17 << 24);
    alloc.add_u32(attr::LIFETIME, 60);
    alloc.add_str(attr::USERNAME, "u1");
    alloc.add_str(attr::REALM, "sexos.local");
    alloc.add_str(attr::NONCE, "n1");
    let TurnAction::SendToClient { wire, .. } =
        turn.handle_client_datagram(client, &alloc.encode(Some(&key), false), 1_000)
    else {
        panic!("expected Allocate Success");
    };
    let relayed = StunMessage::decode(&wire)
        .unwrap()
        .xor_address(attr::XOR_RELAYED_ADDRESS)
        .unwrap();

    // Without CreatePermission, peer datagram is dropped.
    assert_eq!(
        turn.handle_peer_datagram(relayed, peer, b"unauthorized", 2_000),
        TurnAction::Drop
    );

    // After 60s lifetime expires, gc_expired reclaims the allocation.
    assert_eq!(turn.gc_expired(62_000), 1);
    assert_eq!(turn.allocation_count(), 0);
}

