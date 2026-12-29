// SPDX-License-Identifier: GPL-3.0-only
use sex_fetch::{
    encode, encode_trusted_browser, forbidden_header, is_browser_sec_header, valid_header,
    valid_token, Error, Request, Url,
};
use std::sync::{Arc, Barrier};
use std::thread;

#[test]
fn untrusted_encode_strips_sec_headers_while_trusted_browser_preserves_allowlist_only() {
    let u = Url::parse("https://example.com/docs").unwrap();
    let headers = &[
        ("Accept", "text/html,application/xhtml+xml"),
        ("Sec-CH-UA", "\"Chromium\";v=\"159\", \"Google Chrome\";v=\"159\""),
        ("Sec-CH-UA-Mobile", "?0"),
        ("Sec-CH-UA-Platform", "\"Linux\""),
        ("Sec-CH-UA-Full-Version-List", "\"Chromium\";v=\"159.0.8154.112\""),
        ("Sec-Fetch-Site", "same-origin"),
        ("Sec-Fetch-Mode", "navigate"),
        ("Sec-Fetch-Dest", "document"),
        ("Sec-Fetch-User", "?1"),
        ("Sec-GPC", "1"),
        // Smuggling / forbidden headers that must NEVER pass even in trusted browser mode:
        ("Host", "evil.example"),
        ("Transfer-Encoding", "chunked"),
        ("Content-Length", "9999"),
        ("Connection", "keep-alive"),
        ("Keep-Alive", "timeout=5"),
        ("Upgrade", "h2c"),
        ("Cookie", "spoof=1"),
        ("Accept-Encoding", "identity"),
        ("Proxy-Authorization", "Basic abc"),
        ("Origin", "https://untrusted.example"),
        ("Referer", "https://spoof.example/"),
        ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
        ("Sec-Fetch-Evil", "1"),
        ("Sec-CH-UA-Custom", "spoof"),
        ("Sec-GPC", "0"),
    ];
    let req = Request {
        method: "GET",
        url: "https://example.com/docs",
        headers,
        body: &[],
        trusted_origin: false,
        referrer: Some("https://example.com/"),
    };

    // 1. Default untrusted encode() strips all Sec-Fetch-* and Sec-CH-UA* headers.
    let untrusted_wire = core::str::from_utf8(&encode(&req, &u, Some("sid=1")).unwrap())
        .unwrap()
        .to_string();
    assert!(!untrusted_wire.contains("Sec-CH-UA"));
    assert!(!untrusted_wire.contains("Sec-Fetch-"));
    assert!(untrusted_wire.contains("Sec-GPC: 1\r\n"));
    assert!(untrusted_wire.contains("Accept: text/html,application/xhtml+xml\r\n"));
    assert!(untrusted_wire.contains("Referer: https://example.com/\r\n"));
    assert!(untrusted_wire.contains("Cookie: sid=1\r\n"));
    assert!(!untrusted_wire.contains("evil.example"));
    assert!(!untrusted_wire.contains("Transfer-Encoding"));
    assert!(!untrusted_wire.contains("Content-Length: 9999"));
    assert!(!untrusted_wire.contains("spoof=1"));

    // 2. Explicit encode_trusted_browser() preserves only the 14 allowlisted headers.
    let trusted_bytes = encode_trusted_browser(&req, &u, Some("sid=1")).unwrap();
    let trusted_wire = core::str::from_utf8(&trusted_bytes).unwrap();
    assert!(trusted_wire.contains("Sec-CH-UA: \"Chromium\";v=\"159\", \"Google Chrome\";v=\"159\"\r\n"));
    assert!(trusted_wire.contains("Sec-CH-UA-Mobile: ?0\r\n"));
    assert!(trusted_wire.contains("Sec-CH-UA-Platform: \"Linux\"\r\n"));
    assert!(trusted_wire.contains("Sec-CH-UA-Full-Version-List: \"Chromium\";v=\"159.0.8154.112\"\r\n"));
    assert!(trusted_wire.contains("Sec-Fetch-Site: same-origin\r\n"));
    assert!(trusted_wire.contains("Sec-Fetch-Mode: navigate\r\n"));
    assert!(trusted_wire.contains("Sec-Fetch-Dest: document\r\n"));
    assert!(trusted_wire.contains("Sec-Fetch-User: ?1\r\n"));
    assert!(trusted_wire.contains("Sec-GPC: 1\r\n"));

    // Smuggling and non-allowlisted forbidden headers stay strictly blocked.
    for forbidden in [
        "evil.example",
        "Transfer-Encoding",
        "Content-Length: 9999",
        "Connection:",
        "Keep-Alive:",
        "Upgrade:",
        "spoof=1",
        "Accept-Encoding: identity",
        "Proxy-Authorization",
        "untrusted.example",
        "spoof.example",
        "Sec-WebSocket-Key",
        "Sec-Fetch-Evil",
        "Sec-CH-UA-Custom",
        "Sec-GPC: 0",
    ] {
        assert!(
            !trusted_wire.contains(forbidden),
            "trusted browser encode leaked forbidden header {forbidden:?}:\n{trusted_wire}"
        );
    }
}

#[test]
fn concurrent_trusted_and_untrusted_encodes_are_completely_stateless() {
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let u = Url::parse("https://example.com/").unwrap();
            let req = Request {
                headers: &[
                    ("Sec-Fetch-Site", "none"),
                    ("Sec-CH-UA-Platform", "\"Linux\""),
                    ("Host", "evil.example"),
                ],
                ..Request::get("https://example.com/")
            };
            b.wait();
            for _ in 0..200 {
                if tid % 2 == 0 {
                    let out = encode_trusted_browser(&req, &u, None).unwrap();
                    let s = core::str::from_utf8(&out).unwrap();
                    assert!(s.contains("Sec-Fetch-Site: none\r\n"));
                    assert!(s.contains("Sec-CH-UA-Platform: \"Linux\"\r\n"));
                    assert!(!s.contains("evil.example"));
                } else {
                    let out = encode(&req, &u, None).unwrap();
                    let s = core::str::from_utf8(&out).unwrap();
                    assert!(!s.contains("Sec-Fetch-Site"));
                    assert!(!s.contains("Sec-CH-UA-Platform"));
                    assert!(!s.contains("evil.example"));
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn browser_sec_header_allowlist_and_token_validation() {
    for ok in [
        "Sec-CH-UA",
        "sec-ch-ua-mobile",
        "SEC-CH-UA-PLATFORM",
        "Sec-CH-UA-Full-Version-List",
        "Sec-CH-UA-Arch",
        "Sec-CH-UA-Bitness",
        "Sec-CH-UA-Model",
        "Sec-CH-UA-Platform-Version",
        "Sec-CH-UA-WoW64",
        "Sec-CH-UA-Form-Factors",
        "Sec-Fetch-Site",
        "Sec-Fetch-Mode",
        "Sec-Fetch-Dest",
        "Sec-Fetch-User",
    ] {
        assert!(forbidden_header(ok), "{ok} must still be forbidden for untrusted scripts");
        assert!(is_browser_sec_header(ok), "{ok} must be in browser sec allowlist");
    }
    for blocked in [
        "Sec-WebSocket-Key",
        "Sec-Fetch-Evil",
        "Sec-CH-UA-Custom",
        "Host",
        "Transfer-Encoding",
        "Content-Length",
        "Origin",
        "Referer",
    ] {
        assert!(!is_browser_sec_header(blocked), "{blocked} must NOT be in browser sec allowlist");
    }

    assert!(valid_token("GET"));
    assert!(valid_token("POST"));
    assert!(!valid_token(""));
    assert!(!valid_token("GET X"));
    assert!(!valid_token("GET\r\n"));
    assert!(valid_header("Accept", "text/html\t;q=0.9"));
    assert!(!valid_header("", "ok"));
    assert!(!valid_header("Bad Name", "ok"));
    assert!(!valid_header("Accept", "ok\r\nEvil: 1"));
    assert!(!valid_header("Accept", "ok\0nul"));
    let u = Url::parse("https://example.com/").unwrap();
    let bad = Request { headers: &[("Sec-Fetch-Site", "none\r\nX: 1")], ..Request::get("") };
    assert_eq!(encode_trusted_browser(&bad, &u, None), Err(Error::Header));
}
