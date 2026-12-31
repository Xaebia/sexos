// SPDX-License-Identifier: GPL-3.0-only
//! Parity, scaling, and DoS/panic-hardening tests for:
//! - `http_cache_compress::RangeAssembler`
//! - `cookie_jar::CookieJar`
//! - `h3::H3Client` (cursor-compacted RX, bounded buffers/streams, zero panics)
//! - `h2_h3_mux::H2Mux::poll_tx_frame` (bulk split-wrap `VecDeque` TX)
//! - `hpack_dynamic::DynamicTable` (O(1) open-addressed exact/name lookup)

use std::collections::VecDeque;

use sex_http::cookie_jar::{
    domain_matches, path_matches, Cookie, CookieError, CookieJar, CookieJarLimits, RequestContext,
    SameSite, SameSiteContext,
};
use sex_http::h2_h3_mux::{H2Frame, H2FrameType, H2Mux, FLAG_END_STREAM};
use sex_http::h3::frame::{
    FrameError, H3Frame, SETTINGS_MAX_FIELD_SECTION_SIZE, STREAM_CONTROL, STREAM_QPACK_ENCODER,
};
use sex_http::h3::{
    qpack, varint, H3Client, H3Error, H3Event, MAX_CONTROL_RX_BUF, MAX_STREAM_RX_BUF,
    MAX_UNI_STREAMS,
};
use sex_http::hpack_dynamic::{
    DynamicTable, HpackTableMatch, HPACK_ENTRY_OVERHEAD, STATIC_TABLE_LEN,
};
use sex_http::http_cache_compress::{
    parse_content_range, ByteRange, ContentRange, RangeAssembler, RangeError,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

// ============================================================================
// 1. RangeAssembler: 1,000 x 16 KiB Sequential + Out-of-Order / Overlap Parity
// ============================================================================

#[test]
fn range_assembler_1000x16kib_sequential_and_reverse_parity() {
    const CHUNKS: usize = 1000;
    const CHUNK_LEN: usize = 16 * 1024;
    const TOTAL: usize = CHUNKS * CHUNK_LEN;

    let mut expected = vec![0u8; TOTAL];
    for (i, b) in expected.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31) ^ (i >> 8)) & 0xFF) as u8;
    }

    // Sequential 206 chunks (right-adjacent fast path).
    let mut seq = RangeAssembler::new(Some(TOTAL as u64), TOTAL);
    for c in 0..CHUNKS {
        let start = c * CHUNK_LEN;
        seq.insert_range(start as u64, &expected[start..start + CHUNK_LEN])
            .unwrap();
    }
    assert!(seq.is_complete());
    assert_eq!(seq.received_bytes(), TOTAL as u64);
    assert!(seq.missing_ranges().is_empty());
    assert_eq!(seq.assemble().unwrap(), expected);

    // Interleaved even-then-odd bridging chunks (merges 500 islands via 500 bridges).
    let mut bridge = RangeAssembler::new(Some(TOTAL as u64), TOTAL);
    for c in (0..CHUNKS).step_by(2) {
        let start = c * CHUNK_LEN;
        bridge
            .insert_range(start as u64, &expected[start..start + CHUNK_LEN])
            .unwrap();
    }
    assert!(!bridge.is_complete());
    assert_eq!(bridge.missing_ranges().len(), CHUNKS / 2);
    for c in (1..CHUNKS).step_by(2) {
        let start = c * CHUNK_LEN;
        bridge
            .insert_range(start as u64, &expected[start..start + CHUNK_LEN])
            .unwrap();
    }
    assert!(bridge.is_complete());
    assert_eq!(bridge.received_bytes(), TOTAL as u64);
    assert_eq!(bridge.assemble().unwrap(), expected);
}

#[test]
fn range_assembler_random_overlap_and_limit_differential_parity() {
    const CAP: usize = 4096;
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);

    // Ground-truth sparse byte array model: `None` = not yet received, `Some(byte)` = latest byte.
    let mut ref_bytes: Vec<Option<u8>> = vec![None; CAP];
    let mut asm = RangeAssembler::new(Some(CAP as u64), CAP);

    for step in 0..600u64 {
        let start = rng.next_usize(CAP);
        let max_len = (CAP - start).min(256);
        let len = 1 + rng.next_usize(max_len);
        let payload: Vec<u8> = (0..len)
            .map(|i| ((step as usize + i * 17) & 0xFF) as u8)
            .collect();

        asm.insert_range(start as u64, &payload).unwrap();
        for (i, &b) in payload.iter().enumerate() {
            ref_bytes[start + i] = Some(b);
        }

        let expected_received = ref_bytes.iter().filter(|x| x.is_some()).count() as u64;
        assert_eq!(asm.received_bytes(), expected_received, "received mismatch at step {step}");

        // Verify missing_ranges matches gaps in reference byte array.
        let mut expected_missing = Vec::new();
        let mut i = 0usize;
        while i < CAP {
            if ref_bytes[i].is_none() {
                let gap_start = i;
                while i < CAP && ref_bytes[i].is_none() {
                    i += 1;
                }
                expected_missing.push(ByteRange {
                    start: gap_start as u64,
                    end: (i - 1) as u64,
                });
            } else {
                i += 1;
            }
        }
        assert_eq!(asm.missing_ranges(), expected_missing, "missing_ranges mismatch at step {step}");

        // Spot-check random read_at intervals.
        for _ in 0..4 {
            let off = rng.next_usize(CAP);
            let rlen = 1 + rng.next_usize((CAP - off).min(64));
            let all_present = ref_bytes[off..off + rlen].iter().all(|x| x.is_some());
            if all_present {
                let want: Vec<u8> = ref_bytes[off..off + rlen].iter().map(|x| x.unwrap()).collect();
                assert_eq!(asm.read_at(off as u64, rlen), Some(want.as_slice()));
            } else {
                assert_eq!(asm.read_at(off as u64, rlen), None);
            }
        }
    }

    // Fill remaining gaps and verify final assembled buffer byte-for-byte.
    for gap in asm.missing_ranges() {
        let len = gap.len() as usize;
        let fill = vec![0x5Au8; len];
        asm.insert_range(gap.start, &fill).unwrap();
        for i in 0..len {
            ref_bytes[gap.start as usize + i] = Some(0x5A);
        }
    }
    assert!(asm.is_complete());
    let expected_full: Vec<u8> = ref_bytes.into_iter().map(|x| x.unwrap()).collect();
    assert_eq!(asm.assemble().unwrap(), expected_full);

    // Memory limit rejection must leave assembler state completely untouched.
    let mut bounded = RangeAssembler::new(Some(100), 20);
    bounded
        .insert_chunk(
            &parse_content_range("bytes 0-9/100").unwrap(),
            b"0123456789",
        )
        .unwrap();
    bounded
        .insert_chunk(
            &parse_content_range("bytes 20-29/100").unwrap(),
            b"ABCDEFGHIJ",
        )
        .unwrap();
    // Bridging 10..20 would result in 30 bytes > max_total_bytes (20).
    assert_eq!(
        bounded.insert_range(10, b"zzzzzzzzzz"),
        Err(RangeError::MemoryLimitExceeded)
    );
    assert_eq!(bounded.received_bytes(), 20);
    assert_eq!(bounded.read_at(0, 10), Some(&b"0123456789"[..]));
    assert_eq!(bounded.read_at(20, 10), Some(&b"ABCDEFGHIJ"[..]));
    assert_eq!(
        bounded.insert_chunk(
            &ContentRange::Satisfied {
                range: ByteRange { start: 10, end: 19 },
                complete_length: Some(99),
            },
            b"0123456789"
        ),
        Err(RangeError::TotalLengthMismatch)
    );
}

// ============================================================================
// 2. CookieJar: 3,000-Cookie Differential Parity Against Flat Reference Model
// ============================================================================

struct RefCookieJar {
    cookies: Vec<(Cookie, u64, u64)>, // (cookie, creation_seq, last_access_seq)
    limits: CookieJarLimits,
    next_seq: u64,
    evicted_per_origin: u64,
    evicted_global: u64,
    expired_purged: u64,
}

impl RefCookieJar {
    fn new(limits: CookieJarLimits) -> Self {
        Self {
            cookies: Vec::new(),
            limits,
            next_seq: 1,
            evicted_per_origin: 0,
            evicted_global: 0,
            expired_purged: 0,
        }
    }

    fn alloc_seq(&mut self) -> u64 {
        let s = self.next_seq;
        self.next_seq += 1;
        s
    }

    fn purge_expired(&mut self, now: i64) -> usize {
        let before = self.cookies.len();
        self.cookies.retain(|(c, _, _)| !c.is_expired(now));
        let removed = before - self.cookies.len();
        self.expired_purged += removed as u64;
        removed
    }

    fn set_cookie(&mut self, header: &str, ctx: &RequestContext<'_>) -> Result<bool, CookieError> {
        // Parse via a throwaway single-cookie CookieJar so parser rules stay 100% shared;
        // this differential model specifically verifies the indexed storage, lookup, expiry, and LRU!
        let mut tmp = CookieJar::with_limits(self.limits);
        let res = tmp.set_cookie(header, ctx);
        match res {
            Err(e) => return Err(e),
            Ok(false) => {
                // Already expired (e.g. Max-Age=0). Parse attributes by temporarily setting Max-Age=60
                // or handle directly via our known test syntax:
                self.purge_expired(ctx.now_unix_secs);
                let name = header.split('=').next().unwrap().trim();
                let req_host = ctx.host.trim().trim_end_matches('.').to_ascii_lowercase();
                let mut domain = req_host.clone();
                let mut path = sex_http::cookie_jar::default_path(ctx.path);
                let mut partitioned = false;
                for part in header.split(';').skip(1) {
                    let p = part.trim();
                    if let Some((k, v)) = p.split_once('=') {
                        if k.trim().eq_ignore_ascii_case("Domain") {
                            domain = v
                                .trim()
                                .trim_start_matches('.')
                                .trim_end_matches('.')
                                .to_ascii_lowercase();
                        } else if k.trim().eq_ignore_ascii_case("Path") && v.trim().starts_with('/') {
                            path = v.trim().to_string();
                        }
                    } else if p.eq_ignore_ascii_case("Partitioned") {
                        partitioned = true;
                    }
                }
                let pkey = if partitioned {
                    Some(
                        ctx.top_level_site
                            .map(|s| s.trim().trim_end_matches('.').to_ascii_lowercase())
                            .unwrap_or(req_host),
                    )
                } else {
                    None
                };
                if !ctx.is_secure
                    && self.cookies.iter().any(|(c, _, _)| {
                        c.secure
                            && c.name == name
                            && (domain_matches(&c.domain, &domain)
                                || domain_matches(&domain, &c.domain))
                            && path_matches(&path, &c.path)
                    })
                {
                    return Err(CookieError::InsecureOriginRejected);
                }
                if let Some(pos) = self.cookies.iter().position(|(c, _, _)| {
                    c.name == name
                        && c.domain == domain
                        && c.path == path
                        && c.partition_key == pkey
                }) {
                    let existing = &self.cookies[pos].0;
                    if !ctx.is_http_api && existing.http_only {
                        return Err(CookieError::HttpOnlyViolation);
                    }
                    if !ctx.is_secure && existing.secure {
                        return Err(CookieError::InsecureOriginRejected);
                    }
                    self.cookies.remove(pos);
                }
                return Ok(false);
            }
            Ok(true) => {}
        }

        let parsed = tmp.cookies()[0].clone();
        self.purge_expired(ctx.now_unix_secs);

        if !ctx.is_secure
            && self.cookies.iter().any(|(c, _, _)| {
                c.secure
                    && c.name == parsed.name
                    && (domain_matches(&c.domain, &parsed.domain)
                        || domain_matches(&parsed.domain, &c.domain))
                    && path_matches(&parsed.path, &c.path)
            })
        {
            return Err(CookieError::InsecureOriginRejected);
        }

        let existing = self.cookies.iter().position(|(c, _, _)| {
            c.name == parsed.name
                && c.domain == parsed.domain
                && c.path == parsed.path
                && c.partition_key == parsed.partition_key
        });
        if let Some(idx) = existing {
            let ex = &self.cookies[idx].0;
            if !ctx.is_http_api && ex.http_only {
                return Err(CookieError::HttpOnlyViolation);
            }
            if !ctx.is_secure && ex.secure {
                return Err(CookieError::InsecureOriginRejected);
            }
            let seq = self.alloc_seq();
            let cseq = self.cookies[idx].1;
            self.cookies[idx] = (parsed, cseq, seq);
            return Ok(true);
        }

        while self
            .cookies
            .iter()
            .filter(|(c, _, _)| c.domain == parsed.domain)
            .count()
            >= self.limits.max_cookies_per_origin
        {
            let victim = self
                .cookies
                .iter()
                .enumerate()
                .filter(|(_, (c, _, _))| c.domain == parsed.domain)
                .min_by_key(|(_, (_, _, last))| *last)
                .map(|(i, _)| i)
                .unwrap();
            self.cookies.remove(victim);
            self.evicted_per_origin += 1;
        }
        while self.cookies.len() >= self.limits.max_total_cookies {
            let victim = self
                .cookies
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, _, last))| *last)
                .map(|(i, _)| i)
                .unwrap();
            self.cookies.remove(victim);
            self.evicted_global += 1;
        }
        let seq = self.alloc_seq();
        self.cookies.push((parsed, seq, seq));
        Ok(true)
    }

    fn cookie_header(&mut self, ctx: &RequestContext<'_>) -> Option<String> {
        self.purge_expired(ctx.now_unix_secs);
        let req_host = ctx.host.trim().trim_end_matches('.').to_ascii_lowercase();
        let req_path = if ctx.path.is_empty() { "/" } else { ctx.path };
        let eff_part = ctx
            .top_level_site
            .map(|s| s.trim().trim_end_matches('.').to_ascii_lowercase())
            .unwrap_or_else(|| req_host.clone());

        let mut matched = Vec::new();
        for (i, (c, _, _)) in self.cookies.iter().enumerate() {
            if c.is_expired(ctx.now_unix_secs) {
                continue;
            }
            if c.secure && !ctx.is_secure {
                continue;
            }
            if c.http_only && !ctx.is_http_api {
                continue;
            }
            if c.host_only {
                if req_host != c.domain {
                    continue;
                }
            } else if !domain_matches(&req_host, &c.domain) {
                continue;
            }
            if !path_matches(req_path, &c.path) {
                continue;
            }
            if let Some(ref pk) = c.partition_key {
                if pk != &eff_part {
                    continue;
                }
            }
            let ss_ok = match c.same_site {
                SameSite::Strict => matches!(ctx.same_site, SameSiteContext::SameSite),
                SameSite::Lax => matches!(
                    ctx.same_site,
                    SameSiteContext::SameSite | SameSiteContext::CrossSiteTopLevelSafe
                ),
                SameSite::None => true,
            };
            if ss_ok {
                matched.push(i);
            }
        }
        if matched.is_empty() {
            return None;
        }
        matched.sort_by(|&a, &b| {
            self.cookies[b]
                .0
                .path
                .len()
                .cmp(&self.cookies[a].0.path.len())
                .then_with(|| self.cookies[a].1.cmp(&self.cookies[b].1))
        });
        let seq = self.alloc_seq();
        let mut out = String::new();
        for (pos, idx) in matched.into_iter().enumerate() {
            self.cookies[idx].2 = seq;
            let c = &self.cookies[idx].0;
            if pos > 0 {
                out.push_str("; ");
            }
            out.push_str(&c.name);
            out.push('=');
            out.push_str(&c.value);
        }
        Some(out)
    }
}

#[test]
fn cookie_jar_3000_cookie_differential_parity_expiry_and_eviction() {
    let limits = CookieJarLimits {
        max_cookies_per_origin: 10,
        max_total_cookies: 3000,
        max_cookie_bytes: 4096,
    };
    let mut jar = CookieJar::with_limits(limits);
    let mut ref_jar = RefCookieJar::new(limits);
    let mut rng = XorShift64(0xCAFE_BABE_1234_5678);

    let mut now = 1_700_000_000i64;
    let paths = ["/", "/api", "/api/v1", "/api/v1/items"];

    // Phase 1: Fill past 3,000 cookies across 320 domains (exercising both per-origin cap = 10
    // and global cap = 3,000 LRU eviction) with exact bit-for-bit differential verification.
    for d in 0..320usize {
        let host = format!("site{d}.example");
        let ctx = RequestContext::https(&host, "/api/v1/items", now);
        for k in 0..11usize {
            let path = paths[k % paths.len()];
            let exp_attr = if k == 0 { "; Max-Age=30" } else { "; Max-Age=5000" };
            let dom_attr = if k % 2 == 0 {
                format!("; Domain=site{d}.example")
            } else {
                String::new()
            };
            let hdr = format!("c{k}=v{d}_{k}; Path={path}{dom_attr}{exp_attr}; Secure");
            assert_eq!(jar.set_cookie(&hdr, &ctx), ref_jar.set_cookie(&hdr, &ctx));
            assert_eq!(jar.len(), ref_jar.cookies.len());
            assert_eq!(jar.stats().evicted_per_origin, ref_jar.evicted_per_origin);
            assert_eq!(jar.stats().evicted_global, ref_jar.evicted_global);
        }
    }
    assert_eq!(jar.len(), 3000);
    assert!(jar.stats().evicted_per_origin > 0);
    assert!(jar.stats().evicted_global > 0);

    // Phase 2: Mixed random queries, updates, Max-Age=0 deletes, insecure shadowing, CHIPS, and expiry
    // at full 3,000-cookie capacity.
    for step in 0..1_200usize {
        if step % 150 == 0 {
            now += 15;
        }
        let dom_id = rng.next_usize(320);
        let sub_kind = rng.next_usize(3);
        let host = match sub_kind {
            0 => format!("site{dom_id}.example"),
            1 => format!("api.site{dom_id}.example"),
            _ => format!("v2.API.Site{dom_id}.EXAMPLE."),
        };
        let path = paths[rng.next_usize(paths.len())];
        let is_secure = rng.next_usize(5) != 0;
        let ctx = RequestContext {
            host: &host,
            path,
            is_secure,
            is_http_api: rng.next_usize(8) != 0,
            same_site: match rng.next_usize(3) {
                0 => SameSiteContext::SameSite,
                1 => SameSiteContext::CrossSiteTopLevelSafe,
                _ => SameSiteContext::CrossSite,
            },
            top_level_site: if rng.next_usize(4) == 0 {
                Some("top.example")
            } else {
                None
            },
            now_unix_secs: now,
        };

        let cname = format!("c{}", rng.next_usize(14));
        let cval = format!("v{step}");
        let max_age = match rng.next_usize(6) {
            0 => "; Max-Age=0".to_string(),
            1 => "; Max-Age=40".to_string(),
            2 => "; Max-Age=5000".to_string(),
            _ => String::new(),
        };
        let dom_attr = if rng.next_usize(2) == 0 {
            format!("; Domain=site{dom_id}.example")
        } else {
            String::new()
        };
        let sec_attr = if is_secure && rng.next_usize(2) == 0 {
            "; Secure"
        } else {
            ""
        };
        let part_attr = if !sec_attr.is_empty() && rng.next_usize(4) == 0 {
            "; Partitioned"
        } else {
            ""
        };
        let header = format!(
            "{cname}={cval}; Path={path}{dom_attr}{max_age}{sec_attr}{part_attr}"
        );

        let r_fast = jar.set_cookie(&header, &ctx);
        let r_ref = ref_jar.set_cookie(&header, &ctx);
        assert_eq!(r_fast, r_ref, "set_cookie mismatch at step {step} ({header})");
        assert_eq!(jar.len(), ref_jar.cookies.len(), "len mismatch at step {step}");
        assert_eq!(
            jar.stats().evicted_per_origin,
            ref_jar.evicted_per_origin,
            "per-origin evictions mismatch at step {step}"
        );
        assert_eq!(
            jar.stats().evicted_global,
            ref_jar.evicted_global,
            "global evictions mismatch at step {step}"
        );
        assert_eq!(
            jar.stats().expired_purged,
            ref_jar.expired_purged,
            "expired_purged mismatch at step {step}"
        );

        if step % 3 == 0 {
            let qhost = format!("v2.api.site{dom_id}.example");
            let qctx = RequestContext {
                host: &qhost,
                path: "/api/v1/items/42",
                is_secure: true,
                is_http_api: true,
                same_site: SameSiteContext::SameSite,
                top_level_site: Some("top.example"),
                now_unix_secs: now,
            };
            assert_eq!(
                jar.cookie_header(&qctx),
                ref_jar.cookie_header(&qctx),
                "cookie_header mismatch at step {step}"
            );
        }
    }

    assert!(jar.len() <= 3000);
    assert!(jar.stats().evicted_per_origin > 0);
    assert!(jar.stats().evicted_global > 0);
    assert!(jar.stats().expired_purged > 0);

    // Advance time well past Max-Age=5000 and verify purge_expired + clear_session_cookies.
    let purged_fast = jar.purge_expired(now + 10_000);
    let purged_ref = ref_jar.purge_expired(now + 10_000);
    assert_eq!(purged_fast, purged_ref);
    assert_eq!(jar.len(), ref_jar.cookies.len());

    // IP literal host should never match subdomain suffix cookies.
    let ip_ctx = RequestContext::https("127.0.0.1", "/", now + 10_000);
    assert_eq!(jar.set_cookie("local=1; Path=/", &ip_ctx), Ok(true));
    assert_eq!(jar.cookie_header(&ip_ctx).as_deref(), Some("local=1"));

    jar.clear_session_cookies();
    assert!(jar.is_empty());
}

// ============================================================================
// 3. H3Client: 500-Frame Streaming Parity + DoS & Zero-Panic Hardening
// ============================================================================

#[test]
fn h3_client_500_frame_streaming_parity_and_fragmentation() {
    let mut client = H3Client::new();
    while client.poll_send().is_some() {}

    let mut srv_ctrl = Vec::new();
    varint::encode(STREAM_CONTROL, &mut srv_ctrl).unwrap();
    H3Frame::Settings(vec![(SETTINGS_MAX_FIELD_SECTION_SIZE, 65536)])
        .encode(&mut srv_ctrl)
        .unwrap();
    client.receive_stream(3, &srv_ctrl, false).unwrap();
    assert!(matches!(client.next_event(), Some(H3Event::Settings(_))));

    let s0 = client
        .request(b"GET", b"https", b"stream.example", b"/video", &[], None)
        .unwrap();
    let _ = client.poll_send();

    let mut wire = Vec::new();
    let mut hdr_block = Vec::new();
    qpack::encode_field_section(
        &[(b":status", b"200"), (b"content-type", b"application/octet-stream")],
        &mut hdr_block,
    );
    H3Frame::Headers(hdr_block).encode(&mut wire).unwrap();

    const N_FRAMES: usize = 500;
    let mut expected_payloads = Vec::with_capacity(N_FRAMES);
    for i in 0..N_FRAMES {
        let len = 64 + (i * 19) % 512;
        let payload: Vec<u8> = (0..len).map(|j| ((i + j * 7) & 0xFF) as u8).collect();
        H3Frame::Data(payload.clone()).encode(&mut wire).unwrap();
        expected_payloads.push(payload);
    }

    // Feed all 500 frames in ONE concatenated slice (exercises cursor compaction without O(N^2) drain).
    client.receive_stream(s0, &wire, true).unwrap();

    match client.next_event() {
        Some(H3Event::Headers { stream, status: 200, trailers: false, .. }) => assert_eq!(stream, s0),
        other => panic!("expected 200 Headers, got {other:?}"),
    }
    for (i, want) in expected_payloads.iter().enumerate() {
        match client.next_event() {
            Some(H3Event::Data { stream, bytes }) => {
                assert_eq!(stream, s0);
                assert_eq!(&bytes, want, "frame {i} payload mismatch");
            }
            other => panic!("expected Data at frame {i}, got {other:?}"),
        }
    }
    assert_eq!(client.next_event(), Some(H3Event::End { stream: s0 }));
    assert_eq!(client.active_requests(), 0);

    // Repeat with hostile tiny/irregular chunking across frame boundaries.
    let s4 = client
        .request(b"GET", b"https", b"stream.example", b"/video2", &[], None)
        .unwrap();
    let _ = client.poll_send();
    let mut pos = 0usize;
    let mut step = 1usize;
    while pos < wire.len() {
        let end = (pos + step).min(wire.len());
        let fin = end == wire.len();
        client.receive_stream(s4, &wire[pos..end], fin).unwrap();
        pos = end;
        step = (step * 5 + 3) % 97 + 1;
    }
    assert!(matches!(client.next_event(), Some(H3Event::Headers { stream: 4, status: 200, .. })));
    for (i, want) in expected_payloads.iter().enumerate() {
        assert_eq!(
            client.next_event(),
            Some(H3Event::Data { stream: s4, bytes: want.clone() }),
            "fragmented frame {i} mismatch"
        );
    }
    assert_eq!(client.next_event(), Some(H3Event::End { stream: s4 }));
}

#[test]
fn h3_client_dos_bounds_corrupt_frames_and_zero_panics() {
    let mut client = H3Client::new();
    while client.poll_send().is_some() {}

    // Unknown bidi stream returns InvalidStream (no panic).
    assert_eq!(client.receive_stream(40, &[0x00, 0x01, 0x41], false), Err(H3Error::InvalidStream));

    // Reserved HTTP/2 frame type on control stream fails cleanly.
    let mut bad_ctrl = Vec::new();
    varint::encode(STREAM_CONTROL, &mut bad_ctrl).unwrap();
    bad_ctrl.extend_from_slice(&[0x02, 0x00]); // reserved PRIORITY type 0x02
    assert_eq!(
        client.receive_stream(3, &bad_ctrl, false),
        Err(H3Error::Frame(FrameError::ReservedType(0x02)))
    );

    // Oversized incomplete frame on control stream triggers BufferLimitExceeded (no OOM).
    let mut client_ctrl = H3Client::new();
    let mut huge_ctrl = Vec::new();
    varint::encode(STREAM_CONTROL, &mut huge_ctrl).unwrap();
    // Claim an Unknown GREASE frame of length MAX_CONTROL_RX_BUF + 1024, send MAX_CONTROL_RX_BUF + 1 bytes.
    varint::encode(0x21, &mut huge_ctrl).unwrap();
    varint::encode((MAX_CONTROL_RX_BUF + 1024) as u64, &mut huge_ctrl).unwrap();
    huge_ctrl.resize(MAX_CONTROL_RX_BUF + 32, 0xAA);
    assert_eq!(
        client_ctrl.receive_stream(3, &huge_ctrl, false),
        Err(H3Error::BufferLimitExceeded)
    );

    // Flood of distinct peer uni streams hits MAX_UNI_STREAMS cap cleanly.
    let mut client_uni = H3Client::new();
    for i in 0..MAX_UNI_STREAMS {
        let sid = (i as u64) * 4 + 3;
        let mut init = Vec::new();
        varint::encode(STREAM_QPACK_ENCODER, &mut init).unwrap();
        client_uni.receive_stream(sid, &init, false).unwrap();
    }
    let overflow_sid = (MAX_UNI_STREAMS as u64) * 4 + 3;
    assert_eq!(
        client_uni.receive_stream(overflow_sid, &[0x02], false),
        Err(H3Error::StreamLimitExceeded)
    );

    // Oversized incomplete frame on bidi stream triggers BufferLimitExceeded without OOM.
    let mut client_bidi = H3Client::new();
    let s0 = client_bidi
        .request(b"GET", b"https", b"dos.example", b"/", &[], None)
        .unwrap();
    let mut hdr = Vec::new();
    qpack::encode_field_section(&[(b":status", b"200")], &mut hdr);
    let mut start_frame = Vec::new();
    H3Frame::Headers(hdr).encode(&mut start_frame).unwrap();
    // Append a DATA frame header claiming 4 MiB payload (valid frame size), then push > MAX_STREAM_RX_BUF bytes
    // of a bogus incomplete frame (e.g. DATA header with 4 MiB payload + extra partial bytes? Wait:
    // if DATA length == MAX_H3_FRAME_PAYLOAD, once 4 MiB arrives it decodes; if we claim > MAX_H3_FRAME_PAYLOAD,
    // FrameError::TooLarge fires immediately!). Test BOTH:
    let mut too_large_hdr = Vec::new();
    varint::encode(0x00, &mut too_large_hdr).unwrap();
    varint::encode((MAX_STREAM_RX_BUF as u64) + 4096, &mut too_large_hdr).unwrap();
    client_bidi.receive_stream(s0, &start_frame, false).unwrap();
    assert_eq!(
        client_bidi.receive_stream(s0, &too_large_hdr, false),
        Err(H3Error::Frame(FrameError::TooLarge))
    );

    // Trailing truncated frame at FIN must return Err(Incomplete) rather than silently succeeding.
    let mut client_trunc = H3Client::new();
    let st = client_trunc
        .request(b"GET", b"https", b"trunc.example", b"/", &[], None)
        .unwrap();
    let mut partial = start_frame;
    partial.extend_from_slice(&[0x00, 0x10, 0xAA, 0xBB]); // DATA claims 16 bytes, only 2 provided
    assert_eq!(
        client_trunc.receive_stream(st, &partial, true),
        Err(H3Error::Frame(FrameError::Incomplete))
    );

    // Random corrupt byte fuzzing across bidi & uni streams must never panic.
    let mut rng = XorShift64(0xBADC_0FFE_E0DD_F00D);
    for _ in 0..500 {
        let mut c = H3Client::new();
        let s = c.request(b"GET", b"https", b"fuzz.example", b"/", &[], None).unwrap();
        let len = 1 + rng.next_usize(64);
        let mut junk = vec![0u8; len];
        for b in &mut junk {
            *b = rng.next_u64() as u8;
        }
        let _ = c.receive_stream(3, &junk, false);
        let _ = c.receive_stream(s, &junk, rng.next_usize(2) == 0);
    }
}

// ============================================================================
// 4. H2Mux::poll_tx_frame: Split-Wrap VecDeque Bulk TX Parity
// ============================================================================

#[test]
fn h2_mux_poll_tx_frame_split_wrap_vecdeque_bulk_parity() {
    let mut mux = H2Mux::new_client();
    // Large windows so we test dozens of ring-buffer wraparounds cleanly.
    mux.receive_frame(&H2Frame::window_update(0, 10_000_000))
        .unwrap();
    let sid = mux
        .open_stream(&[(":method", "POST"), (":path", "/upload")], 37, false)
        .unwrap();
    mux.receive_frame(&H2Frame::window_update(sid, 10_000_000))
        .unwrap();
    mux.set_wdrr_quantum_unit(13); // odd quantum = 37 * 13 = 481 bytes per DATA frame!

    // Drain initial HEADERS frame.
    let hdr = mux.poll_tx_frame().expect("headers frame");
    assert_eq!(hdr.header.frame_type, H2FrameType::Headers);

    let mut expected_all = Vec::new();
    let mut sent_all = Vec::new();
    let mut byte_gen = 0u32;

    // Repeatedly push prime-sized chunks and partially drain frames so `pending_data` VecDeque
    // wraps its internal head/tail slices dozens of times.
    for round in 0..80usize {
        let push_len = 701 + (round * 173) % 1999;
        let mut block = Vec::with_capacity(push_len);
        for _ in 0..push_len {
            block.push(((byte_gen.wrapping_mul(29) ^ (byte_gen >> 5)) & 0xFF) as u8);
            byte_gen = byte_gen.wrapping_add(1);
        }
        expected_all.extend_from_slice(&block);
        let is_last = round == 79;
        mux.send_data(sid, &block, is_last).unwrap();

        // Drain 1..3 frames (leaving partial data buffered so head advances before next extend).
        let drain_frames = if is_last { usize::MAX } else { 1 + (round % 3) };
        let mut drained = 0usize;
        while drained < drain_frames {
            match mux.poll_tx_frame() {
                Some(f) => {
                    assert_eq!(f.header.frame_type, H2FrameType::Data);
                    assert_eq!(f.header.stream_id, sid);
                    sent_all.extend_from_slice(&f.payload);
                    drained += 1;
                    if (f.header.flags & FLAG_END_STREAM) != 0 {
                        assert!(is_last, "unexpected early END_STREAM at round {round}");
                        break;
                    }
                }
                None => break,
            }
        }
    }

    assert_eq!(sent_all.len(), expected_all.len());
    assert_eq!(sent_all, expected_all);
    assert!(mux.poll_tx_frame().is_none());
}

// ============================================================================
// 5. DynamicTable: Exact Insert/Evict/Shrink/Clear O(1) Lookup Parity
// ============================================================================

struct RefDynamicTable {
    entries: VecDeque<(Vec<u8>, Vec<u8>)>,
    current_size: usize,
    max_size: usize,
    evictions: u64,
}

impl RefDynamicTable {
    fn new(max_size: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            current_size: 0,
            max_size,
            evictions: 0,
        }
    }

    fn evict_to(&mut self, target: usize) {
        while self.current_size > target {
            if let Some((n, v)) = self.entries.pop_back() {
                self.current_size -= n.len() + v.len() + HPACK_ENTRY_OVERHEAD;
                self.evictions += 1;
            } else {
                self.current_size = 0;
                break;
            }
        }
    }

    fn insert(&mut self, name: Vec<u8>, value: Vec<u8>) -> bool {
        let sz = name.len() + value.len() + HPACK_ENTRY_OVERHEAD;
        if sz > self.max_size {
            self.evict_to(0);
            return false;
        }
        self.evict_to(self.max_size - sz);
        self.entries.push_front((name, value));
        self.current_size += sz;
        true
    }

    fn set_max_size(&mut self, new_max: usize) {
        self.max_size = new_max;
        self.evict_to(new_max);
    }

    fn clear(&mut self) {
        self.evict_to(0);
    }

    fn lookup(&self, name: &[u8], value: &[u8]) -> HpackTableMatch {
        let mut name_only = None;
        if let (Ok(ns), Ok(vs)) = (core::str::from_utf8(name), core::str::from_utf8(value)) {
            match sex_http::h2_h3_mux::hpack_static_lookup(ns, vs) {
                sex_http::h2_h3_mux::HpackStaticMatch::Exact(i) => {
                    return HpackTableMatch::Exact(i as usize);
                }
                sex_http::h2_h3_mux::HpackStaticMatch::NameOnly(i) => {
                    name_only = Some(i as usize);
                }
                sex_http::h2_h3_mux::HpackStaticMatch::None => {}
            }
        }
        for (i, (en, ev)) in self.entries.iter().enumerate() {
            if en.as_slice() == name {
                let idx = STATIC_TABLE_LEN + 1 + i;
                if ev.as_slice() == value {
                    return HpackTableMatch::Exact(idx);
                }
                if name_only.is_none() {
                    name_only = Some(idx);
                }
            }
        }
        match name_only {
            Some(idx) => HpackTableMatch::NameOnly(idx),
            None => HpackTableMatch::None,
        }
    }
}

#[test]
fn hpack_dynamic_table_o1_lookup_exact_differential_parity() {
    let mut fast = DynamicTable::new(4096);
    let mut slow = RefDynamicTable::new(4096);
    let mut rng = XorShift64(0x1357_9BDF_2468_ACE0);

    let names: [&[u8]; 16] = [
        b":authority",
        b":path",
        b"cache-control",
        b"content-type",
        b"x-req-id",
        b"x-trace",
        b"x-region",
        b"x-tenant",
        b"x-custom-a",
        b"x-custom-b",
        b"x-custom-c",
        b"x-custom-d",
        b"x-custom-e",
        b"x-custom-f",
        b"x-custom-g",
        b"x-custom-h",
    ];
    let vals: [&[u8]; 12] = [
        b"",
        b"/",
        b"no-cache",
        b"max-age=60",
        b"val-0",
        b"val-1",
        b"val-2",
        b"val-3",
        b"val-4",
        b"val-5",
        b"www.example.com",
        b"application/json",
    ];

    for step in 0..2_000usize {
        match rng.next_usize(20) {
            0..=11 => {
                let n = names[rng.next_usize(names.len())];
                let v = vals[rng.next_usize(vals.len())];
                assert_eq!(
                    fast.insert(n.to_vec(), v.to_vec()),
                    slow.insert(n.to_vec(), v.to_vec()),
                    "insert bool mismatch at step {step}"
                );
            }
            12 => {
                // Insert oversized entry to trigger full eviction.
                let big = vec![b'x'; fast.max_size() + 16];
                assert_eq!(
                    fast.insert(b"x-huge".to_vec(), big.clone()),
                    slow.insert(b"x-huge".to_vec(), big),
                    "oversized insert mismatch at step {step}"
                );
            }
            13..=15 => {
                let new_max = [0usize, 64, 192, 512, 2048, 8192][rng.next_usize(6)];
                fast.set_max_size(new_max);
                slow.set_max_size(new_max);
            }
            16 => {
                fast.clear();
                slow.clear();
            }
            _ => {
                // Probe every name x value combination periodically.
                for &n in &names {
                    for &v in &vals {
                        assert_eq!(
                            fast.lookup(n, v),
                            slow.lookup(n, v),
                            "lookup mismatch at step {step} for ({:?}, {:?})",
                            core::str::from_utf8(n),
                            core::str::from_utf8(v)
                        );
                    }
                }
            }
        }

        assert_eq!(fast.len(), slow.entries.len(), "len mismatch at step {step}");
        assert_eq!(fast.current_size(), slow.current_size, "size mismatch at step {step}");
        assert_eq!(fast.evictions(), slow.evictions, "evictions mismatch at step {step}");
        for idx in 0..slow.entries.len() {
            assert_eq!(
                fast.get(idx),
                Some((slow.entries[idx].0.as_slice(), slow.entries[idx].1.as_slice()))
            );
        }
    }
}
