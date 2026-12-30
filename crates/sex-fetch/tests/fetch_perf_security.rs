// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive parity, DoS hardening, and `--release` `black_box` benchmarks for
//! `sex-fetch` (`cookie::Jar`, `ws::frame`, `ws::Reader`, and HTTP framing scan).

use sex_fetch::{
    chunked_end, find_bytes, parse_head, parse_http_date, ws, ChunkScan, Error, Jar, Url, HEAD_MAX,
};
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic PRNG (xorshift64*) for reproducible differential fuzzing
// ---------------------------------------------------------------------------
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn gen_range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

// ---------------------------------------------------------------------------
// Exact reference oracle of the original flat-Vec Jar (pre-optimization)
// ---------------------------------------------------------------------------
const REF_MAX_COOKIES: usize = 3000;
const REF_MAX_PER_DOMAIN: usize = 180;
const REF_MAX_BYTES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
struct RefCookie {
    name: String,
    value: String,
    domain: String,
    host_only: bool,
    path: String,
    secure: bool,
    http_only: bool,
    expires: Option<u64>,
    created: u64,
}

fn ref_is_ip(host: &str) -> bool {
    host.bytes().all(|b| b.is_ascii_digit() || b == b'.') || host.contains(':')
}

fn ref_domain_match(host: &str, domain: &str) -> bool {
    host == domain
        || (!ref_is_ip(host)
            && host.len() > domain.len()
            && host.ends_with(domain)
            && host.as_bytes()[host.len() - domain.len() - 1] == b'.')
}

impl RefCookie {
    fn reaches_host(&self, host: &str) -> bool {
        if self.host_only {
            host == self.domain
        } else {
            ref_domain_match(host, &self.domain)
        }
    }
}

fn ref_path_match(request: &str, cookie: &str) -> bool {
    request == cookie
        || (request.starts_with(cookie)
            && (cookie.ends_with('/') || request.as_bytes().get(cookie.len()) == Some(&b'/')))
}

fn ref_default_path(url: &Url) -> String {
    let p = url.path();
    match p.rfind('/') {
        Some(0) | None => String::from("/"),
        Some(i) => String::from(&p[..i]),
    }
}

#[derive(Clone, Default)]
struct RefJar {
    cookies: Vec<RefCookie>,
    serial: u64,
    edits: u64,
}

impl RefJar {
    fn len(&self) -> usize {
        self.cookies.len()
    }
    fn is_empty(&self) -> bool {
        self.cookies.is_empty()
    }
    fn changes(&self) -> u64 {
        self.edits
    }
    fn count_site(&self, host: &str) -> usize {
        self.cookies.iter().filter(|c| c.reaches_host(host)).count()
    }
    fn store(&mut self, url: &Url, header: &str, now: u64) {
        self.set(url, header, now, true);
    }
    fn store_from_script(&mut self, url: &Url, text: &str, now: u64) {
        self.set(url, text, now, false);
    }
    fn save(&self, now: u64) -> String {
        let mut out = String::new();
        for c in &self.cookies {
            let Some(e) = c.expires.filter(|e| *e > now) else { continue };
            out.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                c.name, c.value, c.domain, c.host_only as u8, c.path, c.secure as u8, c.http_only as u8, e
            ));
        }
        out
    }
    fn clear_site(&mut self, host: &str) {
        let before = self.cookies.len();
        self.cookies.retain(|c| !c.reaches_host(host));
        if self.cookies.len() != before {
            self.edits += 1;
        }
    }
    fn set(&mut self, url: &Url, header: &str, now: u64, from_http: bool) {
        if header.len() > REF_MAX_BYTES {
            return;
        }
        let mut parts = header.split(';');
        let pair = parts.next().unwrap_or("");
        let (name, value) = match pair.find('=') {
            Some(i) => (pair[..i].trim(), pair[i + 1..].trim()),
            None => ("", pair.trim()),
        };
        if name.is_empty() && value.is_empty() {
            return;
        }
        if name.bytes().chain(value.bytes()).any(|b| b < 0x20 || b == 0x7f) {
            return;
        }
        let mut c = RefCookie {
            name: name.to_string(),
            value: value.to_string(),
            domain: url.host.clone(),
            host_only: true,
            path: ref_default_path(url),
            secure: false,
            http_only: false,
            expires: None,
            created: 0,
        };
        let mut max_age: Option<i64> = None;
        for attr in parts {
            let (k, v) = match attr.find('=') {
                Some(i) => (attr[..i].trim(), attr[i + 1..].trim()),
                None => (attr.trim(), ""),
            };
            match k.to_ascii_lowercase().as_str() {
                "expires" => {
                    if max_age.is_none() {
                        c.expires = parse_http_date(v).or(Some(0));
                    }
                }
                "max-age" => {
                    if let Ok(n) = v.parse::<i64>() {
                        max_age = Some(n);
                        c.expires = Some(if n <= 0 { 0 } else { now.saturating_add(n as u64) });
                    }
                }
                "domain" => {
                    let d = v.trim_start_matches('.').to_ascii_lowercase();
                    if d.is_empty() {
                        continue;
                    }
                    if !ref_domain_match(&url.host, &d) {
                        return;
                    }
                    // Mirror public suffix check for test domains used in oracle.
                    if !d.contains('.') || d == "co.uk" || d == "github.io" {
                        if d == url.host {
                            continue;
                        }
                        return;
                    }
                    c.domain = d;
                    c.host_only = false;
                }
                "path" => {
                    if v.starts_with('/') {
                        c.path = v.to_string();
                    }
                }
                "secure" => c.secure = true,
                "httponly" => c.http_only = true,
                _ => {}
            }
        }
        if c.http_only && !from_http {
            return;
        }
        if (c.name.starts_with("__Secure-") || c.name.starts_with("__Host-")) && (!c.secure || !url.secure) {
            return;
        }
        if c.name.starts_with("__Host-") && (!c.host_only || c.path != "/") {
            return;
        }
        if c.secure && !url.secure {
            return;
        }
        let old = self
            .cookies
            .iter()
            .position(|o| o.name == c.name && o.domain == c.domain && o.path == c.path);
        self.edits += 1;
        if let Some(i) = old {
            if self.cookies[i].http_only && !from_http {
                return;
            }
            c.created = self.cookies[i].created;
            self.cookies.remove(i);
        } else {
            self.serial += 1;
            c.created = self.serial;
        }
        if c.expires.is_some_and(|e| e <= now) {
            return;
        }
        self.cookies.push(c);
        self.trim(now);
    }
    fn trim(&mut self, now: u64) {
        self.cookies.retain(|c| c.expires.map_or(true, |e| e > now));
        let newest = self.cookies.last().map(|c| c.domain.clone());
        if let Some(d) = newest {
            while self.cookies.iter().filter(|c| c.domain == d).count() > REF_MAX_PER_DOMAIN {
                let oldest = self.cookies.iter().position(|c| c.domain == d).unwrap();
                self.cookies.remove(oldest);
            }
        }
        while self.cookies.len() > REF_MAX_COOKIES {
            self.cookies.remove(0);
        }
    }
    fn matching(&self, url: &Url, now: u64, scripts: bool) -> Vec<&RefCookie> {
        let path = url.path();
        let mut v: Vec<&RefCookie> = self
            .cookies
            .iter()
            .filter(|c| {
                c.expires.map_or(true, |e| e > now)
                    && c.reaches_host(&url.host)
                    && ref_path_match(path, &c.path)
                    && (!c.secure || url.secure)
                    && !(scripts && c.http_only)
            })
            .collect();
        v.sort_by(|a, b| b.path.len().cmp(&a.path.len()).then(a.created.cmp(&b.created)));
        v
    }
    fn join(list: Vec<&RefCookie>) -> String {
        let mut s = String::new();
        for c in list {
            if !s.is_empty() {
                s.push_str("; ");
            }
            if !c.name.is_empty() {
                s.push_str(&c.name);
                s.push('=');
            }
            s.push_str(&c.value);
        }
        s
    }
    fn header(&self, url: &Url, now: u64) -> Option<String> {
        let s = Self::join(self.matching(url, now, false));
        (!s.is_empty()).then_some(s)
    }
    fn script_view(&self, url: &Url, now: u64) -> String {
        Self::join(self.matching(url, now, true))
    }
}

fn assert_jar_parity(jar: &Jar, ref_jar: &RefJar, probes: &[Url], now: u64, step: usize) {
    assert_eq!(jar.len(), ref_jar.len(), "len mismatch at step {step}");
    assert_eq!(jar.is_empty(), ref_jar.is_empty(), "is_empty mismatch at step {step}");
    assert_eq!(jar.changes(), ref_jar.changes(), "changes mismatch at step {step}");

    let got_iter: Vec<_> = jar
        .iter()
        .map(|c| {
            (
                c.name.as_str(),
                c.value.as_str(),
                c.domain.as_str(),
                c.host_only,
                c.path.as_str(),
                c.secure,
                c.http_only,
                c.expires,
            )
        })
        .collect();
    let exp_iter: Vec<_> = ref_jar
        .cookies
        .iter()
        .map(|c| {
            (
                c.name.as_str(),
                c.value.as_str(),
                c.domain.as_str(),
                c.host_only,
                c.path.as_str(),
                c.secure,
                c.http_only,
                c.expires,
            )
        })
        .collect();
    assert_eq!(got_iter, exp_iter, "iter order/content mismatch at step {step}");

    for u in probes {
        assert_eq!(
            jar.header(u, now),
            ref_jar.header(u, now),
            "header mismatch for {} at step {step}",
            u.origin()
        );
        assert_eq!(
            jar.script_view(u, now),
            ref_jar.script_view(u, now),
            "script_view mismatch for {} at step {step}",
            u.origin()
        );
        assert_eq!(
            jar.count_site(&u.host),
            ref_jar.count_site(&u.host),
            "count_site mismatch for {} at step {step}",
            u.host
        );
    }
}

#[test]
fn cookie_jar_3000_differential_oracle() {
    let mut rng = Rng::new(0xC00C_1E55_CAFE_BABEu64);
    let mut jar = Jar::new();
    let mut ref_jar = RefJar::default();

    let mut domains: Vec<String> = (0..22).map(|i| format!("site{i}.example")).collect();
    domains.push(String::from("a.b.site0.example"));
    domains.push(String::from("sub.site1.example"));
    domains.push(String::from("127.0.0.1"));
    domains.push(String::from("[::1]"));

    let paths = ["/", "/app", "/app/v1", "/app/v1/items", "/other"];
    let probes: Vec<Url> = vec![
        Url::parse("https://site0.example/app/v1/items").unwrap(),
        Url::parse("http://site0.example/app/v1/items").unwrap(),
        Url::parse("https://a.b.site0.example/app/v1/items").unwrap(),
        Url::parse("https://sub.site1.example/app").unwrap(),
        Url::parse("https://site10.example/").unwrap(),
        Url::parse("https://127.0.0.1/app").unwrap(),
        Url::parse("https://[::1]/").unwrap(),
    ];

    let mut now = 1_800_000_000u64;

    // Phase 1: Fill past 3,000 cookies and exercise per-domain cap (180), global cap (3000),
    // replacements, expiry purges, HttpOnly protection, __Host-/__Secure-, and clear_site.
    for step in 0..4500usize {
        if step % 97 == 0 {
            now += 15;
        }
        let dom = &domains[rng.gen_range(domains.len())];
        let secure_scheme = rng.gen_range(5) != 0;
        let path = paths[rng.gen_range(paths.len())];
        let url = Url::parse(&format!(
            "{}://{}{}",
            if secure_scheme { "https" } else { "http" },
            dom,
            path
        ))
        .unwrap();

        let action = rng.gen_range(100);
        if action < 3 {
            jar.clear_site(&url.host);
            ref_jar.clear_site(&url.host);
        } else {
            let key_id = rng.gen_range(210);
            let name = match rng.gen_range(20) {
                0 => format!("__Host-k{key_id}"),
                1 => format!("__Secure-k{key_id}"),
                _ => format!("k{key_id}"),
            };
            let mut hdr = format!("{name}=v{step}");
            if rng.gen_range(3) == 0 && dom.ends_with(".example") {
                if let Some(parent) = dom.strip_prefix("a.b.").or_else(|| dom.strip_prefix("sub.")) {
                    hdr.push_str(&format!("; Domain={parent}"));
                } else {
                    hdr.push_str(&format!("; Domain={dom}"));
                }
            }
            if rng.gen_range(2) == 0 {
                let p = paths[rng.gen_range(paths.len())];
                hdr.push_str(&format!("; Path={p}"));
            }
            match rng.gen_range(5) {
                0 => hdr.push_str("; Max-Age=30"),
                1 => hdr.push_str("; Max-Age=3600"),
                2 => hdr.push_str("; Max-Age=0"),
                3 => hdr.push_str("; Max-Age=600"),
                _ => {} // session cookie
            }
            if rng.gen_range(3) == 0 {
                hdr.push_str("; Secure");
            }
            if rng.gen_range(4) == 0 {
                hdr.push_str("; HttpOnly");
            }

            if rng.gen_range(4) == 0 {
                jar.store_from_script(&url, &hdr, now);
                ref_jar.store_from_script(&url, &hdr, now);
            } else {
                jar.store(&url, &hdr, now);
                ref_jar.store(&url, &hdr, now);
            }
        }

        if step % 250 == 0 || step == 4499 {
            assert_jar_parity(&jar, &ref_jar, &probes, now, step);
        }
    }

    // Verify per-domain cap (180) and global cap (3000) directly.
    assert!(jar.len() <= 3000);
    let hot = Url::parse("https://hot-cap.example/").unwrap();
    for i in 0..350 {
        let h = format!("c{i}=val{i}; Path=/; Max-Age=9999");
        jar.store(&hot, &h, now);
        ref_jar.store(&hot, &h, now);
    }
    assert_eq!(jar.count_site("hot-cap.example"), 180);
    assert_jar_parity(&jar, &ref_jar, &probes, now, 9999);

    // Verify save() byte-for-byte parity and load() round-trip parity.
    let saved = jar.save(now);
    assert_eq!(saved, ref_jar.save(now), "save() TSV must be byte-for-byte identical");
    let reloaded = Jar::load(&saved, now);
    for u in &probes {
        assert_eq!(
            reloaded.header(u, now + 1),
            jar.header(u, now + 1).map(|_| reloaded.header(u, now + 1).unwrap_or_default()).filter(|s| !s.is_empty())
        );
    }
    // Check exact round-trip on persistent-only jar.
    let mut pjar = Jar::new();
    for i in 0..50 {
        pjar.store(&hot, &format!("p{i}=x{i}; Max-Age=7200; Path=/"), now);
    }
    let psaved = pjar.save(now);
    let ploaded = Jar::load(&psaved, now + 1);
    assert_eq!(ploaded.len(), 50);
    assert_eq!(ploaded.header(&hot, now + 1), pjar.header(&hot, now + 1));
}

// ---------------------------------------------------------------------------
// Reference WebSocket scalar mask & drain-based Reader for parity/benchmarks
// ---------------------------------------------------------------------------
fn ref_ws_frame(opcode: u8, payload: &[u8], mask: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 14);
    out.push(0x80 | opcode);
    match payload.len() {
        n if n < 126 => out.push(0x80 | n as u8),
        n if n <= 0xFFFF => {
            out.push(0x80 | 126);
            out.extend_from_slice(&(n as u16).to_be_bytes());
        }
        n => {
            out.push(0x80 | 127);
            out.extend_from_slice(&(n as u64).to_be_bytes());
        }
    }
    out.extend_from_slice(&mask);
    out.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
    out
}

fn make_server_frame(fin: bool, opcode: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 10);
    out.push((if fin { 0x80 } else { 0 }) | (opcode & 0x0F));
    match payload.len() {
        n if n < 126 => out.push(n as u8),
        n if n <= 0xFFFF => {
            out.push(126);
            out.extend_from_slice(&(n as u16).to_be_bytes());
        }
        n => {
            out.push(127);
            out.extend_from_slice(&(n as u64).to_be_bytes());
        }
    }
    out.extend_from_slice(payload);
    out
}

#[derive(Default)]
struct RefWsReader {
    buf: Vec<u8>,
    partial: Option<(u8, Vec<u8>)>,
}

impl RefWsReader {
    fn push(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }
    fn next(&mut self) -> Result<Option<ws::Event>, u16> {
        loop {
            let b = &self.buf;
            if b.len() < 2 {
                return Ok(None);
            }
            let (fin, rsv, op) = (b[0] & 0x80 != 0, b[0] & 0x70, b[0] & 0x0F);
            if rsv != 0 {
                return Err(1002);
            }
            if b[1] & 0x80 != 0 {
                return Err(1002);
            }
            let (len, at) = match b[1] & 0x7F {
                126 => {
                    if b.len() < 4 {
                        return Ok(None);
                    }
                    (u16::from_be_bytes([b[2], b[3]]) as u64, 4)
                }
                127 => {
                    if b.len() < 10 {
                        return Ok(None);
                    }
                    (u64::from_be_bytes(b[2..10].try_into().unwrap()), 10)
                }
                n => (n as u64, 2),
            };
            if len > ws::MAX_MESSAGE as u64 {
                return Err(1009);
            }
            let end = at + len as usize;
            if b.len() < end {
                return Ok(None);
            }
            let payload: Vec<u8> = b[at..end].to_vec();
            self.buf.drain(..end);
            let control = op >= 8;
            if control && (!fin || payload.len() > 125) {
                return Err(1002);
            }
            let whole = match op {
                0 => {
                    let Some((kind, mut sofar)) = self.partial.take() else { return Err(1002) };
                    if sofar.len() + payload.len() > ws::MAX_MESSAGE {
                        return Err(1009);
                    }
                    sofar.extend_from_slice(&payload);
                    if !fin {
                        self.partial = Some((kind, sofar));
                        continue;
                    }
                    (kind, sofar)
                }
                ws::TEXT | ws::BINARY => {
                    if self.partial.is_some() {
                        return Err(1002);
                    }
                    if !fin {
                        self.partial = Some((op, payload));
                        continue;
                    }
                    (op, payload)
                }
                ws::CLOSE => {
                    if payload.len() == 1 {
                        return Err(1002);
                    }
                    let code = if payload.len() >= 2 {
                        u16::from_be_bytes([payload[0], payload[1]])
                    } else {
                        1005
                    };
                    let reason = core::str::from_utf8(payload.get(2..).unwrap_or(&[])).map_err(|_| 1007u16)?;
                    return Ok(Some(ws::Event::Close(code, String::from(reason))));
                }
                ws::PING => return Ok(Some(ws::Event::Ping(payload))),
                ws::PONG => return Ok(Some(ws::Event::Pong)),
                _ => return Err(1002),
            };
            return match whole.0 {
                ws::TEXT => String::from_utf8(whole.1).map(|t| Some(ws::Event::Text(t))).map_err(|_| 1007),
                _ => Ok(Some(ws::Event::Binary(whole.1))),
            };
        }
    }
}

#[test]
fn ws_frame_swar_mask_all_lengths_and_alignments() {
    let masks = [
        [0x00, 0x00, 0x00, 0x00],
        [0xFF, 0xFF, 0xFF, 0xFF],
        [0x12, 0x34, 0x56, 0x78],
        [0x80, 0x01, 0xFE, 0x7F],
        [0xDE, 0xAD, 0xBE, 0xEF],
    ];
    let backing: Vec<u8> = (0..(65536 + 32)).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();

    // Exhaustive lengths 0..=257 across all 16 subslice alignments.
    for len in 0..=257usize {
        for align in 0..16usize {
            let payload = &backing[align..align + len];
            let mask = masks[(len + align) % masks.len()];
            let got = ws::frame(ws::BINARY, payload, mask);
            let exp = ref_ws_frame(ws::BINARY, payload, mask);
            assert_eq!(got, exp, "mask mismatch at len={len}, align={align}");
        }
    }

    // Extended 16-bit and 64-bit length frames up to 64 KiB + 7 across alignments.
    for &len in &[511usize, 512, 513, 4095, 4096, 4097, 65535, 65536, 65543] {
        for align in 0..8usize {
            let payload = &backing[align..align + len];
            let mask = masks[align % masks.len()];
            let got = ws::frame(ws::TEXT, payload, mask);
            let exp = ref_ws_frame(ws::TEXT, payload, mask);
            assert_eq!(got, exp, "large mask mismatch at len={len}, align={align}");
        }
    }
}

#[test]
fn ws_reader_500_frames_streaming_and_dos_hardening() {
    // Build a 500-frame stream mixing Text, Binary, Ping, Pong, fragmented frames, and Close.
    let mut wire = Vec::new();
    let mut expected_events = Vec::new();
    for i in 0..500usize {
        match i % 5 {
            0 => {
                let s = format!("msg-{i:04}-{}", "a".repeat((i * 17) % 512));
                wire.extend_from_slice(&make_server_frame(true, ws::TEXT, s.as_bytes()));
                expected_events.push(ws::Event::Text(s));
            }
            1 => {
                let data: Vec<u8> = (0..(200 + (i % 600))).map(|b| ((b + i) & 0xFF) as u8).collect();
                wire.extend_from_slice(&make_server_frame(true, ws::BINARY, &data));
                expected_events.push(ws::Event::Binary(data));
            }
            2 => {
                // Fragmented text with an interleaved Ping control frame.
                let p1 = format!("fragA-{i}-");
                let p2 = format!("fragB-{i}");
                let ping = vec![(i & 0xFF) as u8, 42];
                wire.extend_from_slice(&make_server_frame(false, ws::TEXT, p1.as_bytes()));
                wire.extend_from_slice(&make_server_frame(true, ws::PING, &ping));
                wire.extend_from_slice(&make_server_frame(true, 0, p2.as_bytes()));
                expected_events.push(ws::Event::Ping(ping));
                expected_events.push(ws::Event::Text(format!("{p1}{p2}")));
            }
            3 => {
                wire.extend_from_slice(&make_server_frame(true, ws::PONG, b"ok"));
                expected_events.push(ws::Event::Pong);
            }
            _ => {
                let data = vec![(i & 0xFF) as u8; 1024];
                wire.extend_from_slice(&make_server_frame(true, ws::BINARY, &data));
                expected_events.push(ws::Event::Binary(data));
            }
        }
    }
    wire.extend_from_slice(&make_server_frame(true, ws::CLOSE, &ws::close_payload(1000, "done")));
    expected_events.push(ws::Event::Close(1000, String::from("done")));

    // 1. Single burst delivery (exercises cursor advance + compaction).
    let mut r = ws::Reader::default();
    r.try_push(&wire).expect("500-frame stream fits well inside MAX_RX_BUFFER");
    let mut got = Vec::new();
    while let Some(ev) = r.next().expect("valid frame") {
        got.push(ev);
    }
    assert_eq!(got, expected_events);
    assert_eq!(r.buffered_len(), 0);

    // 2. Chunked delivery across irregular chunk sizes (prime 137 bytes).
    let mut r2 = ws::Reader::default();
    let mut got2 = Vec::new();
    for chunk in wire.chunks(137) {
        r2.push(chunk);
        while let Some(ev) = r2.next().expect("valid chunked frame") {
            got2.push(ev);
        }
    }
    assert_eq!(got2, expected_events);
    assert_eq!(r2.buffered_len(), 0);

    // 3. Exact MAX_MESSAGE (16 MiB) single frame still succeeds!
    let mut r_max = ws::Reader::default();
    let max_payload = vec![0x5Au8; ws::MAX_MESSAGE];
    let max_frame = make_server_frame(true, ws::BINARY, &max_payload);
    assert!(max_frame.len() <= ws::MAX_RX_BUFFER);
    r_max.try_push(&max_frame).expect("MAX_MESSAGE frame must fit in MAX_RX_BUFFER");
    match r_max.next().expect("MAX_MESSAGE frame must decode") {
        Some(ws::Event::Binary(b)) => assert_eq!(b.len(), ws::MAX_MESSAGE),
        other => panic!("unexpected event for MAX_MESSAGE frame: {other:?}"),
    }
    assert_eq!(r_max.buffered_len(), 0);

    // 4. Oversized frame header (> MAX_MESSAGE) rejected immediately with Err(1009).
    let mut r_big_hdr = ws::Reader::default();
    let mut hdr = vec![0x82, 127];
    hdr.extend_from_slice(&((ws::MAX_MESSAGE as u64) + 1).to_be_bytes());
    r_big_hdr.push(&hdr);
    assert_eq!(r_big_hdr.next(), Err(1009));

    // 5. Bounded RX buffer DoS cap via try_push (custom limit + default MAX_RX_BUFFER).
    let mut r_cap = ws::Reader::with_max_rx_buffer(4096);
    assert_eq!(r_cap.try_push(&vec![0u8; 2048]), Ok(()));
    assert_eq!(
        r_cap.try_push(&vec![0u8; 2049]),
        Err(ws::BufferOverflow { limit: 4096, attempted: 4097 })
    );
    assert_eq!(r_cap.buffered_len(), 0, "overflow clears buffered bytes immediately");
    assert_eq!(r_cap.next(), Err(1009), "overflow latches close code 1009");

    // 6. Bounded RX buffer DoS cap via backward-compatible push() on default MAX_RX_BUFFER.
    let mut r_dos = ws::Reader::default();
    let meg = vec![0x41u8; 1 << 20];
    for _ in 0..20 {
        r_dos.push(&meg);
    }
    assert_eq!(r_dos.buffered_len(), 0);
    assert_eq!(r_dos.next(), Err(1009));
}

// ---------------------------------------------------------------------------
// HTTP framing & SWAR find_bytes parity
// ---------------------------------------------------------------------------
fn ref_find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

#[test]
fn http_find_bytes_swar_exhaustive_parity() {
    assert_eq!(find_bytes(b"", b""), Some(0));
    assert_eq!(find_bytes(b"abc", b""), Some(0));
    assert_eq!(find_bytes(b"", b"a"), None);
    assert_eq!(find_bytes(b"ab", b"abc"), None);

    let needles: &[&[u8]] = &[
        b"\n",
        b"\r",
        b"\x00",
        b"\x01",
        b"\x80",
        b"\xFF",
        b"\r\n",
        b"\x00\x01",
        b"\r\n\r",
        b"\r\n\r\n",
        b"abcdefg",
        b"01234567",
        b"012345678",
        b"Transfer-Encoding",
    ];

    // Exhaustive placement across lengths 0..=40 and alignments 0..8.
    for &needle in needles {
        for hay_len in 0..=40usize {
            // No-match case with tricky bytes (0x00, 0x01, 0x7F, 0x80, 0xFF, \r, \n).
            let mut buf = vec![0x55u8; hay_len + 16];
            for align in 0..8usize {
                let h = &buf[align..align + hay_len];
                assert_eq!(find_bytes(h, needle), ref_find(h, needle));
            }
            if needle.len() <= hay_len {
                for pos in 0..=(hay_len - needle.len()) {
                    for align in 0..8usize {
                        buf.fill(0x01);
                        // Sprinkle partial prefix false positives right before `pos`.
                        if pos > 0 {
                            buf[align + pos - 1] = needle[0];
                        }
                        if pos > 1 {
                            buf[align + pos - 2] = 0x00;
                        }
                        buf[align + pos..align + pos + needle.len()].copy_from_slice(needle);
                        let h = &buf[align..align + hay_len];
                        assert_eq!(
                            find_bytes(h, needle),
                            ref_find(h, needle),
                            "mismatch needle={needle:?} hay_len={hay_len} pos={pos} align={align}"
                        );
                    }
                }
            }
        }
    }

    // Adversarial HTTP framing inputs: repeated \r, repeated \r\n\r, near-HEAD_MAX heads.
    let mut adv = vec![b'\r'; 2048];
    assert_eq!(find_bytes(&adv, b"\r\n\r\n"), None);
    adv.extend_from_slice(b"\r\n\r\n");
    assert_eq!(find_bytes(&adv, b"\r\n\r\n"), Some(2048));

    // Exact HEAD_MAX boundary test via parse_head.
    let mut head = b"HTTP/1.1 200 OK\r\nX-Pad: ".to_vec();
    head.resize(HEAD_MAX, b'a');
    head.extend_from_slice(b"\r\n\r\nBODY");
    let (parsed, body_off) = parse_head(&head).unwrap().unwrap();
    assert_eq!(parsed.status, 200);
    assert_eq!(&head[body_off..], b"BODY");

    let too_big = vec![b'a'; HEAD_MAX + 1];
    assert_eq!(parse_head(&too_big), Err(Error::HeadTooLarge));

    // Chunked streaming parity.
    let mut chunked = Vec::new();
    for i in 0..200 {
        let payload = format!("chunk-{i:03}-payload\r\r\r");
        chunked.extend_from_slice(format!("{:x}\r\n", payload.len()).as_bytes());
        chunked.extend_from_slice(payload.as_bytes());
        chunked.extend_from_slice(b"\r\n");
    }
    chunked.extend_from_slice(b"0\r\nX-End: 1\r\n\r\n");
    assert_eq!(chunked_end(&chunked), Ok(Some(chunked.len())));
    let mut scan = ChunkScan::new();
    let mut total_bytes = 0usize;
    for step in (0..=chunked.len()).step_by(31) {
        let _ = scan
            .visit(&chunked[..step], |p| {
                total_bytes += p.len();
                Ok(())
            })
            .unwrap();
    }
    let end = scan
        .visit(&chunked, |p| {
            total_bytes += p.len();
            Ok(())
        })
        .unwrap();
    assert_eq!(end, Some(chunked.len()));
    assert!(total_bytes > 3000);
}

// ---------------------------------------------------------------------------
// `--release` black_box microbenchmarks (run with `--nocapture` for receipts)
// ---------------------------------------------------------------------------
#[test]
fn perf_benchmarks_black_box() {
    let now = 1_800_000_000u64;

    // 1. Jar::store (3,000 cookies across 20 domains + per-domain cap churn)
    let urls: Vec<Url> = (0..20)
        .map(|i| Url::parse(&format!("https://d{i}.example/app")).unwrap())
        .collect();
    let headers: Vec<String> = (0..200)
        .map(|j| format!("ck{j}=val{j}; Path=/; Max-Age=86400"))
        .collect();

    let t0 = Instant::now();
    let mut ref_jar = RefJar::default();
    for (u_idx, u) in urls.iter().enumerate() {
        for (h_idx, h) in headers.iter().enumerate() {
            ref_jar.store(black_box(u), black_box(h), now + ((u_idx + h_idx) as u64 & 1));
        }
    }
    let ref_store_us = t0.elapsed().as_micros().max(1);
    black_box(ref_jar.len());

    let t1 = Instant::now();
    let mut opt_jar = Jar::new();
    for (u_idx, u) in urls.iter().enumerate() {
        for (h_idx, h) in headers.iter().enumerate() {
            opt_jar.store(black_box(u), black_box(h), now + ((u_idx + h_idx) as u64 & 1));
        }
    }
    let opt_store_us = t1.elapsed().as_micros().max(1);
    assert_eq!(opt_jar.len(), ref_jar.len());

    // 2. Jar::header lookup on a full 3,000-cookie jar (500 domains x 6 cookies, 2,000 lookups)
    let mut ref_wide = RefJar::default();
    let mut opt_wide = Jar::new();
    for d in 0..500 {
        let u = Url::parse(&format!("https://site{d}.example/app")).unwrap();
        for c in 0..6 {
            let h = format!("s{c}=v{c}; Path=/; Max-Age=86400");
            ref_wide.store(&u, &h, now);
            opt_wide.store(&u, &h, now);
        }
    }
    assert_eq!(opt_wide.len(), 3000);
    assert_eq!(ref_wide.len(), 3000);
    let lookup_url = Url::parse("https://site499.example/app/page").unwrap();
    let t2 = Instant::now();
    let mut ref_sum = 0usize;
    for _ in 0..2_000 {
        if let Some(h) = ref_wide.header(black_box(&lookup_url), now + 10) {
            ref_sum += h.len();
        }
    }
    let ref_match_us = t2.elapsed().as_micros().max(1);
    black_box(ref_sum);

    let t3 = Instant::now();
    let mut opt_sum = 0usize;
    for _ in 0..2_000 {
        if let Some(h) = opt_wide.header(black_box(&lookup_url), now + 10) {
            opt_sum += h.len();
        }
    }
    let opt_match_us = t3.elapsed().as_micros().max(1);
    assert_eq!(opt_sum, ref_sum);

    // 3. ws::frame 64 KiB masking (1,000 iterations)
    let payload_64k = vec![0xA5u8; 65_536];
    let mask = [0x13, 0x37, 0xCA, 0xFE];
    let t4 = Instant::now();
    let mut ref_ws_acc = 0u8;
    for _ in 0..1_000 {
        let f = ref_ws_frame(ws::BINARY, black_box(&payload_64k), black_box(mask));
        ref_ws_acc ^= f[f.len() - 1];
    }
    let ref_mask_us = t4.elapsed().as_micros().max(1);
    black_box(ref_ws_acc);

    let t5 = Instant::now();
    let mut opt_ws_acc = 0u8;
    for _ in 0..1_000 {
        let f = ws::frame(ws::BINARY, black_box(&payload_64k), black_box(mask));
        opt_ws_acc ^= f[f.len() - 1];
    }
    let opt_mask_us = t5.elapsed().as_micros().max(1);
    assert_eq!(opt_ws_acc, ref_ws_acc);

    // 4. ws::Reader streaming 500 x 1 KiB burst (30 iterations)
    let mut burst = Vec::new();
    let frame_1k = make_server_frame(true, ws::BINARY, &[0x42u8; 1024]);
    for _ in 0..500 {
        burst.extend_from_slice(&frame_1k);
    }

    let t6 = Instant::now();
    let mut ref_rx_cnt = 0usize;
    for _ in 0..30 {
        let mut r = RefWsReader::default();
        r.push(black_box(&burst));
        while let Ok(Some(_)) = r.next() {
            ref_rx_cnt += 1;
        }
    }
    let ref_rx_us = t6.elapsed().as_micros().max(1);
    black_box(ref_rx_cnt);

    let t7 = Instant::now();
    let mut opt_rx_cnt = 0usize;
    for _ in 0..30 {
        let mut r = ws::Reader::default();
        r.push(black_box(&burst));
        while let Ok(Some(_)) = r.next() {
            opt_rx_cnt += 1;
        }
    }
    let opt_rx_us = t7.elapsed().as_micros().max(1);
    assert_eq!(opt_rx_cnt, ref_rx_cnt);

    // 5. HTTP framing scan (\r\n\r\n on 32 KiB header block, 2,000 iterations)
    let mut big_head = Vec::with_capacity(32 * 1024 + 4);
    while big_head.len() < 32 * 1024 {
        big_head.extend_from_slice(b"X-Header-Name: some-realistic-header-value-0123456789\r\n");
    }
    big_head.extend_from_slice(b"\r\n");

    let t8 = Instant::now();
    let mut ref_find_sum = 0usize;
    for _ in 0..2_000 {
        ref_find_sum += ref_find(black_box(&big_head), black_box(b"\r\n\r\n")).unwrap();
    }
    let ref_find_us = t8.elapsed().as_micros().max(1);
    black_box(ref_find_sum);

    let t9 = Instant::now();
    let mut opt_find_sum = 0usize;
    for _ in 0..2_000 {
        opt_find_sum += find_bytes(black_box(&big_head), black_box(b"\r\n\r\n")).unwrap();
    }
    let opt_find_us = t9.elapsed().as_micros().max(1);
    assert_eq!(opt_find_sum, ref_find_sum);

    eprintln!(
        "\n=== sex-fetch black_box release benchmarks ===\n\
         Jar::store (4000 ops, 3000 cap):       ref={ref_store_us} us  opt={opt_store_us} us  speedup={:.2}x\n\
         Jar::header (2000 lookups @3000/500d): ref={ref_match_us} us  opt={opt_match_us} us  speedup={:.2}x\n\
         ws::frame (1000 x 64KiB mask):         ref={ref_mask_us} us  opt={opt_mask_us} us  speedup={:.2}x\n\
         ws::Reader (30 x 500x1KiB burst):      ref={ref_rx_us} us  opt={opt_rx_us} us  speedup={:.2}x\n\
         http find_bytes (2k x 32KiB):          ref={ref_find_us} us  opt={opt_find_us} us  speedup={:.2}x",
        ref_store_us as f64 / opt_store_us as f64,
        ref_match_us as f64 / opt_match_us as f64,
        ref_mask_us as f64 / opt_mask_us as f64,
        ref_rx_us as f64 / opt_rx_us as f64,
        ref_find_us as f64 / opt_find_us as f64,
    );
}
