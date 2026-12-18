// SPDX-License-Identifier: GPL-3.0-only
use super::*;
use alloc::vec;

const GZ: &[u8] = &[31, 139, 8, 0, 0, 0, 0, 0, 2, 255, 203, 72, 205, 201, 201, 87, 200, 64, 34, 43, 243, 75, 75, 74, 147, 82, 81, 196, 70, 101, 134, 187, 12, 0, 1, 190, 135, 65, 8, 2, 0, 0];
const ZL: &[u8] = &[120, 156, 203, 72, 205, 201, 201, 87, 200, 64, 34, 43, 243, 75, 75, 74, 147, 82, 81, 196, 70, 101, 134, 187, 12, 0, 74, 157, 195, 181];
const RAW: &[u8] = &[203, 72, 205, 201, 201, 87, 200, 64, 34, 43, 243, 75, 75, 74, 147, 82, 81, 196, 70, 101, 134, 187, 12, 0];
fn plain() -> Vec<u8> { b"hello hello hello youtube ".repeat(20) }

#[test]
fn urls() {
    let u = Url::parse("HTTPS://WWW.YouTube.com/watch?v=abc#t=3").unwrap();
    assert_eq!((u.secure, u.host.as_str(), u.port, u.target.as_str()), (true, "www.youtube.com", 443, "/watch?v=abc"));
    assert_eq!(u.path(), "/watch");
    let u = Url::parse("http://10.0.2.2:8080?q=a b").unwrap();
    assert_eq!((u.port, u.target.as_str(), u.authority().as_str()), (8080, "/?q=a%20b", "10.0.2.2:8080"));
    assert_eq!(Url::parse("http://user:pw@host.example/").unwrap().host, "host.example");
    for bad in ["ftp://x", "https://", "https://a b/", "http://h:99999/", "http://h:0/", "http://h\r\nX: y/"] { assert!(Url::parse(bad).is_err(), "{}", bad); }
    // IPv6 literals keep their brackets, so the Host header and origin read right.
    let u = Url::parse("http://[FD00:5e::1]:8080/x").unwrap();
    assert_eq!((u.host.as_str(), u.port, u.authority().as_str()), ("[fd00:5e::1]", 8080, "[fd00:5e::1]:8080"));
    assert_eq!(Url::parse("https://[::1]/").unwrap().port, 443);
    for bad in ["http://[]/", "http://[fd00::1/", "http://[fd00::g]/", "http://fd00::1/"] { assert!(Url::parse(bad).is_err(), "{}", bad); }
}

#[test]
fn site_cookie_count_matches_what_clear_removes() {
    let child = Url::parse("https://news.example.test/").unwrap();
    let parent = Url::parse("https://example.test/").unwrap();
    let other = Url::parse("https://other.test/").unwrap();
    let mut jar = Jar::new();
    jar.store(&child, "one=1; Domain=example.test; Path=/", 1);
    jar.store(&child, "two=2; Path=/", 1);
    // The parent's host-only cookie cannot reach the child; clearing the
    // child's cookies must not sign the person out of the parent site.
    jar.store(&parent, "parent=4; Path=/", 1);
    jar.store(&other, "keep=3; Path=/", 1);
    assert_eq!(jar.count_site("news.example.test"), 2);
    assert_eq!(jar.count_site("example.test"), 2);
    assert_eq!(jar.count_site("other.test"), 1);
    jar.clear_site("news.example.test");
    assert_eq!(jar.count_site("news.example.test"), 0);
    assert_eq!(jar.count_site("example.test"), 1);
    assert_eq!(jar.header(&parent, 1).as_deref(), Some("parent=4"));
    assert_eq!(jar.count_site("other.test"), 1);
}

#[test]
fn requests() {
    let u = Url::parse("https://www.youtube.com/youtubei/v1/next?prettyPrint=false").unwrap();
    let body = br#"{"videoId":"x"}"#;
    let r = Request { method: "post", url: "", headers: &[("Content-Type", "application/json"), ("Host", "evil"), ("X-Goog-Visitor-Id", "v1"), ("Origin", "https://evil")], body, trusted_origin: false, referrer: None };
    let bytes = encode(&r, &u, Some("YSC=a; PREF=b")).unwrap();
    let text = core::str::from_utf8(&bytes).unwrap();
    assert!(text.starts_with("POST /youtubei/v1/next?prettyPrint=false HTTP/1.1\r\nHost: www.youtube.com\r\n"), "{}", text);
    assert!(text.contains("\r\nContent-Type: application/json\r\n") && text.contains("\r\nX-Goog-Visitor-Id: v1\r\n"));
    assert!(text.contains("\r\nCookie: YSC=a; PREF=b\r\n") && text.contains("\r\nContent-Length: 15\r\n\r\n{\"videoId\""));
    assert!(!text.contains("evil"), "scripts can't set Host or Origin");
    let o = encode(&Request { headers: &[("Origin", "https://page.example")], trusted_origin: true, ..Request::get("") }, &u, None).unwrap();
    let o_text = core::str::from_utf8(&o).unwrap();
    assert!(o_text.contains("\r\nOrigin: https://page.example\r\n"));
    assert!(o_text.contains("\r\nAccept-Encoding: gzip, deflate, br, zstd\r\n"), "{o_text}");
    assert_eq!(encode(&Request { headers: &[("X", "a\r\nInjected: 1")], ..Request::get("") }, &u, None), Err(Error::Header));
    let g = encode(&Request { headers: &[("Sec-GPC", "1"), ("Sec-Fetch-Site", "none")], ..Request::get("") }, &u, None).unwrap();
    let g = core::str::from_utf8(&g).unwrap();
    assert!(g.contains("Sec-GPC: 1\r\n") && !g.contains("Sec-Fetch-Site"), "{g}");
    assert_eq!(encode(&Request { method: "GET X", ..Request::get("") }, &u, None), Err(Error::Header));
    let g = encode(&Request { headers: &[("Range", "bytes=0-99")], ..Request::get("") }, &u, None).unwrap();
    let g = core::str::from_utf8(&g).unwrap();
    assert!(g.contains("Range: bytes=0-99\r\n") && !g.contains("Content-Length"));
}

#[test]
fn heads() {
    assert_eq!(parse_head(b"HTTP/1.1 200 OK\r\nContent-Le"), Ok(None));
    let raw = b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 206 Partial Content\r\nContent-Type: video/mp4\r\nSet-Cookie: a=1\r\nset-cookie: b=2\r\nContent-Length: 4\r\n\r\nabcdEXTRA";
    let (h, at) = parse_head(raw).unwrap().unwrap();
    assert_eq!((h.status, h.reason.as_str(), h.content_type()), (206, "Partial Content", "video/mp4"));
    assert_eq!(h.all("set-cookie").collect::<Vec<_>>(), vec!["a=1", "b=2"]);
    assert_eq!(h.framing("GET"), Ok(Framing::Length(4)));
    assert_eq!(decode(&h, "GET", &raw[at..], 100).unwrap(), b"abcd");
    assert_eq!(complete(Framing::Length(4), b"abc"), Ok(false));
    assert!(parse_head(b"HTTP/1.1 200 OK\r\n folded\r\n\r\n").is_err());
    assert!(parse_head(b"SSH-2.0\r\n\r\n").is_err());
    let (h, _) = parse_head(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\n").unwrap().unwrap();
    assert_eq!(h.framing("GET"), Err(Error::Malformed));
    let big = vec![b'a'; HEAD_MAX + 10];
    assert_eq!(parse_head(&big), Err(Error::HeadTooLarge));
    let (h, _) = parse_head(b"HTTP/1.1 304 Not Modified\r\nContent-Length: 50\r\nContent-Encoding: gzip\r\n\r\n").unwrap().unwrap();
    assert_eq!(h.framing("GET"), Ok(Framing::Empty));
    assert_eq!(decode(&h, "GET", b"", 10), Ok(Vec::new()));
    let (h, _) = parse_head(b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\nContent-Encoding: gzip\r\n\r\n").unwrap().unwrap();
    assert_eq!(decode(&h, "HEAD", b"", 10), Ok(Vec::new()));
}

#[test]
fn chunked_and_gzip() {
    let (h, _) = parse_head(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Encoding: gzip\r\n\r\n").unwrap().unwrap();
    assert_eq!(h.framing("GET"), Ok(Framing::Chunked));
    let mut body = Vec::new();
    for piece in GZ.chunks(10) { body.extend_from_slice(alloc::format!("{:x};ext=1\r\n", piece.len()).as_bytes()); body.extend_from_slice(piece); body.extend_from_slice(b"\r\n"); }
    let whole_len = body.len();
    body.extend_from_slice(b"0\r\nX-Trailer: 1\r\n\r\n");
    assert_eq!(chunked_end(&body[..whole_len]), Ok(None));
    assert_eq!(chunked_end(&body), Ok(Some(body.len())));
    let mut scan = ChunkScan::new();
    for n in (0..body.len()).step_by(7) { assert_eq!(scan.advance(&body[..n]), Ok(None), "at {}", n); }
    assert_eq!(scan.advance(&body), Ok(Some(body.len())));
    assert_eq!(decode(&h, "GET", &body, 1 << 20).unwrap(), plain());
    assert_eq!(decode(&h, "GET", &body, 100), Err(Error::TooLarge), "a gzip bomb stops at the limit");
    assert_eq!(decode(&h, "GET", &body[..whole_len], 1 << 20), Err(Error::Truncated));
    assert_eq!(chunked_end(b"zz\r\n"), Err(Error::Malformed));
    assert_eq!(chunked_end(b"3\r\nabcX\r\n"), Err(Error::Malformed));
}

#[test]
fn deflate_both_ways() {
    for data in [ZL, RAW] {
        let head = alloc::format!("HTTP/1.1 200 OK\r\nContent-Encoding: deflate\r\nContent-Length: {}\r\n\r\n", data.len());
        let (h, _) = parse_head(head.as_bytes()).unwrap().unwrap();
        assert_eq!(decode(&h, "GET", data, 1 << 20).unwrap(), plain());
    }
    let (h, _) = parse_head(b"HTTP/1.1 200 OK\r\nContent-Encoding: unknown-xyz\r\n\r\n").unwrap().unwrap();
    assert_eq!(decode(&h, "GET", b"x", 10), Err(Error::Encoding));
    let (h, _) = parse_head(b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n\r\n").unwrap().unwrap();
    assert_eq!(decode(&h, "GET", b"not gzip", 10), Err(Error::Corrupt));
}

fn brotli_uncompressed(data: &[u8]) -> Vec<u8> {
    // RFC 7932: WBITS=16 (1-bit 0), ISLAST=0, ISLASTEMPTY=0, uncompressed meta-block, then ISLAST=1 empty.
    let mut out = Vec::new();
    let len = data.len();
    assert!(len > 0 && len <= 65535);
    // Bitstream LSB-first:
    // bit 0: WBITS=16 -> 0
    // bit 1: ISLAST=0 -> 0
    // bits 2..=3: MNIBBLES=4 -> (4-4)=0 -> 00
    // bits 4..=19: MLEN - 1 (16 bits)
    // bit 20: ISUNCOMPRESSED=1 -> 1
    // bits 21..=23: zero padding to byte boundary (3 bits)
    let mlen_minus_1 = (len - 1) as u32;
    let hdr: u32 = (mlen_minus_1 << 4) | (1 << 20);
    out.push((hdr & 0xff) as u8);
    out.push(((hdr >> 8) & 0xff) as u8);
    out.push(((hdr >> 16) & 0xff) as u8);
    out.extend_from_slice(data);
    // Final empty meta-block: ISLAST=1 (1), ISLASTEMPTY=1 (1) -> 0b11 = 0x03.
    out.push(0x03);
    out
}

fn zstd_raw_frame(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    out.push(0x20); // Frame_Header_Descriptor: Single_Segment_flag=1, FCS=1 byte
    out.push(data.len() as u8);
    // Last_Block=1, Block_Type=0 (Raw), Block_Size=data.len()
    let bh = 1u32 | ((data.len() as u32) << 3);
    out.push((bh & 0xff) as u8);
    out.push(((bh >> 8) & 0xff) as u8);
    out.push(((bh >> 16) & 0xff) as u8);
    out.extend_from_slice(data);
    out
}

#[test]
fn brotli_and_zstd_decode_and_reject_bombs() {
    let payload = b"Kaleidoscope HTTP brotli and zstd payload 0123456789!";
    let br = brotli_uncompressed(payload);
    let (h_br, _) = parse_head(b"HTTP/1.1 200 OK\r\nContent-Encoding: br\r\n\r\n").unwrap().unwrap();
    assert_eq!(decode(&h_br, "GET", &br, 1024).unwrap(), payload);
    assert_eq!(decode(&h_br, "GET", &br, 16), Err(Error::TooLarge));
    assert_eq!(decode(&h_br, "GET", b"\xff\xff\xff", 1024), Err(Error::Corrupt));

    let zst = zstd_raw_frame(payload);
    let (h_zst, _) = parse_head(b"HTTP/1.1 200 OK\r\nContent-Encoding: zstd\r\n\r\n").unwrap().unwrap();
    assert_eq!(decode(&h_zst, "GET", &zst, 1024).unwrap(), payload);
    assert_eq!(decode(&h_zst, "GET", &zst, 16), Err(Error::TooLarge));
    assert_eq!(decode(&h_zst, "GET", b"not-zstd", 1024), Err(Error::Corrupt));
}

#[test]
fn woff2_unpacks_to_valid_sfnt() {
    // Minimal 1-table SFNT ('TEST' table -> untransformed WOFF2 known tag 63 literal).
    let table_data = b"HEADTEST";
    let comp = brotli_uncompressed(table_data);
    let mut woff2 = Vec::new();
    woff2.extend_from_slice(b"wOF2");
    woff2.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // flavor
    woff2.extend_from_slice(&0u32.to_be_bytes()); // length placeholder
    woff2.extend_from_slice(&1u16.to_be_bytes()); // numTables
    woff2.extend_from_slice(&0u16.to_be_bytes()); // reserved
    woff2.extend_from_slice(&(12u32 + 16 + 8).to_be_bytes()); // totalSfntSize
    woff2.extend_from_slice(&(comp.len() as u32).to_be_bytes()); // totalCompressedSize
    woff2.extend_from_slice(&[0u8; 24]); // version + meta + priv
    // Table directory entry: flags=63 (literal tag), tag="TEST", origLength=8
    woff2.push(63);
    woff2.extend_from_slice(b"TEST");
    woff2.push(table_data.len() as u8);
    woff2.extend_from_slice(&comp);
    while woff2.len() % 4 != 0 { woff2.push(0); }
    let total_len = woff2.len() as u32;
    woff2[8..12].copy_from_slice(&total_len.to_be_bytes());

    assert_eq!(crate::woff::kind(&woff2), crate::woff::Kind::Woff2);
    let sfnt = crate::woff::to_sfnt(&woff2).expect("valid woff2 must decode");
    assert_eq!(&sfnt[..4], &0x0001_0000u32.to_be_bytes());
    assert!(sfnt.windows(table_data.len()).any(|w| w == table_data));
}

#[test]
fn joins() {
    let b = "https://www.youtube.com/watch/a/b?v=1";
    assert_eq!(join(b, "/embed/x").unwrap(), "https://www.youtube.com/embed/x");
    assert_eq!(join(b, "//i.ytimg.com/vi/x.jpg").unwrap(), "https://i.ytimg.com/vi/x.jpg");
    assert_eq!(join(b, "c.js").unwrap(), "https://www.youtube.com/watch/a/c.js");
    assert_eq!(join(b, "../c.js?x=1").unwrap(), "https://www.youtube.com/watch/c.js?x=1");
    assert_eq!(join(b, "?v=2").unwrap(), "https://www.youtube.com/watch/a/b?v=2");
    assert_eq!(join(b, "http://other/").unwrap(), "http://other/");
    assert_eq!(join(b, "javascript:alert(1)"), None);
}

#[test]
fn dates() {
    assert_eq!(parse_http_date("Wed, 21 Oct 2015 07:28:00 GMT"), Some(1_445_412_480));
    assert_eq!(parse_http_date("Thu, 01-Jan-1970 00:00:01 GMT"), Some(1));
    assert_eq!(parse_http_date("Sunday, 06-Nov-94 08:49:37 GMT"), Some(784_111_777));
    assert_eq!(parse_http_date("nonsense"), None);
}

#[test]
fn cookies() {
    let now = 1_800_000_000;
    let yt = Url::parse("https://www.youtube.com/watch?v=1").unwrap();
    let mut jar = Jar::new();
    jar.store(&yt, "YSC=abc; Domain=.youtube.com; Path=/; Secure; HttpOnly; SameSite=None", now);
    jar.store(&yt, "VISITOR_INFO1_LIVE=v; Domain=youtube.com; Path=/; Max-Age=15552000; Secure", now);
    jar.store(&yt, "PREF=f6=40; Expires=Wed, 21 Oct 2015 07:28:00 GMT", now); // already expired
    jar.store(&yt, "x=1; Domain=com", now); // a whole top-level domain
    jar.store(&yt, "y=1; Domain=google.com", now); // someone else
    let uk = Url::parse("https://attacker.co.uk/").unwrap();
    let mut other = Jar::new();
    other.store(&uk, "z=1; Domain=co.uk", now); // a public suffix
    other.store(&Url::parse("https://a.github.io/").unwrap(), "z=1; Domain=github.io", now);
    assert!(other.is_empty());
    other.store(&uk, "z=1; Domain=attacker.co.uk", now);
    assert_eq!(other.header(&Url::parse("https://www.attacker.co.uk/").unwrap(), now).unwrap(), "z=1");
    assert_eq!(jar.len(), 2);
    let m = Url::parse("https://m.youtube.com/").unwrap();
    assert_eq!(jar.header(&m, now).unwrap(), "YSC=abc; VISITOR_INFO1_LIVE=v");
    assert_eq!(jar.script_view(&m, now), "VISITOR_INFO1_LIVE=v", "HttpOnly stays out of scripts");
    let plain_http = Url::parse("http://www.youtube.com/").unwrap();
    assert_eq!(jar.header(&plain_http, now), None, "Secure needs TLS");
    assert_eq!(jar.header(&m, now + 15_552_001).unwrap(), "YSC=abc", "Max-Age runs out");
    // Scripts can't replace an HttpOnly cookie or set one.
    jar.store_from_script(&yt, "YSC=evil; domain=youtube.com; path=/", now);
    jar.store_from_script(&yt, "s=1; HttpOnly", now);
    assert_eq!(jar.header(&m, now).unwrap(), "YSC=abc; VISITOR_INFO1_LIVE=v");
    // Host-only cookies and paths.
    jar.store_from_script(&yt, "h=1", now);
    assert!(jar.script_view(&m, now).find("h=1").is_none());
    assert!(jar.script_view(&Url::parse("https://www.youtube.com/watch").unwrap(), now).contains("h=1"));
    jar.store(&yt, "p=1; Path=/embed", now);
    assert!(!jar.script_view(&Url::parse("https://www.youtube.com/embedded").unwrap(), now).contains("p=1"));
    assert!(jar.script_view(&Url::parse("https://www.youtube.com/embed/x").unwrap(), now).starts_with("p=1"), "longest path first");
    // Deleting by expiry.
    jar.store(&yt, "VISITOR_INFO1_LIVE=; Domain=youtube.com; Path=/; Max-Age=0", now);
    assert_eq!(jar.header(&m, now).unwrap(), "YSC=abc");
    jar.store(&yt, "__Host-a=1; Path=/; Secure", now);
    jar.store(&yt, "__Host-b=1; Path=/; Secure; Domain=youtube.com", now);
    assert!(jar.header(&yt, now).unwrap().contains("__Host-a=1") && !jar.header(&yt, now).unwrap().contains("__Host-b"));
    // Counts are capped.
    for i in 0..400 { jar.store(&yt, &alloc::format!("c{}=1", i), now); }
    assert!(jar.iter().filter(|c| c.domain == "www.youtube.com").count() <= 180);
}

#[test]
fn referrer_policy() {
    let to = |u: &str| Url::parse(u).unwrap();
    assert_eq!(referrer("https://a.example/x/y?q=1#f", &to("https://a.example/z")).as_deref(), Some("https://a.example/x/y?q=1"));
    assert_eq!(referrer("https://a.example/x/y?q=1", &to("https://www.youtube.com/embed/v")).as_deref(), Some("https://a.example/"));
    assert_eq!(referrer("http://a.example:8080/p", &to("http://b.example/")).as_deref(), Some("http://a.example:8080/"));
    assert_eq!(referrer("https://a.example/p", &to("http://a.example/")), None);
    assert_eq!(referrer("about:welcome", &to("https://a.example/")), None);
    assert_eq!(referrer("https://user:pw@a.example/p", &to("https://a.example/q")).as_deref(), Some("https://a.example/p"));
    let u = to("https://www.youtube.com/embed/v");
    let out = encode(&Request { referrer: Some("https://a.example/"), headers: &[("Referer", "https://evil/")], ..Request::get("") }, &u, None).unwrap();
    let text = core::str::from_utf8(&out).unwrap();
    assert!(text.contains("Referer: https://a.example/\r\n") && !text.contains("evil"), "{text}");
}

#[test]
fn cookies_outlast_the_run_when_they_have_an_expiry() {
    let a = Url::parse("https://a.example/x").unwrap();
    let mut jar = Jar::new();
    let before = jar.changes();
    jar.store(&a, "keep=1; Max-Age=3600", 1000);
    jar.store(&a, "session=1", 1000);
    jar.store(&a, "secret=2; Max-Age=3600; HttpOnly; Secure", 1000);
    assert!(jar.changes() > before);
    let back = Jar::load(&jar.save(1000), 1001);
    assert_eq!(back.header(&a, 1001).as_deref(), Some("keep=1; secret=2"));
    assert_eq!(back.script_view(&a, 1001), "keep=1");
    // Expired by the time it is read back.
    assert_eq!(Jar::load(&jar.save(1000), 5000).len(), 0);
    let mut back = back;
    back.clear_site("a.example");
    assert_eq!(back.len(), 0);
}

#[test]
fn websocket_handshake_and_frames() {
    // RFC 6455 section 1.3's example.
    assert_eq!(ws::accept_for("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    let u = ws::parse("wss://echo.example:8443/chat?x=1").unwrap();
    assert!(u.secure && u.port == 8443 && u.target == "/chat?x=1");
    assert!(ws::parse("http://a/").is_none());
    let (req, key) = ws::handshake(&u, &[1; 16], "https://a.example", &["chat"], None);
    let req = core::str::from_utf8(&req).unwrap();
    assert!(req.starts_with("GET /chat?x=1 HTTP/1.1\r\nHost: echo.example:8443\r\nUpgrade: websocket\r\n"));
    let answer = alloc::format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\nSec-WebSocket-Protocol: chat\r\n\r\n", ws::accept_for(&key));
    let (head, _) = parse_head(answer.as_bytes()).unwrap().unwrap();
    assert_eq!(ws::check(&head, &key, &["chat"]).as_deref(), Ok("chat"));
    assert!(ws::check(&head, "other", &["chat"]).is_err());
    // Client frames are masked.
    let f = ws::frame(ws::TEXT, b"Hi", [1, 2, 3, 4]);
    assert_eq!(f, vec![0x81, 0x82, 1, 2, 3, 4, b'H' ^ 1, b'i' ^ 2]);
    assert_eq!(ws::frame(ws::BINARY, &[0; 300], [0; 4])[1..4], [0x80 | 126, 1, 44]);
    // Server frames: a fragmented text, a ping in between, then a close.
    let mut r = ws::Reader::default();
    r.push(&[0x01, 3, b'H', b'e', b'l']);
    assert_eq!(r.next(), Ok(None));
    r.push(&[0x89, 1, 7, 0x80, 2, b'l', b'o', 0x88, 4, 0x03, 0xE8, b'o', b'k']);
    assert_eq!(r.next(), Ok(Some(ws::Event::Ping(vec![7]))));
    assert_eq!(r.next(), Ok(Some(ws::Event::Text("Hello".into()))));
    assert_eq!(r.next(), Ok(Some(ws::Event::Close(1000, "ok".into()))));
    let mut bad = ws::Reader::default();
    bad.push(&[0x81, 0x81, 0, 0, 0, 0, 0]);
    assert_eq!(bad.next(), Err(1002));
}

#[test]
fn woff_unpacks_to_the_font_it_wraps() {
    let woff = include_bytes!("../../../scripts/web_site/fonts/geist-mono.woff");
    let ttf = include_bytes!("../../../assets/fonts/geist/GeistMono-Regular.ttf");
    assert_eq!(crate::woff::kind(woff), crate::woff::Kind::Woff);
    let sfnt = crate::woff::to_sfnt(woff).unwrap();
    // Same tables, same bytes, as the original file lists them.
    let n = u16::from_be_bytes([ttf[4], ttf[5]]) as usize;
    for i in 0..n {
        let r = &ttf[12 + 16 * i..28 + 16 * i];
        let tag = &r[..4];
        let (off, len) = (u32::from_be_bytes(r[8..12].try_into().unwrap()) as usize, u32::from_be_bytes(r[12..16].try_into().unwrap()) as usize);
        let s = (0..n).map(|j| &sfnt[12 + 16 * j..28 + 16 * j]).find(|e| &e[..4] == tag).unwrap();
        let (so, sl) = (u32::from_be_bytes(s[8..12].try_into().unwrap()) as usize, u32::from_be_bytes(s[12..16].try_into().unwrap()) as usize);
        assert_eq!(&sfnt[so..so + sl], &ttf[off..off + len], "table {:?}", core::str::from_utf8(tag));
    }
    assert_eq!(crate::woff::to_sfnt(b"wOF2\0\0\0\0"), None);
    assert_eq!(crate::woff::to_sfnt(&ttf[..]).as_deref(), Some(&ttf[..]));
}

#[test]
fn same_site_is_the_registrable_domain() {
    assert!(crate::same_site("www.example.com", "cdn.example.com"));
    assert!(crate::same_site("a.example.co.uk", "b.example.co.uk"));
    assert!(!crate::same_site("example.co.uk", "other.co.uk"));
    assert!(!crate::same_site("tracker.com", "news.com"));
    assert!(!crate::same_site("alice.github.io", "bob.github.io"));
    assert!(crate::same_site("10.0.2.2", "10.0.2.2"));
    assert!(!crate::same_site("10.0.2.2", "10.0.2.3"));
}

#[test]
fn only_named_internet_hosts_are_upgraded() {
    for h in ["example.com", "www.bbc.co.uk", "neverssl.com"] { assert!(crate::upgradable(h), "{h}"); }
    for h in ["10.0.2.2", "127.0.0.1", "[::1]", "localhost", "printer", "nas.local", "router.lan", "x.home.arpa", "example.test", "crash.invalid", "www.example"] { assert!(!crate::upgradable(h), "{h}"); }
}

#[test]
fn content_disposition_and_range_headers_parsed_safely() {
    let head = Head {
        status: 200,
        reason: String::from("OK"),
        headers: vec![
            (String::from("content-disposition"), String::from("Attachment; filename=\"../../evil.tar.gz\"; filename*=UTF-8''report%20final.pdf")),
            (String::from("etag"), String::from("\"abc-123\"")),
        ],
    };
    assert!(head.is_attachment());
    assert_eq!(head.content_disposition_filename().as_deref(), Some("report final.pdf"));
    assert_eq!(head.if_range_validator(), Some("\"abc-123\""));

    let encoded_trav = Head {
        status: 200,
        reason: String::from("OK"),
        headers: vec![
            (String::from("content-disposition"), String::from("attachment; filename=\"%2e%2e%2fetc%2fpasswd\"")),
        ],
    };
    assert_eq!(encoded_trav.content_disposition_filename().as_deref(), Some("%2e%2e%2fetc%2fpasswd"));

    let weak = Head {
        status: 200,
        reason: String::from("OK"),
        headers: vec![
            (String::from("etag"), String::from("W/\"weak\"")),
            (String::from("last-modified"), String::from("Wed, 21 Oct 2015 07:28:00 GMT")),
        ],
    };
    assert_eq!(weak.if_range_validator(), Some("Wed, 21 Oct 2015 07:28:00 GMT"));

    let partial = Head {
        status: 206,
        reason: String::from("Partial Content"),
        headers: vec![(String::from("content-range"), String::from("bytes 512-1023/2048"))],
    };
    assert_eq!(partial.content_range_bounds(), Some((512, 1023, Some(2048))));
}
