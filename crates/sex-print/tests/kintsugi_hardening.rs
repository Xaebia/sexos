// SPDX-License-Identifier: GPL-3.0-only
//! Fail-before / pass-after Kintsugi regression suite covering every parser,
//! decoder, and state machine in `sex-print`.

use sex_print::caps::{self, PrinterCaps};
use sex_print::dnssd::{self, Packet};
use sex_print::escl;
use sex_print::http;
use sex_print::ipp::{self, Attribute, Group, Message, Value};
use sex_print::ipp_everywhere::{self, IppAttrGroupTag, IppError, IppMessage, PrinterCapabilities};
use sex_print::pdf;
use sex_print::raster::{self, Color, Page, PwgOptions};
use sex_print::spool_queue::{
    self, PageRange, PrintOptions, PrintSpooler, SpoolError, MAX_EXPANDED_PAGES,
};
use sex_print::url::Url;
use sex_print::xml;

// ---------------------------------------------------------------------------
// 1. raster.rs — PackBits/RLE bombs, overflows, truncated/mismatched runs
// ---------------------------------------------------------------------------

#[test]
fn raster_decompress_rejects_overflow_and_gib_bombs() {
    // Multiplication overflow: (usize::MAX / 2 + 1) * 2 wraps in release / panics in debug.
    assert_eq!(raster::decompress(&[0, 128], usize::MAX / 2 + 1, 1, 2, 255), None);
    // Huge GiB declaration from tiny 2-byte payload.
    assert_eq!(raster::decompress(&[0, 128], 1_000_000, 1, 1_000_000, 255), None);
    // Just above MAX_DECOMPRESS_BYTES.
    assert_eq!(
        raster::decompress(&[0, 128], raster::MAX_DECOMPRESS_BYTES + 1, 1, 1, 255),
        None
    );
    // Within MAX_DECOMPRESS_BYTES (100 MiB) but truncated 2-byte data must reject without OOM.
    assert_eq!(raster::decompress(&[0, 0], 10_000, 1, 10_000, 255), None);
}

#[test]
fn raster_decompress_rejects_bad_bpp_truncation_and_overshoot() {
    // bpp == 0 or misaligned bytes_per_line.
    assert_eq!(raster::decompress(&[0, 128], 10, 0, 1, 255), None);
    assert_eq!(raster::decompress(&[0, 128], 10, 3, 1, 255), None);
    assert_eq!(raster::decompress(&[0, 128], 32, 32, 1, 255), None);
    // Truncated repeat pixel (needs 3 bytes, only 2 present).
    assert_eq!(raster::decompress(&[0, 0, 0xAA, 0xBB], 3, 3, 1, 255), None);
    // Truncated literal run (255 => 2 pixels => 6 bytes, only 4 present).
    assert_eq!(raster::decompress(&[0, 255, 1, 2, 3, 4], 6, 3, 1, 255), None);
    // Repeat run overshooting bytes_per_line (control 5 => 6 pixels on 4-pixel line).
    assert_eq!(raster::decompress(&[0, 5, 0xFF], 4, 1, 1, 255), None);
    // Literal run overshooting bytes_per_line (254 => 3 pixels on 2-pixel line).
    assert_eq!(raster::decompress(&[0, 254, 1, 2, 3], 2, 1, 1, 255), None);
    // Line-repeat count exceeding remaining height (repeat=5 on height=2).
    assert_eq!(raster::decompress(&[4, 128], 4, 1, 2, 255), None);
    // Valid exact match still works.
    assert_eq!(raster::decompress(&[1, 128], 2, 1, 2, 255), Some(vec![255; 4]));
}

#[test]
fn raster_header_and_compress_no_panic_on_edge_pages() {
    // dpi == 0 and u32::MAX width must not divide by zero or overflow.
    let bad = Page {
        width: u32::MAX,
        height: 10,
        dpi: 0,
        color: Color::Rgb8,
        pixels: Vec::new(),
    };
    let h = raster::pwg_header(&bad, &PwgOptions::default(), 1);
    assert_eq!(&h[..9], b"PwgRaster");
    // Truncated pixels buffer must not panic on compress.
    assert!(raster::compress(&bad).is_empty());
    assert!(Page::try_blank(u32::MAX, u32::MAX, 300, Color::Rgb8).is_none());
    assert!(Page::for_media("iso_a4_210x297mm", 0, Color::Gray8).is_none());
}

// ---------------------------------------------------------------------------
// 2. http.rs — chunked overflows, smuggling, status validation, CRLF injection
// ---------------------------------------------------------------------------

#[test]
fn http_chunked_overflow_truncation_and_smuggling_rejected() {
    // usize::MAX chunk size overflow bomb.
    let overflow1 = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\nabc\r\n";
    assert_eq!(http::parse_response(overflow1, true), Err(http::Error::TooLarge));
    let overflow2 = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nfffffffffffffffe\r\nabc\r\n";
    assert_eq!(http::parse_response(overflow2, true), Err(http::Error::TooLarge));

    // Unbounded chunk size > MAX_BODY_BYTES rejected immediately.
    let huge_chunk = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5000000\r\n";
    assert_eq!(http::parse_response(huge_chunk, false), Err(http::Error::TooLarge));

    // Leading '+' in hex chunk size rejected.
    let plus_chunk = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+3\r\nabc\r\n0\r\n\r\n";
    assert_eq!(http::parse_response(plus_chunk, true), Err(http::Error::Malformed));

    // Missing CRLF after chunk payload rejected.
    let bad_delim = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcXX0\r\n\r\n";
    assert_eq!(http::parse_response(bad_delim, true), Err(http::Error::Malformed));

    // Final 0-chunk without terminating CRLF must NOT return Ok(Some).
    let no_final_crlf = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n";
    assert_eq!(http::parse_response(no_final_crlf, false), Ok(None));
    assert_eq!(http::parse_response(no_final_crlf, true), Err(http::Error::Truncated));

    // Content-Length + Transfer-Encoding smuggling rejected.
    let cl_te = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 3\r\n\r\n0\r\n\r\n";
    assert_eq!(http::parse_response(cl_te, true), Err(http::Error::Malformed));

    // Conflicting duplicate Content-Length headers rejected.
    let dual_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabcd";
    assert_eq!(http::parse_response(dual_cl, true), Err(http::Error::Malformed));

    // Signed/overflow Content-Length rejected.
    assert_eq!(
        http::parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: +3\r\n\r\nabc", true),
        Err(http::Error::Malformed)
    );
    assert_eq!(
        http::parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: 999999999999999999999\r\n\r\n", false),
        Err(http::Error::TooLarge)
    );

    // Duplicate Transfer-Encoding and non-single-`chunked` TE lists rejected (RFC 9112 §6.3).
    for bad_te in [
        &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: identity\r\n\r\n0\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, chunked\r\n\r\n0\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\nabc"[..],
        &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: \r\n\r\nabc"[..],
    ] {
        assert_eq!(http::parse_response(bad_te, true), Err(http::Error::Malformed));
    }
}

#[test]
fn http_status_line_interim_loop_and_header_limits() {
    for bad in [
        &b"HTTP/1.9 200 OK\r\nContent-Length: 0\r\n\r\n"[..],
        &b"HTTP/1.1 9999 OK\r\nContent-Length: 0\r\n\r\n"[..],
        &b"HTTP/1.1 +200 OK\r\nContent-Length: 0\r\n\r\n"[..],
        &b"HTTP/1.1 99 OK\r\nContent-Length: 0\r\n\r\n"[..],
        &b"HTTP/1.1 600 Bad\r\nContent-Length: 0\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\n: empty-name\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\nBad Header: x\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\nX-Foo: a\nb\r\n\r\n"[..],
        // Bare CR/LF/VT/FF at header-value boundaries must be rejected BEFORE OWS trimming.
        &b"HTTP/1.1 200 OK\r\nX-Foo: \nbar\r\nContent-Length: 0\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\nX-Foo: bar\r\r\nContent-Length: 0\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\nX-Foo: \x0bbar\r\nContent-Length: 0\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\nX-Foo: bar\x0c\r\nContent-Length: 0\r\n\r\n"[..],
    ] {
        assert_eq!(http::parse_response(bad, true), Err(http::Error::Malformed));
    }

    // 1000x 100 Continue must NOT stack-overflow; rejected at MAX_INTERIM_RESPONSES.
    let mut interim = Vec::new();
    for _ in 0..1000 {
        interim.extend_from_slice(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    interim.extend_from_slice(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
    assert_eq!(http::parse_response(&interim, true), Err(http::Error::Malformed));

    // Unterminated header > MAX_HEADER_BYTES fails immediately with TooLarge.
    let huge_head = vec![b'A'; http::MAX_HEADER_BYTES + 16];
    assert_eq!(http::parse_response(&huge_head, false), Err(http::Error::TooLarge));
}

#[test]
fn http_request_blocks_crlf_and_header_injection() {
    let good = Url::parse("http://printer.local:631/ipp/print").unwrap();
    assert!(http::try_request("POST", &good, Some("application/ipp"), b"ok").is_ok());

    // CRLF in method, content-type, or manually crafted Url fields.
    assert_eq!(http::try_request("GET\r\nX: 1", &good, None, b""), Err(http::Error::Malformed));
    assert_eq!(
        http::try_request("POST", &good, Some("text/xml\r\nX-Injected: yes"), b""),
        Err(http::Error::Malformed)
    );
    let crafted = Url {
        scheme: "http".into(),
        host: "evil.local\r\nX-Host: bad".into(),
        port: 80,
        path: "/ipp HTTP/1.1\r\nEvil: 1".into(),
    };
    assert_eq!(http::try_request("POST", &crafted, None, b""), Err(http::Error::Malformed));

    // Even the legacy infallible `request` must never emit injected header lines.
    let legacy = http::request("POST", &crafted, Some("text/xml\r\nEvil-CT: 1"), b"x");
    let text = String::from_utf8(legacy).unwrap();
    assert!(!text.contains("\r\nEvil:"));
    assert!(!text.contains("\r\nX-Host:"));
    assert!(!text.contains("\r\nEvil-CT:"));
}

// ---------------------------------------------------------------------------
// 3. ipp.rs & ipp_everywhere.rs — collection depth bombs, framing, bounds
// ---------------------------------------------------------------------------

#[test]
fn ipp_collection_depth_bomb_rejected_without_stack_overflow() {
    let mut wire = vec![2, 0, 0, 0x0B, 0, 0, 0, 1, ipp::group::JOB];
    // Top-level attribute starting a collection.
    wire.push(ipp::tag::BEG_COLLECTION);
    wire.extend_from_slice(&1u16.to_be_bytes());
    wire.push(b'c');
    wire.extend_from_slice(&0u16.to_be_bytes());
    // Nest 200 levels deep (far above MAX_COLLECTION_DEPTH = 16).
    for _ in 0..200 {
        wire.push(ipp::tag::MEMBER_NAME);
        wire.extend_from_slice(&0u16.to_be_bytes());
        wire.extend_from_slice(&1u16.to_be_bytes());
        wire.push(b'm');
        wire.push(ipp::tag::BEG_COLLECTION);
        wire.extend_from_slice(&0u16.to_be_bytes());
        wire.extend_from_slice(&0u16.to_be_bytes());
    }
    for _ in 0..=200 {
        wire.push(ipp::tag::END_COLLECTION);
        wire.extend_from_slice(&0u16.to_be_bytes());
        wire.extend_from_slice(&0u16.to_be_bytes());
    }
    wire.push(ipp::group::END);
    assert_eq!(Message::decode(&wire), Err(ipp::Error::Malformed));
}

#[test]
fn ipp_strict_header_value_lengths_and_structure() {
    // Version 0.0 and 9.0 rejected.
    assert_eq!(Message::decode(&[0, 0, 0, 2, 0, 0, 0, 1, 0x03]), Err(ipp::Error::Malformed));
    assert_eq!(Message::decode(&[9, 0, 0, 2, 0, 0, 0, 1, 0x03]), Err(ipp::Error::Malformed));
    // request_id == 0 and > i32::MAX rejected.
    assert_eq!(Message::decode(&[2, 0, 0, 2, 0, 0, 0, 0, 0x03]), Err(ipp::Error::Malformed));
    assert_eq!(
        Message::decode(&[2, 0, 0, 2, 0x80, 0, 0, 1, 0x03]),
        Err(ipp::Error::Malformed)
    );
    // Invalid delimiter tags 0x00 and 0x0F.
    assert_eq!(Message::decode(&[2, 0, 0, 2, 0, 0, 0, 1, 0x00, 0x03]), Err(ipp::Error::Malformed));
    assert_eq!(Message::decode(&[2, 0, 0, 2, 0, 0, 0, 1, 0x0F, 0x03]), Err(ipp::Error::Malformed));
    // Attribute before any group (even with bad UTF-8 name) returns Malformed immediately.
    assert_eq!(
        Message::decode(&[2, 0, 0, 2, 0, 0, 0, 1, 0x44, 0, 1, 0xFF, 0, 1, b'x', 0x03]),
        Err(ipp::Error::Malformed)
    );
    // Huge u16 value length on tiny payload returns Truncated without panic.
    assert_eq!(
        Message::decode(&[2, 0, 0, 2, 0, 0, 0, 1, 0x01, 0x44, 0, 1, b'k', 0xFF, 0xFF, 0x03]),
        Err(ipp::Error::Truncated)
    );
    // Stray END_COLLECTION and MEMBER_NAME outside collection rejected.
    assert_eq!(
        Message::decode(&[2, 0, 0, 2, 0, 0, 0, 1, 0x01, 0x37, 0, 1, b'a', 0, 0, 0x03]),
        Err(ipp::Error::Malformed)
    );
    assert_eq!(
        Message::decode(&[2, 0, 0, 2, 0, 0, 0, 1, 0x01, 0x4A, 0, 1, b'a', 0, 1, b'm', 0x03]),
        Err(ipp::Error::Malformed)
    );
    // Wrong fixed-size value lengths rejected instead of silently wrapped as Octets.
    assert_eq!(
        Message::decode(&[2, 0, 0, 2, 0, 0, 0, 1, 0x01, 0x21, 0, 1, b'i', 0, 2, 0, 1, 0x03]),
        Err(ipp::Error::Malformed)
    );
    assert_eq!(
        Message::decode(&[2, 0, 0, 2, 0, 0, 0, 1, 0x01, 0x22, 0, 1, b'b', 0, 1, 0x02, 0x03]),
        Err(ipp::Error::Malformed)
    );
    assert_eq!(
        Message::decode(&[2, 0, 0, 2, 0, 0, 0, 1, 0x01, 0x32, 0, 1, b'r', 0, 3, 0, 0, 0, 0x03]),
        Err(ipp::Error::Malformed)
    );
    assert_eq!(
        Message::decode(&[2, 0, 0, 2, 0, 0, 0, 1, 0x01, 0x10, 0, 1, b'u', 0, 1, 0xFF, 0x03]),
        Err(ipp::Error::Malformed)
    );
    // Invalid UTF-8 in textWithLanguage rejected.
    assert_eq!(
        Message::decode(&[
            2, 0, 0, 2, 0, 0, 0, 1, 0x01, 0x35, 0, 1, b't', 0, 7, 0, 2, b'e', b'n', 0, 1, 0xFF,
            0x03
        ]),
        Err(ipp::Error::BadUtf8)
    );
    // `Message::push` / `group_mut` works cleanly without unwrap across multiple groups.
    let mut m = Message::new(ipp::op::PRINT_JOB, 1);
    m.push(ipp::group::OPERATION, Attribute::new("a", Value::Integer(1)));
    m.push(ipp::group::JOB, Attribute::new("b", Value::Integer(2)));
    m.push(ipp::group::OPERATION, Attribute::new("c", Value::Integer(3)));
    assert_eq!(m.group(ipp::group::OPERATION).unwrap().attributes.len(), 2);
    assert_eq!(m.group(ipp::group::JOB).unwrap().attributes.len(), 1);
}

#[test]
fn ipp_everywhere_enforces_version_and_structural_limits() {
    // Encode rejects version_major > 3 consistently with decode.
    let bad_ver = IppMessage::request(ipp_everywhere::IppOp::PrintJob, 1).with_version(4, 0);
    assert_eq!(bad_ver.encode(), Err(IppError::InvalidVersion(4, 0)));

    // Too many groups rejected with LimitExceeded.
    let mut too_many_groups = vec![2, 0, 0, 2, 0, 0, 0, 1];
    too_many_groups.resize(8 + ipp_everywhere::MAX_GROUPS + 1, IppAttrGroupTag::Operation as u8);
    too_many_groups.push(IppAttrGroupTag::END_OF_ATTRIBUTES);
    assert_eq!(IppMessage::decode(&too_many_groups), Err(IppError::LimitExceeded));

    // Too many TXT records rejected with LimitExceeded.
    let mut huge_txt = Vec::new();
    for _ in 0..=ipp_everywhere::MAX_TXT_RECORDS {
        huge_txt.extend_from_slice(&[3, b'a', b'=', b'1']);
    }
    assert_eq!(
        PrinterCapabilities::from_mdns_txt_wire(&huge_txt),
        Err(IppError::LimitExceeded)
    );
}

// ---------------------------------------------------------------------------
// 4. xml.rs & escl.rs — Billion Laughs, deep nesting, oversized attrs, unclosed
// ---------------------------------------------------------------------------

#[test]
fn xml_blocks_billion_laughs_deep_nesting_and_malformed_tags() {
    // Billion Laughs / DTD entity declaration must be rejected outright.
    let billion_laughs = concat!(
        "<?xml version=\"1.0\"?>",
        "<!DOCTYPE lolz [",
        "  <!ENTITY lol \"lol\">",
        "  <!ENTITY lol2 \"&lol;&lol;&lol;&lol;&lol;\">",
        "]>",
        "<ScannerCapabilities><MakeAndModel>&lol2;</MakeAndModel></ScannerCapabilities>"
    );
    assert!(xml::parse(billion_laughs).is_err());
    assert!(escl::Capabilities::parse(billion_laughs).is_err());

    // Deep nesting bomb (2000 nested tags) must fail fast without stack overflow.
    let mut deep = String::new();
    for _ in 0..2000 {
        deep.push_str("<a>");
    }
    for _ in 0..2000 {
        deep.push_str("</a>");
    }
    assert!(xml::parse(&deep).is_err());

    // Oversized start-tag attribute bomb.
    let big_attr = format!("<a x=\"{}\"/>", "z".repeat(xml::MAX_TAG_BYTES + 128));
    assert!(xml::parse(&big_attr).is_err());

    // Multi-byte UTF-8 char straddling MAX_TAG_BYTES in `<?...?>` and `</...>` must NOT panic!
    let pad = "a".repeat(xml::MAX_TAG_BYTES - 1);
    let pi_utf8_boundary = format!("<?{pad}é?><a>ok</a>");
    assert!(xml::parse(&pi_utf8_boundary).is_err());
    let close_utf8_boundary = format!("<a></{pad}é>");
    assert!(xml::parse(&close_utf8_boundary).is_err());

    // Unclosed tags, stray roots, stray text, NUL refs, double slashes.
    for bad in [
        "<a>",
        "<a",
        "<a><b></a></b>",
        "<a/><b/>",
        "<a/>trailing",
        "leading<a/>",
        "<![CDATA[x]]><a/>",
        "<a//>",
        "<a:/>",
        "<:a/>",
        "<a>&#0;</a>",
        "<a>&#x00;</a>",
        "<!-- unclosed",
        "<?xml version=\"1.0\" >",
    ] {
        assert!(xml::parse(bad).is_err(), "expected error for XML {bad:?}");
    }

    // eSCL rejects zero YResolution and wrong root for scanner_state.
    let escl_zero_y = "<scan:ScannerCapabilities><scan:Platen><scan:PlatenInputCaps>\
        <scan:DiscreteResolutions><scan:DiscreteResolution>\
        <scan:XResolution>300</scan:XResolution><scan:YResolution>0</scan:YResolution>\
        </scan:DiscreteResolution></scan:DiscreteResolutions>\
        </scan:PlatenInputCaps></scan:Platen></scan:ScannerCapabilities>";
    let c = escl::Capabilities::parse(escl_zero_y).unwrap();
    assert!(c.platen.unwrap().resolutions.is_empty());
    assert_eq!(escl::scanner_state("<Other><State>Idle</State></Other>"), None);
    assert_eq!(
        escl::scanner_state("<scan:ScannerStatus><pwg:State>Idle</pwg:State></scan:ScannerStatus>"),
        Some("Idle".into())
    );
}

// ---------------------------------------------------------------------------
// 5. pdf.rs & caps.rs — tiny/huge media underflow & overflow guards
// ---------------------------------------------------------------------------

#[test]
fn pdf_and_caps_handle_tiny_huge_and_negative_inputs_safely() {
    // Tiny media (10x10mm => 28x28pt < 2*36pt margin) previously panicked on subtraction underflow!
    let tiny = pdf::text_to_pdf("hello world", "custom_tiny_10x10mm");
    assert!(pdf::is_pdf(&tiny));

    // Huge/overflowing/garbage/zero media names cleanly return None.
    assert_eq!(caps::media_size("custom_huge_99999999999999999999x10mm"), None);
    assert_eq!(caps::media_size("custom_huge_100000x100000mm"), None);
    assert_eq!(caps::media_size("custom_bad_8.5abcx11in"), None);
    assert_eq!(caps::media_size("custom_zero_0x10mm"), None);
    assert_eq!(caps::media_size("custom_plus_+210x297mm"), None);

    // Saturating conversions never panic on u32::MAX.
    assert_eq!(caps::hmm_to_points(u32::MAX), 121_747_104);
    assert_eq!(caps::hmm_to_pixels(u32::MAX, u32::MAX), u32::MAX);

    // Negative / zero resolutions from untrusted printer response must not wrap to ~4 billion DPI.
    let mut m = Message::new(ipp::status::OK, 1);
    m.groups.push(Group {
        tag: ipp::group::PRINTER,
        attributes: vec![
            Attribute::new("document-format-supported", Value::mime("image/pwg-raster")),
            Attribute::many(
                "pwg-raster-document-resolution-supported",
                vec![
                    Value::Resolution { x: -300, y: -300, units: 3 },
                    Value::Resolution { x: 0, y: 0, units: 3 },
                    Value::Resolution { x: i32::MAX, y: i32::MAX, units: 4 },
                ],
            ),
            Attribute::new("copies-supported", Value::Range(1, -5)),
        ],
    });
    let pc = PrinterCaps::from_response(&m);
    assert_eq!(pc.raster_dpi(), 300);
    assert_eq!(pc.copies_max, 1);
}

// ---------------------------------------------------------------------------
// 6. url.rs — CRLF, userinfo, IPv6 trailing garbage, port=0/+port, join smuggling
// ---------------------------------------------------------------------------

#[test]
fn url_rejects_crlf_userinfo_port_and_join_injections() {
    for bad in [
        "http://evil.com\r\nX-Injected: 1/ipp/print",
        "http://evil.com/ipp/print\r\nX-Injected: 1",
        "http://evil.com/ipp/print HTTP/1.1",
        "http://user:pass@evil.com:631/ipp/print",
        "http://good.local@evil.local/ipp/print",
        "http://[::1]evil.com/eSCL",
        "http://[not-ipv6]/eSCL",
        "http://printer.local:0/ipp/print",
        "http://printer.local:+631/ipp/print",
        "http://evil.com?foo=bar",
        "http://evil.com#frag",
        "http://printer.local/ok\0null",
    ] {
        assert!(Url::parse(bad).is_none(), "URL {bad:?} must be rejected");
    }

    let base = Url::parse("http://scanner.local:8080/eSCL").unwrap();
    for bad_loc in [
        "",
        "/eSCL/ScanJobs/1\r\nX-Evil: 1",
        "/eSCL/ScanJobs/1 HTTP/1.1",
        "//evil.com/steal",
        "http://user@evil.com/x",
    ] {
        assert!(base.join(bad_loc).is_none(), "join({bad_loc:?}) must be rejected");
    }
}

// ---------------------------------------------------------------------------
// 7. spool_queue.rs — parse_page_ranges DoS ("1-4294967295"!) & spooler bounds
// ---------------------------------------------------------------------------

#[test]
fn spool_queue_blocks_page_range_dos_and_bounds_audit() {
    // Classic DoS: "1-4294967295" must be rejected immediately.
    assert_eq!(
        spool_queue::parse_page_ranges("1-4294967295"),
        Err(SpoolError::InvalidPageRange)
    );
    // Cumulative span > MAX_EXPANDED_PAGES rejected.
    assert_eq!(
        spool_queue::parse_page_ranges("1-6000,1-6000"),
        Err(SpoolError::InvalidPageRange)
    );
    // Leading '+' rejected.
    assert_eq!(
        spool_queue::parse_page_ranges("+1-+5"),
        Err(SpoolError::InvalidPageRange)
    );
    // Excessive range token count rejected.
    let many: String = (1..=300).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
    assert_eq!(
        spool_queue::parse_page_ranges(&many),
        Err(SpoolError::InvalidPageRange)
    );

    // Direct call to expand_page_ranges with hand-built u32::MAX range is still strictly bounded!
    let huge = [PageRange { start: 1, end: u32::MAX }];
    let expanded = spool_queue::expand_page_ranges(&huge, None);
    assert_eq!(expanded.len(), MAX_EXPANDED_PAGES);
    assert_eq!(expanded[0], 1);
    assert_eq!(*expanded.last().unwrap(), MAX_EXPANDED_PAGES as u32);

    // Overlapping duplicates merge cleanly without multiplying work.
    let dups = vec![PageRange { start: 1, end: 50 }; 500];
    assert_eq!(spool_queue::expand_page_ranges(&dups, None).len(), 50);

    // Submitting manually-crafted invalid PageRange fails cleanly.
    let mut spool = PrintSpooler::default();
    let bad_opts = PrintOptions {
        page_ranges: Some(vec![PageRange { start: 0, end: 5 }]),
        ..Default::default()
    };
    assert_eq!(
        spool.submit("bad", "ipp://p/ipp/print", 50, bad_opts, vec![1], 0),
        Err(SpoolError::InvalidPageRange)
    );

    // Audit log stays bounded under high job churn.
    let mut spool = PrintSpooler::default().with_max_history(4);
    for i in 0..5000u64 {
        let id = spool
            .submit("j", "ipp://p/ipp/print", 50, PrintOptions::default(), vec![], i)
            .unwrap();
        spool.cancel_job(id, "done", i).unwrap();
    }
    assert!(spool.history().len() <= 4);
    assert!(spool.audit_log().len() <= spool_queue::DEFAULT_MAX_AUDIT);
}

// ---------------------------------------------------------------------------
// 8. dnssd.rs — truncated qclass, compression loops, RDATA boundary, TXT overflow
// ---------------------------------------------------------------------------

#[test]
fn dnssd_rejects_truncated_qclass_loops_rdata_overshoot_and_txt_bombs() {
    // Question with qtype but missing 2-byte qclass.
    let trunc_q = [0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, b'a', 0, 0, 12];
    assert_eq!(Packet::parse(&trunc_q), Err(dnssd::Error::Truncated));

    // 2-node compression pointer cycle (offset 12 <-> offset 14).
    let cycle = [0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0xC0, 14, 0xC0, 12, 0, 12, 0, 1];
    assert_eq!(Packet::parse(&cycle), Err(dnssd::Error::BadName));

    // Compression pointer aliasing the 12-byte DNS header (ptr < 12) rejected.
    let header_alias = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0xC0, 0x00, 0, 12, 0, 1];
    assert_eq!(Packet::parse(&header_alias), Err(dnssd::Error::BadName));
    let header_alias_11 = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0xC0, 0x0B, 0, 12, 0, 1];
    assert_eq!(Packet::parse(&header_alias_11), Err(dnssd::Error::BadName));

    // Forward compression pointer (ptr > at) rejected per RFC 1035 §4.1.4.
    let forward_ptr = [
        0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
        0xC0, 18, // at=12 -> forward to 18
        0, 12, 0, 1, // qtype, qclass
        1, b'a', 0, // target at offset 18
    ];
    assert_eq!(Packet::parse(&forward_ptr), Err(dnssd::Error::BadName));

    // Excessive question/record count header DoS.
    let huge_counts = [0, 1, 0, 0, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0];
    assert_eq!(Packet::parse(&huge_counts), Err(dnssd::Error::Malformed));

    // DNS name exceeding 255 wire bytes rejected.
    let mut long_name = vec![0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
    for _ in 0..5 {
        long_name.push(60);
        long_name.extend_from_slice(&[b'a'; 60]);
    }
    long_name.extend_from_slice(&[0, 0, 12, 0, 1]);
    assert_eq!(Packet::parse(&long_name), Err(dnssd::Error::BadName));

    // PTR record whose target name runs past rdlength (rdlength = 1, name needs 3 bytes).
    let bad_ptr = [
        0, 1, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0,
        1, b'a', 0, // owner
        0, 12, 0, 1, 0, 0, 0, 60, // PTR, IN, TTL
        0, 1, // rdlength = 1
        1, b'b', 0, // 3-byte name spilling past rdlength
    ];
    assert_eq!(Packet::parse(&bad_ptr), Err(dnssd::Error::Malformed));

    // TXT record whose item length byte exceeds RDATA length.
    let bad_txt = [
        0, 1, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0,
        1, b'a', 0,
        0, 16, 0, 1, 0, 0, 0, 60, // TXT
        0, 3, // rdlength = 3
        10, b'k', b'=', // claims 10 bytes, only 2 follow
    ];
    assert_eq!(Packet::parse(&bad_txt), Err(dnssd::Error::Truncated));

    // Malformed A record (len = 2 instead of 4).
    let bad_a = [
        0, 1, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0,
        1, b'a', 0,
        0, 1, 0, 1, 0, 0, 0, 60,
        0, 2, 10, 0,
    ];
    assert_eq!(Packet::parse(&bad_a), Err(dnssd::Error::Malformed));
}

// ---------------------------------------------------------------------------
// 9. Zero-panic deterministic fuzz sweep over all untrusted byte parsers
// ---------------------------------------------------------------------------

#[test]
fn all_parsers_zero_panic_on_arbitrary_bytes() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_byte = || -> u8 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 24) as u8
    };

    for i in 0..512 {
        let len = (i % 128) + 1;
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            buf.push(next_byte());
        }
        let _ = Message::decode(&buf);
        let _ = IppMessage::decode(&buf);
        let _ = PrinterCapabilities::from_mdns_txt_wire(&buf);
        let _ = http::parse_response(&buf, i % 2 == 0);
        let _ = Packet::parse(&buf);
        let _ = raster::decompress(&buf, (i % 32) + 1, (i % 4) + 1, (i % 16) + 1, 255);
        if let Ok(s) = std::str::from_utf8(&buf) {
            let _ = xml::parse(s);
            let _ = escl::Capabilities::parse(s);
            let _ = Url::parse(s);
            let _ = spool_queue::parse_page_ranges(s);
            let _ = caps::media_size(s);
        }
    }
}
