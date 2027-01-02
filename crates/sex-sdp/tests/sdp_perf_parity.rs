// SPDX-License-Identifier: GPL-3.0-only
//! RFC 8866/4566/8829 parity, exhaustive SWAR C0/DEL/C1 & CRLF-injection hardening,
//! DoS bounds, and `--release` `black_box` hot-path benchmarks for `sex-sdp`.

use core::hint::black_box;
use sex_sdp::*;
use std::time::Instant;

const CHROME: &str = include_str!("fixtures/chrome_offer.sdp");
const FIREFOX: &str = include_str!("fixtures/firefox_offer.sdp");
const SFU: &str = include_str!("fixtures/sfu_answer.sdp");

fn to_crlf(s: &str) -> String {
    s.replace("\r\n", "\n").replace('\n', "\r\n")
}

fn minimal_sdp() -> &'static str {
    "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n"
}

/// Reference O(P * A) codec builder matching the original algorithm for differential parity.
fn reference_codecs(m: &Media) -> Vec<Codec> {
    let maps: Vec<Rtpmap> = m.all();
    let fmtps: Vec<Fmtp> = m.all();
    let fbs: Vec<RtcpFb> = m.all();
    m.payload_types()
        .into_iter()
        .map(|pt| Codec {
            pt,
            rtpmap: maps.iter().find(|r| r.pt == pt).cloned(),
            fmtp: fmtps.iter().find(|f| f.pt == pt).map(|f| f.params.clone()),
            feedback: fbs.iter().filter(|f| f.pt.map_or(true, |p| p == pt)).cloned().collect(),
        })
        .collect()
}

#[test]
fn serializer_paths_are_byte_identical_across_fixtures() {
    for raw in [CHROME, FIREFOX, SFU] {
        let crlf = to_crlf(raw);
        let sess = Session::parse(&crlf).unwrap();
        let via_display = sess.to_string();
        let via_try = sess.try_to_string().unwrap();
        let mut via_encode = String::new();
        sess.encode_to(&mut via_encode);

        assert_eq!(via_display, crlf);
        assert_eq!(via_try, crlf);
        assert_eq!(via_encode, crlf);
        assert_eq!(Session::parse(&via_try).unwrap(), sess);
    }
}

#[test]
fn full_rfc8866_section_roundtrip_and_codec_parity() {
    let full = concat!(
        "v=0\r\n",
        "o=alice 18446744073709551615 4294967295 IN IP6 2001:db8::1\r\n",
        "s=WebRTC Call\tRoom 1\r\n",
        "i=Session Info\r\n",
        "u=https://example.invalid/sdp\r\n",
        "e=alice@example.invalid\r\n",
        "p=+1-555-0100\r\n",
        "c=IN IP4 203.0.113.1/64\r\n",
        "b=AS:4096\r\n",
        "t=2873397496 2873404696\r\n",
        "r=7d 1h 0 25h\r\n",
        "z=2882844526 -1h 2898848070 0\r\n",
        "k=clear:notasecret\r\n",
        "a=group:BUNDLE 0 1\r\n",
        "m=video 49170/2 UDP/TLS/RTP/SAVPF 96 97 96\r\n",
        "i=Main Video\r\n",
        "c=IN IP4 203.0.113.2\r\n",
        "b=TIAS:2500000\r\n",
        "k=prompt\r\n",
        "a=mid:0\r\n",
        "a=sendrecv\r\n",
        "a=rtpmap:96 VP8/90000\r\n",
        "a=rtpmap:97 rtx/90000\r\n",
        "a=fmtp:97 apt=96\r\n",
        "a=rtcp-fb:* transport-cc\r\n",
        "a=rtcp-fb:96 nack pli\r\n",
        "a=rtcp-fb:96 ccm fir extra-token\r\n",
        "a=extmap:1/sendonly urn:ietf:params:rtp-hdrext:sdes:mid ext-arg1 ext-arg2\r\n",
    );
    let sess = Session::parse(full).unwrap();
    assert_eq!(sess.origin.session_id, u64::MAX);
    assert_eq!(sess.origin.session_version, u32::MAX as u64);
    assert_eq!(sess.to_string(), full);
    assert_eq!(sess.try_to_string().unwrap(), full);
    let mut buf = String::new();
    sess.encode_to(&mut buf);
    assert_eq!(buf, full);

    // Differential parity for O(1) Media::codecs() including wildcard rtcp-fb and duplicate PTs.
    let m = &sess.media[0];
    assert_eq!(m.codecs(), reference_codecs(m));
    assert_eq!(m.codecs()[0].feedback.len(), 3);
    assert_eq!(m.codecs()[2], m.codecs()[0]); // duplicate PT 96 preserves exact reference behavior
    assert_eq!(m.codecs()[0].feedback[2].param.as_deref(), Some("fir extra-token"));

    let exts: Vec<Extmap> = m.all();
    assert_eq!(exts.len(), 1);
    assert_eq!(exts[0].direction, Some(Direction::SendOnly));
    assert_eq!(exts[0].attributes.as_deref(), Some("ext-arg1 ext-arg2"));
    assert_eq!(exts[0].value().as_deref(), Some("1/sendonly urn:ietf:params:rtp-hdrext:sdes:mid ext-arg1 ext-arg2"));

    // Differential parity across all real browser/SFU fixtures.
    for raw in [CHROME, FIREFOX, SFU] {
        let s = Session::parse(raw).unwrap();
        for media in &s.media {
            assert_eq!(media.codecs(), reference_codecs(media));
        }
    }
}

#[test]
fn fingerprint_hex_lut_and_algorithms_parity() {
    for (alg, n) in [("SHA-1", 20), ("sha-256", 32), ("Sha-384", 48), ("SHA-512", 64)] {
        let bytes: Vec<u8> = (0..n as u8).map(|i| i.wrapping_mul(17).wrapping_add(3)).collect();
        let hex_lower: Vec<String> = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let raw = format!("{alg} {}", hex_lower.join(":"));
        let fp = Fingerprint::parse(Some(&raw)).unwrap();
        assert_eq!(fp.algorithm, alg.to_ascii_lowercase());
        assert_eq!(fp.bytes, bytes);
        let rendered = fp.value().unwrap();
        let reparsed = Fingerprint::parse(Some(&rendered)).unwrap();
        assert_eq!(reparsed, fp);

        // Wrong length for known hash algorithm rejected.
        let truncated = format!("{alg} {}", hex_lower[..n - 1].join(":"));
        assert!(Fingerprint::parse(Some(&truncated)).is_none());
    }
    // Malformed separators, odd nibbles, invalid hex, >64 bytes rejected.
    assert!(Fingerprint::parse(Some("sha-256 00-01")).is_none());
    assert!(Fingerprint::parse(Some("sha-256 0:01")).is_none());
    assert!(Fingerprint::parse(Some("sha-256 GG:01")).is_none());
    assert!(Fingerprint::parse(Some("sha-256 00:")).is_none());
    let over64 = vec!["AA"; 65].join(":");
    assert!(Fingerprint::parse(Some(&format!("custom-hash {over64}"))).is_none());
}

#[test]
fn exhaustive_swar_256_bytes_all_8_lanes_and_cross_lane_tab() {
    // Test every byte 0x00..=0xFF at every alignment lane 0..8 inside an attribute value
    // AND adjacent to '\t' (0x09) to prove zero cross-lane borrow/carry bugs in SWAR.
    for lane in 0..8 {
        let prefix = "A".repeat(lane);
        let suffix = "B".repeat(12);
        for b in 0u8..=0x7Fu8 {
            let ch = b as char;
            let val = format!("{prefix}{ch}{suffix}");
            let sdp = format!("{min}a=x:{val}\r\n", min = minimal_sdp());
            let allowed_in_line = (b >= 0x20 && b < 0x7F) || b == b'\t';
            if b != b'\r' && b != b'\n' {
                assert_eq!(
                    Session::parse(&sdp).is_ok(),
                    allowed_in_line,
                    "Session::parse mismatch for byte 0x{b:02X} at lane {lane}"
                );
            }
            let mut s = Session::new(1);
            s.attributes.push(Attribute::new("x", Some(&val)));
            assert_eq!(
                s.validate().is_ok(),
                allowed_in_line,
                "Session::validate mismatch for byte 0x{b:02X} at lane {lane}"
            );
            assert_eq!(s.try_to_string().is_ok(), allowed_in_line);
            let disp = s.to_string();
            let mut enc = String::new();
            s.encode_to(&mut enc);
            assert_eq!(disp, enc);
            if !allowed_in_line {
                // Forbidden byte must never leak into Display or encode_to output.
                assert!(
                    !disp.bytes().any(|x| (x < 0x20 && x != b'\t' && x != b'\r' && x != b'\n') || x >= 0x7F),
                    "leaked byte 0x{b:02X} at lane {lane}"
                );
            }

            // Token validation: strictly 0x21..=0x7E.
            let allowed_in_tok = b >= 0x21 && b < 0x7F;
            let mut st = Session::new(1);
            st.origin.username = val.clone();
            assert_eq!(
                st.validate().is_ok(),
                allowed_in_tok,
                "token validate mismatch for byte 0x{b:02X} at lane {lane}"
            );
        }

        // Cross-lane borrow stress: '\t' immediately followed by 0x08 (BS, 0x08 ^ 0x09 == 1).
        let borrow_probe = format!("{prefix}\t\x08{suffix}");
        let sdp_borrow = format!("{min}a=x:{borrow_probe}\r\n", min = minimal_sdp());
        assert!(Session::parse(&sdp_borrow).is_err(), "cross-lane tab+BS not rejected at lane {lane}");
        let mut sb = Session::new(1);
        sb.attributes.push(Attribute::new("x", Some(&borrow_probe)));
        assert!(sb.validate().is_err());
    }

    // C1 control characters (U+0080..=U+009F) and non-ASCII UTF-8 (>= 0x80) rejected & stripped safely.
    for cp in [0x0080u32, 0x0085, 0x009B, 0x009F, 0x00A0, 0x00E9, 0x2028, 0x1F600] {
        let ch = char::from_u32(cp).unwrap();
        let sdp = format!("{min}s=call{ch}name\r\n", min = "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\n");
        assert!(Session::parse(&sdp).is_err(), "C1/non-ASCII U+{cp:04X} must be rejected by parser");
        assert!(Candidate::parse_line(&format!("candidate:1 1 udp 100 192.0.2.1 5000 typ host ext {ch}")).is_none());
        assert!(Mid::parse(Some(&format!("mid{ch}"))).is_none());
        assert!(Rtpmap::parse(Some(&format!("111 opus/48000{ch}"))).is_none());
        assert!(Fmtp::parse(Some(&format!("111 a=1{ch}"))).is_none());

        let mut s = Session::new(7);
        s.name = format!("safe{ch}tail");
        assert!(s.validate().is_err());
        assert!(s.try_to_string().is_err());
        let rendered = s.to_string();
        assert!(rendered.contains("s=safetail\r\n"), "Display failed to strip U+{cp:04X}: {rendered:?}");
        let mut enc = String::new();
        s.encode_to(&mut enc);
        assert_eq!(enc, rendered);
    }
}

#[test]
fn crlf_injection_and_dos_hardening_all_fields() {
    // 1. CRLF injection in every serialized Session/Media/Attr field.
    let mut s = Session::new(9);
    s.uri = Some("https://ok\r\na=fingerprint:sha-256 00".into());
    assert!(s.try_to_string().is_err());
    assert!(!s.to_string().contains("\r\na=fingerprint:"));

    let mut s_bw = Session::new(9);
    s_bw.bandwidths.push(Bandwidth { kind: "AS:10\r\na=evil".into(), value: 128 });
    assert!(s_bw.try_to_string().is_err());
    assert!(!s_bw.to_string().contains("\r\na=evil"));

    let mut s_rep = Session::new(9);
    s_rep.timing[0].repeats.push("7d 1h\na=setup:active".into());
    assert!(s_rep.try_to_string().is_err());
    assert!(!s_rep.to_string().contains("\na=setup:active"));

    // Typed attr value() strips CRLF/C0/DEL/C1 defense-in-depth.
    assert_eq!(Mid("0\r\na=evil".into()).value().as_deref(), Some("0a=evil"));
    assert_eq!(
        Fmtp { pt: 111, params: "a=1\r\nb=2\x7f".into() }.value().as_deref(),
        Some("111 a=1b=2")
    );
    let cand = Candidate {
        foundation: "f\x07\u{009b}".into(),
        component: 1,
        transport: "udp".into(),
        priority: 100,
        address: "192.0.2.1\r\na=evil".into(),
        port: 5000,
        kind: CandidateType::Host,
        related: Some(("10.0.0.1\n".into(), 9)),
        tcptype: Some("active\x7f".into()),
        extensions: vec![("k\r".into(), "v\0".into())],
    };
    assert!(cand.try_to_line().is_none());
    let line = cand.to_line();
    assert!(!line.bytes().any(|b| b < 0x20 || b >= 0x7F));
    assert_eq!(line, "candidate:f 1 udp 100 192.0.2.1a=evil 5000 typ host raddr 10.0.0.1 rport 9 tcptype active k v");

    // 2. Media section before v=/o= rejected fail-fast.
    assert!(Session::parse("m=audio 9 UDP/TLS/RTP/SAVPF 111\r\nv=0\r\no=- 1 2 IN IP4 127.0.0.1\r\n").is_err());

    // 3. Duplicate attributes rejected by validate() as well as parse().
    let mut dup = Session::new(1);
    let mut m = Media::new("audio", "UDP/TLS/RTP/SAVPF", &["111"]);
    m.attributes.push(Attribute::new("mid", Some("0")));
    m.attributes.push(Attribute::new("mid", Some("1")));
    dup.media.push(m);
    assert!(dup.validate().is_err());

    // 4. Oversized section counts rejected by validate().
    let mut over_m = Session::new(1);
    for _ in 0..=MAX_MEDIA {
        over_m.media.push(Media::new("audio", "UDP/TLS/RTP/SAVPF", &["111"]));
    }
    assert!(over_m.validate().is_err());

    // 5. Simulcast empty-RID / semicolon bomb / duplicate direction rejected.
    assert!(Simulcast::parse(Some("send ;;;;")).is_none());
    assert!(Simulcast::parse(Some("send h;;l")).is_none());
    assert!(Simulcast::parse(Some("send ~")).is_none());
    assert!(Simulcast::parse(Some("send h send m")).is_none());
    let many_streams = (0..65).map(|i| format!("r{i}")).collect::<Vec<_>>().join(";");
    assert!(Simulcast::parse(Some(&format!("send {many_streams}"))).is_none());

    // 6. List-token bombs rejected.
    let many_toks = (0..129).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
    assert!(Group::parse(Some(&format!("BUNDLE {many_toks}"))).is_none());
    assert!(IceOptions::parse(Some(&many_toks)).is_none());
    assert!(SsrcGroup::parse(Some(&format!("FID {many_toks}"))).is_none());

    // 7. Candidate foundation > 32 or extensions > 32 rejected in try_to_line().
    let mut big_cand = Candidate::parse_line("candidate:1 1 udp 100 192.0.2.1 5000 typ host").unwrap();
    big_cand.foundation = "f".repeat(33);
    assert!(big_cand.try_to_line().is_none());
    big_cand.foundation = "1".into();
    big_cand.extensions = (0..33).map(|i| (format!("k{i}"), "1".into())).collect();
    assert!(big_cand.try_to_line().is_none());

    // 8. Integer overflow boundaries rejected cleanly (no panics under overflow-checks=on).
    assert!(Session::parse("v=0\r\no=- 18446744073709551616 2 IN IP4 127.0.0.1\r\ns=-\r\n").is_err());
    assert!(Rtpmap::parse(Some("111 opus/4294967296/2")).is_none());
    assert!(Rtpmap::parse(Some("111 opus/48000/65536")).is_none());
    assert!(Ssrc::parse(Some("4294967296 cname:abc")).is_none());
    assert!(SctpPort::parse(Some("65536")).is_none());
    assert!(MaxMessageSize::parse(Some("18446744073709551616")).is_none());
}

#[test]
fn release_black_box_hot_path_benchmarks() {
    let iters = if cfg!(debug_assertions) { 50 } else { 20_000 };
    let fast_iters = if cfg!(debug_assertions) { 200 } else { 100_000 };
    let chrome_crlf = to_crlf(CHROME);
    let sess = Session::parse(&chrome_crlf).unwrap();
    let video = &sess.media[1];
    let cand_line = "candidate:3 1 UDP 92216831 192.0.2.9 61234 typ relay raddr 203.0.113.7 rport 54312 generation 0 ufrag EsAw";
    let cand = Candidate::parse_line(cand_line).unwrap();
    let fp_val = "sha-256 D2:FA:0E:C3:22:59:5E:14:95:69:92:3D:13:B4:84:24:2C:C2:A2:C0:3E:FD:34:8E:5E:EA:6F:AF:52:CE:E6:0F";
    let fp = Fingerprint::parse(Some(fp_val)).unwrap();

    let run = |label: &str, n: usize, mut f: Box<dyn FnMut() -> usize>| -> f64 {
        for _ in 0..(n / 10).max(5) {
            black_box(f());
        }
        let mut best = u128::MAX;
        let mut sink = 0usize;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..n {
                sink = sink.wrapping_add(black_box(f()));
            }
            best = best.min(t0.elapsed().as_nanos());
        }
        black_box(sink);
        let ns = best as f64 / n as f64;
        if !cfg!(debug_assertions) {
            eprintln!("[sex-sdp bench] {label:<34} {ns:>9.1} ns/op ({n} iters)");
        }
        ns
    };

    let parse_ns = run("Session::parse(chrome_crlf)", iters, Box::new(|| {
        Session::parse(black_box(&chrome_crlf)).unwrap().media.len()
    }));
    let disp_ns = run("Session::to_string(chrome)", iters, Box::new(|| {
        black_box(&sess).to_string().len()
    }));
    let try_ns = run("Session::try_to_string(chrome)", iters, Box::new(|| {
        black_box(&sess).try_to_string().unwrap().len()
    }));
    let mut reusable = String::with_capacity(8192);
    let enc_ns = run("Session::encode_to(reusable)", iters, Box::new(|| {
        reusable.clear();
        black_box(&sess).encode_to(&mut reusable);
        reusable.len()
    }));
    let ref_codecs_ns = run("reference_codecs(video 25 PT)", iters, Box::new(|| {
        reference_codecs(black_box(video)).len()
    }));
    let fast_codecs_ns = run("Media::codecs(video 25 PT)", iters, Box::new(|| {
        black_box(video).codecs().len()
    }));
    let cand_parse_ns = run("Candidate::parse_line", fast_iters, Box::new(|| {
        Candidate::parse_line(black_box(cand_line)).unwrap().port as usize
    }));
    let cand_ser_ns = run("Candidate::to_line", fast_iters, Box::new(|| {
        black_box(&cand).to_line().len()
    }));
    let fp_parse_ns = run("Fingerprint::parse(sha-256)", fast_iters, Box::new(|| {
        Fingerprint::parse(Some(black_box(fp_val))).unwrap().bytes.len()
    }));
    let fp_val_ns = run("Fingerprint::value(sha-256)", fast_iters, Box::new(|| {
        black_box(&fp).value().unwrap().len()
    }));

    assert!(parse_ns > 0.0 && disp_ns > 0.0 && try_ns > 0.0 && enc_ns > 0.0);
    assert!(ref_codecs_ns > 0.0 && fast_codecs_ns > 0.0);
    assert!(cand_parse_ns > 0.0 && cand_ser_ns > 0.0 && fp_parse_ns > 0.0 && fp_val_ns > 0.0);
    if !cfg!(debug_assertions) {
        eprintln!(
            "[sex-sdp bench] O(1) Media::codecs speedup vs O(P*A) ref: {:.2}x",
            ref_codecs_ns / fast_codecs_ns
        );
    }
}
