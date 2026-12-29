// SPDX-License-Identifier: GPL-3.0-only
//! Security, injection, bounds, and fuzz regression tests for `sex-sdp`.
use sex_sdp::*;

fn minimal_sdp() -> &'static str {
    "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n"
}

#[test]
fn serializer_blocks_crlf_lf_nul_and_colon_injection() {
    let mut s = Session::new(42);
    s.origin.username = "alice\r\nc=IN IP4 6.6.6.6".into();
    assert!(s.validate().is_err());
    assert!(s.try_to_string().is_err());
    // Infallible Display strips CR/LF/NUL so no forged SDP line is ever emitted.
    let rendered = s.to_string();
    assert!(!rendered.contains("\r\nc=IN IP4 6.6.6.6"));
    assert!(!rendered.contains('\0'));

    // Attribute value injection.
    let mut s2 = Session::new(42);
    s2.attributes.push(Attribute::new("mid", Some("0\r\na=fingerprint:sha-256 00:00")));
    assert!(s2.try_to_string().is_err());
    let rendered2 = s2.to_string();
    assert!(!rendered2.contains("\r\na=fingerprint:"));

    // Attribute name colon smuggling rejected by validate().
    let mut s3 = Session::new(42);
    s3.attributes.push(Attribute::flag("mid:0"));
    assert!(s3.validate().is_err());

    // Media field injection + NUL.
    let mut s4 = Session::new(42);
    let mut m = Media::new("audio", "UDP/TLS/RTP/SAVPF", &["111"]);
    m.info = Some("hi\0\na=setup:active".into());
    s4.media.push(m);
    assert!(s4.try_to_string().is_err());
    let rendered4 = s4.to_string();
    assert!(!rendered4.contains('\0'));
    assert!(!rendered4.contains("\r\na=setup:active"));

    // Trickled candidate injection.
    let bad_cand = Candidate {
        foundation: "1\r\na=setup:active".into(),
        component: 1,
        transport: "udp".into(),
        priority: 100,
        address: "192.0.2.1".into(),
        port: 9000,
        kind: CandidateType::Host,
        related: None,
        tcptype: None,
        extensions: vec![],
    };
    assert!(bad_cand.try_to_line().is_none());
    let line = bad_cand.to_line();
    assert!(!line.contains('\r') && !line.contains('\n') && !line.contains('\0'));
}

#[test]
fn parser_rejects_nul_bare_cr_and_count_bombs() {
    // NUL byte and bare CR inside lines.
    assert!(Session::parse("v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\0evil\r\n").is_err());
    assert!(Session::parse("v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\ra=evil:1\r\n").is_err());

    // Byte size bomb (> MAX_SDP_BYTES).
    let huge = format!("{}a=x:{}\r\n", minimal_sdp(), "A".repeat(MAX_SDP_BYTES + 1));
    assert!(Session::parse(&huge).is_err());

    // Line count bomb (> MAX_LINES).
    let mut many_lines = String::from(minimal_sdp());
    for _ in 0..=MAX_LINES {
        many_lines.push_str("\r\n");
    }
    assert!(Session::parse(&many_lines).is_err());

    // Unbounded a= bomb at session level.
    let mut attr_bomb = String::from(minimal_sdp());
    for i in 0..=MAX_SESSION_ATTRIBUTES {
        attr_bomb.push_str(&format!("a=x:{i}\r\n"));
    }
    assert!(Session::parse(&attr_bomb).is_err());

    // Unbounded m= bomb.
    let mut media_bomb = String::from(minimal_sdp());
    for _ in 0..=MAX_MEDIA {
        media_bomb.push_str("m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n");
    }
    assert!(Session::parse(&media_bomb).is_err());

    // Unbounded c= bomb in media section.
    let mut conn_bomb = format!("{}m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n", minimal_sdp());
    for _ in 0..=MAX_CONNECTIONS {
        conn_bomb.push_str("c=IN IP4 0.0.0.0\r\n");
    }
    assert!(Session::parse(&conn_bomb).is_err());

    // Unbounded formats bomb on m= line.
    let fmts = (0..=MAX_FORMATS).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
    let fmt_bomb = format!("{}m=audio 9 UDP/TLS/RTP/SAVPF {fmts}\r\n", minimal_sdp());
    assert!(Session::parse(&fmt_bomb).is_err());
}

#[test]
fn parser_rejects_duplicates_contradictions_and_bad_numbers() {
    // Duplicate v=, o=, s=, session c=, and unsupported v=1.
    assert!(Session::parse("v=1\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\n").is_err());
    assert!(Session::parse("v=0\r\nv=0\r\no=- 1 2 IN IP4 127.0.0.1\r\n").is_err());
    assert!(Session::parse("v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\no=- 1 2 IN IP4 127.0.0.1\r\n").is_err());
    assert!(Session::parse("v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=a\r\ns=b\r\n").is_err());
    assert!(Session::parse("v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\nc=IN IP4 0.0.0.0\r\nc=IN IP4 0.0.0.0\r\n").is_err());

    // Contradictory directions & duplicate mid / setup / ice-ufrag / ice-pwd in one section.
    let base_m = format!("{}m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n", minimal_sdp());
    assert!(Session::parse(&format!("{base_m}a=sendonly\r\na=recvonly\r\n")).is_err());
    assert!(Session::parse(&format!("{base_m}a=mid:0\r\na=mid:1\r\n")).is_err());
    assert!(Session::parse(&format!("{base_m}a=setup:active\r\na=setup:passive\r\n")).is_err());
    assert!(Session::parse(&format!("{base_m}a=ice-ufrag:a\r\na=ice-ufrag:b\r\n")).is_err());
    assert!(Session::parse(&format!("{base_m}a=ice-pwd:aaaaaaaaaaaaaaaaaaaaaa\r\na=ice-pwd:bbbbbbbbbbbbbbbbbbbbbb\r\n")).is_err());

    // Port overflow, port/0, port range overflow > 65535, empty formats.
    assert!(Session::parse(&format!("{}m=audio 65536 UDP/TLS/RTP/SAVPF 111\r\n", minimal_sdp())).is_err());
    assert!(Session::parse(&format!("{}m=audio 9/0 UDP/TLS/RTP/SAVPF 111\r\n", minimal_sdp())).is_err());
    assert!(Session::parse(&format!("{}m=audio 65530/10 UDP/TLS/RTP/SAVPF 111\r\n", minimal_sdp())).is_err());
    assert!(Session::parse(&format!("{}m=audio 9 UDP/TLS/RTP/SAVPF\r\n", minimal_sdp())).is_err());
    // Port 0 (rejected section) remains valid per RFC 8866.
    assert!(Session::parse(&format!("{}m=audio 0 UDP/TLS/RTP/SAVPF 111\r\n", minimal_sdp())).unwrap().media[0].rejected());

    // Malformed a= name, b= kind, c= / t= trailing tokens.
    assert!(Session::parse(&format!("{base_m}a=:val\r\n")).is_err());
    assert!(Session::parse(&format!("{base_m}a=bad name:val\r\n")).is_err());
    assert!(Session::parse(&format!("{base_m}b=:1000\r\n")).is_err());
    assert!(Session::parse(&format!("{base_m}c=IN IP4 0.0.0.0 extra\r\n")).is_err());
    assert!(Session::parse("v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0 99\r\n").is_err());
}

#[test]
fn typed_attrs_enforce_rfc_ranges_and_reject_control_bytes() {
    // Payload types > 127 rejected everywhere.
    let s = Session::parse(&format!("{}m=audio 9 UDP/TLS/RTP/SAVPF 111 128 255\r\n", minimal_sdp())).unwrap();
    assert_eq!(s.media[0].payload_types(), vec![111]);
    assert!(Rtpmap::parse(Some("128 opus/48000/2")).is_none());
    assert!(Rtpmap::parse(Some("111 opus/0/2")).is_none()); // clock=0
    assert!(Rtpmap::parse(Some("111 opus/48000/0")).is_none()); // channels=0
    assert!(Rtpmap::parse(Some("111 /48000")).is_none()); // empty encoding
    assert!(Rtpmap::parse(Some("111 opus/48000/2/extra")).is_none());
    assert!(Fmtp::parse(Some("128 foo=1")).is_none());
    assert!(RtcpFb::parse(Some("128 nack")).is_none());
    assert!(Extmap::parse(Some("0 urn:example")).is_none()); // id=0 reserved
    let rid = Rid::parse(Some("h send pt=96,128,255")).unwrap();
    assert_eq!(rid.payload_types(), vec![96]);

    // Fingerprint length validation and trailing token rejection.
    assert!(Fingerprint::parse(Some("sha-256 AA:BB")).is_none());
    assert!(Fingerprint::parse(Some("sha-256 00:01:02:03:04:05:06:07:08:09:0A:0B:0C:0D:0E:0F:10:11:12:13:14:15:16:17:18:19:1A:1B:1C:1D:1E:1F extra")).is_none());

    // SSRC / SSRC-group validation.
    assert!(Ssrc::parse(Some("1234 :val")).is_none());
    assert!(SsrcGroup::parse(Some("FID")).is_none());

    // Control chars in direct Attr::parse / Candidate::parse_line.
    assert!(Mid::parse(Some("0\r\na=evil")).is_none());
    assert!(IceUfrag::parse(Some("abcd\0")).is_none());
    assert!(Candidate::parse_line("candidate:1 1 udp 100 192.0.2.1 5000 typ host\r\na=evil:1").is_none());
    assert!(Candidate::parse_line("candidate:1 0 udp 100 192.0.2.1 5000 typ host").is_none()); // component=0
    assert!(Candidate::parse_line("candidate:1 257 udp 100 192.0.2.1 5000 typ host").is_none()); // component>256
    assert!(Candidate::parse_line("candidate:1 1 udp 0 192.0.2.1 5000 typ host").is_none()); // priority=0
    assert!(Candidate::parse_line("candidate:1 1 udp 100 192.0.2.1 5000 typ host stray").is_none()); // odd ext
    assert!(Candidate::parse_line("candidate:1 1 udp 100 192.0.2.1 5000 typ srflx rport 1234").is_none()); // missing raddr
    assert!(Candidate::parse_line("candidate:1 1 udp 100 192.0.2.1 5000 typ srflx raddr 0.0.0.0").is_none()); // missing rport
}

#[test]
fn extmap_mid_ice_credential_caps_and_plus_sign_rejection() {
    // P0 #2: Extmap ID must be in 1..=255 (prevents u16 -> u8 truncation to 0 in sex-rtp).
    assert!(Extmap::parse(Some("255 urn:ietf:params:rtp-hdrext:sdes:mid")).is_some());
    assert!(Extmap::parse(Some("256 urn:ietf:params:rtp-hdrext:sdes:mid")).is_none());
    assert!(Extmap::parse(Some("4096 urn:ietf:params:rtp-hdrext:sdes:mid")).is_none());

    // P0 #1: ICE credentials capped at <= 256 bytes (RFC 8839 5.4).
    let ok256 = "a".repeat(256);
    let bad257 = "a".repeat(257);
    assert!(IceUfrag::parse(Some(&ok256)).is_some());
    assert!(IceUfrag::parse(Some(&bad257)).is_none());
    assert!(IcePwd::parse(Some(&ok256)).is_some());
    assert!(IcePwd::parse(Some(&bad257)).is_none());
    let base_m = format!("{}m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n", minimal_sdp());
    assert!(Session::parse(&format!("{base_m}a=ice-ufrag:{ok256}\r\na=ice-pwd:{ok256}\r\n")).is_ok());
    assert!(Session::parse(&format!("{base_m}a=ice-ufrag:{bad257}\r\n")).is_err());
    assert!(Session::parse(&format!("{base_m}a=ice-pwd:{bad257}\r\n")).is_err());

    // P1 #3: Mid capped at <= 255 bytes (RFC 8285 two-byte RTP extension payload max).
    let ok255 = "m".repeat(255);
    assert!(Mid::parse(Some(&ok255)).is_some());
    assert!(Mid::parse(Some(&ok256)).is_none());
    assert!(Session::parse(&format!("{base_m}a=mid:{ok255}\r\n")).is_ok());
    assert!(Session::parse(&format!("{base_m}a=mid:{ok256}\r\n")).is_err());
    let mut manual = Media::new("audio", "UDP/TLS/RTP/SAVPF", &["111"]);
    manual.attributes.push(Attribute::new("mid", Some(&ok256)));
    assert_eq!(manual.mid(), None);

    // P1 #6: Reject leading '+' in hex pairs and all unsigned SDP integers.
    let mut plus_fp = String::from("sha-256 +a");
    for _ in 1..32 { plus_fp.push_str(":01"); }
    assert!(Fingerprint::parse(Some(&plus_fp)).is_none());
    assert!(Session::parse("v=+0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\n").is_err());
    assert!(Session::parse("v=0\r\no=- +1 2 IN IP4 127.0.0.1\r\ns=-\r\n").is_err());
    assert!(Session::parse(&format!("{}m=audio +9 UDP/TLS/RTP/SAVPF 111\r\n", minimal_sdp())).is_err());
    assert!(Session::parse(&format!("{}b=AS:+100\r\n", minimal_sdp())).is_err());
    assert!(Session::parse("v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=+0 0\r\n").is_err());
    let s_plus_pt = Session::parse(&format!("{}m=audio 9 UDP/TLS/RTP/SAVPF +111 96\r\n", minimal_sdp())).unwrap();
    assert_eq!(s_plus_pt.media[0].payload_types(), vec![96]);
    assert!(Rtpmap::parse(Some("+111 opus/48000/2")).is_none());
    assert!(Rtpmap::parse(Some("111 opus/+48000/2")).is_none());
    assert!(Rtpmap::parse(Some("111 opus/48000/+2")).is_none());
    assert!(Fmtp::parse(Some("+111 minptime=10")).is_none());
    assert!(RtcpFb::parse(Some("+96 nack")).is_none());
    assert!(Extmap::parse(Some("+1 urn:ietf:params:rtp-hdrext:sdes:mid")).is_none());
    assert!(SctpPort::parse(Some("+5000")).is_none());
    assert!(MaxMessageSize::parse(Some("+262144")).is_none());
    assert!(Ptime::parse(Some("+20")).is_none());
    assert!(MaxPtime::parse(Some("+120")).is_none());
    assert!(Ssrc::parse(Some("+1234 cname:abc")).is_none());
    assert!(SsrcGroup::parse(Some("FID +1234 5678")).is_none());
    assert!(Rtcp::parse(Some("+9 IN IP4 0.0.0.0")).is_none());
    assert!(Candidate::parse_line("candidate:1 +1 udp 100 192.0.2.1 5000 typ host").is_none());
    assert!(Candidate::parse_line("candidate:1 1 udp +100 192.0.2.1 5000 typ host").is_none());
    assert!(Candidate::parse_line("candidate:1 1 udp 100 192.0.2.1 +5000 typ host").is_none());
    assert!(Candidate::parse_line("candidate:1 1 udp 100 192.0.2.1 5000 typ srflx raddr 0.0.0.0 rport +0").is_none());
}

#[test]
fn hostile_sdp_fuzz_sweep_zero_panics() {
    let mut state = 0xd1b5_4a32_d192_ed03u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let alphabet = b"v=0o-s1234567890 INIP46.:\r\n\0a=m/bcrtkpufdeghjlqvwxyzABCDEF*;~ ";
    for _ in 0..2500 {
        let len = (next_u64() % 256) as usize;
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            s.push(alphabet[(next_u64() as usize) % alphabet.len()] as char);
        }
        if let Ok(sess) = Session::parse(&s) {
            let out = sess.to_string();
            let _ = sess.validate();
            let _ = Session::parse(&out);
            for m in &sess.media {
                let _ = m.codecs();
                let _ = sess.ice_credentials(m);
                let _ = sess.fingerprint(m);
                let _ = sess.setup(m);
            }
        }
        let _ = Candidate::parse_line(&s);
        let _ = Rtpmap::parse(Some(&s));
        let _ = Fmtp::parse(Some(&s));
        let _ = Fingerprint::parse(Some(&s));
        let _ = Simulcast::parse(Some(&s));
    }
}
