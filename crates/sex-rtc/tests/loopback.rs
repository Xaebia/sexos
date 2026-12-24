// SPDX-License-Identifier: GPL-3.0-only
// Two peer connections of one page call each other through the text protocol the page
// uses (sex-js op::RTC), over an in-memory "loopback" network: offer and answer, trickled
// candidates, ICE, DTLS-SRTP, then VP8 pictures and G.711 sound both ways, a PLI asking
// for a key frame, and getStats counting bytes.
use sex_rtc::Rtc;
use std::net::SocketAddr;

const OWNER: u64 = 7;

fn json(s: &str) -> serde_json::Value { serde_json::from_str(s).unwrap_or_else(|e| panic!("{e}: {s}")) }

fn call(r: &mut Rtc, args: &[&str]) -> serde_json::Value {
    let out = r.call(OWNER, args).expect("answered");
    assert!(!out.starts_with('!'), "{args:?}: {out}");
    json(&out)
}

/// Delivers datagrams between the peers' sockets, and trickles candidates both ways.
fn run(r: &mut Rtc, socks: &[(u32, SocketAddr)], ms: u64) {
    for _ in 0..ms {
        r.now += 1;
        r.handle_timeout();
        for _ in 0..4 {
            let mut moved = false;
            for &(id, _) in socks {
                while let Some((route, data)) = r.peer(id).unwrap().poll_transmit() {
                    let sex_ice::Route::Udp { from, to } = route else { panic!("no TURN here") };
                    if let Some(&(dst, _)) = socks.iter().find(|s| s.1 == to) { r.receive(dst, to, from, &data); moved = true; }
                }
            }
            if !moved { break; }
        }
        r.collect();
        for (_, ev) in std::mem::take(&mut r.events) {
            let f: Vec<&str> = ev.split('\t').collect();
            if f[2] == "candidate" {
                let id: u32 = f[1].parse().unwrap();
                let other = socks.iter().find(|s| s.0 != id).unwrap().0.to_string();
                r.call(OWNER, &["candidate", &other, f[4], f[3]]).unwrap();
            }
        }
        for id in r.wants_transport() {
            let addr = socks.iter().find(|s| s.0 == id).unwrap().1;
            r.start_transport(id, &[addr], &[]);
        }
    }
}

#[test]
fn two_peers_call_each_other() {
    let mut r = Rtc::new([5; 32]);
    let a = call(&mut r, &["new", "stun:stun.example.org\nturn:turn.example.org:443?transport=tcp\tuser\tpass", "all"])["id"].as_u64().unwrap() as u32;
    let b = call(&mut r, &["new", "", "all"])["id"].as_u64().unwrap() as u32;
    let (sa, sb) = (a.to_string(), b.to_string());
    assert!(r.call(OWNER, &["new", "http://nope", "all"]).unwrap().starts_with("!SyntaxError"));
    call(&mut r, &["addtrack", &sa, "audio", "sendrecv", "mic", "s1", "tmic", ""]);
    call(&mut r, &["addtrack", &sa, "video", "sendrecv", "camera", "s1", "tcam", "h,1,900000,1,;m,1,300000,2,"]);
    let offer = call(&mut r, &["offer", &sa])["sdp"].as_str().unwrap().to_string();
    for want in ["a=group:BUNDLE 0 1", "a=fingerprint:sha-256 ", "a=ice-ufrag:", "a=rtpmap:96 VP8/90000", "a=rtpmap:111 opus/48000/2", "a=setup:actpass", "a=msid:s1 tcam", "a=rtcp-mux"] {
        assert!(offer.contains(want), "offer lacks {want}:\n{offer}");
    }
    let st = call(&mut r, &["local", &sa, "offer", ""]);
    assert_eq!(st["state"]["sig"], "have-local-offer");
    let st = call(&mut r, &["remote", &sb, "offer", &offer]);
    assert_eq!(st["tracks"].as_array().unwrap().len(), 2);
    assert_eq!(st["state"]["t"][1]["rtrack"], "tcam");
    assert_eq!(st["state"]["t"][1]["rstreams"][0], "s1");
    // B sends its camera back on the video transceiver the offer made.
    let i = call(&mut r, &["addtrack", &sb, "video", "sendrecv", "camera", "s2", "tcam2", ""])["index"].as_u64().unwrap();
    assert_eq!(i, 1, "addTrack reuses the offered transceiver");
    let answer = call(&mut r, &["answer", &sb])["sdp"].as_str().unwrap().to_string();
    assert!(answer.contains("a=setup:active") && answer.contains("a=group:BUNDLE 0 1") && answer.contains("a=recvonly") && answer.contains("a=sendrecv"), "{answer}");
    call(&mut r, &["local", &sb, "answer", &answer]);
    let st = call(&mut r, &["remote", &sa, "answer", &answer]);
    assert_eq!(st["state"]["sig"], "stable");
    assert_eq!(st["state"]["t"][0]["cur"], "sendonly");
    assert_eq!(st["state"]["t"][1]["cur"], "sendrecv");
    // The audio sender uses PCMU (Kaleidoscope encodes G.711), listed first.
    assert_eq!(st["state"]["t"][0]["codecs"][0]["mimeType"], "audio/PCMU");
    assert_eq!(st["tracks"].as_array().unwrap().len(), 1);

    let socks = [(a, "10.0.2.15:40001".parse().unwrap()), (b, "10.0.2.15:40002".parse().unwrap())];
    run(&mut r, &socks, 1500);
    for p in [a, b] {
        let p = r.peer(p).unwrap();
        assert_eq!(p.connection, "connected", "{:?}", p.log);
        assert_eq!(p.gathering, "complete");
    }
    // localDescription carries the candidates.
    let d = call(&mut r, &["desc", &sa]);
    assert!(d["local"]["sdp"].as_str().unwrap().contains("a=candidate:"), "{d}");

    // Pictures and sound for a second and a half.
    let (w, h) = (320, 240);
    let mut got = 0;
    let mut keys = 0;
    let mut audio = 0;
    let mut last_pic = Vec::new();
    for t in 0..90 {
        let mut px = vec![0xff20_4060u32; w * h];
        let x0 = (t * 3) % (w - 20);
        for y in 10..30 { for x in x0..x0 + 20 { px[y * w + x] = 0xffff_ffff; } }
        r.send_picture("camera", &px, w, h);
        r.send_sound("mic", &[[1000i16, 1000]; 960]);
        if t == 45 { r.request_keyframe(&format!("rtc:{a}:1")); }
        run(&mut r, &socks, 17);
        while let Some((owner, key, f)) = r.poll_frame() {
            assert_eq!(owner, OWNER);
            match f.codec {
                sex_rtc::Codec::Vp8 => { got += 1; keys += f.keyframe as usize; if key == format!("rtc:{b}:1") { last_pic = f.data.clone(); } r.decoded(&key, 320, 240); }
                sex_rtc::Codec::Pcmu => { audio += 1; assert_eq!(key, format!("rtc:{b}:0")); assert_eq!(f.data.len(), 160); }
                c => panic!("{c:?}"),
            }
        }
    }
    assert!(got > 36, "video frames {got}");
    assert!(keys >= 3, "key frames {keys}");
    assert!(audio > 40, "audio packets {audio}");
    assert!(!last_pic.is_empty());
    // getStats: bytes rise, and the outbound one names the second encoding's limit.
    let s1 = call(&mut r, &["stats", &sa])["stats"].clone();
    run(&mut r, &socks, 200);
    let mut px = vec![0u32; w * h];
    for _ in 0..5 { px.iter_mut().for_each(|p| *p = p.wrapping_add(0x0101_0101)); r.send_picture("camera", &px, w, h); run(&mut r, &socks, 70); }
    let s2 = call(&mut r, &["stats", &sa])["stats"].clone();
    let sent = |s: &serde_json::Value| s.as_array().unwrap().iter().find(|x| x["type"] == "outbound-rtp" && x["kind"] == "video").unwrap()["bytesSent"].as_u64().unwrap();
    assert!(sent(&s2) > sent(&s1), "{s1} {s2}");
    let inbound = s2.as_array().unwrap().iter().find(|x| x["type"] == "inbound-rtp" && x["kind"] == "video").unwrap();
    assert!(inbound["bytesReceived"].as_u64().unwrap() > 1000);
    assert!(s2.as_array().unwrap().iter().any(|x| x["type"] == "candidate-pair" && x["state"] == "succeeded"));
    let out = s2.as_array().unwrap().iter().find(|x| x["type"] == "outbound-rtp" && x["kind"] == "video").unwrap();
    assert_eq!(out["rid"], "h");
    // A's PLI reached B's sender.
    let sb_stats = call(&mut r, &["stats", &sb])["stats"].clone();
    let bout = sb_stats.as_array().unwrap().iter().find(|x| x["type"] == "outbound-rtp" && x["kind"] == "video").unwrap().clone();
    assert!(bout["pliCount"].as_u64().unwrap() >= 1, "{bout}");
    call(&mut r, &["close", &sa]);
    assert_eq!(r.peer(a).unwrap().connection, "closed");
}

#[test]
fn nack_retransmits_exact_cached_srtp_wire_bytes_and_recovers() {
    use std::collections::{BTreeMap, BTreeSet};

    let mut r = Rtc::new([9; 32]);
    let a = call(&mut r, &["new", "", "all"])["id"].as_u64().unwrap() as u32;
    let b = call(&mut r, &["new", "", "all"])["id"].as_u64().unwrap() as u32;
    let (sa, sb) = (a.to_string(), b.to_string());

    call(&mut r, &["addtrack", &sa, "video", "sendrecv", "camera", "s1", "tcam", ""]);
    let offer = call(&mut r, &["offer", &sa])["sdp"].as_str().unwrap().to_string();
    call(&mut r, &["local", &sa, "offer", ""]);
    call(&mut r, &["remote", &sb, "offer", &offer]);
    let answer = call(&mut r, &["answer", &sb])["sdp"].as_str().unwrap().to_string();
    call(&mut r, &["local", &sb, "answer", &answer]);
    call(&mut r, &["remote", &sa, "answer", &answer]);

    let socks = [(a, "10.0.2.15:40101".parse().unwrap()), (b, "10.0.2.15:40102".parse().unwrap())];
    run(&mut r, &socks, 1500);
    for p in [a, b] {
        let peer = r.peer(p).unwrap();
        assert_eq!(peer.connection, "connected", "{:?}", peer.log);
        assert_eq!(peer.dtls_state, "connected");
    }

    let video_ssrc = r.peer(a).unwrap().transceivers[0].ssrc;
    assert!(r.peer(a).unwrap().transceivers[0].codecs.iter().any(|c| c.nack), "video must negotiate NACK");

    // Intercept SRTP packets from A -> B:
    // - Let packet 0 through so B initializes remote_ssrc and jitter-buffer head.
    // - Drop packet 1 twice (initial send + 1st NACK retransmit) to test NACK retry persistence.
    // - Drop packet 2 once (initial send) to test immediate NACK recovery.
    // Every retransmission MUST match the originally dropped SRTP wire bytes bit-for-bit.
    let mut original_wire: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut seen_distinct: Vec<u16> = Vec::new();
    let mut drop_budget: BTreeMap<u16, usize> = BTreeMap::new();
    let mut retransmit_count: BTreeMap<u16, usize> = BTreeMap::new();
    let mut dropped_seqs: BTreeSet<u16> = BTreeSet::new();

    let mut step = |r: &mut Rtc, ms: u64, got_frames: &mut Vec<sex_rtc::peer::Received>| {
        for _ in 0..ms {
            r.now += 1;
            r.handle_timeout();
            for _ in 0..4 {
                let mut moved = false;
                for &(id, _) in &socks {
                    while let Some((route, data)) = r.peer(id).unwrap().poll_transmit() {
                        let sex_ice::Route::Udp { from, to } = route else { panic!("no TURN here") };
                        let mut deliver = true;
                        if id == a && data.len() >= 12 && sex_rtp::is_rtp_or_rtcp(data[0]) && !sex_rtp::is_rtcp(&data) {
                            let ssrc = u32::from_be_bytes([data[8], data[9], data[10], data[11]]);
                            if ssrc == video_ssrc {
                                let seq = u16::from_be_bytes([data[2], data[3]]);
                                if let Some(orig) = original_wire.get(&seq) {
                                    // Retransmission: wire bytes MUST be bit-for-bit identical
                                    // (0 AAD mutation in ext_abs/ext_twcc/ext_mid, 0 nonce reuse).
                                    assert_eq!(
                                        &data, orig,
                                        "NACK retransmission for seq={seq} changed SRTP wire bytes (AAD mutation / AES-GCM nonce reuse)"
                                    );
                                    *retransmit_count.entry(seq).or_insert(0) += 1;
                                } else {
                                    let idx = seen_distinct.len();
                                    seen_distinct.push(seq);
                                    original_wire.insert(seq, data.clone());
                                    if idx == 1 {
                                        drop_budget.insert(seq, 2);
                                        dropped_seqs.insert(seq);
                                    } else if idx == 2 {
                                        drop_budget.insert(seq, 1);
                                        dropped_seqs.insert(seq);
                                    }
                                }
                                if let Some(rem) = drop_budget.get_mut(&seq) {
                                    if *rem > 0 {
                                        *rem -= 1;
                                        deliver = false;
                                    }
                                }
                            }
                        }
                        if deliver {
                            if let Some(&(dst, _)) = socks.iter().find(|s| s.1 == to) {
                                r.receive(dst, to, from, &data);
                                moved = true;
                            }
                        }
                    }
                }
                if !moved { break; }
            }
            r.collect();
            r.events.clear();
            while let Some((owner, key, f)) = r.poll_frame() {
                assert_eq!(owner, OWNER);
                assert_eq!(key, format!("rtc:{b}:0"));
                got_frames.push(f);
            }
        }
    };

    // Realistic moving pattern: keyframes span multiple RTP packets (> MTU) while staying well
    // within SRTP's 64-packet RX replay window across a 2-RTT double-drop NACK retry.
    let (w, h) = (320, 240);
    let mut sent_frames = 0usize;
    let mut got_frames = Vec::new();
    for t in 0..12 {
        let mut px = vec![0xff20_4060u32; w * h];
        let x0 = (t * 17) % (w - 48);
        let y0 = (t * 11) % (h - 48);
        for y in y0..y0 + 48 {
            for x in x0..x0 + 48 {
                let c = (((x ^ y) & 15) * 16) as u32;
                px[y * w + x] = 0xff00_0000 | (c << 16) | ((255 - c) << 8) | 0xff;
            }
        }
        sent_frames += r.send_picture("camera", &px, w, h);
        step(&mut r, 70, &mut got_frames);
    }
    // Let NACK retries and jitter-buffer drain finish cleanly.
    step(&mut r, 600, &mut got_frames);

    assert!(sent_frames >= 10, "expected >= 10 video frames sent, got {sent_frames}");
    assert_eq!(dropped_seqs.len(), 2, "expected 2 dropped video RTP packets, saw {} distinct packets", seen_distinct.len());
    let seq1 = seen_distinct[1];
    let seq2 = seen_distinct[2];
    assert!(retransmit_count.get(&seq1).copied().unwrap_or(0) >= 2, "double-dropped seq={seq1} should retransmit >= 2x: {retransmit_count:?}");
    assert!(retransmit_count.get(&seq2).copied().unwrap_or(0) >= 1, "dropped seq={seq2} should retransmit >= 1x: {retransmit_count:?}");

    // Receiver decrypted and recovered every single frame with zero loss.
    assert_eq!(got_frames.len(), sent_frames, "receiver must recover all {sent_frames} frames via NACK, got {}", got_frames.len());
    assert!(got_frames.iter().any(|f| f.keyframe && !f.data.is_empty()), "expected recovered keyframe");

    // Sender & receiver stats reflect NACK recovery accurately.
    let a_sent = &r.peer(a).unwrap().transceivers[0].sent;
    assert!(a_sent.nacks >= 2, "expected >= 2 NACKs received at sender, got {}", a_sent.nacks);
    assert!(a_sent.retransmitted_packets >= 3, "expected >= 3 retransmitted packets, got {}", a_sent.retransmitted_packets);
    assert!(a_sent.retransmitted_bytes > 0, "expected retransmitted_bytes > 0");
    assert!(r.peer(b).unwrap().transceivers[0].received.nacks >= 2);

    let sa_stats = call(&mut r, &["stats", &sa])["stats"].clone();
    let out = sa_stats.as_array().unwrap().iter().find(|x| x["type"] == "outbound-rtp" && x["kind"] == "video").unwrap();
    assert!(out["nackCount"].as_u64().unwrap() >= 2, "{out}");
    assert!(out["retransmittedPacketsSent"].as_u64().unwrap() >= 3, "{out}");
    assert!(out["retransmittedBytesSent"].as_u64().unwrap() > 0, "{out}");
}
