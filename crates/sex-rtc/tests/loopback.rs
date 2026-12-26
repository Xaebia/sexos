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
fn run(r: &mut Rtc, socks: &[(u32, SocketAddr)], ms: u64) -> Vec<(u64, String)> {
    let mut kept = Vec::new();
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
        for (owner, ev) in std::mem::take(&mut r.events) {
            let f: Vec<&str> = ev.split('\t').collect();
            if f[2] == "candidate" {
                let id: u32 = f[1].parse().unwrap();
                let other = socks.iter().find(|s| s.0 != id).unwrap().0.to_string();
                r.call(OWNER, &["candidate", &other, f[4], f[3]]).unwrap();
            } else {
                kept.push((owner, ev));
            }
        }
        for id in r.wants_transport() {
            let addr = socks.iter().find(|s| s.0 == id).unwrap().1;
            r.start_transport(id, &[addr], &[]);
        }
    }
    kept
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
    // The audio sender prefers Opus (now natively encoded by sex-rtc), listed first.
    assert_eq!(st["state"]["t"][0]["codecs"][0]["mimeType"], "audio/opus");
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
                sex_rtc::Codec::Opus => {
                    audio += 1;
                    assert_eq!(key, format!("rtc:{b}:0"));
                    assert_eq!(f.data[0], 0xF8);
                    assert!(matches!(f.data.len(), 2 | 96), "unexpected Opus frame len {}", f.data.len());
                }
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

/// Lip sync: the receiver turns each packet's RTP timestamp into the sender's capture
/// time from the Sender Reports, and sound and pictures captured together land together.
/// (Before, picture timestamps were XORed with the SSRC and the reports used another
/// line, so a receiver like Chrome or Meet could not line them up.)
#[test]
fn sender_reports_let_the_receiver_line_up_sound_and_pictures() {
    let mut r = Rtc::new([9; 32]);
    let a = call(&mut r, &["new", "", "all"])["id"].as_u64().unwrap() as u32;
    let b = call(&mut r, &["new", "", "all"])["id"].as_u64().unwrap() as u32;
    let (sa, sb) = (a.to_string(), b.to_string());
    call(&mut r, &["addtrack", &sa, "audio", "sendrecv", "mic", "s1", "tmic", ""]);
    call(&mut r, &["addtrack", &sa, "video", "sendrecv", "camera", "s1", "tcam", ""]);
    let offer = call(&mut r, &["offer", &sa])["sdp"].as_str().unwrap().to_string();
    call(&mut r, &["local", &sa, "offer", ""]);
    call(&mut r, &["remote", &sb, "offer", &offer]);
    let answer = call(&mut r, &["answer", &sb])["sdp"].as_str().unwrap().to_string();
    call(&mut r, &["local", &sb, "answer", &answer]);
    call(&mut r, &["remote", &sa, "answer", &answer]);
    let socks = [(a, "10.0.2.15:41001".parse().unwrap()), (b, "10.0.2.15:41002".parse().unwrap())];
    run(&mut r, &socks, 1500);
    assert_eq!(r.peer(a).unwrap().connection, "connected");
    let (w, h) = (160, 120);
    let (vkey, akey) = (format!("rtc:{b}:1"), format!("rtc:{b}:0"));
    let mut video_lag = Vec::new();
    let mut audio_lag = Vec::new();
    // 4 s of a real-time call: 20 ms of sound every 20 ms, pictures as the encoder takes them.
    for t in 0..200u32 {
        let mut px = vec![0xff10_2030u32; w * h];
        px[(t as usize * 7) % (w * h)] = 0xffff_ffff;
        r.send_picture("camera", &px, w, h);
        r.send_sound("mic", &[[500i16, 500]; 960]);
        run(&mut r, &socks, 20);
        while let Some((_, key, f)) = r.poll_frame() {
            let Some((vclock, audio)) = r.sync_clocks(&vkey) else { panic!("no sync info for {vkey}") };
            let (ak, aclock) = audio.expect("the camera's stream has a sound track");
            assert_eq!(ak, akey, "pairs by remote stream id");
            let (Some(vc), Some(ac)) = (vclock, aclock) else { continue };
            let lag = |ms: i64| r.now as i64 - ms;
            if key == vkey { video_lag.push(lag(vc.sender_ms(f.timestamp))); }
            if key == akey { audio_lag.push(lag(ac.sender_ms(f.timestamp))); }
        }
    }
    assert!(video_lag.len() > 20 && audio_lag.len() > 60, "measured {} pictures, {} sound packets", video_lag.len(), audio_lag.len());
    // Every packet maps to a capture time in the recent past (packets go out once per step).
    for (what, v) in [("video", &video_lag), ("audio", &audio_lag)] {
        let (lo, hi) = (*v.iter().min().unwrap(), *v.iter().max().unwrap());
        assert!(lo >= -2 && hi <= 45, "{what} lag {lo}..{hi} ms");
    }
    let med = |v: &mut Vec<i64>| { v.sort(); v[v.len() / 2] };
    let skew = med(&mut video_lag) - med(&mut audio_lag);
    assert!(skew.abs() <= 25, "sound and pictures captured together map {skew} ms apart");
}

#[test]
fn loopback_datachannel_sctp_over_dtls() {
    let mut r = Rtc::new([9u8; 32]);
    let a = call(&mut r, &["new", "", "all"])["id"].as_u64().unwrap() as u32;
    let b = call(&mut r, &["new", "", "all"])["id"].as_u64().unwrap() as u32;
    let (sa, sb) = (a.to_string(), b.to_string());

    let dc = call(&mut r, &["createdc", &sa, "meet-chat", "1", "", "", "json", "0", ""])["dc"].as_u64().unwrap();
    let offer = call(&mut r, &["offer", &sa, "0"])["sdp"].as_str().unwrap().to_string();
    assert!(offer.contains("m=application 9 UDP/DTLS/SCTP webrtc-datachannel"), "{offer}");
    call(&mut r, &["local", &sa, "offer", ""]);
    call(&mut r, &["remote", &sb, "offer", &offer]);
    let answer = call(&mut r, &["answer", &sb])["sdp"].as_str().unwrap().to_string();
    assert!(answer.contains("m=application 9 UDP/DTLS/SCTP webrtc-datachannel"), "{answer}");
    call(&mut r, &["local", &sb, "answer", &answer]);
    call(&mut r, &["remote", &sa, "answer", &answer]);

    let socks = [(a, "10.0.2.15:40101".parse().unwrap()), (b, "10.0.2.15:40102".parse().unwrap())];
    let evs = run(&mut r, &socks, 1500);
    assert!(evs.iter().any(|(_, e)| e.starts_with(&format!("rtc\t{a}\tdc-open\t{dc}\t"))), "missing dc-open: {evs:?}");
    let dc_new = evs.iter().find(|(_, e)| e.starts_with(&format!("rtc\t{b}\tdc-new\t"))).expect("missing dc-new");
    let b_dc: u64 = dc_new.1.split('\t').nth(3).unwrap().parse().unwrap();

    call(&mut r, &["dcsend", &sa, &dc.to_string(), "str", "hello from meet"]);
    call(&mut r, &["dcsend", &sb, &b_dc.to_string(), "bin", "deadbeef"]);
    let msg_evs = run(&mut r, &socks, 200);
    assert!(msg_evs.iter().any(|(_, e)| e == &format!("rtc\t{b}\tdc-msg\t{b_dc}\t0\t68656c6c6f2066726f6d206d656574")), "{msg_evs:?}");
    assert!(msg_evs.iter().any(|(_, e)| e == &format!("rtc\t{a}\tdc-msg\t{dc}\t1\tdeadbeef")), "{msg_evs:?}");
}

fn ogg_crc(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04c11db7 } else { crc << 1 };
        }
    }
    crc
}

fn ogg_page(header_type: u8, granule: u64, serial: u32, seq: u32, packets: &[&[u8]]) -> Vec<u8> {
    let mut lacing = Vec::new();
    let mut body = Vec::new();
    for p in packets {
        let mut rem = p.len();
        while rem >= 255 {
            lacing.push(255u8);
            rem -= 255;
        }
        lacing.push(rem as u8);
        body.extend_from_slice(p);
    }
    let mut page = Vec::new();
    page.extend_from_slice(b"OggS");
    page.push(0);
    page.push(header_type);
    page.extend_from_slice(&granule.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&0u32.to_le_bytes());
    page.push(lacing.len() as u8);
    page.extend_from_slice(&lacing);
    page.extend_from_slice(&body);
    let crc = ogg_crc(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    page
}

fn wrap_ogg_opus(packets: &[Vec<u8>]) -> Vec<u8> {
    let mut head = Vec::new();
    head.extend_from_slice(b"OpusHead");
    head.push(1); // version
    head.push(1); // mono
    head.extend_from_slice(&312u16.to_le_bytes()); // pre-skip
    head.extend_from_slice(&48000u32.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes());
    head.push(0);

    let mut tags = Vec::new();
    tags.extend_from_slice(b"OpusTags");
    tags.extend_from_slice(&5u32.to_le_bytes());
    tags.extend_from_slice(b"sexos");
    tags.extend_from_slice(&0u32.to_le_bytes());

    let mut out = Vec::new();
    out.extend_from_slice(&ogg_page(2, 0, 1, 0, &[&head]));
    out.extend_from_slice(&ogg_page(0, 0, 1, 1, &[&tags]));
    for (i, p) in packets.iter().enumerate() {
        let granule = ((i + 1) as u64) * 960;
        let flags = if i + 1 == packets.len() { 4 } else { 0 };
        out.extend_from_slice(&ogg_page(flags, granule, 1, (i + 2) as u32, &[p.as_slice()]));
    }
    out
}

#[test]
fn opus_encoder_decodes_via_libopus_and_recovers_440hz_tone() {
    if std::process::Command::new("ffmpeg").arg("-version").output().is_err() {
        assert!(std::env::var_os("SEX_RTC_REQUIRE_FFMPEG").is_none(), "ffmpeg missing");
        eprintln!("ffmpeg not installed: skipped");
        return;
    }

    let mut enc = sex_rtc::opus::Encoder::new();
    let mut packets = Vec::new();
    for f in 0..25 {
        let mut frame = [0i16; sex_rtc::opus::FRAME_SAMPLES];
        for (i, s) in frame.iter_mut().enumerate() {
            let t = ((f * sex_rtc::opus::FRAME_SAMPLES + i) as f64) / 48000.0;
            *s = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 16000.0) as i16;
        }
        let pkt = enc.encode_20ms(&frame);
        assert_eq!(pkt[0], 0xF8);
        packets.push(pkt);
    }

    let dir = std::env::temp_dir().join(format!("sex-rtc-opus-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ogg_path = dir.join("tone.ogg");
    std::fs::write(&ogg_path, wrap_ogg_opus(&packets)).unwrap();

    for decoder in ["libopus", "opus"] {
        let out_pcm = dir.join(format!("out_{decoder}.s16"));
        let out = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-c:a", decoder, "-i"])
            .arg(&ogg_path)
            .args(["-f", "s16le", "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "1"])
            .arg(&out_pcm)
            .output()
            .unwrap();
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if decoder == "libopus" && stderr.contains("Unknown decoder") {
                continue;
            }
            panic!("{decoder} failed: {stderr}");
        }
        assert!(out.stderr.is_empty(), "{decoder} stderr: {}", String::from_utf8_lossy(&out.stderr));
        let raw = std::fs::read(&out_pcm).unwrap();
        let samples: Vec<i16> = raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        assert!(samples.len() >= 19_200, "too few decoded samples: {}", samples.len());

        // Skip initial pre-skip/transient frames and verify RMS + 440 Hz spectral dominance.
        let tail = &samples[4800..];
        let rms = (tail.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / tail.len() as f64).sqrt();
        assert!(rms > 2000.0, "{decoder} decoded RMS too low ({rms}): likely corrupted CELT energy/PVQ");

        let dft_mag = |freq_hz: f64| -> f64 {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (i, &s) in tail.iter().enumerate() {
                let ph = 2.0 * std::f64::consts::PI * freq_hz * (i as f64) / 48000.0;
                re += (s as f64) * ph.cos();
                im -= (s as f64) * ph.sin();
            }
            (re * re + im * im).sqrt() / (tail.len() as f64)
        };
        let mag_440 = dft_mag(440.0);
        let mag_1000 = dft_mag(1000.0);
        let mag_2500 = dft_mag(2500.0);
        assert!(
            mag_440 > mag_1000 * 4.0 && mag_440 > mag_2500 * 4.0,
            "{decoder} did not recover 440 Hz peak: mag_440={mag_440:.1} mag_1000={mag_1000:.1} mag_2500={mag_2500:.1}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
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
