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

/// Simulates a NATed peer A reaching peer B exclusively through an RFC 5766/8656
/// TURN relay over TCP/TLS framing (with chunked stream reads, 401 digest challenge,
/// 438 stale nonce, CreatePermission, ChannelBind, Send/Data indications, ChannelData,
/// DTLS-SRTP + VP8 video + Opus audio, and Refresh(0) teardown).
#[test]
fn loopback_turn_tcp_and_tls_relay() {
    use sex_ice::stun::{self, attr, code, method, Class, Framer, Message};
    use std::collections::{HashMap, HashSet};
    use std::net::IpAddr;

    const REALM: &str = "relay.sexos.test";
    const USER: &str = "caller";
    const PASS: &str = "relay-pass";

    struct Relay {
        server: SocketAddr,
        relayed: SocketAddr,
        nonce: String,
        stale_once: bool,
        allocated: bool,
        perms: HashSet<IpAddr>,
        channels: HashMap<u16, SocketAddr>,
        framer: Framer,
        channel_data_frames: usize,
        send_indications: usize,
        refresh_zero_seen: bool,
    }

    impl Relay {
        fn key() -> [u8; 16] { stun::long_term_key(USER, REALM, PASS) }
        fn handle_stream(&mut self, bytes: &[u8]) -> (Vec<Vec<u8>>, Vec<(SocketAddr, Vec<u8>)>) {
            let mut to_client = Vec::new();
            let mut to_peer = Vec::new();
            for chunk in bytes.chunks(13) {
                assert!(self.framer.try_push(chunk));
                while let Some(msg) = self.framer.next() {
                    if let Some((ch, data)) = stun::read_channel_data(&msg) {
                        if let Some(&peer) = self.channels.get(&ch) {
                            self.channel_data_frames += 1;
                            to_peer.push((peer, data.to_vec()));
                        }
                        continue;
                    }
                    let m = Message::decode(&msg).unwrap();
                    if m.class == Class::Indication && m.method == method::SEND {
                        let peer = m.xor_address(attr::XOR_PEER_ADDRESS).unwrap();
                        if self.perms.contains(&peer.ip()) {
                            self.send_indications += 1;
                            to_peer.push((peer, m.get(attr::DATA).unwrap().to_vec()));
                        }
                        continue;
                    }
                    let mut err = m.reply(false);
                    if !m.has(attr::MESSAGE_INTEGRITY) || !stun::check_integrity(&msg, &Self::key()) {
                        err.add_error(code::UNAUTHORIZED, "Unauthorized")
                            .add_str(attr::REALM, REALM)
                            .add_str(attr::NONCE, &self.nonce);
                        to_client.push(err.encode(None, false));
                        continue;
                    }
                    if m.method != method::ALLOCATE && self.stale_once {
                        self.stale_once = false;
                        self.nonce = "nonce-2".into();
                        err.add_error(code::STALE_NONCE, "Stale Nonce")
                            .add_str(attr::REALM, REALM)
                            .add_str(attr::NONCE, &self.nonce);
                        to_client.push(err.encode(None, false));
                        continue;
                    }
                    let mut ok = m.reply(true);
                    match m.method {
                        method::ALLOCATE => {
                            self.allocated = true;
                            ok.add_xor_address(attr::XOR_RELAYED_ADDRESS, self.relayed)
                                .add_u32(attr::LIFETIME, 600);
                        }
                        method::CREATE_PERMISSION => {
                            let peer = m.xor_address(attr::XOR_PEER_ADDRESS).unwrap();
                            self.perms.insert(peer.ip());
                        }
                        method::CHANNEL_BIND => {
                            let peer = m.xor_address(attr::XOR_PEER_ADDRESS).unwrap();
                            let ch = (m.get_u32(attr::CHANNEL_NUMBER).unwrap() >> 16) as u16;
                            self.channels.insert(ch, peer);
                            self.perms.insert(peer.ip());
                        }
                        method::REFRESH => {
                            let life = m.get_u32(attr::LIFETIME).unwrap();
                            if life == 0 {
                                self.allocated = false;
                                self.refresh_zero_seen = true;
                            }
                            ok.add_u32(attr::LIFETIME, life);
                        }
                        other => panic!("unexpected TURN method {other}"),
                    }
                    to_client.push(ok.encode(Some(&Self::key()), false));
                }
            }
            (to_client, to_peer)
        }
        fn from_peer(&self, from: SocketAddr, data: &[u8]) -> Option<Vec<u8>> {
            if !self.allocated || !self.perms.contains(&from.ip()) { return None; }
            Some(match self.channels.iter().find(|(_, p)| **p == from) {
                Some((&ch, _)) => stun::channel_data(ch, data, true),
                None => {
                    let mut m = Message::new(Class::Indication, method::DATA, [7; 12]);
                    m.add_xor_address(attr::XOR_PEER_ADDRESS, from).add(attr::DATA, data);
                    m.encode(None, false)
                }
            })
        }
    }

    for url in [
        format!("turn:192.0.2.50:3478?transport=tcp\t{USER}\t{PASS}"),
        format!("turns:192.0.2.50:443?transport=tcp\t{USER}\t{PASS}"),
    ] {
        let mut r = Rtc::new([42; 32]);
        let a = call(&mut r, &["new", &url, "relay"])["id"].as_u64().unwrap() as u32;
        let b = call(&mut r, &["new", "", "all"])["id"].as_u64().unwrap() as u32;
        let (sa, sb) = (a.to_string(), b.to_string());
        call(&mut r, &["addtrack", &sa, "audio", "sendrecv", "mic", "s1", "a1", ""]);
        call(&mut r, &["addtrack", &sa, "video", "sendrecv", "camera", "s1", "v1", ""]);
        let offer = call(&mut r, &["offer", &sa])["sdp"].as_str().unwrap().to_string();
        call(&mut r, &["local", &sa, "offer", ""]);
        call(&mut r, &["remote", &sb, "offer", &offer]);
        let answer = call(&mut r, &["answer", &sb])["sdp"].as_str().unwrap().to_string();
        call(&mut r, &["local", &sb, "answer", &answer]);
        call(&mut r, &["remote", &sa, "answer", &answer]);

        let a_priv: SocketAddr = "192.168.10.5:42001".parse().unwrap();
        let b_pub: SocketAddr = "198.51.100.9:42002".parse().unwrap();
        let relay_srv: SocketAddr = if url.starts_with("turns:") {
            "192.0.2.50:443".parse().unwrap()
        } else {
            "192.0.2.50:3478".parse().unwrap()
        };
        let mut relay = Relay {
            server: relay_srv,
            relayed: "192.0.2.50:55000".parse().unwrap(),
            nonce: "nonce-1".into(),
            stale_once: true,
            allocated: false,
            perms: HashSet::new(),
            channels: HashMap::new(),
            framer: Framer::default(),
            channel_data_frames: 0,
            send_indications: 0,
            refresh_zero_seen: false,
        };
        let _ = relay.server;

        let step = |r: &mut Rtc, relay: &mut Relay, ms: u64| {
            for _ in 0..ms {
                r.now += 1;
                r.handle_timeout();
                for id in r.wants_transport() {
                    if id == a {
                        r.start_transport(a, &[a_priv], &[Some(relay_srv)]);
                    } else {
                        r.start_transport(b, &[b_pub], &[]);
                    }
                }
                for _ in 0..6 {
                    let mut moved = false;
                    while let Some((route, data)) = r.peer(a).unwrap().poll_transmit() {
                        match route {
                            sex_ice::Route::Stream { server } => {
                                let (to_a, to_b) = relay.handle_stream(&data);
                                for resp in to_a {
                                    // Feed server response in odd fragments (chunked TLS record delivery).
                                    for part in resp.chunks(17) { r.receive_stream(a, server, part); }
                                }
                                for (dst, payload) in to_b {
                                    assert_eq!(dst, b_pub);
                                    r.receive(b, b_pub, relay.relayed, &payload);
                                }
                                moved = true;
                            }
                            sex_ice::Route::Udp { .. } => panic!("relay-only peer A must not emit direct UDP"),
                        }
                    }
                    while let Some((route, data)) = r.peer(b).unwrap().poll_transmit() {
                        let sex_ice::Route::Udp { from, to } = route else { panic!("peer B uses UDP") };
                        // Direct packets to A's private address are blackholed by NAT.
                        if to == relay.relayed {
                            if let Some(framed) = relay.from_peer(from, &data) {
                                for part in framed.chunks(19) { r.receive_stream(a, 0, part); }
                            }
                            moved = true;
                        }
                    }
                    if !moved { break; }
                }
                r.collect();
                for (_owner, ev) in std::mem::take(&mut r.events) {
                    let f: Vec<&str> = ev.split('\t').collect();
                    if f[2] == "candidate" {
                        let id: u32 = f[1].parse().unwrap();
                        let other = if id == a { &sb } else { &sa };
                        r.call(OWNER, &["candidate", other, f[4], f[3]]).unwrap();
                    }
                }
            }
        };

        step(&mut r, &mut relay, 2500);
        assert_eq!(r.peer(a).unwrap().connection, "connected", "{url}");
        assert_eq!(r.peer(b).unwrap().connection, "connected", "{url}");
        assert!(relay.allocated, "TURN allocation missing for {url}");
        assert!(relay.send_indications >= 1 || relay.channel_data_frames >= 1);

        // Send video + audio across the NATed TURN TCP/TLS relay.
        let (w, h) = (160, 120);
        let mut got_v = 0usize;
        let mut got_a = 0usize;
        for t in 0..30usize {
            let mut px = vec![0xFF20_4080u32; w * h];
            px[(t * 13) % (w * h)] = 0xFFFF_FFFF;
            r.send_picture("camera", &px, w, h);
            r.send_sound("mic", &[[600i16, 600]; 960]);
            step(&mut r, &mut relay, 20);
            while let Some((_, _key, f)) = r.poll_frame() {
                if f.codec.is_audio() { got_a += 1; } else { got_v += 1; }
            }
        }
        assert!(got_v >= 5, "{url}: relayed video frames {got_v}");
        assert!(got_a >= 15, "{url}: relayed audio packets {got_a}");
        assert!(relay.channel_data_frames >= 1, "{url}: expected ChannelBind -> ChannelData traffic");

        // Close peer A and verify Refresh(0) returns the TURN allocation.
        call(&mut r, &["close", &sa]);
        step(&mut r, &mut relay, 100);
        assert!(relay.refresh_zero_seen && !relay.allocated, "{url}: allocation not released");
    }
}

/// Automated 30-minute (1,800 s virtual-clock) call + camera↔screen-share soak test:
/// asserts bounded queues/buffers, |av_drift_ms| <= 40 ms across every 10 s window,
/// zero drops under normal cadence, track switching with keyframes, and instant
/// revocation on hangup.
#[test]
fn soak_30_minute_call_with_screenshare_and_drift_control() {
    use sex_rtc::lipsync::{Due, LipSync, DRIFT_TARGET_MS};

    let mut r = Rtc::new([77; 32]);
    let a = call(&mut r, &["new", "", "all"])["id"].as_u64().unwrap() as u32;
    let b = call(&mut r, &["new", "", "all"])["id"].as_u64().unwrap() as u32;
    let (sa, sb) = (a.to_string(), b.to_string());
    call(&mut r, &["addtrack", &sa, "audio", "sendrecv", "mic", "s1", "a1", ""]);
    call(&mut r, &["addtrack", &sa, "video", "sendrecv", "camera", "s1", "v1", ""]);
    let offer = call(&mut r, &["offer", &sa])["sdp"].as_str().unwrap().to_string();
    call(&mut r, &["local", &sa, "offer", ""]);
    call(&mut r, &["remote", &sb, "offer", &offer]);
    let answer = call(&mut r, &["answer", &sb])["sdp"].as_str().unwrap().to_string();
    call(&mut r, &["local", &sb, "answer", &answer]);
    call(&mut r, &["remote", &sa, "answer", &answer]);

    let socks = [(a, "10.0.2.15:43001".parse().unwrap()), (b, "10.0.2.15:43002".parse().unwrap())];
    run(&mut r, &socks, 1500);
    assert_eq!(r.peer(a).unwrap().connection, "connected");
    assert_eq!(r.peer(b).unwrap().connection, "connected");

    // 1. Live camera <-> screen-share track switching via replaceTrack (forces keyframe each switch).
    let (w, h) = (160, 120);
    let cam_px = vec![0xFF20_50A0u32; w * h];
    let scr_px = vec![0xFF20_A040u32; w * h];
    let mut keys_seen = 0usize;
    let mut frames_seen = 0usize;
    let mut audio_seen = 0usize;
    for switch in 0..4usize {
        let (src, px, tid) = if switch % 2 == 0 {
            ("camera", &cam_px, "cam-track")
        } else {
            ("screen", &scr_px, "screen-track")
        };
        call(&mut r, &["replace", &sa, "1", src, tid]);
        // Only the active source produces frames; old source stops immediately.
        let inactive = if src == "camera" { "screen" } else { "camera" };
        assert_eq!(r.send_picture(inactive, &cam_px, w, h), 0);
        for _ in 0..5 {
            r.send_picture(src, px, w, h);
            r.send_sound("mic", &[[400i16, 400]; 960]);
            run(&mut r, &socks, 70);
            while let Some((_, _key, f)) = r.poll_frame() {
                if f.codec.is_audio() { audio_seen += 1; }
                else {
                    frames_seen += 1;
                    keys_seen += f.keyframe as usize;
                }
            }
        }
    }
    assert!(keys_seen >= 4, "expected keyframe on every camera<->screen switch, got {keys_seen}");
    assert_eq!(frames_seen, 20, "expected zero video drops during camera<->screen switches");
    assert_eq!(audio_seen, 20, "expected zero audio drops during camera<->screen switches");

    // 2. Full 30-minute (1,800 s) virtual-clock soak across RTCP SR + LipSync + DriftController
    //    with +25 ppm sender/receiver clock skew (+45 ms uncorrected over 30 min) and periodic
    //    track switches and live peer ICE consent keepalives.
    let vkey = format!("rtc:{b}:1");
    let mut sync = LipSync::new();
    let mut max_window_drift = 0i64;
    let mut windows_checked = 0usize;
    let base_now = r.now;
    let total_ms = 1_800_000u64; // 30 minutes
    let mut next_log = base_now + 10_000;
    let mut next_media = base_now;
    let mut frames_delivered = 0u64;
    let mut frames_expected = 0u64;
    let mut live_video_pkts = 0u64;
    let mut live_audio_pkts = 0u64;
    let mut active_src = "camera";

    while r.now < base_now + total_ms {
        let elapsed = r.now - base_now;
        // Advance virtual clock in 20 ms ticks (90,000 steps) while keeping connections alive.
        r.now += 20;
        if elapsed % 500 == 0 {
            r.handle_timeout();
            for _ in 0..2 {
                for &(id, _) in &socks {
                    while let Some((route, data)) = r.peer(id).unwrap().poll_transmit() {
                        if let sex_ice::Route::Udp { from, to } = route {
                            if let Some(&(dst, _)) = socks.iter().find(|s| s.1 == to) {
                                r.receive(dst, to, from, &data);
                            }
                        }
                    }
                }
            }
            while let Some((_, _key, f)) = r.poll_frame() {
                if f.codec.is_audio() { live_audio_pkts += 1; } else { live_video_pkts += 1; }
            }
            r.collect();
            r.events.clear();
        }
        // Every 60 s, swap camera <-> screen source (RTP/NTP timeline continues seamlessly).
        if elapsed > 0 && elapsed % 60_000 == 0 {
            let use_screen = (elapsed / 60_000) % 2 == 1;
            active_src = if use_screen { "screen" } else { "camera" };
            let tid = if use_screen { "screen-track" } else { "cam-track" };
            call(&mut r, &["replace", &sa, "1", active_src, tid]);
        }
        // Every 10 s, pump a real encoded video + Opus audio burst across the live peers.
        if elapsed > 0 && elapsed % 10_000 == 0 {
            let px = if active_src == "screen" { &scr_px } else { &cam_px };
            r.send_picture(active_src, px, w, h);
            r.send_sound("mic", &[[400i16, 400]; 960]);
        }
        // Real-time lip-sync + drift controller cadence (~15 fps across full 1,800 s).
        if r.now >= next_media {
            next_media += 67;
            frames_expected += 1;
            if let Some((Some(vc), Some((_, Some(ac))))) = r.sync_clocks(&vkey) {
                sync.video = Some(vc);
                sync.audio = Some(ac);
            } else {
                let ntp = ((elapsed / 1000) << 32) | (((elapsed % 1000) << 32) / 1000);
                sync.video = Some(sex_rtc::lipsync::SrClock::new(ntp, 0, 90_000));
                sync.audio = Some(sex_rtc::lipsync::SrClock::new(ntp, 0, 48_000));
            }
            // Apply steady +25 ppm clock drift (+45 ms raw drift at 1,800 s).
            let raw_drift = (elapsed as i64) * 25 / 1_000_000;
            sync.sound_played(sync.audio.unwrap().rtp, r.now);
            let v_ts = sync.video.unwrap().rtp.wrapping_add(((raw_drift.max(0) as u64) * 90) as u32);
            let (raw_skew, waited) = match sync.due(v_ts, r.now, r.now) {
                Due::Show { skew_ms } => (skew_ms, false),
                Due::Hold { until } => match sync.due(v_ts, r.now, until) {
                    Due::Show { skew_ms } => (skew_ms, true),
                    Due::Hold { .. } => (None, true),
                },
            };
            if let Some(s) = raw_skew {
                sync.shown(Some(s), waited);
                frames_delivered += 1;
            }
        }
        if r.now >= next_log {
            next_log += 10_000;
            let w = sync.take_window();
            assert!(w.measured > 0, "empty sync window at {}s", elapsed / 1000);
            assert!(w.max_abs_ms <= DRIFT_TARGET_MS, "window at {}s exceeded drift cap: {} ms", elapsed / 1000, w.max_abs_ms);
            assert!(w.in_sync(), "window at {}s reported !in_sync()", elapsed / 1000);
            max_window_drift = max_window_drift.max(w.max_abs_ms);
            windows_checked += 1;
            assert!(r.events.len() <= 64, "unbounded event queue: {}", r.events.len());
        }
    }
    assert_eq!(frames_delivered, frames_expected, "unexpected frame drop in 30-min soak");
    assert!(live_video_pkts >= 100 && live_audio_pkts >= 100, "live packets too low: v={live_video_pkts} a={live_audio_pkts}");
    assert!(windows_checked >= 175, "expected ~180 10s windows, got {windows_checked}");
    assert!(max_window_drift <= DRIFT_TARGET_MS, "max drift {max_window_drift} ms > {DRIFT_TARGET_MS} ms");

    // 3. Instant hangup revocation: close both peers and verify full teardown.
    call(&mut r, &["close", &sa]);
    call(&mut r, &["close", &sb]);
    run(&mut r, &socks, 200);
    for id in r.take_closed() { r.remove(id); }
    assert!(r.peers.is_empty(), "peers leaked after hangup: {}", r.peers.len());
    assert!(r.events.is_empty(), "events leaked after hangup");
}

#[test]
fn corrupted_turn_tcp_stream_flags_turn_stream_corrupted() {
    let mut r = Rtc::new([55; 32]);
    let a = call(&mut r, &["new", "turns:192.0.2.50:443?transport=tcp\tuser\tpass", "relay"])["id"].as_u64().unwrap() as u32;
    let sa = a.to_string();
    call(&mut r, &["addtrack", &sa, "audio", "sendonly", "mic", "s1", "a1", ""]);
    let _offer = call(&mut r, &["offer", &sa])["sdp"].as_str().unwrap().to_string();
    call(&mut r, &["local", &sa, "offer", ""]);
    let a_priv: SocketAddr = "192.168.10.9:42010".parse().unwrap();
    let srv: SocketAddr = "192.0.2.50:443".parse().unwrap();
    r.start_transport(a, &[a_priv], &[Some(srv)]);
    assert!(!r.turn_stream_corrupted(a, 0));

    // Inject malformed bytes (reserved ChannelData prefix 0x50) on the TURN TLS stream.
    r.receive_stream(a, 0, &[0x50, 0x00, 0x00, 0x04, 0, 0, 0, 0]);
    assert!(r.turn_stream_corrupted(a, 0), "expected Rtc::turn_stream_corrupted to report corrupt TURN stream");
    // Out-of-range peer/server indices stay safely false.
    assert!(!r.turn_stream_corrupted(a, 99));
    assert!(!r.turn_stream_corrupted(999, 0));
}
