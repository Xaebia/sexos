// SPDX-License-Identifier: GPL-3.0-only
//! Wire-exact parity, security regression, and release benchmarks for `sex-dtls`.

use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use sex_dtls::{alert, prf, Certificate, Config, Dtls, Error, Event, Fingerprint, Role, SrtpProfile};
use std::hint::black_box;
use std::time::Instant;

fn cert(seed: u8) -> Certificate {
    Certificate::generate(&mut ChaCha20Rng::from_seed([seed; 32]))
}

fn connect_pair(mtu: usize, cookie: bool, reverse: bool, profiles: Vec<SrtpProfile>) -> (Dtls, Dtls) {
    let (cc, sc) = (cert(1), cert(2));
    let mut ccfg = Config::new(Role::Client, cc.clone(), sc.fingerprint());
    let mut scfg = Config::new(Role::Server, sc, cc.fingerprint());
    ccfg.mtu = mtu;
    scfg.mtu = mtu;
    scfg.hello_verify = cookie;
    ccfg.srtp_profiles = profiles.clone();
    scfg.srtp_profiles = profiles;
    let mut c = Dtls::new(ccfg, [3; 32]);
    let mut s = Dtls::new(scfg, [4; 32]);
    let mut now = 0u64;
    c.start(now);
    for _ in 0..64 {
        let mut moved = false;
        let mut cq: Vec<Vec<u8>> = std::iter::from_fn(|| c.poll_transmit()).collect();
        if reverse {
            cq.reverse();
        }
        for d in cq {
            moved = true;
            s.handle_datagram(now, &d).unwrap();
        }
        let mut sq: Vec<Vec<u8>> = std::iter::from_fn(|| s.poll_transmit()).collect();
        if reverse {
            sq.reverse();
        }
        for d in sq {
            moved = true;
            c.handle_datagram(now, &d).unwrap();
        }
        if c.is_connected() && s.is_connected() {
            break;
        }
        if !moved {
            now = [c.poll_timeout(), s.poll_timeout()].into_iter().flatten().min().unwrap_or(now + 1);
            c.handle_timeout(now).unwrap();
            s.handle_timeout(now).unwrap();
        }
    }
    assert!(c.is_connected() && s.is_connected());
    assert_eq!(c.poll_event(), Some(Event::Connected));
    assert_eq!(s.poll_event(), Some(Event::Connected));
    (c, s)
}

#[test]
fn zero_alloc_send_into_and_handle_datagram_with_wire_parity() {
    let (mut c, mut s) = connect_pair(1200, true, false, vec![SrtpProfile::AeadAes128Gcm]);
    let mut wire = Vec::with_capacity(2048);

    // 1. send_into -> handle_datagram_with across multiple payload sizes (0..=4096)
    for &len in &[0usize, 1, 16, 128, 1200, 4096] {
        let msg: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(29) & 0xff) as u8).collect();
        c.send_into(&msg, &mut wire).unwrap();
        assert_eq!(wire[0], 23); // CT_APP
        let mut got = None;
        s.handle_datagram_with(10, &wire, |plain| {
            got = Some(plain.to_vec());
        })
        .unwrap();
        assert_eq!(got.as_deref(), Some(msg.as_slice()));
        // Replay rejected: callback must NOT fire.
        let mut replayed = false;
        s.handle_datagram_with(10, &wire, |_| {
            replayed = true;
        })
        .unwrap();
        assert!(!replayed);
    }

    // 2. Interop: standard `send` -> `handle_datagram_with`, and `send_into` -> standard `handle_datagram`.
    s.send(b"from standard send").unwrap();
    let d = s.poll_transmit().unwrap();
    let mut received = Vec::new();
    c.handle_datagram_with(20, &d, |p| received.extend_from_slice(p)).unwrap();
    assert_eq!(received, b"from standard send");

    c.send_into(b"from zero-alloc send_into", &mut wire).unwrap();
    s.handle_datagram(20, &wire).unwrap();
    assert_eq!(s.poll_event(), Some(Event::Data(b"from zero-alloc send_into".to_vec())));
}

#[test]
fn handle_datagram_with_security_invariants() {
    let (mut c, mut s) = connect_pair(1200, false, false, vec![SrtpProfile::AeadAes128Gcm]);
    let mut wire = Vec::new();
    c.send_into(b"legit", &mut wire).unwrap();

    // 1. Tampered ciphertext/tag must not invoke callback and must not poison replay window.
    let mut bad = wire.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0xff;
    let mut called = false;
    s.handle_datagram_with(1, &bad, |_| called = true).unwrap();
    assert!(!called);

    // 2. Unauthenticated epoch-0 app data & close_notify must be ignored while connected.
    let mut spoof_app = vec![23, 0xfe, 0xfd, 0, 0, 0, 0, 0, 0, 0, 1, 0, 5];
    spoof_app.extend_from_slice(b"spoof");
    s.handle_datagram_with(1, &spoof_app, |_| called = true).unwrap();
    assert!(!called);

    let mut spoof_close = vec![21, 0xfe, 0xfd, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2];
    spoof_close.extend_from_slice(&[1, alert::CLOSE_NOTIFY]);
    s.handle_datagram_with(1, &spoof_close, |_| called = true).unwrap();
    assert!(s.is_connected() && !s.is_closed());

    // 3. Original valid record still decrypts cleanly.
    let mut got = Vec::new();
    s.handle_datagram_with(2, &wire, |p| got.extend_from_slice(p)).unwrap();
    assert_eq!(got, b"legit");

    // 4. Oversized payload rejected with Error::TooLarge without touching out buffer.
    wire.clear();
    assert_eq!(c.send_into(&vec![0u8; 16385], &mut wire), Err(Error::TooLarge));
    assert!(wire.is_empty());
}

#[test]
fn fragmented_reversed_handshake_and_prf_lengths_exact_parity() {
    // Same deterministic seeds across MTU 1200 and fragmented reversed MTU 256 must export identical keys!
    let (c1, s1) = connect_pair(1200, false, false, vec![SrtpProfile::Aes128CmHmacSha1_80]);
    let (c2, s2) = connect_pair(256, false, true, vec![SrtpProfile::Aes128CmHmacSha1_80]);
    assert_eq!(c1.srtp_keys(), s1.srtp_keys().map(|mut k| {
        core::mem::swap(&mut k.local_key, &mut k.remote_key);
        core::mem::swap(&mut k.local_salt, &mut k.remote_salt);
        k
    }));
    assert_eq!(c1.srtp_keys(), c2.srtp_keys());
    assert_eq!(s1.srtp_keys(), s2.srtp_keys());

    // PRF prefix consistency across block boundaries (0, 1, 12, 31, 32, 33, 48, 64, 100).
    let mut full = [0u8; 100];
    prf(b"master secret key", b"test label", b"client+server random seed", &mut full);
    for &len in &[0usize, 1, 12, 31, 32, 33, 40, 48, 60, 64, 100] {
        let mut sub = vec![0u8; len];
        prf(b"master secret key", b"test label", b"client+server random seed", &mut sub);
        assert_eq!(sub.as_slice(), &full[..len], "PRF prefix mismatch at len={len}");
    }
}

#[test]
fn fingerprint_sdp_exhaustive_parity() {
    let fp = Fingerprint(core::array::from_fn(|i| (i * 8 + (i & 7)) as u8));
    let sdp = fp.to_sdp();
    assert_eq!(sdp.len(), 8 + 95);
    assert_eq!(Fingerprint::parse_sdp(&sdp), Some(fp));
    assert_eq!(Fingerprint::parse_sdp(&sdp.to_lowercase()), Some(fp));
    assert_eq!(Fingerprint::parse_sdp(&sdp[8..]), Some(fp));

    // Reject malformed SDP strings cleanly.
    assert_eq!(Fingerprint::parse_sdp(""), None);
    assert_eq!(Fingerprint::parse_sdp("sha-256 AA:BB"), None);
    assert_eq!(Fingerprint::parse_sdp(&format!("{sdp}:00")), None);
    let bad_sep = sdp.replacen(':', "-", 1);
    assert_eq!(Fingerprint::parse_sdp(&bad_sep), None);
    let bad_hex = format!("sha-256 ZZ{}", &sdp[10..]);
    assert_eq!(Fingerprint::parse_sdp(&bad_hex), None);
}

fn median_ns(iters: usize, mut f: impl FnMut(usize)) -> f64 {
    for i in 0..50 {
        f(i);
    }
    let mut s = Vec::with_capacity(7);
    for _ in 0..7 {
        let t0 = Instant::now();
        for i in 0..iters {
            f(i);
        }
        s.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    s.sort_by(|a, b| a.total_cmp(b));
    s[3]
}

#[test]
#[ignore]
fn bench_dtls_perf_parity() {
    let (mut c, mut s) = connect_pair(1200, false, false, vec![SrtpProfile::AeadAes128Gcm]);
    let payload = vec![0xab; 1200];

    let ns_app_rt = median_ns(2_000, |_| {
        c.send(black_box(&payload)).unwrap();
        let d = c.poll_transmit().unwrap();
        s.handle_datagram(10, black_box(&d)).unwrap();
        let ev = s.poll_event().unwrap();
        black_box(ev);
    });
    let mut wire = Vec::with_capacity(1400);
    let ns_app_zero = median_ns(2_000, |_| {
        c.send_into(black_box(&payload), &mut wire).unwrap();
        let mut got = 0usize;
        s.handle_datagram_with(10, black_box(&wire), |p| got = p.len()).unwrap();
        black_box(got);
    });
    println!("DTLS_APP_1200B_ROUNDTRIP: {ns_app_rt:.1} ns/pkt (zero-alloc send_into+with: {ns_app_zero:.1} ns/pkt)");

    let mut out12 = [0u8; 12];
    let mut out48 = [0u8; 48];
    let ns_prf12 = median_ns(10_000, |_| {
        prf(black_box(&[0x11; 48]), b"client finished", black_box(&[0x22; 32]), &mut out12);
        black_box(&out12);
    });
    let ns_prf48 = median_ns(10_000, |_| {
        prf(black_box(&[0x11; 32]), b"extended master secret", black_box(&[0x22; 32]), &mut out48);
        black_box(&out48);
    });
    println!("DTLS_PRF_12B: {ns_prf12:.1} ns/call");
    println!("DTLS_PRF_48B: {ns_prf48:.1} ns/call");

    let fp = cert(7).fingerprint();
    let sdp = fp.to_sdp();
    let ns_fp_fmt = median_ns(50_000, |_| {
        black_box(fp.to_sdp());
    });
    let ns_fp_parse = median_ns(50_000, |_| {
        black_box(Fingerprint::parse_sdp(black_box(&sdp)).unwrap());
    });
    println!("DTLS_FP_TO_SDP: {ns_fp_fmt:.1} ns/call");
    println!("DTLS_FP_PARSE_SDP: {ns_fp_parse:.1} ns/call");
}
