// SPDX-License-Identifier: GPL-3.0-only
//! Security, bounds, DoS-cap, crypto-integrity, and fuzz regression tests for `sex-ice`.
use sex_ice::agent::{pair_priority, priority, MAX_OUT_QUEUE, MAX_PAIRS, MAX_REMOTE_CANDIDATES};
use sex_ice::rand::Rng;
use sex_ice::stun::{self, attr, code, method, Class, Error, Framer, Message, MAX_ATTRIBUTES, MAX_FRAMER_BUF};
use sex_ice::{turn, Agent, Candidate, Config, Kind};
use std::net::SocketAddr;

fn addr(s: &str) -> SocketAddr { s.parse().unwrap() }

#[test]
fn stun_strict_framing_fingerprint_integrity_and_overflow_checks() {
    let key = b"super-secret-ice-password";
    let mut m = Message::request(method::BINDING, [0x42; 12]);
    m.add_str(attr::USERNAME, "ours:theirs").add_u32(attr::PRIORITY, 12345);
    let wire = m.encode(Some(key), true);
    assert!(stun::is_stun(&wire));
    assert!(stun::check_integrity(&wire, key));
    assert_eq!(stun::check_fingerprint(&wire), Some(true));

    // Every single-bit flip in the signed portion or MAC must fail constant-time check_integrity.
    for byte_idx in 0..wire.len() - 8 {
        if byte_idx == 2 || byte_idx == 3 { continue; } // length header adjusted to MI offset
        let mut flipped = wire.clone();
        flipped[byte_idx] ^= 0x01;
        assert!(!stun::check_integrity(&flipped, key), "bit flip at {byte_idx} accepted");
    }

    // Trailing garbage bytes after STUN length must be rejected by decode, check_integrity, and check_fingerprint.
    let mut trailing = wire.clone();
    trailing.extend_from_slice(&[0, 0, 0, 0]);
    assert_eq!(Message::decode(&trailing), Err(Error::BadLength));
    assert!(!stun::check_integrity(&trailing, key));
    assert_eq!(stun::check_fingerprint(&trailing), None);

    // Non-4-byte-aligned header length rejected by is_stun and decode.
    let mut unaligned = wire.clone();
    unaligned[3] |= 1;
    assert!(!stun::is_stun(&unaligned));
    assert_eq!(Message::decode(&unaligned), Err(Error::BadLength));

    // FINGERPRINT followed by an extra attribute must be rejected (RFC 8489 14.7).
    let mut fp_not_last = wire.clone();
    fp_not_last.extend_from_slice(&[0x80, 0x22, 0x00, 0x00]); // trailing SOFTWARE
    let new_len = (fp_not_last.len() - stun::HEADER) as u16;
    fp_not_last[2..4].copy_from_slice(&new_len.to_be_bytes());
    assert_eq!(Message::decode(&fp_not_last), Err(Error::BadAttribute));
    assert_eq!(stun::check_fingerprint(&fp_not_last), Some(false));

    // Duplicate MESSAGE-INTEGRITY must be rejected.
    let mut dup_mi = Message::request(method::BINDING, [1; 12]).encode(Some(key), false);
    dup_mi.extend_from_slice(&attr::MESSAGE_INTEGRITY.to_be_bytes());
    dup_mi.extend_from_slice(&20u16.to_be_bytes());
    dup_mi.extend_from_slice(&[0u8; 20]);
    let dup_len = (dup_mi.len() - stun::HEADER) as u16;
    dup_mi[2..4].copy_from_slice(&dup_len.to_be_bytes());
    assert_eq!(Message::decode(&dup_mi), Err(Error::BadAttribute));

    // Too many attributes (> MAX_ATTRIBUTES) rejected.
    let mut attr_flood = Vec::new();
    attr_flood.extend_from_slice(&[0x00, 0x01]);
    let flood_body = ((MAX_ATTRIBUTES + 1) * 4) as u16;
    attr_flood.extend_from_slice(&flood_body.to_be_bytes());
    attr_flood.extend_from_slice(&stun::MAGIC.to_be_bytes());
    attr_flood.extend_from_slice(&[9; 12]);
    for _ in 0..=MAX_ATTRIBUTES {
        attr_flood.extend_from_slice(&[0x80, 0x22, 0x00, 0x00]);
    }
    assert_eq!(Message::decode(&attr_flood), Err(Error::BadAttribute));

    // try_encode rejects oversized attribute or message body instead of silently wrapping u16.
    let mut big = Message::request(method::SEND, [2; 12]);
    big.add(attr::DATA, &vec![0u8; 65_540]);
    assert_eq!(big.try_encode(None, false), Err(Error::BadLength));

    // ChannelData checks channel range (0x4000..=0x4FFF per RFC 8656 12), length, and trailing garbage.
    assert!(stun::try_channel_data(0x4000, b"x", false).is_some());
    assert!(stun::try_channel_data(0x4FFF, b"x", false).is_some());
    assert!(stun::try_channel_data(0x3fff, b"x", false).is_none());
    assert!(stun::try_channel_data(0x5000, b"x", false).is_none());
    assert!(stun::try_channel_data(0x7FFF, b"x", false).is_none());
    assert!(stun::try_channel_data(0x8000, b"x", false).is_none());
    assert!(stun::try_channel_data(0x4000, &vec![0u8; 65_536], false).is_none());
    let mut cd = stun::channel_data(0x4000, b"hi", false);
    cd.extend_from_slice(&[0, 0, 0, 0]);
    assert!(stun::read_channel_data(&cd).is_none());

    // Exact lengths on u32/u64/address and valid RFC 8489 error code range.
    let mut bad_fields = Message::new(Class::Error, method::BINDING, [3; 12]);
    bad_fields.add(attr::PRIORITY, &[0, 0, 0, 1, 2]); // 5 bytes instead of 4
    bad_fields.add(attr::ICE_CONTROLLING, &[0; 9]); // 9 bytes instead of 8
    bad_fields.add(attr::ERROR_CODE, &[0, 0, 4, 255, b'x']); // number 255 > 99
    assert_eq!(bad_fields.get_u32(attr::PRIORITY), None);
    assert_eq!(bad_fields.get_u64(attr::ICE_CONTROLLING), None);
    assert_eq!(bad_fields.error_code(), None);

    // Framer rejects OOM bomb, unaligned/bad-magic STUN frames, and reserved 0x50..=0x7F channel prefixes.
    let mut framer = Framer::default();
    framer.push(&vec![0x00; MAX_FRAMER_BUF + 1]);
    assert!(framer.next().is_none());
    framer.push(&[0x00, 0x01, 0x00, 0x03, 0x21, 0x12, 0xa4, 0x42]); // len=3 not multiple of 4
    assert!(framer.next().is_none());
    framer.push(&[0x00, 0x01, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00]); // bad magic cookie
    assert!(framer.next().is_none());
    framer.push(&[0x50, 0x00, 0x00, 0x04, 1, 2, 3, 4]); // reserved channel 0x5000 > 0x4FFF
    assert!(framer.next().is_none());
}

#[test]
fn check_integrity_rejects_trailing_smuggling_and_agent_oversized_ufrag_no_panic() {
    let key = b"integrity-test-secret-key";
    let base = Message::request(method::BINDING, [0x11; 12]).encode(Some(key), false);
    assert!(stun::check_integrity(&base, key));

    // P1 #4a: Second MESSAGE-INTEGRITY after valid first MESSAGE-INTEGRITY must fail check_integrity.
    let mut second_mi = base.clone();
    second_mi.extend_from_slice(&attr::MESSAGE_INTEGRITY.to_be_bytes());
    second_mi.extend_from_slice(&20u16.to_be_bytes());
    second_mi.extend_from_slice(&[0u8; 20]);
    let l = (second_mi.len() - stun::HEADER) as u16;
    second_mi[2..4].copy_from_slice(&l.to_be_bytes());
    assert!(!stun::check_integrity(&second_mi, key));

    // P1 #4b: Non-final FINGERPRINT after valid MESSAGE-INTEGRITY must fail check_integrity.
    let mut non_final_fp = Message::request(method::BINDING, [0x11; 12]).encode(Some(key), true);
    non_final_fp.extend_from_slice(&[0x80, 0x22, 0x00, 0x00]); // SOFTWARE after FINGERPRINT
    let l = (non_final_fp.len() - stun::HEADER) as u16;
    non_final_fp[2..4].copy_from_slice(&l.to_be_bytes());
    assert!(!stun::check_integrity(&non_final_fp, key));

    // P1 #4c: Truncated/malformed attribute framing after valid MESSAGE-INTEGRITY must fail check_integrity.
    let mut trunc_tail = base.clone();
    trunc_tail.extend_from_slice(&[0x80, 0x22, 0x00, 0x10]); // claims 16 bytes of value, 0 present
    let l = (trunc_tail.len() - stun::HEADER) as u16;
    trunc_tail[2..4].copy_from_slice(&l.to_be_bytes());
    assert!(!stun::check_integrity(&trunc_tail, key));

    // P0 #1: Oversized remote_ufrag (>65535 bytes) must NOT panic in Agent::check_request.
    let mut ag = Agent::new(Config::new(true, [0x22; 32]));
    ag.add_host(0, addr("10.0.0.1:5000"));
    ag.set_remote_credentials(&"u".repeat(70_000), "valid-pwd-0123456789abcd");
    ag.start(0);
    assert!(ag.add_remote_candidate_line(1, "candidate:1 1 udp 100 10.0.0.2 6000 typ host"));
    ag.handle_timeout(100);
    assert!(ag.poll_transmit().is_none());
}

#[test]
fn priority_math_and_candidate_validation_hardened() {
    // component=0 must not corrupt local_preference bit 8.
    assert_eq!(priority(Kind::Host, 0, 0), priority(Kind::Host, 0, 1));
    assert_eq!(priority(Kind::Host, 0, 0) & 0x00ff_ff00, 0);

    // pair_priority(u32::MAX, u32::MAX) must never overflow/panic.
    assert_eq!(pair_priority(u32::MAX, u32::MAX), u64::MAX);
    assert!(pair_priority(100, 200) < pair_priority(200, 200));

    // Invalid candidate addresses/ports/priorities rejected in Candidate::from_sdp and Agent.
    let bad_lines = [
        "candidate:1 1 udp 100 192.0.2.1 0 typ host",          // port 0
        "candidate:1 1 udp 100 0.0.0.0 5000 typ host",         // unspecified v4
        "candidate:1 1 udp 100 :: 5000 typ host",              // unspecified v6
        "candidate:1 1 udp 100 224.0.0.1 5000 typ host",       // multicast v4
        "candidate:1 1 udp 100 ff02::1 5000 typ host",         // multicast v6
        "candidate:1 1 udp 100 255.255.255.255 5000 typ host", // broadcast v4
        "candidate:1 1 udp 0 192.0.2.1 5000 typ host",         // priority 0
    ];
    let mut ag = Agent::new(Config::new(true, [7; 32]));
    ag.add_host(0, addr("192.0.2.10:5000"));
    ag.start(0);
    for line in bad_lines {
        assert!(!ag.add_remote_candidate_line(1, line), "should reject {line}");
    }
    assert_eq!(ag.pair_counts().1, 0);

    // Valid srflx candidate with raddr 0.0.0.0 rport 0 (browser privacy redaction) still accepted!
    assert!(ag.add_remote_candidate_line(1, "candidate:1 1 udp 1686052607 203.0.113.7 54312 typ srflx raddr 0.0.0.0 rport 0"));
    assert_eq!(ag.pair_counts().1, 1);
}

#[test]
fn agent_amplification_pair_caps_and_role_conflict_and_u64_max_timers() {
    let mut ag = Agent::new(Config::new(true, [3; 32]));
    for i in 1..=10u16 {
        ag.add_host(0, SocketAddr::new("10.0.0.1".parse().unwrap(), 5000 + i));
    }
    ag.set_remote_credentials("remoteuf", "remote-password-0123456789");
    ag.start(0);
    // Flood 200 distinct remote candidates -> remotes capped at MAX_REMOTE_CANDIDATES, pairs at MAX_PAIRS.
    for i in 1..=200u16 {
        ag.add_remote_candidate(
            1,
            Candidate {
                kind: Kind::Host,
                address: SocketAddr::new("198.51.100.1".parse().unwrap(), 6000 + i),
                base: SocketAddr::new("198.51.100.1".parse().unwrap(), 6000 + i),
                related: None,
                priority: 1000 + i as u32,
                foundation: format!("{i}"),
                component: 1,
            },
        );
    }
    let (_, remotes, counts) = ag.pair_counts();
    let total_pairs: usize = counts.iter().sum();
    assert_eq!(remotes, MAX_REMOTE_CANDIDATES);
    assert_eq!(total_pairs, MAX_PAIRS);

    // Flood 2000 unauthenticated STUN requests -> out queue bounded by MAX_OUT_QUEUE.
    while ag.poll_transmit().is_some() {}
    let tiny_req = Message::request(method::BINDING, [5; 12]).encode(None, false);
    for i in 0..2000u16 {
        let from = SocketAddr::new("203.0.113.9".parse().unwrap(), 10000 + (i % 50000));
        ag.receive_udp(10, addr("10.0.0.1:5001"), from, &tiny_req);
    }
    let mut queued = 0usize;
    while ag.poll_transmit().is_some() { queued += 1; }
    assert!(queued <= MAX_OUT_QUEUE);

    // Simultaneous ICE-CONTROLLING and ICE-CONTROLLED gets 400 Bad Request.
    let (ufrag, pwd) = { let c = ag.local_credentials(); (c.0.to_string(), c.1.to_string()) };
    let mut bad_role = Message::request(method::BINDING, [8; 12]);
    bad_role
        .add_str(attr::USERNAME, &format!("{ufrag}:remoteuf"))
        .add_u64(attr::ICE_CONTROLLING, 1)
        .add_u64(attr::ICE_CONTROLLED, 2);
    let wire = bad_role.encode(Some(pwd.as_bytes()), true);
    ag.receive_udp(20, addr("10.0.0.1:5001"), addr("198.51.100.1:6001"), &wire);
    let reply = Message::decode(&ag.poll_transmit().unwrap().data).unwrap();
    assert_eq!(reply.class, Class::Error);
    assert_eq!(reply.error_code().map(|c| c.0), Some(code::BAD_REQUEST));

    // Extreme timestamps near u64::MAX must never overflow/panic.
    ag.handle_timeout(u64::MAX - 10);
    let _ = ag.poll_timeout();
    ag.handle_timeout(u64::MAX);
}

#[test]
fn turn_client_oversized_send_zero_lifetime_and_u64_max_timers() {
    let cfg = turn::Config {
        server: addr("192.0.2.1:3478"),
        username: "u".into(),
        password: "p".into(),
        transport: turn::Transport::Udp,
    };
    let mut c = turn::Client::new(cfg, Rng::new([4; 32]));
    c.start(u64::MAX - 100);
    let req = Message::decode(&c.poll_transmit().unwrap()).unwrap();
    // Server replies 401 with oversized 800-byte realm -> fails cleanly.
    let mut chal = req.reply(false);
    chal.add_error(code::UNAUTHORIZED, "Unauthorized")
        .add_str(attr::REALM, &"r".repeat(800))
        .add_str(attr::NONCE, "n");
    c.handle(u64::MAX - 50, &chal.encode(None, false));
    assert_eq!(c.state(), turn::State::Failed);

    // Zero lifetime on Allocate must fail cleanly instead of tight-looping refresh.
    let cfg2 = turn::Config {
        server: addr("192.0.2.1:3478"),
        username: "u".into(),
        password: "p".into(),
        transport: turn::Transport::Udp,
    };
    let mut c2 = turn::Client::new(cfg2, Rng::new([5; 32]));
    c2.start(100);
    let req2 = Message::decode(&c2.poll_transmit().unwrap()).unwrap();
    let mut ok_zero = req2.reply(true);
    ok_zero.add_xor_address(attr::XOR_RELAYED_ADDRESS, addr("192.0.2.1:50000")).add_u32(attr::LIFETIME, 0);
    c2.handle(110, &ok_zero.encode(None, false));
    assert_eq!(c2.state(), turn::State::Failed);

    // Valid allocation rejects oversized >65535 send_to cleanly.
    let cfg3 = turn::Config {
        server: addr("192.0.2.1:3478"),
        username: "u".into(),
        password: "p".into(),
        transport: turn::Transport::Udp,
    };
    let mut c3 = turn::Client::new(cfg3, Rng::new([6; 32]));
    c3.start(u64::MAX - 50);
    let req3 = Message::decode(&c3.poll_transmit().unwrap()).unwrap();
    let mut ok = req3.reply(true);
    ok.add_xor_address(attr::XOR_RELAYED_ADDRESS, addr("192.0.2.1:50000")).add_u32(attr::LIFETIME, 600);
    c3.handle(u64::MAX - 10, &ok.encode(None, false));
    assert_eq!(c3.state(), turn::State::Allocated);
    assert!(!c3.send_to(addr("198.51.100.7:6000"), &vec![0u8; 65_540]));
    c3.handle_timeout(u64::MAX);
    let _ = c3.poll_timeout();
}

#[test]
fn hostile_stun_turn_ice_fuzz_sweep_zero_panics() {
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut ag = Agent::new(Config::new(true, [9; 32]));
    ag.add_host(0, addr("10.0.0.1:5000"));
    ag.set_remote_credentials("uf", "pw-0123456789abcdef0123");
    ag.start(0);
    let mut framer = Framer::default();

    for iter in 0..2500u64 {
        let len = (next_u64() % 180) as usize;
        let mut buf = vec![0u8; len];
        for b in &mut buf { *b = next_u64() as u8; }
        // Inject STUN magic cookie on half the samples to hit deep attribute decoding.
        if buf.len() >= 20 && iter % 2 == 0 {
            buf[0] &= 0x3f;
            buf[4..8].copy_from_slice(&stun::MAGIC.to_be_bytes());
            let body = ((buf.len() - 20) & !3) as u16;
            buf[2..4].copy_from_slice(&body.to_be_bytes());
        }
        let _ = stun::is_stun(&buf);
        let _ = stun::check_integrity(&buf, b"pw-0123456789abcdef0123");
        let _ = stun::check_fingerprint(&buf);
        let _ = stun::read_channel_data(&buf);
        if let Ok(m) = Message::decode(&buf) {
            let _ = m.mapped();
            let _ = m.error_code();
            let _ = m.unknown_required();
            let _ = m.try_encode(Some(b"k"), true);
        }
        framer.push(&buf);
        while framer.next().is_some() {}
        ag.receive_udp(iter, addr("10.0.0.1:5000"), addr("198.51.100.7:6000"), &buf);
        while ag.poll_transmit().is_some() {}
    }
}
