// SPDX-License-Identifier: GPL-3.0-only
//! Answers from a TURN server that lack MESSAGE-INTEGRITY, as someone on the path would
//! forge them (RFC 8489 section 9.2.5).
use sex_ice::rand::Rng;
use sex_ice::stun::{self, attr, code, Message};
use sex_ice::turn::{Client, Config, Event, State, Transport};

const KEY: (&str, &str, &str) = ("user", "realm", "pass");
fn key() -> [u8; 16] { stun::long_term_key(KEY.0, KEY.1, KEY.2) }

/// A client whose first request was answered 401, and its signed second one.
fn challenged() -> (Client, Message) {
    let config = Config { server: "192.0.2.1:3478".parse().unwrap(), username: KEY.0.into(), password: KEY.2.into(), transport: Transport::Udp };
    let mut c = Client::new(config, Rng::new([7; 32]));
    c.start(0);
    let first = Message::decode(&c.poll_transmit().unwrap()).unwrap();
    assert!(!first.has(attr::MESSAGE_INTEGRITY));
    let mut r = first.reply(false);
    r.add_error(code::UNAUTHORIZED, "Unauthorized").add_str(attr::REALM, KEY.1).add_str(attr::NONCE, "n0");
    c.handle(1, &r.encode(None, false));
    let second = Message::decode(&c.poll_transmit().unwrap()).unwrap();
    assert!(second.has(attr::MESSAGE_INTEGRITY));
    (c, second)
}
fn allocated(m: &Message, relayed: &str) -> Message {
    let mut ok = m.reply(true);
    ok.add_xor_address(attr::XOR_RELAYED_ADDRESS, relayed.parse().unwrap()).add_u32(attr::LIFETIME, 600);
    ok
}

#[test]
fn an_unsigned_success_is_as_if_never_received() {
    let (mut c, m) = challenged();
    c.handle(2, &allocated(&m, "198.51.100.66:6666").encode(None, false));
    assert_eq!((c.state(), c.relayed()), (State::Allocating, None));
    c.handle(3, &allocated(&m, "198.51.100.66:6666").encode(Some(&[0; 16]), false));
    assert_eq!((c.state(), c.relayed()), (State::Allocating, None));
    // The genuine answer still counts afterwards.
    c.handle(4, &allocated(&m, "192.0.2.1:50000").encode(Some(&key()), false));
    assert_eq!((c.state(), c.relayed()), (State::Allocated, Some("192.0.2.1:50000".parse().unwrap())));
}

#[test]
fn an_unsigned_error_counts_only_when_the_server_could_not_sign() {
    let (mut c, m) = challenged();
    let error = |code: u16, reason: &str| { let mut r = m.reply(false); r.add_error(code, reason); r };
    c.handle(2, &error(code::ALLOCATION_QUOTA, "forged").encode(None, false));
    assert_eq!(c.state(), State::Allocating);
    let mut stale = error(code::STALE_NONCE, "Stale Nonce");
    stale.add_str(attr::REALM, KEY.1).add_str(attr::NONCE, "n1");
    c.handle(3, &stale.encode(None, false));
    let again = Message::decode(&c.poll_transmit().unwrap()).unwrap();
    assert_eq!(again.get_str(attr::NONCE), Some("n1"));
    let mut quota = again.reply(false);
    quota.add_error(code::ALLOCATION_QUOTA, "full");
    c.handle(4, &quota.encode(Some(&key()), false));
    assert_eq!(c.state(), State::Failed);
    assert_eq!(c.poll_event(), Some(Event::Failed { code: code::ALLOCATION_QUOTA, reason: "full".into() }));
}
