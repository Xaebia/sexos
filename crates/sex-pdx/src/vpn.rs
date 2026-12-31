// SPDX-License-Identifier: GPL-3.0-only
//! WireGuard VPN in sexnet (megawave 6 lane P4): Spindle's `vpn` and, later, the
//! Settings VPN page set a tunnel up and ask how it runs. The requests ride on
//! sexnet's desktop opcode (`wifi_status::OP`, so no new opcode) with actions from
//! `BASE` up; Wi-Fi's own actions stay below it. Replies use `wifi_status`'s `TAG`
//! and `NO` words. Shell and Spindle may set up; SilkBar may only ask `STATUS`.
//!
//! Keys travel in 7-byte parts (`wifi_status::bytes_word`), part k = bytes 7k..7k+7,
//! five parts for 32 bytes, and stay in sexnet's memory for this boot only.
pub use crate::wifi_status::{bytes_word, word_bytes, MISSING, NO, OP, REFUSED, TAG};

/// The first VPN action; Wi-Fi's are below it.
pub const BASE: u64 = 0x40;
/// Our private key: `a` = part k (0..5), `b` = its bytes.
pub const PRIVATE: u64 = BASE;
/// The peer's public key, same parts.
pub const PEER: u64 = BASE + 1;
/// The preshared key (optional), same parts.
pub const PSK: u64 = BASE + 2;
/// `a` = the peer's endpoint IPv4 (bits 0..32, big-endian order as `u32::from_be_bytes`)
/// and UDP port (32..48).
pub const ENDPOINT: u64 = BASE + 3;
/// `a` = the interface address (0..32); `b` = the tunnel's DNS server (0..32) and
/// whether there is one (bit 32).
pub const ADDRESS: u64 = BASE + 4;
/// Brings the tunnel up with what was given: `a` = persistent keepalive seconds
/// (0..16, 0 = off) and MTU (16..32, 0 = 1420). Replies with the state word.
pub const UP: u64 = BASE + 5;
/// Takes the tunnel down and forgets its keys. Replies with the state word.
pub const DOWN: u64 = BASE + 6;
/// `a` = which: `STATUS_STATE` (the state word), `STATUS_SENT`, `STATUS_RECEIVED`
/// (packets, bits 0..48), `STATUS_HANDSHAKE` (ms since the last handshake, bits 0..48,
/// all ones for never), `STATUS_DROPPED`.
pub const STATUS: u64 = BASE + 7;
pub const STATUS_STATE: u64 = 0;
pub const STATUS_SENT: u64 = 1;
pub const STATUS_RECEIVED: u64 = 2;
pub const STATUS_HANDSHAKE: u64 = 3;
pub const STATUS_DROPPED: u64 = 4;
pub const KEY_PARTS: u64 = 5;

/// Tunnel phase, in the state word's bits 0..8.
pub const DOWN_PHASE: u8 = 0;
/// Up, no handshake completed yet (traffic is held, a handshake is out).
pub const CONNECTING: u8 = 1;
/// A session is live: traffic goes through the tunnel.
pub const CONNECTED: u8 = 2;
/// Configured, but there is no network link to run over.
pub const NO_LINK: u8 = 3;

/// The state word: phase (0..8), packets held for the handshake (8..16), handshakes
/// sent (16..32), what has been given so far (32..40: bit 0 private, 1 peer, 2 psk,
/// 3 endpoint, 4 address).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State { pub phase: u8, pub held: u8, pub handshakes: u16, pub given: u8 }
impl State {
    pub const fn word(self) -> u64 { TAG | self.phase as u64 | (self.held as u64) << 8 | (self.handshakes as u64) << 16 | (self.given as u64) << 32 }
    pub const fn of(word: u64) -> State { State { phase: word as u8, held: (word >> 8) as u8, handshakes: (word >> 16) as u16, given: (word >> 32) as u8 } }
}
pub const GIVEN_PRIVATE: u8 = 1;
pub const GIVEN_PEER: u8 = 2;
pub const GIVEN_PSK: u8 = 4;
pub const GIVEN_ENDPOINT: u8 = 8;
pub const GIVEN_ADDRESS: u8 = 16;
pub const GIVEN_NEEDED: u8 = GIVEN_PRIVATE | GIVEN_PEER | GIVEN_ENDPOINT | GIVEN_ADDRESS;

pub const fn endpoint_word(ip: [u8; 4], port: u16) -> u64 { u32::from_be_bytes(ip) as u64 | (port as u64) << 32 }
pub const fn address_words(address: [u8; 4], dns: Option<[u8; 4]>) -> (u64, u64) {
    let d = match dns { Some(d) => u32::from_be_bytes(d) as u64 | 1 << 32, None => 0 };
    (u32::from_be_bytes(address) as u64, d)
}

/// A standard base64 WireGuard key (44 characters, one `=`) as 32 bytes.
pub fn key_from_base64(text: &[u8]) -> Option<[u8; 32]> {
    let text = text.strip_suffix(b"=")?;
    if text.len() != 43 { return None; }
    let mut out = [0u8; 32];
    let (mut acc, mut bits, mut n) = (0u32, 0u32, 0usize);
    for &c in text {
        let v = match c { b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26, b'0'..=b'9' => c - b'0' + 52, b'+' => 62, b'/' => 63, _ => return None } as u32;
        acc = acc << 6 | v; bits += 6;
        if bits >= 8 { bits -= 8; if n == 32 { return None; } out[n] = (acc >> bits) as u8; n += 1; }
    }
    // 43 characters carry 258 bits: the last two must be zero.
    if n != 32 || acc & ((1 << bits) - 1) != 0 { return None; }
    Some(out)
}

