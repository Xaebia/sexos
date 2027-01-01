// SPDX-License-Identifier: GPL-3.0-only
//! WireGuard for SexOS: the Noise_IKpsk2 handshake, transport data, cookies, replay
//! protection and the protocol's timers, written from the WireGuard paper (no code
//! taken from other implementations). No I/O: the network service hands this the
//! UDP payloads that came from the peer and the IP packets to tunnel, and sends what
//! comes back. Randomness and wall-clock time are the caller's inputs.
#![no_std]
extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod blake2s;
pub mod frame;
pub mod policy;
mod x25519;

pub use policy::{
    extract_ip_addrs, AllowedIps, AppPolicyTable, Cidr, Endpoint, IpAddr, PolicyError,
    RekeyPolicy, RoamingPolicy,
};

use alloc::vec::Vec;
use blake2s::{hash, hash_mix, kdf, mac, PrecomputedMac};
use chacha20poly1305::aead::{AeadInPlace, KeyInit};
use chacha20poly1305::{ChaCha20Poly1305, XChaCha20Poly1305};

#[cfg(test)]
const CONSTRUCTION: &[u8] = b"Noise_IKpsk2_25519_ChaChaPoly_BLAKE2s";
#[cfg(test)]
const IDENTIFIER: &[u8] = b"WireGuard v1 zx2c4 Jason@zx2c4.com";
/// Precomputed `BLAKE2s-256("Noise_IKpsk2_25519_ChaChaPoly_BLAKE2s")`.
const INITIAL_CHAIN: [u8; 32] = [
    96, 226, 109, 174, 243, 39, 239, 192, 46, 195, 53, 226, 160, 37, 210, 208,
    22, 235, 66, 6, 248, 114, 119, 245, 45, 56, 209, 152, 139, 120, 205, 54,
];
/// Precomputed `BLAKE2s-256(INITIAL_CHAIN || "WireGuard v1 zx2c4 Jason@zx2c4.com")`.
const INITIAL_HASH: [u8; 32] = [
    34, 17, 179, 97, 8, 26, 197, 102, 105, 18, 67, 219, 69, 138, 213, 50,
    45, 156, 108, 102, 34, 147, 232, 183, 14, 225, 156, 101, 186, 7, 158, 243,
];
const LABEL_MAC1: &[u8] = b"mac1----";
const LABEL_COOKIE: &[u8] = b"cookie--";
pub const INITIATION_BYTES: usize = 148;
pub const RESPONSE_BYTES: usize = 92;
pub const COOKIE_BYTES: usize = 64;
pub const DATA_HEADER: usize = 16;
/// Timers (section 6 of the paper), in milliseconds.
pub const REKEY_AFTER_TIME: u64 = 120_000;
pub const REJECT_AFTER_TIME: u64 = 180_000;
pub const REKEY_TIMEOUT: u64 = 5_000;
pub const KEEPALIVE_TIMEOUT: u64 = 10_000;
pub const REKEY_AFTER_TIME_RECV: u64 = REJECT_AFTER_TIME - KEEPALIVE_TIMEOUT - REKEY_TIMEOUT;
pub const REKEY_ATTEMPT_TIME: u64 = 90_000;
pub const COOKIE_LIFETIME: u64 = 120_000;
pub const REKEY_AFTER_MESSAGES: u64 = 1 << 60;
pub const REJECT_AFTER_MESSAGES: u64 = u64::MAX - (1 << 13);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Not a WireGuard message, or one of the wrong size.
    Malformed,
    /// A MAC, an AEAD tag or a key didn't check out.
    Authentication,
    /// A replayed handshake (old timestamp) or data counter.
    Replay,
    /// No session to send or receive with: a handshake is needed.
    NoSession,
    /// Not addressed to a session of ours.
    UnknownIndex,
    /// The peer's static key isn't the one this tunnel trusts.
    WrongPeer,
    /// Inner IP packet source or destination violated this tunnel's AllowedIPs policy.
    AllowedIpDenied,
    /// Outer UDP source endpoint violated this tunnel's roaming policy.
    RoamingDenied,
}

/// Snapshot of the tunnel's current session state for monitoring and policy checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionStats {
    pub born: u64,
    pub age_ms: u64,
    pub tx_messages: u64,
    pub initiator: bool,
    pub confirmed: bool,
    pub has_previous: bool,
    pub has_next: bool,
}

/// What a message from the peer produced.
#[derive(Debug, PartialEq, Eq)]
pub enum Received {
    /// An IP packet that came through the tunnel.
    Packet(Vec<u8>),
    /// A keepalive (nothing to deliver).
    Keepalive,
    /// Send these bytes to the peer (a handshake response or a keepalive confirming one).
    Reply(Vec<u8>),
    /// A cookie came: the next initiation carries it (the peer is under load).
    Cookie,
}

/// Something the timers say to do now.
#[derive(Debug, PartialEq, Eq)]
pub enum Due {
    /// Start (or retry) a handshake: call `initiate`.
    Handshake,
    /// Send this keepalive.
    Keepalive(Vec<u8>),
    /// Every attempt for `REKEY_ATTEMPT_TIME` failed: the tunnel is down until traffic asks again.
    GiveUp,
}

/// Constant-time equality over equal-length secret/MAC slices.
#[inline]
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    core::hint::black_box(diff) == 0
}

/// Constant-time all-zero check for 32-byte DH shared secrets.
#[inline]
fn ct_is_zero(a: &[u8; 32]) -> bool {
    let mut acc = 0u8;
    for &b in a {
        acc |= b;
    }
    core::hint::black_box(acc) == 0
}

pub fn public_key(private: &[u8; 32]) -> [u8; 32] {
    x25519::x25519_base(private)
}

fn dh(private: &[u8; 32], public: &[u8; 32]) -> Result<[u8; 32], Error> {
    let s = x25519::x25519(private, public);
    // An all-zero result means a low-order point: refuse it (constant time).
    if ct_is_zero(&s) {
        Err(Error::Authentication)
    } else {
        Ok(s)
    }
}

#[inline(always)]
fn nonce(counter: u64) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[4..].copy_from_slice(&counter.to_le_bytes());
    n
}

fn seal_in_place(key: &[u8; 32], counter: u64, buf: &mut [u8], ad: &[u8]) -> Result<[u8; 16], Error> {
    let tag = ChaCha20Poly1305::new(key.into())
        .encrypt_in_place_detached(&nonce(counter).into(), ad, buf)
        .map_err(|_| Error::Malformed)?;
    Ok(tag.into())
}

fn open_in_place(key: &[u8; 32], counter: u64, buf: &mut [u8], tag: &[u8; 16], ad: &[u8]) -> Result<(), Error> {
    ChaCha20Poly1305::new(key.into())
        .decrypt_in_place_detached(&nonce(counter).into(), ad, buf, tag.into())
        .map_err(|_| Error::Authentication)
}

#[inline]
fn mix(h: &[u8; 32], data: &[u8]) -> [u8; 32] {
    hash_mix(h, data)
}

#[inline]
fn validate_inner_ip_len(plain: &[u8]) -> Result<usize, Error> {
    match plain[0] >> 4 {
        4 if plain.len() >= 20 => {
            let ihl = ((plain[0] & 0x0f) as usize) * 4;
            let total = u16::from_be_bytes([plain[2], plain[3]]) as usize;
            if ihl < 20 || total < ihl || total > plain.len() {
                return Err(Error::Malformed);
            }
            Ok(total)
        }
        6 if plain.len() >= 40 => {
            let total = 40 + u16::from_be_bytes([plain[4], plain[5]]) as usize;
            if total > plain.len() {
                return Err(Error::Malformed);
            }
            Ok(total)
        }
        _ => Err(Error::Malformed),
    }
}

/// A sliding window of the last 2048 counters seen (RFC 6479's idea, as WireGuard uses).
/// Uses 64 words (4096-bit ring) so advancing across a 64-bit word boundary never aliases
/// or clears live bits still within the 2048-counter window.
struct Window {
    /// One past the highest counter accepted so far (`0` when no counter has been accepted).
    next: u64,
    bits: [u64; Self::WORDS],
}

impl Window {
    const SIZE: u64 = 2048;
    const WORDS: usize = 64;
    const MASK: usize = Self::WORDS - 1;

    #[inline]
    fn new() -> Self {
        Self {
            next: 0,
            bits: [0; Self::WORDS],
        }
    }

    #[inline(always)]
    fn check(&self, n: u64, limit: u64) -> bool {
        if n >= limit {
            return false;
        }
        if n >= self.next {
            return true;
        }
        if self.next - n > Self::SIZE {
            return false;
        }
        (self.bits[((n >> 6) as usize) & Self::MASK] & (1u64 << (n & 63))) == 0
    }

    #[inline(always)]
    fn set(&mut self, n: u64) {
        if n >= self.next {
            if self.next != 0 {
                let cur_word = (self.next - 1) >> 6;
                let new_word = n >> 6;
                let diff = new_word - cur_word;
                if diff == 1 {
                    self.bits[(new_word as usize) & Self::MASK] = 0;
                } else if diff >= Self::WORDS as u64 {
                    self.bits = [0; Self::WORDS];
                } else if diff > 1 {
                    for w in (cur_word + 1)..=new_word {
                        self.bits[(w as usize) & Self::MASK] = 0;
                    }
                }
            }
            self.next = n.saturating_add(1);
        }
        self.bits[((n >> 6) as usize) & Self::MASK] |= 1u64 << (n & 63);
    }
}

pub(crate) fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

struct Session {
    ours: u32,
    theirs: u32,
    /// Pre-keyed AEAD ciphers (ChaCha20Poly1305 implements ZeroizeOnDrop).
    send_cipher: ChaCha20Poly1305,
    recv_cipher: ChaCha20Poly1305,
    counter: u64,
    window: Window,
    born: u64,
    initiator: bool,
    confirmed: bool,
}

impl Session {
    fn new(
        ours: u32,
        theirs: u32,
        mut send: [u8; 32],
        mut recv: [u8; 32],
        born: u64,
        initiator: bool,
        confirmed: bool,
    ) -> Self {
        let send_cipher = ChaCha20Poly1305::new((&send).into());
        let recv_cipher = ChaCha20Poly1305::new((&recv).into());
        zeroize_bytes(&mut send);
        zeroize_bytes(&mut recv);
        Self {
            ours,
            theirs,
            send_cipher,
            recv_cipher,
            counter: 0,
            window: Window::new(),
            born,
            initiator,
            confirmed,
        }
    }
}

/// A handshake we started and await the answer to.
struct Pending {
    index: u32,
    ephemeral: [u8; 32],
    hash: [u8; 32],
    chain: [u8; 32],
    mac1: [u8; 16],
    sent_at: u64,
}

impl Drop for Pending {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.ephemeral);
        zeroize_bytes(&mut self.hash);
        zeroize_bytes(&mut self.chain);
        zeroize_bytes(&mut self.mac1);
    }
}

pub struct Tunnel {
    private: [u8; 32],
    public: [u8; 32],
    peer: [u8; 32],
    psk: [u8; 32],
    /// Precomputed static-static DH(private, peer) (`None` if peer is a low-order point).
    static_dh: Option<[u8; 32]>,
    /// Precomputed Noise initial hashes: `H(INITIAL_HASH || peer)` and `H(INITIAL_HASH || public)`.
    peer_init_hash: [u8; 32],
    our_init_hash: [u8; 32],
    /// Precomputed keyed BLAKE2s MAC1 states and pre-keyed XChaCha20 cookie ciphers.
    peer_mac1: PrecomputedMac,
    peer_cookie_cipher: XChaCha20Poly1305,
    our_mac1: PrecomputedMac,
    our_cookie_cipher: XChaCha20Poly1305,
    pending: Option<Pending>,
    current: Option<Session>,
    previous: Option<Session>,
    /// Unconfirmed responder session staged until the initiator's first data packet confirms it.
    next: Option<Session>,
    /// The newest initiation timestamp taken from the peer (replay protection).
    last_timestamp: [u8; 12],
    cookie: Option<([u8; 16], u64)>,
    /// Timers: first attempt of the current handshake run, last data sent and received.
    attempt_began: Option<u64>,
    last_sent: u64,
    last_received: u64,
    persistent_keepalive: Option<u64>,
    rekey_policy: RekeyPolicy,
    allowed_ips: Option<AllowedIps>,
    endpoint: Option<Endpoint>,
    roaming_policy: RoamingPolicy,
    roaming_count: u64,
}

impl Drop for Tunnel {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.private);
        zeroize_bytes(&mut self.psk);
        if let Some(ref mut s) = self.static_dh {
            zeroize_bytes(s);
        }
        if let Some((ref mut c, _)) = self.cookie {
            zeroize_bytes(c);
        }
    }
}

impl Tunnel {
    /// A tunnel between `private` (ours) and the peer's `peer` public key, with an
    /// optional preshared key.
    pub fn new(private: [u8; 32], peer: [u8; 32], psk: Option<[u8; 32]>) -> Self {
        let public = public_key(&private);
        let static_dh = dh(&private, &peer).ok();
        let peer_init_hash = mix(&INITIAL_HASH, &peer);
        let our_init_hash = mix(&INITIAL_HASH, &public);
        let mut peer_mac1_key = hash(&[LABEL_MAC1, &peer]);
        let mut our_mac1_key = hash(&[LABEL_MAC1, &public]);
        let mut peer_cookie_key = hash(&[LABEL_COOKIE, &peer]);
        let mut our_cookie_key = hash(&[LABEL_COOKIE, &public]);
        let peer_mac1 = PrecomputedMac::new(&peer_mac1_key);
        let our_mac1 = PrecomputedMac::new(&our_mac1_key);
        let peer_cookie_cipher = XChaCha20Poly1305::new((&peer_cookie_key).into());
        let our_cookie_cipher = XChaCha20Poly1305::new((&our_cookie_key).into());
        zeroize_bytes(&mut peer_mac1_key);
        zeroize_bytes(&mut our_mac1_key);
        zeroize_bytes(&mut peer_cookie_key);
        zeroize_bytes(&mut our_cookie_key);
        Self {
            private,
            public,
            peer,
            psk: psk.unwrap_or([0; 32]),
            static_dh,
            peer_init_hash,
            our_init_hash,
            peer_mac1,
            peer_cookie_cipher,
            our_mac1,
            our_cookie_cipher,
            pending: None,
            current: None,
            previous: None,
            next: None,
            last_timestamp: [0; 12],
            cookie: None,
            attempt_began: None,
            last_sent: 0,
            last_received: 0,
            persistent_keepalive: None,
            rekey_policy: RekeyPolicy::default(),
            allowed_ips: None,
            endpoint: None,
            roaming_policy: RoamingPolicy::default(),
            roaming_count: 0,
        }
    }

    pub fn public(&self) -> [u8; 32] {
        self.public
    }
    pub fn peer_public(&self) -> [u8; 32] {
        self.peer
    }
    /// Sends a keepalive at least this often while idle (for NAT), in seconds.
    pub fn set_persistent_keepalive(&mut self, seconds: Option<u16>) {
        self.persistent_keepalive = seconds.map(|s| s as u64 * 1000);
    }
    /// Configure session key rotation thresholds (clamped to WireGuard spec ceilings).
    pub fn set_rekey_policy(&mut self, policy: RekeyPolicy) {
        self.rekey_policy = RekeyPolicy::new(
            policy.rekey_after_time,
            policy.reject_after_time,
            policy.rekey_after_messages,
            policy.reject_after_messages,
        );
    }
    pub fn rekey_policy(&self) -> RekeyPolicy {
        self.rekey_policy
    }
    /// Configure AllowedIPs CIDR enforcement on inbound source and outbound destination IPs.
    pub fn set_allowed_ips(&mut self, allowed: Option<AllowedIps>) {
        self.allowed_ips = allowed;
    }
    pub fn allowed_ips(&self) -> Option<&AllowedIps> {
        self.allowed_ips.as_ref()
    }
    /// Configure or inspect the peer's outer UDP endpoint and roaming policy.
    pub fn set_endpoint(&mut self, endpoint: Option<Endpoint>) {
        self.endpoint = endpoint;
    }
    pub fn endpoint(&self) -> Option<Endpoint> {
        self.endpoint
    }
    pub fn roaming_count(&self) -> u64 {
        self.roaming_count
    }
    pub fn set_roaming_policy(&mut self, policy: RoamingPolicy) {
        self.roaming_policy = policy;
    }

    /// WireGuard wire size in bytes for sealing a plaintext IP packet of `packet_len` bytes.
    #[inline]
    pub const fn sealed_len(packet_len: usize) -> Option<usize> {
        let Some(padded) = packet_len.checked_add(15) else {
            return None;
        };
        let padded = padded & !15;
        let Some(with_hdr) = DATA_HEADER.checked_add(padded) else {
            return None;
        };
        with_hdr.checked_add(16)
    }

    /// A session is up and may carry packets.
    #[inline]
    pub fn up(&self, now: u64) -> bool {
        let reject_time = self.rekey_policy.reject_after_time.min(REJECT_AFTER_TIME);
        let reject_msgs = self.rekey_policy.reject_after_messages.min(REJECT_AFTER_MESSAGES);
        self.current.as_ref().is_some_and(|s| {
            now.saturating_sub(s.born) < reject_time
                && s.counter < reject_msgs
                && (s.initiator || s.confirmed)
        })
    }

    /// Returns true if the active session has reached its rekey time or message threshold
    /// and no handshake is currently in flight.
    pub fn needs_rekey(&self, now: u64) -> bool {
        if self.pending.is_some() {
            return false;
        }
        let Some(s) = self.current.as_ref() else {
            return false;
        };
        let age = now.saturating_sub(s.born);
        if s.counter >= self.rekey_policy.rekey_after_messages {
            return true;
        }
        if s.initiator && age >= self.rekey_policy.rekey_after_time {
            return true;
        }
        let recv_rekey = self
            .rekey_policy
            .reject_after_time
            .saturating_sub(KEEPALIVE_TIMEOUT)
            .saturating_sub(REKEY_TIMEOUT)
            .max(self.rekey_policy.rekey_after_time);
        s.initiator && age >= recv_rekey
    }

    /// Snapshot of the current session's age, counters, and transition state.
    pub fn session_stats(&self, now: u64) -> Option<SessionStats> {
        self.current.as_ref().map(|s| SessionStats {
            born: s.born,
            age_ms: now.saturating_sub(s.born),
            tx_messages: s.counter,
            initiator: s.initiator,
            confirmed: s.confirmed,
            has_previous: self.previous.is_some(),
            has_next: self.next.is_some(),
        })
    }

    fn macs(&mut self, msg: &mut [u8], now: u64) -> [u8; 16] {
        let n = msg.len();
        let m1 = self.peer_mac1.mac_nonempty(&msg[..n - 32]);
        msg[n - 32..n - 16].copy_from_slice(&m1);
        let m2 = match self.cookie {
            Some((c, at)) if now.saturating_sub(at) < COOKIE_LIFETIME => mac(&c, &msg[..n - 16]),
            _ => [0; 16],
        };
        msg[n - 16..].copy_from_slice(&m2);
        m1
    }

    /// A handshake initiation. `ephemeral` is 32 fresh random bytes, `index` a fresh
    /// random session number, `timestamp` TAI64N of now (see `tai64n`).
    pub fn initiate(
        &mut self,
        now: u64,
        ephemeral: [u8; 32],
        index: u32,
        timestamp: [u8; 12],
    ) -> [u8; INITIATION_BYTES] {
        let e_pub = public_key(&ephemeral);
        let [c] = kdf::<1>(&INITIAL_CHAIN, &e_pub);
        let h = mix(&self.peer_init_hash, &e_pub);
        let mut msg = [0u8; INITIATION_BYTES];
        msg[0] = 1;
        msg[4..8].copy_from_slice(&index.to_le_bytes());
        msg[8..40].copy_from_slice(&e_pub);
        // A peer key that is a low-order point makes the DH zero: the message then
        // carries garbage the peer refuses, which is all such a misconfiguration deserves.
        let mut dh_ep = dh(&ephemeral, &self.peer).unwrap_or([0; 32]);
        let [c, mut k] = kdf::<2>(&c, &dh_ep);
        zeroize_bytes(&mut dh_ep);
        msg[40..72].copy_from_slice(&self.public);
        let tag_s = seal_in_place(&k, 0, &mut msg[40..72], &h).expect("fixed 32-byte plaintext");
        zeroize_bytes(&mut k);
        msg[72..88].copy_from_slice(&tag_s);
        let h = mix(&h, &msg[40..88]);
        let dh_sp = self.static_dh.as_ref().unwrap_or(&[0; 32]);
        let [c, mut k] = kdf::<2>(&c, dh_sp);
        msg[88..100].copy_from_slice(&timestamp);
        let tag_t = seal_in_place(&k, 0, &mut msg[88..100], &h).expect("fixed 12-byte plaintext");
        zeroize_bytes(&mut k);
        msg[100..116].copy_from_slice(&tag_t);
        let h = mix(&h, &msg[88..116]);
        let mac1 = self.macs(&mut msg, now);
        self.pending = Some(Pending {
            index,
            ephemeral,
            hash: h,
            chain: c,
            mac1,
            sent_at: now,
        });
        if self.attempt_began.is_none() {
            self.attempt_began = Some(now);
        }
        self.last_sent = now;
        msg
    }

    /// Zero-allocation in-place transport seal: plaintext IP packet is already placed at
    /// `buf[DATA_HEADER..DATA_HEADER + packet_len]`. Writes the 16-byte WireGuard header,
    /// zero-pads to a 16-byte boundary, encrypts in place, and writes the 16-byte Poly1305 tag.
    /// Returns the total wire length written into `buf`.
    #[inline]
    pub fn seal_in_place(
        &mut self,
        now: u64,
        buf: &mut [u8],
        packet_len: usize,
    ) -> Result<usize, Error> {
        let total_len = Self::sealed_len(packet_len).ok_or(Error::Malformed)?;
        if buf.len() < total_len {
            return Err(Error::Malformed);
        }
        if packet_len > 0 {
            if let Some(allowed) = &self.allowed_ips {
                let (_src, dst) = extract_ip_addrs(&buf[DATA_HEADER..DATA_HEADER + packet_len])
                    .map_err(|_| Error::Malformed)?;
                if !allowed.allows(dst) {
                    return Err(Error::AllowedIpDenied);
                }
            }
        }
        let reject_time = self.rekey_policy.reject_after_time.min(REJECT_AFTER_TIME);
        let reject_msgs = self.rekey_policy.reject_after_messages.min(REJECT_AFTER_MESSAGES);
        let s = self
            .current
            .as_mut()
            .filter(|s| now.saturating_sub(s.born) < reject_time && s.counter < reject_msgs)
            .ok_or(Error::NoSession)?;
        if !s.initiator && !s.confirmed {
            return Err(Error::NoSession);
        }
        let padded_end = total_len - 16;
        buf[0..4].copy_from_slice(&[4, 0, 0, 0]);
        buf[4..8].copy_from_slice(&s.theirs.to_le_bytes());
        buf[8..16].copy_from_slice(&s.counter.to_le_bytes());
        if DATA_HEADER + packet_len < padded_end {
            buf[DATA_HEADER + packet_len..padded_end].fill(0);
        }
        let tag = s
            .send_cipher
            .encrypt_in_place_detached(
                &nonce(s.counter).into(),
                &[],
                &mut buf[DATA_HEADER..padded_end],
            )
            .map_err(|_| Error::Malformed)?;
        buf[padded_end..total_len].copy_from_slice(&tag);
        s.counter += 1;
        self.last_sent = now;
        Ok(total_len)
    }

    /// Zero-allocation transport seal: seals `packet` directly into caller-provided `out`
    /// and returns the total WireGuard wire length written.
    #[inline]
    pub fn seal_into(&mut self, now: u64, packet: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        let total_len = Self::sealed_len(packet.len()).ok_or(Error::Malformed)?;
        if out.len() < total_len {
            return Err(Error::Malformed);
        }
        if !packet.is_empty() {
            if let Some(allowed) = &self.allowed_ips {
                let (_src, dst) = extract_ip_addrs(packet).map_err(|_| Error::Malformed)?;
                if !allowed.allows(dst) {
                    return Err(Error::AllowedIpDenied);
                }
            }
        }
        let reject_time = self.rekey_policy.reject_after_time.min(REJECT_AFTER_TIME);
        let reject_msgs = self.rekey_policy.reject_after_messages.min(REJECT_AFTER_MESSAGES);
        let s = self
            .current
            .as_mut()
            .filter(|s| now.saturating_sub(s.born) < reject_time && s.counter < reject_msgs)
            .ok_or(Error::NoSession)?;
        // The responder may not send until the initiator's first data confirms the keys.
        if !s.initiator && !s.confirmed {
            return Err(Error::NoSession);
        }
        let padded_end = total_len - 16;
        out[0..4].copy_from_slice(&[4, 0, 0, 0]);
        out[4..8].copy_from_slice(&s.theirs.to_le_bytes());
        out[8..16].copy_from_slice(&s.counter.to_le_bytes());
        out[DATA_HEADER..DATA_HEADER + packet.len()].copy_from_slice(packet);
        if DATA_HEADER + packet.len() < padded_end {
            out[DATA_HEADER + packet.len()..padded_end].fill(0);
        }
        let tag = s
            .send_cipher
            .encrypt_in_place_detached(
                &nonce(s.counter).into(),
                &[],
                &mut out[DATA_HEADER..padded_end],
            )
            .map_err(|_| Error::Malformed)?;
        out[padded_end..total_len].copy_from_slice(&tag);
        s.counter += 1;
        self.last_sent = now;
        Ok(total_len)
    }

    /// Wraps an IP packet for the peer. `Err(NoSession)` means a handshake is needed
    /// first (`initiate`), and the packet should be held until it completes.
    pub fn send(&mut self, now: u64, packet: &[u8]) -> Result<Vec<u8>, Error> {
        let total_len = Self::sealed_len(packet.len()).ok_or(Error::Malformed)?;
        // Validate policy & session before allocating.
        if !packet.is_empty() {
            if let Some(allowed) = &self.allowed_ips {
                let (_src, dst) = extract_ip_addrs(packet).map_err(|_| Error::Malformed)?;
                if !allowed.allows(dst) {
                    return Err(Error::AllowedIpDenied);
                }
            }
        }
        let reject_time = self.rekey_policy.reject_after_time.min(REJECT_AFTER_TIME);
        let reject_msgs = self.rekey_policy.reject_after_messages.min(REJECT_AFTER_MESSAGES);
        let s = self
            .current
            .as_mut()
            .filter(|s| now.saturating_sub(s.born) < reject_time && s.counter < reject_msgs)
            .ok_or(Error::NoSession)?;
        if !s.initiator && !s.confirmed {
            return Err(Error::NoSession);
        }
        let padded_end = total_len - 16;
        let mut msg = Vec::with_capacity(total_len);
        msg.extend_from_slice(&[4, 0, 0, 0]);
        msg.extend_from_slice(&s.theirs.to_le_bytes());
        msg.extend_from_slice(&s.counter.to_le_bytes());
        msg.extend_from_slice(packet);
        msg.resize(padded_end, 0);
        let tag = s
            .send_cipher
            .encrypt_in_place_detached(
                &nonce(s.counter).into(),
                &[],
                &mut msg[DATA_HEADER..padded_end],
            )
            .map_err(|_| Error::Malformed)?;
        msg.extend_from_slice(&tag);
        s.counter += 1;
        self.last_sent = now;
        Ok(msg)
    }

    /// Zero-allocation transport open: opens a WireGuard transport data frame (`msg[0] == 4`)
    /// into caller-provided `out`. Returns `Ok(None)` for a keepalive or `Ok(Some(len))`
    /// with the unpadded inner IP packet written to `out[..len]`.
    #[inline]
    pub fn open_into(
        &mut self,
        now: u64,
        msg: &[u8],
        out: &mut [u8],
    ) -> Result<Option<usize>, Error> {
        if msg.len() < DATA_HEADER + 16 || msg[0] != 4 {
            return Err(Error::Malformed);
        }
        let ct_len = msg.len() - DATA_HEADER - 16;
        if out.len() < ct_len {
            return Err(Error::Malformed);
        }
        out[..ct_len].copy_from_slice(&msg[DATA_HEADER..DATA_HEADER + ct_len]);
        self.open_copied_ciphertext(now, msg, &mut out[..ct_len])
    }

    /// Zero-copy, zero-allocation in-place transport open: decrypts `buf` (a WireGuard
    /// type-4 transport packet) in place. Returns `Ok(None)` for a keepalive, or
    /// `Ok(Some(len))` where the inner IP packet resides at `buf[DATA_HEADER..DATA_HEADER + len]`.
    #[inline]
    pub fn open_in_place(&mut self, now: u64, buf: &mut [u8]) -> Result<Option<usize>, Error> {
        if buf.len() < DATA_HEADER + 16 || buf[0] != 4 {
            return Err(Error::Malformed);
        }
        let ct_len = buf.len() - DATA_HEADER - 16;
        let index = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let counter = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let reject_time = self.rekey_policy.reject_after_time.min(REJECT_AFTER_TIME);
        let reject_msgs = self.rekey_policy.reject_after_messages.min(REJECT_AFTER_MESSAGES);
        let is_next = self.next.as_ref().is_some_and(|s| s.ours == index);
        {
            let s = if is_next {
                self.next.as_mut().unwrap()
            } else {
                match (&mut self.current, &mut self.previous) {
                    (Some(s), _) if s.ours == index => s,
                    (_, Some(s)) if s.ours == index => s,
                    _ => return Err(Error::UnknownIndex),
                }
            };
            if now.saturating_sub(s.born) >= reject_time {
                return Err(Error::NoSession);
            }
            if !s.window.check(counter, reject_msgs) {
                return Err(Error::Replay);
            }
            let (ct, tag_slice) = buf[DATA_HEADER..].split_at_mut(ct_len);
            let tag: [u8; 16] = tag_slice.try_into().unwrap();
            if s.recv_cipher
                .decrypt_in_place_detached(&nonce(counter).into(), &[], ct, (&tag).into())
                .is_err()
            {
                ct.fill(0);
                return Err(Error::Authentication);
            }
            s.window.set(counter);
            s.confirmed = true;
        }
        if is_next {
            self.previous = self.current.take();
            self.current = self.next.take();
        }
        self.last_received = now;
        if ct_len == 0 {
            return Ok(None);
        }
        let plain = &mut buf[DATA_HEADER..DATA_HEADER + ct_len];
        let len = match validate_inner_ip_len(plain) {
            Ok(l) => l,
            Err(e) => {
                plain.fill(0);
                return Err(e);
            }
        };
        if let Some(allowed) = &self.allowed_ips {
            let (src, _dst) = match extract_ip_addrs(&plain[..len]) {
                Ok(pair) => pair,
                Err(_) => {
                    plain.fill(0);
                    return Err(Error::Malformed);
                }
            };
            if !allowed.allows(src) {
                plain.fill(0);
                return Err(Error::AllowedIpDenied);
            }
        }
        Ok(Some(len))
    }

    /// Takes one UDP payload from the peer. `fresh` gives random bytes when a
    /// response must be made (32 for its ephemeral key, then 4 for its index).
    pub fn receive(
        &mut self,
        now: u64,
        msg: &[u8],
        fresh: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Received, Error> {
        match (msg.first(), msg.len()) {
            (Some(1), INITIATION_BYTES) => self.respond(now, msg, fresh),
            (Some(2), RESPONSE_BYTES) => self.complete(now, msg),
            (Some(3), COOKIE_BYTES) => self.take_cookie(now, msg),
            (Some(4), n) if n >= DATA_HEADER + 16 => self.data(now, msg),
            _ => Err(Error::Malformed),
        }
    }

    /// Takes one UDP payload together with its outer `source` endpoint, enforcing
    /// [`RoamingPolicy`]. The peer endpoint is updated ONLY after full authentication
    /// succeeds (never on rejected packets or unauthenticated cookie replies).
    pub fn receive_from(
        &mut self,
        now: u64,
        source: Endpoint,
        msg: &[u8],
        fresh: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Received, Error> {
        match &self.roaming_policy {
            RoamingPolicy::AllowAuthenticated => {}
            RoamingPolicy::Locked => {
                if let Some(pinned) = self.endpoint {
                    if source != pinned {
                        return Err(Error::RoamingDenied);
                    }
                }
            }
            RoamingPolicy::AllowWithinCidrs(cidrs) => {
                if !cidrs.allows(source.ip) {
                    return Err(Error::RoamingDenied);
                }
            }
        }
        let received = self.receive(now, msg, fresh)?;
        if matches!(
            received,
            Received::Packet(_) | Received::Keepalive | Received::Reply(_)
        ) {
            if let Some(prev) = self.endpoint {
                if prev != source {
                    self.roaming_count = self.roaming_count.saturating_add(1);
                }
            }
            self.endpoint = Some(source);
        }
        Ok(received)
    }

    fn check_mac1(&self, msg: &[u8]) -> Result<(), Error> {
        let n = msg.len();
        let computed = self.our_mac1.mac_nonempty(&msg[..n - 32]);
        if !ct_eq(&computed, &msg[n - 32..n - 16]) {
            return Err(Error::Authentication);
        }
        Ok(())
    }

    fn respond(
        &mut self,
        now: u64,
        msg: &[u8],
        fresh: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Received, Error> {
        self.check_mac1(msg)?;
        if msg[1..4] != [0, 0, 0] {
            return Err(Error::Malformed);
        }
        let e_i: [u8; 32] = msg[8..40].try_into().unwrap();
        let [mut c] = kdf::<1>(&INITIAL_CHAIN, &e_i);
        let h = mix(&self.our_init_hash, &e_i);
        let mut dh_se = match dh(&self.private, &e_i) {
            Ok(v) => v,
            Err(e) => {
                zeroize_bytes(&mut c);
                return Err(e);
            }
        };
        let [c_next, mut k] = kdf::<2>(&c, &dh_se);
        zeroize_bytes(&mut dh_se);
        zeroize_bytes(&mut c);
        c = c_next;
        let mut s = [0u8; 32];
        s.copy_from_slice(&msg[40..72]);
        let tag_s: [u8; 16] = msg[72..88].try_into().unwrap();
        let res_s = open_in_place(&k, 0, &mut s, &tag_s, &h);
        zeroize_bytes(&mut k);
        if let Err(e) = res_s {
            zeroize_bytes(&mut c);
            return Err(e);
        }
        if !ct_eq(&s, &self.peer) {
            zeroize_bytes(&mut c);
            return Err(Error::WrongPeer);
        }
        let h = mix(&h, &msg[40..88]);
        let Some(dh_ss) = self.static_dh.as_ref() else {
            zeroize_bytes(&mut c);
            return Err(Error::Authentication);
        };
        let [c_next, mut k] = kdf::<2>(&c, dh_ss);
        zeroize_bytes(&mut c);
        c = c_next;
        let mut t = [0u8; 12];
        t.copy_from_slice(&msg[88..100]);
        let tag_t: [u8; 16] = msg[100..116].try_into().unwrap();
        let res_t = open_in_place(&k, 0, &mut t, &tag_t, &h);
        zeroize_bytes(&mut k);
        if let Err(e) = res_t {
            zeroize_bytes(&mut c);
            return Err(e);
        }
        // TAI64N compares as big-endian bytes; an old or repeated one is a replay.
        if t <= self.last_timestamp {
            zeroize_bytes(&mut c);
            return Err(Error::Replay);
        }
        self.last_timestamp = t;
        let h = mix(&h, &msg[88..116]);
        let theirs = u32::from_le_bytes(msg[4..8].try_into().unwrap());
        // Our half.
        let mut eph = [0u8; 32];
        fresh(&mut eph);
        let mut idx = [0u8; 4];
        fresh(&mut idx);
        let ours = u32::from_le_bytes(idx);
        let e_r = public_key(&eph);
        let mut out = [0u8; RESPONSE_BYTES];
        out[0] = 2;
        out[4..8].copy_from_slice(&ours.to_le_bytes());
        out[8..12].copy_from_slice(&theirs.to_le_bytes());
        out[12..44].copy_from_slice(&e_r);
        let [c_next] = kdf::<1>(&c, &e_r);
        zeroize_bytes(&mut c);
        c = c_next;
        let h = mix(&h, &e_r);
        let mut dh_ee = match dh(&eph, &e_i) {
            Ok(v) => v,
            Err(e) => {
                zeroize_bytes(&mut eph);
                zeroize_bytes(&mut c);
                return Err(e);
            }
        };
        let [c_next] = kdf::<1>(&c, &dh_ee);
        zeroize_bytes(&mut dh_ee);
        zeroize_bytes(&mut c);
        c = c_next;
        let mut dh_es = match dh(&eph, &self.peer) {
            Ok(v) => v,
            Err(e) => {
                zeroize_bytes(&mut eph);
                zeroize_bytes(&mut c);
                return Err(e);
            }
        };
        zeroize_bytes(&mut eph);
        let [c_next] = kdf::<1>(&c, &dh_es);
        zeroize_bytes(&mut dh_es);
        zeroize_bytes(&mut c);
        c = c_next;
        let [mut c_final, mut tau, mut k] = kdf::<3>(&c, &self.psk);
        zeroize_bytes(&mut c);
        let h = mix(&h, &tau);
        zeroize_bytes(&mut tau);
        let empty_tag = seal_in_place(&k, 0, &mut [], &h).expect("empty plaintext");
        zeroize_bytes(&mut k);
        out[44..60].copy_from_slice(&empty_tag);
        let _ = self.macs(&mut out, now);
        let [recv, send] = kdf::<2>(&c_final, &[]);
        zeroize_bytes(&mut c_final);
        // Stage the responder session in `next` so an active `current` session keeps
        // carrying traffic with zero blackout until the initiator's first data confirms it.
        self.next = Some(Session::new(ours, theirs, send, recv, now, false, false));
        self.last_sent = now;
        self.last_received = now;
        Ok(Received::Reply(out.to_vec()))
    }

    fn complete(&mut self, now: u64, msg: &[u8]) -> Result<Received, Error> {
        self.check_mac1(msg)?;
        let p = self.pending.as_ref().ok_or(Error::UnknownIndex)?;
        if u32::from_le_bytes(msg[8..12].try_into().unwrap()) != p.index {
            return Err(Error::UnknownIndex);
        }
        let e_r: [u8; 32] = msg[12..44].try_into().unwrap();
        let [mut c] = kdf::<1>(&p.chain, &e_r);
        let h = mix(&p.hash, &e_r);
        let mut dh_ee = match dh(&p.ephemeral, &e_r) {
            Ok(v) => v,
            Err(e) => {
                zeroize_bytes(&mut c);
                return Err(e);
            }
        };
        let [c_next] = kdf::<1>(&c, &dh_ee);
        zeroize_bytes(&mut dh_ee);
        zeroize_bytes(&mut c);
        c = c_next;
        let mut dh_se = match dh(&self.private, &e_r) {
            Ok(v) => v,
            Err(e) => {
                zeroize_bytes(&mut c);
                return Err(e);
            }
        };
        let [c_next] = kdf::<1>(&c, &dh_se);
        zeroize_bytes(&mut dh_se);
        zeroize_bytes(&mut c);
        c = c_next;
        let [mut c_final, mut tau, mut k] = kdf::<3>(&c, &self.psk);
        zeroize_bytes(&mut c);
        let h = mix(&h, &tau);
        zeroize_bytes(&mut tau);
        let tag: [u8; 16] = msg[44..60].try_into().unwrap();
        let open_res = open_in_place(&k, 0, &mut [], &tag, &h);
        zeroize_bytes(&mut k);
        if let Err(e) = open_res {
            zeroize_bytes(&mut c_final);
            return Err(e);
        }
        let [send, recv] = kdf::<2>(&c_final, &[]);
        zeroize_bytes(&mut c_final);
        let theirs = u32::from_le_bytes(msg[4..8].try_into().unwrap());
        let ours = p.index;
        self.pending = None;
        self.attempt_began = None;
        self.previous = self.current.take();
        self.current = Some(Session::new(ours, theirs, send, recv, now, true, true));
        self.last_received = now;
        // A keepalive confirms the session to the responder, which may not send before.
        let k = self.send(now, &[])?;
        Ok(Received::Reply(k))
    }

    fn take_cookie(&mut self, now: u64, msg: &[u8]) -> Result<Received, Error> {
        let p = self.pending.as_ref().ok_or(Error::UnknownIndex)?;
        if u32::from_le_bytes(msg[4..8].try_into().unwrap()) != p.index {
            return Err(Error::UnknownIndex);
        }
        let mut c: [u8; 16] = msg[32..48].try_into().unwrap();
        let tag: [u8; 16] = msg[48..64].try_into().unwrap();
        self.peer_cookie_cipher
            .decrypt_in_place_detached(msg[8..32].into(), &p.mac1, &mut c, (&tag).into())
            .map_err(|_| Error::Authentication)?;
        if let Some((ref mut old, _)) = self.cookie {
            zeroize_bytes(old);
        }
        self.cookie = Some((c, now));
        Ok(Received::Cookie)
    }

    /// A cookie reply for an initiation we won't process now (under load). `secret`
    /// is the responder's rotating secret, `source` the initiator's address and port
    /// bytes, `nonce` 24 random bytes.
    pub fn cookie_reply(
        &self,
        initiation: &[u8],
        secret: &[u8; 32],
        source: &[u8],
        nonce: [u8; 24],
    ) -> Result<[u8; COOKIE_BYTES], Error> {
        if initiation.len() != INITIATION_BYTES {
            return Err(Error::Malformed);
        }
        self.check_mac1(initiation)?;
        let mut c = mac(secret, source);
        let mut out = [0u8; COOKIE_BYTES];
        out[0] = 3;
        out[4..8].copy_from_slice(&initiation[4..8]);
        out[8..32].copy_from_slice(&nonce);
        let tag = self
            .our_cookie_cipher
            .encrypt_in_place_detached(
                (&nonce).into(),
                &initiation[INITIATION_BYTES - 32..INITIATION_BYTES - 16],
                &mut c,
            )
            .map_err(|_| Error::Malformed)?;
        out[32..48].copy_from_slice(&c);
        out[48..64].copy_from_slice(&tag);
        zeroize_bytes(&mut c);
        Ok(out)
    }

    /// Shared core for decrypting transport ciphertext already copied into `dst` (of exact length `ct_len`).
    #[inline]
    pub(crate) fn open_copied_ciphertext(
        &mut self,
        now: u64,
        msg: &[u8],
        dst: &mut [u8],
    ) -> Result<Option<usize>, Error> {
        let ct_len = dst.len();
        let index = u32::from_le_bytes(msg[4..8].try_into().unwrap());
        let counter = u64::from_le_bytes(msg[8..16].try_into().unwrap());
        let reject_time = self.rekey_policy.reject_after_time.min(REJECT_AFTER_TIME);
        let reject_msgs = self.rekey_policy.reject_after_messages.min(REJECT_AFTER_MESSAGES);
        let is_next = self.next.as_ref().is_some_and(|s| s.ours == index);
        {
            let s = if is_next {
                self.next.as_mut().unwrap()
            } else {
                match (&mut self.current, &mut self.previous) {
                    (Some(s), _) if s.ours == index => s,
                    (_, Some(s)) if s.ours == index => s,
                    _ => return Err(Error::UnknownIndex),
                }
            };
            if now.saturating_sub(s.born) >= reject_time {
                return Err(Error::NoSession);
            }
            if !s.window.check(counter, reject_msgs) {
                return Err(Error::Replay);
            }
            let tag = &msg[DATA_HEADER + ct_len..];
            if s.recv_cipher
                .decrypt_in_place_detached(&nonce(counter).into(), &[], dst, tag.into())
                .is_err()
            {
                dst.fill(0);
                return Err(Error::Authentication);
            }
            s.window.set(counter);
            // The initiator's first data confirms the keys to us, the responder.
            s.confirmed = true;
        }
        if is_next {
            self.previous = self.current.take();
            self.current = self.next.take();
        }
        self.last_received = now;
        if ct_len == 0 {
            return Ok(None);
        }
        let len = match validate_inner_ip_len(dst) {
            Ok(l) => l,
            Err(e) => {
                dst.fill(0);
                return Err(e);
            }
        };
        if let Some(allowed) = &self.allowed_ips {
            let (src, _dst) = match extract_ip_addrs(&dst[..len]) {
                Ok(pair) => pair,
                Err(_) => {
                    dst.fill(0);
                    return Err(Error::Malformed);
                }
            };
            if !allowed.allows(src) {
                dst.fill(0);
                return Err(Error::AllowedIpDenied);
            }
        }
        Ok(Some(len))
    }

    fn data(&mut self, now: u64, msg: &[u8]) -> Result<Received, Error> {
        if msg.len() < DATA_HEADER + 16 {
            return Err(Error::Malformed);
        }
        let ct_len = msg.len() - DATA_HEADER - 16;
        if ct_len == 0 {
            self.open_copied_ciphertext(now, msg, &mut [])?;
            return Ok(Received::Keepalive);
        }
        let mut plain = Vec::with_capacity(ct_len);
        plain.extend_from_slice(&msg[DATA_HEADER..DATA_HEADER + ct_len]);
        match self.open_copied_ciphertext(now, msg, &mut plain)? {
            None => Ok(Received::Keepalive),
            Some(len) => {
                plain.truncate(len);
                Ok(Received::Packet(plain))
            }
        }
    }

    /// What the timers want now. Call every so often (each second is plenty).
    pub fn tick(&mut self, now: u64) -> Option<Due> {
        let reject_time = self.rekey_policy.reject_after_time.min(REJECT_AFTER_TIME);
        if self
            .previous
            .as_ref()
            .is_some_and(|s| now.saturating_sub(s.born) >= reject_time)
        {
            self.previous = None;
        }
        if self
            .next
            .as_ref()
            .is_some_and(|s| now.saturating_sub(s.born) >= reject_time)
        {
            self.next = None;
        }
        if self
            .current
            .as_ref()
            .is_some_and(|s| now.saturating_sub(s.born) >= reject_time)
        {
            self.current = None;
        }
        if self
            .cookie
            .is_some_and(|(_, at)| now.saturating_sub(at) >= COOKIE_LIFETIME)
        {
            if let Some((ref mut c, _)) = self.cookie {
                zeroize_bytes(c);
            }
            self.cookie = None;
        }
        if let Some(began) = self.attempt_began {
            if now.saturating_sub(began) >= REKEY_ATTEMPT_TIME {
                self.attempt_began = None;
                self.pending = None;
                return Some(Due::GiveUp);
            }
            if self
                .pending
                .as_ref()
                .is_some_and(|p| now.saturating_sub(p.sent_at) >= REKEY_TIMEOUT)
            {
                return Some(Due::Handshake);
            }
            if self.pending.is_some() {
                return None;
            }
        }
        let s = self.current.as_ref()?;
        let age = now.saturating_sub(s.born);
        // Renew keys before they exceed time or message ceilings.
        if (s.initiator
            && (age >= self.rekey_policy.rekey_after_time
                || s.counter >= self.rekey_policy.rekey_after_messages))
            || (!s.initiator && s.confirmed && s.counter >= self.rekey_policy.rekey_after_messages)
        {
            return Some(Due::Handshake);
        }
        let confirmed = s.initiator || s.confirmed;
        // Data came but nothing went back for a while: tell the peer we're alive.
        let idle_reply = self.last_received > self.last_sent
            && now.saturating_sub(self.last_received) >= KEEPALIVE_TIMEOUT;
        let persistent = self
            .persistent_keepalive
            .is_some_and(|p| now.saturating_sub(self.last_sent) >= p);
        if confirmed && (idle_reply || persistent) {
            return self.send(now, &[]).ok().map(Due::Keepalive);
        }
        None
    }
}

/// TAI64N for `unix_seconds` and `nanos`: what `initiate` wants as its timestamp.
pub fn tai64n(unix_seconds: u64, nanos: u32) -> [u8; 12] {
    let mut t = [0u8; 12];
    t[..8].copy_from_slice(&(0x4000_0000_0000_000a_u64.saturating_add(unix_seconds)).to_be_bytes());
    t[8..].copy_from_slice(&nanos.to_be_bytes());
    t
}

#[cfg(test)]
mod tests;
