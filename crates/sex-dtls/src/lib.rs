// SPDX-License-Identifier: GPL-3.0-only
//! DTLS 1.2 (RFC 6347) the way WebRTC uses it: both sides hold self-signed certificates
//! checked against the SDP fingerprint, the handshake negotiates SRTP keys (RFC 5764), and
//! the same association carries SCTP data channels as application data.
//!
//! No I/O. Datagrams go in with `handle_datagram`, come out of `poll_transmit`; the caller
//! keeps time and calls `handle_timeout` at `poll_timeout`. Randomness comes from a seed.
//!
//! Cipher suite TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256 on P-256, extended master secret
//! (RFC 7627) required. Flights are retransmitted with a doubling timer and fragmented to
//! the MTU; fragments are reassembled in any order; epoch 1 records pass a 64-record replay
//! window. RSA certificates are not supported (browsers send ECDSA ones for WebRTC).
#![cfg_attr(not(test), no_std)]
extern crate alloc;

mod cert;

pub use cert::{public_key, Certificate, Fingerprint};
pub use sex_srtp::Profile as SrtpProfile;

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes128Gcm, Nonce, Tag};
use alloc::collections::{BTreeMap, VecDeque};
use alloc::vec::Vec;
use hmac::{Hmac, Mac};
use p256::ecdh::EphemeralSecret;
use p256::ecdsa::signature::hazmat::{PrehashSigner, PrehashVerifier};
use p256::ecdsa::{Signature, VerifyingKey};
use p256::elliptic_curve::sec1::ToEncodedPoint;
use p256::PublicKey;
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

pub const DTLS12: u16 = 0xfefd;
const DTLS10: u16 = 0xfeff;
pub const TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256: u16 = 0xc02b;
const SECP256R1: u16 = 23;
const ECDSA_SHA256: u16 = 0x0403;

const CT_CCS: u8 = 20;
const CT_ALERT: u8 = 21;
const CT_HANDSHAKE: u8 = 22;
const CT_APP: u8 = 23;

const HT_CLIENT_HELLO: u8 = 1;
const HT_SERVER_HELLO: u8 = 2;
const HT_HELLO_VERIFY: u8 = 3;
const HT_CERTIFICATE: u8 = 11;
const HT_SERVER_KEY_EXCHANGE: u8 = 12;
const HT_CERTIFICATE_REQUEST: u8 = 13;
const HT_SERVER_HELLO_DONE: u8 = 14;
const HT_CERTIFICATE_VERIFY: u8 = 15;
const HT_CLIENT_KEY_EXCHANGE: u8 = 16;
const HT_FINISHED: u8 = 20;

const EXT_SUPPORTED_GROUPS: u16 = 10;
const EXT_POINT_FORMATS: u16 = 11;
const EXT_SIGNATURE_ALGORITHMS: u16 = 13;
const EXT_USE_SRTP: u16 = 14;
const EXT_EMS: u16 = 23;
const EXT_RENEGOTIATION_INFO: u16 = 0xff01;

/// Alert descriptions we send or name.
pub mod alert {
    pub const CLOSE_NOTIFY: u8 = 0;
    pub const UNEXPECTED_MESSAGE: u8 = 10;
    pub const HANDSHAKE_FAILURE: u8 = 40;
    pub const BAD_CERTIFICATE: u8 = 42;
    pub const UNSUPPORTED_CERTIFICATE: u8 = 43;
    pub const ILLEGAL_PARAMETER: u8 = 47;
    pub const DECODE_ERROR: u8 = 50;
    pub const DECRYPT_ERROR: u8 = 51;
    pub const INSUFFICIENT_SECURITY: u8 = 71;
}

const RECORD_HEADER: usize = 13;
const HS_HEADER: usize = 12;
const GCM_OVERHEAD: usize = 8 + 16;
const MAX_RECORD_PLAIN: usize = 16384;
const MAX_RECORD_CIPHER: usize = MAX_RECORD_PLAIN + GCM_OVERHEAD;
const MAX_MESSAGE: usize = 16384;
const MAX_PARTIAL_WINDOW: u16 = 6;
const MAX_PARTIAL_MSGS: usize = 6;
const MAX_PARTIAL_BYTES: usize = 32 * 1024;
const MAX_PARTIAL_INTERVALS: usize = 64;
const MAX_PARTIAL_FRAGS: usize = 256;
const MAX_FUTURE_RECORDS: usize = 16;
const MAX_FUTURE_BYTES: usize = 32 * 1024;
const MAX_RETRANSMITS: u32 = 8;
const MAX_FLIGHT_RESENDS: u32 = 32;
const MAX_HVR_COUNT: u8 = 2;
const MAX_RSEQ: u64 = (1u64 << 48) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Client,
    Server,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A handshake message did not parse.
    Decode,
    /// A message arrived that the handshake does not allow here.
    Unexpected,
    /// The peer's certificate does not match the SDP fingerprint.
    Fingerprint,
    /// The peer's certificate is not P-256 ECDSA.
    UnsupportedCertificate,
    /// A signature or Finished did not verify.
    Verify,
    /// No cipher suite, group, signature or extended master secret in common.
    Negotiation,
    /// No SRTP profile in common.
    NoSrtpProfile,
    /// The peer sent a fatal alert.
    Alert(u8),
    /// Flights went unanswered.
    Timeout,
    /// Not connected, or closed.
    NotConnected,
    /// Application data over the record size.
    TooLarge,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// Handshake done; keys can be exported.
    Connected,
    /// Application data (SCTP for data channels).
    Data(Vec<u8>),
    /// The peer sent close_notify.
    Closed,
}

#[derive(Clone)]
pub struct Config {
    pub role: Role,
    pub certificate: Certificate,
    /// The peer's fingerprint from the remote SDP.
    pub remote_fingerprint: Fingerprint,
    /// SRTP profiles we accept, most wanted first. Empty: no use_srtp (data channels only).
    pub srtp_profiles: Vec<SrtpProfile>,
    /// Largest datagram we send.
    pub mtu: usize,
    /// Server: answer a first ClientHello with a HelloVerifyRequest cookie.
    pub hello_verify: bool,
    /// First retransmission timeout; it doubles up to `max_rto_ms`.
    pub initial_rto_ms: u64,
    pub max_rto_ms: u64,
}

impl Config {
    pub fn new(role: Role, certificate: Certificate, remote_fingerprint: Fingerprint) -> Config {
        Config {
            role,
            certificate,
            remote_fingerprint,
            srtp_profiles: Vec::from([SrtpProfile::AeadAes128Gcm, SrtpProfile::Aes128CmHmacSha1_80]),
            mtu: 1200,
            hello_verify: false,
            initial_rto_ms: 1000,
            max_rto_ms: 60_000,
        }
    }
}

/// SRTP master keys from the handshake (RFC 5764 4.2), as this side uses them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SrtpKeys {
    pub profile: SrtpProfile,
    pub local_key: Vec<u8>,
    pub local_salt: Vec<u8>,
    pub remote_key: Vec<u8>,
    pub remote_salt: Vec<u8>,
}

impl SrtpKeys {
    /// (protect, unprotect) contexts.
    pub fn contexts(&self) -> (sex_srtp::Context, sex_srtp::Context) {
        let tx = sex_srtp::Context::new(self.profile, &self.local_key, &self.local_salt).unwrap();
        let rx = sex_srtp::Context::new(self.profile, &self.remote_key, &self.remote_salt).unwrap();
        (tx, rx)
    }
}

/// TLS 1.2 PRF, P_SHA256 (RFC 5246 5).
pub fn prf(secret: &[u8], label: &[u8], seed: &[u8], out: &mut [u8]) {
    if out.is_empty() {
        return;
    }
    let mac = <Hmac<Sha256> as Mac>::new_from_slice(secret).unwrap();
    let mut a = {
        let mut m = mac.clone();
        m.update(label);
        m.update(seed);
        m.finalize().into_bytes()
    };
    let mut chunks = out.chunks_mut(32).peekable();
    while let Some(chunk) = chunks.next() {
        let mut m = mac.clone();
        m.update(&a);
        m.update(label);
        m.update(seed);
        let b = m.finalize().into_bytes();
        chunk.copy_from_slice(&b[..chunk.len()]);
        if chunks.peek().is_some() {
            let mut m = mac.clone();
            m.update(&a);
            a = m.finalize().into_bytes();
        }
    }
}

/// AES-128-GCM record protection (RFC 5288): 4-byte implicit salt, 8-byte explicit nonce.
struct Cipher {
    aead: Aes128Gcm,
    iv: [u8; 4],
}

impl Cipher {
    fn new(key: &[u8], iv: &[u8]) -> Cipher {
        Cipher { aead: Aes128Gcm::new_from_slice(key).unwrap(), iv: iv.try_into().unwrap() }
    }
    #[inline]
    fn aad(seq: u64, ct: u8, len: usize) -> [u8; 13] {
        let mut a = [0u8; 13];
        a[..8].copy_from_slice(&seq.to_be_bytes());
        a[8] = ct;
        a[9..11].copy_from_slice(&DTLS12.to_be_bytes());
        a[11..].copy_from_slice(&(len as u16).to_be_bytes());
        a
    }
    /// Append a complete encrypted DTLS 1.2 record (header + explicit nonce + ciphertext + tag)
    /// directly into `dst` with a single copy and in-place AES-GCM seal.
    /// `seq` here is `epoch << 48 | sequence number`.
    #[inline]
    fn seal_record_into(&self, seq: u64, ct: u8, hs_hdr: Option<&[u8; HS_HEADER]>, plain: &[u8], dst: &mut Vec<u8>) -> bool {
        let plain_len = plain.len() + if hs_hdr.is_some() { HS_HEADER } else { 0 };
        let payload_len = plain_len + GCM_OVERHEAD;
        if payload_len > u16::MAX as usize {
            return false;
        }
        let seq_be = seq.to_be_bytes();
        let mut nonce = [0u8; 12];
        nonce[..4].copy_from_slice(&self.iv);
        nonce[4..].copy_from_slice(&seq_be);
        dst.reserve(RECORD_HEADER + payload_len);
        let mut rh = [0u8; RECORD_HEADER];
        rh[0] = ct;
        rh[1..3].copy_from_slice(&DTLS12.to_be_bytes());
        rh[3..11].copy_from_slice(&seq_be);
        rh[11..13].copy_from_slice(&(payload_len as u16).to_be_bytes());
        dst.extend_from_slice(&rh);
        dst.extend_from_slice(&seq_be);
        let plain_start = dst.len();
        if let Some(h) = hs_hdr {
            dst.extend_from_slice(h);
        }
        dst.extend_from_slice(plain);
        let tag = self
            .aead
            .encrypt_in_place_detached(
                Nonce::from_slice(&nonce),
                &Self::aad(seq, ct, plain_len),
                &mut dst[plain_start..],
            )
            .unwrap();
        dst.extend_from_slice(&tag);
        true
    }
    /// Decrypt a DTLS 1.2 record payload into `out` (reusing `out`'s allocation).
    #[inline]
    fn open_into(&self, seq: u64, ct: u8, payload: &[u8], out: &mut Vec<u8>) -> bool {
        if payload.len() < GCM_OVERHEAD || payload.len() > MAX_RECORD_CIPHER {
            return false;
        }
        let mut nonce = [0u8; 12];
        nonce[..4].copy_from_slice(&self.iv);
        nonce[4..].copy_from_slice(&payload[..8]);
        let n = payload.len() - GCM_OVERHEAD;
        out.clear();
        out.extend_from_slice(&payload[8..8 + n]);
        if self
            .aead
            .decrypt_in_place_detached(
                Nonce::from_slice(&nonce),
                &Self::aad(seq, ct, n),
                out,
                Tag::from_slice(&payload[8 + n..]),
            )
            .is_err()
        {
            out.clear();
            return false;
        }
        true
    }
    #[inline]
    fn open(&self, seq: u64, ct: u8, payload: &[u8]) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        self.open_into(seq, ct, payload, &mut out).then_some(out)
    }
}

/// 64-record replay window over one epoch's sequence numbers (RFC 6347 4.1.2.6).
#[derive(Default, Clone, Copy)]
struct Window {
    top: u64,
    bits: u64,
    any: bool,
}

impl Window {
    fn check(&self, s: u64) -> bool {
        !self.any || s > self.top || (self.top - s < 64 && self.bits & (1 << (self.top - s)) == 0)
    }
    fn accept(&mut self, s: u64) {
        if !self.any {
            *self = Window { top: s, bits: 1, any: true };
        } else if s > self.top {
            let d = s - self.top;
            self.bits = if d >= 64 { 0 } else { self.bits << d } | 1;
            self.top = s;
        } else if self.top - s < 64 {
            self.bits |= 1 << (self.top - s);
        }
    }
}

/// A handshake message being reassembled from fragments.
struct Partial {
    ty: u8,
    body: Vec<u8>,
    have: Vec<(usize, usize)>,
    frags: usize,
}

impl Partial {
    fn add(&mut self, off: usize, data: &[u8]) -> bool {
        let Some(end) = off.checked_add(data.len()) else {
            return false;
        };
        if end > self.body.len() {
            return false;
        }
        if data.is_empty() {
            return self.body.is_empty() && off == 0;
        }
        // Check coverage and overlapping byte conflicts in a single sorted scan.
        let mut insert_at = self.have.len();
        for (idx, &(a, b)) in self.have.iter().enumerate() {
            if a <= off && end <= b {
                // Already covered duplicate fragment: ignore without burning fragment budget.
                return false;
            }
            if insert_at == self.have.len() && off < a {
                insert_at = idx;
            }
            let lo = off.max(a);
            let hi = end.min(b);
            if lo < hi && self.body[lo..hi] != data[lo - off..hi - off] {
                return false;
            }
        }
        if self.frags >= MAX_PARTIAL_FRAGS {
            return false;
        }
        // Compute merged interval count before mutating `self.have` so MAX_PARTIAL_INTERVALS is exact.
        let merges_left = insert_at > 0 && off <= self.have[insert_at - 1].1;
        let mut merge_end = insert_at;
        while merge_end < self.have.len() && self.have[merge_end].0 <= end {
            merge_end += 1;
        }
        let absorbed = merge_end - insert_at;
        let new_len = self.have.len() + 1 - absorbed - usize::from(merges_left);
        if new_len > MAX_PARTIAL_INTERVALS {
            return false;
        }
        // Mutate `self.have` in place with zero extra Vec allocation.
        let mut merged_lo = off;
        let mut merged_hi = end;
        let mut first_idx = insert_at;
        if merges_left {
            first_idx -= 1;
            merged_lo = self.have[first_idx].0;
            merged_hi = merged_hi.max(self.have[first_idx].1);
        }
        if absorbed > 0 {
            merged_hi = merged_hi.max(self.have[merge_end - 1].1);
        }
        if first_idx < merge_end {
            self.have[first_idx] = (merged_lo, merged_hi);
            let remove_count = merge_end - first_idx - 1;
            if remove_count > 0 {
                let tail_start = merge_end;
                let tail_len = self.have.len() - tail_start;
                self.have.copy_within(tail_start.., first_idx + 1);
                self.have.truncate(first_idx + 1 + tail_len);
            }
        } else {
            self.have.insert(first_idx, (merged_lo, merged_hi));
        }
        self.body[off..end].copy_from_slice(data);
        self.frags += 1;
        true
    }
    fn done(&self) -> bool {
        self.body.is_empty() || self.have == [(0, self.body.len())]
    }
}

fn max_hs_len(ty: u8) -> Option<usize> {
    match ty {
        HT_CLIENT_HELLO | HT_SERVER_HELLO => Some(4096),
        HT_HELLO_VERIFY => Some(512),
        HT_CERTIFICATE => Some(MAX_MESSAGE),
        HT_SERVER_KEY_EXCHANGE => Some(1024),
        HT_CERTIFICATE_REQUEST => Some(4096),
        HT_SERVER_HELLO_DONE => Some(0),
        HT_CERTIFICATE_VERIFY => Some(512),
        HT_CLIENT_KEY_EXCHANGE => Some(512),
        HT_FINISHED => Some(12),
        _ => None,
    }
}

enum RecordBody<'a> {
    Plain(&'a [u8]),
    Decrypted(Vec<u8>),
}

impl<'a> RecordBody<'a> {
    fn as_slice(&self) -> &[u8] {
        match self {
            RecordBody::Plain(s) => s,
            RecordBody::Decrypted(v) => v,
        }
    }
}

/// One message of a flight we may have to send again.
#[derive(Clone)]
enum Out {
    Hs { epoch: u16, ty: u8, seq: u16, body: Vec<u8> },
    Ccs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum St {
    Idle,
    CHello,
    CCert,
    CKeyExchange,
    CCertReqOrDone,
    CDone,
    CCcs,
    CFinished,
    SHello,
    SCert,
    SKeyExchange,
    SVerify,
    SCcs,
    SFinished,
    Connected,
    Closed,
    Failed,
}

/// A DTLS 1.2 association with one peer.
pub struct Dtls {
    cfg: Config,
    rng: ChaCha20Rng,
    st: St,
    client_random: [u8; 32],
    server_random: [u8; 32],
    cookie: Vec<u8>,
    cookie_mac: Hmac<Sha256>,
    ecdh: Option<EphemeralSecret>,
    peer_ecdh: Option<PublicKey>,
    peer_key: Option<VerifyingKey>,
    cert_requested: bool,
    profile: Option<SrtpProfile>,
    master: Option<[u8; 48]>,
    transcript: Sha256,
    send_seq: u16,
    recv_seq: u16,
    peer_flight_start: u16,
    partial: BTreeMap<u16, Partial>,
    partial_bytes: usize,
    write_epoch: u16,
    read_epoch: u16,
    write_rseq: [u64; 2],
    write_cipher: Option<Cipher>,
    read_cipher: Option<Cipher>,
    next_read_cipher: Option<Cipher>,
    replay: Window,
    future: Vec<Vec<u8>>,
    future_bytes: usize,
    flight: Vec<Out>,
    flight_resends: u32,
    peer_finished: [u8; 12],
    hvr_count: u8,
    timer: Option<u64>,
    rto: u64,
    retries: u32,
    out: VecDeque<Vec<u8>>,
    events: VecDeque<Event>,
    rx_scratch: Vec<u8>,
    peer_reneg: bool,
    peer_point_formats: bool,
    resend: bool,
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if self.0.len() < n {
            return Err(Error::Decode);
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, Error> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }
    fn u24(&mut self) -> Result<usize, Error> {
        let b = self.take(3)?;
        Ok((b[0] as usize) << 16 | (b[1] as usize) << 8 | b[2] as usize)
    }
    fn v8(&mut self) -> Result<&'a [u8], Error> {
        let n = self.u8()? as usize;
        self.take(n)
    }
    fn v16(&mut self) -> Result<&'a [u8], Error> {
        let n = self.u16()? as usize;
        self.take(n)
    }
    fn v24(&mut self) -> Result<&'a [u8], Error> {
        let n = self.u24()?;
        self.take(n)
    }
    fn rest(&mut self) -> &'a [u8] {
        core::mem::take(&mut self.0)
    }
}

fn put16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_be_bytes());
}
fn put24(v: &mut Vec<u8>, x: usize) {
    v.extend_from_slice(&(x as u32).to_be_bytes()[1..]);
}
fn ext(v: &mut Vec<u8>, ty: u16, body: &[u8]) {
    put16(v, ty);
    put16(v, body.len() as u16);
    v.extend_from_slice(body);
}

/// Zero-allocation parsed Hello extensions (duplicate extension types are refused per RFC 5246 7.4.1.4).
#[derive(Default)]
struct ParsedExts<'a> {
    supported_groups: Option<&'a [u8]>,
    point_formats: Option<&'a [u8]>,
    signature_algorithms: Option<&'a [u8]>,
    use_srtp: Option<&'a [u8]>,
    ems: Option<&'a [u8]>,
    renegotiation_info: Option<&'a [u8]>,
}

fn parse_exts(d: &[u8]) -> Result<ParsedExts<'_>, Error> {
    let mut r = Reader(d);
    let mut out = ParsedExts::default();
    let mut seen_inline = [0u16; 32];
    let mut seen_len = 0usize;
    let mut seen_overflow: Vec<u16> = Vec::new();
    while !r.0.is_empty() {
        let t = r.u16()?;
        if seen_inline[..seen_len].contains(&t) || seen_overflow.contains(&t) {
            return Err(Error::Decode);
        }
        if seen_len < seen_inline.len() {
            seen_inline[seen_len] = t;
            seen_len += 1;
        } else {
            seen_overflow.push(t);
        }
        let body = r.v16()?;
        match t {
            EXT_SUPPORTED_GROUPS => out.supported_groups = Some(body),
            EXT_POINT_FORMATS => out.point_formats = Some(body),
            EXT_SIGNATURE_ALGORITHMS => out.signature_algorithms = Some(body),
            EXT_USE_SRTP => out.use_srtp = Some(body),
            EXT_EMS => out.ems = Some(body),
            EXT_RENEGOTIATION_INFO => out.renegotiation_info = Some(body),
            _ => {}
        }
    }
    Ok(out)
}

fn u16_list_contains(d: &[u8], target: u16) -> Result<bool, Error> {
    let mut r = Reader(d);
    let l = r.v16()?;
    if l.len() % 2 != 0 || !r.0.is_empty() {
        return Err(Error::Decode);
    }
    let needle = target.to_be_bytes();
    Ok(l.chunks_exact(2).any(|c| c == needle))
}

fn parse_use_srtp(d: &[u8]) -> Result<(&[u8], &[u8]), Error> {
    let mut r = Reader(d);
    let l = r.v16()?;
    if l.is_empty() || l.len() % 2 != 0 {
        return Err(Error::Decode);
    }
    let mki = r.v8()?;
    if !r.0.is_empty() {
        return Err(Error::Decode);
    }
    Ok((l, mki))
}

/// use_srtp body: profile list and an empty MKI.
fn use_srtp_body(profiles: &[SrtpProfile]) -> Vec<u8> {
    let mut b = Vec::with_capacity(3 + profiles.len() * 2);
    put16(&mut b, profiles.len() as u16 * 2);
    for p in profiles {
        put16(&mut b, p.id());
    }
    b.push(0);
    b
}

/// Is this datagram DTLS? (RFC 7983 demultiplexing: first byte 20..=63.)
pub fn is_dtls(first_byte: u8) -> bool {
    (20..=63).contains(&first_byte)
}

impl Dtls {
    pub fn new(cfg: Config, seed: [u8; 32]) -> Dtls {
        let mut rng = ChaCha20Rng::from_seed(seed);
        let mut cookie_secret = [0u8; 32];
        rng.fill_bytes(&mut cookie_secret);
        let cookie_mac = <Hmac<Sha256> as Mac>::new_from_slice(&cookie_secret).unwrap();
        let st = if cfg.role == Role::Server { St::SHello } else { St::Idle };
        let rto = cfg.initial_rto_ms;
        Dtls {
            cfg,
            rng,
            st,
            client_random: [0; 32],
            server_random: [0; 32],
            cookie: Vec::new(),
            cookie_mac,
            ecdh: None,
            peer_ecdh: None,
            peer_key: None,
            cert_requested: false,
            profile: None,
            master: None,
            transcript: Sha256::new(),
            send_seq: 0,
            recv_seq: 0,
            peer_flight_start: 0,
            partial: BTreeMap::new(),
            partial_bytes: 0,
            write_epoch: 0,
            read_epoch: 0,
            write_rseq: [0; 2],
            write_cipher: None,
            read_cipher: None,
            next_read_cipher: None,
            replay: Window::default(),
            future: Vec::new(),
            future_bytes: 0,
            flight: Vec::new(),
            flight_resends: 0,
            peer_finished: [0; 12],
            hvr_count: 0,
            timer: None,
            rto,
            retries: 0,
            out: VecDeque::new(),
            events: VecDeque::new(),
            rx_scratch: Vec::new(),
            peer_reneg: false,
            peer_point_formats: false,
            resend: false,
        }
    }

    pub fn role(&self) -> Role {
        self.cfg.role
    }
    pub fn is_connected(&self) -> bool {
        self.st == St::Connected
    }
    pub fn is_closed(&self) -> bool {
        matches!(self.st, St::Closed | St::Failed)
    }
    pub fn srtp_profile(&self) -> Option<SrtpProfile> {
        self.profile
    }

    /// Client: send the first ClientHello. Server: nothing to do.
    pub fn start(&mut self, now_ms: u64) {
        if self.st != St::Idle {
            return;
        }
        self.rng.fill_bytes(&mut self.client_random);
        self.send_client_hello(now_ms);
    }

    pub fn poll_transmit(&mut self) -> Option<Vec<u8>> {
        self.out.pop_front()
    }
    pub fn poll_event(&mut self) -> Option<Event> {
        self.events.pop_front()
    }
    /// When `handle_timeout` should next be called.
    pub fn poll_timeout(&self) -> Option<u64> {
        self.timer
    }

    pub fn handle_timeout(&mut self, now_ms: u64) -> Result<(), Error> {
        match self.timer {
            Some(t) if now_ms >= t => {}
            _ => return Ok(()),
        }
        self.retries += 1;
        if self.retries > MAX_RETRANSMITS {
            self.timer = None;
            self.st = St::Failed;
            self.clear_handshake_buffers();
            return Err(Error::Timeout);
        }
        self.rto = self.rto.saturating_mul(2).min(self.cfg.max_rto_ms);
        self.timer = Some(now_ms.saturating_add(self.rto));
        self.transmit_flight();
        Ok(())
    }

    /// Frame and encrypt application data directly into caller's reusable buffer `out` (zero allocations after warmup).
    pub fn send_into(&mut self, data: &[u8], out: &mut Vec<u8>) -> Result<(), Error> {
        if self.st != St::Connected {
            return Err(Error::NotConnected);
        }
        if data.len() > MAX_RECORD_PLAIN {
            return Err(Error::TooLarge);
        }
        // Keep the final 48-bit sequence number (MAX_RSEQ) free for close_notify and never wrap.
        if self.write_rseq[1] >= MAX_RSEQ {
            return Err(Error::NotConnected);
        }
        out.clear();
        if !Self::write_record_into(
            &mut self.write_rseq,
            self.write_cipher.as_ref(),
            CT_APP,
            1,
            None,
            data,
            out,
        ) {
            return Err(Error::NotConnected);
        }
        Ok(())
    }

    /// Send application data in one record.
    pub fn send(&mut self, data: &[u8]) -> Result<(), Error> {
        let mut r = Vec::new();
        self.send_into(data, &mut r)?;
        self.out.push_back(r);
        Ok(())
    }

    /// Send close_notify. Keys stay exportable.
    pub fn close(&mut self) {
        if !self.is_closed() {
            self.alert(1, alert::CLOSE_NOTIFY);
            self.st = St::Closed;
            self.timer = None;
            self.clear_handshake_buffers();
        }
    }

    /// RFC 5705 exporter without context, after the handshake.
    pub fn export_keying_material(&self, label: &[u8], len: usize) -> Option<Vec<u8>> {
        if self.st != St::Connected && self.st != St::Closed {
            return None;
        }
        let master = self.master.as_ref()?;
        let mut seed = [0u8; 64];
        seed[..32].copy_from_slice(&self.client_random);
        seed[32..].copy_from_slice(&self.server_random);
        let mut out = alloc::vec![0u8; len];
        prf(master, label, &seed, &mut out);
        Some(out)
    }

    /// The SRTP master keys and salts (RFC 5764 4.2), local first.
    pub fn srtp_keys(&self) -> Option<SrtpKeys> {
        let p = self.profile?;
        let (k, s) = (p.key_len(), p.salt_len());
        let m = self.export_keying_material(b"EXTRACTOR-dtls_srtp", 2 * (k + s))?;
        let (ck, sk, cs, ss) = (&m[..k], &m[k..2 * k], &m[2 * k..2 * k + s], &m[2 * k + s..]);
        let (lk, ls, rk, rs) = match self.cfg.role {
            Role::Client => (ck, cs, sk, ss),
            Role::Server => (sk, ss, ck, cs),
        };
        Some(SrtpKeys {
            profile: p,
            local_key: lk.into(),
            local_salt: ls.into(),
            remote_key: rk.into(),
            remote_salt: rs.into(),
        })
    }

    // ---- records ----

    fn clear_partial(&mut self) {
        self.partial.clear();
        self.partial_bytes = 0;
    }

    fn clear_handshake_buffers(&mut self) {
        self.clear_partial();
        self.future.clear();
        self.future_bytes = 0;
        self.flight.clear();
        self.transcript = Sha256::new();
    }

    #[inline]
    fn write_record_into(
        write_rseq: &mut [u64; 2],
        write_cipher: Option<&Cipher>,
        ct: u8,
        epoch: u16,
        hs_hdr: Option<&[u8; HS_HEADER]>,
        body: &[u8],
        dst: &mut Vec<u8>,
    ) -> bool {
        let e = epoch as usize;
        if e >= write_rseq.len() || write_rseq[e] > MAX_RSEQ {
            return false;
        }
        let seq = (epoch as u64) << 48 | write_rseq[e];
        let ok = if epoch == 0 {
            let payload_len = body.len() + if hs_hdr.is_some() { HS_HEADER } else { 0 };
            if payload_len > u16::MAX as usize {
                return false;
            }
            dst.reserve(RECORD_HEADER + payload_len);
            let mut rh = [0u8; RECORD_HEADER];
            rh[0] = ct;
            rh[1..3].copy_from_slice(&DTLS12.to_be_bytes());
            rh[3..11].copy_from_slice(&seq.to_be_bytes());
            rh[11..13].copy_from_slice(&(payload_len as u16).to_be_bytes());
            dst.extend_from_slice(&rh);
            if let Some(h) = hs_hdr {
                dst.extend_from_slice(h);
            }
            dst.extend_from_slice(body);
            true
        } else {
            let Some(cipher) = write_cipher else {
                return false;
            };
            cipher.seal_record_into(seq, ct, hs_hdr, body, dst)
        };
        if ok {
            write_rseq[e] += 1;
        }
        ok
    }

    fn alert(&mut self, level: u8, desc: u8) {
        let mut r = Vec::new();
        if Self::write_record_into(
            &mut self.write_rseq,
            self.write_cipher.as_ref(),
            CT_ALERT,
            self.write_epoch,
            None,
            &[level, desc],
            &mut r,
        ) {
            self.out.push_back(r);
        }
    }

    fn fail(&mut self, e: Error) -> Error {
        let desc = match e {
            Error::Decode => alert::DECODE_ERROR,
            Error::Unexpected => alert::UNEXPECTED_MESSAGE,
            Error::Fingerprint => alert::BAD_CERTIFICATE,
            Error::UnsupportedCertificate => alert::UNSUPPORTED_CERTIFICATE,
            Error::Verify => alert::DECRYPT_ERROR,
            Error::NoSrtpProfile | Error::Negotiation => alert::HANDSHAKE_FAILURE,
            _ => 0,
        };
        if desc != 0 {
            self.alert(2, desc);
        }
        self.st = St::Failed;
        self.timer = None;
        self.clear_handshake_buffers();
        e
    }

    #[inline]
    fn make_hs_header(ty: u8, total_len: usize, seq: u16, off: usize, frag_len: usize) -> [u8; HS_HEADER] {
        let mut h = [0u8; HS_HEADER];
        h[0] = ty;
        let tl = (total_len as u32).to_be_bytes();
        h[1..4].copy_from_slice(&tl[1..]);
        h[4..6].copy_from_slice(&seq.to_be_bytes());
        let ob = (off as u32).to_be_bytes();
        h[6..9].copy_from_slice(&ob[1..]);
        let fl = (frag_len as u32).to_be_bytes();
        h[9..12].copy_from_slice(&fl[1..]);
        h
    }

    /// Put the current flight on the wire: fragments packed directly into MTU-sized datagrams without cloning `self.flight`.
    fn transmit_flight(&mut self) {
        let mtu = self.cfg.mtu.clamp(256, MAX_RECORD_PLAIN);
        let mut dgram: Vec<u8> = Vec::with_capacity(mtu);
        for m in &self.flight {
            match m {
                Out::Ccs => {
                    let rec_len = RECORD_HEADER + 1;
                    if !dgram.is_empty() && dgram.len() + rec_len > mtu {
                        self.out.push_back(core::mem::replace(&mut dgram, Vec::with_capacity(mtu)));
                    }
                    Self::write_record_into(
                        &mut self.write_rseq,
                        self.write_cipher.as_ref(),
                        CT_CCS,
                        0,
                        None,
                        &[1],
                        &mut dgram,
                    );
                }
                Out::Hs { epoch, ty, seq, body } => {
                    let overhead = if *epoch > 0 { GCM_OVERHEAD } else { 0 };
                    let room = mtu - RECORD_HEADER - HS_HEADER - overhead;
                    let mut off = 0usize;
                    loop {
                        let n = (body.len() - off).min(room);
                        let rec_len = RECORD_HEADER + HS_HEADER + n + overhead;
                        if !dgram.is_empty() && dgram.len() + rec_len > mtu {
                            self.out.push_back(core::mem::replace(&mut dgram, Vec::with_capacity(mtu)));
                        }
                        let hs_hdr = Self::make_hs_header(*ty, body.len(), *seq, off, n);
                        Self::write_record_into(
                            &mut self.write_rseq,
                            self.write_cipher.as_ref(),
                            CT_HANDSHAKE,
                            *epoch,
                            Some(&hs_hdr),
                            &body[off..off + n],
                            &mut dgram,
                        );
                        off += n;
                        if off >= body.len() {
                            break;
                        }
                    }
                }
            }
        }
        if !dgram.is_empty() {
            self.out.push_back(dgram);
        }
    }

    /// Start a new flight: it is sent now and again on the timer until answered.
    fn send_flight(&mut self, msgs: Vec<Out>, now_ms: u64, timed: bool) {
        self.flight = msgs;
        self.flight_resends = 0;
        self.peer_flight_start = self.recv_seq;
        self.retries = 0;
        self.rto = self.cfg.initial_rto_ms;
        self.timer = timed.then(|| now_ms.saturating_add(self.rto));
        self.transmit_flight();
    }

    /// A handshake message of ours: numbered, and added to the transcript.
    fn hs(&mut self, ty: u8, body: Vec<u8>, epoch: u16) -> Out {
        let seq = self.send_seq;
        self.send_seq = self.send_seq.saturating_add(1);
        self.add_transcript(ty, seq, &body);
        Out::Hs { epoch, ty, seq, body }
    }

    #[inline]
    fn add_transcript(&mut self, ty: u8, seq: u16, body: &[u8]) {
        let hdr = Self::make_hs_header(ty, body.len(), seq, 0, body.len());
        self.transcript.update(&hdr);
        self.transcript.update(body);
    }

    #[inline]
    fn transcript_hash(&self) -> [u8; 32] {
        self.transcript.clone().finalize().into()
    }

    fn finished(&self, label: &[u8]) -> Result<[u8; 12], Error> {
        let master = self.master.as_ref().ok_or(Error::Unexpected)?;
        let mut v = [0u8; 12];
        prf(master, label, &self.transcript_hash(), &mut v);
        Ok(v)
    }

    /// Feed one received datagram, delivering connected application data directly via `on_data`
    /// without per-packet heap allocation (handshake/close events still queue normally).
    pub fn handle_datagram_with(
        &mut self,
        now_ms: u64,
        data: &[u8],
        mut on_data: impl FnMut(&[u8]),
    ) -> Result<(), Error> {
        if matches!(self.st, St::Idle | St::Failed | St::Closed) {
            return Ok(());
        }
        self.resend = false;
        let mut d = data;
        while d.len() >= RECORD_HEADER {
            if matches!(self.st, St::Failed | St::Closed) {
                break;
            }
            let len = u16::from_be_bytes([d[11], d[12]]) as usize;
            if d.len() < RECORD_HEADER + len {
                break;
            }
            let (rec, rest) = d.split_at(RECORD_HEADER + len);
            d = rest;
            // Zero-alloc hot path for connected epoch-1 application data.
            if self.st == St::Connected
                && self.read_epoch == 1
                && rec[0] == CT_APP
                && {
                    let ver = u16::from_be_bytes([rec[1], rec[2]]);
                    ver == DTLS12 || ver == DTLS10
                }
                && u16::from_be_bytes([rec[3], rec[4]]) == 1
            {
                let mut sb = [0u8; 8];
                sb[2..].copy_from_slice(&rec[5..11]);
                let rseq = u64::from_be_bytes(sb);
                let payload = &rec[RECORD_HEADER..];
                if payload.len() >= GCM_OVERHEAD
                    && payload.len() <= MAX_RECORD_CIPHER
                    && self.replay.check(rseq)
                {
                    if let Some(cipher) = self.read_cipher.as_ref() {
                        if cipher.open_into(1 << 48 | rseq, CT_APP, payload, &mut self.rx_scratch) {
                            self.replay.accept(rseq);
                            if self.cfg.role == Role::Server {
                                self.flight.clear();
                            }
                            on_data(&self.rx_scratch);
                        }
                    }
                }
                continue;
            }
            self.handle_record(now_ms, rec)?;
        }
        if self.resend && !self.flight.is_empty() && !matches!(self.st, St::Failed | St::Closed) {
            let limit = if self.st == St::Connected { MAX_RETRANSMITS } else { MAX_FLIGHT_RESENDS };
            if self.flight_resends < limit {
                self.flight_resends += 1;
                self.transmit_flight();
            }
        }
        Ok(())
    }

    /// Feed one received datagram.
    pub fn handle_datagram(&mut self, now_ms: u64, data: &[u8]) -> Result<(), Error> {
        if matches!(self.st, St::Idle | St::Failed | St::Closed) {
            return Ok(());
        }
        self.resend = false;
        let mut d = data;
        while d.len() >= RECORD_HEADER {
            if matches!(self.st, St::Failed | St::Closed) {
                break;
            }
            let len = u16::from_be_bytes([d[11], d[12]]) as usize;
            if d.len() < RECORD_HEADER + len {
                break;
            }
            let (rec, rest) = d.split_at(RECORD_HEADER + len);
            d = rest;
            self.handle_record(now_ms, rec)?;
        }
        if self.resend && !self.flight.is_empty() && !matches!(self.st, St::Failed | St::Closed) {
            let limit = if self.st == St::Connected { MAX_RETRANSMITS } else { MAX_FLIGHT_RESENDS };
            if self.flight_resends < limit {
                self.flight_resends += 1;
                self.transmit_flight();
            }
        }
        Ok(())
    }

    fn handle_record(&mut self, now_ms: u64, rec: &[u8]) -> Result<(), Error> {
        let ct = rec[0];
        let ver = u16::from_be_bytes([rec[1], rec[2]]);
        if ver != DTLS12 && ver != DTLS10 {
            return Ok(());
        }
        let epoch = u16::from_be_bytes([rec[3], rec[4]]);
        let mut sb = [0u8; 8];
        sb[2..].copy_from_slice(&rec[5..11]);
        let rseq = u64::from_be_bytes(sb);
        let payload = &rec[RECORD_HEADER..];
        let body = match epoch {
            // Once read_epoch == 1 (after peer's CCS), reject all unauthenticated epoch 0 records.
            0 if self.read_epoch == 0 => {
                if ct == CT_APP || payload.len() > MAX_RECORD_PLAIN {
                    return Ok(());
                }
                RecordBody::Plain(payload)
            }
            0 => return Ok(()),
            1 if self.read_epoch == 1 => {
                if payload.len() < GCM_OVERHEAD || payload.len() > MAX_RECORD_CIPHER {
                    return Ok(());
                }
                if !self.replay.check(rseq) {
                    return Ok(());
                }
                let Some(cipher) = self.read_cipher.as_ref() else {
                    return Ok(());
                };
                match cipher.open(1 << 48 | rseq, ct, payload) {
                    Some(b) => {
                        self.replay.accept(rseq);
                        RecordBody::Decrypted(b)
                    }
                    None => return Ok(()),
                }
            }
            1 => {
                // Ahead of the peer's ChangeCipherSpec: buffer only when the peer could
                // legitimately have sent epoch 1 records, under strict count & byte caps.
                let may_buffer = matches!(
                    self.st,
                    St::CCcs | St::SCert | St::SKeyExchange | St::SVerify | St::SCcs
                );
                if may_buffer
                    && payload.len() >= GCM_OVERHEAD
                    && payload.len() <= MAX_RECORD_CIPHER
                    && self.future.len() < MAX_FUTURE_RECORDS
                    && self.future_bytes.saturating_add(rec.len()) <= MAX_FUTURE_BYTES
                {
                    self.future_bytes += rec.len();
                    self.future.push(Vec::from(rec));
                }
                return Ok(());
            }
            _ => return Ok(()),
        };
        match ct {
            CT_HANDSHAKE => self.handle_handshake(now_ms, epoch, body.as_slice()),
            CT_CCS => {
                if epoch != 0 || body.as_slice() != [1] {
                    return Ok(());
                }
                if matches!(self.st, St::CCcs | St::SCcs) {
                    let Some(cipher) = self.next_read_cipher.take() else {
                        return Ok(());
                    };
                    self.read_cipher = Some(cipher);
                    self.read_epoch = 1;
                    self.clear_partial();
                    self.st = if self.st == St::CCcs { St::CFinished } else { St::SFinished };
                    self.future_bytes = 0;
                    for r in core::mem::take(&mut self.future) {
                        if matches!(self.st, St::Failed | St::Closed) {
                            break;
                        }
                        self.handle_record(now_ms, &r)?;
                    }
                }
                Ok(())
            }
            CT_ALERT => {
                let b = body.as_slice();
                if b.len() != 2 || !matches!(b[0], 1 | 2) {
                    return Ok(());
                }
                if b[1] == alert::CLOSE_NOTIFY {
                    if self.st != St::Closed {
                        self.alert(1, alert::CLOSE_NOTIFY);
                    }
                    self.st = St::Closed;
                    self.timer = None;
                    self.clear_handshake_buffers();
                    self.events.push_back(Event::Closed);
                    Ok(())
                } else if b[0] == 2 {
                    self.st = St::Failed;
                    self.timer = None;
                    self.clear_handshake_buffers();
                    Err(Error::Alert(b[1]))
                } else {
                    Ok(())
                }
            }
            CT_APP => {
                if self.st == St::Connected && epoch == 1 {
                    if self.cfg.role == Role::Server {
                        self.flight.clear();
                    }
                    if let RecordBody::Decrypted(v) = body {
                        self.events.push_back(Event::Data(v));
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn handle_handshake(&mut self, now_ms: u64, epoch: u16, body: &[u8]) -> Result<(), Error> {
        let mut r = Reader(body);
        while r.0.len() >= HS_HEADER {
            if matches!(self.st, St::Failed | St::Closed) {
                break;
            }
            let ty = r.u8()?;
            let len = r.u24()?;
            let seq = r.u16()?;
            let off = r.u24()?;
            let flen = r.u24()?;
            let frag = match r.take(flen) {
                Ok(f) => f,
                Err(_) => return Ok(()),
            };
            let Some(max_len) = max_hs_len(ty) else {
                return Ok(());
            };
            let Some(end) = off.checked_add(flen) else {
                return Ok(());
            };
            if len > max_len || end > len {
                return Ok(());
            }
            if len > 0 && flen == 0 {
                return Ok(());
            }
            // A Finished must come under epoch 1 (exact 12 bytes), everything else under epoch 0.
            if (ty == HT_FINISHED) != (epoch == 1) || (ty == HT_FINISHED && len != 12) {
                return Ok(());
            }
            // While Connected, never advance recv_seq or allocate partials.
            // A connected server only resends its final flight upon receiving an authenticated
            // epoch-1 retransmit of the client's Finished (seq == recv_seq - 1).
            if self.st == St::Connected {
                if self.cfg.role == Role::Server
                    && epoch == 1
                    && ty == HT_FINISHED
                    && !self.flight.is_empty()
                    && seq.checked_add(1) == Some(self.recv_seq)
                    && off == 0
                    && flen == 12
                    && bool::from(self.peer_finished.ct_eq(frag))
                {
                    self.resend = true;
                }
                continue;
            }
            if seq < self.recv_seq {
                // The peer sent an earlier flight again: ours was lost.
                if epoch == 0 && seq < self.peer_flight_start {
                    self.resend = true;
                }
                continue;
            }
            let max_window = match self.st {
                St::SHello | St::CFinished | St::SFinished => 1,
                _ => MAX_PARTIAL_WINDOW,
            };
            let Some(delta) = seq.checked_sub(self.recv_seq) else {
                continue;
            };
            if delta >= max_window {
                continue;
            }
            if self.st == St::SHello && ty != HT_CLIENT_HELLO {
                continue;
            }
            // Zero-alloc fast path: complete in-order unfragmented handshake message.
            if seq == self.recv_seq && off == 0 && flen == len && !self.partial.contains_key(&seq) {
                let Some(next_seq) = self.recv_seq.checked_add(1) else {
                    return Err(self.fail(Error::Unexpected));
                };
                self.recv_seq = next_seq;
                if let Err(e) = self.handle_message(now_ms, ty, seq, frag) {
                    return Err(self.fail(e));
                }
                if matches!(self.st, St::Connected | St::Failed | St::Closed) {
                    return Ok(());
                }
            } else if let Some(p) = self.partial.get_mut(&seq) {
                if p.ty != ty || p.body.len() != len {
                    continue;
                }
                if !p.add(off, frag) {
                    continue;
                }
            } else {
                if self.partial.len() >= MAX_PARTIAL_MSGS
                    || self.partial_bytes.saturating_add(len) > MAX_PARTIAL_BYTES
                {
                    continue;
                }
                let mut p = Partial { ty, body: alloc::vec![0; len], have: Vec::with_capacity(4), frags: 0 };
                if !p.add(off, frag) {
                    continue;
                }
                self.partial_bytes += len;
                self.partial.insert(seq, p);
            }
            while self.partial.get(&self.recv_seq).map_or(false, |p| p.done()) {
                let Some(p) = self.partial.remove(&self.recv_seq) else {
                    break;
                };
                self.partial_bytes = self.partial_bytes.saturating_sub(p.body.len());
                let s = self.recv_seq;
                let Some(next_seq) = self.recv_seq.checked_add(1) else {
                    return Err(self.fail(Error::Unexpected));
                };
                self.recv_seq = next_seq;
                if let Err(e) = self.handle_message(now_ms, p.ty, s, &p.body) {
                    return Err(self.fail(e));
                }
                if matches!(self.st, St::Connected | St::Failed | St::Closed) {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn handle_message(&mut self, now_ms: u64, ty: u8, seq: u16, body: &[u8]) -> Result<(), Error> {
        // Any new message from the peer answers our flight.
        self.timer = None;
        match (self.st, ty) {
            (St::CHello, HT_HELLO_VERIFY) => {
                if self.hvr_count >= MAX_HVR_COUNT {
                    return Err(Error::Unexpected);
                }
                let mut r = Reader(body);
                let ver = r.u16()?;
                if ver != DTLS12 && ver != DTLS10 {
                    return Err(Error::Negotiation);
                }
                self.cookie = r.v8()?.into();
                if !r.0.is_empty() {
                    return Err(Error::Decode);
                }
                self.hvr_count += 1;
                self.transcript = Sha256::new();
                self.send_client_hello(now_ms);
                Ok(())
            }
            (St::CHello, HT_SERVER_HELLO) => {
                self.add_transcript(ty, seq, body);
                self.on_server_hello(body)
            }
            (St::CCert, HT_CERTIFICATE) => {
                self.add_transcript(ty, seq, body);
                self.on_certificate(body)?;
                self.st = St::CKeyExchange;
                Ok(())
            }
            (St::CKeyExchange, HT_SERVER_KEY_EXCHANGE) => {
                self.add_transcript(ty, seq, body);
                self.on_server_key_exchange(body)
            }
            (St::CCertReqOrDone, HT_CERTIFICATE_REQUEST) => {
                self.add_transcript(ty, seq, body);
                let mut r = Reader(body);
                let types = r.v8()?;
                let algs = r.v16()?;
                if algs.len() % 2 != 0 {
                    return Err(Error::Decode);
                }
                let _cas = r.v16()?;
                if !r.0.is_empty() {
                    return Err(Error::Decode);
                }
                if !types.contains(&64) || !algs.chunks_exact(2).any(|c| c == ECDSA_SHA256.to_be_bytes()) {
                    return Err(Error::Negotiation);
                }
                self.cert_requested = true;
                self.st = St::CDone;
                Ok(())
            }
            (St::CCertReqOrDone | St::CDone, HT_SERVER_HELLO_DONE) => {
                self.add_transcript(ty, seq, body);
                self.send_client_flight(now_ms)
            }
            (St::CFinished, HT_FINISHED) => {
                let want = self.finished(b"server finished")?;
                if !bool::from(want.ct_eq(body)) {
                    return Err(Error::Verify);
                }
                self.add_transcript(ty, seq, body);
                self.clear_handshake_buffers();
                self.st = St::Connected;
                self.events.push_back(Event::Connected);
                Ok(())
            }
            (St::SHello, HT_CLIENT_HELLO) => self.on_client_hello(now_ms, seq, body),
            (St::SCert, HT_CERTIFICATE) => {
                self.add_transcript(ty, seq, body);
                self.on_certificate(body)?;
                self.st = St::SKeyExchange;
                Ok(())
            }
            (St::SKeyExchange, HT_CLIENT_KEY_EXCHANGE) => {
                self.add_transcript(ty, seq, body);
                let mut r = Reader(body);
                let point = r.v8()?;
                if !r.0.is_empty() {
                    return Err(Error::Decode);
                }
                self.peer_ecdh = Some(PublicKey::from_sec1_bytes(point).map_err(|_| Error::Decode)?);
                self.derive_keys()?;
                self.st = St::SVerify;
                Ok(())
            }
            (St::SVerify, HT_CERTIFICATE_VERIFY) => {
                let digest = self.transcript_hash();
                self.verify_prehash(body, &digest)?;
                self.add_transcript(ty, seq, body);
                self.st = St::SCcs;
                Ok(())
            }
            (St::SFinished, HT_FINISHED) => {
                let want = self.finished(b"client finished")?;
                if !bool::from(want.ct_eq(body)) {
                    return Err(Error::Verify);
                }
                self.peer_finished = want;
                self.add_transcript(ty, seq, body);
                let fin = self.finished(b"server finished")?;
                self.write_epoch = 1;
                let f = self.hs(HT_FINISHED, fin.into(), 1);
                self.clear_partial();
                self.future.clear();
                self.future_bytes = 0;
                self.transcript = Sha256::new();
                self.send_flight(alloc::vec![Out::Ccs, f], now_ms, false);
                self.st = St::Connected;
                self.events.push_back(Event::Connected);
                Ok(())
            }
            _ => Err(Error::Unexpected),
        }
    }

    fn send_client_hello(&mut self, now_ms: u64) {
        let mut b = Vec::with_capacity(96 + self.cookie.len());
        put16(&mut b, DTLS12);
        b.extend_from_slice(&self.client_random);
        b.push(0);
        b.push(self.cookie.len() as u8);
        b.extend_from_slice(&self.cookie);
        put16(&mut b, 2);
        put16(&mut b, TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256);
        b.extend_from_slice(&[1, 0]);
        let ext_len_at = b.len();
        put16(&mut b, 0);
        let ext_start = b.len();
        ext(&mut b, EXT_EMS, &[]);
        ext(&mut b, EXT_RENEGOTIATION_INFO, &[0]);
        ext(&mut b, EXT_SUPPORTED_GROUPS, &[0, 2, 0, SECP256R1 as u8]);
        ext(&mut b, EXT_POINT_FORMATS, &[1, 0]);
        ext(&mut b, EXT_SIGNATURE_ALGORITHMS, &[0, 2, 4, 3]);
        if !self.cfg.srtp_profiles.is_empty() {
            ext(&mut b, EXT_USE_SRTP, &use_srtp_body(&self.cfg.srtp_profiles));
        }
        let ext_len = (b.len() - ext_start) as u16;
        b[ext_len_at..ext_len_at + 2].copy_from_slice(&ext_len.to_be_bytes());
        let m = self.hs(HT_CLIENT_HELLO, b, 0);
        self.st = St::CHello;
        self.send_flight(alloc::vec![m], now_ms, true);
    }

    fn on_server_hello(&mut self, body: &[u8]) -> Result<(), Error> {
        let mut r = Reader(body);
        if r.u16()? != DTLS12 {
            return Err(Error::Negotiation);
        }
        self.server_random.copy_from_slice(r.take(32)?);
        r.v8()?;
        if r.u16()? != TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256 || r.u8()? != 0 {
            return Err(Error::Negotiation);
        }
        let exts = if r.0.is_empty() {
            ParsedExts::default()
        } else {
            let e = parse_exts(r.v16()?)?;
            if !r.0.is_empty() {
                return Err(Error::Decode);
            }
            e
        };
        if exts.ems != Some(&[][..]) {
            return Err(Error::Negotiation);
        }
        if let Some(ri) = exts.renegotiation_info {
            if ri != [0] {
                return Err(Error::Negotiation);
            }
        }
        if !self.cfg.srtp_profiles.is_empty() {
            let b = exts.use_srtp.ok_or(Error::NoSrtpProfile)?;
            let (raw_ids, mki) = parse_use_srtp(b)?;
            if !mki.is_empty() || raw_ids.len() != 2 {
                return Err(Error::NoSrtpProfile);
            }
            let id = u16::from_be_bytes([raw_ids[0], raw_ids[1]]);
            let p = SrtpProfile::from_id(id).filter(|p| self.cfg.srtp_profiles.contains(p));
            self.profile = Some(p.ok_or(Error::NoSrtpProfile)?);
        }
        self.st = St::CCert;
        Ok(())
    }

    fn on_certificate(&mut self, body: &[u8]) -> Result<(), Error> {
        let mut r = Reader(body);
        let mut list = Reader(r.v24()?);
        if !r.0.is_empty() {
            return Err(Error::Decode);
        }
        let der = list.v24().map_err(|_| Error::Fingerprint)?;
        if !Fingerprint::of(der).ct_eq(&self.cfg.remote_fingerprint) {
            return Err(Error::Fingerprint);
        }
        self.peer_key = Some(cert::public_key(der).ok_or(Error::UnsupportedCertificate)?);
        Ok(())
    }

    fn verify_prehash(&self, body: &[u8], digest: &[u8; 32]) -> Result<(), Error> {
        let mut r = Reader(body);
        if r.u16()? != ECDSA_SHA256 {
            return Err(Error::Negotiation);
        }
        let sig = Signature::from_der(r.v16()?).map_err(|_| Error::Verify)?;
        if !r.0.is_empty() {
            return Err(Error::Decode);
        }
        self.peer_key
            .as_ref()
            .ok_or(Error::Unexpected)?
            .verify_prehash(digest, &sig)
            .map_err(|_| Error::Verify)
    }

    fn ecdh_digest(&self, point: &[u8]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(&self.client_random);
        h.update(&self.server_random);
        h.update(&[3u8, 0, SECP256R1 as u8, point.len() as u8]);
        h.update(point);
        h.finalize().into()
    }

    fn on_server_key_exchange(&mut self, body: &[u8]) -> Result<(), Error> {
        let mut r = Reader(body);
        if r.u8()? != 3 || r.u16()? != SECP256R1 {
            return Err(Error::Negotiation);
        }
        let point = r.v8()?;
        let digest = self.ecdh_digest(point);
        self.verify_prehash(r.rest(), &digest)?;
        self.peer_ecdh = Some(PublicKey::from_sec1_bytes(point).map_err(|_| Error::Decode)?);
        self.st = St::CCertReqOrDone;
        Ok(())
    }

    fn certificate_body(&self) -> Vec<u8> {
        let der = &self.cfg.certificate.der;
        let mut b = Vec::with_capacity(6 + der.len());
        put24(&mut b, der.len() + 3);
        put24(&mut b, der.len());
        b.extend_from_slice(der);
        b
    }

    fn sign_prehash(&self, digest: &[u8; 32]) -> Vec<u8> {
        let sig: Signature = self.cfg.certificate.key.sign_prehash(digest).expect("P-256 prehash sign");
        let der = sig.to_der();
        let bytes = der.as_bytes();
        let mut b = Vec::with_capacity(4 + bytes.len());
        put16(&mut b, ECDSA_SHA256);
        put16(&mut b, bytes.len() as u16);
        b.extend_from_slice(bytes);
        b
    }

    fn our_point(&mut self) -> Vec<u8> {
        let s = EphemeralSecret::random(&mut self.rng);
        let p = Vec::from(s.public_key().to_encoded_point(false).as_bytes());
        self.ecdh = Some(s);
        p
    }

    /// Master secret (extended, RFC 7627: over the transcript through ClientKeyExchange)
    /// and the epoch 1 record keys.
    fn derive_keys(&mut self) -> Result<(), Error> {
        let ecdh = self.ecdh.take().ok_or(Error::Unexpected)?;
        let peer_ecdh = self.peer_ecdh.as_ref().ok_or(Error::Unexpected)?;
        let shared = ecdh.diffie_hellman(peer_ecdh);
        let mut master = [0u8; 48];
        prf(shared.raw_secret_bytes(), b"extended master secret", &self.transcript_hash(), &mut master);
        let mut seed = [0u8; 64];
        seed[..32].copy_from_slice(&self.server_random);
        seed[32..].copy_from_slice(&self.client_random);
        let mut kb = [0u8; 40];
        prf(&master, b"key expansion", &seed, &mut kb);
        let client = Cipher::new(&kb[..16], &kb[32..36]);
        let server = Cipher::new(&kb[16..32], &kb[36..40]);
        let (w, r) = match self.cfg.role {
            Role::Client => (client, server),
            Role::Server => (server, client),
        };
        self.write_cipher = Some(w);
        self.next_read_cipher = Some(r);
        self.master = Some(master);
        Ok(())
    }

    fn send_client_flight(&mut self, now_ms: u64) -> Result<(), Error> {
        let mut msgs = Vec::with_capacity(5);
        if self.cert_requested {
            let c = self.certificate_body();
            msgs.push(self.hs(HT_CERTIFICATE, c, 0));
        }
        let point = self.our_point();
        let mut cke = Vec::with_capacity(1 + point.len());
        cke.push(point.len() as u8);
        cke.extend_from_slice(&point);
        msgs.push(self.hs(HT_CLIENT_KEY_EXCHANGE, cke, 0));
        self.derive_keys()?;
        if self.cert_requested {
            let digest = self.transcript_hash();
            let sig = self.sign_prehash(&digest);
            msgs.push(self.hs(HT_CERTIFICATE_VERIFY, sig, 0));
        }
        msgs.push(Out::Ccs);
        self.write_epoch = 1;
        let fin = self.finished(b"client finished")?;
        msgs.push(self.hs(HT_FINISHED, fin.into(), 1));
        self.st = St::CCcs;
        self.send_flight(msgs, now_ms, true);
        Ok(())
    }

    #[inline]
    fn cookie_for(&self, random: &[u8]) -> [u8; 16] {
        let mut m = self.cookie_mac.clone();
        m.update(random);
        let full = m.finalize().into_bytes();
        full[..16].try_into().unwrap()
    }

    fn on_client_hello(&mut self, now_ms: u64, seq: u16, body: &[u8]) -> Result<(), Error> {
        let mut r = Reader(body);
        let ver = r.u16()?;
        if ver > DTLS12 {
            return Err(Error::Negotiation);
        }
        let random = r.take(32)?;
        r.v8()?;
        let cookie = r.v8()?;
        let suites = r.v16()?;
        if suites.is_empty() || suites.len() % 2 != 0 {
            return Err(Error::Decode);
        }
        let comp = r.v8()?;
        let exts = if r.0.is_empty() {
            ParsedExts::default()
        } else {
            let e = parse_exts(r.v16()?)?;
            if !r.0.is_empty() {
                return Err(Error::Decode);
            }
            e
        };
        if self.cfg.hello_verify {
            let want = self.cookie_for(random);
            if !bool::from(cookie.ct_eq(&want)) {
                if seq > 0 {
                    // Already issued HelloVerifyRequest for seq 0: keep recv_seq pinned at 1
                    // so bad-cookie floods cannot wrap recv_seq or lock out the real client.
                    self.recv_seq = seq;
                    return Ok(());
                }
                // Stateless: no transcript, first message of our side is number 0.
                let mut b = Vec::with_capacity(3 + want.len());
                put16(&mut b, DTLS12);
                b.push(want.len() as u8);
                b.extend_from_slice(&want);
                self.send_seq = 0;
                let m = Out::Hs { epoch: 0, ty: HT_HELLO_VERIFY, seq: 0, body: b };
                self.send_flight(alloc::vec![m], now_ms, false);
                return Ok(());
            }
        }
        self.client_random.copy_from_slice(random);
        self.send_seq = seq;
        self.add_transcript(HT_CLIENT_HELLO, seq, body);
        if !comp.contains(&0) {
            return Err(Error::Negotiation);
        }
        if !suites.chunks_exact(2).any(|c| c == TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256.to_be_bytes()) {
            return Err(Error::Negotiation);
        }
        if exts.ems != Some(&[][..]) {
            return Err(Error::Negotiation);
        }
        if let Some(ri) = exts.renegotiation_info {
            if ri != [0] {
                return Err(Error::Negotiation);
            }
        }
        if let Some(g) = exts.supported_groups {
            if !u16_list_contains(g, SECP256R1)? {
                return Err(Error::Negotiation);
            }
        }
        if let Some(s) = exts.signature_algorithms {
            if !u16_list_contains(s, ECDSA_SHA256)? {
                return Err(Error::Negotiation);
            }
        }
        self.peer_reneg = exts.renegotiation_info.is_some()
            || suites.chunks_exact(2).any(|c| c == [0, 0xff]);
        self.peer_point_formats = exts.point_formats.is_some();
        if !self.cfg.srtp_profiles.is_empty() {
            let offered = match exts.use_srtp {
                Some(b) => parse_use_srtp(b)?.0,
                None => return Err(Error::NoSrtpProfile),
            };
            let p = self.cfg.srtp_profiles.iter().copied().find(|p| {
                let needle = p.id().to_be_bytes();
                offered.chunks_exact(2).any(|c| c == needle)
            });
            self.profile = Some(p.ok_or(Error::NoSrtpProfile)?);
        }
        self.send_server_flight(now_ms);
        Ok(())
    }

    fn send_server_flight(&mut self, now_ms: u64) {
        self.rng.fill_bytes(&mut self.server_random);
        let mut sh = Vec::with_capacity(80);
        put16(&mut sh, DTLS12);
        sh.extend_from_slice(&self.server_random);
        sh.push(0);
        put16(&mut sh, TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256);
        sh.push(0);
        let ext_len_at = sh.len();
        put16(&mut sh, 0);
        let ext_start = sh.len();
        ext(&mut sh, EXT_EMS, &[]);
        if self.peer_reneg {
            ext(&mut sh, EXT_RENEGOTIATION_INFO, &[0]);
        }
        if self.peer_point_formats {
            ext(&mut sh, EXT_POINT_FORMATS, &[1, 0]);
        }
        if let Some(p) = self.profile {
            ext(&mut sh, EXT_USE_SRTP, &use_srtp_body(&[p]));
        }
        let ext_len = (sh.len() - ext_start) as u16;
        sh[ext_len_at..ext_len_at + 2].copy_from_slice(&ext_len.to_be_bytes());
        let mut msgs = Vec::with_capacity(5);
        msgs.push(self.hs(HT_SERVER_HELLO, sh, 0));
        let c = self.certificate_body();
        msgs.push(self.hs(HT_CERTIFICATE, c, 0));
        let point = self.our_point();
        let digest = self.ecdh_digest(&point);
        let sig = self.sign_prehash(&digest);
        let mut ske = Vec::with_capacity(4 + point.len() + sig.len());
        ske.extend_from_slice(&[3u8, 0, SECP256R1 as u8, point.len() as u8]);
        ske.extend_from_slice(&point);
        ske.extend_from_slice(&sig);
        msgs.push(self.hs(HT_SERVER_KEY_EXCHANGE, ske, 0));
        msgs.push(self.hs(HT_CERTIFICATE_REQUEST, Vec::from([1, 64, 0, 2, 4, 3, 0, 0]), 0));
        msgs.push(self.hs(HT_SERVER_HELLO_DONE, Vec::new(), 0));
        self.st = St::SCert;
        self.send_flight(msgs, now_ms, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_pair() -> (Dtls, Dtls) {
        let cc = Certificate::generate(&mut ChaCha20Rng::from_seed([11; 32]));
        let sc = Certificate::generate(&mut ChaCha20Rng::from_seed([12; 32]));
        let c = Config::new(Role::Client, cc.clone(), sc.fingerprint());
        let s = Config::new(Role::Server, sc, cc.fingerprint());
        (Dtls::new(c, [13; 32]), Dtls::new(s, [14; 32]))
    }

    fn mk_connected() -> (Dtls, Dtls) {
        let (mut c, mut s) = mk_pair();
        c.start(0);
        for _ in 0..16 {
            while let Some(d) = c.poll_transmit() {
                s.handle_datagram(0, &d).unwrap();
            }
            while let Some(d) = s.poll_transmit() {
                c.handle_datagram(0, &d).unwrap();
            }
            if c.is_connected() && s.is_connected() {
                break;
            }
        }
        assert!(c.is_connected() && s.is_connected());
        (c, s)
    }

    fn mk_record(ct: u8, epoch: u16, rseq: u64, payload: &[u8]) -> Vec<u8> {
        let mut r = Vec::with_capacity(RECORD_HEADER + payload.len());
        r.push(ct);
        put16(&mut r, DTLS12);
        put16(&mut r, epoch);
        r.extend_from_slice(&rseq.to_be_bytes()[2..]);
        put16(&mut r, payload.len() as u16);
        r.extend_from_slice(payload);
        r
    }

    fn mk_hs(epoch: u16, rseq: u64, ty: u8, len: usize, seq: u16, off: usize, frag: &[u8]) -> Vec<u8> {
        let mut h = Vec::with_capacity(HS_HEADER + frag.len());
        h.push(ty);
        put24(&mut h, len);
        put16(&mut h, seq);
        put24(&mut h, off);
        put24(&mut h, frag.len());
        h.extend_from_slice(frag);
        mk_record(CT_HANDSHAKE, epoch, rseq, &h)
    }

    #[test]
    fn partial_memory_and_intervals_strictly_bounded_during_handshake() {
        let (mut c, mut s) = mk_pair();
        c.start(0);
        while let Some(d) = c.poll_transmit() {
            s.handle_datagram(0, &d).unwrap();
        }
        assert_eq!(s.st, St::SCert);
        let base_seq = s.recv_seq;

        // 1. Flood 17 oversized 64 KiB messages and 17 max-size 16 KiB Certificate messages.
        for i in 0..17u16 {
            let huge64k = mk_hs(0, i as u64, HT_CERTIFICATE, 65536, base_seq + i, 0, &[0xaa]);
            s.handle_datagram(1, &huge64k).unwrap();
            let cert16k = mk_hs(0, 100 + i as u64, HT_CERTIFICATE, MAX_MESSAGE, base_seq + i, 0, &[0xbb]);
            s.handle_datagram(1, &cert16k).unwrap();
        }
        assert!(s.partial.len() <= MAX_PARTIAL_MSGS);
        assert!(s.partial_bytes <= MAX_PARTIAL_BYTES);
        let actual_bytes: usize = s.partial.values().map(|p| p.body.len()).sum();
        assert_eq!(actual_bytes, s.partial_bytes);
        assert!(actual_bytes <= MAX_PARTIAL_BYTES);

        // 2. Fragment-splitting DoS: 500 disjoint 1-byte fragments at even offsets.
        for k in 0..500usize {
            let off = k * 2 + 2;
            let f = mk_hs(0, 1000 + k as u64, HT_CERTIFICATE, MAX_MESSAGE, base_seq, off, &[0xcc]);
            s.handle_datagram(2, &f).unwrap();
        }
        let p = s.partial.get(&base_seq).unwrap();
        assert!(p.have.len() <= MAX_PARTIAL_INTERVALS);
        assert!(p.frags <= MAX_PARTIAL_FRAGS);

        // 3. Conflicting overlapping fragment and duplicate fragment are both rejected cleanly.
        let before_frags = p.frags;
        let dup = mk_hs(0, 2000, HT_CERTIFICATE, MAX_MESSAGE, base_seq, 0, &[0xbb]);
        let conflict = mk_hs(0, 2001, HT_CERTIFICATE, MAX_MESSAGE, base_seq, 0, &[0xdd, 0xee]);
        s.handle_datagram(3, &dup).unwrap();
        s.handle_datagram(3, &conflict).unwrap();
        let p = s.partial.get(&base_seq).unwrap();
        assert_eq!(p.frags, before_frags);
        assert_eq!(p.body[0], 0xbb);
    }

    #[test]
    fn partial_stays_empty_and_recv_seq_frozen_while_connected() {
        let (_c, mut s) = mk_connected();
        let frozen_seq = s.recv_seq;
        assert!(s.partial.is_empty());
        assert_eq!(s.partial_bytes, 0);

        for i in 0..32u16 {
            let rec = mk_hs(0, i as u64, HT_CERTIFICATE, MAX_MESSAGE, frozen_seq + i, 0, &[1]);
            s.handle_datagram(1, &rec).unwrap();
            let zero = mk_hs(0, 100 + i as u64, HT_SERVER_HELLO_DONE, 0, frozen_seq + i, 0, &[]);
            s.handle_datagram(1, &zero).unwrap();
        }
        assert_eq!(s.recv_seq, frozen_seq);
        assert!(s.partial.is_empty());
        assert_eq!(s.partial_bytes, 0);
    }

    #[test]
    fn future_buffer_disabled_in_shello_and_bounded_during_flight5() {
        let (mut c, mut s) = mk_pair();
        assert_eq!(s.st, St::SHello);
        // Flood epoch-1 records in St::SHello -> must NOT buffer anything.
        for i in 0..32u64 {
            let rec = mk_record(CT_HANDSHAKE, 1, i, &[0u8; 2048]);
            s.handle_datagram(0, &rec).unwrap();
        }
        assert!(s.future.is_empty());
        assert_eq!(s.future_bytes, 0);

        // Advance server to St::SCert and flood huge epoch-1 records -> strictly capped.
        c.start(0);
        while let Some(d) = c.poll_transmit() {
            s.handle_datagram(1, &d).unwrap();
        }
        assert_eq!(s.st, St::SCert);
        for i in 0..32u64 {
            let rec = mk_record(CT_HANDSHAKE, 1, i, &[0u8; 4096]);
            s.handle_datagram(2, &rec).unwrap();
        }
        assert!(s.future.len() <= MAX_FUTURE_RECORDS);
        assert!(s.future_bytes <= MAX_FUTURE_BYTES);
    }

    #[test]
    fn write_rseq_48bit_exhaustion_cannot_overflow_into_epoch() {
        let (mut c, _s) = mk_connected();
        c.write_rseq[1] = MAX_RSEQ;

        // Application data must refuse to wrap or steal the final sequence slot.
        assert_eq!(c.send(b"no wrap"), Err(Error::NotConnected));
        assert!(c.poll_transmit().is_none());

        // close() can still use the final 48-bit sequence number MAX_RSEQ under epoch 1.
        c.close();
        let rec = c.poll_transmit().unwrap();
        assert_eq!(rec[0], CT_ALERT);
        assert_eq!(u16::from_be_bytes([rec[3], rec[4]]), 1);
        assert_eq!(&rec[5..11], &[0xff; 6]);
        // Further alerts cannot overflow into epoch 2.
        c.alert(2, alert::UNEXPECTED_MESSAGE);
        assert!(c.poll_transmit().is_none());
    }

    #[test]
    fn window_64_record_exact_boundaries() {
        let mut w = Window::default();
        assert!(w.check(0));
        w.accept(0);
        assert!(!w.check(0));
        assert!(w.check(63));
        w.accept(63);
        assert!(!w.check(0));
        assert!(w.check(1));
        w.accept(64);
        assert!(!w.check(0)); // distance 64 -> outside window
        assert!(w.check(1));  // distance 63 -> inside window
        w.accept(1);
        assert!(!w.check(1));
        w.accept(MAX_RSEQ);
        assert!(!w.check(MAX_RSEQ));
        assert!(w.check(MAX_RSEQ - 63));
        assert!(!w.check(MAX_RSEQ - 64));
    }

    #[test]
    fn timeout_arithmetic_saturates_without_overflow() {
        let (mut c, _s) = mk_pair();
        c.cfg.initial_rto_ms = u64::MAX / 2 + 10;
        c.cfg.max_rto_ms = u64::MAX;
        c.start(u64::MAX - 5);
        assert_eq!(c.poll_timeout(), Some(u64::MAX));
        assert_eq!(c.handle_timeout(u64::MAX), Ok(()));
        assert_eq!(c.poll_timeout(), Some(u64::MAX));
    }
}
