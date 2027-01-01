// SPDX-License-Identifier: GPL-3.0-only
//! TLS to any host, checked against the public root store: TLS 1.3 and TLS 1.2, with
//! AES-128-GCM, AES-256-GCM or ChaCha20-Poly1305 over X25519, P-256 or P-384 (rustls's
//! state machines on the RustCrypto primitives in `provider`). The session stays open
//! for as many requests as the site allows (HTTP keep-alive): the caller queues
//! plaintext, which goes out as it comes, and reads replies as they arrive. Bytes on
//! the wire and plaintext both pass through this type, and the caller moves them.
use alloc::{sync::Arc, vec::Vec};
#[cfg(test)] extern crate std;
use rsa::{pkcs1::DecodeRsaPublicKey, signature::Verifier as _, RsaPublicKey};
use rustls::client::{UnbufferedClientConnection, WebPkiServerVerifier};
use rustls::crypto::WebPkiSupportedAlgorithms;
use rustls::unbuffered::{ConnectionState, EncodeError, UnbufferedStatus};
use rustls::{ClientConfig, RootCertStore, SignatureScheme};
use rustls_pki_types::{alg_id, AlgorithmIdentifier, InvalidSignature, ServerName, SignatureVerificationAlgorithm, UnixTime};
#[cfg(test)] use rustls_pki_types::CertificateDer;
use sha2::{Digest, Sha256, Sha384, Sha512};

mod provider;
pub mod quic;
mod x25519;
pub use crate::Failure;
/// Plaintext either way, and encrypted bytes waiting to go out, are held to this much.
/// 128 KiB double-buffers two 64 KiB `sex_pdx::web::REGION_BYTES` IPC reads (matching
/// `sex_net::OPEN_TX_BYTES`) so `wire_room()` stays open while a full batch drains.
const QUEUE: usize = 128 * 1024;
/// Minimum consumed prefix before `CursorBuf` compacts remaining bytes down to index 0.
const COMPACT_THRESHOLD: usize = 4096;

/// Zero-copy head-offset cursor buffer with initialized high-water mark, replacing
/// O(N) `Vec::drain(..n)` and per-record `Vec::resize(..., 0)` zero-fills on hot TLS queues.
/// Invariant: `0 <= head <= tail <= buf.len()`.
/// Resets in O(1) when fully drained (`head == tail`) without discarding initialized backing,
/// and compacts only when `head >= tail / 2 && head >= COMPACT_THRESHOLD` (or before growth).
#[derive(Default, Debug)]
pub struct CursorBuf {
    buf: Vec<u8>,
    head: usize,
    tail: usize,
}
impl CursorBuf {
    pub const fn new() -> Self { Self { buf: Vec::new(), head: 0, tail: 0 } }
    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), alloc::collections::TryReserveError> {
        let need = self.tail.saturating_add(additional).saturating_sub(self.buf.len());
        self.buf.try_reserve_exact(need)
    }
    #[inline]
    pub fn len(&self) -> usize { self.tail - self.head }
    #[inline]
    pub fn is_empty(&self) -> bool { self.head == self.tail }
    #[inline]
    pub fn clear(&mut self) { self.head = 0; self.tail = 0; }
    #[inline]
    pub fn as_slice(&self) -> &[u8] { &self.buf[self.head..self.tail] }
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] { &mut self.buf[self.head..self.tail] }
    pub fn extend_from_slice(&mut self, data: &[u8]) {
        if data.is_empty() { return; }
        let need_end = self.tail.checked_add(data.len());
        if self.head > 0 && need_end.map_or(true, |end| end > self.buf.capacity()) {
            self.compact();
        }
        let end = self.tail.checked_add(data.len()).expect("CursorBuf overflow");
        if end <= self.buf.len() {
            self.buf[self.tail..end].copy_from_slice(data);
            self.tail = end;
        } else {
            self.buf.truncate(self.tail);
            self.buf.extend_from_slice(data);
            self.tail = self.buf.len();
        }
    }
    pub fn consume(&mut self, n: usize) {
        self.advance_lazy(n);
        self.maybe_compact();
    }
    pub(crate) fn advance_lazy(&mut self, n: usize) {
        let take = n.min(self.len());
        if take == 0 { return; }
        self.head += take;
        if self.head == self.tail {
            self.head = 0;
            self.tail = 0;
        }
    }
    pub(crate) fn maybe_compact(&mut self) {
        if self.head >= self.tail / 2 && self.head >= COMPACT_THRESHOLD {
            self.compact();
        }
    }
    pub fn read_into(&mut self, out: &mut [u8]) -> usize {
        let n = out.len().min(self.len());
        if n > 0 {
            out[..n].copy_from_slice(&self.buf[self.head..self.head + n]);
            self.consume(n);
        }
        n
    }
    fn compact(&mut self) {
        if self.head == 0 { return; }
        let rem = self.tail - self.head;
        if rem > 0 {
            self.buf.copy_within(self.head..self.tail, 0);
        }
        self.head = 0;
        self.tail = rem;
    }
    fn prepare_tail(&mut self, extra: usize) -> (usize, &mut [u8]) {
        let need_end = self.tail.checked_add(extra);
        let would_grow = need_end.map_or(true, |end| end > self.buf.capacity());
        let fits_if_compacted = need_end.map_or(false, |end| end > self.buf.len())
            && (self.tail - self.head).checked_add(extra).map_or(false, |n| n <= self.buf.capacity());
        if self.head > 0 && (would_grow || fits_if_compacted) {
            self.compact();
        }
        let at = self.tail;
        let end = at.checked_add(extra).expect("CursorBuf overflow");
        if end > self.buf.len() {
            self.buf.resize(end, 0);
        }
        (at, &mut self.buf[at..end])
    }
    #[inline]
    fn commit_tail(&mut self, raw_start: usize, written: usize) {
        self.tail = raw_start + written;
    }
    fn scrub(&mut self) {
        crate::erase(&mut self.buf);
        self.head = 0;
        self.tail = 0;
    }
}
/// Encrypted bytes from the site: room for four maximum-size TLS 1.3 records
/// (`4 * (5 + 16384 + 1 + 16) = 65_624` B) plus 4 KiB slack for partial trailing
/// records or TLS 1.2 expansion, matching one 64 KiB `REGION_BYTES` plaintext turn.
const WIRE_IN: usize = 68 * 1024;

macro_rules! rsa_pkcs1 { ($name:ident, $hash:ty, $sig:expr) => {
    #[derive(Debug)] struct $name;
    impl SignatureVerificationAlgorithm for $name {
        fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
            let key = RsaPublicKey::from_pkcs1_der(key).map_err(|_| InvalidSignature)?;
            let signature = rsa::pkcs1v15::Signature::try_from(signature).map_err(|_| InvalidSignature)?;
            rsa::pkcs1v15::VerifyingKey::<$hash>::new(key).verify(message, &signature).map_err(|_| InvalidSignature)
        }
        fn public_key_alg_id(&self) -> AlgorithmIdentifier { alg_id::RSA_ENCRYPTION }
        fn signature_alg_id(&self) -> AlgorithmIdentifier { $sig }
    }
}}
macro_rules! rsa_pss { ($name:ident, $hash:ty, $sig:expr) => {
    #[derive(Debug)] struct $name;
    impl SignatureVerificationAlgorithm for $name {
        fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
            let key = RsaPublicKey::from_pkcs1_der(key).map_err(|_| InvalidSignature)?;
            let signature = rsa::pss::Signature::try_from(signature).map_err(|_| InvalidSignature)?;
            rsa::pss::VerifyingKey::<$hash>::new(key).verify(message, &signature).map_err(|_| InvalidSignature)
        }
        fn public_key_alg_id(&self) -> AlgorithmIdentifier { alg_id::RSA_ENCRYPTION }
        fn signature_alg_id(&self) -> AlgorithmIdentifier { $sig }
    }
}}
rsa_pkcs1!(RsaPkcs1Sha256, Sha256, alg_id::RSA_PKCS1_SHA256);
rsa_pkcs1!(RsaPkcs1Sha384, Sha384, alg_id::RSA_PKCS1_SHA384);
rsa_pkcs1!(RsaPkcs1Sha512, Sha512, alg_id::RSA_PKCS1_SHA512);
rsa_pss!(RsaPssSha256, Sha256, alg_id::RSA_PSS_SHA256);
rsa_pss!(RsaPssSha384, Sha384, alg_id::RSA_PSS_SHA384);
rsa_pss!(RsaPssSha512, Sha512, alg_id::RSA_PSS_SHA512);

#[derive(Debug)] struct P256Sha256;
impl SignatureVerificationAlgorithm for P256Sha256 {
    fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
        let key = p256::ecdsa::VerifyingKey::from_sec1_bytes(key).map_err(|_| InvalidSignature)?;
        let signature = p256::ecdsa::Signature::from_der(signature).map_err(|_| InvalidSignature)?;
        p256::ecdsa::signature::Verifier::verify(&key, message, &signature).map_err(|_| InvalidSignature)
    }
    fn public_key_alg_id(&self) -> AlgorithmIdentifier { alg_id::ECDSA_P256 }
    fn signature_alg_id(&self) -> AlgorithmIdentifier { alg_id::ECDSA_SHA256 }
}
#[derive(Debug)] struct P384Sha384;
impl SignatureVerificationAlgorithm for P384Sha384 {
    fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
        let key = p384::ecdsa::VerifyingKey::from_sec1_bytes(key).map_err(|_| InvalidSignature)?;
        let signature = p384::ecdsa::Signature::from_der(signature).map_err(|_| InvalidSignature)?;
        p384::ecdsa::signature::Verifier::verify(&key, message, &signature).map_err(|_| InvalidSignature)
    }
    fn public_key_alg_id(&self) -> AlgorithmIdentifier { alg_id::ECDSA_P384 }
    fn signature_alg_id(&self) -> AlgorithmIdentifier { alg_id::ECDSA_SHA384 }
}
/// ECDSA P-384 keys may sign with SHA-256, and P-256 keys with SHA-384. Roots do both.
#[derive(Debug)] struct P384Sha256;
impl SignatureVerificationAlgorithm for P384Sha256 {
    fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
        let key = p384::ecdsa::VerifyingKey::from_sec1_bytes(key).map_err(|_| InvalidSignature)?;
        let signature = p384::ecdsa::Signature::from_der(signature).map_err(|_| InvalidSignature)?;
        use p384::ecdsa::signature::hazmat::PrehashVerifier;
        key.verify_prehash(&Sha256::digest(message), &signature).map_err(|_| InvalidSignature)
    }
    fn public_key_alg_id(&self) -> AlgorithmIdentifier { alg_id::ECDSA_P384 }
    fn signature_alg_id(&self) -> AlgorithmIdentifier { alg_id::ECDSA_SHA256 }
}
#[derive(Debug)] struct P256Sha384;
impl SignatureVerificationAlgorithm for P256Sha384 {
    fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
        let key = p256::ecdsa::VerifyingKey::from_sec1_bytes(key).map_err(|_| InvalidSignature)?;
        let signature = p256::ecdsa::Signature::from_der(signature).map_err(|_| InvalidSignature)?;
        use p256::ecdsa::signature::hazmat::PrehashVerifier;
        key.verify_prehash(&Sha384::digest(message), &signature).map_err(|_| InvalidSignature)
    }
    fn public_key_alg_id(&self) -> AlgorithmIdentifier { alg_id::ECDSA_P256 }
    fn signature_alg_id(&self) -> AlgorithmIdentifier { alg_id::ECDSA_SHA384 }
}
static ALGORITHMS: &[&dyn SignatureVerificationAlgorithm] = &[&RsaPkcs1Sha256, &RsaPkcs1Sha384, &RsaPkcs1Sha512, &RsaPssSha256, &RsaPssSha384, &RsaPssSha512, &P256Sha256, &P256Sha384, &P384Sha384, &P384Sha256];
/// What each handshake signature scheme is checked with. ECDSA in TLS 1.2 names only
/// the hash, so either curve's key may answer for it.
static SUPPORTED: WebPkiSupportedAlgorithms = WebPkiSupportedAlgorithms { all: ALGORITHMS, mapping: &[
    (SignatureScheme::ECDSA_NISTP256_SHA256, &[&P256Sha256, &P384Sha256]),
    (SignatureScheme::ECDSA_NISTP384_SHA384, &[&P384Sha384, &P256Sha384]),
    (SignatureScheme::RSA_PSS_SHA256, &[&RsaPssSha256]), (SignatureScheme::RSA_PSS_SHA384, &[&RsaPssSha384]), (SignatureScheme::RSA_PSS_SHA512, &[&RsaPssSha512]),
    (SignatureScheme::RSA_PKCS1_SHA256, &[&RsaPkcs1Sha256]), (SignatureScheme::RSA_PKCS1_SHA384, &[&RsaPkcs1Sha384]), (SignatureScheme::RSA_PKCS1_SHA512, &[&RsaPkcs1Sha512]),
] };

#[cfg(not(test))]
fn roots() -> &'static [rustls_pki_types::TrustAnchor<'static>] {
    // QEMU gate builds only: one more root, the gate's own (hex DER, set when the image
    // is built), so the gate's local HTTPS servers can be reached. Never set otherwise.
    if let Some(hex) = option_env!("SEXOS_TLS_GATE_ROOT") { return with_gate_root(hex); }
    webpki_roots::TLS_SERVER_ROOTS
}
#[cfg(not(test))]
const HEX_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 10 {
        t[b'0' as usize + i] = i as u8;
        i += 1;
    }
    let mut j = 0usize;
    while j < 6 {
        t[b'a' as usize + j] = (10 + j) as u8;
        t[b'A' as usize + j] = (10 + j) as u8;
        j += 1;
    }
    t
};

#[cfg(not(test))]
fn with_gate_root(hex: &str) -> &'static [rustls_pki_types::TrustAnchor<'static>] {
    use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
    static ROOTS: AtomicPtr<rustls_pki_types::TrustAnchor<'static>> = AtomicPtr::new(core::ptr::null_mut());
    static LEN: AtomicUsize = AtomicUsize::new(0);
    let made = ROOTS.load(Ordering::Acquire);
    if !made.is_null() { return unsafe { core::slice::from_raw_parts(made, LEN.load(Ordering::Acquire)) }; }
    let der: Vec<u8> = hex.as_bytes().chunks_exact(2).map(|p| (HEX_LUT[p[0] as usize] << 4) | HEX_LUT[p[1] as usize]).collect();
    let der: &'static rustls_pki_types::CertificateDer<'static> = alloc::boxed::Box::leak(alloc::boxed::Box::new(rustls_pki_types::CertificateDer::from(alloc::boxed::Box::leak(der.into_boxed_slice()) as &'static [u8])));
    let mut all = webpki_roots::TLS_SERVER_ROOTS.to_vec();
    if let Ok(anchor) = webpki::anchor_from_trusted_cert(der) { all.push(anchor); }
    let all: &'static mut [rustls_pki_types::TrustAnchor<'static>] = alloc::boxed::Box::leak(all.into_boxed_slice());
    LEN.store(all.len(), Ordering::Release);
    ROOTS.store(all.as_mut_ptr(), Ordering::Release);
    all
}
/// Host tests check a peer against a root of their own; the program never can.
#[cfg(test)]
static TEST_ROOTS: std::sync::Mutex<Vec<rustls_pki_types::TrustAnchor<'static>>> = std::sync::Mutex::new(Vec::new());

pub(super) fn verify_quic_server_cert(
    host: &str,
    seconds: u32,
    chain: &[&[u8]],
) -> Result<(), &'static str> {
    let leaf = chain.first().ok_or("empty certificate chain")?;
    let leaf_der = rustls_pki_types::CertificateDer::from(*leaf);
    let end = webpki::EndEntityCert::try_from(&leaf_der).map_err(|_| "invalid leaf certificate")?;
    let rest = &chain[1..];
    let mut stack_inter = [
        rustls_pki_types::CertificateDer::from(&[][..]),
        rustls_pki_types::CertificateDer::from(&[][..]),
        rustls_pki_types::CertificateDer::from(&[][..]),
        rustls_pki_types::CertificateDer::from(&[][..]),
    ];
    let heap_inter: Vec<rustls_pki_types::CertificateDer<'_>>;
    let intermediates: &[rustls_pki_types::CertificateDer<'_>] = if rest.len() <= stack_inter.len() {
        for (slot, d) in stack_inter.iter_mut().zip(rest.iter()) {
            *slot = rustls_pki_types::CertificateDer::from(*d);
        }
        &stack_inter[..rest.len()]
    } else {
        heap_inter = rest
            .iter()
            .map(|d| rustls_pki_types::CertificateDer::from(*d))
            .collect();
        &heap_inter
    };
    let now = UnixTime::since_unix_epoch(core::time::Duration::from_secs(seconds as u64));
    #[cfg(not(test))]
    end.verify_for_usage(
        ALGORITHMS,
        roots(),
        intermediates,
        now,
        webpki::KeyUsage::server_auth(),
        None,
        None,
    )
    .map_err(|_| "certificate chain verification failed")?;
    #[cfg(test)]
    {
        let guard = TEST_ROOTS.lock().unwrap();
        end.verify_for_usage(
            ALGORITHMS,
            &guard,
            intermediates,
            now,
            webpki::KeyUsage::server_auth(),
            None,
            None,
        )
        .map_err(|_| "certificate chain verification failed")?;
    }
    let sni = ServerName::try_from(host).map_err(|_| "invalid server name")?;
    end.verify_is_valid_for_subject_name(&sni)
        .map_err(|_| "certificate hostname mismatch")?;
    Ok(())
}

pub(super) fn verify_quic_cert_verify(
    leaf_der: &[u8],
    scheme: u16,
    signed_data: &[u8],
    signature: &[u8],
) -> Result<(), &'static str> {
    let cert_der = rustls_pki_types::CertificateDer::from(leaf_der);
    let end = webpki::EndEntityCert::try_from(&cert_der).map_err(|_| "invalid leaf cert")?;
    let alg: &dyn SignatureVerificationAlgorithm = match scheme {
        0x0403 => &P256Sha256,
        0x0503 => &P384Sha384,
        0x0804 => &RsaPssSha256,
        0x0805 => &RsaPssSha384,
        0x0806 => &RsaPssSha512,
        0x0401 => &RsaPkcs1Sha256,
        0x0501 => &RsaPkcs1Sha384,
        0x0601 => &RsaPkcs1Sha512,
        _ => return Err("unsupported CertificateVerify signature scheme"),
    };
    end.verify_signature(alg, signed_data, signature)
        .map_err(|_| "CertificateVerify signature mismatch")
}

/// Certificates are checked at the time the service read when the session started.
/// Backed by an `AtomicU32` so `Arc<ClientConfig>` can be shared and reused across
/// connections at different timestamps without rebuilding `ClientConfig` or `RootCertStore`.
#[derive(Debug)]
struct SharedClock(Arc<core::sync::atomic::AtomicU32>);
impl rustls::time_provider::TimeProvider for SharedClock {
    fn current_time(&self) -> Option<UnixTime> {
        let secs = self.0.load(core::sync::atomic::Ordering::Acquire);
        Some(UnixTime::since_unix_epoch(core::time::Duration::from_secs(secs as u64)))
    }
}

struct SpinLock<T> {
    busy: core::sync::atomic::AtomicBool,
    value: core::cell::UnsafeCell<T>,
}
unsafe impl<T: Send> Sync for SpinLock<T> {}
unsafe impl<T: Send> Send for SpinLock<T> {}
impl<T> SpinLock<T> {
    const fn new(value: T) -> Self {
        Self { busy: core::sync::atomic::AtomicBool::new(false), value: core::cell::UnsafeCell::new(value) }
    }
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        use core::sync::atomic::Ordering;
        while self.busy.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            core::hint::spin_loop();
        }
        let out = f(unsafe { &mut *self.value.get() });
        self.busy.store(false, Ordering::Release);
        out
    }
}

/// Default maximum number of origins tracked in a `ResumptionStore`.
pub const RESUMPTION_CAPACITY: usize = 64;
/// Maximum TLS 1.3 NewSessionTickets retained per origin (single-use per RFC 8446).
const MAX_TICKETS_PER_HOST: usize = 4;

struct ResumptionInner {
    capacity: usize,
    kx_hints: Vec<(ServerName<'static>, rustls::NamedGroup)>,
    tls12: Vec<(ServerName<'static>, rustls::client::Tls12ClientSessionValue)>,
    tls13: Vec<(ServerName<'static>, alloc::collections::VecDeque<rustls::client::Tls13ClientSessionValue>)>,
    /// Origins that failed TLS 1.3 handshake and require TLS 1.2 compatibility fallback.
    tls12_fallback_hosts: Vec<ServerName<'static>>,
}

#[inline]
fn touch_mru<T>(slice: &mut [T], pos: usize) {
    if pos + 1 < slice.len() {
        slice[pos..].rotate_left(1);
    }
}

/// Bounded, `no_std`-compatible LRU `ClientSessionStore` holding TLS 1.3 tickets,
/// TLS 1.2 sessions, and key-exchange group hints keyed by server name.
pub struct ResumptionStore {
    has_tls12_fallbacks: core::sync::atomic::AtomicBool,
    inner: SpinLock<ResumptionInner>,
}

impl core::fmt::Debug for ResumptionStore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.inner.with(|s| {
            f.debug_struct("ResumptionStore")
                .field("capacity", &s.capacity)
                .field("kx_hints", &s.kx_hints.len())
                .field("tls12", &s.tls12.len())
                .field("tls13_hosts", &s.tls13.len())
                .finish()
        })
    }
}

impl Default for ResumptionStore {
    fn default() -> Self { Self::new(RESUMPTION_CAPACITY) }
}

impl ResumptionStore {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            has_tls12_fallbacks: core::sync::atomic::AtomicBool::new(false),
            inner: SpinLock::new(ResumptionInner { capacity: cap, kx_hints: Vec::new(), tls12: Vec::new(), tls13: Vec::new(), tls12_fallback_hosts: Vec::new() }),
        }
    }
    pub fn clear(&self) {
        self.inner.with(|s| {
            s.kx_hints.clear();
            s.tls12.clear();
            s.tls13.clear();
            s.tls12_fallback_hosts.clear();
            self.has_tls12_fallbacks.store(false, core::sync::atomic::Ordering::Release);
        });
    }
    pub fn note_tls12_fallback(&self, server_name: ServerName<'static>) {
        self.inner.with(|s| {
            if let Some(pos) = s.tls12_fallback_hosts.iter().rposition(|n| *n == server_name) {
                touch_mru(&mut s.tls12_fallback_hosts, pos);
            } else {
                if s.tls12_fallback_hosts.len() >= s.capacity {
                    s.tls12_fallback_hosts.remove(0);
                }
                s.tls12_fallback_hosts.push(server_name);
            }
            self.has_tls12_fallbacks.store(true, core::sync::atomic::Ordering::Release);
        });
    }
    pub fn prefers_tls12(&self, server_name: &ServerName<'_>) -> bool {
        if !self.has_tls12_fallbacks.load(core::sync::atomic::Ordering::Acquire) {
            return false;
        }
        self.inner.with(|s| s.tls12_fallback_hosts.iter().rposition(|n| n == server_name).is_some())
    }
    pub fn tls13_ticket_count(&self) -> usize {
        self.inner.with(|s| s.tls13.iter().map(|(_, q)| q.len()).sum())
    }
    pub fn tls12_session_count(&self) -> usize {
        self.inner.with(|s| s.tls12.len())
    }
}

impl rustls::client::ClientSessionStore for ResumptionStore {
    fn set_kx_hint(&self, server_name: ServerName<'static>, group: rustls::NamedGroup) {
        self.inner.with(|s| {
            if let Some(pos) = s.kx_hints.iter().rposition(|(n, _)| *n == server_name) {
                s.kx_hints[pos].1 = group;
                touch_mru(&mut s.kx_hints, pos);
            } else {
                if s.kx_hints.len() >= s.capacity {
                    s.kx_hints.remove(0);
                }
                s.kx_hints.push((server_name, group));
            }
        });
    }

    fn kx_hint(&self, server_name: &ServerName<'_>) -> Option<rustls::NamedGroup> {
        self.inner.with(|s| {
            let pos = s.kx_hints.iter().rposition(|(n, _)| n == server_name)?;
            let group = s.kx_hints[pos].1;
            touch_mru(&mut s.kx_hints, pos);
            Some(group)
        })
    }

    fn set_tls12_session(&self, server_name: ServerName<'static>, value: rustls::client::Tls12ClientSessionValue) {
        self.inner.with(|s| {
            if let Some(pos) = s.tls12.iter().rposition(|(n, _)| *n == server_name) {
                s.tls12[pos].1 = value;
                touch_mru(&mut s.tls12, pos);
            } else {
                if s.tls12.len() >= s.capacity {
                    s.tls12.remove(0);
                }
                s.tls12.push((server_name, value));
            }
        });
    }

    fn tls12_session(&self, server_name: &ServerName<'_>) -> Option<rustls::client::Tls12ClientSessionValue> {
        self.inner.with(|s| {
            let pos = s.tls12.iter().rposition(|(n, _)| n == server_name)?;
            let val = s.tls12[pos].1.clone();
            touch_mru(&mut s.tls12, pos);
            Some(val)
        })
    }

    fn remove_tls12_session(&self, server_name: &ServerName<'static>) {
        self.inner.with(|s| {
            if let Some(pos) = s.tls12.iter().rposition(|(n, _)| n == server_name) {
                s.tls12.remove(pos);
            }
        });
    }

    fn insert_tls13_ticket(&self, server_name: ServerName<'static>, value: rustls::client::Tls13ClientSessionValue) {
        self.inner.with(|s| {
            if let Some(pos) = s.tls13.iter().rposition(|(n, _)| *n == server_name) {
                let q = &mut s.tls13[pos].1;
                if q.len() >= MAX_TICKETS_PER_HOST { q.pop_front(); }
                q.push_back(value);
                touch_mru(&mut s.tls13, pos);
            } else {
                if s.tls13.len() >= s.capacity { s.tls13.remove(0); }
                let mut q = alloc::collections::VecDeque::new();
                q.push_back(value);
                s.tls13.push((server_name, q));
            }
        });
    }

    fn take_tls13_ticket(&self, server_name: &ServerName<'static>) -> Option<rustls::client::Tls13ClientSessionValue> {
        self.inner.with(|s| {
            let pos = s.tls13.iter().rposition(|(n, _)| n == server_name)?;
            let ticket = s.tls13[pos].1.pop_back();
            if s.tls13[pos].1.is_empty() {
                s.tls13.remove(pos);
            } else {
                touch_mru(&mut s.tls13, pos);
            }
            ticket
        })
    }
}

/// TLS protocol version selection profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsVersionProfile {
    /// Prefer TLS 1.3 and negotiate TLS 1.2 if the peer selects it.
    Auto,
    /// Force TLS 1.2 only (compatibility fallback for peers/middleboxes rejecting TLS 1.3 ClientHello).
    Tls12Only,
}

/// Default ALPN protocol list offered for HTTP/2 + HTTP/1.1 connections.
pub const DEFAULT_HTTP_ALPN: &[&[u8]] = &[b"h2", b"http/1.1"];

struct CachedConfigs {
    #[cfg(test)]
    root_count: usize,
    entries: Vec<(TlsVersionProfile, Vec<Vec<u8>>, Arc<ClientConfig>)>,
}

/// Shared TLS client cache: reuses `Arc<ClientConfig>` per ALPN profile and
/// shares a bounded `ResumptionStore` across connections for 1-RTT resumption.
pub struct ClientCache {
    store: Arc<ResumptionStore>,
    clock: Arc<core::sync::atomic::AtomicU32>,
    configs: SpinLock<CachedConfigs>,
}

impl Default for ClientCache {
    fn default() -> Self { Self::new() }
}

impl ClientCache {
    pub fn new() -> Self { Self::with_store(Arc::new(ResumptionStore::default())) }
    pub fn with_store(store: Arc<ResumptionStore>) -> Self {
        Self {
            store,
            clock: Arc::new(core::sync::atomic::AtomicU32::new(0)),
            configs: SpinLock::new(CachedConfigs {
                #[cfg(test)]
                root_count: 0,
                entries: Vec::new(),
            }),
        }
    }
    pub fn store(&self) -> &Arc<ResumptionStore> { &self.store }
    pub fn clear(&self) { self.store.clear(); }
    pub fn config_count(&self) -> usize { self.configs.with(|c| c.entries.len()) }

    pub fn config_for(&self, seconds: u32, alpn: &[&[u8]]) -> Result<Arc<ClientConfig>, rustls::Error> {
        self.config_for_profile(seconds, alpn, TlsVersionProfile::Auto)
    }

    pub fn config_for_profile(&self, seconds: u32, alpn: &[&[u8]], profile: TlsVersionProfile) -> Result<Arc<ClientConfig>, rustls::Error> {
        self.clock.store(seconds, core::sync::atomic::Ordering::Release);
        #[cfg(test)]
        let cur_roots = TEST_ROOTS.lock().unwrap().len();
        self.configs.with(|cache| {
            #[cfg(test)]
            if cache.root_count != cur_roots {
                cache.entries.clear();
                cache.root_count = cur_roots;
            }
            if let Some(pos) = cache.entries.iter().rposition(|(p, a, _)| {
                *p == profile && a.len() == alpn.len() && a.iter().zip(alpn.iter()).all(|(x, y)| x.as_slice() == *y)
            }) {
                let cfg = cache.entries[pos].2.clone();
                touch_mru(&mut cache.entries, pos);
                return Ok(cfg);
            }
            let built = Arc::new(build_config(self.clock.clone(), self.store.clone(), alpn, profile)?);
            if cache.entries.len() >= 16 { cache.entries.remove(0); }
            let key: Vec<Vec<u8>> = alpn.iter().map(|p| p.to_vec()).collect();
            cache.entries.push((profile, key, built.clone()));
            Ok(built)
        })
    }
}

struct SharedTlsBase {
    #[cfg(test)]
    root_count: usize,
    base: Option<(Arc<rustls::crypto::CryptoProvider>, Arc<WebPkiServerVerifier>)>,
}

static SHARED_BASE: SpinLock<SharedTlsBase> = SpinLock::new(SharedTlsBase {
    #[cfg(test)]
    root_count: 0,
    base: None,
});

fn shared_provider_and_verifier() -> Result<(Arc<rustls::crypto::CryptoProvider>, Arc<WebPkiServerVerifier>), rustls::Error> {
    #[cfg(test)]
    let cur_roots = TEST_ROOTS.lock().unwrap().len();
    SHARED_BASE.with(|state| {
        #[cfg(test)]
        let valid = state.base.is_some() && state.root_count == cur_roots;
        #[cfg(not(test))]
        let valid = state.base.is_some();
        if valid {
            let (p, v) = state.base.as_ref().unwrap();
            return Ok((p.clone(), v.clone()));
        }
        let provider = Arc::new(provider::provider(SUPPORTED));
        let mut roots_store = RootCertStore::empty();
        #[cfg(not(test))]
        roots_store.extend(roots().iter().cloned());
        #[cfg(test)]
        {
            let guard = TEST_ROOTS.lock().unwrap();
            roots_store.extend(guard.iter().cloned());
        }
        let verifier = WebPkiServerVerifier::builder_with_provider(Arc::new(roots_store), provider.clone())
            .build()
            .map_err(|_| rustls::Error::General("no roots".into()))?;
        #[cfg(test)]
        { state.root_count = cur_roots; }
        state.base = Some((provider.clone(), verifier.clone()));
        Ok((provider, verifier))
    })
}

fn build_config(clock: Arc<core::sync::atomic::AtomicU32>, store: Arc<ResumptionStore>, alpn: &[&[u8]], profile: TlsVersionProfile) -> Result<ClientConfig, rustls::Error> {
    let (provider, verifier) = shared_provider_and_verifier()?;
    let versions: &[&rustls::SupportedProtocolVersion] = match profile {
        TlsVersionProfile::Auto => &[&rustls::version::TLS13, &rustls::version::TLS12],
        TlsVersionProfile::Tls12Only => &[&rustls::version::TLS12],
    };
    let mut config = ClientConfig::builder_with_details(provider, Arc::new(SharedClock(clock)))
        .with_protocol_versions(versions)?
        .dangerous().with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    config.resumption = rustls::client::Resumption::store(store);
    config.alpn_protocols = alpn.iter().map(|p| p.to_vec()).collect();
    Ok(config)
}
impl Failure {
    fn from_rustls(error: &rustls::Error) -> Self {
        use rustls::{CertificateError, Error as E};
        match error {
            E::InvalidCertificate(CertificateError::BadSignature
                | CertificateError::UnsupportedSignatureAlgorithmContext { .. } | CertificateError::UnsupportedSignatureAlgorithmForPublicKeyContext { .. }) => Self::Signature,
            E::InvalidCertificate(_) | E::NoCertificatesPresented | E::InvalidCertRevocationList(_) => Self::Certificate,
            E::PeerMisbehaved(rustls::PeerMisbehaved::SignedHandshakeWithUnadvertisedSigScheme | rustls::PeerMisbehaved::SignedKxWithWrongAlgorithm) => Self::Signature,
            E::DecryptError | E::InvalidMessage(_) => Self::Record,
            E::AlertReceived(_) | E::PeerIncompatible(_) | E::PeerMisbehaved(_) | E::InappropriateHandshakeMessage { .. } | E::InappropriateMessage { .. } => Self::Handshake,
            _ => Self::Protocol,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage { Handshake, Ready, Finished, Failed(Option<Failure>) }
pub struct Session {
    conn: Option<UnbufferedClientConnection>,
    wire_in: CursorBuf,
    wire_out: CursorBuf,
    plain_out: CursorBuf,
    plain_in: CursorBuf,
    peer_closed: bool,
    stage: Stage,
    resumed: bool,
    negotiated_alpn: Option<Vec<u8>>,
    profile: TlsVersionProfile,
    reached_ready: bool,
    handshake_meta_captured: bool,
}
impl Drop for Session {
    fn drop(&mut self) {
        self.plain_in.scrub();
        self.plain_out.scrub();
    }
}
impl Session {
    /// Starts the handshake with `host`. The kernel-seeded `seed` is mixed into the
    /// service's generator and wiped; `seconds` is the time certificates are checked
    /// at. The session sizes its own queues.
    pub fn start(host: &str, seed: &mut [u8; 32], seconds: u32) -> Result<Self, crate::Error> { Self::start_offering(host, seed, seconds, &[b"http/1.1"]) }
    /// Starts an HTTP handshake with `host`, advertising `h2` and `http/1.1` ALPN.
    pub fn start_http(host: &str, seed: &mut [u8; 32], seconds: u32) -> Result<Self, crate::Error> { Self::start_offering(host, seed, seconds, DEFAULT_HTTP_ALPN) }
    /// Starts an HTTP handshake with `host` reusing `cache` and advertising `h2` and `http/1.1` ALPN.
    pub fn start_http_with_cache(host: &str, seed: &mut [u8; 32], seconds: u32, cache: &ClientCache) -> Result<Self, crate::Error> {
        Self::start_with_cache(host, seed, seconds, DEFAULT_HTTP_ALPN, cache)
    }
    /// As `start`, offering the application protocols `alpn` (most wanted first), such
    /// as `[b"h2", b"http/1.1"]`; `alpn()` says which the server chose.
    pub fn start_offering(host: &str, seed: &mut [u8; 32], seconds: u32, alpn: &[&[u8]]) -> Result<Self, crate::Error> {
        provider::reseed(seed);
        crate::erase(seed);
        if !(1_577_836_800..=4_102_444_799).contains(&seconds) { return Err(crate::Error::Clock); }
        let name = ServerName::try_from(host).map_err(|_| crate::Error::Policy)?.to_owned();
        let clock = Arc::new(core::sync::atomic::AtomicU32::new(seconds));
        let store = Arc::new(ResumptionStore::new(1));
        let config = Arc::new(build_config(clock, store, alpn, TlsVersionProfile::Auto).map_err(|_| crate::Error::Policy)?);
        Self::finish_start(name, config, TlsVersionProfile::Auto)
    }
    /// Starts a handshake reusing `cache`'s `Arc<ClientConfig>` (per ALPN profile)
    /// and `ResumptionStore` so repeat connections to the same origin resume in 1-RTT.
    /// If `host` previously needed a TLS 1.2 fallback, uses `TlsVersionProfile::Tls12Only`.
    pub fn start_with_cache(host: &str, seed: &mut [u8; 32], seconds: u32, alpn: &[&[u8]], cache: &ClientCache) -> Result<Self, crate::Error> {
        provider::reseed(seed);
        crate::erase(seed);
        if !(1_577_836_800..=4_102_444_799).contains(&seconds) { return Err(crate::Error::Clock); }
        let name = ServerName::try_from(host).map_err(|_| crate::Error::Policy)?.to_owned();
        let profile = if cache.store().prefers_tls12(&name) { TlsVersionProfile::Tls12Only } else { TlsVersionProfile::Auto };
        let config = cache.config_for_profile(seconds, alpn, profile).map_err(|_| crate::Error::Policy)?;
        Self::finish_start(name, config, profile)
    }
    /// Starts a TLS 1.2-only compatibility fallback handshake for `host` and remembers
    /// this preference in `cache` for subsequent connections.
    pub fn start_tls12_fallback(host: &str, seed: &mut [u8; 32], seconds: u32, alpn: &[&[u8]], cache: &ClientCache) -> Result<Self, crate::Error> {
        provider::reseed(seed);
        crate::erase(seed);
        if !(1_577_836_800..=4_102_444_799).contains(&seconds) { return Err(crate::Error::Clock); }
        let name = ServerName::try_from(host).map_err(|_| crate::Error::Policy)?.to_owned();
        cache.store().note_tls12_fallback(name.clone());
        let config = cache.config_for_profile(seconds, alpn, TlsVersionProfile::Tls12Only).map_err(|_| crate::Error::Policy)?;
        Self::finish_start(name, config, TlsVersionProfile::Tls12Only)
    }
    pub fn start_with_profile(host: &str, seed: &mut [u8; 32], seconds: u32, alpn: &[&[u8]], cache: &ClientCache, profile: TlsVersionProfile) -> Result<Self, crate::Error> {
        provider::reseed(seed);
        crate::erase(seed);
        if !(1_577_836_800..=4_102_444_799).contains(&seconds) { return Err(crate::Error::Clock); }
        let name = ServerName::try_from(host).map_err(|_| crate::Error::Policy)?.to_owned();
        let config = cache.config_for_profile(seconds, alpn, profile).map_err(|_| crate::Error::Policy)?;
        Self::finish_start(name, config, profile)
    }
    fn finish_start(name: ServerName<'static>, config: Arc<ClientConfig>, profile: TlsVersionProfile) -> Result<Self, crate::Error> {
        let conn = UnbufferedClientConnection::new(config, name).map_err(|_| crate::Error::Policy)?;
        let mut session = Self { conn: Some(conn), wire_in: CursorBuf::new(), wire_out: CursorBuf::new(), plain_out: CursorBuf::new(), plain_in: CursorBuf::new(), peer_closed: false, stage: Stage::Handshake, resumed: false, negotiated_alpn: None, profile, reached_ready: false, handshake_meta_captured: false };
        session.wire_in.try_reserve_exact(WIRE_IN).map_err(|_| crate::Error::Memory)?;
        Ok(session)
    }
    fn fail(&mut self, failure: Option<Failure>) { self.conn = None; self.stage = Stage::Failed(failure); }
    /// Runs the protocol as far as the bytes at hand allow.
    pub fn poll(&mut self) -> Stage {
        for _ in 0..64 {
            let Some(conn) = self.conn.as_mut() else { break };
            let rx_paused = self.plain_in.len() >= QUEUE;
            let incoming = if rx_paused { &mut [][..] } else { self.wire_in.as_mut_slice() };
            let UnbufferedStatus { mut discard, state } = conn.process_tls_records(incoming);
            let mut more = true;
            match state {
                Err(error) => {
                    // A site that drops TCP without a closing alert, after replying, ended normally.
                    let failure = Failure::from_rustls(&error);
                    self.conn = None;
                    self.stage = if self.stage == Stage::Ready && self.peer_closed { Stage::Finished } else { Stage::Failed(Some(failure)) };
                    break;
                }
                Ok(ConnectionState::ReadTraffic(mut traffic)) => {
                    while self.plain_in.len() < QUEUE {
                        let Some(record) = traffic.next_record() else { break };
                        match record {
                            Ok(record) => { discard += record.discard; self.plain_in.extend_from_slice(record.payload); }
                            Err(error) => { let f = Failure::from_rustls(&error); drop(traffic); self.fail(Some(f)); self.wire_in.maybe_compact(); return self.stage; }
                        }
                    }
                }
                Ok(ConnectionState::EncodeTlsData(mut encode)) => {
                    let (at, dst) = self.wire_out.prepare_tail(4096);
                    match encode.encode(dst) {
                        Ok(n) => self.wire_out.commit_tail(at, n),
                        Err(EncodeError::InsufficientSize(need)) => {
                            self.wire_out.commit_tail(at, 0);
                            let (at, dst) = self.wire_out.prepare_tail(need.required_size);
                            match encode.encode(dst) {
                                Ok(n) => self.wire_out.commit_tail(at, n),
                                Err(_) => { self.wire_out.commit_tail(at, 0); drop(encode); self.fail(Some(Failure::Protocol)); self.wire_in.maybe_compact(); return self.stage; }
                            }
                        }
                        Err(_) => { self.wire_out.commit_tail(at, 0); drop(encode); self.fail(Some(Failure::Protocol)); self.wire_in.maybe_compact(); return self.stage; }
                    }
                }
                // Encoded bytes wait in `wire_out` for the caller to take.
                Ok(ConnectionState::TransmitTlsData(transmit)) => transmit.done(),
                Ok(ConnectionState::BlockedHandshake) => {
                    more = false;
                    // Nothing more will come: a partial record left now can never complete.
                    if self.peer_closed { self.fail(Some(Failure::Handshake)); self.wire_in.maybe_compact(); return self.stage; }
                }
                Ok(ConnectionState::WriteTraffic(mut write)) => {
                    self.stage = Stage::Ready;
                    self.reached_ready = true;
                    more = false;
                    // Batch-encrypt queued plaintext in records of up to 16 KiB while there's room.
                    let mut wrote_any = false;
                    while !self.plain_out.is_empty() && self.wire_out.len() < QUEUE {
                        let take = self.plain_out.len().min(16384);
                        let (at, dst) = self.wire_out.prepare_tail(take + 64);
                        match write.encrypt(&self.plain_out.as_slice()[..take], dst) {
                            Ok(n) => { self.wire_out.commit_tail(at, n); self.plain_out.advance_lazy(take); wrote_any = true; }
                            Err(_) => { self.wire_out.commit_tail(at, 0); drop(write); self.plain_out.maybe_compact(); self.fail(Some(Failure::Application)); self.wire_in.maybe_compact(); return self.stage; }
                        }
                    }
                    if wrote_any {
                        self.plain_out.maybe_compact();
                    }
                    if self.plain_out.is_empty() && self.peer_closed && discard == 0 && !rx_paused {
                        // The site closed and no complete record could be decoded; any
                        // partial record left behind is cut short.
                        drop(write);
                        self.conn = None;
                        self.stage = Stage::Finished;
                        self.wire_in.maybe_compact();
                        return self.stage;
                    }
                }
                Ok(ConnectionState::PeerClosed | ConnectionState::Closed) => { more = false; self.conn = None; self.stage = Stage::Finished; }
                Ok(_) => { more = false; }
            }
            if !self.handshake_meta_captured {
                if let Some(conn) = self.conn.as_ref() {
                    if matches!(conn.handshake_kind(), Some(rustls::HandshakeKind::Resumed)) { self.resumed = true; }
                    if self.negotiated_alpn.is_none() {
                        if let Some(proto) = conn.alpn_protocol() { self.negotiated_alpn = Some(proto.to_vec()); }
                    }
                    if self.reached_ready {
                        self.handshake_meta_captured = true;
                    }
                }
            }
            self.wire_in.advance_lazy(discard);
            if !more && discard == 0 { break; }
        }
        self.wire_in.maybe_compact();
        self.stage
    }
    pub fn stage(&self) -> Stage { self.stage }
    /// The TLS protocol profile used by this session.
    pub fn protocol_profile(&self) -> TlsVersionProfile { self.profile }
    /// True when the session failed during handshake under `TlsVersionProfile::Auto`
    /// before reaching `Stage::Ready` for a handshake/protocol/record reason (not
    /// certificate/signature verification failure), so the caller can retry with
    /// [`Session::start_tls12_fallback`].
    pub fn should_retry_tls12(&self) -> bool {
        self.profile == TlsVersionProfile::Auto
            && !self.reached_ready
            && matches!(self.stage, Stage::Failed(Some(Failure::Handshake | Failure::Protocol | Failure::Record)))
    }
    /// True when the handshake resumed a previously cached TLS session (1-RTT).
    pub fn resumed(&self) -> bool {
        self.resumed || matches!(self.conn.as_ref().and_then(|c| c.handshake_kind()), Some(rustls::HandshakeKind::Resumed))
    }
    /// Room for encrypted bytes from the site. None while the reader has a full
    /// queue of plaintext still to take: that holds the site back.
    pub fn wire_room(&self) -> usize { if self.plain_in.len() >= QUEUE { 0 } else { WIRE_IN.saturating_sub(self.wire_in.len()) } }
    pub fn offer_wire(&mut self, bytes: &[u8]) {
        let n = bytes.len().min(WIRE_IN.saturating_sub(self.wire_in.len()));
        self.wire_in.extend_from_slice(&bytes[..n]);
    }
    /// The site will send nothing more: every byte it sent has been offered.
    pub fn peer_closed(&mut self) { self.peer_closed = true; }
    pub fn take_wire(&mut self, out: &mut [u8]) -> usize { self.wire_out.read_into(out) }
    pub fn wire_waiting(&self) -> usize { self.wire_out.len() }
    /// Plaintext bytes `send` takes now.
    pub fn send_room(&self) -> usize { QUEUE.saturating_sub(self.plain_out.len()) }
    pub fn send(&mut self, bytes: &[u8]) -> usize {
        let n = bytes.len().min(QUEUE.saturating_sub(self.plain_out.len()));
        self.plain_out.extend_from_slice(&bytes[..n]);
        n
    }
    /// Plaintext goes out as soon as it's queued; kept for callers that mark the end
    /// of each request.
    pub fn finish_request(&mut self) { self.poll(); }
    pub fn receive(&mut self, out: &mut [u8]) -> usize { self.plain_in.read_into(out) }
    /// The application protocol the server chose by ALPN, once the handshake is done.
    pub fn alpn(&self) -> Option<&[u8]> {
        self.conn.as_ref().and_then(|c| c.alpn_protocol()).or(self.negotiated_alpn.as_deref())
    }
    pub fn drained(&self) -> bool { self.plain_in.is_empty() && matches!(self.stage, Stage::Finished | Stage::Failed(_)) }
    /// The protocol version and suite agreed, once the handshake is done.
    pub fn agreed(&self) -> Option<(rustls::ProtocolVersion, rustls::CipherSuite, Option<rustls::NamedGroup>)> {
        let conn = self.conn.as_ref()?;
        Some((conn.protocol_version()?, conn.negotiated_cipher_suite()?.suite(), conn.negotiated_key_exchange_group().map(|g| g.name())))
    }
}

#[cfg(test)]
mod tests {
    //! Real peers on the host (Python's ssl and `openssl s_server`), with roots made for
    //! each test: keep-alive, every suite and group, and refusal of a stranger.
    use super::*;
    use std::{boxed::Box, format, io::{BufRead, BufReader, Read, Write}, net::TcpStream, process::{Command, Stdio}, string::String, time::{Duration, Instant, SystemTime, UNIX_EPOCH}, vec};
    const HOST: &str = "keepalive.sexos.test";
    const PEER: &str = r#"
import socket,ssl,sys
c=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);c.minimum_version=ssl.TLSVersion.TLSv1_3;c.set_ecdh_curve('prime256v1');c.num_tickets=0
c.load_cert_chain(sys.argv[1],sys.argv[2]);c.set_alpn_protocols(['h2','http/1.1'])
s=socket.socket();s.bind(('127.0.0.1',0));s.listen(4);print(s.getsockname()[1],flush=True)
conns=0;reqs=0
while reqs<3:
 raw,_=s.accept();conns+=1
 t=c.wrap_socket(raw,server_side=True);f=t.makefile('rb');alpn=t.selected_alpn_protocol()
 while True:
  line=f.readline()
  if not line:break
  while f.readline() not in (b'\r\n',b''):pass
  reqs+=1;body=('reply %d to %s'%(reqs,line.split()[1].decode())).encode()
  t.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n'%len(body)+body)
  if reqs==3:break
 t.close()
print('connections=%d requests=%d alpn=%s'%(conns,reqs,alpn),flush=True)
"#;
    fn openssl(dir: &std::path::Path, args: &[&str]) { assert!(Command::new("openssl").args(args).current_dir(dir).stderr(Stdio::null()).status().unwrap().success(), "{:?}", args); }

    /// `openssl s_server -www` on a port it binds itself, already listening when this
    /// returns. Picking a free port first and handing it over races the other tests
    /// doing the same: a client could reach another test's server and fail its handshake.
    fn s_server(dir: &std::path::Path, args: &[&str]) -> (std::process::Child, u16) {
        let mut server = Command::new("openssl").current_dir(dir).args(["s_server", "-www", "-accept", "127.0.0.1:0"]).args(args)
            .stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
        let mut out = BufReader::new(server.stdout.take().unwrap());
        let port = loop {
            let mut line = String::new();
            assert!(out.read_line(&mut line).unwrap() > 0, "s_server ended before listening");
            if let Some(at) = line.trim().strip_prefix("ACCEPT ") { break at.rsplit(':').next().unwrap().parse().unwrap(); }
        };
        // Keep reading what it prints, so a write never meets a closed pipe.
        std::thread::spawn(move || { let _ = std::io::copy(&mut out, &mut std::io::sink()); });
        (server, port)
    }

    /// Tests add roots while others run; a new root rebuilds the shared config, and a
    /// ticket from the old config is then not offered. The resumption test holds the
    /// write side so no root lands between its two connections.
    static ROOTS_FROZEN: std::sync::RwLock<()> = std::sync::RwLock::new(());
    fn push_test_root(der: &'static CertificateDer<'static>) {
        let _pushing = ROOTS_FROZEN.read().unwrap_or_else(|e| e.into_inner());
        TEST_ROOTS.lock().unwrap().push(webpki::anchor_from_trusted_cert(der).unwrap());
    }

    /// A root and a leaf for `host`, signed with `key` ("ec:P-256", "ec:P-384" or "rsa:2048").
    fn chain(dir: &std::path::Path, host: &str, key: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("leaf.ext"), format!("subjectAltName=DNS:{host}\nextendedKeyUsage=serverAuth\nbasicConstraints=CA:FALSE\n")).unwrap();
        let new_key: std::vec::Vec<&str> = match key.split_once(':').unwrap() { ("ec", curve) => vec!["-newkey", "ec", "-pkeyopt", if curve == "P-256" { "ec_paramgen_curve:P-256" } else { "ec_paramgen_curve:P-384" }], _ => vec!["-newkey", "rsa:2048"] };
        let mut ca = vec!["req", "-x509"]; ca.extend(&new_key); ca.extend(["-nodes", "-keyout", "ca.key", "-out", "ca.pem", "-days", "30", "-subj", "/CN=SexOS matrix root", "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign"]);
        openssl(dir, &ca);
        let subject = format!("/CN={host}");
        let mut leaf = vec!["req"]; leaf.extend(&new_key); leaf.extend(["-nodes", "-keyout", "leaf.key", "-out", "leaf.csr", "-subj", &subject]);
        openssl(dir, &leaf);
        openssl(dir, &["x509", "-req", "-in", "leaf.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial", "-out", "leaf.pem", "-days", "30", "-extfile", "leaf.ext"]);
        openssl(dir, &["x509", "-in", "ca.pem", "-outform", "DER", "-out", "ca.der"]);
        let der: &'static CertificateDer<'static> = Box::leak(Box::new(CertificateDer::from(Box::leak(std::fs::read(dir.join("ca.der")).unwrap().into_boxed_slice()) as &'static [u8])));
        push_test_root(der);
    }

    /// Every version, suite and group the session offers, each against OpenSSL's own
    /// server held to just that one: the handshake completes, the agreed parameters
    /// are the ones forced, and a request gets its reply.
    #[test]
    fn every_suite_and_group_meets_openssl() {
        use rustls::{CipherSuite as C, NamedGroup as G, ProtocolVersion as V};
        let cases: &[(&str, &str, &str, &str, V, C, G)] = &[
            ("ec:P-256", "-tls1_3", "TLS_AES_128_GCM_SHA256", "X25519", V::TLSv1_3, C::TLS13_AES_128_GCM_SHA256, G::X25519),
            ("ec:P-256", "-tls1_3", "TLS_AES_256_GCM_SHA384", "P-256", V::TLSv1_3, C::TLS13_AES_256_GCM_SHA384, G::secp256r1),
            ("rsa:2048", "-tls1_3", "TLS_CHACHA20_POLY1305_SHA256", "P-384", V::TLSv1_3, C::TLS13_CHACHA20_POLY1305_SHA256, G::secp384r1),
            ("ec:P-384", "-tls1_3", "TLS_AES_128_GCM_SHA256", "X25519", V::TLSv1_3, C::TLS13_AES_128_GCM_SHA256, G::X25519),
            ("ec:P-256", "-tls1_2", "ECDHE-ECDSA-AES128-GCM-SHA256", "X25519", V::TLSv1_2, C::TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256, G::X25519),
            ("ec:P-384", "-tls1_2", "ECDHE-ECDSA-AES256-GCM-SHA384", "P-384", V::TLSv1_2, C::TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384, G::secp384r1),
            ("ec:P-256", "-tls1_2", "ECDHE-ECDSA-CHACHA20-POLY1305", "P-256", V::TLSv1_2, C::TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256, G::secp256r1),
            ("rsa:2048", "-tls1_2", "ECDHE-RSA-AES128-GCM-SHA256", "P-256", V::TLSv1_2, C::TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256, G::secp256r1),
            ("rsa:2048", "-tls1_2", "ECDHE-RSA-AES256-GCM-SHA384", "X25519", V::TLSv1_2, C::TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384, G::X25519),
            ("rsa:2048", "-tls1_2", "ECDHE-RSA-CHACHA20-POLY1305", "X25519", V::TLSv1_2, C::TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256, G::X25519),
        ];
        for (n, (key, version, suite, group, want_version, want_suite, want_group)) in cases.iter().enumerate() {
            let host = format!("m{n}.matrix.sexos.test");
            let dir = std::env::temp_dir().join(format!("sexos-tls-matrix-{}-{n}", std::process::id()));
            chain(&dir, &host, key);
            // A second on, so a certificate made this second is already valid.
            let seconds = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as u32 + 1;
            let suite_flag = if *version == "-tls1_3" { "-ciphersuites" } else { "-cipher" };
            let (mut server, port) = s_server(&dir, &["-cert", "leaf.pem", "-key", "leaf.key", version, suite_flag, suite, "-groups", group, "-naccept", "1"]);
            let began = Instant::now();
            let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
            socket.set_nonblocking(true).unwrap();
            let mut session = Session::start(&host, &mut [n as u8 + 1; 32], seconds).unwrap();
            let request = format!("GET / HTTP/1.0\r\nHost: {host}\r\n\r\n");
            let (mut sent, mut got) = (false, std::vec::Vec::new());
            loop {
                let mut chunk = [0u8; 8192];
                match socket.read(&mut chunk[..session.wire_room().min(8192)]) { Ok(0) => session.peer_closed(), Ok(k) => session.offer_wire(&chunk[..k]), Err(_) => {} }
                session.poll();
                if session.stage() == Stage::Ready && !sent {
                    assert_eq!(session.agreed(), Some((*want_version, *want_suite, Some(*want_group))), "case {n}: {suite} {group}");
                    assert_eq!(session.send(request.as_bytes()), request.len());
                    session.finish_request();
                    sent = true;
                }
                let k = session.take_wire(&mut chunk);
                if k > 0 { let _ = socket.write_all(&chunk[..k]); }
                let k = session.receive(&mut chunk);
                got.extend_from_slice(&chunk[..k]);
                assert!(!matches!(session.stage(), Stage::Failed(_)), "case {n} {suite} {group}: {:?}", session.stage());
                if session.drained() || got.windows(7).any(|w| w == b"</HTML>" || w == b"</html>") { break; }
                assert!(began.elapsed() < Duration::from_secs(20), "case {n} stuck at {:?}", session.stage());
                std::thread::sleep(Duration::from_millis(1));
            }
            let text = String::from_utf8_lossy(&got);
            assert!(sent && text.starts_with("HTTP/1.0 200"), "case {n}: {text}");
            let _ = server.kill();
            let _ = server.wait();
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// HTTP/2 over TLS: ALPN picks h2, and fifty requests share the one connection.
    #[test]
    fn alpn_h2_carries_fifty_streams_over_one_session() {
        if Command::new("python3").args(["-c", "import h2"]).status().map_or(true, |s| !s.success()) {
            assert!(std::env::var("SEXOS_REQUIRE_H2").is_err(), "python3 h2 missing (pip install h2)");
            return;
        }
        const H2: &str = r#"
import socket,ssl,sys,h2.connection,h2.config,h2.events
c=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);c.load_cert_chain(sys.argv[1],sys.argv[2]);c.set_alpn_protocols(['h2','http/1.1'])
s=socket.socket();s.bind(('127.0.0.1',0));s.listen(1);print(s.getsockname()[1],flush=True)
t=c.wrap_socket(s.accept()[0],server_side=True);alpn=t.selected_alpn_protocol()
h=h2.connection.H2Connection(config=h2.config.H2Configuration(client_side=False));h.initiate_connection();t.sendall(h.data_to_send())
served=0
while served<50:
 d=t.recv(65536)
 if not d:break
 for e in h.receive_data(d):
  if isinstance(e,h2.events.RequestReceived):
   p=dict(e.headers)[b':path'];body=b'stream body for '+p
   h.send_headers(e.stream_id,[(':status','200'),('content-length',str(len(body)))]);h.send_data(e.stream_id,body,end_stream=True);served+=1
 t.sendall(h.data_to_send())
print('served=%d alpn=%s'%(served,alpn),flush=True)
"#;
        let host = "h2.sexos.test";
        let dir = std::env::temp_dir().join(format!("sexos-tls-h2-{}", std::process::id()));
        chain(&dir, host, "ec:P-256");
        let seconds = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as u32 + 1;
        let mut server = Command::new("python3").current_dir(&dir).args(["-c", H2, "leaf.pem", "leaf.key"]).stdout(Stdio::piped()).spawn().unwrap();
        let mut lines = BufReader::new(server.stdout.take().unwrap());
        let mut port = String::new();
        lines.read_line(&mut port).unwrap();
        let mut socket = TcpStream::connect(("127.0.0.1", port.trim().parse::<u16>().unwrap())).unwrap();
        socket.set_nonblocking(true).unwrap();
        let mut session = Session::start_offering(host, &mut [9; 32], seconds, &[b"h2", b"http/1.1"]).unwrap();
        let mut h2 = sex_http::h2::Client::new();
        let (mut asked, mut ended, mut bodies) = (false, 0, std::collections::BTreeMap::<u32, std::vec::Vec<u8>>::new());
        let began = Instant::now();
        while ended < 50 {
            let mut chunk = [0u8; 16384];
            match socket.read(&mut chunk[..session.wire_room().min(16384)]) { Ok(0) => session.peer_closed(), Ok(k) => session.offer_wire(&chunk[..k]), Err(_) => {} }
            session.poll();
            if session.stage() == Stage::Ready {
                if !asked {
                    assert_eq!(session.alpn(), Some(&b"h2"[..]));
                    for n in 0..50 { h2.request(b"GET", b"https", host.as_bytes(), format!("/{n}").as_bytes(), &[], None).unwrap(); }
                    asked = true;
                }
                let out = h2.output();
                if !out.is_empty() { assert_eq!(session.send(&out), out.len()); session.finish_request(); }
                let k = session.receive(&mut chunk);
                if k > 0 { h2.receive(&chunk[..k]).unwrap(); }
                while let Some(e) = h2.event() {
                    match e {
                        sex_http::h2::Event::Data { stream, bytes } => bodies.entry(stream).or_default().extend(bytes),
                        sex_http::h2::Event::End { .. } => ended += 1,
                        _ => {}
                    }
                }
            }
            let k = session.take_wire(&mut chunk);
            if k > 0 { let _ = socket.write_all(&chunk[..k]); }
            assert!(!matches!(session.stage(), Stage::Failed(_)), "{:?}", session.stage());
            assert!(began.elapsed() < Duration::from_secs(30), "stuck: {ended} ended");
            std::thread::sleep(Duration::from_millis(1));
        }
        for (i, (stream, body)) in bodies.iter().enumerate() { assert_eq!(*stream, 1 + 2 * i as u32); assert_eq!(body, format!("stream body for /{i}").as_bytes()); }
        assert_eq!(bodies.len(), 50);
        let _ = socket.write_all(&[]);
        drop(socket);
        let mut summary = String::new();
        lines.read_to_string(&mut summary).unwrap();
        server.wait().unwrap();
        assert_eq!(summary.trim(), "served=50 alpn=h2");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A server whose certificate the public roots don't vouch for is refused, and the
    /// failure says it was the certificate.
    #[test]
    fn an_untrusted_certificate_is_refused() {
        let dir = std::env::temp_dir().join(format!("sexos-tls-untrusted-{}", std::process::id()));
        // Some root is trusted, just not one that signed this server.
        chain(&dir.join("other"), "other.sexos.test", "ec:P-256");
        // A self-signed leaf that no test root (and no public root) signed.
        openssl(&dir, &["req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-keyout", "leaf.key", "-out", "leaf.pem", "-days", "30", "-subj", "/CN=stranger.sexos.test", "-addext", "subjectAltName=DNS:stranger.sexos.test"]);
        let (mut server, port) = s_server(&dir, &["-cert", "leaf.pem", "-key", "leaf.key", "-naccept", "1"]);
        let began = Instant::now();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket.set_nonblocking(true).unwrap();
        let seconds = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as u32;
        let mut session = Session::start("stranger.sexos.test", &mut [9; 32], seconds).unwrap();
        while !matches!(session.stage(), Stage::Failed(_)) {
            let mut chunk = [0u8; 8192];
            match socket.read(&mut chunk[..session.wire_room().min(8192)]) { Ok(0) => session.peer_closed(), Ok(k) => session.offer_wire(&chunk[..k]), Err(_) => {} }
            session.poll();
            let k = session.take_wire(&mut chunk);
            if k > 0 { let _ = socket.write_all(&chunk[..k]); }
            assert_ne!(session.stage(), Stage::Ready);
            assert!(began.elapsed() < Duration::from_secs(20), "stuck at {:?}", session.stage());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(session.stage(), Stage::Failed(Some(Failure::Certificate)));
        let _ = server.kill();
        let _ = server.wait();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A site that sends part of a record and hangs up ends the session, never leaves
    /// it waiting for bytes that can't come.
    #[test]
    fn a_record_cut_short_by_the_close_ends_the_session() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let peer = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut hello = [0u8; 2048];
            let _ = s.read(&mut hello);
            // A handshake record header promising 512 bytes, then three of them.
            s.write_all(&[22, 3, 3, 2, 0, 2, 0, 0]).unwrap();
        });
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket.set_nonblocking(true).unwrap();
        let seconds = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as u32;
        chain(&std::env::temp_dir().join(format!("sexos-tls-cut-{}", std::process::id())), "cut.sexos.test", "ec:P-256");
        let mut session = Session::start("cut.sexos.test", &mut [5; 32], seconds).unwrap();
        let began = Instant::now();
        while !matches!(session.stage(), Stage::Failed(_)) {
            let mut chunk = [0u8; 4096];
            match socket.read(&mut chunk) { Ok(0) => session.peer_closed(), Ok(k) => session.offer_wire(&chunk[..k]), Err(_) => {} }
            session.poll();
            let k = session.take_wire(&mut chunk);
            if k > 0 { let _ = socket.write_all(&chunk[..k]); }
            assert!(began.elapsed() < Duration::from_secs(10), "stuck at {:?}", session.stage());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(session.drained());
        peer.join().unwrap();
    }

    #[test]
    fn one_session_carries_several_requests() {
        let dir = std::env::temp_dir().join(format!("sexos-open-tls-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("leaf.ext"), format!("subjectAltName=DNS:{HOST}\nextendedKeyUsage=serverAuth\nbasicConstraints=CA:FALSE\n")).unwrap();
        openssl(&dir, &["req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-keyout", "ca.key", "-out", "ca.pem", "-days", "30", "-subj", "/CN=SexOS keep-alive test root", "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign"]);
        openssl(&dir, &["req", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-keyout", "leaf.key", "-out", "leaf.csr", "-subj", &format!("/CN={HOST}")]);
        openssl(&dir, &["x509", "-req", "-in", "leaf.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial", "-out", "leaf.pem", "-days", "30", "-extfile", "leaf.ext"]);
        openssl(&dir, &["x509", "-in", "ca.pem", "-outform", "DER", "-out", "ca.der"]);
        let der: &'static CertificateDer<'static> = Box::leak(Box::new(CertificateDer::from(Box::leak(std::fs::read(dir.join("ca.der")).unwrap().into_boxed_slice()) as &'static [u8])));
        push_test_root(der);

        let mut peer = Command::new("python3").args(["-c", PEER, dir.join("leaf.pem").to_str().unwrap(), dir.join("leaf.key").to_str().unwrap()]).stdout(Stdio::piped()).spawn().unwrap();
        let mut out = BufReader::new(peer.stdout.take().unwrap());
        let mut port = String::new();
        out.read_line(&mut port).unwrap();
        let mut socket = TcpStream::connect(("127.0.0.1", port.trim().parse::<u16>().unwrap())).unwrap();
        socket.set_nonblocking(true).unwrap();

        let seconds = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as u32;
        let mut session = Session::start(HOST, &mut [7u8; 32], seconds).unwrap();
        // Moves bytes between the socket and the session until `done` says so.
        let mut pump = |session: &mut Session, done: &mut dyn FnMut(&mut Session) -> bool| {
            let began = Instant::now();
            loop {
                let mut chunk = [0u8; 4096];
                match socket.read(&mut chunk[..session.wire_room().min(4096)]) { Ok(0) => session.peer_closed(), Ok(n) => session.offer_wire(&chunk[..n]), Err(_) => {} }
                session.poll();
                let n = session.take_wire(&mut chunk);
                if n > 0 { socket.write_all(&chunk[..n]).unwrap(); }
                if done(session) { return; }
                assert!(!matches!(session.stage(), Stage::Failed(_)), "{:?}", session.stage());
                assert!(began.elapsed() < Duration::from_secs(20), "stuck at {:?}", session.stage());
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        pump(&mut session, &mut |s| s.stage() == Stage::Ready);
        for n in 1..=3 {
            let request = format!("GET /item/{n} HTTP/1.1\r\nHost: {HOST}\r\n\r\n");
            assert_eq!(session.send(request.as_bytes()), request.len());
            session.finish_request();
            let want = format!("reply {n} to /item/{n}");
            let mut got = Vec::new();
            pump(&mut session, &mut |s| {
                let mut buf = [0u8; 512];
                let k = s.receive(&mut buf);
                got.extend_from_slice(&buf[..k]);
                got.ends_with(want.as_bytes())
            });
            assert!(String::from_utf8_lossy(&got).starts_with("HTTP/1.1 200 OK"), "{}", String::from_utf8_lossy(&got));
        }
        let mut summary = String::new();
        out.read_line(&mut summary).unwrap();
        assert_eq!(summary.trim(), "connections=1 requests=3 alpn=http/1.1");
        let _ = peer.wait();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resumption_store_lru_evicts_oldest_entries() {
        use rustls::client::ClientSessionStore;
        let store = ResumptionStore::new(2);
        let a = ServerName::try_from("a.sexos.test").unwrap().to_owned();
        let b = ServerName::try_from("b.sexos.test").unwrap().to_owned();
        let c = ServerName::try_from("c.sexos.test").unwrap().to_owned();
        store.set_kx_hint(a.clone(), rustls::NamedGroup::X25519);
        store.set_kx_hint(b.clone(), rustls::NamedGroup::secp256r1);
        // Touch `a` so `b` becomes the LRU entry.
        assert_eq!(store.kx_hint(&a), Some(rustls::NamedGroup::X25519));
        store.set_kx_hint(c.clone(), rustls::NamedGroup::secp384r1);
        assert_eq!(store.kx_hint(&b), None);
        assert_eq!(store.kx_hint(&a), Some(rustls::NamedGroup::X25519));
        assert_eq!(store.kx_hint(&c), Some(rustls::NamedGroup::secp384r1));
        store.clear();
        assert_eq!(store.kx_hint(&a), None);
    }

    /// Two sequential TLS 1.3 connections to the same host sharing a `ClientCache`:
    /// the first performs a full handshake and stores NewSessionTicket(s), the second
    /// resumes in 1-RTT (`resumed() == true`) while reusing the cached `Arc<ClientConfig>`.
    #[test]
    fn second_connection_to_same_host_resumes_tls_session() {
        const RESUME_PEER: &str = r#"
import socket,ssl,sys
c=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
c.minimum_version=ssl.TLSVersion.TLSv1_3
c.num_tickets=2
c.load_cert_chain(sys.argv[1],sys.argv[2])
c.set_alpn_protocols(['h2','http/1.1'])
s=socket.socket();s.bind(('127.0.0.1',0));s.listen(4);print(s.getsockname()[1],flush=True)
reused=[]
for _ in range(4):
 raw,_=s.accept()
 t=c.wrap_socket(raw,server_side=True)
 reused.append(1 if t.session_reused else 0)
 req=t.recv(4096)
 t.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK')
 t.close()
print('reused='+','.join(map(str,reused)),flush=True)
"#;
        let host = "resume.sexos.test";
        let dir = std::env::temp_dir().join(format!("sexos-tls-resume-{}", std::process::id()));
        chain(&dir, host, "ec:P-256");
        // Hold the write side so no concurrent test pushes a new test root and forces
        // ClientCache::config_for to rebuild ClientConfig with a new WebPkiServerVerifier
        // (rustls rejects cached tickets whose verifier does not match the active config).
        let _frozen = ROOTS_FROZEN.write().unwrap_or_else(|e| e.into_inner());
        let seconds = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as u32 + 1;
        let mut peer = Command::new("python3")
            .args(["-c", RESUME_PEER, dir.join("leaf.pem").to_str().unwrap(), dir.join("leaf.key").to_str().unwrap()])
            .stdout(Stdio::piped()).spawn().unwrap();
        let mut out = BufReader::new(peer.stdout.take().unwrap());
        let mut port_line = String::new();
        out.read_line(&mut port_line).unwrap();
        let port: u16 = port_line.trim().parse().unwrap();

        let cache = ClientCache::new();
        let mut resumed_flags = Vec::new();
        for conn_idx in 0..4u8 {
            let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
            socket.set_nonblocking(true).unwrap();
            let mut session = Session::start_with_cache(host, &mut [conn_idx + 11; 32], seconds + conn_idx as u32, &[b"h2", b"http/1.1"], &cache).unwrap();
            let req = format!("GET /r{conn_idx} HTTP/1.1\r\nHost: {host}\r\n\r\n");
            let (mut sent, mut got) = (false, Vec::new());
            let began = Instant::now();
            loop {
                let mut chunk = [0u8; 4096];
                match socket.read(&mut chunk[..session.wire_room().min(4096)]) {
                    Ok(0) => session.peer_closed(),
                    Ok(k) => session.offer_wire(&chunk[..k]),
                    Err(_) => {}
                }
                session.poll();
                if session.stage() == Stage::Ready && !sent {
                    assert_eq!(session.alpn(), Some(&b"h2"[..]));
                    assert_eq!(session.send(req.as_bytes()), req.len());
                    session.finish_request();
                    sent = true;
                }
                let k = session.take_wire(&mut chunk);
                if k > 0 { let _ = socket.write_all(&chunk[..k]); }
                let k = session.receive(&mut chunk);
                got.extend_from_slice(&chunk[..k]);
                assert!(!matches!(session.stage(), Stage::Failed(_)), "conn {conn_idx}: {:?}", session.stage());
                if session.drained() { break; }
                assert!(began.elapsed() < Duration::from_secs(20), "conn {conn_idx} stuck at {:?}", session.stage());
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(got.ends_with(b"OK"), "conn {conn_idx}: {:?}", String::from_utf8_lossy(&got));
            if conn_idx == 0 {
                assert!(cache.store().tls13_ticket_count() > 0, "first connection must ingest NewSessionTicket");
            }
            resumed_flags.push(session.resumed());
            assert_eq!(cache.config_count(), 1, "Arc<ClientConfig> must be reused across connections");
        }
        assert_eq!(resumed_flags, vec![false, true, true, true], "every follow-up connection must resume TLS session: {resumed_flags:?}");
        let mut summary = String::new();
        out.read_line(&mut summary).unwrap();
        assert_eq!(summary.trim(), "reused=0,1,1,1", "server and client agree on which connections resumed");
        let _ = peer.wait();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tls12_compatibility_fallback_recovers_when_tls13_rejected() {
        let host = "tls12only.sexos.test";
        let dir = std::env::temp_dir().join(format!("sexos-tls12-fb-{}", std::process::id()));
        chain(&dir, host, "ec:P-256");
        let seconds = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as u32 + 1;
        // 1. Simulated middlebox/legacy server that rejects TLS 1.3 ClientHello with handshake_failure alert.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let reject_port = listener.local_addr().unwrap().port();
        let reject_peer = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut hello = [0u8; 2048];
            let _ = s.read(&mut hello);
            // TLS fatal handshake_failure alert (21, 3.3, len 2, fatal=2, handshake_failure=40).
            let _ = s.write_all(&[21, 3, 3, 0, 2, 2, 40]);
        });
        let cache = ClientCache::new();
        let mut s1 = TcpStream::connect(("127.0.0.1", reject_port)).unwrap();
        s1.set_nonblocking(true).unwrap();
        let mut session = Session::start_http_with_cache(host, &mut [21; 32], seconds, &cache).unwrap();
        assert_eq!(session.protocol_profile(), TlsVersionProfile::Auto);
        let began = Instant::now();
        while !matches!(session.stage(), Stage::Failed(_)) {
            let mut chunk = [0u8; 4096];
            match s1.read(&mut chunk[..session.wire_room().min(4096)]) {
                Ok(0) => session.peer_closed(),
                Ok(k) => session.offer_wire(&chunk[..k]),
                Err(_) => {}
            }
            session.poll();
            let k = session.take_wire(&mut chunk);
            if k > 0 { let _ = s1.write_all(&chunk[..k]); }
            assert!(began.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(session.should_retry_tls12());
        reject_peer.join().unwrap();

        // 2. Retry against a real TLS 1.2-only OpenSSL server using start_tls12_fallback.
        let (mut server, port) = s_server(&dir, &["-cert", "leaf.pem", "-key", "leaf.key", "-tls1_2", "-alpn", "http/1.1", "-naccept", "2"]);
        let mut s2 = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s2.set_nonblocking(true).unwrap();
        let mut fb = Session::start_tls12_fallback(host, &mut [22; 32], seconds, DEFAULT_HTTP_ALPN, &cache).unwrap();
        assert_eq!(fb.protocol_profile(), TlsVersionProfile::Tls12Only);
        let req = format!("GET / HTTP/1.0\r\nHost: {host}\r\n\r\n");
        let (mut sent, mut got) = (false, Vec::new());
        let began = Instant::now();
        loop {
            let mut chunk = [0u8; 4096];
            match s2.read(&mut chunk[..fb.wire_room().min(4096)]) {
                Ok(0) => fb.peer_closed(),
                Ok(k) => fb.offer_wire(&chunk[..k]),
                Err(_) => {}
            }
            fb.poll();
            if fb.stage() == Stage::Ready && !sent {
                assert_eq!(fb.agreed().map(|a| a.0), Some(rustls::ProtocolVersion::TLSv1_2));
                assert_eq!(fb.alpn(), Some(&b"http/1.1"[..]));
                fb.send(req.as_bytes());
                fb.finish_request();
                sent = true;
            }
            let k = fb.take_wire(&mut chunk);
            if k > 0 { let _ = s2.write_all(&chunk[..k]); }
            let k = fb.receive(&mut chunk);
            got.extend_from_slice(&chunk[..k]);
            assert!(!matches!(fb.stage(), Stage::Failed(_)), "{:?}", fb.stage());
            if fb.drained() || got.windows(7).any(|w| w == b"</HTML>" || w == b"</html>") { break; }
            assert!(began.elapsed() < Duration::from_secs(15));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(String::from_utf8_lossy(&got).starts_with("HTTP/1.0 200"));

        // 3. Subsequent connection to the same host automatically selects Tls12Only from cache.
        let auto_cached = Session::start_http_with_cache(host, &mut [23; 32], seconds, &cache).unwrap();
        assert_eq!(auto_cached.protocol_profile(), TlsVersionProfile::Tls12Only);

        let _ = server.kill();
        let _ = server.wait();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(unexpected_cfgs)]
    fn provider_suites_prioritize_chacha20_under_soft_crypto_and_keep_all_suites() {
        use rustls::CipherSuite as C;
        let expected_set = [
            C::TLS13_CHACHA20_POLY1305_SHA256,
            C::TLS13_AES_128_GCM_SHA256,
            C::TLS13_AES_256_GCM_SHA384,
            C::TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256,
            C::TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256,
            C::TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256,
            C::TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
            C::TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384,
            C::TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
        ];

        // Soft-crypto preference: ChaCha20-Poly1305 leads both TLS 1.3 and TLS 1.2.
        let soft: std::vec::Vec<C> = provider::suites_for(true).iter().map(|s| s.suite()).collect();
        assert_eq!(soft.len(), expected_set.len());
        assert_eq!(soft[0], C::TLS13_CHACHA20_POLY1305_SHA256);
        assert_eq!(soft[3], C::TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256);
        assert_eq!(soft[4], C::TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256);
        for suite in expected_set {
            assert!(soft.contains(&suite), "soft suites missing {suite:?}");
        }

        // Hardware AES preference: AES-128-GCM leads both TLS 1.3 and TLS 1.2.
        let hw: std::vec::Vec<C> = provider::suites_for(false).iter().map(|s| s.suite()).collect();
        assert_eq!(hw.len(), expected_set.len());
        assert_eq!(hw[0], C::TLS13_AES_128_GCM_SHA256);
        assert_eq!(hw[3], C::TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256);
        assert_eq!(hw[4], C::TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256);
        for suite in expected_set {
            assert!(hw.contains(&suite), "hw suites missing {suite:?}");
        }

        // Active build configuration matches `cfg!(any(aes_force_soft, polyval_force_soft))`.
        let active: std::vec::Vec<C> = provider::suites().iter().map(|s| s.suite()).collect();
        let expect_soft = cfg!(any(aes_force_soft, polyval_force_soft));
        assert_eq!(active, if expect_soft { soft } else { hw });
    }

    #[derive(Debug)]
    struct TestP256Key(p256::ecdsa::SigningKey);
    #[derive(Debug)]
    struct TestP256Signer(p256::ecdsa::SigningKey);
    impl rustls::sign::Signer for TestP256Signer {
        fn sign(&self, message: &[u8]) -> Result<Vec<u8>, rustls::Error> {
            use p256::ecdsa::signature::Signer as _;
            let sig: p256::ecdsa::DerSignature = self.0.sign(message);
            Ok(sig.as_bytes().to_vec())
        }
        fn scheme(&self) -> SignatureScheme { SignatureScheme::ECDSA_NISTP256_SHA256 }
    }
    impl rustls::sign::SigningKey for TestP256Key {
        fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn rustls::sign::Signer>> {
            offered.contains(&SignatureScheme::ECDSA_NISTP256_SHA256)
                .then(|| Box::new(TestP256Signer(self.0.clone())) as Box<dyn rustls::sign::Signer>)
        }
        fn algorithm(&self) -> rustls::SignatureAlgorithm { rustls::SignatureAlgorithm::ECDSA }
    }

    fn load_p256_leaf_certified_key(dir: &std::path::Path) -> rustls::sign::CertifiedKey {
        openssl(dir, &["x509", "-in", "leaf.pem", "-outform", "DER", "-out", "leaf.der"]);
        openssl(dir, &["ec", "-in", "leaf.key", "-outform", "DER", "-out", "leaf.key.der"]);
        let cert_der = CertificateDer::from(std::fs::read(dir.join("leaf.der")).unwrap());
        let key_der = std::fs::read(dir.join("leaf.key.der")).unwrap();
        // RFC 5915 SEC1 ECPrivateKey: 30 <len> 02 01 01 04 20 <32-byte scalar> ...
        assert!(key_der.len() >= 39 && key_der[2..7] == [0x02, 0x01, 0x01, 0x04, 0x20], "unexpected SEC1 DER header");
        let signing = p256::ecdsa::SigningKey::from_slice(&key_der[7..39]).unwrap();
        rustls::sign::CertifiedKey::new(vec![cert_der], Arc::new(TestP256Key(signing)))
    }

    fn pump_server_handshake(
        server: &mut rustls::server::UnbufferedServerConnection,
        srv_in: &mut CursorBuf,
        srv_out: &mut Vec<u8>,
    ) -> bool {
        let mut ready = false;
        for _ in 0..64 {
            let UnbufferedStatus { mut discard, state } = server.process_tls_records(srv_in.as_mut_slice());
            let mut more = true;
            match state.unwrap() {
                ConnectionState::ReadTraffic(mut t) => {
                    while let Some(r) = t.next_record() { discard += r.unwrap().discard; }
                }
                ConnectionState::EncodeTlsData(mut enc) => {
                    let mut tmp = [0u8; 4096];
                    match enc.encode(&mut tmp) {
                        Ok(n) => srv_out.extend_from_slice(&tmp[..n]),
                        Err(EncodeError::InsufficientSize(need)) => {
                            let mut big = vec![0u8; need.required_size];
                            let n = enc.encode(&mut big).unwrap();
                            srv_out.extend_from_slice(&big[..n]);
                        }
                        Err(e) => panic!("server encode failed: {e:?}"),
                    }
                }
                ConnectionState::TransmitTlsData(tx) => tx.done(),
                ConnectionState::BlockedHandshake => more = false,
                ConnectionState::WriteTraffic(_) => { ready = true; more = false; }
                _ => more = false,
            }
            srv_in.consume(discard);
            if !more && discard == 0 { break; }
        }
        ready
    }

    fn encrypt_server_record(server: &mut rustls::server::UnbufferedServerConnection, plain: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; plain.len() + 64];
        loop {
            let UnbufferedStatus { discard, state } = server.process_tls_records(&mut []);
            assert_eq!(discard, 0);
            match state.unwrap() {
                ConnectionState::WriteTraffic(mut wt) => {
                    let n = wt.encrypt(plain, &mut out).unwrap();
                    out.truncate(n);
                    return out;
                }
                ConnectionState::EncodeTlsData(mut enc) => {
                    let mut tmp = [0u8; 4096];
                    let _ = enc.encode(&mut tmp);
                }
                ConnectionState::TransmitTlsData(tx) => tx.done(),
                other => panic!("unexpected server state while encrypting: {other:?}"),
            }
        }
    }

    fn in_memory_handshake(
        host: &str,
        dir: &std::path::Path,
        seconds: u32,
        server_suites: Option<Vec<rustls::SupportedCipherSuite>>,
    ) -> (Session, rustls::server::UnbufferedServerConnection) {
        let mut session = Session::start(host, &mut [0x33; 32], seconds).unwrap();
        let mut prov = provider::provider(SUPPORTED);
        if let Some(suites) = server_suites {
            prov.cipher_suites = suites;
        }
        let clock = Arc::new(SharedClock(Arc::new(core::sync::atomic::AtomicU32::new(seconds))));
        let cert_key = load_p256_leaf_certified_key(dir);
        let mut scfg = rustls::ServerConfig::builder_with_details(Arc::new(prov), clock)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_no_client_auth()
            .with_cert_resolver(Arc::new(rustls::sign::SingleCertAndKey::from(cert_key)));
        scfg.ignore_client_order = false;
        let mut server = rustls::server::UnbufferedServerConnection::new(Arc::new(scfg)).unwrap();
        let mut srv_in = CursorBuf::new();
        let mut s2c = Vec::new();
        let mut srv_ready = false;
        for _ in 0..64 {
            session.poll();
            let mut tmp = [0u8; 16384];
            loop {
                let n = session.take_wire(&mut tmp);
                if n == 0 { break; }
                srv_in.extend_from_slice(&tmp[..n]);
            }
            if pump_server_handshake(&mut server, &mut srv_in, &mut s2c) {
                srv_ready = true;
            }
            if !s2c.is_empty() {
                let take = s2c.len().min(session.wire_room());
                session.offer_wire(&s2c[..take]);
                s2c.drain(..take);
            }
            session.poll();
            if session.stage() == Stage::Ready && srv_ready && s2c.is_empty() && session.wire_waiting() == 0 {
                break;
            }
        }
        assert_eq!(session.stage(), Stage::Ready);
        assert!(srv_ready);
        (session, server)
    }

    #[test]
    fn wire_in_batches_four_16kib_records_and_enforces_hard_cap_under_flood() {
        let host = "batch.sexos.test";
        let dir = std::env::temp_dir().join(format!("sexos-tls-batch-{}", std::process::id()));
        chain(&dir, host, "ec:P-256");
        let seconds = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as u32 + 1;

        // 1. Fresh session reserves exact WIRE_IN and enforces hard cap without reallocation.
        let mut cap_probe = Session::start(host, &mut [0x44; 32], seconds).unwrap();
        assert_eq!(cap_probe.wire_room(), WIRE_IN);
        assert_eq!(cap_probe.send_room(), QUEUE);
        let init_cap = cap_probe.wire_in.buf.capacity();
        assert_eq!(init_cap, WIRE_IN);
        cap_probe.offer_wire(&vec![0xAB; WIRE_IN * 3]);
        assert_eq!(cap_probe.wire_in.len(), WIRE_IN);
        assert_eq!(cap_probe.wire_in.buf.capacity(), init_cap, "wire_in must never reallocate past WIRE_IN");
        assert_eq!(cap_probe.wire_room(), 0);

        // 2. Real TLS 1.3 handshake honors active suite priority, accepts 4x 16 KiB records in 1 poll.
        let (mut session, mut server) = in_memory_handshake(host, &dir, seconds, None);
        let want_first = provider::suites()[0].suite();
        assert_eq!(session.agreed().map(|a| a.1), Some(want_first));

        let mut four_wire = Vec::new();
        let mut expected_plain = Vec::with_capacity(4 * 16384);
        for rec_idx in 0..4u8 {
            let block = vec![rec_idx.wrapping_mul(53).wrapping_add(11); 16384];
            expected_plain.extend_from_slice(&block);
            four_wire.extend_from_slice(&encrypt_server_record(&mut server, &block));
        }
        assert!(four_wire.len() <= session.wire_room(), "WIRE_IN must hold 4 full 16 KiB TLS 1.3 records");
        session.offer_wire(&four_wire);
        assert_eq!(session.poll(), Stage::Ready);
        assert_eq!(session.wire_in.len(), 0, "single poll() must decrypt all 4 records");

        let mut got = vec![0u8; 4 * 16384];
        let n = session.receive(&mut got);
        assert_eq!(n, 4 * 16384);
        assert_eq!(got, expected_plain);

        // 3. Hostile flood: feeding 16 records without calling receive() hits hard cap cleanly (zero OOM).
        let mut flood_expected = Vec::new();
        let mut pending_wire = Vec::new();
        for rec_idx in 0..16u8 {
            let block = vec![rec_idx.wrapping_add(0x80); 16384];
            flood_expected.extend_from_slice(&block);
            pending_wire.extend_from_slice(&encrypt_server_record(&mut server, &block));
        }
        let mut fed = 0usize;
        while fed < pending_wire.len() {
            let before_len = session.wire_in.len();
            let offer = (pending_wire.len() - fed).min(16384);
            // Offer ignoring wire_room() to verify hard bounds even under a hostile/misbehaving caller.
            let accepted = offer.min(WIRE_IN.saturating_sub(before_len));
            session.offer_wire(&pending_wire[fed..fed + offer]);
            fed += accepted;
            session.poll();
            assert!(session.wire_in.len() <= WIRE_IN, "wire_in exceeded hard cap");
            assert!(session.plain_in.len() <= QUEUE + 16384, "plain_in exceeded hard cap under flood");
            if session.wire_room() == 0 && accepted == 0 {
                break;
            }
        }
        assert_eq!(session.wire_room(), 0, "wire_room must close once plain_in >= QUEUE");
        assert!(session.plain_in.len() >= QUEUE);

        // 4. Mark peer_closed while rx_paused with unread trailing records still in wire_in, then drain!
        // Feed only the bytes that fit once drained; first test peer_closed with whatever is already in wire_in.
        let buffered_total = fed;
        // Truncate flood_expected to complete records within `buffered_total` only if we finish feeding all of pending_wire.
        // Instead, keep feeding remaining `pending_wire[fed..]` as we drain `plain_in`, then close when all offered!
        let mut drained_flood = Vec::with_capacity(flood_expected.len());
        let mut read_buf = [0u8; 64 * 1024];
        // Prove peer_closed does NOT drop records while rx_paused: mark peer_closed once all bytes are in wire_in.
        let mut closed_marked = false;
        let _ = buffered_total;
        for _ in 0..64 {
            if fed < pending_wire.len() {
                let room = session.wire_room();
                let take = room.min(pending_wire.len() - fed);
                if take > 0 {
                    session.offer_wire(&pending_wire[fed..fed + take]);
                    fed += take;
                }
            }
            if fed == pending_wire.len() && !closed_marked {
                session.peer_closed();
                closed_marked = true;
            }
            session.poll();
            let k = session.receive(&mut read_buf);
            if k > 0 {
                drained_flood.extend_from_slice(&read_buf[..k]);
            }
            if session.drained() {
                break;
            }
        }
        assert_eq!(session.stage(), Stage::Finished);
        assert_eq!(drained_flood.len(), flood_expected.len());
        assert_eq!(drained_flood, flood_expected);

        // 5. AES-GCM-only server still negotiates TLS13_AES_128_GCM_SHA256 seamlessly even when ChaCha20 leads.
        let aes_only: Vec<_> = provider::suites()
            .into_iter()
            .filter(|s| s.suite() == rustls::CipherSuite::TLS13_AES_128_GCM_SHA256)
            .collect();
        let (mut aes_sess, mut aes_srv) = in_memory_handshake(host, &dir, seconds, Some(aes_only));
        assert_eq!(aes_sess.agreed().map(|a| a.1), Some(rustls::CipherSuite::TLS13_AES_128_GCM_SHA256));
        let rec = encrypt_server_record(&mut aes_srv, b"aes-gcm fallback ok");
        aes_sess.offer_wire(&rec);
        assert_eq!(aes_sess.poll(), Stage::Ready);
        let mut msg = [0u8; 64];
        let n = aes_sess.receive(&mut msg);
        assert_eq!(&msg[..n], b"aes-gcm fallback ok");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
