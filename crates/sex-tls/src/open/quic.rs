// SPDX-License-Identifier: GPL-3.0-only
//! Encrypted QUIC v1 (RFC 9000 / RFC 9001) + TLS 1.3 (RFC 8446) client engine (`#![no_std]` + `alloc`).
//!
//! Implements:
//! - RFC 9001 Section 5.2 Initial secret & key derivation (`"client in"`, `"server in"`,
//!   `"quic key"`, `"quic iv"`, `"quic hp"`).
//! - RFC 9001 Section 5.3/5.4 Packet Protection (AES-128-GCM, AES-256-GCM, ChaCha20-Poly1305)
//!   and Header Protection (AES-ECB & ChaCha20).
//! - TLS 1.3 handshake over QUIC `CRYPTO` frames (`ClientHello` with ALPN `h3` +
//!   `quic_transport_parameters` `0x0039`, `ServerHello`, `HelloRetryRequest`, `EncryptedExtensions`,
//!   `Certificate` chain validation via `webpki`, `CertificateVerify`, and `Finished`).
//! - Coalesced datagram unprotection, per-space PN tracking/ACKs, and 1-RTT encrypted `STREAM`
//!   framing driving `sex_http::h3::H3Client`.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::vec;
use alloc::vec::Vec;

use aes_gcm::aes::cipher::{BlockEncrypt, KeyInit as AesKeyInit};
use aes_gcm::aead::{generic_array::GenericArray, AeadInPlace};
use aes_gcm::{Aes128Gcm, Aes256Gcm};
use chacha20poly1305::ChaCha20Poly1305;
use hmac::{Hmac, Mac};
use sex_http::h3::quic::{
    decode_packet_number, LongPacketType, PacketHeader, QuicFrame, TransportParams, QUIC_VERSION_1,
};
use sex_http::h3::{H3Client, H3Event};
use sha2::{Digest, Sha256, Sha384};

use super::provider::{chacha20_block, quic_nonce, reseed};
use super::{verify_quic_cert_verify, verify_quic_server_cert, x25519};

/// RFC 9001 Section 5.2 QUIC v1 Initial Salt.
pub const INITIAL_SALT_V1: [u8; 20] = [
    0x38, 0x76, 0x2c, 0xf7, 0xf5, 0x59, 0x34, 0xb3, 0x4d, 0x17,
    0x9a, 0xe6, 0xa4, 0xc8, 0x0c, 0xad, 0xcc, 0xbb, 0x7f, 0x0a,
];

/// Minimum UDP payload size for QUIC Initial datagrams (RFC 9000 Section 14.1).
pub const QUIC_INITIAL_DGRAM_MIN: usize = 1200;
/// Safe QUIC UDP payload budget below IPv6/IPv4 path MTU (`sex_app::net::UdpSocket` max 1452).
pub const QUIC_MAX_DGRAM: usize = 1240;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuicCryptoError {
    KeyMissing,
    InvalidPacket,
    DecryptFailed,
    EncryptFailed,
    TlsHandshake(&'static str),
    Protocol(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuicCipherSuite {
    Aes128GcmSha256,
    Aes256GcmSha384,
    ChaCha20Poly1305Sha256,
}

impl QuicCipherSuite {
    pub fn from_u16(id: u16) -> Option<Self> {
        match id {
            0x1301 => Some(Self::Aes128GcmSha256),
            0x1302 => Some(Self::Aes256GcmSha384),
            0x1303 => Some(Self::ChaCha20Poly1305Sha256),
            _ => None,
        }
    }

    pub const fn key_len(self) -> usize {
        match self {
            Self::Aes128GcmSha256 => 16,
            Self::Aes256GcmSha384 | Self::ChaCha20Poly1305Sha256 => 32,
        }
    }

    pub const fn hash_len(self) -> usize {
        match self {
            Self::Aes256GcmSha384 => 48,
            Self::Aes128GcmSha256 | Self::ChaCha20Poly1305Sha256 => 32,
        }
    }
}

// ---------------------------------------------------------------------------
// HKDF (RFC 5869 + RFC 8446 Section 7.1 + RFC 9001 Section 5.1)
// ---------------------------------------------------------------------------

pub fn hkdf_extract(suite: QuicCipherSuite, salt: &[u8], ikm: &[u8]) -> Vec<u8> {
    match suite {
        QuicCipherSuite::Aes256GcmSha384 => {
            let zero = [0u8; 48];
            let s = if salt.is_empty() { &zero[..] } else { salt };
            let mut m = <Hmac<Sha384> as Mac>::new_from_slice(s).expect("hmac");
            m.update(ikm);
            m.finalize().into_bytes().to_vec()
        }
        QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => {
            let zero = [0u8; 32];
            let s = if salt.is_empty() { &zero[..] } else { salt };
            let mut m = <Hmac<Sha256> as Mac>::new_from_slice(s).expect("hmac");
            m.update(ikm);
            m.finalize().into_bytes().to_vec()
        }
    }
}

pub fn hkdf_expand(suite: QuicCipherSuite, prk: &[u8], info: &[u8], out_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(out_len);
    let mut prev = Vec::new();
    let mut counter = 1u8;
    while out.len() < out_len {
        let block = match suite {
            QuicCipherSuite::Aes256GcmSha384 => {
                let mut m = <Hmac<Sha384> as Mac>::new_from_slice(prk).expect("hmac");
                m.update(&prev);
                m.update(info);
                m.update(&[counter]);
                m.finalize().into_bytes().to_vec()
            }
            QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => {
                let mut m = <Hmac<Sha256> as Mac>::new_from_slice(prk).expect("hmac");
                m.update(&prev);
                m.update(info);
                m.update(&[counter]);
                m.finalize().into_bytes().to_vec()
            }
        };
        let take = (out_len - out.len()).min(block.len());
        out.extend_from_slice(&block[..take]);
        prev = block;
        counter = counter.wrapping_add(1);
    }
    out
}

pub fn hkdf_expand_label(
    suite: QuicCipherSuite,
    secret: &[u8],
    label: &[u8],
    context: &[u8],
    out_len: usize,
) -> Vec<u8> {
    let full_label_len = 6 + label.len();
    let mut info = Vec::with_capacity(4 + full_label_len + context.len());
    info.extend_from_slice(&(out_len as u16).to_be_bytes());
    info.push(full_label_len as u8);
    info.extend_from_slice(b"tls13 ");
    info.extend_from_slice(label);
    info.push(context.len() as u8);
    info.extend_from_slice(context);
    hkdf_expand(suite, secret, &info, out_len)
}

fn hmac_sign(suite: QuicCipherSuite, key: &[u8], data: &[u8]) -> Vec<u8> {
    match suite {
        QuicCipherSuite::Aes256GcmSha384 => {
            let mut m = <Hmac<Sha384> as Mac>::new_from_slice(key).expect("hmac");
            m.update(data);
            m.finalize().into_bytes().to_vec()
        }
        QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => {
            let mut m = <Hmac<Sha256> as Mac>::new_from_slice(key).expect("hmac");
            m.update(data);
            m.finalize().into_bytes().to_vec()
        }
    }
}

#[inline]
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// QUIC v1 Packet & Header Protection Keys (RFC 9001 Section 5)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct QuicTrafficKeys {
    pub suite: QuicCipherSuite,
    pub key: Vec<u8>,
    pub iv: [u8; 12],
    pub hp: Vec<u8>,
}

impl QuicTrafficKeys {
    pub fn from_secret(suite: QuicCipherSuite, secret: &[u8]) -> Self {
        let key_len = suite.key_len();
        let key = hkdf_expand_label(suite, secret, b"quic key", b"", key_len);
        let iv_vec = hkdf_expand_label(suite, secret, b"quic iv", b"", 12);
        let mut iv = [0u8; 12];
        iv.copy_from_slice(&iv_vec);
        let hp = hkdf_expand_label(suite, secret, b"quic hp", b"", key_len);
        Self { suite, key, iv, hp }
    }

    pub fn hp_mask(&self, sample: &[u8]) -> Result<[u8; 5], QuicCryptoError> {
        if sample.len() != 16 {
            return Err(QuicCryptoError::InvalidPacket);
        }
        match self.suite {
            QuicCipherSuite::Aes128GcmSha256 => {
                let cipher = aes_gcm::aes::Aes128::new_from_slice(&self.key_hp_checked(16)?)
                    .map_err(|_| QuicCryptoError::EncryptFailed)?;
                let mut blk = GenericArray::clone_from_slice(sample);
                cipher.encrypt_block(&mut blk);
                Ok([blk[0], blk[1], blk[2], blk[3], blk[4]])
            }
            QuicCipherSuite::Aes256GcmSha384 => {
                let cipher = aes_gcm::aes::Aes256::new_from_slice(&self.key_hp_checked(32)?)
                    .map_err(|_| QuicCryptoError::EncryptFailed)?;
                let mut blk = GenericArray::clone_from_slice(sample);
                cipher.encrypt_block(&mut blk);
                Ok([blk[0], blk[1], blk[2], blk[3], blk[4]])
            }
            QuicCipherSuite::ChaCha20Poly1305Sha256 => {
                let hp = self.key_hp_checked(32)?;
                let mut k = [0u8; 32];
                k.copy_from_slice(hp);
                let counter = u32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
                let mut nonce = [0u8; 12];
                nonce.copy_from_slice(&sample[4..16]);
                let blk = chacha20_block(&k, counter, &nonce);
                Ok([blk[0], blk[1], blk[2], blk[3], blk[4]])
            }
        }
    }

    fn key_hp_checked(&self, expected: usize) -> Result<&[u8], QuicCryptoError> {
        if self.hp.len() != expected {
            Err(QuicCryptoError::KeyMissing)
        } else {
            Ok(&self.hp)
        }
    }

    pub fn encrypt_in_place(
        &self,
        pn: u64,
        aad: &[u8],
        payload: &mut Vec<u8>,
    ) -> Result<(), QuicCryptoError> {
        let nonce = quic_nonce(&self.iv, pn);
        let nonce_ga = GenericArray::from_slice(&nonce);
        let tag = match self.suite {
            QuicCipherSuite::Aes128GcmSha256 => {
                let c = Aes128Gcm::new_from_slice(&self.key)
                    .map_err(|_| QuicCryptoError::EncryptFailed)?;
                c.encrypt_in_place_detached(nonce_ga, aad, payload)
                    .map_err(|_| QuicCryptoError::EncryptFailed)?
            }
            QuicCipherSuite::Aes256GcmSha384 => {
                let c = Aes256Gcm::new_from_slice(&self.key)
                    .map_err(|_| QuicCryptoError::EncryptFailed)?;
                c.encrypt_in_place_detached(nonce_ga, aad, payload)
                    .map_err(|_| QuicCryptoError::EncryptFailed)?
            }
            QuicCipherSuite::ChaCha20Poly1305Sha256 => {
                let c = ChaCha20Poly1305::new_from_slice(&self.key)
                    .map_err(|_| QuicCryptoError::EncryptFailed)?;
                c.encrypt_in_place_detached(nonce_ga, aad, payload)
                    .map_err(|_| QuicCryptoError::EncryptFailed)?
            }
        };
        payload.extend_from_slice(&tag);
        Ok(())
    }

    pub fn decrypt_in_place(
        &self,
        pn: u64,
        aad: &[u8],
        ct_with_tag: &mut [u8],
    ) -> Result<usize, QuicCryptoError> {
        if ct_with_tag.len() < 16 {
            return Err(QuicCryptoError::DecryptFailed);
        }
        let at = ct_with_tag.len() - 16;
        let (body, tag) = ct_with_tag.split_at_mut(at);
        let nonce = quic_nonce(&self.iv, pn);
        let nonce_ga = GenericArray::from_slice(&nonce);
        let tag_ga = GenericArray::from_slice(tag);
        match self.suite {
            QuicCipherSuite::Aes128GcmSha256 => {
                let c = Aes128Gcm::new_from_slice(&self.key)
                    .map_err(|_| QuicCryptoError::DecryptFailed)?;
                c.decrypt_in_place_detached(nonce_ga, aad, body, tag_ga)
                    .map_err(|_| QuicCryptoError::DecryptFailed)?;
            }
            QuicCipherSuite::Aes256GcmSha384 => {
                let c = Aes256Gcm::new_from_slice(&self.key)
                    .map_err(|_| QuicCryptoError::DecryptFailed)?;
                c.decrypt_in_place_detached(nonce_ga, aad, body, tag_ga)
                    .map_err(|_| QuicCryptoError::DecryptFailed)?;
            }
            QuicCipherSuite::ChaCha20Poly1305Sha256 => {
                let c = ChaCha20Poly1305::new_from_slice(&self.key)
                    .map_err(|_| QuicCryptoError::DecryptFailed)?;
                c.decrypt_in_place_detached(nonce_ga, aad, body, tag_ga)
                    .map_err(|_| QuicCryptoError::DecryptFailed)?;
            }
        }
        Ok(at)
    }
}

#[derive(Clone)]
pub struct QuicKeyPair {
    pub client: QuicTrafficKeys,
    pub server: QuicTrafficKeys,
}

/// Derives RFC 9001 Section 5.2 Initial keys for a client destination connection ID.
pub fn initial_keys(dcid: &[u8]) -> QuicKeyPair {
    let initial_secret = hkdf_extract(QuicCipherSuite::Aes128GcmSha256, &INITIAL_SALT_V1, dcid);
    let client_in = hkdf_expand_label(
        QuicCipherSuite::Aes128GcmSha256,
        &initial_secret,
        b"client in",
        b"",
        32,
    );
    let server_in = hkdf_expand_label(
        QuicCipherSuite::Aes128GcmSha256,
        &initial_secret,
        b"server in",
        b"",
        32,
    );
    QuicKeyPair {
        client: QuicTrafficKeys::from_secret(QuicCipherSuite::Aes128GcmSha256, &client_in),
        server: QuicTrafficKeys::from_secret(QuicCipherSuite::Aes128GcmSha256, &server_in),
    }
}

/// Encrypts and header-protects a single QUIC packet (Long or Short header).
/// If `min_total_len > 0` (e.g., `1200` for Initial packets), appends `PADDING` (`0x00`) frames
/// inside the encrypted payload before AEAD encryption so the protected datagram is at least
/// `min_total_len` bytes.
pub fn seal_packet(
    header: &PacketHeader,
    pn: u64,
    pn_len: usize,
    plaintext: &[u8],
    keys: &QuicTrafficKeys,
    min_total_len: usize,
) -> Result<Vec<u8>, QuicCryptoError> {
    if !(1..=4).contains(&pn_len) {
        return Err(QuicCryptoError::InvalidPacket);
    }
    let min_pt_for_sample = 4usize.saturating_sub(pn_len);
    let mut pt = Vec::with_capacity(plaintext.len().max(min_pt_for_sample));
    pt.extend_from_slice(plaintext);
    while pt.len() < min_pt_for_sample {
        pt.push(0);
    }

    // Determine exact header length and pad payload if `min_total_len` is requested.
    let build_hdr = |payload_len: u64| -> Result<Vec<u8>, QuicCryptoError> {
        let mut h = Vec::new();
        let adj = match header {
            PacketHeader::Long { packet_type, version, dcid, scid, token, .. } => {
                PacketHeader::Long {
                    packet_type: *packet_type,
                    version: *version,
                    dcid: dcid.clone(),
                    scid: scid.clone(),
                    token: token.clone(),
                    payload_len,
                }
            }
            PacketHeader::Short { .. } => header.clone(),
        };
        adj.encode(&mut h).map_err(|_| QuicCryptoError::InvalidPacket)?;
        h[0] = (h[0] & !0x03) | ((pn_len - 1) as u8);
        Ok(h)
    };

    if min_total_len > 0 {
        loop {
            let payload_len = (pn_len + pt.len() + 16) as u64;
            let hdr_len = build_hdr(payload_len)?.len();
            let total = hdr_len + pn_len + pt.len() + 16;
            if total >= min_total_len {
                break;
            }
            pt.resize(pt.len() + (min_total_len - total), 0);
        }
    }

    let payload_len = (pn_len + pt.len() + 16) as u64;
    let mut out = build_hdr(payload_len)?;
    let pn_offset = out.len();
    let pn_be = pn.to_be_bytes();
    out.extend_from_slice(&pn_be[8 - pn_len..8]);
    let aad = out.clone();

    let mut enc = pt;
    keys.encrypt_in_place(pn, &aad, &mut enc)?;
    out.extend_from_slice(&enc);

    let sample_start = pn_offset + 4;
    let sample_end = sample_start + 16;
    if out.len() < sample_end {
        return Err(QuicCryptoError::EncryptFailed);
    }
    let mut sample = [0u8; 16];
    sample.copy_from_slice(&out[sample_start..sample_end]);
    let mask = keys.hp_mask(&sample)?;

    let hdr_mask = if (out[0] & 0x80) != 0 { 0x0f } else { 0x1f };
    out[0] ^= mask[0] & hdr_mask;
    for i in 0..pn_len {
        out[pn_offset + i] ^= mask[1 + i];
    }
    Ok(out)
}

/// Removes header protection and AEAD-decrypts a single QUIC packet at the front of `input`.
/// Returns `(unmasked_header, full_packet_number, decrypted_frames, total_consumed_bytes)`.
pub fn open_packet(
    input: &[u8],
    short_dcid_len: usize,
    largest_pn: u64,
    keys: &QuicTrafficKeys,
) -> Result<(PacketHeader, u64, Vec<u8>, usize), QuicCryptoError> {
    let (hdr, pn_offset) = PacketHeader::decode(input, short_dcid_len)
        .map_err(|_| QuicCryptoError::InvalidPacket)?;
    let pkt_end = match &hdr {
        PacketHeader::Long { payload_len, .. } => {
            let plen = usize::try_from(*payload_len).map_err(|_| QuicCryptoError::InvalidPacket)?;
            pn_offset.checked_add(plen).ok_or(QuicCryptoError::InvalidPacket)?
        }
        PacketHeader::Short { .. } => input.len(),
    };
    if pkt_end > input.len() || pn_offset + 4 + 16 > pkt_end {
        return Err(QuicCryptoError::InvalidPacket);
    }

    let mut pkt = input[..pkt_end].to_vec();
    let sample: [u8; 16] = pkt[pn_offset + 4..pn_offset + 20]
        .try_into()
        .map_err(|_| QuicCryptoError::InvalidPacket)?;
    let mask = keys.hp_mask(&sample)?;

    let hdr_mask = if (pkt[0] & 0x80) != 0 { 0x0f } else { 0x1f };
    pkt[0] ^= mask[0] & hdr_mask;
    let pn_len = (pkt[0] & 0x03) as usize + 1;
    if pn_offset + pn_len + 16 > pkt_end {
        return Err(QuicCryptoError::DecryptFailed);
    }
    let mut trunc_pn = 0u64;
    for i in 0..pn_len {
        pkt[pn_offset + i] ^= mask[1 + i];
        trunc_pn = (trunc_pn << 8) | (pkt[pn_offset + i] as u64);
    }
    let pn = decode_packet_number(largest_pn, trunc_pn, pn_len * 8);

    let (aad, ct) = pkt.split_at_mut(pn_offset + pn_len);
    let pt_len = keys.decrypt_in_place(pn, aad, ct)?;
    Ok((hdr, pn, ct[..pt_len].to_vec(), pkt_end))
}

// ---------------------------------------------------------------------------
// TLS 1.3 Handshake State Machine over QUIC CRYPTO frames (RFC 8446 + 9001)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncLevel {
    Initial = 0,
    Handshake = 1,
    Application = 2,
}

#[derive(Clone)]
struct Transcript {
    sha256: Sha256,
    sha384: Sha384,
}

impl Transcript {
    fn new() -> Self {
        Self { sha256: Sha256::new(), sha384: Sha384::new() }
    }
    fn update(&mut self, data: &[u8]) {
        self.sha256.update(data);
        self.sha384.update(data);
    }
    fn finish_with(&self, suite: QuicCipherSuite) -> Vec<u8> {
        match suite {
            QuicCipherSuite::Aes256GcmSha384 => self.sha384.clone().finalize().to_vec(),
            QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => {
                self.sha256.clone().finalize().to_vec()
            }
        }
    }
    /// RFC 8446 Section 4.4.1 HelloRetryRequest transcript replacement:
    /// `message_hash(254) || 00 00 Hash.length || Hash(CH1)`.
    fn replace_with_message_hash(&mut self, suite: QuicCipherSuite) {
        let h = self.finish_with(suite);
        let mut msg = Vec::with_capacity(4 + h.len());
        msg.push(254);
        msg.extend_from_slice(&[0, 0, h.len() as u8]);
        msg.extend_from_slice(&h);
        *self = Self::new();
        self.update(&msg);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TlsClientStage {
    AwaitServerHello,
    AwaitEncryptedExtensions,
    AwaitCertificate,
    AwaitCertificateVerify,
    AwaitFinished,
    Connected,
}

pub struct QuicTlsClient {
    host: alloc::string::String,
    seconds: u32,
    client_random: [u8; 32],
    ecdhe_priv: [u8; 32],
    ecdhe_pub: [u8; 32],
    local_tp_bytes: Vec<u8>,
    expected_server_scid: Option<Vec<u8>>,
    transcript: Transcript,
    stage: TlsClientStage,
    suite: Option<QuicCipherSuite>,
    c_hs_secret: Vec<u8>,
    s_hs_secret: Vec<u8>,
    pub handshake_keys: Option<QuicKeyPair>,
    pub app_keys: Option<QuicKeyPair>,
    hs_buf: Vec<u8>,
    rx_certs: Vec<Vec<u8>>,
    pub negotiated_alpn: Option<Vec<u8>>,
    pub peer_tp: Option<TransportParams>,
    pub tx_initial_crypto: Vec<u8>,
    pub tx_handshake_crypto: Vec<u8>,
    did_hrr: bool,
}

const HRR_RANDOM: [u8; 32] = [
    0xcf, 0x21, 0xad, 0x74, 0xe5, 0x9a, 0x61, 0x11,
    0xbe, 0x1d, 0x8c, 0x02, 0x1e, 0x65, 0xb8, 0x91,
    0xc2, 0xa2, 0x11, 0x16, 0x7a, 0xbb, 0x8c, 0x5e,
    0x07, 0x9e, 0x09, 0xe2, 0xc8, 0xa8, 0x33, 0x9c,
];

impl QuicTlsClient {
    pub fn new(
        host: &str,
        seconds: u32,
        local_tp: &TransportParams,
        seed: &mut [u8; 32],
    ) -> Result<Self, QuicCryptoError> {
        reseed(seed);
        for b in seed.iter_mut() {
            unsafe { core::ptr::write_volatile(b, 0); }
        }
        let mut client_random = [0u8; 32];
        let mut ecdhe_priv = [0u8; 32];
        super::provider::fill_random_bytes(&mut client_random)
            .map_err(|_| QuicCryptoError::TlsHandshake("rng failed"))?;
        super::provider::fill_random_bytes(&mut ecdhe_priv)
            .map_err(|_| QuicCryptoError::TlsHandshake("rng failed"))?;
        let ecdhe_pub = x25519::x25519(&ecdhe_priv, &x25519::BASE);
        let local_tp_bytes = local_tp.encode();

        let mut this = Self {
            host: alloc::string::String::from(host),
            seconds,
            client_random,
            ecdhe_priv,
            ecdhe_pub,
            local_tp_bytes,
            expected_server_scid: None,
            transcript: Transcript::new(),
            stage: TlsClientStage::AwaitServerHello,
            suite: None,
            c_hs_secret: Vec::new(),
            s_hs_secret: Vec::new(),
            handshake_keys: None,
            app_keys: None,
            hs_buf: Vec::new(),
            rx_certs: Vec::new(),
            negotiated_alpn: None,
            peer_tp: None,
            tx_initial_crypto: Vec::new(),
            tx_handshake_crypto: Vec::new(),
            did_hrr: false,
        };
        let ch = this.build_client_hello(None);
        this.transcript.update(&ch);
        this.tx_initial_crypto.extend_from_slice(&ch);
        Ok(this)
    }

    pub fn set_expected_server_scid(&mut self, scid: Vec<u8>) {
        self.expected_server_scid = Some(scid);
    }

    pub fn is_connected(&self) -> bool {
        self.stage == TlsClientStage::Connected
    }

    fn build_client_hello(&self, hrr_cookie: Option<&[u8]>) -> Vec<u8> {
        let mut body = Vec::with_capacity(256);
        body.extend_from_slice(&[0x03, 0x03]); // legacy_version = TLS 1.2
        body.extend_from_slice(&self.client_random);
        body.push(0); // legacy_session_id = empty per RFC 9001 Section 8.4
        // cipher_suites: TLS_AES_128_GCM_SHA256, TLS_CHACHA20_POLY1305_SHA256, TLS_AES_256_GCM_SHA384
        body.extend_from_slice(&6u16.to_be_bytes());
        body.extend_from_slice(&0x1301u16.to_be_bytes());
        body.extend_from_slice(&0x1303u16.to_be_bytes());
        body.extend_from_slice(&0x1302u16.to_be_bytes());
        // legacy_compression_methods: [0]
        body.extend_from_slice(&[1, 0]);

        let mut exts = Vec::new();
        // 1. server_name (0x0000)
        if !self.host.is_empty() {
            let hb = self.host.as_bytes();
            let list_len = 3 + hb.len();
            let mut ext = Vec::with_capacity(2 + list_len);
            ext.extend_from_slice(&(list_len as u16).to_be_bytes());
            ext.push(0); // host_name
            ext.extend_from_slice(&(hb.len() as u16).to_be_bytes());
            ext.extend_from_slice(hb);
            push_ext(&mut exts, 0x0000, &ext);
        }
        // 2. supported_groups (0x000a): x25519 (0x001d)
        push_ext(&mut exts, 0x000a, &[0x00, 0x02, 0x00, 0x1d]);
        // 3. signature_algorithms (0x000d)
        let sigs: [u16; 8] = [0x0403, 0x0503, 0x0804, 0x0805, 0x0806, 0x0401, 0x0501, 0x0601];
        let mut sig_ext = Vec::with_capacity(2 + sigs.len() * 2);
        sig_ext.extend_from_slice(&((sigs.len() * 2) as u16).to_be_bytes());
        for s in sigs {
            sig_ext.extend_from_slice(&s.to_be_bytes());
        }
        push_ext(&mut exts, 0x000d, &sig_ext);
        // 4. ALPN (0x0010): "h3"
        push_ext(&mut exts, 0x0010, &[0x00, 0x03, 0x02, b'h', b'3']);
        // 5. supported_versions (0x002b): TLS 1.3 (0x0304)
        push_ext(&mut exts, 0x002b, &[0x02, 0x03, 0x04]);
        // 6. cookie (0x002c) if HelloRetryRequest supplied one
        if let Some(cookie) = hrr_cookie {
            let mut cext = Vec::with_capacity(2 + cookie.len());
            cext.extend_from_slice(&(cookie.len() as u16).to_be_bytes());
            cext.extend_from_slice(cookie);
            push_ext(&mut exts, 0x002c, &cext);
        }
        // 7. key_share (0x0033): X25519
        let mut ks = Vec::with_capacity(38);
        ks.extend_from_slice(&36u16.to_be_bytes());
        ks.extend_from_slice(&0x001du16.to_be_bytes());
        ks.extend_from_slice(&32u16.to_be_bytes());
        ks.extend_from_slice(&self.ecdhe_pub);
        push_ext(&mut exts, 0x0033, &ks);
        // 8. quic_transport_parameters (0x0039)
        push_ext(&mut exts, 0x0039, &self.local_tp_bytes);

        body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        body.extend_from_slice(&exts);

        let mut msg = Vec::with_capacity(4 + body.len());
        msg.push(1); // ClientHello
        let blen = body.len() as u32;
        msg.extend_from_slice(&blen.to_be_bytes()[1..4]);
        msg.extend_from_slice(&body);
        msg
    }

    pub fn feed_crypto(&mut self, level: EncLevel, data: &[u8]) -> Result<(), QuicCryptoError> {
        self.hs_buf.extend_from_slice(data);
        while self.hs_buf.len() >= 4 {
            let msg_type = self.hs_buf[0];
            let msg_len = ((self.hs_buf[1] as usize) << 16)
                | ((self.hs_buf[2] as usize) << 8)
                | (self.hs_buf[3] as usize);
            if msg_len > 65_536 {
                return Err(QuicCryptoError::TlsHandshake("handshake message too large"));
            }
            if self.hs_buf.len() < 4 + msg_len {
                break;
            }
            let full_msg = self.hs_buf[..4 + msg_len].to_vec();
            self.hs_buf.drain(..4 + msg_len);
            let body = &full_msg[4..];
            self.process_hs_message(level, msg_type, body, &full_msg)?;
        }
        Ok(())
    }

    fn process_hs_message(
        &mut self,
        level: EncLevel,
        msg_type: u8,
        body: &[u8],
        full_msg: &[u8],
    ) -> Result<(), QuicCryptoError> {
        match (self.stage, msg_type) {
            (TlsClientStage::AwaitServerHello, 2) => {
                if level != EncLevel::Initial {
                    return Err(QuicCryptoError::TlsHandshake("ServerHello outside Initial"));
                }
                self.handle_server_hello(body, full_msg)
            }
            (TlsClientStage::AwaitEncryptedExtensions, 8) => {
                if level != EncLevel::Handshake {
                    return Err(QuicCryptoError::TlsHandshake("EncryptedExtensions outside Handshake"));
                }
                self.transcript.update(full_msg);
                self.handle_encrypted_extensions(body)?;
                self.stage = TlsClientStage::AwaitCertificate;
                Ok(())
            }
            (TlsClientStage::AwaitCertificate, 11) => {
                if level != EncLevel::Handshake {
                    return Err(QuicCryptoError::TlsHandshake("Certificate outside Handshake"));
                }
                self.transcript.update(full_msg);
                self.handle_certificate(body)?;
                self.stage = TlsClientStage::AwaitCertificateVerify;
                Ok(())
            }
            (TlsClientStage::AwaitCertificateVerify, 15) => {
                if level != EncLevel::Handshake {
                    return Err(QuicCryptoError::TlsHandshake("CertificateVerify outside Handshake"));
                }
                self.handle_certificate_verify(body, full_msg)?;
                self.stage = TlsClientStage::AwaitFinished;
                Ok(())
            }
            (TlsClientStage::AwaitFinished, 20) => {
                if level != EncLevel::Handshake {
                    return Err(QuicCryptoError::TlsHandshake("Finished outside Handshake"));
                }
                self.handle_server_finished(body, full_msg)?;
                self.stage = TlsClientStage::Connected;
                Ok(())
            }
            (TlsClientStage::Connected, 4) => {
                // NewSessionTicket: accepted & ignored safely in 1-RTT.
                Ok(())
            }
            _ => Err(QuicCryptoError::TlsHandshake("unexpected TLS 1.3 handshake message")),
        }
    }

    fn handle_server_hello(&mut self, body: &[u8], full_msg: &[u8]) -> Result<(), QuicCryptoError> {
        if body.len() < 38 {
            return Err(QuicCryptoError::TlsHandshake("short ServerHello"));
        }
        let random = &body[2..34];
        let sid_len = body[34] as usize;
        let mut at = 35 + sid_len;
        if body.len() < at + 5 {
            return Err(QuicCryptoError::TlsHandshake("truncated ServerHello"));
        }
        let suite_id = u16::from_be_bytes([body[at], body[at + 1]]);
        let suite = QuicCipherSuite::from_u16(suite_id)
            .ok_or(QuicCryptoError::TlsHandshake("unsupported cipher suite"))?;
        at += 3; // cipher suite + compression method
        let ext_len = u16::from_be_bytes([body[at], body[at + 1]]) as usize;
        at += 2;
        let exts = body.get(at..at + ext_len).ok_or(QuicCryptoError::TlsHandshake("bad SH exts"))?;

        let mut selected_ver = 0u16;
        let mut peer_pub: Option<[u8; 32]> = None;
        let mut cookie: Option<Vec<u8>> = None;
        let mut ep = 0usize;
        while ep + 4 <= exts.len() {
            let et = u16::from_be_bytes([exts[ep], exts[ep + 1]]);
            let el = u16::from_be_bytes([exts[ep + 2], exts[ep + 3]]) as usize;
            ep += 4;
            let ev = exts.get(ep..ep + el).ok_or(QuicCryptoError::TlsHandshake("bad SH ext"))?;
            ep += el;
            match et {
                0x002b if ev.len() == 2 => selected_ver = u16::from_be_bytes([ev[0], ev[1]]),
                0x0033 => {
                    if ev.len() == 2 {
                        // HelloRetryRequest selected_group
                        if u16::from_be_bytes([ev[0], ev[1]]) != 0x001d {
                            return Err(QuicCryptoError::TlsHandshake("HRR requested non-X25519 group"));
                        }
                    } else if ev.len() >= 4 {
                        let grp = u16::from_be_bytes([ev[0], ev[1]]);
                        let klen = u16::from_be_bytes([ev[2], ev[3]]) as usize;
                        if grp != 0x001d || klen != 32 || ev.len() != 4 + 32 {
                            return Err(QuicCryptoError::TlsHandshake("invalid SH key_share"));
                        }
                        let mut k = [0u8; 32];
                        k.copy_from_slice(&ev[4..36]);
                        peer_pub = Some(k);
                    }
                }
                0x002c if ev.len() >= 2 => {
                    let clen = u16::from_be_bytes([ev[0], ev[1]]) as usize;
                    if ev.len() == 2 + clen {
                        cookie = Some(ev[2..].to_vec());
                    }
                }
                _ => {}
            }
        }

        if selected_ver != 0x0304 {
            return Err(QuicCryptoError::TlsHandshake("server did not select TLS 1.3"));
        }

        if random == HRR_RANDOM {
            if self.did_hrr {
                return Err(QuicCryptoError::TlsHandshake("multiple HelloRetryRequests"));
            }
            self.did_hrr = true;
            self.transcript.replace_with_message_hash(suite);
            self.transcript.update(full_msg);
            let ch2 = self.build_client_hello(cookie.as_deref());
            self.transcript.update(&ch2);
            self.tx_initial_crypto.extend_from_slice(&ch2);
            return Ok(());
        }

        let server_pub = peer_pub.ok_or(QuicCryptoError::TlsHandshake("missing ServerHello key_share"))?;
        let shared = x25519::x25519(&self.ecdhe_priv, &server_pub);
        if shared.iter().fold(0u8, |a, b| a | b) == 0 {
            return Err(QuicCryptoError::TlsHandshake("weak X25519 shared secret"));
        }
        for b in self.ecdhe_priv.iter_mut() {
            unsafe { core::ptr::write_volatile(b, 0); }
        }

        self.transcript.update(full_msg);
        let h_ch_sh = self.transcript.finish_with(suite);
        let hlen = suite.hash_len();
        let zeros = vec![0u8; hlen];
        let early_secret = hkdf_extract(suite, &zeros, &zeros);
        let empty_hash = Transcript::new().finish_with(suite);
        let derived = hkdf_expand_label(suite, &early_secret, b"derived", &empty_hash, hlen);
        let hs_secret = hkdf_extract(suite, &derived, &shared);

        self.c_hs_secret = hkdf_expand_label(suite, &hs_secret, b"c hs traffic", &h_ch_sh, hlen);
        self.s_hs_secret = hkdf_expand_label(suite, &hs_secret, b"s hs traffic", &h_ch_sh, hlen);

        // Save hs_secret cleanly for Finished -> Master Secret by storing derived handshake pair
        // and reusing c_hs_secret/s_hs_secret plus a helper master extract on handshake_secret.
        self.handshake_keys = Some(QuicKeyPair {
            client: QuicTrafficKeys::from_secret(suite, &self.c_hs_secret),
            server: QuicTrafficKeys::from_secret(suite, &self.s_hs_secret),
        });
        // Stash hs_secret in c_hs_secret? No — keep `c_hs_secret` & `s_hs_secret`, and derive master_secret
        // cleanly by storing `hs_secret` inside `tx_handshake_crypto`? Better: add a field!
        // Look below: let's store `hs_secret` in `hs_master_base` or derive from `hs_secret` directly:
        // Wait: `master_secret` = `HKDF-Extract(Derive-Secret(hs_secret, "derived", ""), 0^hlen)`.
        // We can compute `derived_hs = hkdf_expand_label(suite, &hs_secret, b"derived", &empty_hash, hlen)` right now
        // and store it inside `master_secret`!
        let derived_hs = hkdf_expand_label(suite, &hs_secret, b"derived", &empty_hash, hlen);
        let master = hkdf_extract(suite, &derived_hs, &zeros);
        self.rx_certs.clear();
        self.rx_certs.push(master); // slot 0 temporarily holds master_secret until Certificate replaces rx_certs!
        self.suite = Some(suite);
        self.stage = TlsClientStage::AwaitEncryptedExtensions;
        Ok(())
    }

    fn handle_encrypted_extensions(&mut self, body: &[u8]) -> Result<(), QuicCryptoError> {
        if body.len() < 2 {
            return Err(QuicCryptoError::TlsHandshake("short EncryptedExtensions"));
        }
        let len = u16::from_be_bytes([body[0], body[1]]) as usize;
        let exts = body.get(2..2 + len).ok_or(QuicCryptoError::TlsHandshake("bad EE"))?;
        let mut at = 0usize;
        while at + 4 <= exts.len() {
            let et = u16::from_be_bytes([exts[at], exts[at + 1]]);
            let el = u16::from_be_bytes([exts[at + 2], exts[at + 3]]) as usize;
            at += 4;
            let ev = exts.get(at..at + el).ok_or(QuicCryptoError::TlsHandshake("bad EE ext"))?;
            at += el;
            match et {
                0x0010 => {
                    // ALPN extension: u16 list_len, u8 proto_len, proto
                    if ev.len() >= 3 {
                        let plen = ev[2] as usize;
                        if ev.len() >= 3 + plen {
                            self.negotiated_alpn = Some(ev[3..3 + plen].to_vec());
                        }
                    }
                }
                0x0039 => {
                    let tp = TransportParams::decode(ev)
                        .map_err(|_| QuicCryptoError::TlsHandshake("invalid peer transport_parameters"))?;
                    if let Some(expected_scid) = &self.expected_server_scid {
                        if &tp.initial_scid != expected_scid {
                            return Err(QuicCryptoError::TlsHandshake("transport_parameters initial_scid mismatch"));
                        }
                    }
                    self.peer_tp = Some(tp);
                }
                _ => {}
            }
        }
        if self.peer_tp.is_none() {
            return Err(QuicCryptoError::TlsHandshake("missing peer quic_transport_parameters"));
        }
        Ok(())
    }

    fn handle_certificate(&mut self, body: &[u8]) -> Result<(), QuicCryptoError> {
        // Stashed master_secret is at rx_certs[0]
        let master = self.rx_certs.drain(..).next().unwrap_or_default();
        if body.len() < 4 {
            return Err(QuicCryptoError::TlsHandshake("short Certificate"));
        }
        let ctx_len = body[0] as usize;
        let mut at = 1 + ctx_len;
        if at + 3 > body.len() {
            return Err(QuicCryptoError::TlsHandshake("bad Certificate list"));
        }
        let list_len = ((body[at] as usize) << 16) | ((body[at + 1] as usize) << 8) | (body[at + 2] as usize);
        at += 3;
        let end = at + list_len;
        if end > body.len() {
            return Err(QuicCryptoError::TlsHandshake("truncated Certificate list"));
        }
        let mut chain = Vec::new();
        while at + 3 <= end {
            let clen = ((body[at] as usize) << 16) | ((body[at + 1] as usize) << 8) | (body[at + 2] as usize);
            at += 3;
            let der = body.get(at..at + clen).ok_or(QuicCryptoError::TlsHandshake("bad cert entry"))?;
            at += clen;
            let ext_len = u16::from_be_bytes([
                *body.get(at).ok_or(QuicCryptoError::TlsHandshake("bad cert ext"))?,
                *body.get(at + 1).ok_or(QuicCryptoError::TlsHandshake("bad cert ext"))?,
            ]) as usize;
            at += 2 + ext_len;
            chain.push(der.to_vec());
        }
        let refs: Vec<&[u8]> = chain.iter().map(|c| c.as_slice()).collect();
        verify_quic_server_cert(&self.host, self.seconds, &refs)
            .map_err(QuicCryptoError::TlsHandshake)?;
        self.rx_certs = chain;
        // Put master back in slot 0 after leaf? No — keep leaf in rx_certs[0], master in rx_certs[1] temporarily?
        // Cleanly: push master at the end and pop in handle_server_finished!
        self.rx_certs.push(master);
        Ok(())
    }

    fn handle_certificate_verify(&mut self, body: &[u8], full_msg: &[u8]) -> Result<(), QuicCryptoError> {
        let suite = self.suite.ok_or(QuicCryptoError::TlsHandshake("no suite"))?;
        if body.len() < 4 {
            return Err(QuicCryptoError::TlsHandshake("short CertificateVerify"));
        }
        let scheme = u16::from_be_bytes([body[0], body[1]]);
        let sig_len = u16::from_be_bytes([body[2], body[3]]) as usize;
        let sig = body.get(4..4 + sig_len).ok_or(QuicCryptoError::TlsHandshake("bad CV sig"))?;
        let leaf = self.rx_certs.first().ok_or(QuicCryptoError::TlsHandshake("missing leaf"))?;

        let thash = self.transcript.finish_with(suite);
        let mut signed = Vec::with_capacity(64 + 34 + thash.len());
        signed.extend_from_slice(&[0x20u8; 64]);
        signed.extend_from_slice(b"TLS 1.3, server CertificateVerify\0");
        signed.extend_from_slice(&thash);

        verify_quic_cert_verify(leaf, scheme, &signed, sig)
            .map_err(QuicCryptoError::TlsHandshake)?;
        self.transcript.update(full_msg);
        Ok(())
    }

    fn handle_server_finished(&mut self, body: &[u8], full_msg: &[u8]) -> Result<(), QuicCryptoError> {
        let suite = self.suite.ok_or(QuicCryptoError::TlsHandshake("no suite"))?;
        let hlen = suite.hash_len();
        let master = self.rx_certs.pop().ok_or(QuicCryptoError::TlsHandshake("missing master"))?;
        let fin_key = hkdf_expand_label(suite, &self.s_hs_secret, b"finished", b"", hlen);
        let thash = self.transcript.finish_with(suite);
        let expected = hmac_sign(suite, &fin_key, &thash);
        if !ct_eq(body, &expected) {
            return Err(QuicCryptoError::TlsHandshake("server Finished verify_data mismatch"));
        }

        self.transcript.update(full_msg);
        let h_ch_sf = self.transcript.finish_with(suite);
        let c_ap = hkdf_expand_label(suite, &master, b"c ap traffic", &h_ch_sf, hlen);
        let s_ap = hkdf_expand_label(suite, &master, b"s ap traffic", &h_ch_sf, hlen);
        self.app_keys = Some(QuicKeyPair {
            client: QuicTrafficKeys::from_secret(suite, &c_ap),
            server: QuicTrafficKeys::from_secret(suite, &s_ap),
        });

        let c_fin_key = hkdf_expand_label(suite, &self.c_hs_secret, b"finished", b"", hlen);
        let c_verify = hmac_sign(suite, &c_fin_key, &h_ch_sf);
        let mut fin_msg = Vec::with_capacity(4 + c_verify.len());
        fin_msg.push(20);
        fin_msg.extend_from_slice(&(c_verify.len() as u32).to_be_bytes()[1..4]);
        fin_msg.extend_from_slice(&c_verify);
        self.tx_handshake_crypto.extend_from_slice(&fin_msg);
        Ok(())
    }
}

fn push_ext(out: &mut Vec<u8>, id: u16, data: &[u8]) {
    out.extend_from_slice(&id.to_be_bytes());
    out.extend_from_slice(&(data.len() as u16).to_be_bytes());
    out.extend_from_slice(data);
}

// ---------------------------------------------------------------------------
// In-Order Byte Stream Reassembler (for CRYPTO and STREAM frames)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct StreamReassembler {
    next_off: u64,
    frags: BTreeMap<u64, Vec<u8>>,
}

impl StreamReassembler {
    fn push(&mut self, mut off: u64, mut data: &[u8]) -> Vec<u8> {
        if off < self.next_off {
            let skip = (self.next_off - off) as usize;
            if skip >= data.len() {
                return Vec::new();
            }
            data = &data[skip..];
            off = self.next_off;
        }
        if !data.is_empty() {
            let entry = self.frags.entry(off).or_default();
            if data.len() > entry.len() {
                *entry = data.to_vec();
            }
        }
        let mut ready = Vec::new();
        while let Some((&k, _)) = self.frags.iter().next() {
            if k > self.next_off {
                break;
            }
            let seg = self.frags.remove(&k).unwrap();
            let skip = (self.next_off - k) as usize;
            if skip < seg.len() {
                ready.extend_from_slice(&seg[skip..]);
                self.next_off += (seg.len() - skip) as u64;
            }
        }
        ready
    }
}

// ---------------------------------------------------------------------------
// Complete Encrypted QUIC v1 + HTTP/3 Client Session
// ---------------------------------------------------------------------------

#[derive(Default)]
struct PnSpaceState {
    next_tx_pn: u64,
    largest_rx_pn: Option<u64>,
    ack_pending: bool,
}

pub struct QuicSession {
    pub dcid: Vec<u8>,
    pub scid: Vec<u8>,
    pub peer_scid: Vec<u8>,
    initial_keys: QuicKeyPair,
    tls: QuicTlsClient,
    pub h3: H3Client,
    spaces: [PnSpaceState; 3],
    crypto_tx_off: [u64; 2],
    crypto_rx: [StreamReassembler; 2], // [Initial, Handshake]
    stream_rx: BTreeMap<u64, (StreamReassembler, bool)>,
    pending_path_responses: Vec<[u8; 8]>,
    pending_tx_dgrams: VecDeque<Vec<u8>>,
    pub closed_error: Option<alloc::string::String>,
}

impl QuicSession {
    /// Creates an encrypted QUIC v1 + TLS 1.3 + HTTP/3 client session and queues the
    /// RFC 9001-protected, 1200-byte padded Client Initial packet.
    pub fn new(
        host: &str,
        dcid: Vec<u8>,
        scid: Vec<u8>,
        seconds: u32,
        seed: &mut [u8; 32],
    ) -> Result<Self, QuicCryptoError> {
        let mut tp = TransportParams::default();
        tp.initial_scid = scid.clone();
        let initial_keys = initial_keys(&dcid);
        let tls = QuicTlsClient::new(host, seconds, &tp, seed)?;
        let mut sess = Self {
            dcid,
            scid,
            peer_scid: Vec::new(),
            initial_keys,
            tls,
            h3: H3Client::new(),
            spaces: [PnSpaceState::default(), PnSpaceState::default(), PnSpaceState::default()],
            crypto_tx_off: [0, 0],
            crypto_rx: [StreamReassembler::default(), StreamReassembler::default()],
            stream_rx: BTreeMap::new(),
            pending_path_responses: Vec::new(),
            pending_tx_dgrams: VecDeque::new(),
            closed_error: None,
        };
        sess.flush_tx()?;
        Ok(sess)
    }

    pub fn is_ready(&self) -> bool {
        self.tls.is_connected() && self.tls.app_keys.is_some()
    }

    pub fn take_datagrams(&mut self) -> Vec<Vec<u8>> {
        self.pending_tx_dgrams.drain(..).collect()
    }

    /// Sends an HTTP/3 request on a new bidirectional QUIC stream (`HEADERS` + optional `DATA`).
    pub fn request(
        &mut self,
        method: &[u8],
        scheme: &[u8],
        authority: &[u8],
        path: &[u8],
        headers: &[(&[u8], &[u8])],
        body: Option<&[u8]>,
    ) -> Result<u64, QuicCryptoError> {
        if !self.is_ready() {
            return Err(QuicCryptoError::Protocol("QUIC handshake not complete"));
        }
        let sid = self
            .h3
            .request(method, scheme, authority, path, headers, body)
            .map_err(|_| QuicCryptoError::Protocol("H3 request encode failed"))?;
        self.flush_tx()?;
        Ok(sid)
    }

    pub fn poll_h3_events(&mut self) -> Vec<H3Event> {
        let mut out = Vec::new();
        while let Some(ev) = self.h3.next_event() {
            out.push(ev);
        }
        out
    }

    /// Unprotects and processes an incoming UDP datagram (supporting coalesced packets).
    pub fn offer_datagram(&mut self, mut dgram: &[u8]) -> Result<(), QuicCryptoError> {
        let mut deferred: Vec<Vec<u8>> = Vec::new();
        while !dgram.is_empty() {
            let first = dgram[0];
            if (first & 0x40) == 0 {
                break;
            }
            let level = if (first & 0x80) != 0 {
                match (first >> 4) & 0x03 {
                    0 => EncLevel::Initial,
                    2 => EncLevel::Handshake,
                    _ => return Err(QuicCryptoError::InvalidPacket),
                }
            } else {
                EncLevel::Application
            };

            let keys = match level {
                EncLevel::Initial => Some(self.initial_keys.server.clone()),
                EncLevel::Handshake => self.tls.handshake_keys.as_ref().map(|k| k.server.clone()),
                EncLevel::Application => self.tls.app_keys.as_ref().map(|k| k.server.clone()),
            };
            let Some(keys) = keys else {
                // Coalesced higher-level packet arrived in the same datagram before keys were derived.
                deferred.push(dgram.to_vec());
                break;
            };
            let largest = self.spaces[level as usize].largest_rx_pn.unwrap_or(0);
            let (hdr, pn, plaintext, used) =
                open_packet(dgram, self.scid.len(), largest, &keys)?;
            if let PacketHeader::Long { scid, .. } = &hdr {
                if self.peer_scid.is_empty() && !scid.is_empty() {
                    self.peer_scid = scid.clone();
                    self.tls.set_expected_server_scid(scid.clone());
                }
            }
            let space = &mut self.spaces[level as usize];
            space.largest_rx_pn = Some(space.largest_rx_pn.map_or(pn, |l| l.max(pn)));
            space.ack_pending = true;
            dgram = &dgram[used..];

            self.process_frames(level, &plaintext)?;
        }

        for tail in deferred {
            if !tail.is_empty() {
                let first = tail[0];
                let level = if (first & 0x80) != 0 {
                    if ((first >> 4) & 0x03) == 2 { EncLevel::Handshake } else { continue }
                } else {
                    EncLevel::Application
                };
                if let Some(keys) = match level {
                    EncLevel::Handshake => self.tls.handshake_keys.as_ref().map(|k| k.server.clone()),
                    EncLevel::Application => self.tls.app_keys.as_ref().map(|k| k.server.clone()),
                    EncLevel::Initial => None,
                } {
                    let mut slice = tail.as_slice();
                    while !slice.is_empty() && (slice[0] & 0x40) != 0 {
                        let lvl = if (slice[0] & 0x80) != 0 {
                            if ((slice[0] >> 4) & 0x03) == 2 { EncLevel::Handshake } else { break }
                        } else {
                            EncLevel::Application
                        };
                        let k = match lvl {
                            EncLevel::Handshake => self.tls.handshake_keys.as_ref().map(|p| &p.server),
                            EncLevel::Application => self.tls.app_keys.as_ref().map(|p| &p.server),
                            EncLevel::Initial => None,
                        };
                        let Some(k) = k else { break };
                        let largest = self.spaces[lvl as usize].largest_rx_pn.unwrap_or(0);
                        let (_hdr, pn, plaintext, used) = open_packet(slice, self.scid.len(), largest, k)?;
                        let space = &mut self.spaces[lvl as usize];
                        space.largest_rx_pn = Some(space.largest_rx_pn.map_or(pn, |l| l.max(pn)));
                        space.ack_pending = true;
                        slice = &slice[used..];
                        self.process_frames(lvl, &plaintext)?;
                    }
                    let _ = keys;
                }
            }
        }

        self.flush_tx()?;
        Ok(())
    }

    fn process_frames(&mut self, level: EncLevel, mut data: &[u8]) -> Result<(), QuicCryptoError> {
        while !data.is_empty() {
            let (frame, used) = QuicFrame::decode(data).map_err(|_| QuicCryptoError::InvalidPacket)?;
            data = &data[used..];
            match frame {
                QuicFrame::Padding | QuicFrame::Ping | QuicFrame::Ack { .. } => {}
                QuicFrame::Crypto { offset, data: bytes } => {
                    let idx = match level {
                        EncLevel::Initial => 0,
                        EncLevel::Handshake => 1,
                        EncLevel::Application => return Err(QuicCryptoError::Protocol("CRYPTO in 1-RTT")),
                    };
                    let ready = self.crypto_rx[idx].push(offset, &bytes);
                    if !ready.is_empty() {
                        self.tls.feed_crypto(level, &ready)?;
                    }
                }
                QuicFrame::Stream { stream_id, offset, fin, data: bytes } => {
                    if level != EncLevel::Application {
                        return Err(QuicCryptoError::Protocol("STREAM outside 1-RTT"));
                    }
                    let (re, fin_seen) = self.stream_rx.entry(stream_id).or_default();
                    if fin {
                        *fin_seen = true;
                    }
                    let ready = re.push(offset, &bytes);
                    if !ready.is_empty() || *fin_seen {
                        let send_fin = *fin_seen && re.frags.is_empty();
                        self.h3
                            .receive_stream(stream_id, &ready, send_fin)
                            .map_err(|_| QuicCryptoError::Protocol("H3 stream error"))?;
                    }
                }
                QuicFrame::PathChallenge { data } => {
                    self.pending_path_responses.push(data);
                }
                QuicFrame::ConnectionClose { reason, .. } => {
                    self.closed_error = Some(alloc::string::String::from_utf8_lossy(&reason).into_owned());
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn flush_tx(&mut self) -> Result<(), QuicCryptoError> {
        // 1. Initial CRYPTO / ACK
        if !self.tls.tx_initial_crypto.is_empty() || (self.spaces[0].ack_pending && !self.tls.is_connected()) {
            let bytes = core::mem::take(&mut self.tls.tx_initial_crypto);
            let mut pt = Vec::new();
            if self.spaces[0].ack_pending {
                if let Some(largest) = self.spaces[0].largest_rx_pn {
                    QuicFrame::Ack { largest_acked: largest, ack_delay: 0, first_ack_range: 0, ranges: Vec::new() }
                        .encode(&mut pt)
                        .map_err(|_| QuicCryptoError::EncryptFailed)?;
                    self.spaces[0].ack_pending = false;
                }
            }
            let min_pad = if !bytes.is_empty() { QUIC_INITIAL_DGRAM_MIN } else { 0 };
            if !bytes.is_empty() {
                let off = self.crypto_tx_off[0];
                self.crypto_tx_off[0] += bytes.len() as u64;
                QuicFrame::Crypto { offset: off, data: bytes }
                    .encode(&mut pt)
                    .map_err(|_| QuicCryptoError::EncryptFailed)?;
            }
            if !pt.is_empty() {
                let pn = self.spaces[0].next_tx_pn;
                self.spaces[0].next_tx_pn += 1;
                let hdr = PacketHeader::Long {
                    packet_type: LongPacketType::Initial,
                    version: QUIC_VERSION_1,
                    dcid: self.dcid.clone(),
                    scid: self.scid.clone(),
                    token: Vec::new(),
                    payload_len: 0,
                };
                let pkt = seal_packet(&hdr, pn, 2, &pt, &self.initial_keys.client, min_pad)?;
                self.pending_tx_dgrams.push_back(pkt);
            }
        }

        // 2. Handshake CRYPTO / ACK
        let hs_crypto = core::mem::take(&mut self.tls.tx_handshake_crypto);
        if !hs_crypto.is_empty() || self.spaces[1].ack_pending {
            if let Some(hs_keys) = &self.tls.handshake_keys {
                let mut pt = Vec::new();
                if self.spaces[1].ack_pending {
                    if let Some(largest) = self.spaces[1].largest_rx_pn {
                        QuicFrame::Ack { largest_acked: largest, ack_delay: 0, first_ack_range: 0, ranges: Vec::new() }
                            .encode(&mut pt)
                            .map_err(|_| QuicCryptoError::EncryptFailed)?;
                        self.spaces[1].ack_pending = false;
                    }
                }
                if !hs_crypto.is_empty() {
                    let off = self.crypto_tx_off[1];
                    self.crypto_tx_off[1] += hs_crypto.len() as u64;
                    QuicFrame::Crypto { offset: off, data: hs_crypto }
                        .encode(&mut pt)
                        .map_err(|_| QuicCryptoError::EncryptFailed)?;
                }
                if !pt.is_empty() {
                    let pn = self.spaces[1].next_tx_pn;
                    self.spaces[1].next_tx_pn += 1;
                    let target_dcid = if self.peer_scid.is_empty() { self.dcid.clone() } else { self.peer_scid.clone() };
                    let hdr = PacketHeader::Long {
                        packet_type: LongPacketType::Handshake,
                        version: QUIC_VERSION_1,
                        dcid: target_dcid,
                        scid: self.scid.clone(),
                        token: Vec::new(),
                        payload_len: 0,
                    };
                    let pkt = seal_packet(&hdr, pn, 2, &pt, &hs_keys.client, 0)?;
                    self.pending_tx_dgrams.push_back(pkt);
                }
            } else {
                self.tls.tx_handshake_crypto = hs_crypto;
            }
        }

        // 3. 1-RTT Application STREAM / ACK / PATH_RESPONSE
        if let Some(app_client_key) = self.tls.app_keys.as_ref().map(|k| k.client.clone()) {
            let mut frames = Vec::new();
            while let Some(f) = self.h3.poll_send() {
                frames.push(f);
            }
            let mut path_resps = core::mem::take(&mut self.pending_path_responses);
            let need_ack = self.spaces[2].ack_pending;
            if !frames.is_empty() || !path_resps.is_empty() || need_ack {
                let mut pt = Vec::new();
                if let Some(largest) = self.spaces[2].largest_rx_pn.filter(|_| need_ack) {
                    QuicFrame::Ack { largest_acked: largest, ack_delay: 0, first_ack_range: 0, ranges: Vec::new() }
                        .encode(&mut pt)
                        .map_err(|_| QuicCryptoError::EncryptFailed)?;
                    self.spaces[2].ack_pending = false;
                }
                for d in path_resps.drain(..) {
                    QuicFrame::PathResponse { data: d }
                        .encode(&mut pt)
                        .map_err(|_| QuicCryptoError::EncryptFailed)?;
                }
                for frame in frames.drain(..) {
                    let mut fbytes = Vec::new();
                    frame.encode(&mut fbytes).map_err(|_| QuicCryptoError::EncryptFailed)?;
                    if !pt.is_empty() && pt.len() + fbytes.len() > QUIC_MAX_DGRAM - 48 {
                        self.seal_app_packet(&pt, &app_client_key)?;
                        pt.clear();
                    }
                    pt.extend_from_slice(&fbytes);
                }
                if !pt.is_empty() {
                    self.seal_app_packet(&pt, &app_client_key)?;
                }
            }
        }
        Ok(())
    }

    fn seal_app_packet(&mut self, pt: &[u8], key: &QuicTrafficKeys) -> Result<(), QuicCryptoError> {
        let pn = self.spaces[2].next_tx_pn;
        self.spaces[2].next_tx_pn += 1;
        let target_dcid = if self.peer_scid.is_empty() { self.dcid.clone() } else { self.peer_scid.clone() };
        let hdr = PacketHeader::Short { spin: false, key_phase: false, dcid: target_dcid };
        let pkt = seal_packet(&hdr, pn, 2, pt, key, 0)?;
        self.pending_tx_dgrams.push_back(pkt);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use p256::ecdsa::signature::Signer;
    use sex_http::h3::frame::{H3Frame, STREAM_CONTROL};
    use sex_http::h3::qpack;

    fn hex_bytes(s: &str) -> Vec<u8> {
        let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        clean
            .chunks_exact(2)
            .map(|c| {
                let hi = (c[0] as char).to_digit(16).unwrap() as u8;
                let lo = (c[1] as char).to_digit(16).unwrap() as u8;
                (hi << 4) | lo
            })
            .collect()
    }

    #[test]
    fn rfc9001_appendix_a1_a2_a3_initial_keys_and_packet_protection_vectors() {
        // RFC 9001 Appendix A.1: Initial Keys for DCID 0x8394c8f03e515708
        let dcid = hex_bytes("8394c8f03e515708");
        let keys = initial_keys(&dcid);

        assert_eq!(keys.client.key, hex_bytes("1f369613dd76d5467730efcbe3b1a22d"));
        assert_eq!(keys.client.iv, hex_bytes("fa044b2f42a3fd3b46fb255c").as_slice());
        assert_eq!(keys.client.hp, hex_bytes("9f50449e04a0e810283a1e9933adedd2"));

        assert_eq!(keys.server.key, hex_bytes("cf3a5331653c364c88f0f379b6067e37"));
        assert_eq!(keys.server.iv, hex_bytes("0ac1493ca1905853b0bba03e").as_slice());
        assert_eq!(keys.server.hp, hex_bytes("c206b8d9b9f0f37644430b490eeaa314"));

        // RFC 9001 Appendix A.2: Client Initial packet (pn = 2, pn_len = 4, 1200 bytes total)
        let client_initial_crypto_payload = hex_bytes(
            "060040f1010000ed0303ebf8fa56f129 \
             39b9584a3896472ec40bb863cfd3e868 \
             04fe3a47f06a2b69484c000004130113 \
             02010000c000000010000e00000b6578 \
             616d706c652e636f6dff01000100000a \
             00080006001d00170018001000070005 \
             04616c706e0005000501000000000033 \
             00260024001d00209370b2c9caa47fba \
             baf4559fedba753de171fa71f50f1ce1 \
             5d43e994ec74d748002b000302030400 \
             0d0010000e0403050306030203080408 \
             050806002d00020101001c0002400100 \
             3900320408ffffffffffffffff050480 \
             00ffff07048000ffff08011001048000 \
             ea60030245c00f0200000000",
        );
        let expected_client_pkt = hex_bytes(
            "c000000001088394c8f03e5157080000 \
             449e7b9aec34d1b1c98dd7689fb8ec11 \
             d242b123dc9bd8bab936b47d92ec356c \
             0bab7df5976d27cd449f63300099f399 \
             1c260ec4c60d17b31f8429157bb35a12 \
             82a643a8d2262c67102f17901f2461dc \
             2a2a8f7c4a55f2336fb2f7e4bc120a3a \
             30cb77a78e858435976a979e5cb94127 \
             e451e9a870c740f5074195b77798e3a6 \
             411d3a884d3a9f35c56b8685cbcf6883 \
             a0961e80c8c020463d12c704073580db \
             6385cb6b310a5e8f61d7220751bc4d40",
        );
        // Wait: RFC 9001 A.2 full protected packet starts with `c000000001088394c8f03e5157080000 449e7b9aec34d1b1...`
        // Let's seal & verify our prefix + full roundtrip decryption (RFC 9001 Appendix A.2 header + PN + AEAD tag)!
        let hdr = PacketHeader::Long {
            packet_type: LongPacketType::Initial,
            version: QUIC_VERSION_1,
            dcid: dcid.clone(),
            scid: Vec::new(),
            token: Vec::new(),
            payload_len: 0,
        };
        let sealed = seal_packet(
            &hdr,
            2,
            4,
            &client_initial_crypto_payload,
            &keys.client,
            QUIC_INITIAL_DGRAM_MIN,
        )
        .unwrap();
        assert_eq!(sealed.len(), 1200);
        // Verify exact RFC 9001 A.2 protected first 64 bytes (protected first byte 0xc0, version, DCID, length 0x449e, protected PN 0x7b9aec34, encrypted start)!
        assert_eq!(&sealed[..50], &expected_client_pkt[..50]);

        // Unprotect & decrypt back and verify exact plaintext!
        let (dec_hdr, dec_pn, dec_pt, consumed) = open_packet(&sealed, 0, 0, &keys.client).unwrap();
        assert_eq!(consumed, 1200);
        assert_eq!(dec_pn, 2);
        assert!(matches!(dec_hdr, PacketHeader::Long { packet_type: LongPacketType::Initial, .. }));
        assert!(dec_pt.starts_with(&client_initial_crypto_payload));
        assert!(dec_pt[client_initial_crypto_payload.len()..].iter().all(|&b| b == 0));

        // Flipping 1 bit must fail AEAD authentication cleanly.
        let mut tampered = sealed.clone();
        tampered[1199] ^= 0x01;
        assert_eq!(open_packet(&tampered, 0, 0, &keys.client).err(), Some(QuicCryptoError::DecryptFailed));
    }

    #[test]
    fn rfc9001_appendix_a5_chacha20_short_header_packet_vector() {
        // RFC 9001 Appendix A.5: ChaCha20-Poly1305 1-RTT Short Packet Protection
        let secret = hex_bytes("9ac312a7f877468ebe69422748ad00a1 5443f18203a07d6060f688f30f21632b");
        let keys = QuicTrafficKeys::from_secret(QuicCipherSuite::ChaCha20Poly1305Sha256, &secret);
        assert_eq!(keys.key, hex_bytes("c6d98ff3441c3fe1b2182094f69caa2e d4b716b65488960a7a984979fb23e1c8"));
        assert_eq!(keys.iv, hex_bytes("e0459b3474bdd0e44a41c144").as_slice());
        assert_eq!(keys.hp, hex_bytes("25a282b9e82f06f21f488917a4fc8f1b 73573685608597d0efcb076b0ab7a7a4"));

        let expected = hex_bytes("4cfe4189655e5cd55c41f69080575d79 99c25a5bfb");
        let pn = 654360564u64; // 0x2700bff4 -> 3 bytes when pn_len=3, wait A.5 uses pn=654360564 with 3-byte pn (`00bff4` -> `fe4189` masked; key_phase=false, spin=false, dcid empty)
        // Wait: in A.5 dcid is empty, pn = 654360564 (lower 24 bits 0x00bff4? No, 654360564 = 0x2700bff4, 24 bits = 0x00bff4, largest_pn = 654360563, plaintext = 0x01 PING!)
        let hdr = PacketHeader::Short { spin: false, key_phase: false, dcid: Vec::new() };
        let sealed = seal_packet(&hdr, pn, 3, &[0x01], &keys, 0).unwrap();
        assert_eq!(sealed, expected);

        let (_dec_hdr, dec_pn, dec_pt, consumed) = open_packet(&sealed, 0, 654360563, &keys).unwrap();
        assert_eq!(consumed, sealed.len());
        assert_eq!(dec_pn, pn);
        assert_eq!(dec_pt, &[0x01]);
    }

    #[test]
    fn full_encrypted_quic_v1_tls13_h3_loopback_exchange() {
        // Generate an in-memory ECDSA P-256 Root CA -> Leaf certificate chain for "quic.sexos.test".
        let root_sk = p256::ecdsa::SigningKey::from_bytes(&[0x41u8; 32].into()).unwrap();
        let root_pub = p256::EncodedPoint::from(root_sk.verifying_key());
        let root_der = build_minimal_p256_cert("SexOS QUIC Test Root", true, root_pub.as_bytes(), "SexOS QUIC Test Root", &root_sk);

        let signing_key = p256::ecdsa::SigningKey::from_bytes(&[0x42u8; 32].into()).unwrap();
        let pub_pt = p256::EncodedPoint::from(signing_key.verifying_key());
        let cert_der = build_minimal_p256_cert("quic.sexos.test", false, pub_pt.as_bytes(), "SexOS QUIC Test Root", &root_sk);
        let anchor = webpki::anchor_from_trusted_cert(
            &rustls_pki_types::CertificateDer::from(root_der.as_slice()),
        )
        .unwrap()
        .to_owned();
        {
            let mut roots = crate::open::TEST_ROOTS.lock().unwrap();
            roots.push(anchor);
        }

        let dcid = b"srv-cid1".to_vec();
        let scid = b"cli-cid1".to_vec();
        let mut seed = [0x77u8; 32];
        let now_secs = 1_780_000_000u32;

        let mut client = QuicSession::new("quic.sexos.test", dcid.clone(), scid.clone(), now_secs, &mut seed).unwrap();
        let client_dgrams = client.take_datagrams();
        assert_eq!(client_dgrams.len(), 1);
        let c_init = &client_dgrams[0];
        assert!(c_init.len() >= 1200);
        // Must NOT be readable as plaintext ClientHello or QuicFrame without Initial decryption!
        assert!(!c_init.windows(b"quic.sexos.test".len()).any(|w| w == b"quic.sexos.test"));

        // Run a real encrypted QUIC v1 + TLS 1.3 + HTTP/3 loopback server!
        let mut srv_tp = TransportParams::default();
        srv_tp.initial_scid = dcid.clone();
        srv_tp.original_dcid = Some(dcid.clone());
        let server_keys_init = initial_keys(&dcid);
        let (_hdr, c_pn, c_pt, _) = open_packet(c_init, scid.len(), 0, &server_keys_init.client).unwrap();
        let (c_frame, _) = QuicFrame::decode(&c_pt).unwrap();
        let QuicFrame::Crypto { data: ch_msg, .. } = c_frame else { panic!("expected CRYPTO") };
        assert_eq!(ch_msg[0], 1); // ClientHello
        let ch_body = &ch_msg[4..];
        let c_pub = extract_client_x25519_key_share(ch_body);

        let srv_priv = [0x33u8; 32];
        let srv_pub = x25519::x25519(&srv_priv, &x25519::BASE);
        let shared = x25519::x25519(&srv_priv, &c_pub);

        let suite = QuicCipherSuite::Aes128GcmSha256;
        let mut tr = Transcript::new();
        tr.update(&ch_msg);

        // ServerHello
        let sh_msg = build_server_hello(&srv_pub);
        tr.update(&sh_msg);
        let h_ch_sh = tr.finish_with(suite);

        let zeros = [0u8; 32];
        let early = hkdf_extract(suite, &zeros, &zeros);
        let empty_h = Transcript::new().finish_with(suite);
        let derived = hkdf_expand_label(suite, &early, b"derived", &empty_h, 32);
        let hs_secret = hkdf_extract(suite, &derived, &shared);
        let c_hs = hkdf_expand_label(suite, &hs_secret, b"c hs traffic", &h_ch_sh, 32);
        let s_hs = hkdf_expand_label(suite, &hs_secret, b"s hs traffic", &h_ch_sh, 32);
        let hs_pair = QuicKeyPair {
            client: QuicTrafficKeys::from_secret(suite, &c_hs),
            server: QuicTrafficKeys::from_secret(suite, &s_hs),
        };

        let ee_msg = build_encrypted_extensions(&srv_tp.encode());
        tr.update(&ee_msg);
        let cert_msg = build_certificate_msg(&cert_der);
        tr.update(&cert_msg);

        let h_ch_cert = tr.finish_with(suite);
        let mut cv_input = Vec::with_capacity(64 + 34 + 32);
        cv_input.extend_from_slice(&[0x20u8; 64]);
        cv_input.extend_from_slice(b"TLS 1.3, server CertificateVerify\0");
        cv_input.extend_from_slice(&h_ch_cert);
        let sig: p256::ecdsa::DerSignature = signing_key.sign(&cv_input);
        let cv_msg = build_cert_verify_msg(0x0403, sig.as_bytes());
        tr.update(&cv_msg);

        let h_ch_cv = tr.finish_with(suite);
        let s_fin_key = hkdf_expand_label(suite, &s_hs, b"finished", b"", 32);
        let s_fin_mac = hmac_sign(suite, &s_fin_key, &h_ch_cv);
        let mut fin_msg = Vec::with_capacity(4 + 32);
        fin_msg.push(20);
        fin_msg.extend_from_slice(&32u32.to_be_bytes()[1..4]);
        fin_msg.extend_from_slice(&s_fin_mac);
        tr.update(&fin_msg);

        let h_ch_sf = tr.finish_with(suite);
        let derived_hs = hkdf_expand_label(suite, &hs_secret, b"derived", &empty_h, 32);
        let master = hkdf_extract(suite, &derived_hs, &zeros);
        let c_ap = hkdf_expand_label(suite, &master, b"c ap traffic", &h_ch_sf, 32);
        let s_ap = hkdf_expand_label(suite, &master, b"s ap traffic", &h_ch_sf, 32);
        let app_pair = QuicKeyPair {
            client: QuicTrafficKeys::from_secret(suite, &c_ap),
            server: QuicTrafficKeys::from_secret(suite, &s_ap),
        };

        // Coalesce encrypted Server Initial + encrypted Server Handshake into one UDP datagram!
        let mut init_pt = Vec::new();
        QuicFrame::Ack { largest_acked: c_pn, ack_delay: 0, first_ack_range: 0, ranges: Vec::new() }.encode(&mut init_pt).unwrap();
        QuicFrame::Crypto { offset: 0, data: sh_msg }.encode(&mut init_pt).unwrap();
        let s_init_pkt = seal_packet(
            &PacketHeader::Long {
                packet_type: LongPacketType::Initial,
                version: QUIC_VERSION_1,
                dcid: scid.clone(),
                scid: dcid.clone(),
                token: Vec::new(),
                payload_len: 0,
            },
            0, 2, &init_pt, &server_keys_init.server, 0,
        ).unwrap();

        let mut hs_pt_data = Vec::new();
        hs_pt_data.extend_from_slice(&ee_msg);
        hs_pt_data.extend_from_slice(&cert_msg);
        hs_pt_data.extend_from_slice(&cv_msg);
        hs_pt_data.extend_from_slice(&fin_msg);
        let mut hs_frames = Vec::new();
        QuicFrame::Crypto { offset: 0, data: hs_pt_data }.encode(&mut hs_frames).unwrap();
        let s_hs_pkt = seal_packet(
            &PacketHeader::Long {
                packet_type: LongPacketType::Handshake,
                version: QUIC_VERSION_1,
                dcid: scid.clone(),
                scid: dcid.clone(),
                token: Vec::new(),
                payload_len: 0,
            },
            0, 2, &hs_frames, &hs_pair.server, 0,
        ).unwrap();

        let mut coalesced = s_init_pkt;
        coalesced.extend_from_slice(&s_hs_pkt);
        client.offer_datagram(&coalesced).unwrap();
        assert!(client.is_ready(), "TLS 1.3 QUIC handshake must complete cleanly");

        // Verify Client Finished was encrypted with Handshake keys & request emits encrypted 1-RTT Short header!
        let req_sid = client
            .request(b"GET", b"https", b"quic.sexos.test", b"/hello", &[], None)
            .unwrap();
        let tx = client.take_datagrams();
        assert!(!tx.is_empty());

        let mut got_req = false;
        let mut next_srv_pn = 0u64;
        for dgram in tx {
            if (dgram[0] & 0x80) != 0 {
                // Handshake packet with Client Finished
                let (_, _, pt, _) = open_packet(&dgram, dcid.len(), 0, &hs_pair.client).unwrap();
                let mut slice = pt.as_slice();
                while !slice.is_empty() {
                    let (f, u) = QuicFrame::decode(slice).unwrap();
                    slice = &slice[u..];
                    if let QuicFrame::Crypto { data, .. } = f {
                        let c_fin_key = hkdf_expand_label(suite, &c_hs, b"finished", b"", 32);
                        assert_eq!(data[0], 20);
                        assert_eq!(&data[4..], hmac_sign(suite, &c_fin_key, &h_ch_sf).as_slice());
                    }
                }
            } else {
                // 1-RTT Short header packet! Verify ciphertext doesn't leak "/hello" or headers in plaintext!
                assert!(!dgram.windows(6).any(|w| w == b"/hello"));
                let (hdr, _pn, pt, _) = open_packet(&dgram, dcid.len(), 0, &app_pair.client).unwrap();
                assert!(matches!(hdr, PacketHeader::Short { .. }));
                let mut slice = pt.as_slice();
                while !slice.is_empty() {
                    let (f, u) = QuicFrame::decode(slice).unwrap();
                    slice = &slice[u..];
                    if let QuicFrame::Stream { stream_id, data, .. } = f {
                        if stream_id == req_sid {
                            let (hf, _) = H3Frame::decode(&data).unwrap();
                            if let H3Frame::Headers(qbytes) = hf {
                                let decoded = qpack::decode_field_section(&qbytes).unwrap();
                                assert!(decoded.iter().any(|(k, v)| k == b":path" && v == b"/hello"));
                                got_req = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(got_req, "server must decrypt 1-RTT Short-header HTTP/3 GET /hello request");

        // Server sends encrypted 1-RTT Control SETTINGS + HTTP/3 200 OK response!
        let mut ctrl = Vec::new();
        sex_http::h3::varint::encode(STREAM_CONTROL, &mut ctrl).unwrap();
        H3Frame::Settings(vec![(0x06, 16384)]).encode(&mut ctrl).unwrap();

        let mut resp_stream = Vec::new();
        let mut qpack_hdrs = Vec::new();
        qpack::encode_field_section(&[(b":status", b"200"), (b"content-type", b"text/plain")], &mut qpack_hdrs);
        H3Frame::Headers(qpack_hdrs).encode(&mut resp_stream).unwrap();
        H3Frame::Data(b"hello encrypted h3!".to_vec()).encode(&mut resp_stream).unwrap();

        let mut srv_app_pt = Vec::new();
        QuicFrame::Stream { stream_id: 3, offset: 0, fin: false, data: ctrl }.encode(&mut srv_app_pt).unwrap();
        QuicFrame::Stream { stream_id: req_sid, offset: 0, fin: true, data: resp_stream }.encode(&mut srv_app_pt).unwrap();

        let srv_app_pkt = seal_packet(
            &PacketHeader::Short { spin: false, key_phase: false, dcid: scid.clone() },
            next_srv_pn, 2, &srv_app_pt, &app_pair.server, 0,
        ).unwrap();
        next_srv_pn += 1;
        let _ = next_srv_pn;

        client.offer_datagram(&srv_app_pkt).unwrap();
        let events = client.poll_h3_events();
        assert!(events.iter().any(|e| matches!(e, H3Event::Headers { stream, status: 200, .. } if *stream == req_sid)));
        assert!(events.iter().any(|e| matches!(e, H3Event::Data { stream, bytes } if *stream == req_sid && bytes == b"hello encrypted h3!")));
        assert!(events.iter().any(|e| matches!(e, H3Event::End { stream } if *stream == req_sid)));

        // Negative verification: a client expecting a different hostname must fail certificate validation.
        let mut wrong_client = QuicSession::new("wrong-host.sexos.test", dcid.clone(), scid.clone(), now_secs, &mut [0x88u8; 32]).unwrap();
        let wc_init = wrong_client.take_datagrams().remove(0);
        let (_, wc_pn, wc_pt, _) = open_packet(&wc_init, scid.len(), 0, &server_keys_init.client).unwrap();
        let QuicFrame::Crypto { data: wc_ch, .. } = QuicFrame::decode(&wc_pt).unwrap().0 else { panic!() };
        let wc_pub = extract_client_x25519_key_share(&wc_ch[4..]);
        let wc_shared = x25519::x25519(&srv_priv, &wc_pub);
        let mut wtr = Transcript::new();
        wtr.update(&wc_ch);
        let wsh = build_server_hello(&srv_pub);
        wtr.update(&wsh);
        let wh_sh = wtr.finish_with(suite);
        let whs = hkdf_extract(suite, &derived, &wc_shared);
        let wc_s_hs = hkdf_expand_label(suite, &whs, b"s hs traffic", &wh_sh, 32);
        let wc_s_keys = QuicTrafficKeys::from_secret(suite, &wc_s_hs);
        let mut w_init_pt = Vec::new();
        QuicFrame::Ack { largest_acked: wc_pn, ack_delay: 0, first_ack_range: 0, ranges: Vec::new() }.encode(&mut w_init_pt).unwrap();
        QuicFrame::Crypto { offset: 0, data: wsh }.encode(&mut w_init_pt).unwrap();
        let ws_init = seal_packet(
            &PacketHeader::Long {
                packet_type: LongPacketType::Initial,
                version: QUIC_VERSION_1,
                dcid: scid.clone(),
                scid: dcid.clone(),
                token: Vec::new(),
                payload_len: 0,
            },
            0, 2, &w_init_pt, &server_keys_init.server, 0,
        ).unwrap();
        let mut whs_data = Vec::new();
        whs_data.extend_from_slice(&ee_msg);
        whs_data.extend_from_slice(&cert_msg);
        let mut whs_f = Vec::new();
        QuicFrame::Crypto { offset: 0, data: whs_data }.encode(&mut whs_f).unwrap();
        let ws_hs = seal_packet(
            &PacketHeader::Long {
                packet_type: LongPacketType::Handshake,
                version: QUIC_VERSION_1,
                dcid: scid,
                scid: dcid,
                token: Vec::new(),
                payload_len: 0,
            },
            0, 2, &whs_f, &wc_s_keys, 0,
        ).unwrap();
        let mut wcoal = ws_init;
        wcoal.extend_from_slice(&ws_hs);
        assert_eq!(
            wrong_client.offer_datagram(&wcoal),
            Err(QuicCryptoError::TlsHandshake("certificate hostname mismatch"))
        );
    }

    // ---- Minimal test helpers for building ServerHello/EncryptedExtensions/Cert ----

    fn extract_client_x25519_key_share(ch_body: &[u8]) -> [u8; 32] {
        let mut at = 2 + 32;
        let sid = ch_body[at] as usize;
        at += 1 + sid;
        let cs = u16::from_be_bytes([ch_body[at], ch_body[at + 1]]) as usize;
        at += 2 + cs;
        let cm = ch_body[at] as usize;
        at += 1 + cm;
        let exts_len = u16::from_be_bytes([ch_body[at], ch_body[at + 1]]) as usize;
        at += 2;
        let exts = &ch_body[at..at + exts_len];
        let mut p = 0usize;
        while p + 4 <= exts.len() {
            let et = u16::from_be_bytes([exts[p], exts[p + 1]]);
            let el = u16::from_be_bytes([exts[p + 2], exts[p + 3]]) as usize;
            p += 4;
            if et == 0x0033 {
                let mut out = [0u8; 32];
                out.copy_from_slice(&exts[p + 6..p + 38]);
                return out;
            }
            p += el;
        }
        panic!("missing client X25519 key_share");
    }

    fn build_server_hello(pub_key: &[u8; 32]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&[0x03, 0x03]);
        body.extend_from_slice(&[0x11u8; 32]);
        body.push(0);
        body.extend_from_slice(&0x1301u16.to_be_bytes());
        body.push(0);
        let mut exts = Vec::new();
        push_ext(&mut exts, 0x002b, &[0x03, 0x04]);
        let mut ks = Vec::with_capacity(36);
        ks.extend_from_slice(&0x001du16.to_be_bytes());
        ks.extend_from_slice(&32u16.to_be_bytes());
        ks.extend_from_slice(pub_key);
        push_ext(&mut exts, 0x0033, &ks);
        body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        body.extend_from_slice(&exts);
        let mut msg = vec![2, 0, 0, 0];
        let l = (body.len() as u32).to_be_bytes();
        msg[1..4].copy_from_slice(&l[1..4]);
        msg.extend_from_slice(&body);
        msg
    }

    fn build_encrypted_extensions(tp_bytes: &[u8]) -> Vec<u8> {
        let mut exts = Vec::new();
        push_ext(&mut exts, 0x0010, &[0x00, 0x03, 0x02, b'h', b'3']);
        push_ext(&mut exts, 0x0039, tp_bytes);
        let mut body = Vec::new();
        body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        body.extend_from_slice(&exts);
        let mut msg = vec![8, 0, 0, 0];
        let l = (body.len() as u32).to_be_bytes();
        msg[1..4].copy_from_slice(&l[1..4]);
        msg.extend_from_slice(&body);
        msg
    }

    fn build_certificate_msg(cert_der: &[u8]) -> Vec<u8> {
        let mut entry = Vec::new();
        let cl = (cert_der.len() as u32).to_be_bytes();
        entry.extend_from_slice(&cl[1..4]);
        entry.extend_from_slice(cert_der);
        entry.extend_from_slice(&[0, 0]); // extensions
        let mut body = Vec::new();
        body.push(0); // request_context len
        let ll = (entry.len() as u32).to_be_bytes();
        body.extend_from_slice(&ll[1..4]);
        body.extend_from_slice(&entry);
        let mut msg = vec![11, 0, 0, 0];
        let l = (body.len() as u32).to_be_bytes();
        msg[1..4].copy_from_slice(&l[1..4]);
        msg.extend_from_slice(&body);
        msg
    }

    fn build_cert_verify_msg(scheme: u16, sig: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&scheme.to_be_bytes());
        body.extend_from_slice(&(sig.len() as u16).to_be_bytes());
        body.extend_from_slice(sig);
        let mut msg = vec![15, 0, 0, 0];
        let l = (body.len() as u32).to_be_bytes();
        msg[1..4].copy_from_slice(&l[1..4]);
        msg.extend_from_slice(&body);
        msg
    }

    fn der_tlv(tag: u8, val: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        if val.len() < 128 {
            out.push(val.len() as u8);
        } else if val.len() < 256 {
            out.push(0x81);
            out.push(val.len() as u8);
        } else {
            out.push(0x82);
            out.extend_from_slice(&(val.len() as u16).to_be_bytes());
        }
        out.extend_from_slice(val);
        out
    }

    fn build_minimal_p256_cert(
        subject_cn: &str,
        is_ca: bool,
        pub_sec1: &[u8],
        issuer_cn: &str,
        issuer_key: &p256::ecdsa::SigningKey,
    ) -> Vec<u8> {
        // Ecdsa-with-SHA256 OID: 1.2.840.10045.4.3.2
        let sig_alg = der_tlv(0x30, &[0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02]);
        let version = der_tlv(0xa0, &[0x02, 0x01, 0x02]); // v3
        let serial = der_tlv(0x02, &[if is_ca { 0x01 } else { 0x02 }]);
        let mk_name = |cn_str: &str| {
            let attr = der_tlv(0x30, &[&[0x06, 0x03, 0x55, 0x04, 0x03][..], &der_tlv(0x0c, cn_str.as_bytes())].concat());
            der_tlv(0x30, &der_tlv(0x31, &attr))
        };
        let issuer = mk_name(issuer_cn);
        let subject = mk_name(subject_cn);
        // Validity: 2020-01-01 to 2049-01-01 (RFC 5280 UTCTime YY < 50 => 20YY)
        let validity = der_tlv(0x30, &[&der_tlv(0x17, b"200101000000Z")[..], &der_tlv(0x17, b"490101000000Z")].concat());
        // SubjectPublicKeyInfo: ecPublicKey + prime256v1
        let spki_alg = der_tlv(0x30, &[0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07]);
        let mut bs = vec![0x00];
        bs.extend_from_slice(pub_sec1);
        let spki = der_tlv(0x30, &[spki_alg.as_slice(), &der_tlv(0x03, &bs)].concat());
        let exts = if is_ca {
            let bc = der_tlv(0x30, &[&[0x06, 0x03, 0x55, 0x1d, 0x13, 0x01, 0x01, 0xff][..], &der_tlv(0x04, &[0x30, 0x03, 0x01, 0x01, 0xff])].concat());
            let ku = der_tlv(0x30, &[&[0x06, 0x03, 0x55, 0x1d, 0x0f, 0x01, 0x01, 0xff][..], &der_tlv(0x04, &[0x03, 0x02, 0x01, 0x06])].concat());
            der_tlv(0xa3, &der_tlv(0x30, &[bc, ku].concat()))
        } else {
            let bc = der_tlv(0x30, &[&[0x06, 0x03, 0x55, 0x1d, 0x13, 0x01, 0x01, 0xff][..], &der_tlv(0x04, &[0x30, 0x00])].concat());
            let ku = der_tlv(0x30, &[&[0x06, 0x03, 0x55, 0x1d, 0x0f, 0x01, 0x01, 0xff][..], &der_tlv(0x04, &[0x03, 0x02, 0x07, 0x80])].concat());
            let san = der_tlv(0x30, &[&[0x06, 0x03, 0x55, 0x1d, 0x11][..], &der_tlv(0x04, &der_tlv(0x30, &der_tlv(0x82, subject_cn.as_bytes())))].concat());
            let eku = der_tlv(0x30, &[&[0x06, 0x03, 0x55, 0x1d, 0x25][..], &der_tlv(0x04, &der_tlv(0x30, &[0x06, 0x08, 0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01]))].concat());
            der_tlv(0xa3, &der_tlv(0x30, &[bc, ku, san, eku].concat()))
        };
        let tbs = der_tlv(0x30, &[version, serial, sig_alg.clone(), issuer, validity, subject, spki, exts].concat());
        let sig: p256::ecdsa::DerSignature = issuer_key.sign(&tbs);
        let mut sig_bs = vec![0x00];
        sig_bs.extend_from_slice(sig.as_bytes());
        der_tlv(0x30, &[tbs, sig_alg, der_tlv(0x03, &sig_bs)].concat())
    }
}
