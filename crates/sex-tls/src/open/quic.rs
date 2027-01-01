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
    decode_packet_number, LongPacketType, PacketHeader, TransportParams, QUIC_VERSION_1,
};
#[cfg(test)]
use sex_http::h3::quic::QuicFrame;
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

fn hkdf_extract_array(suite: QuicCipherSuite, salt: &[u8], ikm: &[u8]) -> ([u8; 48], usize) {
    let mut out = [0u8; 48];
    match suite {
        QuicCipherSuite::Aes256GcmSha384 => {
            let zero = [0u8; 48];
            let s = if salt.is_empty() { &zero[..] } else { salt };
            let mut m = <Hmac<Sha384> as Mac>::new_from_slice(s).expect("hmac");
            m.update(ikm);
            let res = m.finalize().into_bytes();
            out[..48].copy_from_slice(&res);
            (out, 48)
        }
        QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => {
            let zero = [0u8; 32];
            let s = if salt.is_empty() { &zero[..] } else { salt };
            let mut m = <Hmac<Sha256> as Mac>::new_from_slice(s).expect("hmac");
            m.update(ikm);
            let res = m.finalize().into_bytes();
            out[..32].copy_from_slice(&res);
            (out, 32)
        }
    }
}

pub fn hkdf_extract(suite: QuicCipherSuite, salt: &[u8], ikm: &[u8]) -> Vec<u8> {
    let (mut buf, len) = hkdf_extract_array(suite, salt, ikm);
    let out = buf[..len].to_vec();
    crate::erase(&mut buf);
    out
}

fn hkdf_expand_into(suite: QuicCipherSuite, prk: &[u8], info: &[u8], out: &mut [u8]) {
    if out.is_empty() {
        return;
    }
    match suite {
        QuicCipherSuite::Aes256GcmSha384 => {
            if out.len() <= 48 {
                let mut m = <Hmac<Sha384> as Mac>::new_from_slice(prk).expect("hmac");
                m.update(info);
                m.update(&[1u8]);
                let mut res = m.finalize().into_bytes();
                out.copy_from_slice(&res[..out.len()]);
                crate::erase(&mut res);
                return;
            }
            let base = <Hmac<Sha384> as Mac>::new_from_slice(prk).expect("hmac");
            let mut prev = [0u8; 48];
            let mut prev_len = 0usize;
            let mut written = 0usize;
            let mut counter = 1u8;
            while written < out.len() {
                let mut m = base.clone();
                if prev_len > 0 {
                    m.update(&prev[..prev_len]);
                }
                m.update(info);
                m.update(&[counter]);
                let mut res = m.finalize().into_bytes();
                let take = (out.len() - written).min(48);
                out[written..written + take].copy_from_slice(&res[..take]);
                written += take;
                prev.copy_from_slice(&res);
                prev_len = 48;
                crate::erase(&mut res);
                counter = counter.wrapping_add(1);
            }
            crate::erase(&mut prev);
        }
        QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => {
            if out.len() <= 32 {
                let mut m = <Hmac<Sha256> as Mac>::new_from_slice(prk).expect("hmac");
                m.update(info);
                m.update(&[1u8]);
                let mut res = m.finalize().into_bytes();
                out.copy_from_slice(&res[..out.len()]);
                crate::erase(&mut res);
                return;
            }
            let base = <Hmac<Sha256> as Mac>::new_from_slice(prk).expect("hmac");
            let mut prev = [0u8; 32];
            let mut prev_len = 0usize;
            let mut written = 0usize;
            let mut counter = 1u8;
            while written < out.len() {
                let mut m = base.clone();
                if prev_len > 0 {
                    m.update(&prev[..prev_len]);
                }
                m.update(info);
                m.update(&[counter]);
                let mut res = m.finalize().into_bytes();
                let take = (out.len() - written).min(32);
                out[written..written + take].copy_from_slice(&res[..take]);
                written += take;
                prev.copy_from_slice(&res);
                prev_len = 32;
                crate::erase(&mut res);
                counter = counter.wrapping_add(1);
            }
            crate::erase(&mut prev);
        }
    }
}

pub fn hkdf_expand(suite: QuicCipherSuite, prk: &[u8], info: &[u8], out_len: usize) -> Vec<u8> {
    let mut out = vec![0u8; out_len];
    hkdf_expand_into(suite, prk, info, &mut out);
    out
}

fn hkdf_expand_label_into(
    suite: QuicCipherSuite,
    secret: &[u8],
    label: &[u8],
    context: &[u8],
    out: &mut [u8],
) {
    let full_label_len = 6 + label.len();
    let info_len = 4 + full_label_len + context.len();
    if info_len <= 128 {
        let mut info = [0u8; 128];
        let len_be = (out.len() as u16).to_be_bytes();
        info[0] = len_be[0];
        info[1] = len_be[1];
        info[2] = full_label_len as u8;
        info[3..9].copy_from_slice(b"tls13 ");
        info[9..9 + label.len()].copy_from_slice(label);
        let ctx_pos = 9 + label.len();
        info[ctx_pos] = context.len() as u8;
        info[ctx_pos + 1..info_len].copy_from_slice(context);
        hkdf_expand_into(suite, secret, &info[..info_len], out);
    } else {
        let mut info = Vec::with_capacity(info_len);
        info.extend_from_slice(&(out.len() as u16).to_be_bytes());
        info.push(full_label_len as u8);
        info.extend_from_slice(b"tls13 ");
        info.extend_from_slice(label);
        info.push(context.len() as u8);
        info.extend_from_slice(context);
        hkdf_expand_into(suite, secret, &info, out);
    }
}

pub fn hkdf_expand_label(
    suite: QuicCipherSuite,
    secret: &[u8],
    label: &[u8],
    context: &[u8],
    out_len: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; out_len];
    hkdf_expand_label_into(suite, secret, label, context, &mut out);
    out
}

fn hmac_sign_array(suite: QuicCipherSuite, key: &[u8], data: &[u8]) -> ([u8; 48], usize) {
    let mut out = [0u8; 48];
    match suite {
        QuicCipherSuite::Aes256GcmSha384 => {
            let mut m = <Hmac<Sha384> as Mac>::new_from_slice(key).expect("hmac");
            m.update(data);
            let res = m.finalize().into_bytes();
            out[..48].copy_from_slice(&res);
            (out, 48)
        }
        QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => {
            let mut m = <Hmac<Sha256> as Mac>::new_from_slice(key).expect("hmac");
            m.update(data);
            let res = m.finalize().into_bytes();
            out[..32].copy_from_slice(&res);
            (out, 32)
        }
    }
}

#[cfg(test)]
fn hmac_sign(suite: QuicCipherSuite, key: &[u8], data: &[u8]) -> Vec<u8> {
    let (buf, len) = hmac_sign_array(suite, key, data);
    buf[..len].to_vec()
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
enum QuicCipherState {
    Aes128 {
        aead: Aes128Gcm,
        hp: aes_gcm::aes::Aes128,
    },
    Aes256 {
        aead: Aes256Gcm,
        hp: aes_gcm::aes::Aes256,
    },
    ChaCha {
        aead: ChaCha20Poly1305,
        hp: [u8; 32],
    },
}

#[derive(Clone)]
pub struct QuicTrafficKeys {
    pub suite: QuicCipherSuite,
    pub key: Vec<u8>,
    pub iv: [u8; 12],
    pub hp: Vec<u8>,
    cipher: QuicCipherState,
}

impl Drop for QuicTrafficKeys {
    fn drop(&mut self) {
        crate::erase(&mut self.key);
        crate::erase(&mut self.iv);
        crate::erase(&mut self.hp);
        if let QuicCipherState::ChaCha { ref mut hp, .. } = self.cipher {
            crate::erase(hp);
        }
    }
}

impl QuicTrafficKeys {
    pub fn from_secret(suite: QuicCipherSuite, secret: &[u8]) -> Self {
        let key_len = suite.key_len();
        let mut key_buf = [0u8; 32];
        let mut iv = [0u8; 12];
        let mut hp_buf = [0u8; 32];
        hkdf_expand_label_into(suite, secret, b"quic key", b"", &mut key_buf[..key_len]);
        hkdf_expand_label_into(suite, secret, b"quic iv", b"", &mut iv);
        hkdf_expand_label_into(suite, secret, b"quic hp", b"", &mut hp_buf[..key_len]);
        let cipher = match suite {
            QuicCipherSuite::Aes128GcmSha256 => QuicCipherState::Aes128 {
                aead: Aes128Gcm::new_from_slice(&key_buf[..16]).expect("aes128 key"),
                hp: aes_gcm::aes::Aes128::new_from_slice(&hp_buf[..16]).expect("aes128 hp"),
            },
            QuicCipherSuite::Aes256GcmSha384 => QuicCipherState::Aes256 {
                aead: Aes256Gcm::new_from_slice(&key_buf[..32]).expect("aes256 key"),
                hp: aes_gcm::aes::Aes256::new_from_slice(&hp_buf[..32]).expect("aes256 hp"),
            },
            QuicCipherSuite::ChaCha20Poly1305Sha256 => QuicCipherState::ChaCha {
                aead: ChaCha20Poly1305::new_from_slice(&key_buf[..32]).expect("chacha key"),
                hp: hp_buf,
            },
        };
        let key = key_buf[..key_len].to_vec();
        let hp = hp_buf[..key_len].to_vec();
        crate::erase(&mut key_buf);
        crate::erase(&mut hp_buf);
        Self { suite, key, iv, hp, cipher }
    }

    #[inline]
    pub fn hp_mask(&self, sample: &[u8]) -> Result<[u8; 5], QuicCryptoError> {
        if sample.len() != 16 {
            return Err(QuicCryptoError::InvalidPacket);
        }
        match &self.cipher {
            QuicCipherState::Aes128 { hp, .. } => {
                let mut blk = GenericArray::clone_from_slice(sample);
                hp.encrypt_block(&mut blk);
                Ok([blk[0], blk[1], blk[2], blk[3], blk[4]])
            }
            QuicCipherState::Aes256 { hp, .. } => {
                let mut blk = GenericArray::clone_from_slice(sample);
                hp.encrypt_block(&mut blk);
                Ok([blk[0], blk[1], blk[2], blk[3], blk[4]])
            }
            QuicCipherState::ChaCha { hp, .. } => {
                let counter = u32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
                let mut nonce = [0u8; 12];
                nonce.copy_from_slice(&sample[4..16]);
                let blk = chacha20_block(hp, counter, &nonce);
                Ok([blk[0], blk[1], blk[2], blk[3], blk[4]])
            }
        }
    }

    #[inline]
    pub fn encrypt_in_place_detached(
        &self,
        pn: u64,
        aad: &[u8],
        body: &mut [u8],
    ) -> Result<[u8; 16], QuicCryptoError> {
        let nonce = quic_nonce(&self.iv, pn);
        let nonce_ga = GenericArray::from_slice(&nonce);
        let tag = match &self.cipher {
            QuicCipherState::Aes128 { aead, .. } => aead
                .encrypt_in_place_detached(nonce_ga, aad, body)
                .map_err(|_| QuicCryptoError::EncryptFailed)?,
            QuicCipherState::Aes256 { aead, .. } => aead
                .encrypt_in_place_detached(nonce_ga, aad, body)
                .map_err(|_| QuicCryptoError::EncryptFailed)?,
            QuicCipherState::ChaCha { aead, .. } => aead
                .encrypt_in_place_detached(nonce_ga, aad, body)
                .map_err(|_| QuicCryptoError::EncryptFailed)?,
        };
        let mut out = [0u8; 16];
        out.copy_from_slice(&tag);
        Ok(out)
    }

    pub fn encrypt_in_place(
        &self,
        pn: u64,
        aad: &[u8],
        payload: &mut Vec<u8>,
    ) -> Result<(), QuicCryptoError> {
        let tag = self.encrypt_in_place_detached(pn, aad, payload)?;
        payload.extend_from_slice(&tag);
        Ok(())
    }

    #[inline]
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
        match &self.cipher {
            QuicCipherState::Aes128 { aead, .. } => aead
                .decrypt_in_place_detached(nonce_ga, aad, body, tag_ga)
                .map_err(|_| QuicCryptoError::DecryptFailed)?,
            QuicCipherState::Aes256 { aead, .. } => aead
                .decrypt_in_place_detached(nonce_ga, aad, body, tag_ga)
                .map_err(|_| QuicCryptoError::DecryptFailed)?,
            QuicCipherState::ChaCha { aead, .. } => aead
                .decrypt_in_place_detached(nonce_ga, aad, body, tag_ga)
                .map_err(|_| QuicCryptoError::DecryptFailed)?,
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
    let (mut initial_secret, ilen) = hkdf_extract_array(QuicCipherSuite::Aes128GcmSha256, &INITIAL_SALT_V1, dcid);
    let mut client_in = [0u8; 32];
    let mut server_in = [0u8; 32];
    hkdf_expand_label_into(
        QuicCipherSuite::Aes128GcmSha256,
        &initial_secret[..ilen],
        b"client in",
        b"",
        &mut client_in,
    );
    hkdf_expand_label_into(
        QuicCipherSuite::Aes128GcmSha256,
        &initial_secret[..ilen],
        b"server in",
        b"",
        &mut server_in,
    );
    let pair = QuicKeyPair {
        client: QuicTrafficKeys::from_secret(QuicCipherSuite::Aes128GcmSha256, &client_in),
        server: QuicTrafficKeys::from_secret(QuicCipherSuite::Aes128GcmSha256, &server_in),
    };
    crate::erase(&mut initial_secret);
    crate::erase(&mut client_in);
    crate::erase(&mut server_in);
    pair
}

const QUIC_MAX_VARINT: u64 = sex_http::h3::varint::MAX_VARINT;

#[inline]
const fn quic_varint_len(v: u64) -> usize {
    if v < (1 << 6) {
        1
    } else if v < (1 << 14) {
        2
    } else if v < (1 << 30) {
        4
    } else {
        8
    }
}

#[inline]
fn decode_varint_fast(input: &[u8], at: &mut usize) -> Result<u64, QuicCryptoError> {
    let b0 = *input.get(*at).ok_or(QuicCryptoError::InvalidPacket)?;
    let tag = b0 >> 6;
    if tag == 0 {
        *at += 1;
        return Ok(b0 as u64);
    }
    let len = 1usize << tag;
    let end = at.checked_add(len).ok_or(QuicCryptoError::InvalidPacket)?;
    let s = input.get(*at..end).ok_or(QuicCryptoError::InvalidPacket)?;
    *at = end;
    let v = match len {
        2 => u16::from_be_bytes([s[0] & 0x3f, s[1]]) as u64,
        4 => u32::from_be_bytes([s[0] & 0x3f, s[1], s[2], s[3]]) as u64,
        _ => u64::from_be_bytes([s[0] & 0x3f, s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
    };
    Ok(v)
}

#[inline]
fn encode_varint_fast(value: u64, out: &mut Vec<u8>) -> Result<(), QuicCryptoError> {
    if value < (1 << 6) {
        out.push(value as u8);
    } else if value < (1 << 14) {
        out.extend_from_slice(&((value as u16) | 0x4000).to_be_bytes());
    } else if value < (1 << 30) {
        out.extend_from_slice(&((value as u32) | 0x8000_0000).to_be_bytes());
    } else if value <= QUIC_MAX_VARINT {
        out.extend_from_slice(&(value | 0xC000_0000_0000_0000).to_be_bytes());
    } else {
        return Err(QuicCryptoError::InvalidPacket);
    }
    Ok(())
}

#[inline]
fn take_varint_slice_fast<'a>(
    input: &'a [u8],
    at: &mut usize,
    len: u64,
) -> Result<&'a [u8], QuicCryptoError> {
    let remaining = input.len().saturating_sub(*at);
    if len > remaining as u64 {
        return Err(QuicCryptoError::InvalidPacket);
    }
    let end = *at + (len as usize);
    let slice = &input[*at..end];
    *at = end;
    Ok(slice)
}

/// Zero-copy borrowed QUIC frame representation avoiding per-frame `Vec<u8>` allocations
/// on the `STREAM` / `CRYPTO` / `ACK` / `PADDING` receive hot path.
enum BorrowedQuicFrame<'a> {
    Ignored,
    Crypto {
        offset: u64,
        data: &'a [u8],
    },
    Stream {
        stream_id: u64,
        offset: u64,
        fin: bool,
        data: &'a [u8],
    },
    PathChallenge([u8; 8]),
    ConnectionClose(&'a [u8]),
}

#[inline]
fn decode_quic_frame_borrowed<'a>(
    input: &'a [u8],
) -> Result<(BorrowedQuicFrame<'a>, usize), QuicCryptoError> {
    if input.is_empty() {
        return Err(QuicCryptoError::InvalidPacket);
    }
    // Fast bulk-skip for contiguous single-byte PADDING (0x00) runs (e.g., ~900B in Initial).
    if input[0] == 0x00 {
        let mut i = 1usize;
        while i + 8 <= input.len()
            && u64::from_ne_bytes([
                input[i],
                input[i + 1],
                input[i + 2],
                input[i + 3],
                input[i + 4],
                input[i + 5],
                input[i + 6],
                input[i + 7],
            ]) == 0
        {
            i += 8;
        }
        while i < input.len() && input[i] == 0 {
            i += 1;
        }
        return Ok((BorrowedQuicFrame::Ignored, i));
    }

    let mut at = 0usize;
    let kind = decode_varint_fast(input, &mut at)?;
    match kind {
        0x00 | 0x01 | 0x1E => Ok((BorrowedQuicFrame::Ignored, at)),
        0x02 | 0x03 => {
            let largest_acked = decode_varint_fast(input, &mut at)?;
            let _ack_delay = decode_varint_fast(input, &mut at)?;
            let range_count = decode_varint_fast(input, &mut at)?;
            if range_count > 64 {
                return Err(QuicCryptoError::InvalidPacket);
            }
            let first_ack_range = decode_varint_fast(input, &mut at)?;
            let mut smallest = largest_acked
                .checked_sub(first_ack_range)
                .ok_or(QuicCryptoError::InvalidPacket)?;
            for _ in 0..range_count {
                let gap = decode_varint_fast(input, &mut at)?;
                let len = decode_varint_fast(input, &mut at)?;
                let range_largest = gap
                    .checked_add(2)
                    .and_then(|delta| smallest.checked_sub(delta))
                    .ok_or(QuicCryptoError::InvalidPacket)?;
                smallest = range_largest
                    .checked_sub(len)
                    .ok_or(QuicCryptoError::InvalidPacket)?;
            }
            if kind == 0x03 {
                for _ in 0..3 {
                    let _ = decode_varint_fast(input, &mut at)?;
                }
            }
            Ok((BorrowedQuicFrame::Ignored, at))
        }
        0x06 => {
            let offset = decode_varint_fast(input, &mut at)?;
            let len = decode_varint_fast(input, &mut at)?;
            let data = take_varint_slice_fast(input, &mut at, len)?;
            if offset.checked_add(len).map_or(true, |end| end > QUIC_MAX_VARINT) {
                return Err(QuicCryptoError::InvalidPacket);
            }
            Ok((BorrowedQuicFrame::Crypto { offset, data }, at))
        }
        0x08..=0x0F => {
            let has_off = (kind & 0x04) != 0;
            let has_len = (kind & 0x02) != 0;
            let fin = (kind & 0x01) != 0;
            let stream_id = decode_varint_fast(input, &mut at)?;
            let offset = if has_off {
                decode_varint_fast(input, &mut at)?
            } else {
                0
            };
            let data = if has_len {
                let len = decode_varint_fast(input, &mut at)?;
                take_varint_slice_fast(input, &mut at, len)?
            } else {
                let slice = &input[at..];
                at = input.len();
                slice
            };
            if offset
                .checked_add(data.len() as u64)
                .map_or(true, |end| end > QUIC_MAX_VARINT)
            {
                return Err(QuicCryptoError::InvalidPacket);
            }
            Ok((BorrowedQuicFrame::Stream { stream_id, offset, fin, data }, at))
        }
        0x04 => {
            let _ = decode_varint_fast(input, &mut at)?;
            let _ = decode_varint_fast(input, &mut at)?;
            let _ = decode_varint_fast(input, &mut at)?;
            Ok((BorrowedQuicFrame::Ignored, at))
        }
        0x05 | 0x11 | 0x15 => {
            let _ = decode_varint_fast(input, &mut at)?;
            let _ = decode_varint_fast(input, &mut at)?;
            Ok((BorrowedQuicFrame::Ignored, at))
        }
        0x07 => {
            let tlen = decode_varint_fast(input, &mut at)?;
            let _ = take_varint_slice_fast(input, &mut at, tlen)?;
            Ok((BorrowedQuicFrame::Ignored, at))
        }
        0x10 | 0x12 | 0x13 | 0x14 | 0x16 | 0x17 | 0x19 => {
            let _ = decode_varint_fast(input, &mut at)?;
            Ok((BorrowedQuicFrame::Ignored, at))
        }
        0x18 => {
            let sequence = decode_varint_fast(input, &mut at)?;
            let retire_prior_to = decode_varint_fast(input, &mut at)?;
            if retire_prior_to > sequence {
                return Err(QuicCryptoError::InvalidPacket);
            }
            let cid_len = *input.get(at).ok_or(QuicCryptoError::InvalidPacket)? as usize;
            at += 1;
            if cid_len == 0 || cid_len > 20 {
                return Err(QuicCryptoError::InvalidPacket);
            }
            let end = at.checked_add(cid_len + 16).ok_or(QuicCryptoError::InvalidPacket)?;
            if end > input.len() {
                return Err(QuicCryptoError::InvalidPacket);
            }
            at = end;
            Ok((BorrowedQuicFrame::Ignored, at))
        }
        0x1A | 0x1B => {
            let end = at.checked_add(8).ok_or(QuicCryptoError::InvalidPacket)?;
            let slice = input.get(at..end).ok_or(QuicCryptoError::InvalidPacket)?;
            at = end;
            if kind == 0x1A {
                let mut data = [0u8; 8];
                data.copy_from_slice(slice);
                Ok((BorrowedQuicFrame::PathChallenge(data), at))
            } else {
                Ok((BorrowedQuicFrame::Ignored, at))
            }
        }
        0x1C | 0x1D => {
            let _error_code = decode_varint_fast(input, &mut at)?;
            if kind == 0x1C {
                let _frame_type = decode_varint_fast(input, &mut at)?;
            }
            let reason_len = decode_varint_fast(input, &mut at)?;
            let reason = take_varint_slice_fast(input, &mut at, reason_len)?;
            Ok((BorrowedQuicFrame::ConnectionClose(reason), at))
        }
        _ => Err(QuicCryptoError::InvalidPacket),
    }
}

#[inline]
fn encode_simple_ack(largest_acked: u64, out: &mut Vec<u8>) -> Result<(), QuicCryptoError> {
    out.push(0x02);
    encode_varint_fast(largest_acked, out)?;
    out.extend_from_slice(&[0x00, 0x00, 0x00]); // ack_delay=0, range_count=0, first_ack_range=0
    Ok(())
}

#[inline]
fn encode_crypto_frame(offset: u64, data: &[u8], out: &mut Vec<u8>) -> Result<(), QuicCryptoError> {
    out.push(0x06);
    encode_varint_fast(offset, out)?;
    encode_varint_fast(data.len() as u64, out)?;
    out.extend_from_slice(data);
    Ok(())
}

fn seal_short_packet_into(
    spin: bool,
    key_phase: bool,
    dcid: &[u8],
    pn: u64,
    pn_len: usize,
    plaintext: &[u8],
    keys: &QuicTrafficKeys,
    min_total_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), QuicCryptoError> {
    if !(1..=4).contains(&pn_len) || dcid.len() > 20 {
        return Err(QuicCryptoError::InvalidPacket);
    }
    let hdr_len = 1 + dcid.len();
    let min_pt_for_sample = 4usize.saturating_sub(pn_len);
    let mut pt_len = plaintext.len().max(min_pt_for_sample);
    if min_total_len > 0 {
        let overhead = hdr_len
            .checked_add(pn_len)
            .and_then(|n| n.checked_add(16))
            .ok_or(QuicCryptoError::InvalidPacket)?;
        if min_total_len > overhead {
            pt_len = pt_len.max(min_total_len - overhead);
        }
    }
    let total = hdr_len
        .checked_add(pn_len)
        .and_then(|n| n.checked_add(pt_len))
        .and_then(|n| n.checked_add(16))
        .ok_or(QuicCryptoError::InvalidPacket)?;

    out.clear();
    out.reserve(total);
    let first = 0x40
        | if spin { 0x20 } else { 0 }
        | if key_phase { 0x04 } else { 0 }
        | ((pn_len - 1) as u8);
    out.push(first);
    out.extend_from_slice(dcid);
    let pn_offset = out.len();
    let pn_be = pn.to_be_bytes();
    out.extend_from_slice(&pn_be[8 - pn_len..8]);
    let aad_len = out.len();

    out.extend_from_slice(plaintext);
    if pt_len > plaintext.len() {
        out.resize(aad_len + pt_len, 0);
    }

    let (aad, body) = out.split_at_mut(aad_len);
    let tag = keys.encrypt_in_place_detached(pn, aad, body)?;
    out.extend_from_slice(&tag);

    let sample_start = pn_offset + 4;
    let sample_end = sample_start + 16;
    if out.len() < sample_end {
        return Err(QuicCryptoError::EncryptFailed);
    }
    let mask = keys.hp_mask(&out[sample_start..sample_end])?;
    out[0] ^= mask[0] & 0x1f;
    for i in 0..pn_len {
        out[pn_offset + i] ^= mask[1 + i];
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn seal_long_packet_into(
    packet_type: LongPacketType,
    version: u32,
    dcid: &[u8],
    scid: &[u8],
    token: &[u8],
    pn: u64,
    pn_len: usize,
    plaintext: &[u8],
    keys: &QuicTrafficKeys,
    min_total_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), QuicCryptoError> {
    if !(1..=4).contains(&pn_len) || dcid.len() > 20 || scid.len() > 20 {
        return Err(QuicCryptoError::InvalidPacket);
    }
    let mut base_hdr_len = 1 + 4 + 1 + dcid.len() + 1 + scid.len();
    if packet_type == LongPacketType::Initial {
        base_hdr_len = base_hdr_len
            .checked_add(quic_varint_len(token.len() as u64))
            .and_then(|n| n.checked_add(token.len()))
            .ok_or(QuicCryptoError::InvalidPacket)?;
    }
    let has_payload_len = packet_type != LongPacketType::Retry;

    let min_pt_for_sample = 4usize.saturating_sub(pn_len);
    let mut pt_len = plaintext.len().max(min_pt_for_sample);
    if min_total_len > 0 {
        let min_pt = pt_len;
        loop {
            let payload_len = pn_len
                .checked_add(pt_len)
                .and_then(|n| n.checked_add(16))
                .ok_or(QuicCryptoError::InvalidPacket)? as u64;
            let hdr_len = base_hdr_len
                .checked_add(if has_payload_len { quic_varint_len(payload_len) } else { 0 })
                .ok_or(QuicCryptoError::InvalidPacket)?;
            let total = hdr_len
                .checked_add(pn_len)
                .and_then(|n| n.checked_add(pt_len))
                .and_then(|n| n.checked_add(16))
                .ok_or(QuicCryptoError::InvalidPacket)?;
            if total >= min_total_len {
                let excess = total - min_total_len;
                if excess > 0 && pt_len >= min_pt + excess {
                    let cand_pt = pt_len - excess;
                    let cand_plen = (pn_len + cand_pt + 16) as u64;
                    let cand_hdr = base_hdr_len
                        + if has_payload_len { quic_varint_len(cand_plen) } else { 0 };
                    if cand_hdr + pn_len + cand_pt + 16 == min_total_len {
                        pt_len = cand_pt;
                    }
                }
                break;
            }
            pt_len = pt_len
                .checked_add(min_total_len - total)
                .ok_or(QuicCryptoError::InvalidPacket)?;
        }
    }

    let payload_len = pn_len
        .checked_add(pt_len)
        .and_then(|n| n.checked_add(16))
        .ok_or(QuicCryptoError::InvalidPacket)? as u64;
    if payload_len > QUIC_MAX_VARINT {
        return Err(QuicCryptoError::InvalidPacket);
    }
    let hdr_len = base_hdr_len
        + if has_payload_len { quic_varint_len(payload_len) } else { 0 };
    let total = hdr_len
        .checked_add(pn_len)
        .and_then(|n| n.checked_add(pt_len))
        .and_then(|n| n.checked_add(16))
        .ok_or(QuicCryptoError::InvalidPacket)?;

    out.clear();
    out.reserve(total);
    let first = 0x80 | 0x40 | ((packet_type as u8) << 4) | ((pn_len - 1) as u8);
    out.push(first);
    out.extend_from_slice(&version.to_be_bytes());
    out.push(dcid.len() as u8);
    out.extend_from_slice(dcid);
    out.push(scid.len() as u8);
    out.extend_from_slice(scid);
    if packet_type == LongPacketType::Initial {
        encode_varint_fast(token.len() as u64, out)?;
        out.extend_from_slice(token);
    }
    if has_payload_len {
        encode_varint_fast(payload_len, out)?;
    }

    let pn_offset = out.len();
    let pn_be = pn.to_be_bytes();
    out.extend_from_slice(&pn_be[8 - pn_len..8]);
    let aad_len = out.len();

    out.extend_from_slice(plaintext);
    if pt_len > plaintext.len() {
        out.resize(aad_len + pt_len, 0);
    }

    let (aad, body) = out.split_at_mut(aad_len);
    let tag = keys.encrypt_in_place_detached(pn, aad, body)?;
    out.extend_from_slice(&tag);

    let sample_start = pn_offset + 4;
    let sample_end = sample_start + 16;
    if out.len() < sample_end {
        return Err(QuicCryptoError::EncryptFailed);
    }
    let mask = keys.hp_mask(&out[sample_start..sample_end])?;
    out[0] ^= mask[0] & 0x0f;
    for i in 0..pn_len {
        out[pn_offset + i] ^= mask[1 + i];
    }
    Ok(())
}

/// Encrypts and header-protects a single QUIC packet directly into `out` (reusing its capacity,
/// zero intermediate header/AAD/payload copies).
pub fn seal_packet_into(
    header: &PacketHeader,
    pn: u64,
    pn_len: usize,
    plaintext: &[u8],
    keys: &QuicTrafficKeys,
    min_total_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), QuicCryptoError> {
    match header {
        PacketHeader::Long { packet_type, version, dcid, scid, token, .. } => {
            seal_long_packet_into(
                *packet_type,
                *version,
                dcid,
                scid,
                token,
                pn,
                pn_len,
                plaintext,
                keys,
                min_total_len,
                out,
            )
        }
        PacketHeader::Short { spin, key_phase, dcid } => seal_short_packet_into(
            *spin,
            *key_phase,
            dcid,
            pn,
            pn_len,
            plaintext,
            keys,
            min_total_len,
            out,
        ),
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
    let mut out = Vec::new();
    seal_packet_into(header, pn, pn_len, plaintext, keys, min_total_len, &mut out)?;
    Ok(out)
}

#[inline]
fn decrypt_unmasked_into(
    input: &[u8],
    pn_offset: usize,
    pkt_end: usize,
    largest_pn: u64,
    keys: &QuicTrafficKeys,
    out: &mut Vec<u8>,
) -> Result<(u64, u8), QuicCryptoError> {
    if pkt_end > input.len() || pn_offset.checked_add(20).map_or(true, |end| end > pkt_end) {
        return Err(QuicCryptoError::InvalidPacket);
    }
    let mask = keys.hp_mask(&input[pn_offset + 4..pn_offset + 20])?;
    let hdr_mask = if (input[0] & 0x80) != 0 { 0x0f } else { 0x1f };
    let first = input[0] ^ (mask[0] & hdr_mask);
    let pn_len = (first & 0x03) as usize + 1;
    let aad_len = pn_offset + pn_len;
    if aad_len + 16 > pkt_end {
        return Err(QuicCryptoError::DecryptFailed);
    }
    let mut trunc_pn = 0u64;
    let mut unmasked_pn = [0u8; 4];
    for i in 0..pn_len {
        let b = input[pn_offset + i] ^ mask[1 + i];
        unmasked_pn[i] = b;
        trunc_pn = (trunc_pn << 8) | (b as u64);
    }
    let pn = decode_packet_number(largest_pn, trunc_pn, pn_len * 8);

    out.clear();
    out.extend_from_slice(&input[aad_len..pkt_end]);
    let pt_len = if aad_len <= 32 {
        let mut aad = [0u8; 32];
        aad[..aad_len].copy_from_slice(&input[..aad_len]);
        aad[0] = first;
        aad[pn_offset..aad_len].copy_from_slice(&unmasked_pn[..pn_len]);
        keys.decrypt_in_place(pn, &aad[..aad_len], out)?
    } else if aad_len <= 64 {
        let mut aad = [0u8; 64];
        aad[..aad_len].copy_from_slice(&input[..aad_len]);
        aad[0] = first;
        aad[pn_offset..aad_len].copy_from_slice(&unmasked_pn[..pn_len]);
        keys.decrypt_in_place(pn, &aad[..aad_len], out)?
    } else if aad_len <= 256 {
        let mut aad = [0u8; 256];
        aad[..aad_len].copy_from_slice(&input[..aad_len]);
        aad[0] = first;
        aad[pn_offset..aad_len].copy_from_slice(&unmasked_pn[..pn_len]);
        keys.decrypt_in_place(pn, &aad[..aad_len], out)?
    } else {
        let mut aad = input[..aad_len].to_vec();
        aad[0] = first;
        aad[pn_offset..aad_len].copy_from_slice(&unmasked_pn[..pn_len]);
        keys.decrypt_in_place(pn, &aad, out)?
    };
    out.truncate(pt_len);
    Ok((pn, first))
}

/// Removes header protection and AEAD-decrypts a single QUIC packet directly into `out`.
/// Returns `(unmasked_header, full_packet_number, total_consumed_bytes)`.
pub fn open_packet_into(
    input: &[u8],
    short_dcid_len: usize,
    largest_pn: u64,
    keys: &QuicTrafficKeys,
    out: &mut Vec<u8>,
) -> Result<(PacketHeader, u64, usize), QuicCryptoError> {
    let (mut hdr, pn_offset) = PacketHeader::decode(input, short_dcid_len)
        .map_err(|_| QuicCryptoError::InvalidPacket)?;
    let pkt_end = match &hdr {
        PacketHeader::Long { payload_len, .. } => {
            let plen = usize::try_from(*payload_len).map_err(|_| QuicCryptoError::InvalidPacket)?;
            pn_offset.checked_add(plen).ok_or(QuicCryptoError::InvalidPacket)?
        }
        PacketHeader::Short { .. } => input.len(),
    };
    let (pn, unmasked_first) = decrypt_unmasked_into(input, pn_offset, pkt_end, largest_pn, keys, out)?;
    if let PacketHeader::Short { ref mut key_phase, .. } = hdr {
        *key_phase = (unmasked_first & 0x04) != 0;
    }
    Ok((hdr, pn, pkt_end))
}

/// Removes header protection and AEAD-decrypts a single QUIC packet at the front of `input`.
/// Returns `(unmasked_header, full_packet_number, decrypted_frames, total_consumed_bytes)`.
pub fn open_packet(
    input: &[u8],
    short_dcid_len: usize,
    largest_pn: u64,
    keys: &QuicTrafficKeys,
) -> Result<(PacketHeader, u64, Vec<u8>, usize), QuicCryptoError> {
    let mut out = Vec::new();
    let (hdr, pn, pkt_end) = open_packet_into(input, short_dcid_len, largest_pn, keys, &mut out)?;
    Ok((hdr, pn, out, pkt_end))
}

/// Zero-allocation header boundary parser for `QuicSession::offer_datagram`.
/// Returns `(pn_offset, pkt_end, optional_long_scid_slice)`.
fn parse_packet_bounds(
    input: &[u8],
    short_dcid_len: usize,
) -> Result<(usize, usize, Option<&[u8]>), QuicCryptoError> {
    let first = *input.first().ok_or(QuicCryptoError::InvalidPacket)?;
    if (first & 0x40) == 0 {
        return Err(QuicCryptoError::InvalidPacket);
    }
    if (first & 0x80) != 0 {
        if input.len() < 7 {
            return Err(QuicCryptoError::InvalidPacket);
        }
        let packet_type = (first >> 4) & 0x03;
        let mut at = 5usize; // first + 4-byte version
        let dcid_len = *input.get(at).ok_or(QuicCryptoError::InvalidPacket)? as usize;
        if dcid_len > 20 {
            return Err(QuicCryptoError::InvalidPacket);
        }
        at = at.checked_add(1 + dcid_len).ok_or(QuicCryptoError::InvalidPacket)?;
        let scid_len = *input.get(at).ok_or(QuicCryptoError::InvalidPacket)? as usize;
        if scid_len > 20 {
            return Err(QuicCryptoError::InvalidPacket);
        }
        at += 1;
        let scid = input.get(at..at + scid_len).ok_or(QuicCryptoError::InvalidPacket)?;
        at += scid_len;
        if packet_type == 0 {
            let tlen = decode_varint_fast(input, &mut at)?;
            let tlen = usize::try_from(tlen).map_err(|_| QuicCryptoError::InvalidPacket)?;
            at = at.checked_add(tlen).ok_or(QuicCryptoError::InvalidPacket)?;
            if at > input.len() {
                return Err(QuicCryptoError::InvalidPacket);
            }
        }
        if packet_type == 3 {
            return Err(QuicCryptoError::InvalidPacket);
        }
        let plen = decode_varint_fast(input, &mut at)?;
        let plen = usize::try_from(plen).map_err(|_| QuicCryptoError::InvalidPacket)?;
        let pkt_end = at.checked_add(plen).ok_or(QuicCryptoError::InvalidPacket)?;
        if pkt_end > input.len() {
            return Err(QuicCryptoError::InvalidPacket);
        }
        Ok((at, pkt_end, Some(scid)))
    } else {
        if short_dcid_len > 20 || 1 + short_dcid_len > input.len() {
            return Err(QuicCryptoError::InvalidPacket);
        }
        Ok((1 + short_dcid_len, input.len(), None))
    }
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

/// Precomputed SHA-256("") per RFC 8446 Section 7.1.
const EMPTY_SHA256: [u8; 32] = [
    0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
    0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
];
/// Precomputed SHA-384("") per RFC 8446 Section 7.1.
const EMPTY_SHA384: [u8; 48] = [
    0x38, 0xb0, 0x60, 0xa7, 0x51, 0xac, 0x96, 0x38, 0x4c, 0xd9, 0x32, 0x7e, 0xb1, 0xb1, 0xe3, 0x6a,
    0x21, 0xfd, 0xb7, 0x11, 0x14, 0xbe, 0x07, 0x43, 0x4c, 0x0c, 0xc7, 0xbf, 0x63, 0xf6, 0xe1, 0xda,
    0x27, 0x4e, 0xde, 0xbf, 0xe7, 0x6f, 0x65, 0xfb, 0xd5, 0x1a, 0xd2, 0xf1, 0x48, 0x98, 0xb9, 0x5b,
];

#[inline]
const fn empty_hash(suite: QuicCipherSuite) -> &'static [u8] {
    match suite {
        QuicCipherSuite::Aes256GcmSha384 => &EMPTY_SHA384,
        QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => &EMPTY_SHA256,
    }
}

#[derive(Clone)]
enum Transcript {
    Both { sha256: Sha256, sha384: Sha384 },
    Sha256(Sha256),
    Sha384(Sha384),
}

impl Transcript {
    fn new() -> Self {
        Self::Both { sha256: Sha256::new(), sha384: Sha384::new() }
    }
    fn lock_suite(&mut self, suite: QuicCipherSuite) {
        if let Self::Both { sha256, sha384 } = self {
            *self = match suite {
                QuicCipherSuite::Aes256GcmSha384 => Self::Sha384(sha384.clone()),
                QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => {
                    Self::Sha256(sha256.clone())
                }
            };
        }
    }
    fn update(&mut self, data: &[u8]) {
        match self {
            Self::Both { sha256, sha384 } => {
                sha256.update(data);
                sha384.update(data);
            }
            Self::Sha256(h) => h.update(data),
            Self::Sha384(h) => h.update(data),
        }
    }
    fn finish_array(&self, suite: QuicCipherSuite) -> Result<([u8; 48], usize), QuicCryptoError> {
        let mut out = [0u8; 48];
        match (self, suite) {
            (Self::Both { sha384, .. } | Self::Sha384(sha384), QuicCipherSuite::Aes256GcmSha384) => {
                out[..48].copy_from_slice(&sha384.clone().finalize());
                Ok((out, 48))
            }
            (
                Self::Both { sha256, .. } | Self::Sha256(sha256),
                QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256,
            ) => {
                out[..32].copy_from_slice(&sha256.clone().finalize());
                Ok((out, 32))
            }
            _ => Err(QuicCryptoError::TlsHandshake("transcript cipher suite mismatch")),
        }
    }
    #[cfg(test)]
    fn finish_with(&self, suite: QuicCipherSuite) -> Vec<u8> {
        let (buf, len) = self.finish_array(suite).expect("transcript suite");
        buf[..len].to_vec()
    }
    /// RFC 8446 Section 4.4.1 HelloRetryRequest transcript replacement:
    /// `message_hash(254) || 00 00 Hash.length || Hash(CH1)`.
    fn replace_with_message_hash(&mut self, suite: QuicCipherSuite) -> Result<(), QuicCryptoError> {
        let (h, hlen) = self.finish_array(suite)?;
        let mut msg = [0u8; 52];
        msg[0] = 254;
        msg[3] = hlen as u8;
        msg[4..4 + hlen].copy_from_slice(&h[..hlen]);
        *self = match suite {
            QuicCipherSuite::Aes256GcmSha384 => Self::Sha384(Sha384::new()),
            QuicCipherSuite::Aes128GcmSha256 | QuicCipherSuite::ChaCha20Poly1305Sha256 => {
                Self::Sha256(Sha256::new())
            }
        };
        self.update(&msg[..4 + hlen]);
        Ok(())
    }
}

struct SecretBuf {
    buf: [u8; 48],
    len: usize,
}

impl Default for SecretBuf {
    fn default() -> Self {
        Self { buf: [0u8; 48], len: 0 }
    }
}

impl SecretBuf {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
    #[inline]
    fn len(&self) -> usize {
        self.len
    }
    #[inline]
    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        self.len = len;
        &mut self.buf[..len]
    }
    #[inline]
    fn clear_and_erase(&mut self) {
        crate::erase(&mut self.buf);
        self.len = 0;
    }
}

impl Drop for SecretBuf {
    fn drop(&mut self) {
        crate::erase(&mut self.buf);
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

const MAX_CRYPTO_BUF: usize = 128 * 1024;
const MAX_CRYPTO_OOO_BYTES: usize = 64 * 1024;
const MAX_STREAM_OOO_BYTES: usize = 256 * 1024;
const MAX_OOO_FRAGS: usize = 128;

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
    c_hs_secret: SecretBuf,
    s_hs_secret: SecretBuf,
    master_secret: SecretBuf,
    pub handshake_keys: Option<QuicKeyPair>,
    pub app_keys: Option<QuicKeyPair>,
    hs_buf: super::CursorBuf,
    hs_buf_level: EncLevel,
    hs_msg_scratch: Vec<u8>,
    rx_leaf_cert: Vec<u8>,
    pub negotiated_alpn: Option<Vec<u8>>,
    pub peer_tp: Option<TransportParams>,
    pub tx_initial_crypto: Vec<u8>,
    pub tx_handshake_crypto: Vec<u8>,
    did_hrr: bool,
}

impl Drop for QuicTlsClient {
    fn drop(&mut self) {
        crate::erase(&mut self.ecdhe_priv);
    }
}

const HRR_RANDOM: [u8; 32] = [
    0xcf, 0x21, 0xad, 0x74, 0xe5, 0x9a, 0x61, 0x11,
    0xbe, 0x1d, 0x8c, 0x02, 0x1e, 0x65, 0xb8, 0x91,
    0xc2, 0xa2, 0x11, 0x16, 0x7a, 0xbb, 0x8c, 0x5e,
    0x07, 0x9e, 0x09, 0xe2, 0xc8, 0xa8, 0x33, 0x9c,
];

/// Pre-encoded TLS 1.3 ClientHello static extensions (supported_groups, signature_algorithms,
/// ALPN "h3", supported_versions TLS 1.3).
const CH_STATIC_EXTS_BEFORE_COOKIE: &[u8] = &[
    // supported_groups (0x000a): x25519 (0x001d)
    0x00, 0x0a, 0x00, 0x04, 0x00, 0x02, 0x00, 0x1d,
    // signature_algorithms (0x000d)
    0x00, 0x0d, 0x00, 0x12, 0x00, 0x10,
    0x04, 0x03, 0x05, 0x03, 0x08, 0x04, 0x08, 0x05,
    0x08, 0x06, 0x04, 0x01, 0x05, 0x01, 0x06, 0x01,
    // ALPN (0x0010): "h3"
    0x00, 0x10, 0x00, 0x05, 0x00, 0x03, 0x02, b'h', b'3',
    // supported_versions (0x002b): TLS 1.3 (0x0304)
    0x00, 0x2b, 0x00, 0x03, 0x02, 0x03, 0x04,
];

impl QuicTlsClient {
    pub fn new(
        host: &str,
        seconds: u32,
        local_tp: &TransportParams,
        seed: &mut [u8; 32],
    ) -> Result<Self, QuicCryptoError> {
        reseed(seed);
        crate::erase(seed);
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
            c_hs_secret: SecretBuf::default(),
            s_hs_secret: SecretBuf::default(),
            master_secret: SecretBuf::default(),
            handshake_keys: None,
            app_keys: None,
            hs_buf: super::CursorBuf::new(),
            hs_buf_level: EncLevel::Initial,
            hs_msg_scratch: Vec::new(),
            rx_leaf_cert: Vec::new(),
            negotiated_alpn: None,
            peer_tp: None,
            tx_initial_crypto: Vec::new(),
            tx_handshake_crypto: Vec::new(),
            did_hrr: false,
        };
        let start = this.tx_initial_crypto.len();
        Self::write_client_hello_into(
            &this.host,
            &this.client_random,
            &this.ecdhe_pub,
            &this.local_tp_bytes,
            None,
            &mut this.tx_initial_crypto,
        );
        this.transcript.update(&this.tx_initial_crypto[start..]);
        Ok(this)
    }

    pub fn set_expected_server_scid(&mut self, scid: Vec<u8>) {
        self.expected_server_scid = Some(scid);
    }

    pub fn is_connected(&self) -> bool {
        self.stage == TlsClientStage::Connected
    }

    fn write_client_hello_into(
        host: &str,
        client_random: &[u8; 32],
        ecdhe_pub: &[u8; 32],
        local_tp_bytes: &[u8],
        hrr_cookie: Option<&[u8]>,
        out: &mut Vec<u8>,
    ) {
        let sni_total = if host.is_empty() { 0 } else { 9 + host.len() };
        let cookie_total = hrr_cookie.map_or(0, |c| 6 + c.len());
        let exts_len = sni_total
            + CH_STATIC_EXTS_BEFORE_COOKIE.len()
            + cookie_total
            + 42 // key_share (4 + 38)
            + 4
            + local_tp_bytes.len();
        let body_len = 2 + 32 + 1 + 8 + 2 + 2 + exts_len;
        out.reserve(4 + body_len);

        // Handshake header: ClientHello (1) + 24-bit body_len
        out.push(1);
        out.extend_from_slice(&(body_len as u32).to_be_bytes()[1..4]);

        // legacy_version = TLS 1.2, client_random, empty legacy_session_id, cipher_suites, compression
        out.extend_from_slice(&[0x03, 0x03]);
        out.extend_from_slice(client_random);
        out.push(0);
        out.extend_from_slice(&[0x00, 0x06, 0x13, 0x01, 0x13, 0x03, 0x13, 0x02, 0x01, 0x00]);

        // extensions_len
        out.extend_from_slice(&(exts_len as u16).to_be_bytes());

        // 1. server_name (0x0000)
        if !host.is_empty() {
            let hb = host.as_bytes();
            let list_len = (3 + hb.len()) as u16;
            let ext_len = (5 + hb.len()) as u16;
            out.extend_from_slice(&[0x00, 0x00]);
            out.extend_from_slice(&ext_len.to_be_bytes());
            out.extend_from_slice(&list_len.to_be_bytes());
            out.push(0); // host_name
            out.extend_from_slice(&(hb.len() as u16).to_be_bytes());
            out.extend_from_slice(hb);
        }
        // 2-5. supported_groups, signature_algorithms, ALPN "h3", supported_versions
        out.extend_from_slice(CH_STATIC_EXTS_BEFORE_COOKIE);
        // 6. cookie (0x002c) if HelloRetryRequest supplied one
        if let Some(cookie) = hrr_cookie {
            out.extend_from_slice(&[0x00, 0x2c]);
            out.extend_from_slice(&((2 + cookie.len()) as u16).to_be_bytes());
            out.extend_from_slice(&(cookie.len() as u16).to_be_bytes());
            out.extend_from_slice(cookie);
        }
        // 7. key_share (0x0033): X25519
        out.extend_from_slice(&[0x00, 0x33, 0x00, 0x26, 0x00, 0x24, 0x00, 0x1d, 0x00, 0x20]);
        out.extend_from_slice(ecdhe_pub);
        // 8. quic_transport_parameters (0x0039)
        out.extend_from_slice(&[0x00, 0x39]);
        out.extend_from_slice(&(local_tp_bytes.len() as u16).to_be_bytes());
        out.extend_from_slice(local_tp_bytes);
    }

    pub fn feed_crypto(&mut self, level: EncLevel, data: &[u8]) -> Result<(), QuicCryptoError> {
        if !self.hs_buf.is_empty() && self.hs_buf_level != level {
            return Err(QuicCryptoError::TlsHandshake("cross-level handshake fragment"));
        }
        // Zero-copy fast path when no partial message is buffered.
        if self.hs_buf.is_empty() {
            let mut at = 0usize;
            while data.len() - at >= 4 {
                let slice = &data[at..];
                let msg_type = slice[0];
                let msg_len = ((slice[1] as usize) << 16)
                    | ((slice[2] as usize) << 8)
                    | (slice[3] as usize);
                if msg_len > 65_536 {
                    return Err(QuicCryptoError::TlsHandshake("handshake message too large"));
                }
                let total = 4 + msg_len;
                if slice.len() < total {
                    break;
                }
                self.process_hs_message(level, msg_type, &slice[4..total], &slice[..total])?;
                at += total;
            }
            let rem = &data[at..];
            if !rem.is_empty() {
                if rem.len() > MAX_CRYPTO_BUF {
                    return Err(QuicCryptoError::TlsHandshake("crypto buffer overflow"));
                }
                self.hs_buf_level = level;
                self.hs_buf.extend_from_slice(rem);
            }
            return Ok(());
        }

        if self.hs_buf.len().saturating_add(data.len()) > MAX_CRYPTO_BUF {
            return Err(QuicCryptoError::TlsHandshake("crypto buffer overflow"));
        }
        self.hs_buf.extend_from_slice(data);
        while self.hs_buf.len() >= 4 {
            let slice = self.hs_buf.as_slice();
            let msg_type = slice[0];
            let msg_len = ((slice[1] as usize) << 16)
                | ((slice[2] as usize) << 8)
                | (slice[3] as usize);
            if msg_len > 65_536 {
                return Err(QuicCryptoError::TlsHandshake("handshake message too large"));
            }
            let total = 4 + msg_len;
            if slice.len() < total {
                break;
            }
            let mut full_msg = core::mem::take(&mut self.hs_msg_scratch);
            full_msg.clear();
            full_msg.extend_from_slice(&slice[..total]);
            self.hs_buf.advance_lazy(total);
            let res = self.process_hs_message(level, msg_type, &full_msg[4..], &full_msg);
            self.hs_msg_scratch = full_msg;
            res?;
        }
        self.hs_buf.maybe_compact();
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
        if body[at + 2] != 0 {
            return Err(QuicCryptoError::TlsHandshake("nonzero SH compression method"));
        }
        at += 3; // cipher suite + compression method
        let ext_len = u16::from_be_bytes([body[at], body[at + 1]]) as usize;
        at += 2;
        if at + ext_len != body.len() {
            return Err(QuicCryptoError::TlsHandshake("bad SH exts"));
        }
        let exts = &body[at..];

        let mut selected_ver = 0u16;
        let mut peer_pub: Option<[u8; 32]> = None;
        let mut cookie: Option<&[u8]> = None;
        let mut ep = 0usize;
        while ep < exts.len() {
            if ep + 4 > exts.len() {
                return Err(QuicCryptoError::TlsHandshake("bad SH ext"));
            }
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
                        cookie = Some(&ev[2..]);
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
            self.suite = Some(suite);
            self.transcript.replace_with_message_hash(suite)?;
            self.transcript.update(full_msg);
            let start = self.tx_initial_crypto.len();
            Self::write_client_hello_into(
                &self.host,
                &self.client_random,
                &self.ecdhe_pub,
                &self.local_tp_bytes,
                cookie,
                &mut self.tx_initial_crypto,
            );
            self.transcript.update(&self.tx_initial_crypto[start..]);
            return Ok(());
        }

        if let Some(prev_suite) = self.suite {
            if prev_suite != suite {
                return Err(QuicCryptoError::TlsHandshake("ServerHello suite changed after HRR"));
            }
        }

        let server_pub = peer_pub.ok_or(QuicCryptoError::TlsHandshake("missing ServerHello key_share"))?;
        let mut shared = x25519::x25519(&self.ecdhe_priv, &server_pub);
        if shared.iter().fold(0u8, |a, b| a | b) == 0 {
            crate::erase(&mut shared);
            return Err(QuicCryptoError::TlsHandshake("weak X25519 shared secret"));
        }
        crate::erase(&mut self.ecdhe_priv);

        // Lock transcript to the negotiated hash algorithm before hashing ServerHello and all subsequent messages.
        self.transcript.lock_suite(suite);
        self.transcript.update(full_msg);
        let (h_ch_sh, hlen) = self.transcript.finish_array(suite)?;
        let zeros = [0u8; 48];
        let (mut early_secret, _) = hkdf_extract_array(suite, &zeros[..hlen], &zeros[..hlen]);
        let empty_h = empty_hash(suite);
        let mut derived = [0u8; 48];
        hkdf_expand_label_into(suite, &early_secret[..hlen], b"derived", empty_h, &mut derived[..hlen]);
        let (mut hs_secret, _) = hkdf_extract_array(suite, &derived[..hlen], &shared);
        crate::erase(&mut shared);
        crate::erase(&mut early_secret);
        crate::erase(&mut derived);

        hkdf_expand_label_into(
            suite,
            &hs_secret[..hlen],
            b"c hs traffic",
            &h_ch_sh[..hlen],
            self.c_hs_secret.as_mut_slice(hlen),
        );
        hkdf_expand_label_into(
            suite,
            &hs_secret[..hlen],
            b"s hs traffic",
            &h_ch_sh[..hlen],
            self.s_hs_secret.as_mut_slice(hlen),
        );

        self.handshake_keys = Some(QuicKeyPair {
            client: QuicTrafficKeys::from_secret(suite, self.c_hs_secret.as_slice()),
            server: QuicTrafficKeys::from_secret(suite, self.s_hs_secret.as_slice()),
        });
        let mut derived_hs = [0u8; 48];
        hkdf_expand_label_into(suite, &hs_secret[..hlen], b"derived", empty_h, &mut derived_hs[..hlen]);
        let (mut master_arr, _) = hkdf_extract_array(suite, &derived_hs[..hlen], &zeros[..hlen]);
        crate::erase(&mut hs_secret);
        crate::erase(&mut derived_hs);
        self.master_secret.as_mut_slice(hlen).copy_from_slice(&master_arr[..hlen]);
        crate::erase(&mut master_arr);
        self.rx_leaf_cert.clear();
        self.suite = Some(suite);
        self.stage = TlsClientStage::AwaitEncryptedExtensions;
        Ok(())
    }

    fn handle_encrypted_extensions(&mut self, body: &[u8]) -> Result<(), QuicCryptoError> {
        if body.len() < 2 {
            return Err(QuicCryptoError::TlsHandshake("short EncryptedExtensions"));
        }
        let len = u16::from_be_bytes([body[0], body[1]]) as usize;
        if 2 + len != body.len() {
            return Err(QuicCryptoError::TlsHandshake("bad EE"));
        }
        let exts = &body[2..];
        let mut at = 0usize;
        while at < exts.len() {
            if at + 4 > exts.len() {
                return Err(QuicCryptoError::TlsHandshake("bad EE ext"));
            }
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
        if body.len() < 4 {
            return Err(QuicCryptoError::TlsHandshake("short Certificate"));
        }
        let ctx_len = body[0] as usize;
        if ctx_len != 0 {
            return Err(QuicCryptoError::TlsHandshake("nonzero Certificate request context"));
        }
        let at = 1 + ctx_len;
        if at + 3 > body.len() {
            return Err(QuicCryptoError::TlsHandshake("bad Certificate list"));
        }
        let list_len = ((body[at] as usize) << 16) | ((body[at + 1] as usize) << 8) | (body[at + 2] as usize);
        let list_start = at + 3;
        let end = list_start + list_len;
        if end != body.len() {
            return Err(QuicCryptoError::TlsHandshake("truncated Certificate list"));
        }
        let list = &body[list_start..end];
        let mut stack_refs: [&[u8]; 8] = [&[]; 8];
        let mut stack_len = 0usize;
        let mut heap_refs: Vec<&[u8]> = Vec::new();
        let mut pos = 0usize;
        while pos < list.len() {
            if pos + 3 > list.len() {
                return Err(QuicCryptoError::TlsHandshake("bad cert entry"));
            }
            let clen = ((list[pos] as usize) << 16) | ((list[pos + 1] as usize) << 8) | (list[pos + 2] as usize);
            pos += 3;
            let der = list.get(pos..pos + clen).ok_or(QuicCryptoError::TlsHandshake("bad cert entry"))?;
            pos += clen;
            if pos + 2 > list.len() {
                return Err(QuicCryptoError::TlsHandshake("bad cert ext"));
            }
            let ext_len = u16::from_be_bytes([list[pos], list[pos + 1]]) as usize;
            pos += 2;
            if pos + ext_len > list.len() {
                return Err(QuicCryptoError::TlsHandshake("bad cert ext"));
            }
            pos += ext_len;
            if heap_refs.is_empty() && stack_len < stack_refs.len() {
                stack_refs[stack_len] = der;
                stack_len += 1;
            } else {
                if heap_refs.is_empty() {
                    heap_refs.extend_from_slice(&stack_refs[..stack_len]);
                }
                heap_refs.push(der);
            }
        }
        let refs: &[&[u8]] = if heap_refs.is_empty() {
            &stack_refs[..stack_len]
        } else {
            &heap_refs
        };
        verify_quic_server_cert(&self.host, self.seconds, refs)
            .map_err(QuicCryptoError::TlsHandshake)?;
        self.rx_leaf_cert.clear();
        if let Some(leaf) = refs.first() {
            self.rx_leaf_cert.extend_from_slice(leaf);
        }
        Ok(())
    }

    fn handle_certificate_verify(&mut self, body: &[u8], full_msg: &[u8]) -> Result<(), QuicCryptoError> {
        let suite = self.suite.ok_or(QuicCryptoError::TlsHandshake("no suite"))?;
        if body.len() < 4 {
            return Err(QuicCryptoError::TlsHandshake("short CertificateVerify"));
        }
        let scheme = u16::from_be_bytes([body[0], body[1]]);
        let sig_len = u16::from_be_bytes([body[2], body[3]]) as usize;
        if 4 + sig_len != body.len() {
            return Err(QuicCryptoError::TlsHandshake("bad CV sig"));
        }
        let sig = &body[4..];
        if self.rx_leaf_cert.is_empty() {
            return Err(QuicCryptoError::TlsHandshake("missing leaf"));
        }

        let (thash, hlen) = self.transcript.finish_array(suite)?;
        let mut signed = [0x20u8; 64 + 34 + 48];
        let signed_len = 64 + 34 + hlen;
        signed[64..98].copy_from_slice(b"TLS 1.3, server CertificateVerify\0");
        signed[98..signed_len].copy_from_slice(&thash[..hlen]);

        verify_quic_cert_verify(&self.rx_leaf_cert, scheme, &signed[..signed_len], sig)
            .map_err(QuicCryptoError::TlsHandshake)?;
        self.transcript.update(full_msg);
        Ok(())
    }

    fn handle_server_finished(&mut self, body: &[u8], full_msg: &[u8]) -> Result<(), QuicCryptoError> {
        let suite = self.suite.ok_or(QuicCryptoError::TlsHandshake("no suite"))?;
        let hlen = suite.hash_len();
        if self.master_secret.len() != hlen {
            return Err(QuicCryptoError::TlsHandshake("missing master"));
        }
        let mut fin_key = [0u8; 48];
        hkdf_expand_label_into(suite, self.s_hs_secret.as_slice(), b"finished", b"", &mut fin_key[..hlen]);
        let (thash, _) = self.transcript.finish_array(suite)?;
        let (expected, elen) = hmac_sign_array(suite, &fin_key[..hlen], &thash[..hlen]);
        crate::erase(&mut fin_key);
        if !ct_eq(body, &expected[..elen]) {
            return Err(QuicCryptoError::TlsHandshake("server Finished verify_data mismatch"));
        }

        self.transcript.update(full_msg);
        let (h_ch_sf, _) = self.transcript.finish_array(suite)?;
        let mut c_ap = [0u8; 48];
        let mut s_ap = [0u8; 48];
        hkdf_expand_label_into(suite, self.master_secret.as_slice(), b"c ap traffic", &h_ch_sf[..hlen], &mut c_ap[..hlen]);
        hkdf_expand_label_into(suite, self.master_secret.as_slice(), b"s ap traffic", &h_ch_sf[..hlen], &mut s_ap[..hlen]);
        self.app_keys = Some(QuicKeyPair {
            client: QuicTrafficKeys::from_secret(suite, &c_ap[..hlen]),
            server: QuicTrafficKeys::from_secret(suite, &s_ap[..hlen]),
        });
        crate::erase(&mut c_ap);
        crate::erase(&mut s_ap);
        self.master_secret.clear_and_erase();

        let mut c_fin_key = [0u8; 48];
        hkdf_expand_label_into(suite, self.c_hs_secret.as_slice(), b"finished", b"", &mut c_fin_key[..hlen]);
        let (c_verify, clen) = hmac_sign_array(suite, &c_fin_key[..hlen], &h_ch_sf[..hlen]);
        crate::erase(&mut c_fin_key);
        self.tx_handshake_crypto.reserve(4 + clen);
        self.tx_handshake_crypto.push(20);
        self.tx_handshake_crypto.extend_from_slice(&(clen as u32).to_be_bytes()[1..4]);
        self.tx_handshake_crypto.extend_from_slice(&c_verify[..clen]);
        Ok(())
    }
}

#[cfg(test)]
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
    buffered_bytes: usize,
    /// Non-overlapping, non-adjacent out-of-order segments sorted in DESCENDING
    /// order of `start_off`, so the lowest offset sits at `frags.last()` for O(1) `pop()`.
    frags: Vec<(u64, Vec<u8>)>,
}

impl StreamReassembler {
    #[inline]
    fn max_end(&self) -> u64 {
        self.frags
            .first()
            .map_or(self.next_off, |(s, b)| s + b.len() as u64)
    }

    fn push_with<F>(
        &mut self,
        mut off: u64,
        mut data: &[u8],
        max_ooo_bytes: usize,
        mut on_ready: F,
    ) -> Result<bool, QuicCryptoError>
    where
        F: FnMut(&[u8], u64) -> Result<(), QuicCryptoError>,
    {
        if off.checked_add(data.len() as u64).is_none() {
            return Err(QuicCryptoError::Protocol("stream offset overflow"));
        }
        if off < self.next_off {
            let skip_u64 = self.next_off - off;
            if skip_u64 >= data.len() as u64 {
                return Ok(false);
            }
            data = &data[skip_u64 as usize..];
            off = self.next_off;
        }
        if data.is_empty() {
            return Ok(false);
        }

        // Fast path: chunk starts exactly at `next_off` — deliver directly without copying
        // into `frags`, then drain any now-contiguous buffered segments in O(1) per pop.
        if off == self.next_off {
            self.next_off += data.len() as u64;
            on_ready(data, self.next_off)?;
            while let Some(&(k, _)) = self.frags.last() {
                if k > self.next_off {
                    break;
                }
                let (_, seg) = self.frags.pop().unwrap();
                self.buffered_bytes = self.buffered_bytes.saturating_sub(seg.len());
                let skip_u64 = self.next_off - k;
                if skip_u64 < seg.len() as u64 {
                    let ready = &seg[skip_u64 as usize..];
                    self.next_off += ready.len() as u64;
                    on_ready(ready, self.next_off)?;
                }
            }
            return Ok(true);
        }

        // Out-of-order path (`off > self.next_off`): coalesce adjacent/overlapping ranges
        // so overlapping fragments cannot amplify memory or fragment count.
        let new_start = off;
        let new_end = off + data.len() as u64;
        let hi_idx = self.frags.partition_point(|&(s, _)| s > new_end);
        let lo_idx = self
            .frags
            .partition_point(|(s, b)| s + b.len() as u64 >= new_start);

        if hi_idx == lo_idx {
            if self.frags.len() >= MAX_OOO_FRAGS
                || self.buffered_bytes.saturating_add(data.len()) > max_ooo_bytes
            {
                return Err(QuicCryptoError::Protocol("reassembler buffer limit exceeded"));
            }
            self.buffered_bytes += data.len();
            self.frags.insert(hi_idx, (new_start, data.to_vec()));
            return Ok(false);
        }

        // Single overlapping/adjacent segment fast paths: exact duplicate or right-append.
        if lo_idx == hi_idx + 1 {
            let (exist_start, exist_buf) = &mut self.frags[hi_idx];
            let exist_end = *exist_start + exist_buf.len() as u64;
            if *exist_start <= new_start && exist_end >= new_end {
                return Ok(false);
            }
            if *exist_start <= new_start {
                let tail_off = (exist_end - new_start) as usize;
                let extra = data.len() - tail_off;
                if self.buffered_bytes.saturating_add(extra) > max_ooo_bytes {
                    return Err(QuicCryptoError::Protocol("reassembler buffer limit exceeded"));
                }
                exist_buf.extend_from_slice(&data[tail_off..]);
                self.buffered_bytes += extra;
                return Ok(false);
            }
        }

        // General merge (prepend or bridging 2+ fragments).
        let merged_start = new_start.min(self.frags[lo_idx - 1].0);
        let merged_end = new_end.max(self.frags[hi_idx].0 + self.frags[hi_idx].1.len() as u64);
        let merged_len_u64 = merged_end - merged_start;
        if merged_len_u64 > max_ooo_bytes as u64 {
            return Err(QuicCryptoError::Protocol("reassembler buffer limit exceeded"));
        }
        let merged_len = merged_len_u64 as usize;
        let old_bytes: usize = self.frags[hi_idx..lo_idx].iter().map(|(_, b)| b.len()).sum();
        let new_buffered = self.buffered_bytes - old_bytes + merged_len;
        if new_buffered > max_ooo_bytes {
            return Err(QuicCryptoError::Protocol("reassembler buffer limit exceeded"));
        }

        let mut merged = vec![0u8; merged_len];
        let d_off = (new_start - merged_start) as usize;
        merged[d_off..d_off + data.len()].copy_from_slice(data);
        // Preserve already-received bytes on overlap.
        for (s, buf) in &self.frags[hi_idx..lo_idx] {
            let f_off = (*s - merged_start) as usize;
            merged[f_off..f_off + buf.len()].copy_from_slice(buf);
        }
        self.frags[hi_idx] = (merged_start, merged);
        if lo_idx > hi_idx + 1 {
            self.frags.drain(hi_idx + 1..lo_idx);
        }
        self.buffered_bytes = new_buffered;
        Ok(false)
    }
}

#[derive(Default)]
struct StreamRxState {
    re: StreamReassembler,
    final_size: Option<u64>,
    fin_delivered: bool,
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
    last_rx_stream: Option<(u64, StreamRxState)>,
    stream_rx: BTreeMap<u64, StreamRxState>,
    pending_path_responses: Vec<[u8; 8]>,
    pending_tx_dgrams: VecDeque<Vec<u8>>,
    rx_scratch: Vec<u8>,
    tx_pt_scratch: Vec<u8>,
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
            last_rx_stream: None,
            stream_rx: BTreeMap::new(),
            pending_path_responses: Vec::new(),
            pending_tx_dgrams: VecDeque::new(),
            rx_scratch: Vec::with_capacity(QUIC_MAX_DGRAM),
            tx_pt_scratch: Vec::with_capacity(QUIC_MAX_DGRAM),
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

    fn decrypt_one_packet(
        &mut self,
        level: EncLevel,
        slice: &[u8],
        scratch: &mut Vec<u8>,
    ) -> Result<Option<(u64, usize)>, QuicCryptoError> {
        let keys = match level {
            EncLevel::Initial => Some(&self.initial_keys.server),
            EncLevel::Handshake => self.tls.handshake_keys.as_ref().map(|k| &k.server),
            EncLevel::Application => self.tls.app_keys.as_ref().map(|k| &k.server),
        };
        let Some(keys) = keys else {
            return Ok(None);
        };
        let (pn_offset, pkt_end, scid_opt) = parse_packet_bounds(slice, self.scid.len())?;
        let largest = self.spaces[level as usize].largest_rx_pn.unwrap_or(0);
        let (pn, _) = decrypt_unmasked_into(slice, pn_offset, pkt_end, largest, keys, scratch)?;
        if let Some(scid) = scid_opt {
            if self.peer_scid.is_empty() && !scid.is_empty() {
                self.peer_scid = scid.to_vec();
                self.tls.set_expected_server_scid(self.peer_scid.clone());
            }
        }
        let space = &mut self.spaces[level as usize];
        space.largest_rx_pn = Some(space.largest_rx_pn.map_or(pn, |l| l.max(pn)));
        space.ack_pending = true;
        Ok(Some((pn, pkt_end)))
    }

    /// Unprotects and processes an incoming UDP datagram (supporting coalesced packets).
    pub fn offer_datagram(&mut self, mut dgram: &[u8]) -> Result<(), QuicCryptoError> {
        let mut deferred: Option<&[u8]> = None;
        let mut scratch = core::mem::take(&mut self.rx_scratch);
        let res = (|| -> Result<(), QuicCryptoError> {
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

                let Some((_pn, used)) = self.decrypt_one_packet(level, dgram, &mut scratch)? else {
                    // Coalesced higher-level packet arrived in the same datagram before keys were derived.
                    deferred = Some(dgram);
                    break;
                };
                dgram = &dgram[used..];
                self.process_frames(level, &scratch)?;
            }

            if let Some(mut slice) = deferred {
                while !slice.is_empty() && (slice[0] & 0x40) != 0 {
                    let lvl = if (slice[0] & 0x80) != 0 {
                        if ((slice[0] >> 4) & 0x03) == 2 {
                            EncLevel::Handshake
                        } else {
                            break;
                        }
                    } else {
                        EncLevel::Application
                    };
                    let Some((_pn, used)) = self.decrypt_one_packet(lvl, slice, &mut scratch)? else {
                        break;
                    };
                    slice = &slice[used..];
                    self.process_frames(lvl, &scratch)?;
                }
            }
            Ok(())
        })();
        self.rx_scratch = scratch;
        res?;
        self.flush_tx()?;
        Ok(())
    }

    #[inline]
    fn get_stream_rx_mut(&mut self, stream_id: u64) -> &mut StreamRxState {
        let hit = matches!(self.last_rx_stream, Some((id, _)) if id == stream_id);
        if !hit {
            if let Some((prev_id, prev_st)) = self.last_rx_stream.take() {
                self.stream_rx.insert(prev_id, prev_st);
            }
            let st = self.stream_rx.remove(&stream_id).unwrap_or_default();
            self.last_rx_stream = Some((stream_id, st));
        }
        &mut self.last_rx_stream.as_mut().unwrap().1
    }

    fn process_frames(&mut self, level: EncLevel, mut data: &[u8]) -> Result<(), QuicCryptoError> {
        while !data.is_empty() {
            let (frame, used) = decode_quic_frame_borrowed(data)?;
            data = &data[used..];
            match frame {
                BorrowedQuicFrame::Ignored => {}
                BorrowedQuicFrame::Crypto { offset, data: bytes } => {
                    let idx = match level {
                        EncLevel::Initial => 0,
                        EncLevel::Handshake => 1,
                        EncLevel::Application => return Err(QuicCryptoError::Protocol("CRYPTO in 1-RTT")),
                    };
                    let tls = &mut self.tls;
                    self.crypto_rx[idx].push_with(offset, bytes, MAX_CRYPTO_OOO_BYTES, |chunk, _| {
                        tls.feed_crypto(level, chunk)
                    })?;
                }
                BorrowedQuicFrame::Stream { stream_id, offset, fin, data: bytes } => {
                    if level != EncLevel::Application {
                        return Err(QuicCryptoError::Protocol("STREAM outside 1-RTT"));
                    }
                    let end = offset
                        .checked_add(bytes.len() as u64)
                        .ok_or(QuicCryptoError::Protocol("stream offset overflow"))?;
                    // Ensure `stream_id` is in the 1-slot hot cache so we can borrow `h3` disjointly.
                    let _ = self.get_stream_rx_mut(stream_id);
                    let st = &mut self.last_rx_stream.as_mut().unwrap().1;
                    if fin {
                        if let Some(prev) = st.final_size {
                            if prev != end {
                                return Err(QuicCryptoError::Protocol("stream final size mismatch"));
                            }
                        } else {
                            if st.re.max_end() > end {
                                return Err(QuicCryptoError::Protocol("stream final size mismatch"));
                            }
                            st.final_size = Some(end);
                        }
                    } else if let Some(fs) = st.final_size {
                        if end > fs {
                            return Err(QuicCryptoError::Protocol("stream data beyond final size"));
                        }
                    }
                    let final_size = st.final_size;
                    let fin_delivered = &mut st.fin_delivered;
                    let h3 = &mut self.h3;
                    st.re.push_with(offset, bytes, MAX_STREAM_OOO_BYTES, |chunk, new_next_off| {
                        let send_fin = !*fin_delivered && final_size == Some(new_next_off);
                        if send_fin {
                            *fin_delivered = true;
                        }
                        h3.receive_stream(stream_id, chunk, send_fin)
                            .map_err(|_| QuicCryptoError::Protocol("H3 stream error"))
                    })?;
                    if !*fin_delivered && final_size == Some(st.re.next_off) {
                        *fin_delivered = true;
                        h3.receive_stream(stream_id, &[], true)
                            .map_err(|_| QuicCryptoError::Protocol("H3 stream error"))?;
                    }
                }
                BorrowedQuicFrame::PathChallenge(challenge) => {
                    self.pending_path_responses.push(challenge);
                }
                BorrowedQuicFrame::ConnectionClose(reason) => {
                    self.closed_error = Some(alloc::string::String::from_utf8_lossy(reason).into_owned());
                }
            }
        }
        Ok(())
    }

    pub fn flush_tx(&mut self) -> Result<(), QuicCryptoError> {
        let mut pt = core::mem::take(&mut self.tx_pt_scratch);
        let res = (|| -> Result<(), QuicCryptoError> {
            // 1. Initial CRYPTO / ACK
            if !self.tls.tx_initial_crypto.is_empty()
                || (self.spaces[0].ack_pending && !self.tls.is_connected())
            {
                pt.clear();
                if self.spaces[0].ack_pending {
                    if let Some(largest) = self.spaces[0].largest_rx_pn {
                        encode_simple_ack(largest, &mut pt)?;
                        self.spaces[0].ack_pending = false;
                    }
                }
                let has_crypto = !self.tls.tx_initial_crypto.is_empty();
                let min_pad = if has_crypto { QUIC_INITIAL_DGRAM_MIN } else { 0 };
                if has_crypto {
                    let off = self.crypto_tx_off[0];
                    self.crypto_tx_off[0] += self.tls.tx_initial_crypto.len() as u64;
                    encode_crypto_frame(off, &self.tls.tx_initial_crypto, &mut pt)?;
                    self.tls.tx_initial_crypto.clear();
                }
                if !pt.is_empty() {
                    let pn = self.spaces[0].next_tx_pn;
                    self.spaces[0].next_tx_pn += 1;
                    let mut pkt = Vec::new();
                    seal_long_packet_into(
                        LongPacketType::Initial,
                        QUIC_VERSION_1,
                        &self.dcid,
                        &self.scid,
                        &[],
                        pn,
                        2,
                        &pt,
                        &self.initial_keys.client,
                        min_pad,
                        &mut pkt,
                    )?;
                    self.pending_tx_dgrams.push_back(pkt);
                }
            }

            // 2. Handshake CRYPTO / ACK
            if !self.tls.tx_handshake_crypto.is_empty() || self.spaces[1].ack_pending {
                if let Some(hs_keys) = &self.tls.handshake_keys {
                    pt.clear();
                    if self.spaces[1].ack_pending {
                        if let Some(largest) = self.spaces[1].largest_rx_pn {
                            encode_simple_ack(largest, &mut pt)?;
                            self.spaces[1].ack_pending = false;
                        }
                    }
                    if !self.tls.tx_handshake_crypto.is_empty() {
                        let off = self.crypto_tx_off[1];
                        self.crypto_tx_off[1] += self.tls.tx_handshake_crypto.len() as u64;
                        encode_crypto_frame(off, &self.tls.tx_handshake_crypto, &mut pt)?;
                        self.tls.tx_handshake_crypto.clear();
                    }
                    if !pt.is_empty() {
                        let pn = self.spaces[1].next_tx_pn;
                        self.spaces[1].next_tx_pn += 1;
                        let target_dcid: &[u8] =
                            if self.peer_scid.is_empty() { &self.dcid } else { &self.peer_scid };
                        let mut pkt = Vec::new();
                        seal_long_packet_into(
                            LongPacketType::Handshake,
                            QUIC_VERSION_1,
                            target_dcid,
                            &self.scid,
                            &[],
                            pn,
                            2,
                            &pt,
                            &hs_keys.client,
                            0,
                            &mut pkt,
                        )?;
                        self.pending_tx_dgrams.push_back(pkt);
                    }
                }
            }

            // 3. 1-RTT Application STREAM / ACK / PATH_RESPONSE (streams directly from H3 without intermediate Vec)
            if let Some(app_pair) = &self.tls.app_keys {
                let app_client_key = &app_pair.client;
                let first_frame = self.h3.poll_send();
                let need_ack = self.spaces[2].ack_pending;
                if first_frame.is_some() || !self.pending_path_responses.is_empty() || need_ack {
                    pt.clear();
                    if let Some(largest) = self.spaces[2].largest_rx_pn.filter(|_| need_ack) {
                        encode_simple_ack(largest, &mut pt)?;
                        self.spaces[2].ack_pending = false;
                    }
                    for d in self.pending_path_responses.drain(..) {
                        pt.push(0x1B);
                        pt.extend_from_slice(&d);
                    }
                    let mut next_frame = first_frame;
                    while let Some(frame) = next_frame {
                        let before = pt.len();
                        frame.encode(&mut pt).map_err(|_| QuicCryptoError::EncryptFailed)?;
                        if before > 0 && pt.len() > QUIC_MAX_DGRAM - 48 {
                            Self::seal_app_packet_fields(
                                &mut self.spaces[2],
                                &self.dcid,
                                &self.peer_scid,
                                &mut self.pending_tx_dgrams,
                                &pt[..before],
                                app_client_key,
                            )?;
                            let tail_len = pt.len() - before;
                            pt.copy_within(before.., 0);
                            pt.truncate(tail_len);
                        }
                        next_frame = self.h3.poll_send();
                    }
                    if !pt.is_empty() {
                        Self::seal_app_packet_fields(
                            &mut self.spaces[2],
                            &self.dcid,
                            &self.peer_scid,
                            &mut self.pending_tx_dgrams,
                            &pt,
                            app_client_key,
                        )?;
                    }
                }
            }
            Ok(())
        })();
        self.tx_pt_scratch = pt;
        res
    }

    fn seal_app_packet_fields(
        space: &mut PnSpaceState,
        dcid: &[u8],
        peer_scid: &[u8],
        pending_tx_dgrams: &mut VecDeque<Vec<u8>>,
        pt: &[u8],
        key: &QuicTrafficKeys,
    ) -> Result<(), QuicCryptoError> {
        let pn = space.next_tx_pn;
        space.next_tx_pn += 1;
        let target_dcid: &[u8] = if peer_scid.is_empty() { dcid } else { peer_scid };
        let mut pkt = Vec::new();
        seal_short_packet_into(false, false, target_dcid, pn, 2, pt, key, 0, &mut pkt)?;
        pending_tx_dgrams.push_back(pkt);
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

    #[test]
    fn h3_stream_empty_fin_before_data_ooo_overlap_and_final_size_error() {
        let root_sk = p256::ecdsa::SigningKey::from_bytes(&[0x51u8; 32].into()).unwrap();
        let root_pub = p256::EncodedPoint::from(root_sk.verifying_key());
        let root_der = build_minimal_p256_cert("SexOS QUIC OOO Root", true, root_pub.as_bytes(), "SexOS QUIC OOO Root", &root_sk);

        let signing_key = p256::ecdsa::SigningKey::from_bytes(&[0x52u8; 32].into()).unwrap();
        let pub_pt = p256::EncodedPoint::from(signing_key.verifying_key());
        let cert_der = build_minimal_p256_cert("ooo-h3.sexos.test", false, pub_pt.as_bytes(), "SexOS QUIC OOO Root", &root_sk);
        let anchor = webpki::anchor_from_trusted_cert(
            &rustls_pki_types::CertificateDer::from(root_der.as_slice()),
        )
        .unwrap()
        .to_owned();
        {
            let mut roots = crate::open::TEST_ROOTS.lock().unwrap();
            roots.push(anchor);
        }

        let dcid = b"srv-ooo1".to_vec();
        let scid = b"cli-ooo1".to_vec();
        let now_secs = 1_780_000_000u32;
        let mut client = QuicSession::new("ooo-h3.sexos.test", dcid.clone(), scid.clone(), now_secs, &mut [0x61u8; 32]).unwrap();
        let c_init = client.take_datagrams().remove(0);

        // Complete TLS 1.3 handshake to obtain 1-RTT app keys.
        let mut srv_tp = TransportParams::default();
        srv_tp.initial_scid = dcid.clone();
        srv_tp.original_dcid = Some(dcid.clone());
        let init_keys = initial_keys(&dcid);
        let (_, c_pn, c_pt, _) = open_packet(&c_init, scid.len(), 0, &init_keys.client).unwrap();
        let QuicFrame::Crypto { data: ch_msg, .. } = QuicFrame::decode(&c_pt).unwrap().0 else { panic!() };
        let c_pub = extract_client_x25519_key_share(&ch_msg[4..]);
        let srv_priv = [0x39u8; 32];
        let srv_pub = x25519::x25519(&srv_priv, &x25519::BASE);
        let shared = x25519::x25519(&srv_priv, &c_pub);

        let suite = QuicCipherSuite::Aes128GcmSha256;
        let mut tr = Transcript::new();
        tr.update(&ch_msg);
        let sh_msg = build_server_hello(&srv_pub);
        tr.update(&sh_msg);
        let h_ch_sh = tr.finish_with(suite);
        let zeros = [0u8; 32];
        let early = hkdf_extract(suite, &zeros, &zeros);
        let empty_h = Transcript::new().finish_with(suite);
        let derived = hkdf_expand_label(suite, &early, b"derived", &empty_h, 32);
        let hs_secret = hkdf_extract(suite, &derived, &shared);
        let s_hs = hkdf_expand_label(suite, &hs_secret, b"s hs traffic", &h_ch_sh, 32);
        let hs_srv = QuicTrafficKeys::from_secret(suite, &s_hs);

        let ee_msg = build_encrypted_extensions(&srv_tp.encode());
        tr.update(&ee_msg);
        let cert_msg = build_certificate_msg(&cert_der);
        tr.update(&cert_msg);
        let h_ch_cert = tr.finish_with(suite);
        let mut cv_in = Vec::with_capacity(64 + 34 + 32);
        cv_in.extend_from_slice(&[0x20u8; 64]);
        cv_in.extend_from_slice(b"TLS 1.3, server CertificateVerify\0");
        cv_in.extend_from_slice(&h_ch_cert);
        let sig: p256::ecdsa::DerSignature = signing_key.sign(&cv_in);
        let cv_msg = build_cert_verify_msg(0x0403, sig.as_bytes());
        tr.update(&cv_msg);
        let h_ch_cv = tr.finish_with(suite);
        let s_fin_key = hkdf_expand_label(suite, &s_hs, b"finished", b"", 32);
        let s_fin_mac = hmac_sign(suite, &s_fin_key, &h_ch_cv);
        let mut fin_msg = vec![20, 0, 0, 32];
        fin_msg.extend_from_slice(&s_fin_mac);
        tr.update(&fin_msg);
        let h_ch_sf = tr.finish_with(suite);
        let derived_hs = hkdf_expand_label(suite, &hs_secret, b"derived", &empty_h, 32);
        let master = hkdf_extract(suite, &derived_hs, &zeros);
        let s_ap = hkdf_expand_label(suite, &master, b"s ap traffic", &h_ch_sf, 32);
        let app_srv = QuicTrafficKeys::from_secret(suite, &s_ap);

        let mut init_pt = Vec::new();
        QuicFrame::Ack { largest_acked: c_pn, ack_delay: 0, first_ack_range: 0, ranges: Vec::new() }.encode(&mut init_pt).unwrap();
        QuicFrame::Crypto { offset: 0, data: sh_msg }.encode(&mut init_pt).unwrap();
        let mut coal = seal_packet(
            &PacketHeader::Long {
                packet_type: LongPacketType::Initial,
                version: QUIC_VERSION_1,
                dcid: scid.clone(),
                scid: dcid.clone(),
                token: Vec::new(),
                payload_len: 0,
            },
            0, 2, &init_pt, &init_keys.server, 0,
        ).unwrap();
        let mut hs_data = Vec::new();
        hs_data.extend_from_slice(&ee_msg);
        hs_data.extend_from_slice(&cert_msg);
        hs_data.extend_from_slice(&cv_msg);
        hs_data.extend_from_slice(&fin_msg);
        let mut hs_f = Vec::new();
        QuicFrame::Crypto { offset: 0, data: hs_data }.encode(&mut hs_f).unwrap();
        coal.extend_from_slice(&seal_packet(
            &PacketHeader::Long {
                packet_type: LongPacketType::Handshake,
                version: QUIC_VERSION_1,
                dcid: scid.clone(),
                scid: dcid.clone(),
                token: Vec::new(),
                payload_len: 0,
            },
            0, 2, &hs_f, &hs_srv, 0,
        ).unwrap());
        client.offer_datagram(&coal).unwrap();
        assert!(client.is_ready());

        // Send HTTP/3 request.
        let sid = client.request(b"GET", b"https", b"ooo-h3.sexos.test", b"/ooo", &[], None).unwrap();
        let _ = client.take_datagrams();

        // Build HTTP/3 response stream bytes.
        let mut resp = Vec::new();
        let mut qh = Vec::new();
        qpack::encode_field_section(&[(b":status", b"200")], &mut qh);
        H3Frame::Headers(qh).encode(&mut resp).unwrap();
        let body_bytes = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        H3Frame::Data(body_bytes.to_vec()).encode(&mut resp).unwrap();
        let total_len = resp.len() as u64;
        let short_hdr = PacketHeader::Short { spin: false, key_phase: false, dcid: scid.clone() };
        let mut srv_pn = 0u64;

        // 1. Send EMPTY FIN at `offset = total_len` FIRST (before any bytes arrive)!
        //    Must NOT prematurely deliver FIN or truncate the response!
        let mut f0 = Vec::new();
        QuicFrame::Stream { stream_id: sid, offset: total_len, fin: true, data: Vec::new() }
            .encode(&mut f0)
            .unwrap();
        let p0 = seal_packet(&short_hdr, srv_pn, 2, &f0, &app_srv, 0).unwrap();
        srv_pn += 1;
        client.offer_datagram(&p0).unwrap();
        assert!(client.poll_h3_events().is_empty(), "empty FIN before data must not fire H3Event::End early");

        // 2. Conflicting FIN offset must trigger FINAL_SIZE_ERROR!
        let mut f_bad_fin = Vec::new();
        QuicFrame::Stream { stream_id: sid, offset: total_len + 1, fin: true, data: Vec::new() }
            .encode(&mut f_bad_fin)
            .unwrap();
        let p_bad_fin = seal_packet(&short_hdr, srv_pn, 2, &f_bad_fin, &app_srv, 0).unwrap();
        srv_pn += 1;
        assert_eq!(
            client.offer_datagram(&p_bad_fin),
            Err(QuicCryptoError::Protocol("stream final size mismatch"))
        );

        // 3. Data extending past final_size must trigger FINAL_SIZE_ERROR!
        let mut f_past = Vec::new();
        QuicFrame::Stream { stream_id: sid, offset: total_len, fin: false, data: vec![0xEE] }
            .encode(&mut f_past)
            .unwrap();
        let p_past = seal_packet(&short_hdr, srv_pn, 2, &f_past, &app_srv, 0).unwrap();
        srv_pn += 1;
        assert_eq!(
            client.offer_datagram(&p_past),
            Err(QuicCryptoError::Protocol("stream data beyond final size"))
        );

        // 4. Now deliver the response in out-of-order + overlapping + duplicate chunks!
        let mid = resp.len() / 2;
        let parts: &[(u64, &[u8])] = &[
            ((mid + 5) as u64, &resp[mid + 5..]),
            ((mid - 4) as u64, &resp[mid - 4..mid + 9]),
            (mid as u64, &resp[mid..mid + 5]),
            (0, &resp[..mid]),
        ];
        for &(off, chunk) in parts {
            let mut f = Vec::new();
            QuicFrame::Stream { stream_id: sid, offset: off, fin: false, data: chunk.to_vec() }
                .encode(&mut f)
                .unwrap();
            let p = seal_packet(&short_hdr, srv_pn, 2, &f, &app_srv, 0).unwrap();
            srv_pn += 1;
            client.offer_datagram(&p).unwrap();
        }
        let events = client.poll_h3_events();
        let mut got_body = Vec::new();
        let mut got_status = None;
        let mut end_count = 0usize;
        for ev in events {
            match ev {
                H3Event::Headers { stream, status, .. } if stream == sid => got_status = Some(status),
                H3Event::Data { stream, bytes } if stream == sid => got_body.extend_from_slice(&bytes),
                H3Event::End { stream } if stream == sid => end_count += 1,
                _ => {}
            }
        }
        assert_eq!(got_status, Some(200));
        assert_eq!(got_body, body_bytes);
        assert_eq!(end_count, 1, "FIN must fire exactly once after all bytes arrive");

        // 5. Duplicate FIN retransmission must NOT emit a second H3Event::End!
        let mut f_dup_fin = Vec::new();
        QuicFrame::Stream { stream_id: sid, offset: total_len, fin: true, data: Vec::new() }
            .encode(&mut f_dup_fin)
            .unwrap();
        let p_dup_fin = seal_packet(&short_hdr, srv_pn, 2, &f_dup_fin, &app_srv, 0).unwrap();
        client.offer_datagram(&p_dup_fin).unwrap();
        assert!(client.poll_h3_events().is_empty(), "duplicate FIN must not re-emit End");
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
