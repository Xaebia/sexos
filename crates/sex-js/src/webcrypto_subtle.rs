// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` + `alloc` W3C WebCrypto (`crypto.subtle`) implementation in pure Rust.
//!
//! Uses `sha2`, `aes`, `ghash`, and `aes-gcm` (`no_std`, hardware-accelerated where available)
//! with `#![forbid(unsafe_code)]`, suitable for both embedded `sex-js` integration and
//! standalone compilation.
//!
//! Implemented primitives & APIs:
//! - **FIPS 180-4**: [`sha256`], [`sha384`], [`sha512`] (+ streaming hashers)
//! - **RFC 2104**: [`hmac`], [`hmac_sha256`], [`hmac_sha384`], [`hmac_sha512`], [`hmac_verify`]
//! - **RFC 5869**: [`hkdf_extract`], [`hkdf_expand`], [`hkdf_derive_bits`]
//! - **RFC 8018**: [`pbkdf2_derive_bits`]
//! - **NIST SP 800-38D**: [`aes_gcm_encrypt`], [`aes_gcm_decrypt`] (AES-128-GCM & AES-256-GCM)
//! - **RFC 8439 / RFC 4122**: [`ChaCha20Rng`] with 65,536-byte `QuotaExceededError` limit and v4 `random_uuid`
//! - **W3C WebCrypto**: [`CryptoKey`], [`KeyUsage`], [`JwkKey`], [`SubtleCrypto`]

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::hint::black_box;
use core::ops::BitOr;

// ============================================================================
// Errors
// ============================================================================

/// W3C WebCrypto DOMException-aligned error variants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CryptoError {
    /// Requested random byte length exceeds the WebCrypto 65,536-byte quota.
    QuotaExceededError,
    /// Unsupported algorithm, hash, key length, or key format.
    NotSupportedError,
    /// Key usage mismatch, algorithm mismatch, or export of a non-extractable key.
    InvalidAccessError,
    /// Malformed key material, invalid JWK, invalid IV/tag length, or invalid parameters.
    DataError,
    /// Cryptographic operation failed (e.g., GCM authentication failure, HKDF length overflow,
    /// PBKDF2 zero iterations, or non-byte-aligned derive length).
    OperationError,
}

impl fmt::Display for CryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CryptoError::QuotaExceededError => write!(f, "QuotaExceededError"),
            CryptoError::NotSupportedError => write!(f, "NotSupportedError"),
            CryptoError::InvalidAccessError => write!(f, "InvalidAccessError"),
            CryptoError::DataError => write!(f, "DataError"),
            CryptoError::OperationError => write!(f, "OperationError"),
        }
    }
}

// ============================================================================
// Constant-Time Utilities & Zeroization
// ============================================================================

/// Constant-time byte slice equality comparison.
///
/// Compares all bytes without early exit when lengths match.
#[inline(never)]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    black_box(diff) == 0
}

/// Best-effort safe zeroization of sensitive byte buffers without `unsafe`.
#[inline(never)]
pub fn zeroize(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = black_box(0u8);
    }
    black_box(buf);
}

// ============================================================================
// FIPS 180-4 Hash Primitives (SHA-256, SHA-384, SHA-512)
// ============================================================================

/// Supported WebCrypto SHA-2 digest algorithms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashAlgorithm {
    Sha256,
    Sha384,
    Sha512,
}

impl HashAlgorithm {
    /// Digest output length in bytes.
    pub const fn output_len(self) -> usize {
        match self {
            HashAlgorithm::Sha256 => 32,
            HashAlgorithm::Sha384 => 48,
            HashAlgorithm::Sha512 => 64,
        }
    }

    /// Internal compression block length in bytes.
    pub const fn block_len(self) -> usize {
        match self {
            HashAlgorithm::Sha256 => 64,
            HashAlgorithm::Sha384 => 128,
            HashAlgorithm::Sha512 => 128,
        }
    }

    /// Canonical W3C WebCrypto algorithm identifier.
    pub const fn name(self) -> &'static str {
        match self {
            HashAlgorithm::Sha256 => "SHA-256",
            HashAlgorithm::Sha384 => "SHA-384",
            HashAlgorithm::Sha512 => "SHA-512",
        }
    }

    /// Canonical JWK `alg` value when used with HMAC.
    pub const fn jwk_hmac_alg(self) -> &'static str {
        match self {
            HashAlgorithm::Sha256 => "HS256",
            HashAlgorithm::Sha384 => "HS384",
            HashAlgorithm::Sha512 => "HS512",
        }
    }
}

/// Streaming FIPS 180-4 SHA-256 hasher.
#[derive(Clone)]
pub struct Sha256(sha2::Sha256);

impl Sha256 {
    pub fn new() -> Self {
        use sha2::Digest;
        Self(sha2::Sha256::new())
    }

    pub fn update(&mut self, data: &[u8]) {
        use sha2::Digest;
        self.0.update(data);
    }

    pub fn finalize(self) -> [u8; 32] {
        use sha2::Digest;
        self.0.finalize().into()
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Streaming FIPS 180-4 SHA-512 hasher.
#[derive(Clone)]
pub struct Sha512(sha2::Sha512);

impl Sha512 {
    pub fn new() -> Self {
        use sha2::Digest;
        Self(sha2::Sha512::new())
    }

    pub fn update(&mut self, data: &[u8]) {
        use sha2::Digest;
        self.0.update(data);
    }

    pub fn finalize(self) -> [u8; 64] {
        use sha2::Digest;
        self.0.finalize().into()
    }
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

/// Streaming FIPS 180-4 SHA-384 hasher.
#[derive(Clone)]
pub struct Sha384(sha2::Sha384);

impl Sha384 {
    pub fn new() -> Self {
        use sha2::Digest;
        Self(sha2::Sha384::new())
    }

    pub fn update(&mut self, data: &[u8]) {
        use sha2::Digest;
        self.0.update(data);
    }

    pub fn finalize(self) -> [u8; 48] {
        use sha2::Digest;
        self.0.finalize().into()
    }
}

impl Default for Sha384 {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Computes the FIPS 180-4 SHA-384 digest of `data`.
pub fn sha384(data: &[u8]) -> [u8; 48] {
    let mut h = Sha384::new();
    h.update(data);
    h.finalize()
}

/// Computes the FIPS 180-4 SHA-512 digest of `data`.
pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(data);
    h.finalize()
}

/// Computes the digest of `data` using the selected [`HashAlgorithm`].
pub fn digest_hash(alg: HashAlgorithm, data: &[u8]) -> Vec<u8> {
    match alg {
        HashAlgorithm::Sha256 => sha256(data).to_vec(),
        HashAlgorithm::Sha384 => sha384(data).to_vec(),
        HashAlgorithm::Sha512 => sha512(data).to_vec(),
    }
}

// ============================================================================
// RFC 2104 HMAC
// ============================================================================

/// Computes RFC 2104 HMAC using `alg`.
pub fn hmac(alg: HashAlgorithm, key: &[u8], data: &[u8]) -> Vec<u8> {
    let block_len = alg.block_len();
    let mut key_block = vec![0u8; block_len];

    if key.len() > block_len {
        let hashed = digest_hash(alg, key);
        key_block[..hashed.len()].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = vec![0x36u8; block_len];
    let mut opad = vec![0x5cu8; block_len];
    for i in 0..block_len {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let out = match alg {
        HashAlgorithm::Sha256 => {
            let mut inner = Sha256::new();
            inner.update(&ipad);
            inner.update(data);
            let inner_hash = inner.finalize();

            let mut outer = Sha256::new();
            outer.update(&opad);
            outer.update(&inner_hash);
            outer.finalize().to_vec()
        }
        HashAlgorithm::Sha384 => {
            let mut inner = Sha384::new();
            inner.update(&ipad);
            inner.update(data);
            let inner_hash = inner.finalize();

            let mut outer = Sha384::new();
            outer.update(&opad);
            outer.update(&inner_hash);
            outer.finalize().to_vec()
        }
        HashAlgorithm::Sha512 => {
            let mut inner = Sha512::new();
            inner.update(&ipad);
            inner.update(data);
            let inner_hash = inner.finalize();

            let mut outer = Sha512::new();
            outer.update(&opad);
            outer.update(&inner_hash);
            outer.finalize().to_vec()
        }
    };

    zeroize(&mut key_block);
    zeroize(&mut ipad);
    zeroize(&mut opad);
    out
}

/// Computes RFC 2104 HMAC-SHA-256.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let v = hmac(HashAlgorithm::Sha256, key, data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&v);
    out
}

/// Computes RFC 2104 HMAC-SHA-384.
pub fn hmac_sha384(key: &[u8], data: &[u8]) -> [u8; 48] {
    let v = hmac(HashAlgorithm::Sha384, key, data);
    let mut out = [0u8; 48];
    out.copy_from_slice(&v);
    out
}

/// Computes RFC 2104 HMAC-SHA-512.
pub fn hmac_sha512(key: &[u8], data: &[u8]) -> [u8; 64] {
    let v = hmac(HashAlgorithm::Sha512, key, data);
    let mut out = [0u8; 64];
    out.copy_from_slice(&v);
    out
}

/// Verifies an RFC 2104 HMAC tag in constant time using [`ct_eq`].
pub fn hmac_verify(alg: HashAlgorithm, key: &[u8], data: &[u8], mac: &[u8]) -> bool {
    let expected = hmac(alg, key, data);
    ct_eq(&expected, mac)
}

// ============================================================================
// RFC 5869 HKDF
// ============================================================================

/// RFC 5869 `HKDF-Extract(salt, IKM) -> PRK`.
pub fn hkdf_extract(alg: HashAlgorithm, salt: &[u8], ikm: &[u8]) -> Vec<u8> {
    if salt.is_empty() {
        let zero_salt = vec![0u8; alg.output_len()];
        hmac(alg, &zero_salt, ikm)
    } else {
        hmac(alg, salt, ikm)
    }
}

/// RFC 5869 `HKDF-Expand(PRK, info, L) -> OKM`.
pub fn hkdf_expand(
    alg: HashAlgorithm,
    prk: &[u8],
    info: &[u8],
    length: usize,
) -> Result<Vec<u8>, CryptoError> {
    let hash_len = alg.output_len();
    if prk.len() < hash_len {
        return Err(CryptoError::DataError);
    }
    let max_len = 255 * hash_len;
    if length > max_len {
        return Err(CryptoError::OperationError);
    }
    if length == 0 {
        return Ok(Vec::new());
    }

    let n = length.div_ceil(hash_len);
    let mut okm = Vec::with_capacity(n * hash_len);
    let mut prev: Vec<u8> = Vec::new();
    let mut input = Vec::with_capacity(hash_len + info.len() + 1);

    for i in 1..=n {
        input.clear();
        input.extend_from_slice(&prev);
        input.extend_from_slice(info);
        input.push(i as u8);
        prev = hmac(alg, prk, &input);
        okm.extend_from_slice(&prev);
    }

    zeroize(&mut prev);
    zeroize(&mut input);
    okm.truncate(length);
    Ok(okm)
}

/// W3C WebCrypto HKDF `deriveBits` (extract + expand, enforcing byte-aligned `bit_length`).
pub fn hkdf_derive_bits(
    alg: HashAlgorithm,
    ikm: &[u8],
    salt: &[u8],
    info: &[u8],
    bit_length: usize,
) -> Result<Vec<u8>, CryptoError> {
    if bit_length % 8 != 0 {
        return Err(CryptoError::OperationError);
    }
    let byte_len = bit_length / 8;
    let mut prk = hkdf_extract(alg, salt, ikm);
    let res = hkdf_expand(alg, &prk, info, byte_len);
    zeroize(&mut prk);
    res
}

// ============================================================================
// RFC 8018 PBKDF2
// ============================================================================

/// RFC 8018 PBKDF2-HMAC `deriveBits` with iteration count and bit-length validation.
pub fn pbkdf2_derive_bits(
    alg: HashAlgorithm,
    password: &[u8],
    salt: &[u8],
    iterations: u32,
    bit_length: usize,
) -> Result<Vec<u8>, CryptoError> {
    if iterations == 0 {
        return Err(CryptoError::OperationError);
    }
    if bit_length % 8 != 0 {
        return Err(CryptoError::OperationError);
    }
    let dk_len = bit_length / 8;
    if dk_len == 0 {
        return Ok(Vec::new());
    }

    let h_len = alg.output_len();
    let block_count = dk_len.div_ceil(h_len);
    if block_count > u32::MAX as usize {
        return Err(CryptoError::OperationError);
    }

    let mut dk = Vec::with_capacity(block_count * h_len);
    let mut salt_block = Vec::with_capacity(salt.len() + 4);

    for block_idx in 1..=(block_count as u32) {
        salt_block.clear();
        salt_block.extend_from_slice(salt);
        salt_block.extend_from_slice(&block_idx.to_be_bytes());

        let mut u = hmac(alg, password, &salt_block);
        let mut t = u.clone();

        for _ in 1..iterations {
            let next_u = hmac(alg, password, &u);
            zeroize(&mut u);
            u = next_u;
            for (ti, &ui) in t.iter_mut().zip(u.iter()) {
                *ti ^= ui;
            }
        }

        zeroize(&mut u);
        dk.extend_from_slice(&t);
        zeroize(&mut t);
    }

    zeroize(&mut salt_block);
    dk.truncate(dk_len);
    Ok(dk)
}

// ============================================================================
// FIPS 197 AES & NIST SP 800-38D AES-GCM (AES-128-GCM & AES-256-GCM)
// ============================================================================

enum AesCipher {
    Aes128(aes::Aes128),
    Aes256(aes::Aes256),
}

impl AesCipher {
    fn new(key: &[u8]) -> Result<Self, CryptoError> {
        use aes::cipher::KeyInit;
        match key.len() {
            16 => Ok(Self::Aes128(
                aes::Aes128::new_from_slice(key).map_err(|_| CryptoError::DataError)?,
            )),
            32 => Ok(Self::Aes256(
                aes::Aes256::new_from_slice(key).map_err(|_| CryptoError::DataError)?,
            )),
            _ => Err(CryptoError::DataError),
        }
    }

    #[inline]
    fn encrypt_block(&self, block: &mut [u8; 16]) {
        use aes::cipher::BlockEncrypt;
        let ga = aes::cipher::Block::<aes::Aes128>::from_mut_slice(block);
        match self {
            Self::Aes128(c) => c.encrypt_block(ga),
            Self::Aes256(c) => c.encrypt_block(ga),
        }
    }

    #[inline]
    fn encrypt_blocks(&self, blocks: &mut [aes::cipher::Block<aes::Aes128>]) {
        use aes::cipher::BlockEncrypt;
        match self {
            Self::Aes128(c) => c.encrypt_blocks(blocks),
            Self::Aes256(c) => c.encrypt_blocks(blocks),
        }
    }
}

fn ghash_bytes(h: &[u8; 16], aad: &[u8], data: &[u8]) -> [u8; 16] {
    use ghash::universal_hash::{KeyInit, UniversalHash};
    let mut gh = ghash::GHash::new(ghash::Key::from_slice(h));
    gh.update_padded(aad);
    gh.update_padded(data);
    let mut len_block = [0u8; 16];
    len_block[..8].copy_from_slice(&((aad.len() as u64).wrapping_mul(8)).to_be_bytes());
    len_block[8..16].copy_from_slice(&((data.len() as u64).wrapping_mul(8)).to_be_bytes());
    gh.update(&[ghash::Block::from(len_block)]);
    gh.finalize().into()
}

#[inline]
fn inc32(counter: &mut [u8; 16]) {
    let c = u32::from_be_bytes([counter[12], counter[13], counter[14], counter[15]]);
    counter[12..16].copy_from_slice(&c.wrapping_add(1).to_be_bytes());
}

fn compute_j0(h: &[u8; 16], iv: &[u8]) -> Result<[u8; 16], CryptoError> {
    if iv.is_empty() {
        return Err(CryptoError::OperationError);
    }
    if iv.len() == 12 {
        let mut j0 = [0u8; 16];
        j0[..12].copy_from_slice(iv);
        j0[15] = 1;
        Ok(j0)
    } else {
        Ok(ghash_bytes(h, &[], iv))
    }
}

fn gctr(aes: &AesCipher, icb: [u8; 16], input: &[u8], output: &mut [u8]) {
    const PAR_BLOCKS: usize = 8;
    let mut cb = icb;
    let mut ks = [aes::cipher::Block::<aes::Aes128>::default(); PAR_BLOCKS];
    let mut offset = 0;
    while offset < input.len() {
        let rem = input.len() - offset;
        let n_blocks = rem.div_ceil(16).min(PAR_BLOCKS);
        for slot in ks.iter_mut().take(n_blocks) {
            slot.copy_from_slice(&cb);
            inc32(&mut cb);
        }
        aes.encrypt_blocks(&mut ks[..n_blocks]);
        for (i, keystream) in ks.iter().take(n_blocks).enumerate() {
            let pos = offset + i * 16;
            let take = (input.len() - pos).min(16);
            for j in 0..take {
                output[pos + j] = input[pos + j] ^ keystream[j];
            }
        }
        offset += n_blocks * 16;
    }
    for slot in &mut ks {
        zeroize(slot.as_mut_slice());
    }
}

fn validate_gcm_tag_bits(tag_bits: usize) -> Result<usize, CryptoError> {
    match tag_bits {
        32 | 64 | 96 | 104 | 112 | 120 | 128 => Ok(tag_bits / 8),
        _ => Err(CryptoError::OperationError),
    }
}

fn validate_gcm_key_len(key_len: usize) -> Result<(), CryptoError> {
    if matches!(key_len, 16 | 32) {
        Ok(())
    } else {
        Err(CryptoError::DataError)
    }
}

/// Encrypts `plaintext` with NIST SP 800-38D AES-GCM (128-bit or 256-bit key).
///
/// Returns `ciphertext || tag` (with `tag_bits / 8` tag bytes appended, matching W3C WebCrypto).
pub fn aes_gcm_encrypt(
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    plaintext: &[u8],
    tag_bits: usize,
) -> Result<Vec<u8>, CryptoError> {
    let tag_len = validate_gcm_tag_bits(tag_bits)?;
    validate_gcm_key_len(key.len())?;
    if iv.is_empty() {
        return Err(CryptoError::OperationError);
    }

    if iv.len() == 12 && tag_bits == 128 {
        use aes_gcm::aead::{AeadInPlace, KeyInit};
        let mut out = Vec::with_capacity(plaintext.len() + 16);
        out.extend_from_slice(plaintext);
        let nonce = aes_gcm::Nonce::from_slice(iv);
        let tag = match key.len() {
            16 => aes_gcm::Aes128Gcm::new_from_slice(key)
                .map_err(|_| CryptoError::DataError)?
                .encrypt_in_place_detached(nonce, aad, &mut out)
                .map_err(|_| CryptoError::OperationError)?,
            32 => aes_gcm::Aes256Gcm::new_from_slice(key)
                .map_err(|_| CryptoError::DataError)?
                .encrypt_in_place_detached(nonce, aad, &mut out)
                .map_err(|_| CryptoError::OperationError)?,
            _ => return Err(CryptoError::DataError),
        };
        out.extend_from_slice(&tag);
        return Ok(out);
    }

    let aes = AesCipher::new(key)?;
    let mut h_bytes = [0u8; 16];
    aes.encrypt_block(&mut h_bytes);

    let j0 = compute_j0(&h_bytes, iv)?;
    let mut icb = j0;
    inc32(&mut icb);

    let mut out = vec![0u8; plaintext.len() + tag_len];
    gctr(&aes, icb, plaintext, &mut out[..plaintext.len()]);

    let s = ghash_bytes(&h_bytes, aad, &out[..plaintext.len()]);
    let mut full_tag = [0u8; 16];
    gctr(&aes, j0, &s, &mut full_tag);

    out[plaintext.len()..].copy_from_slice(&full_tag[..tag_len]);
    zeroize(&mut h_bytes);
    zeroize(&mut full_tag);
    Ok(out)
}

/// Decrypts `ciphertext_and_tag` (`ciphertext || tag`) with NIST SP 800-38D AES-GCM.
///
/// Verifies the authentication tag in constant time before releasing plaintext. On
/// authentication failure, zeroizes any working buffer and returns
/// `Err(CryptoError::OperationError)`.
pub fn aes_gcm_decrypt(
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    ciphertext_and_tag: &[u8],
    tag_bits: usize,
) -> Result<Vec<u8>, CryptoError> {
    let tag_len = validate_gcm_tag_bits(tag_bits)?;
    if ciphertext_and_tag.len() < tag_len {
        return Err(CryptoError::OperationError);
    }
    validate_gcm_key_len(key.len())?;
    if iv.is_empty() {
        return Err(CryptoError::OperationError);
    }

    let ct_len = ciphertext_and_tag.len() - tag_len;
    let ciphertext = &ciphertext_and_tag[..ct_len];
    let provided_tag = &ciphertext_and_tag[ct_len..];

    if iv.len() == 12 && tag_bits == 128 {
        use aes_gcm::aead::{AeadInPlace, KeyInit};
        let mut buf = ciphertext.to_vec();
        let nonce = aes_gcm::Nonce::from_slice(iv);
        let tag = aes_gcm::Tag::from_slice(provided_tag);
        let res = match key.len() {
            16 => aes_gcm::Aes128Gcm::new_from_slice(key)
                .map_err(|_| CryptoError::DataError)?
                .decrypt_in_place_detached(nonce, aad, &mut buf, tag),
            32 => aes_gcm::Aes256Gcm::new_from_slice(key)
                .map_err(|_| CryptoError::DataError)?
                .decrypt_in_place_detached(nonce, aad, &mut buf, tag),
            _ => return Err(CryptoError::DataError),
        };
        if res.is_err() {
            zeroize(&mut buf);
            return Err(CryptoError::OperationError);
        }
        return Ok(buf);
    }

    let aes = AesCipher::new(key)?;
    let mut h_bytes = [0u8; 16];
    aes.encrypt_block(&mut h_bytes);

    let j0 = compute_j0(&h_bytes, iv)?;
    let s = ghash_bytes(&h_bytes, aad, ciphertext);
    let mut full_tag = [0u8; 16];
    gctr(&aes, j0, &s, &mut full_tag);

    let tag_ok = ct_eq(&full_tag[..tag_len], provided_tag);
    zeroize(&mut h_bytes);
    zeroize(&mut full_tag);

    if !tag_ok {
        return Err(CryptoError::OperationError);
    }

    let mut icb = j0;
    inc32(&mut icb);
    let mut plaintext = vec![0u8; ct_len];
    gctr(&aes, icb, ciphertext, &mut plaintext);
    Ok(plaintext)
}

// ============================================================================
// CSPRNG: RFC 8439 ChaCha20Rng + getRandomValues + randomUUID
// ============================================================================

/// W3C WebCrypto `crypto.getRandomValues` maximum byte quota (65,536 bytes).
pub const MAX_RANDOM_BYTES: usize = 65_536;

/// Deterministic ChaCha20-based CSPRNG for `#![no_std]` WebCrypto environments.
pub struct ChaCha20Rng {
    key: [u32; 8],
    nonce: [u32; 3],
    counter: u32,
    block_buf: [u8; 64],
    buf_pos: usize,
}

impl Drop for ChaCha20Rng {
    fn drop(&mut self) {
        zeroize(&mut self.block_buf);
        for w in &mut self.key {
            *w = black_box(0);
        }
        for w in &mut self.nonce {
            *w = black_box(0);
        }
    }
}

impl ChaCha20Rng {
    /// Creates a new `ChaCha20Rng` from a 256-bit seed.
    pub fn from_seed(seed: [u8; 32]) -> Self {
        Self::from_seed_with_nonce(seed, [0u8; 12])
    }

    /// Creates a new `ChaCha20Rng` from a 256-bit seed and 96-bit nonce.
    pub fn from_seed_with_nonce(seed: [u8; 32], nonce: [u8; 12]) -> Self {
        let mut key = [0u32; 8];
        for i in 0..8 {
            let o = i * 4;
            key[i] = u32::from_le_bytes([seed[o], seed[o + 1], seed[o + 2], seed[o + 3]]);
        }
        let mut n = [0u32; 3];
        for i in 0..3 {
            let o = i * 4;
            n[i] = u32::from_le_bytes([nonce[o], nonce[o + 1], nonce[o + 2], nonce[o + 3]]);
        }
        Self {
            key,
            nonce: n,
            counter: 0,
            block_buf: [0u8; 64],
            buf_pos: 64,
        }
    }

    #[inline]
    fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        s[a] = s[a].wrapping_add(s[b]);
        s[d] ^= s[a];
        s[d] = s[d].rotate_left(16);

        s[c] = s[c].wrapping_add(s[d]);
        s[b] ^= s[c];
        s[b] = s[b].rotate_left(12);

        s[a] = s[a].wrapping_add(s[b]);
        s[d] ^= s[a];
        s[d] = s[d].rotate_left(8);

        s[c] = s[c].wrapping_add(s[d]);
        s[b] ^= s[c];
        s[b] = s[b].rotate_left(7);
    }

    fn refill(&mut self) {
        const CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];
        let initial: [u32; 16] = [
            CONSTANTS[0], CONSTANTS[1], CONSTANTS[2], CONSTANTS[3],
            self.key[0],  self.key[1],  self.key[2],  self.key[3],
            self.key[4],  self.key[5],  self.key[6],  self.key[7],
            self.counter, self.nonce[0], self.nonce[1], self.nonce[2],
        ];
        let mut state = initial;

        for _ in 0..10 {
            // Column rounds
            Self::quarter_round(&mut state, 0, 4, 8, 12);
            Self::quarter_round(&mut state, 1, 5, 9, 13);
            Self::quarter_round(&mut state, 2, 6, 10, 14);
            Self::quarter_round(&mut state, 3, 7, 11, 15);
            // Diagonal rounds
            Self::quarter_round(&mut state, 0, 5, 10, 15);
            Self::quarter_round(&mut state, 1, 6, 11, 12);
            Self::quarter_round(&mut state, 2, 7, 8, 13);
            Self::quarter_round(&mut state, 3, 4, 9, 14);
        }

        for i in 0..16 {
            let w = state[i].wrapping_add(initial[i]);
            self.block_buf[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        self.counter = self.counter.wrapping_add(1);
        if self.counter == 0 {
            self.nonce[0] = self.nonce[0].wrapping_add(1);
        }
        self.buf_pos = 0;
    }

    /// Fills `dest` with cryptographically strong pseudorandom bytes (internal unbounded fill).
    pub fn fill_bytes(&mut self, mut dest: &mut [u8]) {
        while !dest.is_empty() {
            if self.buf_pos >= 64 {
                self.refill();
            }
            let avail = 64 - self.buf_pos;
            let take = avail.min(dest.len());
            dest[..take].copy_from_slice(&self.block_buf[self.buf_pos..self.buf_pos + take]);
            self.buf_pos += take;
            dest = &mut dest[take..];
        }
    }

    /// W3C WebCrypto `crypto.getRandomValues`: enforces the 65,536-byte `QuotaExceededError` limit.
    pub fn get_random_values(&mut self, dest: &mut [u8]) -> Result<(), CryptoError> {
        if dest.len() > MAX_RANDOM_BYTES {
            return Err(CryptoError::QuotaExceededError);
        }
        self.fill_bytes(dest);
        Ok(())
    }

    /// W3C WebCrypto `crypto.randomUUID`: generates an RFC 4122 version 4 UUID string.
    pub fn random_uuid(&mut self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut bytes = [0u8; 16];
        self.fill_bytes(&mut bytes);
        bytes[6] = (bytes[6] & 0x0f) | 0x40; // Version 4
        bytes[8] = (bytes[8] & 0x3f) | 0x80; // RFC 4122 variant 1

        let mut out = String::with_capacity(36);
        for (i, &b) in bytes.iter().enumerate() {
            if matches!(i, 4 | 6 | 8 | 10) {
                out.push('-');
            }
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

// ============================================================================
// Base64URL (RFC 4648 Section 5, unpadded) for JWK
// ============================================================================

const B64URL_ALPHA: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// Encodes `data` into unpadded Base64URL (RFC 4648 Section 5).
pub fn base64url_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    let mut chunks = data.chunks_exact(3);
    for c in &mut chunks {
        let n = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        out.push(B64URL_ALPHA[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHA[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHA[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHA[(n & 0x3f) as usize] as char);
    }
    match chunks.remainder() {
        [a] => {
            let n = (*a as u32) << 16;
            out.push(B64URL_ALPHA[((n >> 18) & 0x3f) as usize] as char);
            out.push(B64URL_ALPHA[((n >> 12) & 0x3f) as usize] as char);
        }
        [a, b] => {
            let n = ((*a as u32) << 16) | ((*b as u32) << 8);
            out.push(B64URL_ALPHA[((n >> 18) & 0x3f) as usize] as char);
            out.push(B64URL_ALPHA[((n >> 12) & 0x3f) as usize] as char);
            out.push(B64URL_ALPHA[((n >> 6) & 0x3f) as usize] as char);
        }
        _ => {}
    }
    out
}

fn b64url_val(b: u8) -> Result<u8, CryptoError> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'-' => Ok(62),
        b'_' => Ok(63),
        _ => Err(CryptoError::DataError),
    }
}

/// Decodes an unpadded (or optionally `=`-padded) Base64URL string.
pub fn base64url_decode(input: &str) -> Result<Vec<u8>, CryptoError> {
    let trimmed = input.trim_end_matches('=');
    let bytes = trimmed.as_bytes();
    if bytes.len() % 4 == 1 {
        return Err(CryptoError::DataError);
    }

    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut chunks = bytes.chunks_exact(4);
    for c in &mut chunks {
        let v0 = b64url_val(c[0])? as u32;
        let v1 = b64url_val(c[1])? as u32;
        let v2 = b64url_val(c[2])? as u32;
        let v3 = b64url_val(c[3])? as u32;
        let n = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
        out.push((n & 0xff) as u8);
    }

    match chunks.remainder() {
        [] => {}
        [a, b] => {
            let v0 = b64url_val(*a)? as u32;
            let v1 = b64url_val(*b)? as u32;
            let n = (v0 << 18) | (v1 << 12);
            out.push(((n >> 16) & 0xff) as u8);
        }
        [a, b, c] => {
            let v0 = b64url_val(*a)? as u32;
            let v1 = b64url_val(*b)? as u32;
            let v2 = b64url_val(*c)? as u32;
            let n = (v0 << 18) | (v1 << 12) | (v2 << 6);
            out.push(((n >> 16) & 0xff) as u8);
            out.push(((n >> 8) & 0xff) as u8);
        }
        _ => return Err(CryptoError::DataError),
    }

    Ok(out)
}

// ============================================================================
// CryptoKey, KeyUsage, JwkKey, SubtleCrypto
// ============================================================================

/// Bitflags representing W3C WebCrypto `KeyUsage` permissions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyUsage(u8);

impl KeyUsage {
    pub const EMPTY: Self = Self(0);
    pub const ENCRYPT: Self = Self(1 << 0);
    pub const DECRYPT: Self = Self(1 << 1);
    pub const SIGN: Self = Self(1 << 2);
    pub const VERIFY: Self = Self(1 << 3);
    pub const DERIVE_KEY: Self = Self(1 << 4);
    pub const DERIVE_BITS: Self = Self(1 << 5);
    pub const WRAP_KEY: Self = Self(1 << 6);
    pub const UNWRAP_KEY: Self = Self(1 << 7);

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if `self` has no bits outside `allowed`.
    pub const fn is_subset_of(self, allowed: Self) -> bool {
        (self.0 & !allowed.0) == 0
    }

    /// Serializes active usage flags to JWK `key_ops` strings.
    pub fn to_jwk_ops(self) -> Vec<String> {
        let mut ops = Vec::new();
        if self.contains(Self::ENCRYPT) {
            ops.push("encrypt".to_string());
        }
        if self.contains(Self::DECRYPT) {
            ops.push("decrypt".to_string());
        }
        if self.contains(Self::SIGN) {
            ops.push("sign".to_string());
        }
        if self.contains(Self::VERIFY) {
            ops.push("verify".to_string());
        }
        if self.contains(Self::DERIVE_KEY) {
            ops.push("deriveKey".to_string());
        }
        if self.contains(Self::DERIVE_BITS) {
            ops.push("deriveBits".to_string());
        }
        if self.contains(Self::WRAP_KEY) {
            ops.push("wrapKey".to_string());
        }
        if self.contains(Self::UNWRAP_KEY) {
            ops.push("unwrapKey".to_string());
        }
        ops
    }

    /// Parses JWK `key_ops` strings into `KeyUsage` bitflags.
    pub fn from_jwk_ops(ops: &[String]) -> Result<Self, CryptoError> {
        let mut u = Self::EMPTY;
        for op in ops {
            let bit = match op.as_str() {
                "encrypt" => Self::ENCRYPT,
                "decrypt" => Self::DECRYPT,
                "sign" => Self::SIGN,
                "verify" => Self::VERIFY,
                "deriveKey" => Self::DERIVE_KEY,
                "deriveBits" => Self::DERIVE_BITS,
                "wrapKey" => Self::WRAP_KEY,
                "unwrapKey" => Self::UNWRAP_KEY,
                _ => return Err(CryptoError::DataError),
            };
            u = u.union(bit);
        }
        Ok(u)
    }
}

impl BitOr for KeyUsage {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// W3C WebCrypto `KeyType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyType {
    Secret,
}

/// Algorithm metadata stored on a [`CryptoKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyAlgorithm {
    AesGcm { length: usize },
    Hmac { hash: HashAlgorithm, length: usize },
    Hkdf,
    Pbkdf2,
}

impl KeyAlgorithm {
    fn jwk_alg(self) -> Option<&'static str> {
        match self {
            KeyAlgorithm::AesGcm { length: 128 } => Some("A128GCM"),
            KeyAlgorithm::AesGcm { length: 256 } => Some("A256GCM"),
            KeyAlgorithm::Hmac { hash, .. } => Some(hash.jwk_hmac_alg()),
            _ => None,
        }
    }
}

/// W3C WebCrypto `CryptoKey` handle.
///
/// Key material is private and automatically zeroized when dropped.
#[derive(Clone, Debug)]
pub struct CryptoKey {
    key_type: KeyType,
    extractable: bool,
    algorithm: KeyAlgorithm,
    usages: KeyUsage,
    material: Vec<u8>,
}

impl Drop for CryptoKey {
    fn drop(&mut self) {
        zeroize(&mut self.material);
    }
}

impl CryptoKey {
    pub fn key_type(&self) -> KeyType {
        self.key_type
    }

    pub fn extractable(&self) -> bool {
        self.extractable
    }

    pub fn algorithm(&self) -> KeyAlgorithm {
        self.algorithm
    }

    pub fn usages(&self) -> KeyUsage {
        self.usages
    }

    pub fn key_byte_len(&self) -> usize {
        self.material.len()
    }
}

/// W3C WebCrypto `KeyFormat` for `export_key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyFormat {
    Raw,
    Jwk,
}

/// JSON Web Key (RFC 7517) representation for symmetric `"oct"` keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JwkKey {
    pub kty: String,
    pub k: String,
    pub alg: Option<String>,
    pub ext: Option<bool>,
    pub key_ops: Option<Vec<String>>,
}

/// Key payload used by `import_key` and returned by `export_key`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyData {
    Raw(Vec<u8>),
    Jwk(JwkKey),
}

/// Algorithm selector for `SubtleCrypto::import_key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportKeyAlgorithm {
    AesGcm,
    Hmac { hash: HashAlgorithm },
    Hkdf,
    Pbkdf2,
}

/// Algorithm selector for `SubtleCrypto::generate_key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerateKeyAlgorithm {
    /// AES-GCM key with `length` in bits (128 or 256).
    AesGcm { length: usize },
    /// HMAC key with optional `length` in bits (defaults to `hash.block_len() * 8`).
    Hmac {
        hash: HashAlgorithm,
        length: Option<usize>,
    },
}

/// Parameters for `SubtleCrypto::encrypt` / `decrypt` with AES-GCM.
#[derive(Clone, Copy, Debug)]
pub struct AesGcmParams<'a> {
    pub iv: &'a [u8],
    pub additional_data: &'a [u8],
    /// Tag length in bits (defaults to 128 when `None`).
    pub tag_length: Option<usize>,
}

/// Parameters for `SubtleCrypto::derive_bits` with HKDF.
#[derive(Clone, Copy, Debug)]
pub struct HkdfParams<'a> {
    pub hash: HashAlgorithm,
    pub salt: &'a [u8],
    pub info: &'a [u8],
}

/// Parameters for `SubtleCrypto::derive_bits` with PBKDF2.
#[derive(Clone, Copy, Debug)]
pub struct Pbkdf2Params<'a> {
    pub hash: HashAlgorithm,
    pub salt: &'a [u8],
    pub iterations: u32,
}

/// Algorithm selector for `SubtleCrypto::derive_bits`.
#[derive(Clone, Copy, Debug)]
pub enum DeriveBitsAlgorithm<'a> {
    Hkdf(HkdfParams<'a>),
    Pbkdf2(Pbkdf2Params<'a>),
}

/// W3C WebCrypto `SubtleCrypto` engine with integrated [`ChaCha20Rng`].
pub struct SubtleCrypto {
    rng: ChaCha20Rng,
}

impl SubtleCrypto {
    /// Creates a new `SubtleCrypto` instance seeded with 256 bits of entropy.
    pub fn new(seed: [u8; 32]) -> Self {
        Self {
            rng: ChaCha20Rng::from_seed(seed),
        }
    }

    /// Creates a new `SubtleCrypto` instance from an existing [`ChaCha20Rng`].
    pub fn from_rng(rng: ChaCha20Rng) -> Self {
        Self { rng }
    }

    /// `crypto.getRandomValues` (enforces the 65,536-byte `QuotaExceededError` limit).
    pub fn get_random_values(&mut self, dest: &mut [u8]) -> Result<(), CryptoError> {
        self.rng.get_random_values(dest)
    }

    /// `crypto.randomUUID` (RFC 4122 v4).
    pub fn random_uuid(&mut self) -> String {
        self.rng.random_uuid()
    }

    /// `crypto.subtle.digest(algorithm, data)`.
    pub fn digest(&self, algorithm: HashAlgorithm, data: &[u8]) -> Vec<u8> {
        digest_hash(algorithm, data)
    }

    /// `crypto.subtle.generateKey(algorithm, extractable, keyUsages)`.
    pub fn generate_key(
        &mut self,
        algorithm: GenerateKeyAlgorithm,
        extractable: bool,
        usages: KeyUsage,
    ) -> Result<CryptoKey, CryptoError> {
        if usages.is_empty() {
            return Err(CryptoError::DataError);
        }
        match algorithm {
            GenerateKeyAlgorithm::AesGcm { length } => {
                let allowed = KeyUsage::ENCRYPT
                    | KeyUsage::DECRYPT
                    | KeyUsage::WRAP_KEY
                    | KeyUsage::UNWRAP_KEY;
                if !usages.is_subset_of(allowed) {
                    return Err(CryptoError::DataError);
                }
                if !matches!(length, 128 | 256) {
                    return Err(CryptoError::NotSupportedError);
                }
                let mut material = vec![0u8; length / 8];
                self.rng.fill_bytes(&mut material);
                Ok(CryptoKey {
                    key_type: KeyType::Secret,
                    extractable,
                    algorithm: KeyAlgorithm::AesGcm { length },
                    usages,
                    material,
                })
            }
            GenerateKeyAlgorithm::Hmac { hash, length } => {
                let allowed = KeyUsage::SIGN | KeyUsage::VERIFY;
                if !usages.is_subset_of(allowed) {
                    return Err(CryptoError::DataError);
                }
                let bit_len = length.unwrap_or(hash.block_len() * 8);
                if bit_len == 0 || bit_len % 8 != 0 {
                    return Err(CryptoError::DataError);
                }
                let mut material = vec![0u8; bit_len / 8];
                self.rng.fill_bytes(&mut material);
                Ok(CryptoKey {
                    key_type: KeyType::Secret,
                    extractable,
                    algorithm: KeyAlgorithm::Hmac {
                        hash,
                        length: bit_len,
                    },
                    usages,
                    material,
                })
            }
        }
    }

    /// `crypto.subtle.importKey(format, keyData, algorithm, extractable, keyUsages)`.
    pub fn import_key(
        &self,
        data: KeyData,
        algorithm: ImportKeyAlgorithm,
        extractable: bool,
        usages: KeyUsage,
    ) -> Result<CryptoKey, CryptoError> {
        if usages.is_empty() {
            return Err(CryptoError::DataError);
        }

        let (material, jwk_alg, jwk_ext, jwk_ops) = match data {
            KeyData::Raw(bytes) => (bytes, None, None, None),
            KeyData::Jwk(jwk) => {
                if matches!(algorithm, ImportKeyAlgorithm::Hkdf | ImportKeyAlgorithm::Pbkdf2) {
                    return Err(CryptoError::NotSupportedError);
                }
                if jwk.kty != "oct" {
                    return Err(CryptoError::DataError);
                }
                let bytes = base64url_decode(&jwk.k)?;
                let ops = match &jwk.key_ops {
                    Some(list) => Some(KeyUsage::from_jwk_ops(list)?),
                    None => None,
                };
                (bytes, jwk.alg, jwk.ext, ops)
            }
        };

        if let Some(false) = jwk_ext {
            if extractable {
                return Err(CryptoError::DataError);
            }
        }
        if let Some(ops) = jwk_ops {
            if !usages.is_subset_of(ops) {
                return Err(CryptoError::DataError);
            }
        }

        match algorithm {
            ImportKeyAlgorithm::AesGcm => {
                let allowed = KeyUsage::ENCRYPT
                    | KeyUsage::DECRYPT
                    | KeyUsage::WRAP_KEY
                    | KeyUsage::UNWRAP_KEY;
                if !usages.is_subset_of(allowed) {
                    return Err(CryptoError::DataError);
                }
                let bit_len = match material.len() {
                    16 => 128,
                    32 => 256,
                    _ => return Err(CryptoError::DataError),
                };
                if let Some(ref alg_str) = jwk_alg {
                    let expected = if bit_len == 128 { "A128GCM" } else { "A256GCM" };
                    if alg_str != expected {
                        return Err(CryptoError::DataError);
                    }
                }
                Ok(CryptoKey {
                    key_type: KeyType::Secret,
                    extractable,
                    algorithm: KeyAlgorithm::AesGcm { length: bit_len },
                    usages,
                    material,
                })
            }
            ImportKeyAlgorithm::Hmac { hash } => {
                let allowed = KeyUsage::SIGN | KeyUsage::VERIFY;
                if !usages.is_subset_of(allowed) {
                    return Err(CryptoError::DataError);
                }
                if material.is_empty() {
                    return Err(CryptoError::DataError);
                }
                if let Some(ref alg_str) = jwk_alg {
                    if alg_str != hash.jwk_hmac_alg() {
                        return Err(CryptoError::DataError);
                    }
                }
                let bit_len = material.len() * 8;
                Ok(CryptoKey {
                    key_type: KeyType::Secret,
                    extractable,
                    algorithm: KeyAlgorithm::Hmac {
                        hash,
                        length: bit_len,
                    },
                    usages,
                    material,
                })
            }
            ImportKeyAlgorithm::Hkdf => {
                if extractable {
                    return Err(CryptoError::InvalidAccessError);
                }
                let allowed = KeyUsage::DERIVE_KEY | KeyUsage::DERIVE_BITS;
                if !usages.is_subset_of(allowed) {
                    return Err(CryptoError::DataError);
                }
                Ok(CryptoKey {
                    key_type: KeyType::Secret,
                    extractable: false,
                    algorithm: KeyAlgorithm::Hkdf,
                    usages,
                    material,
                })
            }
            ImportKeyAlgorithm::Pbkdf2 => {
                if extractable {
                    return Err(CryptoError::InvalidAccessError);
                }
                let allowed = KeyUsage::DERIVE_KEY | KeyUsage::DERIVE_BITS;
                if !usages.is_subset_of(allowed) {
                    return Err(CryptoError::DataError);
                }
                Ok(CryptoKey {
                    key_type: KeyType::Secret,
                    extractable: false,
                    algorithm: KeyAlgorithm::Pbkdf2,
                    usages,
                    material,
                })
            }
        }
    }

    /// `crypto.subtle.exportKey(format, key)`.
    ///
    /// Refuses with [`CryptoError::InvalidAccessError`] when `key.extractable() == false`.
    pub fn export_key(&self, format: KeyFormat, key: &CryptoKey) -> Result<KeyData, CryptoError> {
        if !key.extractable {
            return Err(CryptoError::InvalidAccessError);
        }
        match format {
            KeyFormat::Raw => Ok(KeyData::Raw(key.material.clone())),
            KeyFormat::Jwk => {
                let alg = key.algorithm.jwk_alg().map(str::to_string);
                Ok(KeyData::Jwk(JwkKey {
                    kty: "oct".to_string(),
                    k: base64url_encode(&key.material),
                    alg,
                    ext: Some(key.extractable),
                    key_ops: Some(key.usages.to_jwk_ops()),
                }))
            }
        }
    }

    /// `crypto.subtle.sign("HMAC", key, data)`.
    pub fn sign(&self, key: &CryptoKey, data: &[u8]) -> Result<Vec<u8>, CryptoError> {
        if !key.usages.contains(KeyUsage::SIGN) {
            return Err(CryptoError::InvalidAccessError);
        }
        match key.algorithm {
            KeyAlgorithm::Hmac { hash, .. } => Ok(hmac(hash, &key.material, data)),
            _ => Err(CryptoError::InvalidAccessError),
        }
    }

    /// `crypto.subtle.verify("HMAC", key, signature, data)`.
    pub fn verify(
        &self,
        key: &CryptoKey,
        signature: &[u8],
        data: &[u8],
    ) -> Result<bool, CryptoError> {
        if !key.usages.contains(KeyUsage::VERIFY) {
            return Err(CryptoError::InvalidAccessError);
        }
        match key.algorithm {
            KeyAlgorithm::Hmac { hash, .. } => Ok(hmac_verify(hash, &key.material, data, signature)),
            _ => Err(CryptoError::InvalidAccessError),
        }
    }

    /// `crypto.subtle.encrypt(AesGcmParams, key, plaintext)`.
    pub fn encrypt(
        &self,
        params: &AesGcmParams<'_>,
        key: &CryptoKey,
        plaintext: &[u8],
    ) -> Result<Vec<u8>, CryptoError> {
        if !key.usages.contains(KeyUsage::ENCRYPT) {
            return Err(CryptoError::InvalidAccessError);
        }
        match key.algorithm {
            KeyAlgorithm::AesGcm { .. } => {
                let tag_bits = params.tag_length.unwrap_or(128);
                aes_gcm_encrypt(
                    &key.material,
                    params.iv,
                    params.additional_data,
                    plaintext,
                    tag_bits,
                )
            }
            _ => Err(CryptoError::InvalidAccessError),
        }
    }

    /// `crypto.subtle.decrypt(AesGcmParams, key, ciphertext_and_tag)`.
    pub fn decrypt(
        &self,
        params: &AesGcmParams<'_>,
        key: &CryptoKey,
        ciphertext_and_tag: &[u8],
    ) -> Result<Vec<u8>, CryptoError> {
        if !key.usages.contains(KeyUsage::DECRYPT) {
            return Err(CryptoError::InvalidAccessError);
        }
        match key.algorithm {
            KeyAlgorithm::AesGcm { .. } => {
                let tag_bits = params.tag_length.unwrap_or(128);
                aes_gcm_decrypt(
                    &key.material,
                    params.iv,
                    params.additional_data,
                    ciphertext_and_tag,
                    tag_bits,
                )
            }
            _ => Err(CryptoError::InvalidAccessError),
        }
    }

    /// `crypto.subtle.deriveBits(algorithm, baseKey, length)`.
    pub fn derive_bits(
        &self,
        algorithm: &DeriveBitsAlgorithm<'_>,
        base_key: &CryptoKey,
        bit_length: usize,
    ) -> Result<Vec<u8>, CryptoError> {
        if !base_key.usages.contains(KeyUsage::DERIVE_BITS) {
            return Err(CryptoError::InvalidAccessError);
        }
        match (algorithm, base_key.algorithm) {
            (DeriveBitsAlgorithm::Hkdf(p), KeyAlgorithm::Hkdf) => {
                hkdf_derive_bits(p.hash, &base_key.material, p.salt, p.info, bit_length)
            }
            (DeriveBitsAlgorithm::Pbkdf2(p), KeyAlgorithm::Pbkdf2) => pbkdf2_derive_bits(
                p.hash,
                &base_key.material,
                p.salt,
                p.iterations,
                bit_length,
            ),
            _ => Err(CryptoError::InvalidAccessError),
        }
    }
}

// ============================================================================
// Unit Tests (NIST / RFC Official Test Vectors & Security Invariants)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_decode(s: &str) -> Vec<u8> {
        assert_eq!(s.len() % 2, 0);
        let bytes = s.as_bytes();
        let mut out = Vec::with_capacity(s.len() / 2);
        for i in (0..bytes.len()).step_by(2) {
            let hi = hex_nibble(bytes[i]);
            let lo = hex_nibble(bytes[i + 1]);
            out.push((hi << 4) | lo);
        }
        out
    }

    fn hex_nibble(b: u8) -> u8 {
        match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => panic!("invalid hex char"),
        }
    }

    fn hex_encode(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        // Streaming update equivalence
        let mut h = Sha256::new();
        h.update(b"abcdbcdecdefdefgefghfghighijhijk");
        h.update(b"ijkljklmklmnlmnomnopnopq");
        assert_eq!(
            hex_encode(&h.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_sha384_and_sha512_nist_vectors() {
        assert_eq!(
            hex_encode(&sha384(b"abc")),
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
        );
        assert_eq!(
            hex_encode(&sha512(b"abc")),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        assert_eq!(
            hex_encode(&sha512(
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
            )),
            "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909"
        );
    }

    #[test]
    fn test_hmac_sha256_rfc4231_vectors_and_verify() {
        // RFC 4231 Test Case 1
        let key1 = [0x0bu8; 20];
        let data1 = b"Hi There";
        let mac1 = hmac_sha256(&key1, data1);
        assert_eq!(
            hex_encode(&mac1),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        assert!(hmac_verify(HashAlgorithm::Sha256, &key1, data1, &mac1));

        let mut bad_mac = mac1;
        bad_mac[31] ^= 0x01;
        assert!(!hmac_verify(HashAlgorithm::Sha256, &key1, data1, &bad_mac));

        // RFC 4231 Test Case 2
        let mac2 = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            hex_encode(&mac2),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        // RFC 4231 Test Case 6 (key longer than block size = 131 bytes)
        let key6 = [0xaau8; 131];
        let data6 = b"Test Using Larger Than Block-Size Key - Hash Key First";
        let mac6 = hmac_sha256(&key6, data6);
        assert_eq!(
            hex_encode(&mac6),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn test_hkdf_sha256_rfc5869_case1() {
        let ikm = [0x0bu8; 22];
        let salt = hex_decode("000102030405060708090a0b0c");
        let info = hex_decode("f0f1f2f3f4f5f6f7f8f9");

        let prk = hkdf_extract(HashAlgorithm::Sha256, &salt, &ikm);
        assert_eq!(
            hex_encode(&prk),
            "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5"
        );

        let okm = hkdf_expand(HashAlgorithm::Sha256, &prk, &info, 42).unwrap();
        assert_eq!(
            hex_encode(&okm),
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
        );

        // Exceeding 255 * HashLen must fail with OperationError
        assert_eq!(
            hkdf_expand(HashAlgorithm::Sha256, &prk, &info, 255 * 32 + 1),
            Err(CryptoError::OperationError)
        );
    }

    #[test]
    fn test_pbkdf2_hmac_sha256_rfc6070_vectors() {
        let dk1 = pbkdf2_derive_bits(HashAlgorithm::Sha256, b"password", b"salt", 1, 256).unwrap();
        assert_eq!(
            hex_encode(&dk1),
            "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b"
        );

        let dk2 = pbkdf2_derive_bits(HashAlgorithm::Sha256, b"password", b"salt", 2, 256).unwrap();
        assert_eq!(
            hex_encode(&dk2),
            "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43"
        );

        let dk4096 =
            pbkdf2_derive_bits(HashAlgorithm::Sha256, b"password", b"salt", 4096, 256).unwrap();
        assert_eq!(
            hex_encode(&dk4096),
            "c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a"
        );

        // Zero iterations rejected
        assert_eq!(
            pbkdf2_derive_bits(HashAlgorithm::Sha256, b"password", b"salt", 0, 256),
            Err(CryptoError::OperationError)
        );
    }

    #[test]
    fn test_aes_128_gcm_nist_sp800_38d_vectors() {
        // Test Case 1: empty PT, empty AAD, 12-byte zero IV, 16-byte zero key
        let key0 = [0u8; 16];
        let iv0 = [0u8; 12];
        let out1 = aes_gcm_encrypt(&key0, &iv0, &[], &[], 128).unwrap();
        assert_eq!(hex_encode(&out1), "58e2fccefa7e3061367f1d57a4e7455a");
        assert_eq!(aes_gcm_decrypt(&key0, &iv0, &[], &out1, 128).unwrap(), b"");

        // Test Case 2: 16-byte zero PT, empty AAD
        let out2 = aes_gcm_encrypt(&key0, &iv0, &[], &[0u8; 16], 128).unwrap();
        assert_eq!(
            hex_encode(&out2),
            "0388dace60b6a392f328c2b971b2fe78ab6e47d42cec13bdf53a67b21257bddf"
        );
        assert_eq!(
            aes_gcm_decrypt(&key0, &iv0, &[], &out2, 128).unwrap(),
            [0u8; 16]
        );

        // Test Case 4: 60-byte PT, 20-byte AAD, 12-byte IV
        let key = hex_decode("feffe9928665731c6d6a8f9467308308");
        let iv = hex_decode("cafebabefacedbaddecaf888");
        let pt = hex_decode(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
             1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
        );
        let aad = hex_decode("feedfacedeadbeeffeedfacedeadbeefabaddad2");
        let expected_ct = hex_decode(
            "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e\
             21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091",
        );
        let expected_tag = hex_decode("5bc94fbc3221a5db94fae95ae7121a47");

        let out4 = aes_gcm_encrypt(&key, &iv, &aad, &pt, 128).unwrap();
        assert_eq!(&out4[..pt.len()], expected_ct.as_slice());
        assert_eq!(&out4[pt.len()..], expected_tag.as_slice());
        assert_eq!(aes_gcm_decrypt(&key, &iv, &aad, &out4, 128).unwrap(), pt);

        // Test Case 5: non-96-bit IV (8 bytes) -> GHASH J0 path
        let iv8 = hex_decode("cafebabefacedbad");
        let expected_ct5 = hex_decode(
            "61353b4c2806934a777ff51fa22a4755699b2a714fcdc6f83766e5f97b6c7423\
             73806900e49f24b22b097544d4896b424989b5e1ebac0f07c23f4598",
        );
        let expected_tag5 = hex_decode("3612d2e79e3b0785561be14aaca2fccb");
        let out5 = aes_gcm_encrypt(&key, &iv8, &aad, &pt, 128).unwrap();
        assert_eq!(&out5[..pt.len()], expected_ct5.as_slice());
        assert_eq!(&out5[pt.len()..], expected_tag5.as_slice());
        assert_eq!(aes_gcm_decrypt(&key, &iv8, &aad, &out5, 128).unwrap(), pt);
    }

    #[test]
    fn test_aes_256_gcm_nist_vector_and_tamper_rejection() {
        // NIST SP 800-38D Test Case 16 (AES-256-GCM)
        let key = hex_decode(
            "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308",
        );
        let iv = hex_decode("cafebabefacedbaddecaf888");
        let pt = hex_decode(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
             1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
        );
        let aad = hex_decode("feedfacedeadbeeffeedfacedeadbeefabaddad2");
        let expected_ct = hex_decode(
            "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa\
             8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662",
        );
        let expected_tag = hex_decode("76fc6ece0f4e1768cddf8853bb2d551b");

        let ct_and_tag = aes_gcm_encrypt(&key, &iv, &aad, &pt, 128).unwrap();
        assert_eq!(&ct_and_tag[..pt.len()], expected_ct.as_slice());
        assert_eq!(&ct_and_tag[pt.len()..], expected_tag.as_slice());
        assert_eq!(
            aes_gcm_decrypt(&key, &iv, &aad, &ct_and_tag, 128).unwrap(),
            pt
        );

        // Tampered ciphertext -> OperationError
        let mut bad_ct = ct_and_tag.clone();
        bad_ct[0] ^= 0x80;
        assert_eq!(
            aes_gcm_decrypt(&key, &iv, &aad, &bad_ct, 128),
            Err(CryptoError::OperationError)
        );

        // Tampered AAD -> OperationError
        let mut bad_aad = aad.clone();
        bad_aad[5] ^= 0x01;
        assert_eq!(
            aes_gcm_decrypt(&key, &iv, &bad_aad, &ct_and_tag, 128),
            Err(CryptoError::OperationError)
        );

        // Tampered authentication tag -> OperationError
        let mut bad_tag = ct_and_tag.clone();
        let last = bad_tag.len() - 1;
        bad_tag[last] ^= 0x01;
        assert_eq!(
            aes_gcm_decrypt(&key, &iv, &aad, &bad_tag, 128),
            Err(CryptoError::OperationError)
        );
    }

    #[test]
    fn test_non_extractable_key_refusal() {
        let mut subtle = SubtleCrypto::new([0x42u8; 32]);
        let key = subtle
            .generate_key(
                GenerateKeyAlgorithm::AesGcm { length: 256 },
                false,
                KeyUsage::ENCRYPT | KeyUsage::DECRYPT,
            )
            .unwrap();
        assert!(!key.extractable());
        assert_eq!(
            subtle.export_key(KeyFormat::Raw, &key),
            Err(CryptoError::InvalidAccessError)
        );
        assert_eq!(
            subtle.export_key(KeyFormat::Jwk, &key),
            Err(CryptoError::InvalidAccessError)
        );

        // HKDF / PBKDF2 cannot be imported as extractable
        assert_eq!(
            subtle
                .import_key(
                    KeyData::Raw(b"secret".to_vec()),
                    ImportKeyAlgorithm::Hkdf,
                    true,
                    KeyUsage::DERIVE_BITS,
                )
                .unwrap_err(),
            CryptoError::InvalidAccessError
        );
    }

    #[test]
    fn test_key_usage_bit_enforcement() {
        let mut subtle = SubtleCrypto::new([0x11u8; 32]);

        // Encrypt-only AES-GCM key must reject decrypt
        let enc_only = subtle
            .generate_key(
                GenerateKeyAlgorithm::AesGcm { length: 128 },
                true,
                KeyUsage::ENCRYPT,
            )
            .unwrap();
        let params = AesGcmParams {
            iv: &[1u8; 12],
            additional_data: b"hdr",
            tag_length: None,
        };
        let ct = subtle.encrypt(&params, &enc_only, b"hello").unwrap();
        assert_eq!(
            subtle.decrypt(&params, &enc_only, &ct),
            Err(CryptoError::InvalidAccessError)
        );

        // Sign-only HMAC key must reject verify
        let sign_only = subtle
            .generate_key(
                GenerateKeyAlgorithm::Hmac {
                    hash: HashAlgorithm::Sha256,
                    length: Some(256),
                },
                true,
                KeyUsage::SIGN,
            )
            .unwrap();
        let sig = subtle.sign(&sign_only, b"payload").unwrap();
        assert_eq!(
            subtle.verify(&sign_only, &sig, b"payload"),
            Err(CryptoError::InvalidAccessError)
        );

        // HKDF key with DERIVE_KEY only must reject derive_bits
        let hkdf_key = subtle
            .import_key(
                KeyData::Raw(b"ikm".to_vec()),
                ImportKeyAlgorithm::Hkdf,
                false,
                KeyUsage::DERIVE_KEY,
            )
            .unwrap();
        let hkdf_alg = DeriveBitsAlgorithm::Hkdf(HkdfParams {
            hash: HashAlgorithm::Sha256,
            salt: b"salt",
            info: b"info",
        });
        assert_eq!(
            subtle.derive_bits(&hkdf_alg, &hkdf_key, 256),
            Err(CryptoError::InvalidAccessError)
        );
    }

    #[test]
    fn test_jwk_import_export_roundtrip() {
        let mut subtle = SubtleCrypto::new([0x99u8; 32]);
        let key = subtle
            .generate_key(
                GenerateKeyAlgorithm::AesGcm { length: 256 },
                true,
                KeyUsage::ENCRYPT | KeyUsage::DECRYPT,
            )
            .unwrap();

        let exported = subtle.export_key(KeyFormat::Jwk, &key).unwrap();
        let jwk = match exported {
            KeyData::Jwk(j) => j,
            _ => panic!("expected Jwk"),
        };
        assert_eq!(jwk.kty, "oct");
        assert_eq!(jwk.alg.as_deref(), Some("A256GCM"));
        assert_eq!(jwk.ext, Some(true));
        assert_eq!(
            jwk.key_ops,
            Some(vec!["encrypt".to_string(), "decrypt".to_string()])
        );

        let reimported = subtle
            .import_key(
                KeyData::Jwk(jwk),
                ImportKeyAlgorithm::AesGcm,
                true,
                KeyUsage::ENCRYPT | KeyUsage::DECRYPT,
            )
            .unwrap();

        let params = AesGcmParams {
            iv: &[7u8; 12],
            additional_data: b"aad",
            tag_length: Some(128),
        };
        let ct = subtle.encrypt(&params, &key, b"roundtrip secret").unwrap();
        let pt = subtle.decrypt(&params, &reimported, &ct).unwrap();
        assert_eq!(pt, b"roundtrip secret");
    }

    #[test]
    fn test_subtle_crypto_derive_bits_and_digest() {
        let subtle = SubtleCrypto::new([0x77u8; 32]);

        let d = subtle.digest(HashAlgorithm::Sha256, b"abc");
        assert_eq!(
            hex_encode(&d),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let pbkdf2_key = subtle
            .import_key(
                KeyData::Raw(b"password".to_vec()),
                ImportKeyAlgorithm::Pbkdf2,
                false,
                KeyUsage::DERIVE_BITS,
            )
            .unwrap();
        let bits = subtle
            .derive_bits(
                &DeriveBitsAlgorithm::Pbkdf2(Pbkdf2Params {
                    hash: HashAlgorithm::Sha256,
                    salt: b"salt",
                    iterations: 2,
                }),
                &pbkdf2_key,
                256,
            )
            .unwrap();
        assert_eq!(
            hex_encode(&bits),
            "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43"
        );
    }

    #[test]
    fn test_csprng_quota_and_random_uuid_v4() {
        let mut subtle = SubtleCrypto::new([0x5au8; 32]);

        // Exactly 65,536 bytes succeeds
        let mut max_buf = vec![0u8; MAX_RANDOM_BYTES];
        assert_eq!(subtle.get_random_values(&mut max_buf), Ok(()));
        assert!(max_buf.iter().any(|&b| b != 0));

        // 65,537 bytes fails with QuotaExceededError
        let mut too_big = vec![0u8; MAX_RANDOM_BYTES + 1];
        assert_eq!(
            subtle.get_random_values(&mut too_big),
            Err(CryptoError::QuotaExceededError)
        );

        // RFC 4122 v4 UUID format & uniqueness
        let u1 = subtle.random_uuid();
        let u2 = subtle.random_uuid();
        assert_ne!(u1, u2);
        for u in [&u1, &u2] {
            let b = u.as_bytes();
            assert_eq!(b.len(), 36);
            assert_eq!(b[8], b'-');
            assert_eq!(b[13], b'-');
            assert_eq!(b[18], b'-');
            assert_eq!(b[23], b'-');
            assert_eq!(b[14], b'4');
            assert!(matches!(b[19], b'8' | b'9' | b'a' | b'b'));
            for (idx, &ch) in b.iter().enumerate() {
                if !matches!(idx, 8 | 13 | 18 | 23) {
                    assert!(matches!(ch, b'0'..=b'9' | b'a'..=b'f'));
                }
            }
        }
    }
}
