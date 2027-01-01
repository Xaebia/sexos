// SPDX-License-Identifier: GPL-3.0-only
//! Hybrid CNSA 2.0 & post-quantum cryptographic primitives for SexOS, Leeloo, Multipass, X9,
//! and Patchwork OTA.
//!
//! Policy (enforced at the type level — never classical-only, never PQ-only):
//! - **Signatures:** `Ed25519 + ML-DSA-87` (FIPS 204, NIST Level 5). Verification succeeds
//!   only if **both** signatures verify over a domain-separated `SHA-384` transcript bound to
//!   an explicit [`SuiteId`].
//! - **Key Exchange:** `X25519 + ML-KEM-1024` (FIPS 203, NIST Level 5), combined via
//!   `HKDF-SHA384` with both public keys, both ciphertexts, the `SuiteId`, and the caller's
//!   domain string bound into the KDF transcript.
//! - **Update-Signing Roots:** `Ed25519 + SLH-DSA-SHAKE-256f` (FIPS 205, NIST Level 5
//!   stateless hash-based signatures) so long-lived offline OTA roots survive even a total
//!   lattice break.
//! - **Hashes:** `SHA-384` (CNSA 2.0) and `BLAKE3` (high-speed content addressing / Merkle trees).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

use ed25519_dalek::{
    Signature as EdSig, Signer as _, SigningKey as EdSk, Verifier as _, VerifyingKey as EdVk,
};
use hkdf::Hkdf;
use ml_dsa::{
    EncodedSignature as MlDsaEncodedSig, EncodedVerifyingKey as MlDsaEncodedVk, Keypair as _,
    MlDsa87, Signature as MlDsaSig, SigningKey as MlDsaSk, VerifyingKey as MlDsaVk,
};
use ml_kem::{
    Ciphertext as MlKemCt, Decapsulate as _, DecapsulationKey as MlKemDk,
    EncapsulationKey as MlKemEk, KeyExport as _, MlKem1024,
};
use sha2::{Digest as _, Sha384};
use slh_dsa::{Shake256f, Signature as SlhSig, SigningKey as SlhSk, VerifyingKey as SlhVk};
use subtle::ConstantTimeEq;
use x25519_dalek::{PublicKey as X25519Pk, StaticSecret as X25519Sk};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

/// Explicit crypto-agility suite identifiers bound into every signature and KDF transcript
/// to prevent cross-protocol or downgrade attacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum SuiteId {
    /// Dual-mandatory `Ed25519 + ML-DSA-87` signature over `SHA-384` transcript.
    HybridSigEd25519MlDsa87 = 0x0101,
    /// Hybrid `X25519 + ML-KEM-1024` KEM with `HKDF-SHA384` transcript combiner.
    HybridKemX25519MlKem1024 = 0x0201,
    /// Dual-mandatory `Ed25519 + SLH-DSA-SHAKE-256f` offline update-signing root.
    HybridRootEd25519SlhDsaShake256f = 0x0301,
}

impl SuiteId {
    #[inline]
    pub const fn to_be_bytes(self) -> [u8; 2] {
        (self as u16).to_be_bytes()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridError {
    /// Context / domain string exceeded the FIPS 204/205 limit (max 200 bytes after prefix).
    DomainTooLong,
    /// Public key or ciphertext bytes had the wrong length or failed curve/lattice validation.
    InvalidKey,
    /// Signature bytes had the wrong length or failed either classical or PQ verification.
    InvalidSignature,
    /// X25519 shared secret was non-contributory (low-order / all-zero point).
    NonContributoryKeyExchange,
    /// Requested HKDF output length exceeded SHA-384's maximum (255 * 48 bytes).
    InvalidOutputLength,
    /// Underlying signing operation failed.
    SigningFailed,
}

// ── Hashes & KDFs (SHA-384 & BLAKE3) ─────────────────────────────────────────

/// CNSA 2.0 `SHA-384` digest (48 bytes).
pub fn sha384(data: &[u8]) -> [u8; 48] {
    Sha384::digest(data).into()
}

/// High-speed `BLAKE3` digest (32 bytes) for content addressing and Merkle trees.
pub fn blake3_hash(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

/// Domain-separated `BLAKE3` key derivation (32 bytes).
pub fn blake3_derive_key(context: &str, key_material: &[u8]) -> [u8; 32] {
    blake3::derive_key(context, key_material)
}

/// `HKDF-SHA384` extract-and-expand.
pub fn hkdf_sha384(
    salt: &[u8],
    ikm: &[u8],
    info: &[u8],
    out: &mut [u8],
) -> Result<(), HybridError> {
    let hk = Hkdf::<Sha384>::new(Some(salt), ikm);
    hk.expand(info, out)
        .map_err(|_| HybridError::InvalidOutputLength)
}

/// Zero-allocation stack buffer for FIPS 204 / FIPS 205 context strings (max 255 bytes).
struct SigContext {
    buf: [u8; 255],
    len: usize,
}

impl SigContext {
    #[inline]
    fn build(prefix: &[u8], suite: SuiteId, domain: &[u8]) -> Result<Self, HybridError> {
        let total = prefix
            .len()
            .checked_add(2)
            .and_then(|n| n.checked_add(domain.len()));
        let Some(len) = total.filter(|&n| n <= 255) else {
            return Err(HybridError::DomainTooLong);
        };
        let mut buf = [0u8; 255];
        let p = prefix.len();
        buf[..p].copy_from_slice(prefix);
        buf[p..p + 2].copy_from_slice(&suite.to_be_bytes());
        buf[p + 2..len].copy_from_slice(domain);
        Ok(Self { buf, len })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

#[inline]
fn build_ed25519_transcript(ctx: &[u8], msg: &[u8]) -> [u8; 48] {
    let mut h = Sha384::new();
    h.update((ctx.len() as u16).to_be_bytes());
    h.update(ctx);
    h.update(sha384(msg));
    h.finalize().into()
}

// ── Hybrid Signatures: Ed25519 + ML-DSA-87 ───────────────────────────────────

pub const ED25519_PK_LEN: usize = 32;
pub const ED25519_SIG_LEN: usize = 64;
pub const MLDSA87_PK_LEN: usize = 2592;
pub const MLDSA87_SIG_LEN: usize = 4627;
pub const HYBRID_VK_LEN: usize = ED25519_PK_LEN + MLDSA87_PK_LEN;
pub const HYBRID_SIG_LEN: usize = ED25519_SIG_LEN + MLDSA87_SIG_LEN;

const HYBRID_SIG_PREFIX: &[u8] = b"sexos.hybrid.sig.v1:";

/// Dual-mandatory `Ed25519 + ML-DSA-87` signing key with pre-expanded Ed25519 and ML-DSA-87
/// state cached to avoid repeating lattice matrix `A_hat` expansion on every signature.
/// Zeroized on drop; `Debug` is redacted.
pub struct HybridSignKey {
    ed_sk: EdSk,
    mldsa_sk: Box<MlDsaSk<MlDsa87>>,
}

impl ZeroizeOnDrop for HybridSignKey {}

impl fmt::Debug for HybridSignKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HybridSignKey([REDACTED])")
    }
}

/// Dual-mandatory `Ed25519 + ML-DSA-87` verifying key with cached decompressed Ed25519 point
/// and decoded ML-DSA-87 lattice matrix `A_hat` / `tr` hash.
#[derive(Clone)]
pub struct HybridVerifyKey {
    ed: [u8; ED25519_PK_LEN],
    ed_vk: EdVk,
    mldsa: Box<[u8; MLDSA87_PK_LEN]>,
    mldsa_vk: Box<MlDsaVk<MlDsa87>>,
}

impl PartialEq for HybridVerifyKey {
    fn eq(&self, other: &Self) -> bool {
        self.ed == other.ed && *self.mldsa == *other.mldsa
    }
}

impl Eq for HybridVerifyKey {}

impl fmt::Debug for HybridVerifyKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "HybridVerifyKey(ed={:02x}{:02x}.., mldsa_len={})",
            self.ed[0],
            self.ed[1],
            self.mldsa.len()
        )
    }
}

/// Dual-mandatory `Ed25519 + ML-DSA-87` signature.
#[derive(Clone, PartialEq, Eq)]
pub struct HybridSignature {
    ed: [u8; ED25519_SIG_LEN],
    mldsa: Box<[u8; MLDSA87_SIG_LEN]>,
}

impl fmt::Debug for HybridSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "HybridSignature(ed_len={}, mldsa_len={})",
            self.ed.len(),
            self.mldsa.len()
        )
    }
}

impl HybridSignKey {
    /// Construct from caller-supplied CSPRNG seeds (32 bytes for Ed25519, 32 bytes for ML-DSA-87).
    /// Pre-expands both keys once and wipes stack seed copies.
    pub fn from_seeds(mut ed_seed: [u8; 32], mut mldsa_seed: [u8; 32]) -> Self {
        let ed_sk = EdSk::from_bytes(&ed_seed);
        let mut mldsa_seed_arr: ml_dsa::Seed = mldsa_seed.into();
        let mldsa_sk = Box::new(MlDsaSk::<MlDsa87>::from_seed(&mldsa_seed_arr));
        mldsa_seed_arr.as_mut_slice().zeroize();
        ed_seed.zeroize();
        mldsa_seed.zeroize();
        Self { ed_sk, mldsa_sk }
    }

    pub fn verifying_key(&self) -> HybridVerifyKey {
        let ed_vk = self.ed_sk.verifying_key();
        let ed = ed_vk.to_bytes();
        let mldsa_vk = Box::new(self.mldsa_sk.verifying_key());
        let enc = mldsa_vk.encode();
        let mut mldsa = Box::new([0u8; MLDSA87_PK_LEN]);
        mldsa.copy_from_slice(enc.as_slice());
        HybridVerifyKey {
            ed,
            ed_vk,
            mldsa,
            mldsa_vk,
        }
    }

    /// Produce a dual-mandatory `Ed25519 + ML-DSA-87` signature over `msg` bound to `domain`.
    pub fn sign(&self, domain: &[u8], msg: &[u8]) -> Result<HybridSignature, HybridError> {
        let ctx = SigContext::build(HYBRID_SIG_PREFIX, SuiteId::HybridSigEd25519MlDsa87, domain)?;
        let ed_transcript = build_ed25519_transcript(ctx.as_slice(), msg);

        let ed_sig = self.ed_sk.sign(&ed_transcript).to_bytes();
        let mldsa_sig = self
            .mldsa_sk
            .expanded_key()
            .sign_deterministic(msg, ctx.as_slice())
            .map_err(|_| HybridError::SigningFailed)?;

        let enc = mldsa_sig.encode();
        let mut mldsa = Box::new([0u8; MLDSA87_SIG_LEN]);
        mldsa.copy_from_slice(enc.as_slice());
        Ok(HybridSignature { ed: ed_sig, mldsa })
    }
}

impl HybridVerifyKey {
    /// Zero-allocation serialization into caller-owned `[u8; HYBRID_VK_LEN]`.
    pub fn write_bytes(&self, out: &mut [u8; HYBRID_VK_LEN]) {
        out[..ED25519_PK_LEN].copy_from_slice(&self.ed);
        out[ED25519_PK_LEN..].copy_from_slice(&self.mldsa[..]);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HYBRID_VK_LEN);
        out.extend_from_slice(&self.ed);
        out.extend_from_slice(&self.mldsa[..]);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HybridError> {
        if bytes.len() != HYBRID_VK_LEN {
            return Err(HybridError::InvalidKey);
        }
        let ed: [u8; ED25519_PK_LEN] = bytes[..ED25519_PK_LEN]
            .try_into()
            .map_err(|_| HybridError::InvalidKey)?;
        let ed_vk = EdVk::from_bytes(&ed).map_err(|_| HybridError::InvalidKey)?;
        let mldsa_arr = MlDsaEncodedVk::<MlDsa87>::try_from(&bytes[ED25519_PK_LEN..])
            .map_err(|_| HybridError::InvalidKey)?;
        let mldsa_vk = Box::new(MlDsaVk::<MlDsa87>::decode(&mldsa_arr));
        let mut mldsa = Box::new([0u8; MLDSA87_PK_LEN]);
        mldsa.copy_from_slice(&bytes[ED25519_PK_LEN..]);
        Ok(Self {
            ed,
            ed_vk,
            mldsa,
            mldsa_vk,
        })
    }

    /// Verify a hybrid signature. Succeeds **only** if both Ed25519 and ML-DSA-87 verify.
    /// Zero heap allocations; reuses the cached Ed25519 point and ML-DSA-87 `A_hat`/`tr`.
    pub fn verify(
        &self,
        domain: &[u8],
        msg: &[u8],
        sig: &HybridSignature,
    ) -> Result<(), HybridError> {
        let ctx = SigContext::build(HYBRID_SIG_PREFIX, SuiteId::HybridSigEd25519MlDsa87, domain)?;
        let ed_transcript = build_ed25519_transcript(ctx.as_slice(), msg);

        let ed_sig = EdSig::from_bytes(&sig.ed);
        self.ed_vk
            .verify(&ed_transcript, &ed_sig)
            .map_err(|_| HybridError::InvalidSignature)?;

        let mldsa_sig_arr = MlDsaEncodedSig::<MlDsa87>::try_from(sig.mldsa.as_slice())
            .map_err(|_| HybridError::InvalidSignature)?;
        let mldsa_sig = MlDsaSig::<MlDsa87>::decode(&mldsa_sig_arr)
            .ok_or(HybridError::InvalidSignature)?;

        if !self
            .mldsa_vk
            .verify_with_context(msg, ctx.as_slice(), &mldsa_sig)
        {
            return Err(HybridError::InvalidSignature);
        }
        Ok(())
    }
}

impl HybridSignature {
    /// Zero-allocation serialization into caller-owned `[u8; HYBRID_SIG_LEN]`.
    pub fn write_bytes(&self, out: &mut [u8; HYBRID_SIG_LEN]) {
        out[..ED25519_SIG_LEN].copy_from_slice(&self.ed);
        out[ED25519_SIG_LEN..].copy_from_slice(&self.mldsa[..]);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HYBRID_SIG_LEN);
        out.extend_from_slice(&self.ed);
        out.extend_from_slice(&self.mldsa[..]);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HybridError> {
        if bytes.len() != HYBRID_SIG_LEN {
            return Err(HybridError::InvalidSignature);
        }
        let ed: [u8; ED25519_SIG_LEN] = bytes[..ED25519_SIG_LEN]
            .try_into()
            .map_err(|_| HybridError::InvalidSignature)?;
        let mut mldsa = Box::new([0u8; MLDSA87_SIG_LEN]);
        mldsa.copy_from_slice(&bytes[ED25519_SIG_LEN..]);
        Ok(Self { ed, mldsa })
    }
}

// ── Hybrid Key Exchange: X25519 + ML-KEM-1024 ────────────────────────────────

pub const X25519_PK_LEN: usize = 32;
pub const MLKEM1024_PK_LEN: usize = 1568;
pub const MLKEM1024_CT_LEN: usize = 1568;
pub const HYBRID_KEM_PK_LEN: usize = X25519_PK_LEN + MLKEM1024_PK_LEN;
pub const HYBRID_KEM_CT_LEN: usize = X25519_PK_LEN + MLKEM1024_CT_LEN;
pub const HYBRID_SHARED_SECRET_LEN: usize = 32;

/// Hybrid `X25519 + ML-KEM-1024` decapsulation (secret) key with pre-expanded decapsulation
/// state and pre-hashed encapsulation key transcript digest. Zeroized on drop.
pub struct HybridKemSecret {
    x_sk: X25519Sk,
    x_pk: [u8; X25519_PK_LEN],
    ml_dk: Box<MlKemDk<MlKem1024>>,
    ml_ek_sha384: [u8; 48],
}

impl Drop for HybridKemSecret {
    fn drop(&mut self) {
        self.x_sk.zeroize();
        // `ml_dk` (`Box<MlKemDk<MlKem1024>>`) wipes all ML-KEM secret material via its own
        // `ZeroizeOnDrop` impl before deallocation.
    }
}

impl ZeroizeOnDrop for HybridKemSecret {}

impl fmt::Debug for HybridKemSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HybridKemSecret([REDACTED])")
    }
}

/// Hybrid `X25519 + ML-KEM-1024` encapsulation (public) key with cached validated ML-KEM-1024
/// encapsulation key and pre-hashed transcript digest.
#[derive(Clone)]
pub struct HybridKemPublic {
    x25519: [u8; X25519_PK_LEN],
    mlkem: Box<[u8; MLKEM1024_PK_LEN]>,
    ml_ek: Box<MlKemEk<MlKem1024>>,
    ml_ek_sha384: [u8; 48],
}

impl PartialEq for HybridKemPublic {
    fn eq(&self, other: &Self) -> bool {
        self.x25519 == other.x25519 && *self.mlkem == *other.mlkem
    }
}

impl Eq for HybridKemPublic {}

impl fmt::Debug for HybridKemPublic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "HybridKemPublic(x25519={:02x}{:02x}.., mlkem_len={})",
            self.x25519[0],
            self.x25519[1],
            self.mlkem.len()
        )
    }
}

/// Hybrid `X25519 + ML-KEM-1024` ciphertext.
#[derive(Clone, PartialEq, Eq)]
pub struct HybridKemCiphertext {
    x25519_ephem_pk: [u8; X25519_PK_LEN],
    mlkem_ct: Box<[u8; MLKEM1024_CT_LEN]>,
}

/// Combined 256-bit shared secret derived via `HKDF-SHA384`.
/// Uses constant-time equality (`subtle::ConstantTimeEq`) and is zeroized on drop.
#[derive(Clone)]
pub struct HybridSharedSecret([u8; HYBRID_SHARED_SECRET_LEN]);

impl PartialEq for HybridSharedSecret {
    fn eq(&self, other: &Self) -> bool {
        bool::from(self.0.ct_eq(&other.0))
    }
}

impl Eq for HybridSharedSecret {}

impl Drop for HybridSharedSecret {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

impl ZeroizeOnDrop for HybridSharedSecret {}

impl fmt::Debug for HybridSharedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HybridSharedSecret([REDACTED])")
    }
}

impl HybridSharedSecret {
    pub fn as_bytes(&self) -> &[u8; HYBRID_SHARED_SECRET_LEN] {
        &self.0
    }
}

fn combine_kem_secrets(
    domain: &[u8],
    x_ss: &[u8; 32],
    ml_ss: &[u8; 32],
    x_pk: &[u8; 32],
    x_ct: &[u8; 32],
    ml_pk_sha384: &[u8; 48],
    ml_ct: &[u8],
) -> Result<HybridSharedSecret, HybridError> {
    let mut ikm = Zeroizing::new([0u8; 64]);
    ikm[..32].copy_from_slice(x_ss);
    ikm[32..].copy_from_slice(ml_ss);

    // Bind SuiteId, domain, both public keys, and both ciphertexts into the HKDF salt.
    let mut salt_hash = Sha384::new();
    salt_hash.update(b"sexos.hybrid.kem.v1:");
    salt_hash.update(SuiteId::HybridKemX25519MlKem1024.to_be_bytes());
    salt_hash.update((domain.len() as u32).to_be_bytes());
    salt_hash.update(domain);
    salt_hash.update(x_pk);
    salt_hash.update(x_ct);
    salt_hash.update(ml_pk_sha384);
    salt_hash.update(sha384(ml_ct));
    let salt: [u8; 48] = salt_hash.finalize().into();

    let mut out = [0u8; HYBRID_SHARED_SECRET_LEN];
    hkdf_sha384(&salt, &ikm[..], b"sexos.hybrid.kem.v1.shared_secret", &mut out)?;
    Ok(HybridSharedSecret(out))
}

impl HybridKemSecret {
    /// Construct from caller-supplied CSPRNG seeds (32 bytes X25519, 64 bytes ML-KEM-1024).
    /// Pre-expands both secret keys and pre-hashes the ML-KEM public key once.
    pub fn from_seeds(mut x25519_seed: [u8; 32], mut mlkem_seed: [u8; 64]) -> Self {
        let x_sk = X25519Sk::from(x25519_seed);
        let x_pk = X25519Pk::from(&x_sk).to_bytes();
        let mut seed_arr: ml_kem::Seed = mlkem_seed.into();
        let ml_dk = Box::new(MlKemDk::<MlKem1024>::from_seed(seed_arr));
        seed_arr.as_mut_slice().zeroize();
        x25519_seed.zeroize();
        mlkem_seed.zeroize();
        let ml_ek_bytes = ml_dk.encapsulation_key().to_bytes();
        let ml_ek_sha384 = sha384(ml_ek_bytes.as_slice());
        Self {
            x_sk,
            x_pk,
            ml_dk,
            ml_ek_sha384,
        }
    }

    pub fn public_key(&self) -> HybridKemPublic {
        let ml_ek = Box::new(self.ml_dk.encapsulation_key().clone());
        let enc = ml_ek.to_bytes();
        let mut mlkem = Box::new([0u8; MLKEM1024_PK_LEN]);
        mlkem.copy_from_slice(enc.as_slice());
        HybridKemPublic {
            x25519: self.x_pk,
            mlkem,
            ml_ek,
            ml_ek_sha384: self.ml_ek_sha384,
        }
    }

    /// Decapsulate a hybrid ciphertext and derive the transcript-bound shared secret.
    /// Zero heap allocations; reuses the cached X25519 key, ML-KEM decapsulation key,
    /// and pre-hashed encapsulation key transcript digest.
    pub fn decapsulate(
        &self,
        domain: &[u8],
        ct: &HybridKemCiphertext,
    ) -> Result<HybridSharedSecret, HybridError> {
        let peer_ephem = X25519Pk::from(ct.x25519_ephem_pk);
        let x_ss = self.x_sk.diffie_hellman(&peer_ephem);
        if !x_ss.was_contributory() {
            return Err(HybridError::NonContributoryKeyExchange);
        }

        let ml_ct = MlKemCt::<MlKem1024>::try_from(ct.mlkem_ct.as_slice())
            .map_err(|_| HybridError::InvalidKey)?;
        let mut ml_ss = self.ml_dk.decapsulate(&ml_ct);
        let mut ml_ss_arr = Zeroizing::new([0u8; 32]);
        ml_ss_arr.copy_from_slice(ml_ss.as_slice());
        ml_ss.as_mut_slice().zeroize();

        let x_ss_arr = Zeroizing::new(*x_ss.as_bytes());
        combine_kem_secrets(
            domain,
            &x_ss_arr,
            &ml_ss_arr,
            &self.x_pk,
            &ct.x25519_ephem_pk,
            &self.ml_ek_sha384,
            ct.mlkem_ct.as_slice(),
        )
    }
}

impl HybridKemPublic {
    /// Zero-allocation serialization into caller-owned `[u8; HYBRID_KEM_PK_LEN]`.
    pub fn write_bytes(&self, out: &mut [u8; HYBRID_KEM_PK_LEN]) {
        out[..X25519_PK_LEN].copy_from_slice(&self.x25519);
        out[X25519_PK_LEN..].copy_from_slice(&self.mlkem[..]);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HYBRID_KEM_PK_LEN);
        out.extend_from_slice(&self.x25519);
        out.extend_from_slice(&self.mlkem[..]);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HybridError> {
        if bytes.len() != HYBRID_KEM_PK_LEN {
            return Err(HybridError::InvalidKey);
        }
        let x25519: [u8; X25519_PK_LEN] = bytes[..X25519_PK_LEN]
            .try_into()
            .map_err(|_| HybridError::InvalidKey)?;
        let ml_arr = ml_kem::array::Array::try_from(&bytes[X25519_PK_LEN..])
            .map_err(|_| HybridError::InvalidKey)?;
        let ml_ek = Box::new(MlKemEk::<MlKem1024>::new(&ml_arr).map_err(|_| HybridError::InvalidKey)?);
        let mut mlkem = Box::new([0u8; MLKEM1024_PK_LEN]);
        mlkem.copy_from_slice(&bytes[X25519_PK_LEN..]);
        let ml_ek_sha384 = sha384(mlkem.as_slice());
        Ok(Self {
            x25519,
            mlkem,
            ml_ek,
            ml_ek_sha384,
        })
    }

    /// Encapsulate to this public key using caller-supplied CSPRNG seeds
    /// (`x25519_ephem_seed` and `mlkem_coin`). Reuses the cached validated ML-KEM-1024
    /// encapsulation key and pre-hashed transcript digest; wipes ephemeral seed copies.
    pub fn encapsulate(
        &self,
        domain: &[u8],
        mut x25519_ephem_seed: [u8; 32],
        mut mlkem_coin: [u8; 32],
    ) -> Result<(HybridKemCiphertext, HybridSharedSecret), HybridError> {
        let mut ephem_sk = X25519Sk::from(x25519_ephem_seed);
        x25519_ephem_seed.zeroize();
        let ephem_pk = X25519Pk::from(&ephem_sk).to_bytes();
        let peer_pk = X25519Pk::from(self.x25519);
        let x_ss = ephem_sk.diffie_hellman(&peer_pk);
        ephem_sk.zeroize();
        if !x_ss.was_contributory() {
            mlkem_coin.zeroize();
            return Err(HybridError::NonContributoryKeyExchange);
        }

        let mut coin_arr: ml_kem::B32 = mlkem_coin.into();
        mlkem_coin.zeroize();
        let (ml_ct, mut ml_ss) = self.ml_ek.encapsulate_deterministic(&coin_arr);
        coin_arr.as_mut_slice().zeroize();

        let x_ss_arr = Zeroizing::new(*x_ss.as_bytes());
        let mut ml_ss_arr = Zeroizing::new([0u8; 32]);
        ml_ss_arr.copy_from_slice(ml_ss.as_slice());
        ml_ss.as_mut_slice().zeroize();

        let ss = combine_kem_secrets(
            domain,
            &x_ss_arr,
            &ml_ss_arr,
            &self.x25519,
            &ephem_pk,
            &self.ml_ek_sha384,
            ml_ct.as_slice(),
        )?;

        let mut mlkem_ct = Box::new([0u8; MLKEM1024_CT_LEN]);
        mlkem_ct.copy_from_slice(ml_ct.as_slice());
        let ct = HybridKemCiphertext {
            x25519_ephem_pk: ephem_pk,
            mlkem_ct,
        };
        Ok((ct, ss))
    }
}

impl HybridKemCiphertext {
    /// Zero-allocation serialization into caller-owned `[u8; HYBRID_KEM_CT_LEN]`.
    pub fn write_bytes(&self, out: &mut [u8; HYBRID_KEM_CT_LEN]) {
        out[..X25519_PK_LEN].copy_from_slice(&self.x25519_ephem_pk);
        out[X25519_PK_LEN..].copy_from_slice(&self.mlkem_ct[..]);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HYBRID_KEM_CT_LEN);
        out.extend_from_slice(&self.x25519_ephem_pk);
        out.extend_from_slice(&self.mlkem_ct[..]);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HybridError> {
        if bytes.len() != HYBRID_KEM_CT_LEN {
            return Err(HybridError::InvalidKey);
        }
        let x25519_ephem_pk: [u8; X25519_PK_LEN] = bytes[..X25519_PK_LEN]
            .try_into()
            .map_err(|_| HybridError::InvalidKey)?;
        let mut mlkem_ct = Box::new([0u8; MLKEM1024_CT_LEN]);
        mlkem_ct.copy_from_slice(&bytes[X25519_PK_LEN..]);
        Ok(Self {
            x25519_ephem_pk,
            mlkem_ct,
        })
    }
}

// ── Hybrid Update-Signing Root: Ed25519 + SLH-DSA-SHAKE-256f (FIPS 205) ──────

pub const SLHDSA_SHAKE256F_PK_LEN: usize = 64;
pub const SLHDSA_SHAKE256F_SIG_LEN: usize = 49856;
pub const ROOT_VK_LEN: usize = ED25519_PK_LEN + SLHDSA_SHAKE256F_PK_LEN;
pub const ROOT_SIG_LEN: usize = ED25519_SIG_LEN + SLHDSA_SHAKE256F_SIG_LEN;

const HYBRID_ROOT_PREFIX: &[u8] = b"sexos.hybrid.root.v1:";

/// Offline update-signing root key (`Ed25519 + SLH-DSA-SHAKE-256f`) with cached XMSS root
/// and Ed25519 signing key. Zeroized on drop.
pub struct RootSignKey {
    ed_sk: EdSk,
    slh_sk: SlhSk<Shake256f>,
}

impl ZeroizeOnDrop for RootSignKey {}

impl fmt::Debug for RootSignKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RootSignKey([REDACTED])")
    }
}

/// Offline update-signing root verifying key (`Ed25519 + SLH-DSA-SHAKE-256f`, 96 bytes total)
/// with cached decoded Ed25519 and SLH-DSA verifying keys.
#[derive(Clone)]
pub struct RootVerifyKey {
    ed: [u8; ED25519_PK_LEN],
    ed_vk: EdVk,
    slh: [u8; SLHDSA_SHAKE256F_PK_LEN],
    slh_vk: SlhVk<Shake256f>,
}

impl PartialEq for RootVerifyKey {
    fn eq(&self, other: &Self) -> bool {
        self.ed == other.ed && self.slh == other.slh
    }
}

impl Eq for RootVerifyKey {}

impl fmt::Debug for RootVerifyKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RootVerifyKey(ed={:02x}{:02x}.., slh={:02x}{:02x}..)",
            self.ed[0], self.ed[1], self.slh[0], self.slh[1]
        )
    }
}

/// Dual-mandatory `Ed25519 + SLH-DSA-SHAKE-256f` root signature.
#[derive(Clone, PartialEq, Eq)]
pub struct RootSignature {
    ed: [u8; ED25519_SIG_LEN],
    slh: Box<[u8; SLHDSA_SHAKE256F_SIG_LEN]>,
}

impl RootSignKey {
    /// Construct from caller-supplied CSPRNG seeds (32B Ed25519 + 3x32B SLH-DSA-SHAKE-256f).
    /// Computes the top-level XMSS root once and wipes stack seed copies.
    pub fn from_seeds(
        mut ed_seed: [u8; 32],
        mut slh_sk_seed: [u8; 32],
        mut slh_sk_prf: [u8; 32],
        mut slh_pk_seed: [u8; 32],
    ) -> Self {
        let ed_sk = EdSk::from_bytes(&ed_seed);
        let slh_sk = SlhSk::<Shake256f>::slh_keygen_internal(
            &slh_sk_seed,
            &slh_sk_prf,
            &slh_pk_seed,
        );
        ed_seed.zeroize();
        slh_sk_seed.zeroize();
        slh_sk_prf.zeroize();
        slh_pk_seed.zeroize();
        Self { ed_sk, slh_sk }
    }

    pub fn verifying_key(&self) -> RootVerifyKey {
        let ed_vk = self.ed_sk.verifying_key();
        let ed = ed_vk.to_bytes();
        let slh_vk = self.slh_sk.as_ref().clone();
        let slh_bytes = slh_vk.to_bytes();
        let mut slh = [0u8; SLHDSA_SHAKE256F_PK_LEN];
        slh.copy_from_slice(slh_bytes.as_slice());
        RootVerifyKey {
            ed,
            ed_vk,
            slh,
            slh_vk,
        }
    }

    /// Sign a release-key delegation or root manifest with both Ed25519 and SLH-DSA-SHAKE-256f.
    pub fn sign(&self, domain: &[u8], msg: &[u8]) -> Result<RootSignature, HybridError> {
        let ctx = SigContext::build(
            HYBRID_ROOT_PREFIX,
            SuiteId::HybridRootEd25519SlhDsaShake256f,
            domain,
        )?;
        let ed_transcript = build_ed25519_transcript(ctx.as_slice(), msg);

        let ed_sig = self.ed_sk.sign(&ed_transcript).to_bytes();
        let slh_sig = self
            .slh_sk
            .try_sign_with_context(msg, ctx.as_slice(), None)
            .map_err(|_| HybridError::SigningFailed)?;

        let enc = slh_sig.to_bytes();
        let mut slh = Box::new([0u8; SLHDSA_SHAKE256F_SIG_LEN]);
        slh.copy_from_slice(enc.as_slice());
        Ok(RootSignature { ed: ed_sig, slh })
    }
}

impl RootVerifyKey {
    pub fn to_bytes(&self) -> [u8; ROOT_VK_LEN] {
        let mut out = [0u8; ROOT_VK_LEN];
        out[..ED25519_PK_LEN].copy_from_slice(&self.ed);
        out[ED25519_PK_LEN..].copy_from_slice(&self.slh);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HybridError> {
        if bytes.len() != ROOT_VK_LEN {
            return Err(HybridError::InvalidKey);
        }
        let ed: [u8; ED25519_PK_LEN] = bytes[..ED25519_PK_LEN]
            .try_into()
            .map_err(|_| HybridError::InvalidKey)?;
        let ed_vk = EdVk::from_bytes(&ed).map_err(|_| HybridError::InvalidKey)?;
        let slh: [u8; SLHDSA_SHAKE256F_PK_LEN] = bytes[ED25519_PK_LEN..]
            .try_into()
            .map_err(|_| HybridError::InvalidKey)?;
        let slh_vk =
            SlhVk::<Shake256f>::try_from(slh.as_slice()).map_err(|_| HybridError::InvalidKey)?;
        Ok(Self {
            ed,
            ed_vk,
            slh,
            slh_vk,
        })
    }

    /// Verify a root signature. Succeeds **only** if both Ed25519 and SLH-DSA-SHAKE-256f verify.
    pub fn verify(&self, domain: &[u8], msg: &[u8], sig: &RootSignature) -> Result<(), HybridError> {
        let ctx = SigContext::build(
            HYBRID_ROOT_PREFIX,
            SuiteId::HybridRootEd25519SlhDsaShake256f,
            domain,
        )?;
        let ed_transcript = build_ed25519_transcript(ctx.as_slice(), msg);

        let ed_sig = EdSig::from_bytes(&sig.ed);
        self.ed_vk
            .verify(&ed_transcript, &ed_sig)
            .map_err(|_| HybridError::InvalidSignature)?;

        let slh_sig = SlhSig::<Shake256f>::try_from(sig.slh.as_slice())
            .map_err(|_| HybridError::InvalidSignature)?;
        self.slh_vk
            .try_verify_with_context(msg, ctx.as_slice(), &slh_sig)
            .map_err(|_| HybridError::InvalidSignature)?;
        Ok(())
    }
}

impl RootSignature {
    /// Zero-allocation serialization into caller-owned `[u8; ROOT_SIG_LEN]`.
    pub fn write_bytes(&self, out: &mut [u8; ROOT_SIG_LEN]) {
        out[..ED25519_SIG_LEN].copy_from_slice(&self.ed);
        out[ED25519_SIG_LEN..].copy_from_slice(&self.slh[..]);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(ROOT_SIG_LEN);
        out.extend_from_slice(&self.ed);
        out.extend_from_slice(&self.slh[..]);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HybridError> {
        if bytes.len() != ROOT_SIG_LEN {
            return Err(HybridError::InvalidSignature);
        }
        let ed: [u8; ED25519_SIG_LEN] = bytes[..ED25519_SIG_LEN]
            .try_into()
            .map_err(|_| HybridError::InvalidSignature)?;
        let mut slh = Box::new([0u8; SLHDSA_SHAKE256F_SIG_LEN]);
        slh.copy_from_slice(&bytes[ED25519_SIG_LEN..]);
        Ok(Self { ed, slh })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn sha384_and_blake3_known_vectors() {
        // NIST FIPS 180-4 SHA-384("abc")
        let h = sha384(b"abc");
        let hex: alloc::string::String = h.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
        );
        // Official BLAKE3("")
        let b = blake3_hash(b"");
        let bhex: alloc::string::String = b.iter().map(|x| format!("{x:02x}")).collect();
        assert_eq!(bhex, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262");
    }

    #[test]
    fn hybrid_secret_types_are_zeroize_on_drop() {
        fn assert_zeroize_on_drop<T: ZeroizeOnDrop>() {}
        assert_zeroize_on_drop::<HybridSignKey>();
        assert_zeroize_on_drop::<HybridKemSecret>();
        assert_zeroize_on_drop::<HybridSharedSecret>();
        assert_zeroize_on_drop::<RootSignKey>();
    }

    #[test]
    fn sig_context_respects_255_byte_fips_limit() {
        let max_domain_len = 255 - HYBRID_SIG_PREFIX.len() - 2;
        let ok_domain = alloc::vec![b'a'; max_domain_len];
        let ctx = SigContext::build(HYBRID_SIG_PREFIX, SuiteId::HybridSigEd25519MlDsa87, &ok_domain).unwrap();
        assert_eq!(ctx.as_slice().len(), 255);

        let too_long = alloc::vec![b'a'; max_domain_len + 1];
        assert_eq!(
            SigContext::build(HYBRID_SIG_PREFIX, SuiteId::HybridSigEd25519MlDsa87, &too_long).err(),
            Some(HybridError::DomainTooLong)
        );
    }

    #[test]
    fn hybrid_sig_ed25519_mldsa87_dual_mandatory() {
        let sk = HybridSignKey::from_seeds([0x11; 32], [0x22; 32]);
        assert_eq!(format!("{sk:?}"), "HybridSignKey([REDACTED])");

        let vk = sk.verifying_key();
        let mut vk_buf = [0u8; HYBRID_VK_LEN];
        vk.write_bytes(&mut vk_buf);
        assert_eq!(&vk_buf[..], vk.to_bytes().as_slice());
        let vk_rt = HybridVerifyKey::from_bytes(&vk_buf).unwrap();
        assert_eq!(vk, vk_rt);

        let sig = sk.sign(b"ota.manifest", b"sexos-release-2026.12").unwrap();
        let mut sig_buf = [0u8; HYBRID_SIG_LEN];
        sig.write_bytes(&mut sig_buf);
        assert_eq!(&sig_buf[..], sig.to_bytes().as_slice());
        let sig_rt = HybridSignature::from_bytes(&sig_buf).unwrap();
        vk_rt.verify(b"ota.manifest", b"sexos-release-2026.12", &sig_rt).unwrap();

        // Wrong domain fails (domain separation).
        assert_eq!(
            vk_rt.verify(b"multipass.stamp", b"sexos-release-2026.12", &sig_rt),
            Err(HybridError::InvalidSignature)
        );
        // Wrong message fails.
        assert_eq!(
            vk_rt.verify(b"ota.manifest", b"sexos-release-2026.13", &sig_rt),
            Err(HybridError::InvalidSignature)
        );
        // Corrupting ONLY Ed25519 fails (never PQ-only!).
        let mut bad_ed = sig_rt.clone();
        bad_ed.ed[0] ^= 0x01;
        assert_eq!(
            vk_rt.verify(b"ota.manifest", b"sexos-release-2026.12", &bad_ed),
            Err(HybridError::InvalidSignature)
        );
        // Corrupting ONLY ML-DSA-87 fails (never classical-only!).
        let mut bad_pq = sig_rt.clone();
        bad_pq.mldsa[10] ^= 0x80;
        assert_eq!(
            vk_rt.verify(b"ota.manifest", b"sexos-release-2026.12", &bad_pq),
            Err(HybridError::InvalidSignature)
        );
    }

    #[test]
    fn hybrid_kem_x25519_mlkem1024_roundtrip_and_tamper() {
        let sk = HybridKemSecret::from_seeds([0x33; 32], [0x44; 64]);
        assert_eq!(format!("{sk:?}"), "HybridKemSecret([REDACTED])");

        let pk = sk.public_key();
        let mut pk_buf = [0u8; HYBRID_KEM_PK_LEN];
        pk.write_bytes(&mut pk_buf);
        assert_eq!(&pk_buf[..], pk.to_bytes().as_slice());
        let pk_rt = HybridKemPublic::from_bytes(&pk_buf).unwrap();
        assert_eq!(pk, pk_rt);

        let (ct, ss_enc) = pk_rt.encapsulate(b"x9.session", [0x55; 32], [0x66; 32]).unwrap();
        assert_eq!(format!("{ss_enc:?}"), "HybridSharedSecret([REDACTED])");

        let mut ct_buf = [0u8; HYBRID_KEM_CT_LEN];
        ct.write_bytes(&mut ct_buf);
        assert_eq!(&ct_buf[..], ct.to_bytes().as_slice());
        let ct_rt = HybridKemCiphertext::from_bytes(&ct_buf).unwrap();
        let ss_dec = sk.decapsulate(b"x9.session", &ct_rt).unwrap();
        assert_eq!(ss_enc, ss_dec);
        assert_eq!(ss_enc.as_bytes(), ss_dec.as_bytes());

        // Domain mismatch yields different shared secret (transcript binding).
        let ss_other_domain = sk.decapsulate(b"ssh.kex", &ct_rt).unwrap();
        assert_ne!(ss_enc, ss_other_domain);

        // Tampering with ML-KEM ciphertext yields implicit rejection (different secret).
        let mut bad_ct = ct_rt.clone();
        bad_ct.mlkem_ct[0] ^= 0xFF;
        let ss_tampered = sk.decapsulate(b"x9.session", &bad_ct).unwrap();
        assert_ne!(ss_enc, ss_tampered);

        // All-zero X25519 ephemeral key is rejected (non-contributory).
        let mut zero_ct = ct_rt;
        zero_ct.x25519_ephem_pk = [0u8; 32];
        assert_eq!(
            sk.decapsulate(b"x9.session", &zero_ct),
            Err(HybridError::NonContributoryKeyExchange)
        );
    }

    #[test]
    fn hybrid_root_ed25519_slhdsa_shake256f_dual_mandatory() {
        let sk = RootSignKey::from_seeds([0x71; 32], [0x72; 32], [0x73; 32], [0x74; 32]);
        assert_eq!(format!("{sk:?}"), "RootSignKey([REDACTED])");

        let vk = sk.verifying_key();
        let vk_rt = RootVerifyKey::from_bytes(&vk.to_bytes()).unwrap();
        assert_eq!(vk, vk_rt);

        let sig = sk.sign(b"ota.root.2026", b"delegate-release-key-01").unwrap();
        let sig_rt = RootSignature::from_bytes(&sig.to_bytes()).unwrap();
        vk_rt.verify(b"ota.root.2026", b"delegate-release-key-01", &sig_rt).unwrap();

        // Corrupting ONLY Ed25519 fails.
        let mut bad_ed = sig_rt.clone();
        bad_ed.ed[0] ^= 0x01;
        assert_eq!(
            vk_rt.verify(b"ota.root.2026", b"delegate-release-key-01", &bad_ed),
            Err(HybridError::InvalidSignature)
        );
        // Corrupting ONLY SLH-DSA fails.
        let mut bad_slh = sig_rt;
        bad_slh.slh[0] ^= 0x01;
        assert_eq!(
            vk_rt.verify(b"ota.root.2026", b"delegate-release-key-01", &bad_slh),
            Err(HybridError::InvalidSignature)
        );
    }
}
