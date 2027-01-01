// SPDX-License-Identifier: GPL-3.0-only
//! Keys, sealing (XChaCha20-Poly1305), blob ids (HMAC-SHA256) and password key files (Argon2id).

use crate::codec::{Dec, Enc};
use crate::{Error, Id};
use alloc::vec::Vec;
use chacha20poly1305::aead::AeadInPlace;
use chacha20poly1305::{KeyInit, Tag, XChaCha20Poly1305, XNonce};
use hmac::{Hmac, Mac};
use rand_core::{CryptoRng, RngCore};
use sha2::{Digest, Sha256};

pub const NONCE_LEN: usize = 24;
pub const TAG_LEN: usize = 16;
/// Bytes a sealed message adds to its plaintext.
pub const OVERHEAD: usize = NONCE_LEN + TAG_LEN;

/// The repository's master key: one key for sealing, one for chunk ids, plus a precomputed
/// HMAC-SHA256 template so ipad/opad compression is not repeated on every blob.
pub(crate) struct MasterKey {
    enc: [u8; 32],
    mac: [u8; 32],
    hmac: Hmac<Sha256>,
}

fn zeroize(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned, mutable reference within `buf`.
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

impl Drop for MasterKey {
    fn drop(&mut self) {
        zeroize(&mut self.enc);
        zeroize(&mut self.mac);
        // Overwrite precomputed ipad/opad HMAC chaining state with a dummy zero key so no
        // key-derived state lingers in memory, using black_box to prevent dead-store elimination.
        self.hmac = <Hmac<Sha256> as Mac>::new_from_slice(&[0u8; 32]).expect("hmac key");
        core::hint::black_box(&self.hmac);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl MasterKey {
    fn from_raw(enc: [u8; 32], mac: [u8; 32]) -> Self {
        let hmac = <Hmac<Sha256> as Mac>::new_from_slice(&mac).expect("hmac key");
        MasterKey { enc, mac, hmac }
    }

    pub fn generate(rng: &mut dyn Rng) -> Self {
        let mut enc = [0u8; 32];
        let mut mac = [0u8; 32];
        rng.fill_bytes(&mut enc);
        rng.fill_bytes(&mut mac);
        Self::from_raw(enc, mac)
    }

    /// Appends `nonce || ciphertext || tag` directly into `dst` with zero intermediate buffers.
    pub fn seal_into(&self, rng: &mut dyn Rng, aad: &[u8], plain: &[u8], dst: &mut Vec<u8>) {
        let mut nonce = [0u8; NONCE_LEN];
        rng.fill_bytes(&mut nonce);
        seal_with_into(&self.enc, &nonce, aad, plain, dst);
    }

    /// `nonce || ciphertext || tag`.
    pub fn seal(&self, rng: &mut dyn Rng, aad: &[u8], plain: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(plain.len() + OVERHEAD);
        self.seal_into(rng, aad, plain, &mut out);
        out
    }

    /// Authenticates and decrypts `sealed` into `dst` (replacing its contents). On auth failure,
    /// `dst` is cleared and never contains unauthenticated plaintext.
    pub fn open_into(&self, aad: &[u8], sealed: &[u8], dst: &mut Vec<u8>, what: &str) -> Result<(), Error> {
        if open_with_into(&self.enc, aad, sealed, dst) {
            Ok(())
        } else {
            Err(Error::Corrupt(alloc::format!("{what}: authentication failed")))
        }
    }

    /// Authenticates and decrypts `sealed` in place, returning the `(start, end)` plaintext byte
    /// range inside `sealed`. `chacha20poly1305` checks the Poly1305 tag in constant time before
    /// decrypting.
    pub fn open_in_place(&self, aad: &[u8], sealed: &mut [u8], what: &str) -> Result<(usize, usize), Error> {
        if sealed.len() < OVERHEAD {
            return Err(Error::Corrupt(alloc::format!("{what}: authentication failed")));
        }
        let ct_end = sealed.len() - TAG_LEN;
        let mut nonce = [0u8; NONCE_LEN];
        nonce.copy_from_slice(&sealed[..NONCE_LEN]);
        let mut tag = [0u8; TAG_LEN];
        tag.copy_from_slice(&sealed[ct_end..]);
        let c = XChaCha20Poly1305::new((&self.enc).into());
        c.decrypt_in_place_detached(
            XNonce::from_slice(&nonce),
            aad,
            &mut sealed[NONCE_LEN..ct_end],
            Tag::from_slice(&tag),
        )
        .map_err(|_| Error::Corrupt(alloc::format!("{what}: authentication failed")))?;
        Ok((NONCE_LEN, ct_end))
    }

    pub fn open(&self, aad: &[u8], sealed: &[u8], what: &str) -> Result<Vec<u8>, Error> {
        if sealed.len() < OVERHEAD {
            return Err(Error::Corrupt(alloc::format!("{what}: authentication failed")));
        }
        let mut out = Vec::with_capacity(sealed.len() - OVERHEAD);
        self.open_into(aad, sealed, &mut out, what)?;
        Ok(out)
    }

    /// Keyed blob id: HMAC-SHA256(mac key, plaintext).
    pub fn blob_id(&self, data: &[u8]) -> Id {
        let mut m = self.hmac.clone();
        m.update(data);
        Id(m.finalize().into_bytes().into())
    }

    /// Constant-time verification of a keyed blob id: HMAC-SHA256(mac key, plaintext) == expected.
    pub fn verify_blob_id(&self, data: &[u8], expected: &Id) -> bool {
        let mut m = self.hmac.clone();
        m.update(data);
        m.verify_slice(&expected.0).is_ok()
    }
}

/// The caller's source of randomness (keys, nonces, salts, lock names): any
/// `rand_core` 0.6 `RngCore + CryptoRng`. Object safe, so operations take `&mut dyn Rng`.
pub trait Rng: RngCore + CryptoRng {}
impl<T: RngCore + CryptoRng> Rng for T {}

fn seal_with_into(key: &[u8; 32], nonce: &[u8; NONCE_LEN], aad: &[u8], plain: &[u8], dst: &mut Vec<u8>) {
    dst.reserve(plain.len() + OVERHEAD);
    dst.extend_from_slice(nonce);
    let ct_start = dst.len();
    dst.extend_from_slice(plain);
    let c = XChaCha20Poly1305::new(key.into());
    let tag = c
        .encrypt_in_place_detached(XNonce::from_slice(nonce), aad, &mut dst[ct_start..])
        .expect("xchacha20poly1305 encrypt");
    dst.extend_from_slice(&tag);
}

fn open_with_into(key: &[u8; 32], aad: &[u8], sealed: &[u8], dst: &mut Vec<u8>) -> bool {
    dst.clear();
    if sealed.len() < OVERHEAD {
        return false;
    }
    let ct_end = sealed.len() - TAG_LEN;
    dst.extend_from_slice(&sealed[NONCE_LEN..ct_end]);
    let c = XChaCha20Poly1305::new(key.into());
    if c.decrypt_in_place_detached(
        XNonce::from_slice(&sealed[..NONCE_LEN]),
        aad,
        dst,
        Tag::from_slice(&sealed[ct_end..]),
    )
    .is_err()
    {
        dst.clear();
        return false;
    }
    true
}

fn open_with(key: &[u8; 32], aad: &[u8], sealed: &[u8]) -> Option<Vec<u8>> {
    if sealed.len() < OVERHEAD {
        return None;
    }
    let mut out = Vec::with_capacity(sealed.len() - OVERHEAD);
    if open_with_into(key, aad, sealed, &mut out) {
        Some(out)
    } else {
        None
    }
}

/// Plain SHA-256, used to name packs, index and snapshot files after their stored bytes.
pub fn sha256(data: &[u8]) -> Id {
    Id(Sha256::digest(data).into())
}

/// Argon2id cost parameters stored in each key file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KdfParams {
    /// Memory in KiB.
    pub m_cost_kib: u32,
    /// Passes.
    pub t_cost: u32,
    /// Lanes.
    pub p_cost: u32,
}

impl Default for KdfParams {
    /// 64 MiB, 3 passes, 1 lane (RFC 9106's second recommended option).
    fn default() -> Self {
        KdfParams { m_cost_kib: 64 * 1024, t_cost: 3, p_cost: 1 }
    }
}

const KEY_MAGIC: &[u8; 4] = b"ACKY";
const KEY_VERSION: u16 = 1;
const KDF_ARGON2ID: u8 = 1;
const SALT_LEN: usize = 32;

fn derive(password: &[u8], salt: &[u8], p: KdfParams) -> Result<[u8; 32], Error> {
    let params = argon2::Params::new(p.m_cost_kib, p.t_cost, p.p_cost, Some(32))
        .map_err(|e| Error::Invalid(alloc::format!("argon2 parameters: {e}")))?;
    let a = argon2::Argon2::new(argon2::Algorithm::Argon2id, argon2::Version::V0x13, params);
    let mut out = [0u8; 32];
    a.hash_password_into(password, salt, &mut out)
        .map_err(|e| Error::Invalid(alloc::format!("argon2: {e}")))?;
    Ok(out)
}

/// Key file: plaintext header (authenticated as AAD) followed by the sealed master key.
pub(crate) fn wrap_key(
    key: &MasterKey,
    password: &[u8],
    params: KdfParams,
    rng: &mut dyn Rng,
) -> Result<Vec<u8>, Error> {
    let mut salt = [0u8; SALT_LEN];
    rng.fill_bytes(&mut salt);
    let header_len = 4 + 2 + 1 + 12 + SALT_LEN;
    let mut e = Enc::with_capacity(KEY_MAGIC, KEY_VERSION, header_len + 64 + OVERHEAD);
    e.u8(KDF_ARGON2ID);
    e.u32(params.m_cost_kib);
    e.u32(params.t_cost);
    e.u32(params.p_cost);
    e.buf.extend_from_slice(&salt);
    let mut kek = derive(password, &salt, params)?;
    let mut plain = [0u8; 64];
    plain[..32].copy_from_slice(&key.enc);
    plain[32..].copy_from_slice(&key.mac);
    let mut nonce = [0u8; NONCE_LEN];
    rng.fill_bytes(&mut nonce);
    let mut out = e.buf;
    let header_copy: [u8; 51] = out[..header_len].try_into().expect("header len");
    seal_with_into(&kek, &nonce, &header_copy, &plain, &mut out);
    zeroize(&mut plain);
    zeroize(&mut kek);
    Ok(out)
}

pub(crate) fn unwrap_key(file: &[u8], password: &[u8]) -> Result<MasterKey, Error> {
    let mut d = Dec::new(file, KEY_MAGIC, KEY_VERSION, "key file")?;
    if d.u8()? != KDF_ARGON2ID {
        return Err(Error::Unsupported("key file: unknown KDF".into()));
    }
    let params = KdfParams { m_cost_kib: d.u32()?, t_cost: d.u32()?, p_cost: d.u32()? };
    // Refuse absurd costs from a hostile store before allocating (4 GiB cap).
    if params.m_cost_kib > 4 * 1024 * 1024 || params.t_cost > 64 || params.p_cost > 64 {
        return Err(Error::Corrupt("key file: unreasonable KDF parameters".into()));
    }
    let salt = d.take(SALT_LEN)?;
    let header_len = 4 + 2 + 1 + 12 + SALT_LEN;
    if file.len() < header_len + OVERHEAD {
        return Err(Error::Corrupt("key file: truncated ciphertext".into()));
    }
    let mut kek = derive(password, salt, params)?;
    let plain = open_with(&kek, &file[..header_len], &file[header_len..]);
    zeroize(&mut kek);
    let mut plain = plain.ok_or(Error::WrongPassword)?;
    if plain.len() != 64 {
        zeroize(&mut plain);
        return Err(Error::Corrupt("key file: wrong key length".into()));
    }
    let mut enc = [0u8; 32];
    let mut mac = [0u8; 32];
    enc.copy_from_slice(&plain[..32]);
    mac.copy_from_slice(&plain[32..]);
    zeroize(&mut plain);
    Ok(MasterKey::from_raw(enc, mac))
}
