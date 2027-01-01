// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! WebAuthn checks: client data, authenticator data, COSE keys and the signature that
//! decides a sign-in. All of it is local: no server is asked.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
#[cfg(feature = "crypto")]
use p256::ecdsa::signature::{DigestVerifier, Verifier};
use sha2::{Digest, Sha256};

use crate::cbor::{self, write_bytes, write_int, write_map_head, write_uint, RawCoseKey, Value};
#[cfg(feature = "crypto")]
use crate::ctap::Assertion;
use crate::ctap::{Attestation, EDDSA, ES256};
use crate::{Error, Result};

pub const FLAG_UP: u8 = 0x01;
pub const FLAG_UV: u8 = 0x04;
pub const FLAG_BE: u8 = 0x08;
pub const FLAG_BS: u8 = 0x10;
pub const FLAG_AT: u8 = 0x40;
pub const FLAG_ED: u8 = 0x80;

/// The client data JSON SexOS builds (it is the WebAuthn client here). `kind` is
/// `webauthn.get` or `webauthn.create`; `origin` is `https://` + the RP ID.
pub fn client_data_json(kind: &str, challenge: &[u8], origin: &str) -> String {
    let b64_len = (challenge.len() * 4).div_ceil(3);
    // {"type":" (9) + ","challenge":" (15) + ","origin":" (12) + ","crossOrigin":false} (22) = 58
    let mut s = String::with_capacity(58 + kind.len() + b64_len + origin.len());
    s.push_str("{\"type\":\"");
    s.push_str(kind);
    s.push_str("\",\"challenge\":\"");
    b64url(&mut s, challenge);
    s.push_str("\",\"origin\":\"");
    s.push_str(origin);
    s.push_str("\",\"crossOrigin\":false}");
    s
}

pub fn client_data_hash(json: &str) -> [u8; 32] { Sha256::digest(json.as_bytes()).into() }

fn b64url(out: &mut String, data: &[u8]) {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut buf = [0u8; 64]; // 16 * 4 bytes (48 input bytes per flush)
    let mut pos = 0usize;

    let mut chunks = data.chunks_exact(3);
    for c in &mut chunks {
        let n = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        buf[pos] = A[((n >> 18) & 63) as usize];
        buf[pos + 1] = A[((n >> 12) & 63) as usize];
        buf[pos + 2] = A[((n >> 6) & 63) as usize];
        buf[pos + 3] = A[(n & 63) as usize];
        pos += 4;
        if pos == buf.len() {
            out.push_str(core::str::from_utf8(&buf).unwrap());
            pos = 0;
        }
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        if pos + 4 > buf.len() {
            out.push_str(core::str::from_utf8(&buf[..pos]).unwrap());
            pos = 0;
        }
        let n = ((rem[0] as u32) << 16) | ((*rem.get(1).unwrap_or(&0) as u32) << 8);
        buf[pos] = A[((n >> 18) & 63) as usize];
        buf[pos + 1] = A[((n >> 12) & 63) as usize];
        if rem.len() == 2 {
            buf[pos + 2] = A[((n >> 6) & 63) as usize];
            pos += 3;
        } else {
            pos += 2;
        }
    }
    if pos > 0 {
        out.push_str(core::str::from_utf8(&buf[..pos]).unwrap());
    }
}

/// A passkey's public key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PublicKey {
    /// P-256, uncompressed point.
    Es256([u8; 65]),
    Ed25519([u8; 32]),
}

impl PublicKey {
    fn from_raw_cose(raw: RawCoseKey<'_>) -> Result<PublicKey> {
        match (raw.kty, raw.alg, raw.crv) {
            (Some(2), Some(ES256), Some(1)) => {
                let (x, y) = (raw.x.ok_or(Error::Malformed)?, raw.y.ok_or(Error::Malformed)?);
                if x.len() != 32 || y.len() != 32 { return Err(Error::Malformed) }
                let mut p = [4u8; 65];
                p[1..33].copy_from_slice(x);
                p[33..].copy_from_slice(y);
                // On the curve (checked again by every verify).
                #[cfg(feature = "crypto")]
                crate::noise::parse_point(&p)?;
                Ok(PublicKey::Es256(p))
            }
            (Some(1), Some(EDDSA), Some(6)) => {
                Ok(PublicKey::Ed25519(raw.x.and_then(|b| b.try_into().ok()).ok_or(Error::Malformed)?))
            }
            _ => Err(Error::Rejected),
        }
    }

    pub fn from_cose(v: &Value) -> Result<PublicKey> {
        let int = |k| v.get(k).and_then(Value::as_int);
        let bytes = |k| v.get(k).and_then(Value::as_bytes);
        Self::from_raw_cose(RawCoseKey {
            kty: int(1),
            alg: int(3),
            crv: int(-1),
            x: bytes(-2),
            y: bytes(-3),
        })
    }

    pub fn to_cose(&self) -> Value {
        match self {
            PublicKey::Es256(p) => Value::Map(alloc::vec![
                (Value::Uint(1), Value::Uint(2)),
                (Value::Uint(3), Value::int(ES256)),
                (Value::int(-1), Value::Uint(1)),
                (Value::int(-2), Value::bytes(&p[1..33])),
                (Value::int(-3), Value::bytes(&p[33..])),
            ]),
            PublicKey::Ed25519(k) => Value::Map(alloc::vec![
                (Value::Uint(1), Value::Uint(1)),
                (Value::Uint(3), Value::int(EDDSA)),
                (Value::int(-1), Value::Uint(6)),
                (Value::int(-2), Value::bytes(k)),
            ]),
        }
    }

    /// Encodes the COSE key directly into `out` with zero intermediate allocations.
    pub fn encode_cose_into(&self, out: &mut Vec<u8>) {
        match self {
            PublicKey::Es256(p) => {
                out.reserve(77);
                write_map_head(out, 5);
                write_uint(out, 1); write_uint(out, 2);
                write_uint(out, 3); write_int(out, ES256);
                write_int(out, -1); write_uint(out, 1);
                write_int(out, -2); write_bytes(out, &p[1..33]);
                write_int(out, -3); write_bytes(out, &p[33..]);
            }
            PublicKey::Ed25519(k) => {
                out.reserve(42);
                write_map_head(out, 4);
                write_uint(out, 1); write_uint(out, 1);
                write_uint(out, 3); write_int(out, EDDSA);
                write_int(out, -1); write_uint(out, 6);
                write_int(out, -2); write_bytes(out, k);
            }
        }
    }

    #[cfg(feature = "crypto")]
    pub fn verify(&self, message: &[u8], signature: &[u8]) -> Result<()> {
        match self {
            PublicKey::Es256(p) => {
                let key = p256::ecdsa::VerifyingKey::from_sec1_bytes(p).map_err(|_| Error::Malformed)?;
                let sig = p256::ecdsa::Signature::from_der(signature).map_err(|_| Error::Crypto)?;
                key.verify(message, &sig).map_err(|_| Error::Crypto)
            }
            PublicKey::Ed25519(k) => {
                let sig = ed25519_compact::Signature::from_slice(signature).map_err(|_| Error::Crypto)?;
                ed25519_compact::PublicKey::new(*k).verify(message, &sig).map_err(|_| Error::Crypto)
            }
        }
    }

    /// Verifies a signature over `part1 || part2` without allocating a concatenated buffer.
    #[cfg(feature = "crypto")]
    fn verify_two(&self, part1: &[u8], part2: &[u8], signature: &[u8]) -> Result<()> {
        match self {
            PublicKey::Es256(p) => {
                let key = p256::ecdsa::VerifyingKey::from_sec1_bytes(p).map_err(|_| Error::Malformed)?;
                let sig = p256::ecdsa::Signature::from_der(signature).map_err(|_| Error::Crypto)?;
                let mut digest = Sha256::new();
                digest.update(part1);
                digest.update(part2);
                key.verify_digest(digest, &sig).map_err(|_| Error::Crypto)
            }
            PublicKey::Ed25519(k) => {
                let sig = ed25519_compact::Signature::from_slice(signature).map_err(|_| Error::Crypto)?;
                let mut st = ed25519_compact::PublicKey::new(*k)
                    .verify_incremental(&sig)
                    .map_err(|_| Error::Crypto)?;
                st.absorb(part1);
                st.absorb(part2);
                st.verify().map_err(|_| Error::Crypto)
            }
        }
    }
}

/// Parsed authenticator data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthData {
    pub rp_id_hash: [u8; 32],
    pub flags: u8,
    pub sign_count: u32,
    /// Present when the AT flag is set (a new passkey).
    pub credential: Option<(Vec<u8>, PublicKey)>,
}

impl AuthData {
    pub fn parse(b: &[u8]) -> Result<AuthData> {
        if b.len() < 37 { return Err(Error::Malformed) }
        let rp_id_hash = b[..32].try_into().unwrap();
        let flags = b[32];
        let sign_count = u32::from_be_bytes(b[33..37].try_into().unwrap());
        let mut rest = &b[37..];
        let mut credential = None;
        if flags & FLAG_AT != 0 {
            if rest.len() < 18 { return Err(Error::Malformed) }
            let id_len = u16::from_be_bytes([rest[16], rest[17]]) as usize;
            let id = rest.get(18..18 + id_len).ok_or(Error::Malformed)?.to_vec();
            if id.is_empty() || id.len() > 1023 { return Err(Error::Malformed) }
            let cose_bytes = &rest[18 + id_len..];
            let (pk, after) = match cbor::decode_cose_key_prefix(cose_bytes) {
                Some(Ok((raw, after))) => (PublicKey::from_raw_cose(raw)?, after),
                Some(Err(e)) => return Err(e),
                None => {
                    let (cose, after) = Value::decode_prefix(cose_bytes)?;
                    (PublicKey::from_cose(&cose)?, after)
                }
            };
            credential = Some((id, pk));
            rest = after;
        }
        if flags & FLAG_ED != 0 {
            let (_, after) = Value::decode_prefix(rest)?;
            rest = after;
        }
        if !rest.is_empty() { return Err(Error::Malformed) }
        Ok(AuthData { rp_id_hash, flags, sign_count, credential })
    }

    pub fn encode(&self) -> Vec<u8> {
        let cap = match &self.credential {
            Some((id, PublicKey::Es256(_))) => 37 + 18 + id.len() + 77,
            Some((id, PublicKey::Ed25519(_))) => 37 + 18 + id.len() + 42,
            None => 37,
        };
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&self.rp_id_hash);
        out.push(self.flags);
        out.extend_from_slice(&self.sign_count.to_be_bytes());
        if let Some((id, key)) = &self.credential {
            out.extend_from_slice(&[0; 16]);
            out.extend_from_slice(&(id.len() as u16).to_be_bytes());
            out.extend_from_slice(id);
            key.encode_cose_into(&mut out);
        }
        out
    }
}

/// A passkey saved on a SexOS account (no secret: everything here may be read).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Passkey {
    pub credential_id: Vec<u8>,
    pub public_key: PublicKey,
    pub sign_count: u32,
    /// Synced passkeys (iCloud Keychain, Google Password Manager) report backup state.
    pub backed_up: bool,
    pub prf: bool,
}

#[inline(always)]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn check_rp_and_user(ad: &AuthData, rp_id: &str) -> Result<()> {
    let expected: [u8; 32] = Sha256::digest(rp_id.as_bytes()).into();
    if !ct_eq_32(&ad.rp_id_hash, &expected) { return Err(Error::Rejected) }
    // The person must be present AND verified on the phone (Face ID, fingerprint, PIN).
    if ad.flags & (FLAG_UP | FLAG_UV) != FLAG_UP | FLAG_UV { return Err(Error::Rejected) }
    Ok(())
}

/// Checks a new passkey from [`crate::ctap::MakeCredential`]. The attestation statement is
/// not checked: the channel already proves the phone is the one standing here, and SexOS
/// trusts any authenticator the person chooses.
pub fn parse_attestation(att: &Attestation, rp_id: &str) -> Result<Passkey> {
    let ad = AuthData::parse(&att.auth_data)?;
    check_rp_and_user(&ad, rp_id)?;
    let (credential_id, public_key) = ad.credential.ok_or(Error::Malformed)?;
    Ok(Passkey { credential_id, public_key, sign_count: ad.sign_count, backed_up: ad.flags & FLAG_BS != 0, prf: att.prf_enabled })
}

/// What a good sign-in gives back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignIn {
    /// Save this as the passkey's new count.
    pub sign_count: u32,
    pub prf: Option<[u8; 32]>,
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_cred_id(id: &[u8], seed: u64) -> u64 {
    let mut h = mix64(seed ^ (id.len() as u64));
    let mut chunks = id.chunks_exact(8);
    for c in &mut chunks {
        h = mix64(h ^ u64::from_le_bytes(c.try_into().unwrap()));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        h = mix64(h ^ u64::from_le_bytes(tail));
    }
    h
}

/// O(1) open-addressed lookup index over a slice of saved [`Passkey`]s by `credential_id`.
/// Preserves first-match semantics when duplicate IDs exist in `saved`.
#[derive(Debug, Clone)]
pub struct PasskeyIndex {
    seed: u64,
    slots: Vec<u32>,
    hashes: Vec<u64>,
}

impl PasskeyIndex {
    pub fn new(saved: &[Passkey]) -> Self {
        let seed = mix64((saved.as_ptr() as usize as u64).rotate_left(17) ^ (saved.len() as u64));
        if saved.is_empty() {
            return Self { seed, slots: Vec::new(), hashes: Vec::new() };
        }
        let cap = (saved.len().saturating_mul(2)).next_power_of_two().max(8);
        let mask = cap - 1;
        let mut slots = vec![u32::MAX; cap];
        let mut hashes = Vec::with_capacity(saved.len());
        for (i, p) in saved.iter().enumerate() {
            let h = hash_cred_id(&p.credential_id, seed);
            hashes.push(h);
            let mut pos = (h as usize) & mask;
            loop {
                let cur = slots[pos];
                if cur == u32::MAX {
                    slots[pos] = i as u32;
                    break;
                }
                // Keep earliest index on duplicate credential_id (matches `iter().position`).
                let ci = cur as usize;
                if hashes[ci] == h && saved[ci].credential_id == p.credential_id {
                    break;
                }
                pos = (pos + 1) & mask;
            }
        }
        Self { seed, slots, hashes }
    }

    #[inline]
    pub fn find(&self, saved: &[Passkey], credential_id: &[u8]) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let h = hash_cred_id(credential_id, self.seed);
        let mask = self.slots.len() - 1;
        let mut pos = (h as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == u32::MAX {
                return None;
            }
            let idx = slot as usize;
            if idx < self.hashes.len()
                && idx < saved.len()
                && self.hashes[idx] == h
                && saved[idx].credential_id == credential_id
            {
                return Some(idx);
            }
            pos = (pos + 1) & mask;
        }
    }

    /// O(1)-lookup assertion verification against `saved` using this pre-built index.
    #[cfg(feature = "crypto")]
    pub fn verify_assertion(
        &self,
        saved: &[Passkey],
        rp_id: &str,
        client_data_hash: &[u8; 32],
        a: &Assertion,
    ) -> Result<(usize, SignIn)> {
        let idx = self.find(saved, &a.credential_id).ok_or(Error::NotOurs)?;
        let sign_in = verify_assertion_for_key(&saved[idx], rp_id, client_data_hash, a)?;
        Ok((idx, sign_in))
    }
}

#[cfg(feature = "crypto")]
fn verify_assertion_for_key(
    key: &Passkey,
    rp_id: &str,
    client_data_hash: &[u8; 32],
    a: &Assertion,
) -> Result<SignIn> {
    let ad = AuthData::parse(&a.auth_data)?;
    if ad.credential.is_some() { return Err(Error::Malformed) }
    check_rp_and_user(&ad, rp_id)?;
    key.public_key.verify_two(&a.auth_data, client_data_hash, &a.signature)?;
    if (ad.sign_count != 0 || key.sign_count != 0) && ad.sign_count <= key.sign_count {
        return Err(Error::Rejected); // a cloned authenticator, or a replay
    }
    Ok(SignIn { sign_count: ad.sign_count, prf: a.prf })
}

/// Decides a sign-in: the assertion must be for one of `saved`, for `rp_id`, with the person
/// verified on the phone, over exactly `client_data_hash` (which carries our challenge), and
/// the signature counter must move forward unless the passkey does not keep one.
#[cfg(feature = "crypto")]
pub fn verify_assertion(saved: &[Passkey], rp_id: &str, client_data_hash: &[u8; 32], a: &Assertion) -> Result<(usize, SignIn)> {
    let idx = saved.iter().position(|p| p.credential_id == a.credential_id).ok_or(Error::NotOurs)?;
    let sign_in = verify_assertion_for_key(&saved[idx], rp_id, client_data_hash, a)?;
    Ok((idx, sign_in))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_data_is_webauthn_shaped() {
        let j = client_data_json("webauthn.get", &[0xFB, 0xFF, 0x01, 0x02], "https://passport.xirtus.com");
        assert_eq!(j, "{\"type\":\"webauthn.get\",\"challenge\":\"-_8BAg\",\"origin\":\"https://passport.xirtus.com\",\"crossOrigin\":false}");
    }

    #[test]
    fn rfc8032_ed25519_test_1_verifies() {
        let pk: [u8; 32] = hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a").try_into().unwrap();
        let sig = hex("e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b");
        PublicKey::Ed25519(pk).verify(&[], &sig).unwrap();
        assert!(PublicKey::Ed25519(pk).verify(b"x", &sig).is_err());
    }

    fn hex(s: &str) -> Vec<u8> { (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect() }
}
