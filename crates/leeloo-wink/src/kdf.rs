// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! HKDF-SHA256 (RFC 5869) and the hybrid transport's `Derive`.

use hmac::{Hmac, Mac};
use sha2::Sha256;

type HmacSha256 = Hmac<Sha256>;

pub fn hmac_sha256(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut m = <HmacSha256 as Mac>::new_from_slice(key).expect("HMAC takes any key length");
    for p in parts { m.update(p) }
    m.finalize().into_bytes().into()
}

/// HKDF with SHA-256: fills `out` (at most 255 × 32 bytes).
pub fn hkdf(out: &mut [u8], ikm: &[u8], salt: &[u8], info: &[u8]) {
    assert!(out.len() <= 255 * 32);
    if out.is_empty() {
        return;
    }
    let zero = [0u8; 32];
    let mut prk = hmac_sha256(if salt.is_empty() { &zero } else { salt }, &[ikm]);
    // Precompute HMAC-SHA256 ipad/opad state once for all expand blocks.
    let mut prk_mac = <HmacSha256 as Mac>::new_from_slice(&prk).expect("HMAC takes any key length");
    let mut t = [0u8; 32];
    let mut t_len = 0usize;
    for (i, chunk) in out.chunks_mut(32).enumerate() {
        let mut m = prk_mac.clone();
        if t_len != 0 {
            m.update(&t[..t_len]);
        }
        m.update(info);
        m.update(&[i as u8 + 1]);
        t = m.finalize().into_bytes().into();
        t_len = 32;
        chunk.copy_from_slice(&t[..chunk.len()]);
    }
    #[cfg(feature = "crypto")]
    {
        zeroize::Zeroize::zeroize(&mut prk);
        zeroize::Zeroize::zeroize(&mut t);
        prk_mac = <HmacSha256 as Mac>::new_from_slice(&zero).expect("HMAC takes any key length");
        core::hint::black_box(&prk_mac);
    }
    #[cfg(not(feature = "crypto"))]
    {
        let _ = (&mut prk, &mut prk_mac);
    }
}

/// What a derived value is for; the number is HKDF's `info` (as a little-endian u32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Purpose {
    EidKey = 1,
    TunnelId = 2,
    Psk = 3,
    PairedSecret = 4,
    IdentityKeySeed = 5,
    PerContactIdSecret = 6,
}

/// The hybrid transport's `Derive(secret, nonce, purpose)`.
pub fn derive<const N: usize>(secret: &[u8], nonce: &[u8], purpose: Purpose) -> [u8; N] {
    let mut out = [0u8; N];
    hkdf(&mut out, secret, nonce, &(purpose as u32).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> alloc::vec::Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    #[test]
    fn rfc5869_case_1() {
        let ikm = [0x0b; 22];
        let salt = hex("000102030405060708090a0b0c");
        let info = hex("f0f1f2f3f4f5f6f7f8f9");
        let mut okm = [0u8; 42];
        hkdf(&mut okm, &ikm, &salt, &info);
        assert_eq!(okm.as_slice(), hex("3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865").as_slice());
    }

    #[test]
    fn rfc5869_case_3_empty_salt_and_info() {
        let mut okm = [0u8; 42];
        hkdf(&mut okm, &[0x0b; 22], &[], &[]);
        assert_eq!(okm.as_slice(), hex("8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8").as_slice());
    }
}
