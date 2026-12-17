// SPDX-License-Identifier: GPL-3.0-only
//! Self-contained no_std SHA-256, HMAC-SHA256, FNV-64, and PIN pairing auth for Tether v2.

/// FNV-1a 64-bit offset basis (matches `sex_pdx::crash_log::FNV64_OFFSET`).
pub const FNV64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;

pub fn fnv64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV64_PRIME);
    }
    h
}

pub fn fnv64(bytes: &[u8]) -> u64 {
    fnv64_update(FNV64_OFFSET, bytes)
}

/// Constant-time 32-byte comparison.
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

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

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let digest = sha256(key);
        k_block[..32].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_hash);
    outer.finalize()
}

/// Computes the mutual pairing auth tag: `HMAC-SHA256(pin, "sexos-tether-v2|" || role || nonce)`.
pub fn compute_auth_tag(pin: &str, nonce: &[u8; 32], role: &[u8]) -> [u8; 32] {
    let mut msg = [0u8; 96];
    let prefix = b"sexos-tether-v2|";
    let rlen = role.len().min(32);
    let mut at = 0;
    msg[at..at + prefix.len()].copy_from_slice(prefix);
    at += prefix.len();
    msg[at..at + rlen].copy_from_slice(&role[..rlen]);
    at += rlen;
    msg[at..at + 32].copy_from_slice(nonce);
    at += 32;
    hmac_sha256(pin.as_bytes(), &msg[..at])
}

pub fn verify_auth_tag(pin: &str, nonce: &[u8; 32], role: &[u8], tag: &[u8; 32]) -> bool {
    let expected = compute_auth_tag(pin, nonce, role);
    ct_eq_32(&expected, tag)
}
