// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust `#![no_std]` (`#![forbid(unsafe_code)]`) SHA-512 + Ed25519
//! (RFC 8032) and `soma-contract` v0.1 signing preimage builder.
//!
//! Security & performance design:
//! - Constant-time signing & keygen: branchless Barrett scalar reduction mod `l`,
//!   constant-time 4-tooth comb fixed-base scalar multiplication with masked table select,
//!   and branchless canonical equality checks.
//! - Strict verification: enforces canonical `S < l`, canonical `A`/`R` (`y < p`, no `-0`),
//!   rejects small-order `A` and `R` (`E[8]`), and uses cofactorless equation `[S]B - [k]A == R`
//!   accelerated with variable-time width-5 wNAF Straus/Shamir double-scalar multiplication.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::blake3::DIGEST_LEN;
use crate::error::SomaError;

/// Domain prefix for `soma-contract` v0.1 Ed25519 signatures.
pub const SOMA_SIG_DOMAIN: &[u8] = b"soma-sig-v0.1:";
/// Prefix for `signature.public_key`.
pub const PUBKEY_PREFIX: &str = "ed25519:";

/// Builds the exact Ed25519 signing preimage per `CONTRACT.md`:
/// `"soma-sig-v0.1:" + <schema> + ":" + <32 raw BLAKE3 digest bytes>`.
pub fn build_signing_preimage(schema: &str, content_digest: &[u8; DIGEST_LEN]) -> Vec<u8> {
    let mut out = Vec::with_capacity(SOMA_SIG_DOMAIN.len() + schema.len() + 1 + DIGEST_LEN);
    out.extend_from_slice(SOMA_SIG_DOMAIN);
    out.extend_from_slice(schema.as_bytes());
    out.push(b':');
    out.extend_from_slice(content_digest);
    out
}

/// Formats an Ed25519 public key as `"ed25519:<64 lowercase hex>"`.
pub fn format_public_key(pk: &[u8; 32]) -> String {
    let mut s = String::with_capacity(PUBKEY_PREFIX.len() + 64);
    s.push_str(PUBKEY_PREFIX);
    push_lower_hex(&mut s, pk);
    s
}

/// Formats a 64-byte Ed25519 signature as `<128 lowercase hex>`.
pub fn format_signature_hex(sig: &[u8; 64]) -> String {
    let mut s = String::with_capacity(128);
    push_lower_hex(&mut s, sig);
    s
}

/// Parses `"ed25519:<64 lowercase hex>"` into a 32-byte public key.
pub fn parse_public_key(s: &str) -> Result<[u8; 32], SomaError> {
    let hex = s
        .strip_prefix(PUBKEY_PREFIX)
        .ok_or_else(|| SomaError::SignatureError(format!("invalid public key prefix: {s}")))?;
    decode_lower_hex_array::<32>(hex)
        .ok_or_else(|| SomaError::SignatureError(format!("invalid public key hex: {s}")))
}

/// Parses a 128-char lowercase hex string into a 64-byte Ed25519 signature.
pub fn parse_signature_hex(s: &str) -> Result<[u8; 64], SomaError> {
    decode_lower_hex_array::<64>(s)
        .ok_or_else(|| SomaError::SignatureError(String::from("invalid signature hex encoding")))
}

fn push_lower_hex(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
}

fn decode_lower_hex_array<const N: usize>(hex: &str) -> Option<[u8; N]> {
    if hex.len() != N * 2 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; N];
    let mut i = 0;
    while i < N {
        let hi = match bytes[i * 2] {
            b'0'..=b'9' => bytes[i * 2] - b'0',
            b'a'..=b'f' => bytes[i * 2] - b'a' + 10,
            _ => return None,
        };
        let lo = match bytes[i * 2 + 1] {
            b'0'..=b'9' => bytes[i * 2 + 1] - b'0',
            b'a'..=b'f' => bytes[i * 2 + 1] - b'a' + 10,
            _ => return None,
        };
        out[i] = (hi << 4) | lo;
        i += 1;
    }
    Some(out)
}

#[inline]
fn ct_eq_bytes_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    let mut i = 0;
    while i < 32 {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    diff == 0
}

// ------------------------------------------------------------------ SHA-512 (FIPS 180-4)

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

/// Computes the 64-byte SHA-512 digest over arbitrary concatenated slices.
pub fn sha512_parts(parts: &[&[u8]]) -> [u8; 64] {
    let mut h: [u64; 8] = [
        0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
        0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
    ];
    let mut buf = [0u8; 128];
    let mut buf_len = 0usize;
    let mut total_bytes: u128 = 0;

    for part in parts {
        total_bytes += part.len() as u128;
        let mut slice = *part;
        if buf_len == 0 {
            while slice.len() >= 128 {
                let block: &[u8; 128] = slice[..128].try_into().expect("len >= 128");
                sha512_compress(&mut h, block);
                slice = &slice[128..];
            }
        }
        while !slice.is_empty() {
            let want = 128 - buf_len;
            let take = slice.len().min(want);
            buf[buf_len..buf_len + take].copy_from_slice(&slice[..take]);
            buf_len += take;
            slice = &slice[take..];
            if buf_len == 128 {
                sha512_compress(&mut h, &buf);
                buf_len = 0;
                while slice.len() >= 128 {
                    let block: &[u8; 128] = slice[..128].try_into().expect("len >= 128");
                    sha512_compress(&mut h, block);
                    slice = &slice[128..];
                }
            }
        }
    }

    buf[buf_len] = 0x80;
    buf_len += 1;
    if buf_len > 112 {
        buf[buf_len..128].fill(0);
        sha512_compress(&mut h, &buf);
        buf_len = 0;
    }
    buf[buf_len..112].fill(0);
    let total_bits = total_bytes * 8;
    buf[112..128].copy_from_slice(&total_bits.to_be_bytes());
    sha512_compress(&mut h, &buf);

    let mut out = [0u8; 64];
    for (i, &word) in h.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha512_compress(h: &mut [u64; 8], block: &[u8; 128]) {
    let mut w = [0u64; 80];
    let mut i = 0;
    while i < 16 {
        let off = i * 8;
        w[i] = u64::from_be_bytes([
            block[off],
            block[off + 1],
            block[off + 2],
            block[off + 3],
            block[off + 4],
            block[off + 5],
            block[off + 6],
            block[off + 7],
        ]);
        i += 1;
    }
    while i < 80 {
        let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
        let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
        i += 1;
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for t in 0..80 {
        let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA512_K[t])
            .wrapping_add(w[t]);
        let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

// ------------------------------------------------------------------ GF(2^255 - 19)

const MASK51: u64 = (1u64 << 51) - 1;

#[derive(Clone, Copy, Debug)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Self = Self([0, 0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    // p = 2^255 - 19 in radix 2^51.
    const P: [u64; 5] = [
        0x7ffffffffffed,
        0x7ffffffffffff,
        0x7ffffffffffff,
        0x7ffffffffffff,
        0x7ffffffffffff,
    ];

    // d = -121665 / 121666 mod p
    const D: Self = Self([
        0x34dca135978a3,
        0x1a8283b156ebd,
        0x5e7a26001c029,
        0x739c663a03cbb,
        0x52036cee2b6ff,
    ]);

    // sqrt(-1) mod p
    const SQRT_M1: Self = Self([
        0x61b274a0ea0b0,
        0x0d5a5fc8f189d,
        0x7ef5e9cbd0c60,
        0x78595a6804c9e,
        0x2b8324804fc1d,
    ]);

    #[inline]
    fn reduce(mut h: [u64; 5]) -> Self {
        let mut c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c;
        c = h[4] >> 51;
        h[4] &= MASK51;
        h[0] += c * 19;
        c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;
        Self(h)
    }

    fn from_bytes_masked(s: &[u8; 32]) -> Self {
        let mut h = [0u64; 5];
        h[0] = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) & MASK51;
        h[1] = (u64::from_le_bytes([s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13]]) >> 3)
            & MASK51;
        h[2] = (u64::from_le_bytes([s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19]]) >> 6)
            & MASK51;
        h[3] = (u64::from_le_bytes([s[19], s[20], s[21], s[22], s[23], s[24], s[25], s[26]]) >> 1)
            & MASK51;
        h[4] = (u64::from_le_bytes([s[25], s[26], s[27], s[28], s[29], s[30], s[31], 0]) >> 4)
            & MASK51;
        Self(h)
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut h = Self::reduce(self.0).0;
        // Second carry pass guarantees h[i] < 2^51.
        let mut c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c;
        c = h[4] >> 51;
        h[4] &= MASK51;
        h[0] += c * 19;

        // Canonical reduction mod p = 2^255 - 19: compute t = h + 19; if t >= 2^255, h = t - 2^255.
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;

        h[0] += 19 * q;
        c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c;
        h[4] &= MASK51;

        let w0 = h[0] | (h[1] << 51);
        let w1 = (h[1] >> 13) | (h[2] << 38);
        let w2 = (h[2] >> 26) | (h[3] << 25);
        let w3 = (h[3] >> 39) | (h[4] << 12);

        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }

    /// Unreduced addition: caller ensures input limbs stay `< 2^54` before `mul`/`sq`/`sub`.
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    /// Subtraction using `+ 8*P` bias (safe without pre-reduce for all limbs `< 2^54 - 8`),
    /// followed by a single carry pass producing limbs `< 2^51` (with `h[1] < 2^52`).
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::reduce([
            self.0[0] + (Self::P[0] << 3) - rhs.0[0],
            self.0[1] + (Self::P[1] << 3) - rhs.0[1],
            self.0[2] + (Self::P[2] << 3) - rhs.0[2],
            self.0[3] + (Self::P[3] << 3) - rhs.0[3],
            self.0[4] + (Self::P[4] << 3) - rhs.0[4],
        ])
    }

    #[inline]
    fn double(self) -> Self {
        Self([
            self.0[0] << 1,
            self.0[1] << 1,
            self.0[2] << 1,
            self.0[3] << 1,
            self.0[4] << 1,
        ])
    }

    #[inline]
    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    /// Field multiplication in radix `2^51` with `u128` accumulation.
    /// Accepts unreduced limbs `< 2^54`; returns `r0, r2, r3, r4 < 2^51` and `r1 < 2^52`.
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let a0 = a[0] as u128;
        let a1 = a[1] as u128;
        let a2 = a[2] as u128;
        let a3 = a[3] as u128;
        let a4 = a[4] as u128;

        let b0 = b[0] as u128;
        let b1 = b[1] as u128;
        let b2 = b[2] as u128;
        let b3 = b[3] as u128;
        let b4 = b[4] as u128;

        let b1_19 = b1 * 19;
        let b2_19 = b2 * 19;
        let b3_19 = b3 * 19;
        let b4_19 = b4 * 19;

        let t0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let t1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let t2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let mask = MASK51 as u128;
        let mut r0 = t0 & mask;
        let mut r1 = t1 + (t0 >> 51);
        let mut r2 = t2 + (r1 >> 51);
        r1 &= mask;
        let mut r3 = t3 + (r2 >> 51);
        r2 &= mask;
        let mut r4 = t4 + (r3 >> 51);
        r3 &= mask;
        r0 += (r4 >> 51) * 19;
        r4 &= mask;
        r1 += r0 >> 51;
        r0 &= mask;

        Self([r0 as u64, r1 as u64, r2 as u64, r3 as u64, r4 as u64])
    }

    /// Dedicated field squaring (15 `u64*u64->u128` multiplies vs 25 in `mul`).
    #[inline]
    fn sq(self) -> Self {
        let a = self.0;
        let a0 = a[0] as u128;
        let a1 = a[1] as u128;
        let a2 = a[2] as u128;
        let a3 = a[3] as u128;
        let a4 = a[4] as u128;

        let a0_2 = a0 << 1;
        let a1_2 = a1 << 1;
        let a2_2 = a2 << 1;
        let a3_2 = a3 << 1;

        let a3_19 = a3 * 19;
        let a4_19 = a4 * 19;

        let t0 = a0 * a0 + a1_2 * a4_19 + a2_2 * a3_19;
        let t1 = a0_2 * a1 + a2_2 * a4_19 + a3 * a3_19;
        let t2 = a0_2 * a2 + a1 * a1 + a3_2 * a4_19;
        let t3 = a0_2 * a3 + a1_2 * a2 + a4 * a4_19;
        let t4 = a0_2 * a4 + a1_2 * a3 + a2 * a2;

        let mask = MASK51 as u128;
        let mut r0 = t0 & mask;
        let mut r1 = t1 + (t0 >> 51);
        let mut r2 = t2 + (r1 >> 51);
        r1 &= mask;
        let mut r3 = t3 + (r2 >> 51);
        r2 &= mask;
        let mut r4 = t4 + (r3 >> 51);
        r3 &= mask;
        r0 += (r4 >> 51) * 19;
        r4 &= mask;
        r1 += r0 >> 51;
        r0 &= mask;

        Self([r0 as u64, r1 as u64, r2 as u64, r3 as u64, r4 as u64])
    }

    #[inline]
    fn pow22523(self) -> Self {
        // Computes self^((p - 5) / 8) = self^(2^252 - 3).
        let t0 = self.sq();
        let t1 = t0.sq().sq();
        let t2 = self.mul(t1);
        let t3 = t0.mul(t2);
        let t4 = t3.sq();
        let t5 = t2.mul(t4);
        let mut t6 = t5.sq();
        for _ in 1..5 {
            t6 = t6.sq();
        }
        let t7 = t6.mul(t5);
        let mut t8 = t7.sq();
        for _ in 1..10 {
            t8 = t8.sq();
        }
        let t9 = t8.mul(t7);
        let mut t10 = t9.sq();
        for _ in 1..20 {
            t10 = t10.sq();
        }
        let t11 = t10.mul(t9);
        let mut t12 = t11.sq();
        for _ in 1..10 {
            t12 = t12.sq();
        }
        let t13 = t12.mul(t7);
        let mut t14 = t13.sq();
        for _ in 1..50 {
            t14 = t14.sq();
        }
        let t15 = t14.mul(t13);
        let mut t16 = t15.sq();
        for _ in 1..100 {
            t16 = t16.sq();
        }
        let t17 = t16.mul(t15);
        let mut t18 = t17.sq();
        for _ in 1..50 {
            t18 = t18.sq();
        }
        let t19 = t18.mul(t13);
        let t20 = t19.sq().sq();
        t20.mul(self)
    }

    fn invert(self) -> Self {
        // (2^252 - 3) * 8 + 3 = 2^255 - 21 = p - 2.
        let p252m3 = self.pow22523();
        let z2 = self.sq();
        let z3 = z2.mul(self);
        p252m3.sq().sq().sq().mul(z3)
    }

    #[inline]
    fn is_zero(self) -> bool {
        ct_eq_bytes_32(&self.to_bytes(), &[0u8; 32])
    }

    #[inline]
    fn eq_mod_p(self, rhs: Self) -> bool {
        ct_eq_bytes_32(&self.to_bytes(), &rhs.to_bytes())
    }

    #[inline]
    fn ct_select(a: Self, b: Self, mask: u64) -> Self {
        Self([
            (a.0[0] & !mask) | (b.0[0] & mask),
            (a.0[1] & !mask) | (b.0[1] & mask),
            (a.0[2] & !mask) | (b.0[2] & mask),
            (a.0[3] & !mask) | (b.0[3] & mask),
            (a.0[4] & !mask) | (b.0[4] & mask),
        ])
    }
}

// ------------------------------------------------------------------ Edwards25519 Point

/// Projective point `(X:Y:Z)` representing `(X/Z, Y/Z)`.
#[derive(Clone, Copy)]
struct P2 {
    x: Fe,
    y: Fe,
    z: Fe,
}

/// Completed point `((X:Z), (Y:T))` representing `(X/Z, Y/T)`.
#[derive(Clone, Copy)]
struct P1P1 {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

/// Extended twisted Edwards point `(X:Y:Z:T)` with `T = X*Y/Z`.
#[derive(Clone, Copy)]
struct ExtPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

/// Cached point `(Y+X, Y-X, Z, 2*d*T)` for fast general addition/subtraction.
#[derive(Clone, Copy)]
struct Cached {
    ypx: Fe,
    ymx: Fe,
    z: Fe,
    t2d: Fe,
}

/// Affine precomputed point `(y+x, y-x, 2*d*x*y)` (`Z = 1`) for fast mixed addition.
#[derive(Clone, Copy)]
struct Precomp {
    ypx: Fe,
    ymx: Fe,
    xy2d: Fe,
}

impl Precomp {
    const IDENTITY: Self = Self {
        ypx: Fe::ONE,
        ymx: Fe::ONE,
        xy2d: Fe::ZERO,
    };

    #[inline]
    fn ct_select_from_16(table: &[Precomp; 16], idx: u64) -> Self {
        let mut acc = Self::IDENTITY;
        let mut i = 1u64;
        while i < 16 {
            let diff = i ^ idx;
            // `eq` is `u64::MAX` iff `i == idx`, else `0` (branchless).
            let eq = ((diff | diff.wrapping_neg()) >> 63).wrapping_sub(1);
            let p = table[i as usize];
            acc = Precomp {
                ypx: Fe::ct_select(acc.ypx, p.ypx, eq),
                ymx: Fe::ct_select(acc.ymx, p.ymx, eq),
                xy2d: Fe::ct_select(acc.xy2d, p.xy2d, eq),
            };
            i += 1;
        }
        acc
    }
}

// 4-tooth comb precomputed table:
// `BASE_COMB_TABLE[b0 + 2*b1 + 4*b2 + 8*b3] = b0*B + b1*(2^64*B) + b2*(2^128*B) + b3*(2^192*B)`.
const BASE_COMB_TABLE: [Precomp; 16] = [
    Precomp { ypx: Fe([0x0000000000001, 0x0000000000000, 0x0000000000000, 0x0000000000000, 0x0000000000000]), ymx: Fe([0x0000000000001, 0x0000000000000, 0x0000000000000, 0x0000000000000, 0x0000000000000]), xy2d: Fe([0x0000000000000, 0x0000000000000, 0x0000000000000, 0x0000000000000, 0x0000000000000]) },
    Precomp { ypx: Fe([0x493c6f58c3b85, 0x0df7181c325f7, 0x0f50b0b3e4cb7, 0x5329385a44c32, 0x07cf9d3a33d4b]), ymx: Fe([0x03905d740913e, 0x0ba2817d673a2, 0x23e2827f4e67c, 0x133d2e0c21a34, 0x44fd2f9298f81]), xy2d: Fe([0x11205877aaa68, 0x479955893d579, 0x50d66309b67a0, 0x2d42d0dbee5ee, 0x6f117b689f0c6]) },
    Precomp { ypx: Fe([0x265e777d1f515, 0x0f1f54c1e39a5, 0x2f01b95522646, 0x4fdd8db9dde6d, 0x654878cba97cc]), ymx: Fe([0x38ec78df6b0fe, 0x13caebea36a22, 0x5ebc6e54e5f6a, 0x32804903d0eb8, 0x2102fdba2b20d]), xy2d: Fe([0x6e405055ce6a1, 0x5024a35a532d3, 0x1f69054daf29d, 0x15d1d0d7a8bd5, 0x0ad725db29ecb]) },
    Precomp { ypx: Fe([0x5c585601e59e8, 0x56cc901cc000a, 0x11791321e4cd0, 0x7959f0a55687f, 0x26ead8e64813c]), ymx: Fe([0x5b8b69c8462a4, 0x0acfa639af96e, 0x04d0bd8b761bf, 0x797e68cb97644, 0x0975b5970fc12]), xy2d: Fe([0x72303da5ba743, 0x02a5e374dcc79, 0x1cd9f6812fe76, 0x2f5199bc86855, 0x534670479df6c]) },
    Precomp { ypx: Fe([0x304bfacad8ea2, 0x502917d108b07, 0x043176ca6dd0f, 0x5d5158f2c1d84, 0x2b5449e58eb3b]), ymx: Fe([0x27562eb3dbe47, 0x291d7b4170be7, 0x5d1ca67dfa8e1, 0x2a88061f298a2, 0x1304e9e71627d]), xy2d: Fe([0x014d26adc9cfe, 0x7f1691ba16f13, 0x5e71828f06eac, 0x349ed07f0fffc, 0x4468de2d7c2dd]) },
    Precomp { ypx: Fe([0x0278de3bc6748, 0x41a1641dee423, 0x1eec6639c7ff5, 0x6a6faa8df28e3, 0x26a13664d0543]), ymx: Fe([0x22d3b13a339ee, 0x20d9b12a5252a, 0x3d3c3c6154895, 0x2176ff51d6a56, 0x49d76bba79427]), xy2d: Fe([0x242338d56e61d, 0x0d86a2533429f, 0x6b6c6146474e5, 0x6e1123eabb6d3, 0x4e1fafe3a8fce]) },
    Precomp { ypx: Fe([0x7053d236a044c, 0x62771b0fc62bc, 0x486a0a0f376f2, 0x5d228ccb06969, 0x4e559a0f0fc5b]), ymx: Fe([0x0e8769c12701c, 0x14073876bffc0, 0x00bac6e577370, 0x18660b4a2a586, 0x727021d35f875]), xy2d: Fe([0x1040727df241e, 0x5565201a6d4ae, 0x29a6b7b7d17be, 0x00eff376dae30, 0x64fcb73007bbc]) },
    Precomp { ypx: Fe([0x758cc6fd390ca, 0x6a2e3531f871d, 0x10b597fbde195, 0x377c4285bc7e2, 0x6f34c66d6fd08]), ymx: Fe([0x3cbb43898dc04, 0x64860f6e4f27e, 0x0d260741e47fe, 0x7b6ebdec04b67, 0x0b598b8e8b849]), xy2d: Fe([0x7c18a0cc2f689, 0x0f6a539c54239, 0x02d6502044518, 0x364054de02360, 0x412128b0b1ac6]) },
    Precomp { ypx: Fe([0x5cc9dc80c1ac0, 0x683671486d4cd, 0x76f5f1a5e8173, 0x6d5d3f5f9df4a, 0x7da0b8f68d7e7]), ymx: Fe([0x02014385675a6, 0x6155fb53d1def, 0x37ea32e89927c, 0x059a668f5a82e, 0x46115aba1d4dc]), xy2d: Fe([0x71953c3b5da76, 0x6642233d37a81, 0x2c9658076b1bd, 0x5a581e63010ff, 0x5a5f887e83674]) },
    Precomp { ypx: Fe([0x560180ca2c1f4, 0x3798d1be80151, 0x0bd3a66057ac3, 0x2e06bf33d23dc, 0x45a02890607f1]), ymx: Fe([0x366d1fd41f184, 0x22039fc23dfde, 0x5429d362da528, 0x0dd259cf0af00, 0x4013f03d6ad35]), xy2d: Fe([0x282dc6ee065cc, 0x7a4495cc8d7a0, 0x2f3a1d0dae653, 0x727a9a74d6c7f, 0x482255c1d9f06]) },
    Precomp { ypx: Fe([0x3eacf71cef800, 0x099515fd76780, 0x0a711de40d9d5, 0x2311c1ff51435, 0x4e8593b0bc655]), ymx: Fe([0x6114aa3e5638c, 0x525389e41a25b, 0x62c4e8ee8a92a, 0x4a22b58694ebd, 0x6bb91a497b9b7]), xy2d: Fe([0x1e646c5e7d206, 0x1b24c7888a549, 0x6ad4a7ac4fbe7, 0x1cda855b67476, 0x20cf7d79b0ebe]) },
    Precomp { ypx: Fe([0x28f4e8ae75c48, 0x22880016c197a, 0x2f085c0f3780a, 0x4431b9ddce44c, 0x7c1188539f570]), ymx: Fe([0x4939df0fe7dca, 0x1f9752a39cfb6, 0x5f87477d43ae4, 0x34e84c5f30e1a, 0x0235623788994]), xy2d: Fe([0x6effae15a4c03, 0x2878ef1c0a41e, 0x267799cbd1c2a, 0x241bcfa8501fe, 0x38d20188d1061]) },
    Precomp { ypx: Fe([0x011ad0e6315df, 0x0bc55d652047d, 0x57561b02d9434, 0x6f75bdd07acd3, 0x043eedd45e1f4]), ymx: Fe([0x147f2c7073217, 0x33e75fa419ed8, 0x107e00b1946e4, 0x39f12c7edfeb8, 0x173c4fa94f450]), xy2d: Fe([0x1ea60928df9c4, 0x0c66e6ac5a7ae, 0x2554ac96df9e0, 0x2396cd828a651, 0x1e2a7024993cc]) },
    Precomp { ypx: Fe([0x20fbcd45c811f, 0x7b25d81006c03, 0x74901fc92def1, 0x593506573158b, 0x5fcb43ee06225]), ymx: Fe([0x509b93509fba4, 0x6c0ac636ea620, 0x100721c3636cd, 0x3b9cbef665d29, 0x044649f411b2e]), xy2d: Fe([0x524ad9598215f, 0x4d986cc518181, 0x05b73a86dfe40, 0x2c799c717aab8, 0x0c8a1bfa5cc0e]) },
    Precomp { ypx: Fe([0x703b5681d104c, 0x3224c7968b1bc, 0x395b18cf4bde9, 0x3655738860b8e, 0x6b857c7efcc3e]), ymx: Fe([0x256b48b2801c0, 0x5878801f88f3a, 0x4cee905fa7efa, 0x56553a8d58ea3, 0x09de2bf5dd418]), xy2d: Fe([0x10ff3eff0687f, 0x69e3c6f74477e, 0x5980d357aeba8, 0x165724f30930e, 0x5b466e2ac3b24]) },
    Precomp { ypx: Fe([0x6eb6747fbb842, 0x6ac102351626f, 0x7e32269e77d71, 0x7e12d15d3b7b8, 0x09952a563bc8f]), ymx: Fe([0x0cb4bdc7ef83c, 0x74bf27844d455, 0x1938e965ad71b, 0x797ea75f58d83, 0x409b4adce5c6c]), xy2d: Fe([0x53db9834350c4, 0x0b4bea0b6889a, 0x527fcbe24a64c, 0x6b27d917d512c, 0x69b968a704657]) },
];

// Odd multiples of basepoint B for width-5 wNAF verification: [1B, 3B, 5B, 7B, 9B, 11B, 13B, 15B].
const B_ODD_TABLE: [Precomp; 8] = [
    Precomp { ypx: Fe([0x493c6f58c3b85, 0x0df7181c325f7, 0x0f50b0b3e4cb7, 0x5329385a44c32, 0x07cf9d3a33d4b]), ymx: Fe([0x03905d740913e, 0x0ba2817d673a2, 0x23e2827f4e67c, 0x133d2e0c21a34, 0x44fd2f9298f81]), xy2d: Fe([0x11205877aaa68, 0x479955893d579, 0x50d66309b67a0, 0x2d42d0dbee5ee, 0x6f117b689f0c6]) },
    Precomp { ypx: Fe([0x5b0a84cee9730, 0x61d10c97155e4, 0x4059cc8096a10, 0x47a608da8014f, 0x7a164e1b9a80f]), ymx: Fe([0x11fe8a4fcd265, 0x7bcb8374faacc, 0x52f5af4ef4d4f, 0x5314098f98d10, 0x2ab91587555bd]), xy2d: Fe([0x6933f0dd0d889, 0x44386bb4c4295, 0x3cb6d3162508c, 0x26368b872a2c6, 0x5a2826af12b9b]) },
    Precomp { ypx: Fe([0x2bc4408a5bb33, 0x078ebdda05442, 0x2ffb112354123, 0x375ee8df5862d, 0x2945ccf146e20]), ymx: Fe([0x182c3a447d6ba, 0x22964e536eff2, 0x192821f540053, 0x2f9f19e788e5c, 0x154a7e73eb1b5]), xy2d: Fe([0x3dbf1812a8285, 0x0fa17ba3f9797, 0x6f69cb49c3820, 0x34d5a0db3858d, 0x43aabe696b3bb]) },
    Precomp { ypx: Fe([0x25cd0944ea3bf, 0x75673b81a4d63, 0x150b925d1c0d4, 0x13f38d9294114, 0x461bea69283c9]), ymx: Fe([0x72c9aaa3221b1, 0x267774474f74d, 0x064b0e9b28085, 0x3f04ef53b27c9, 0x1d6edd5d2e531]), xy2d: Fe([0x36dc801b8b3a2, 0x0e0a7d4935e30, 0x1deb7cecc0d7d, 0x053a94e20dd2c, 0x7a9fbb1c6a0f9]) },
    Precomp { ypx: Fe([0x6678aa6a8632f, 0x5ea3788d8b365, 0x21bd6d6994279, 0x7ace75919e4e3, 0x34b9ed338add7]), ymx: Fe([0x6217e039d8064, 0x6dea408337e6d, 0x57ac112628206, 0x647cb65e30473, 0x49c05a51fadc9]), xy2d: Fe([0x4e8bf9045af1b, 0x514e33a45e0d6, 0x7533c5b8bfe0f, 0x583557b7e14c9, 0x73c172021b008]) },
    Precomp { ypx: Fe([0x700848a802ade, 0x1e04605c4e5f7, 0x5c0d01b9767fb, 0x7d7889f42388b, 0x4275aae2546d8]), ymx: Fe([0x75b0249864348, 0x52ee11070262b, 0x237ae54fb5acd, 0x3bfd1d03aaab5, 0x18ab598029d5c]), xy2d: Fe([0x32cc5fd6089e9, 0x426505c949b05, 0x46a18880c7ad2, 0x4a4221888ccda, 0x3dc65522b53df]) },
    Precomp { ypx: Fe([0x0c222a2007f6d, 0x356b79bdb77ee, 0x41ee81efe12ce, 0x120a9bd07097d, 0x234fd7eec346f]), ymx: Fe([0x7013b327fbf93, 0x1336eeded6a0d, 0x2b565a2bbf3af, 0x253ce89591955, 0x0267882d17602]), xy2d: Fe([0x0a119732ea378, 0x63bf1ba8e2a6c, 0x69f94cc90df9a, 0x431d1779bfc48, 0x497ba6fdaa097]) },
    Precomp { ypx: Fe([0x6cc0313cfeaa0, 0x1a313848da499, 0x7cb534219230a, 0x39596dedefd60, 0x61e22917f12de]), ymx: Fe([0x3cd86468ccf0b, 0x48553221ac081, 0x6c9464b4e0a6e, 0x75fba84180403, 0x43b5cd4218d05]), xy2d: Fe([0x2762f9bd0b516, 0x1c6e7fbddcbb3, 0x75909c3ace2bd, 0x42101972d3ec9, 0x511d61210ae4d]) },
];

// 2*d mod p (used to build dynamic `Cached` tables for verification).
const D2: Fe = Fe([
    0x69b9426b2f159,
    0x35050762add7a,
    0x3cf44c0038052,
    0x6738cc7407977,
    0x2406d9dc56dff,
]);

impl P1P1 {
    #[inline]
    fn to_p2(self) -> P2 {
        P2 {
            x: self.x.mul(self.t),
            y: self.y.mul(self.z),
            z: self.z.mul(self.t),
        }
    }

    #[inline]
    fn to_p3(self) -> ExtPoint {
        ExtPoint {
            x: self.x.mul(self.t),
            y: self.y.mul(self.z),
            z: self.z.mul(self.t),
            t: self.x.mul(self.y),
        }
    }
}

impl P2 {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
    };

    /// Projective doubling (`ref10` `ge_p2_dbl`): 4S, 0M!
    #[inline]
    fn double_p1p1(self) -> P1P1 {
        let a = self.x.sq();
        let b = self.y.sq();
        let c = self.z.sq().double();
        let h = a.add(b);
        let e = self.x.add(self.y).sq().sub(h);
        let g = b.sub(a);
        let f = c.sub(g);
        P1P1 {
            x: e,
            y: h,
            z: g,
            t: f,
        }
    }
}

impl ExtPoint {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    #[inline]
    fn to_cached(self) -> Cached {
        Cached {
            ypx: self.y.add(self.x),
            ymx: self.y.sub(self.x),
            z: self.z,
            t2d: self.t.mul(D2),
        }
    }

    #[inline]
    fn double_p1p1(self) -> P1P1 {
        P2 {
            x: self.x,
            y: self.y,
            z: self.z,
        }
        .double_p1p1()
    }

    /// Mixed addition with affine `Precomp` (`Z = 1`): 3M!
    #[inline]
    fn madd(self, q: &Precomp) -> P1P1 {
        let ypx = self.y.add(self.x);
        let ymx = self.y.sub(self.x);
        let a = ymx.mul(q.ymx);
        let b = ypx.mul(q.ypx);
        let c = self.t.mul(q.xy2d);
        let d = self.z.double();
        P1P1 {
            x: b.sub(a),
            y: b.add(a),
            z: d.add(c),
            t: d.sub(c),
        }
    }

    /// Mixed subtraction with affine `Precomp` (`Z = 1`): 3M!
    #[inline]
    fn msub(self, q: &Precomp) -> P1P1 {
        let ypx = self.y.add(self.x);
        let ymx = self.y.sub(self.x);
        let a = ymx.mul(q.ypx);
        let b = ypx.mul(q.ymx);
        let c = self.t.mul(q.xy2d);
        let d = self.z.double();
        P1P1 {
            x: b.sub(a),
            y: b.add(a),
            z: d.sub(c),
            t: d.add(c),
        }
    }

    /// General addition with `Cached` point: 4M!
    #[inline]
    fn add_cached(self, q: &Cached) -> P1P1 {
        let ypx = self.y.add(self.x);
        let ymx = self.y.sub(self.x);
        let a = ymx.mul(q.ymx);
        let b = ypx.mul(q.ypx);
        let c = self.t.mul(q.t2d);
        let d = self.z.mul(q.z).double();
        P1P1 {
            x: b.sub(a),
            y: b.add(a),
            z: d.add(c),
            t: d.sub(c),
        }
    }

    /// General subtraction with `Cached` point: 4M!
    #[inline]
    fn sub_cached(self, q: &Cached) -> P1P1 {
        let ypx = self.y.add(self.x);
        let ymx = self.y.sub(self.x);
        let a = ymx.mul(q.ypx);
        let b = ypx.mul(q.ymx);
        let c = self.t.mul(q.t2d);
        let d = self.z.mul(q.z).double();
        P1P1 {
            x: b.sub(a),
            y: b.add(a),
            z: d.sub(c),
            t: d.add(c),
        }
    }

    /// Returns `true` iff `self` lies in the 8-torsion subgroup `E[8]` (`[8]P == IDENTITY`).
    fn is_small_order(self) -> bool {
        let p2 = self.double_p1p1().to_p2();
        let p4 = p2.double_p1p1().to_p2();
        let p8 = p4.double_p1p1().to_p2();
        p8.x.is_zero() && p8.y.eq_mod_p(p8.z)
    }

    /// Constant-time fixed-base scalar multiplication `[scalar]B` using a 4-tooth comb.
    /// Executes exactly 64 iterations of `(dbl + ct_select(16) + madd)` with zero secret branches.
    fn scalar_mul_base_ct(scalar_le: &[u8; 32]) -> Self {
        let mut w = [0u64; 4];
        let mut k = 0;
        while k < 4 {
            let off = k * 8;
            w[k] = u64::from_le_bytes([
                scalar_le[off],
                scalar_le[off + 1],
                scalar_le[off + 2],
                scalar_le[off + 3],
                scalar_le[off + 4],
                scalar_le[off + 5],
                scalar_le[off + 6],
                scalar_le[off + 7],
            ]);
            k += 1;
        }

        let mut acc = P2::IDENTITY;
        let mut bit = 63usize;
        loop {
            let idx = ((w[0] >> bit) & 1)
                | (((w[1] >> bit) & 1) << 1)
                | (((w[2] >> bit) & 1) << 2)
                | (((w[3] >> bit) & 1) << 3);
            let p = Precomp::ct_select_from_16(&BASE_COMB_TABLE, idx);
            let p3 = acc.double_p1p1().to_p3();
            let sum = p3.madd(&p);
            if bit == 0 {
                return sum.to_p3();
            }
            acc = sum.to_p2();
            bit -= 1;
        }
    }

    fn to_bytes(self) -> [u8; 32] {
        let z_inv = self.z.invert();
        let x = self.x.mul(z_inv);
        let y = self.y.mul(z_inv);
        let mut out = y.to_bytes();
        let x_bytes = x.to_bytes();
        out[31] |= (x_bytes[0] & 1) << 7;
        out
    }

    fn from_bytes(bytes: &[u8; 32]) -> Option<Self> {
        let x_0 = (bytes[31] >> 7) & 1;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7f;

        // Check canonical y < p.
        let y = Fe::from_bytes_masked(&y_bytes);
        if !ct_eq_bytes_32(&y.to_bytes(), &y_bytes) {
            return None;
        }

        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = Fe::D.mul(y2).add(Fe::ONE);
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let uv7 = u.mul(v7);
        let mut x = u.mul(v3).mul(uv7.pow22523());

        let vx2 = v.mul(x.sq());
        if !vx2.eq_mod_p(u) {
            x = x.mul(Fe::SQRT_M1);
            if !v.mul(x.sq()).eq_mod_p(u) {
                return None;
            }
        }

        let x_canon = x.to_bytes();
        if ct_eq_bytes_32(&x_canon, &[0u8; 32]) && x_0 == 1 {
            return None;
        }
        if (x_canon[0] & 1) != x_0 {
            x = x.neg();
        }
        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }

    fn eq_point(self, rhs: Self) -> bool {
        // Compare X1*Z2 == X2*Z1 and Y1*Z2 == Y2*Z1 without inversion.
        self.x.mul(rhs.z).eq_mod_p(rhs.x.mul(self.z))
            && self.y.mul(rhs.z).eq_mod_p(rhs.y.mul(self.z))
    }
}

/// Computes width-5 signed non-adjacent form (wNAF5) digits in `{-15, -13, ..., -1, 0, 1, ..., 13, 15}`.
/// Variable-time: used ONLY on public inputs (`s`, `k`) during signature verification.
fn to_wnaf5(scalar_le: &[u8; 32]) -> [i8; 257] {
    let mut bits = [0u8; 257];
    let mut i = 0;
    while i < 256 {
        bits[i] = (scalar_le[i / 8] >> (i % 8)) & 1;
        i += 1;
    }

    let mut naf = [0i8; 257];
    let mut i = 0;
    while i < 257 {
        if bits[i] == 0 {
            i += 1;
            continue;
        }
        let mut w = 0i32;
        let mut j = 0;
        while j < 5 {
            if i + j < 257 && bits[i + j] != 0 {
                w += 1 << j;
            }
            j += 1;
        }
        if w >= 16 {
            w -= 32;
            let mut k = i + 5;
            while k < 257 && bits[k] == 1 {
                bits[k] = 0;
                k += 1;
            }
            if k < 257 {
                bits[k] = 1;
            }
        }
        naf[i] = w as i8;
        i += 5;
    }
    naf
}

/// Variable-time Straus/Shamir double-scalar multiplication returning `[s]B - [k]A`.
/// Used exclusively during verification on public inputs.
fn double_scalar_mul_sub_vartime(s: &[u8; 32], k: &[u8; 32], a: ExtPoint) -> ExtPoint {
    let s_naf = to_wnaf5(s);
    let k_naf = to_wnaf5(k);

    // Precompute odd multiples of A: [1A, 3A, 5A, 7A, 9A, 11A, 13A, 15A].
    let a2 = a.double_p1p1().to_p3().to_cached();
    let mut a_odd = [a.to_cached(); 8];
    let mut prev = a;
    let mut idx = 1;
    while idx < 8 {
        prev = prev.add_cached(&a2).to_p3();
        a_odd[idx] = prev.to_cached();
        idx += 1;
    }

    let mut top = 256isize;
    while top >= 0 && s_naf[top as usize] == 0 && k_naf[top as usize] == 0 {
        top -= 1;
    }
    if top < 0 {
        return ExtPoint::IDENTITY;
    }

    // Initialize accumulator directly from the highest nonzero digit position `top`.
    let mut acc_p2 = {
        let sd = s_naf[top as usize];
        let kd = k_naf[top as usize];
        let mut t = ExtPoint::IDENTITY;
        let mut r_opt = None;
        if sd > 0 {
            let r = t.madd(&B_ODD_TABLE[(sd as usize) / 2]);
            if kd != 0 {
                t = r.to_p3();
            } else {
                r_opt = Some(r);
            }
        } else if sd < 0 {
            let r = t.msub(&B_ODD_TABLE[((-sd) as usize) / 2]);
            if kd != 0 {
                t = r.to_p3();
            } else {
                r_opt = Some(r);
            }
        }
        let r = if let Some(r) = r_opt {
            r
        } else if kd > 0 {
            t.sub_cached(&a_odd[(kd as usize) / 2])
        } else {
            t.add_cached(&a_odd[((-kd) as usize) / 2])
        };
        if top == 0 {
            return r.to_p3();
        }
        r.to_p2()
    };

    let mut i = top - 1;
    loop {
        let sd = s_naf[i as usize];
        let kd = k_naf[i as usize];
        let doubled = acc_p2.double_p1p1();
        let r = if sd == 0 && kd == 0 {
            doubled
        } else {
            let mut t = doubled.to_p3();
            let mut r_opt = None;
            if sd > 0 {
                let rr = t.madd(&B_ODD_TABLE[(sd as usize) / 2]);
                if kd != 0 {
                    t = rr.to_p3();
                } else {
                    r_opt = Some(rr);
                }
            } else if sd < 0 {
                let rr = t.msub(&B_ODD_TABLE[((-sd) as usize) / 2]);
                if kd != 0 {
                    t = rr.to_p3();
                } else {
                    r_opt = Some(rr);
                }
            }
            if let Some(rr) = r_opt {
                rr
            } else if kd > 0 {
                t.sub_cached(&a_odd[(kd as usize) / 2])
            } else {
                t.add_cached(&a_odd[((-kd) as usize) / 2])
            }
        };
        if i == 0 {
            return r.to_p3();
        }
        acc_p2 = r.to_p2();
        i -= 1;
    }
}

// ------------------------------------------------------------------ Scalar mod l

// l = 2^252 + 27742317777372353535851937790883648493 (little-endian u64 limbs)
const L_LIMBS: [u64; 4] = [
    0x5812631a5cf5d3ed,
    0x14def9dea2f79cd6,
    0x0000000000000000,
    0x1000000000000000,
];

// c = l - 2^252 (< 2^125)
const L_LOW: [u64; 2] = [0x5812631a5cf5d3ed, 0x14def9dea2f79cd6];

// Barrett reciprocal floor(2^512 / l) (260 bits, little-endian u64 limbs)
const BARRETT_MU: [u64; 5] = [
    0xed9ce5a30a2c131b,
    0x2106215d086329a7,
    0xffffffffffffffeb,
    0xffffffffffffffff,
    0x000000000000000f,
];

/// Constant-time subtraction `a - b`, returning `(diff, borrow)` with `borrow ∈ {0, 1}`.
#[inline]
fn sub_4_limbs(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], u64) {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    let mut i = 0;
    while i < 4 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = (b1 as u64) | (b2 as u64);
        i += 1;
    }
    (out, borrow)
}

/// Constant-time 512-bit reduction mod `l` via Barrett reduction.
/// Proof: for `u = floor(2^512 / l)` and any `0 <= x < 2^512`, `q = floor(x*u / 2^512)`
/// satisfies `0 <= x - q*l < 2*l < 2^254 < 2^256`. Thus computing `r = (x - q*l) mod 2^256`
/// followed by one branchless conditional subtraction of `l` is exact for every input.
fn reduce_512_mod_l(input: &[u8; 64]) -> [u8; 32] {
    let mut x = [0u64; 8];
    let mut i = 0;
    while i < 8 {
        let off = i * 8;
        x[i] = u64::from_le_bytes([
            input[off],
            input[off + 1],
            input[off + 2],
            input[off + 3],
            input[off + 4],
            input[off + 5],
            input[off + 6],
            input[off + 7],
        ]);
        i += 1;
    }

    // Full 8x5 multiply `x * BARRETT_MU` -> `prod` (13 limbs). Only `prod[8..12]` are needed for `q`.
    let mut prod = [0u64; 13];
    let mut i = 0;
    while i < 8 {
        let mut carry = 0u128;
        let xi = x[i] as u128;
        let mut j = 0;
        while j < 5 {
            let cur = (prod[i + j] as u128) + xi * (BARRETT_MU[j] as u128) + carry;
            prod[i + j] = cur as u64;
            carry = cur >> 64;
            j += 1;
        }
        let mut k = i + 5;
        while carry != 0 && k < 13 {
            let cur = (prod[k] as u128) + carry;
            prod[k] = cur as u64;
            carry = cur >> 64;
            k += 1;
        }
        i += 1;
    }

    // q = prod >> 512; we only need low 4 limbs of q to compute `q * l mod 2^256`.
    let q0 = prod[8];
    let q1 = prod[9];
    let q2 = prod[10];
    let q3 = prod[11];

    // ql = q * l mod 2^256 = (q << 252) + q * L_LOW (mod 2^256).
    let mut ql = [0u64; 4];
    let c0 = L_LOW[0] as u128;
    let c1 = L_LOW[1] as u128;
    let qs = [q0 as u128, q1 as u128, q2 as u128, q3 as u128];

    // Accumulate q * c0.
    let mut carry = 0u128;
    let mut i = 0;
    while i < 4 {
        let cur = qs[i] * c0 + carry;
        ql[i] = cur as u64;
        carry = cur >> 64;
        i += 1;
    }
    // Accumulate (q * c1) << 64.
    let mut carry = 0u128;
    let mut i = 0;
    while i < 3 {
        let cur = (ql[i + 1] as u128) + qs[i] * c1 + carry;
        ql[i + 1] = cur as u64;
        carry = cur >> 64;
        i += 1;
    }
    // Add (q << 252) mod 2^256 = q0 << 60 into limb 3.
    ql[3] = ql[3].wrapping_add(q0 << 60);

    // r = (x - ql) mod 2^256; guaranteed 0 <= r < 2*l.
    let (r, _) = sub_4_limbs([x[0], x[1], x[2], x[3]], ql);

    // Branchless conditional subtraction: if r >= l (borrow == 0), select r - l; else select r.
    let (r_sub, borrow) = sub_4_limbs(r, L_LIMBS);
    let mask = borrow.wrapping_sub(1); // u64::MAX if borrow == 0 else 0
    let final_limbs = [
        (r[0] & !mask) | (r_sub[0] & mask),
        (r[1] & !mask) | (r_sub[1] & mask),
        (r[2] & !mask) | (r_sub[2] & mask),
        (r[3] & !mask) | (r_sub[3] & mask),
    ];

    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&final_limbs[i].to_le_bytes());
        i += 1;
    }
    out
}

#[inline]
fn scalar_is_canonical(s: &[u8; 32]) -> bool {
    let mut limbs = [0u64; 4];
    let mut i = 0;
    while i < 4 {
        let off = i * 8;
        limbs[i] = u64::from_le_bytes([
            s[off], s[off + 1], s[off + 2], s[off + 3],
            s[off + 4], s[off + 5], s[off + 6], s[off + 7],
        ]);
        i += 1;
    }
    let (_, borrow) = sub_4_limbs(limbs, L_LIMBS);
    borrow == 1
}

fn scalar_mul_add_mod_l(a: &[u8; 32], b: &[u8; 32], c: &[u8; 32]) -> [u8; 32] {
    let mut al = [0u64; 4];
    let mut bl = [0u64; 4];
    let mut cl = [0u64; 4];
    let mut i = 0;
    while i < 4 {
        let off = i * 8;
        al[i] = u64::from_le_bytes([
            a[off], a[off + 1], a[off + 2], a[off + 3],
            a[off + 4], a[off + 5], a[off + 6], a[off + 7],
        ]);
        bl[i] = u64::from_le_bytes([
            b[off], b[off + 1], b[off + 2], b[off + 3],
            b[off + 4], b[off + 5], b[off + 6], b[off + 7],
        ]);
        cl[i] = u64::from_le_bytes([
            c[off], c[off + 1], c[off + 2], c[off + 3],
            c[off + 4], c[off + 5], c[off + 6], c[off + 7],
        ]);
        i += 1;
    }

    let mut prod = [0u64; 8];
    let mut i = 0;
    while i < 4 {
        let mut carry: u128 = 0;
        let ai = al[i] as u128;
        let mut j = 0;
        while j < 4 {
            let cur = (prod[i + j] as u128) + ai * (bl[j] as u128) + carry;
            prod[i + j] = cur as u64;
            carry = cur >> 64;
            j += 1;
        }
        prod[i + 4] = (prod[i + 4] as u128 + carry) as u64;
        i += 1;
    }

    let mut carry: u128 = 0;
    let mut i = 0;
    while i < 4 {
        let cur = (prod[i] as u128) + (cl[i] as u128) + carry;
        prod[i] = cur as u64;
        carry = cur >> 64;
        i += 1;
    }
    let mut i = 4;
    while i < 8 {
        let cur = (prod[i] as u128) + carry;
        prod[i] = cur as u64;
        carry = cur >> 64;
        i += 1;
    }

    let mut buf = [0u8; 64];
    let mut i = 0;
    while i < 8 {
        buf[i * 8..i * 8 + 8].copy_from_slice(&prod[i].to_le_bytes());
        i += 1;
    }
    reduce_512_mod_l(&buf)
}

#[inline]
fn clamp_scalar(mut s: [u8; 32]) -> [u8; 32] {
    s[0] &= 248;
    s[31] &= 127;
    s[31] |= 64;
    s
}

/// Derives the 32-byte Ed25519 public key from a 32-byte private seed (RFC 8032 §5.1.5).
pub fn public_key_from_seed(seed: &[u8; 32]) -> [u8; 32] {
    let h = sha512_parts(&[seed]);
    let mut a = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    let a = clamp_scalar(a);
    ExtPoint::scalar_mul_base_ct(&a).to_bytes()
}

/// Signs `message` with a 32-byte Ed25519 private seed (RFC 8032 §5.1.6).
pub fn sign(seed: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let h = sha512_parts(&[seed]);
    let mut a = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    let a = clamp_scalar(a);
    let prefix = &h[32..64];
    let pk = ExtPoint::scalar_mul_base_ct(&a).to_bytes();

    let r_hash = sha512_parts(&[prefix, message]);
    let r = reduce_512_mod_l(&r_hash);
    let r_point = ExtPoint::scalar_mul_base_ct(&r).to_bytes();

    let k_hash = sha512_parts(&[&r_point, &pk, message]);
    let k = reduce_512_mod_l(&k_hash);
    let s = scalar_mul_add_mod_l(&k, &a, &r);

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_point);
    sig[32..64].copy_from_slice(&s);
    sig
}

/// Verifies an Ed25519 signature per RFC 8032 §5.1.7 with strict malleability hardening:
/// canonical `S < l`, canonical `A`/`R` (`y < p`, no negative zero), non-small-order `A`/`R`,
/// and cofactorless check `[S]B - [k]A == R`.
pub fn verify(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> Result<(), SomaError> {
    let mut r_bytes = [0u8; 32];
    let mut s_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    s_bytes.copy_from_slice(&signature[32..64]);

    if !scalar_is_canonical(&s_bytes) {
        return Err(SomaError::SignatureError(String::from(
            "non-canonical Ed25519 scalar S",
        )));
    }
    let a_point = ExtPoint::from_bytes(public_key)
        .ok_or_else(|| SomaError::SignatureError(String::from("invalid Ed25519 public key")))?;
    if a_point.is_small_order() {
        return Err(SomaError::SignatureError(String::from(
            "small-order Ed25519 public key",
        )));
    }
    let r_point = ExtPoint::from_bytes(&r_bytes)
        .ok_or_else(|| SomaError::SignatureError(String::from("invalid Ed25519 signature R")))?;
    if r_point.is_small_order() {
        return Err(SomaError::SignatureError(String::from(
            "small-order Ed25519 signature R",
        )));
    }

    let k_hash = sha512_parts(&[&r_bytes, public_key, message]);
    let k = reduce_512_mod_l(&k_hash);

    let check = double_scalar_mul_sub_vartime(&s_bytes, &k, a_point);
    if check.eq_point(r_point) {
        Ok(())
    } else {
        Err(SomaError::SignatureError(String::from(
            "Ed25519 signature verification failed",
        )))
    }
}
