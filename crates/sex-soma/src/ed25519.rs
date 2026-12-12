// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust `#![no_std]` (`#![forbid(unsafe_code)]`) SHA-512 + Ed25519
//! (RFC 8032) and `soma-contract` v0.1 signing preimage builder.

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
        while !slice.is_empty() {
            let want = 128 - buf_len;
            let take = slice.len().min(want);
            buf[buf_len..buf_len + take].copy_from_slice(&slice[..take]);
            buf_len += take;
            slice = &slice[take..];
            if buf_len == 128 {
                sha512_compress(&mut h, &buf);
                buf_len = 0;
            }
        }
    }

    buf[buf_len] = 0x80;
    buf_len += 1;
    if buf_len > 112 {
        for b in &mut buf[buf_len..128] {
            *b = 0;
        }
        sha512_compress(&mut h, &buf);
        buf_len = 0;
    }
    for b in &mut buf[buf_len..112] {
        *b = 0;
    }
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

    // 2*d mod p (used in point addition)
    const D2: Self = Self([
        0x69b9426b2f159,
        0x35050762add7a,
        0x3cf44c0038052,
        0x6738cc7407977,
        0x2406d9dc56dff,
    ]);

    // sqrt(-1) mod p
    const SQRT_M1: Self = Self([
        0x61b274a0ea0b0,
        0x0d5a5fc8f189d,
        0x7ef5e9cbd0c60,
        0x78595a6804c9e,
        0x2b8324804fc1d,
    ]);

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
        h[1] = (u64::from_le_bytes([s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13]]) >> 3) & MASK51;
        h[2] = (u64::from_le_bytes([s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19]]) >> 6) & MASK51;
        h[3] = (u64::from_le_bytes([s[19], s[20], s[21], s[22], s[23], s[24], s[25], s[26]]) >> 1) & MASK51;
        h[4] = (u64::from_le_bytes([s[25], s[26], s[27], s[28], s[29], s[30], s[31], 0]) >> 4) & MASK51;
        Self::reduce(h)
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut h = Self::reduce(self.0).0;
        // One more carry pass to guarantee h[i] < 2^51.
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

    fn add(self, rhs: Self) -> Self {
        Self::reduce([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    fn sub(self, rhs: Self) -> Self {
        let a = Self::reduce(self.0).0;
        let b = Self::reduce(rhs.0).0;
        Self::reduce([
            a[0] + (Self::P[0] << 1) - b[0],
            a[1] + (Self::P[1] << 1) - b[1],
            a[2] + (Self::P[2] << 1) - b[2],
            a[3] + (Self::P[3] << 1) - b[3],
            a[4] + (Self::P[4] << 1) - b[4],
        ])
    }

    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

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

    fn sq(self) -> Self {
        self.mul(self)
    }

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
        // z^(p - 2) = z^(2^255 - 21) = (z^(2^252 - 3))^8 * z^3? Wait:
        // (2^252 - 3) * 2^3 + 3 = 2^255 - 24 + 3 = 2^255 - 21 = p - 2. Exact!
        let p252m3 = self.pow22523();
        let z2 = self.sq();
        let z3 = z2.mul(self);
        p252m3.sq().sq().sq().mul(z3)
    }

    fn eq_mod_p(self, rhs: Self) -> bool {
        self.to_bytes() == rhs.to_bytes()
    }
}

// ------------------------------------------------------------------ Edwards25519 Point

#[derive(Clone, Copy)]
struct ExtPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl ExtPoint {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    fn basepoint() -> Self {
        // Bx = 15112221349535400772501151409588531511454012693041857206046113283949847762202
        let x = Fe([
            0x62d608f25d51a,
            0x412a4b4f6592a,
            0x75b7171a4b31d,
            0x1ff60527118fe,
            0x216936d3cd6e5,
        ]);
        // By = 4/5 mod p
        let y = Fe([
            0x6666666666658,
            0x4cccccccccccc,
            0x1999999999999,
            0x3333333333333,
            0x6666666666666,
        ]);
        Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        }
    }

    fn add(self, q: Self) -> Self {
        // Unified addition in extended twisted Edwards coordinates (a = -1).
        let a = self.y.sub(self.x).mul(q.y.sub(q.x));
        let b = self.y.add(self.x).mul(q.y.add(q.x));
        let c = self.t.mul(Fe::D2).mul(q.t);
        let d = self.z.mul(q.z);
        let d2 = d.add(d);
        let e = b.sub(a);
        let f = d2.sub(c);
        let g = d2.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn double(self) -> Self {
        self.add(self)
    }

    fn scalar_mul(self, scalar_le: &[u8; 32]) -> Self {
        let mut acc = Self::IDENTITY;
        for byte_idx in (0..32).rev() {
            let byte = scalar_le[byte_idx];
            for bit in (0..8).rev() {
                acc = acc.double();
                if ((byte >> bit) & 1) == 1 {
                    acc = acc.add(self);
                }
            }
        }
        acc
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
        if y.to_bytes() != y_bytes {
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
        if x_canon == [0u8; 32] && x_0 == 1 {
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
        // Compare X1*Z2 == X2*Z1 and Y1*Z2 == Y2*Z1.
        self.x.mul(rhs.z).eq_mod_p(rhs.x.mul(self.z))
            && self.y.mul(rhs.z).eq_mod_p(rhs.y.mul(self.z))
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

fn bigint_cmp(a: &[u64; 9], b: &[u64; 9]) -> core::cmp::Ordering {
    for i in (0..9).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    core::cmp::Ordering::Equal
}

fn bigint_sub_assign(a: &mut [u64; 9], b: &[u64; 9]) {
    let mut borrow: u128 = 0;
    for i in 0..9 {
        let ai = a[i] as u128;
        let bi = b[i] as u128 + borrow;
        if ai >= bi {
            a[i] = (ai - bi) as u64;
            borrow = 0;
        } else {
            a[i] = ((1u128 << 64) + ai - bi) as u64;
            borrow = 1;
        }
    }
}

fn shift_left_l(shift: usize) -> [u64; 9] {
    let mut out = [0u64; 9];
    let word_shift = shift / 64;
    let bit_shift = shift % 64;
    for i in 0..4 {
        if i + word_shift < 9 {
            out[i + word_shift] |= L_LIMBS[i] << bit_shift;
        }
        if bit_shift > 0 && i + word_shift + 1 < 9 {
            out[i + word_shift + 1] |= L_LIMBS[i] >> (64 - bit_shift);
        }
    }
    out
}

fn reduce_512_mod_l(input: &[u8; 64]) -> [u8; 32] {
    let mut acc = [0u64; 9];
    for i in 0..8 {
        let off = i * 8;
        acc[i] = u64::from_le_bytes([
            input[off],
            input[off + 1],
            input[off + 2],
            input[off + 3],
            input[off + 4],
            input[off + 5],
            input[off + 6],
            input[off + 7],
        ]);
    }
    for shift in (0..=260).rev() {
        let shifted = shift_left_l(shift);
        if bigint_cmp(&acc, &shifted) != core::cmp::Ordering::Less {
            bigint_sub_assign(&mut acc, &shifted);
        }
    }
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&acc[i].to_le_bytes());
    }
    out
}

fn scalar_is_canonical(s: &[u8; 32]) -> bool {
    let mut acc = [0u64; 9];
    let mut l_pad = [0u64; 9];
    for i in 0..4 {
        let off = i * 8;
        acc[i] = u64::from_le_bytes([
            s[off], s[off + 1], s[off + 2], s[off + 3],
            s[off + 4], s[off + 5], s[off + 6], s[off + 7],
        ]);
        l_pad[i] = L_LIMBS[i];
    }
    bigint_cmp(&acc, &l_pad) == core::cmp::Ordering::Less
}

fn scalar_mul_add_mod_l(a: &[u8; 32], b: &[u8; 32], c: &[u8; 32]) -> [u8; 32] {
    let mut al = [0u64; 4];
    let mut bl = [0u64; 4];
    let mut cl = [0u64; 4];
    for i in 0..4 {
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
    }

    let mut prod = [0u64; 8];
    for i in 0..4 {
        let mut carry: u128 = 0;
        for j in 0..4 {
            let cur = (prod[i + j] as u128) + (al[i] as u128) * (bl[j] as u128) + carry;
            prod[i + j] = cur as u64;
            carry = cur >> 64;
        }
        prod[i + 4] = (prod[i + 4] as u128 + carry) as u64;
    }

    let mut carry: u128 = 0;
    for i in 0..4 {
        let cur = (prod[i] as u128) + (cl[i] as u128) + carry;
        prod[i] = cur as u64;
        carry = cur >> 64;
    }
    for word in &mut prod[4..8] {
        let cur = (*word as u128) + carry;
        *word = cur as u64;
        carry = cur >> 64;
    }

    let mut buf = [0u8; 64];
    for i in 0..8 {
        buf[i * 8..i * 8 + 8].copy_from_slice(&prod[i].to_le_bytes());
    }
    reduce_512_mod_l(&buf)
}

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
    ExtPoint::basepoint().scalar_mul(&a).to_bytes()
}

/// Signs `message` with a 32-byte Ed25519 private seed (RFC 8032 §5.1.6).
pub fn sign(seed: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let h = sha512_parts(&[seed]);
    let mut a = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    let a = clamp_scalar(a);
    let prefix = &h[32..64];
    let pk = ExtPoint::basepoint().scalar_mul(&a).to_bytes();

    let r_hash = sha512_parts(&[prefix, message]);
    let r = reduce_512_mod_l(&r_hash);
    let r_point = ExtPoint::basepoint().scalar_mul(&r).to_bytes();

    let k_hash = sha512_parts(&[&r_point, &pk, message]);
    let k = reduce_512_mod_l(&k_hash);
    let s = scalar_mul_add_mod_l(&k, &a, &r);

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_point);
    sig[32..64].copy_from_slice(&s);
    sig
}

/// Verifies an Ed25519 signature per RFC 8032 §5.1.7 (strict canonical `S < l`, `A`, `R`).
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
    let r_point = ExtPoint::from_bytes(&r_bytes)
        .ok_or_else(|| SomaError::SignatureError(String::from("invalid Ed25519 signature R")))?;

    let k_hash = sha512_parts(&[&r_bytes, public_key, message]);
    let k = reduce_512_mod_l(&k_hash);

    let sb = ExtPoint::basepoint().scalar_mul(&s_bytes);
    let rhs = r_point.add(a_point.scalar_mul(&k));
    if sb.eq_point(rhs) {
        Ok(())
    } else {
        Err(SomaError::SignatureError(String::from(
            "Ed25519 signature verification failed",
        )))
    }
}
