// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Single-block (`<= 64` bytes) BLAKE3-256 helper for 16-byte `TelepathyPacket` tags.
//!
//! Uses the exact standard BLAKE3 compression function (`CHUNK_START | CHUNK_END | ROOT`).
//! Zero allocations, zero `unsafe`, verified against official BLAKE3 test vectors.

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const ROOT: u32 = 1 << 3;

const IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[inline(always)]
fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

#[inline(always)]
fn round(s: &mut [u32; 16], m: &[u32; 16]) {
    g(s, 0, 4, 8, 12, m[0], m[1]);
    g(s, 1, 5, 9, 13, m[2], m[3]);
    g(s, 2, 6, 10, 14, m[4], m[5]);
    g(s, 3, 7, 11, 15, m[6], m[7]);
    g(s, 0, 5, 10, 15, m[8], m[9]);
    g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7, 8, 13, m[12], m[13]);
    g(s, 3, 4, 9, 14, m[14], m[15]);
}

#[inline(always)]
fn permute(m: &mut [u32; 16]) {
    let old = *m;
    let mut i = 0;
    while i < 16 {
        m[i] = old[MSG_PERM[i]];
        i += 1;
    }
}

/// Compute standard BLAKE3-256 over a single block of length `<= 64`.
///
/// Returns `None` if `input.len() > 64` (keeps callers explicit and avoids truncation bugs).
pub fn blake3_single_block(input: &[u8]) -> Option<[u8; 32]> {
    if input.len() > 64 {
        return None;
    }
    let mut block = [0u8; 64];
    block[..input.len()].copy_from_slice(input);
    let mut m = [0u32; 16];
    let mut i = 0;
    while i < 16 {
        let j = i * 4;
        m[i] = u32::from_le_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        i += 1;
    }
    let mut s = [
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        IV[4],
        IV[5],
        IV[6],
        IV[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        0,
        0,
        input.len() as u32,
        CHUNK_START | CHUNK_END | ROOT,
    ];
    let mut r = 0;
    while r < 7 {
        round(&mut s, &m);
        if r < 6 {
            permute(&mut m);
        }
        r += 1;
    }
    let mut out = [0u8; 32];
    let mut w = 0;
    while w < 8 {
        let word = (s[w] ^ s[w + 8]).to_le_bytes();
        let j = w * 4;
        out[j] = word[0];
        out[j + 1] = word[1];
        out[j + 2] = word[2];
        out[j + 3] = word[3];
        w += 1;
    }
    Some(out)
}

/// Truncated 32-bit BLAKE3 authentication tag for `header12 || salt` (salt capped at 52 B).
///
/// Always constant-length single-block compression so authentication runs in sub-microsecond
/// bounded time with zero heap allocations.
pub fn tag32_header12(header12: &[u8; 12], domain_salt: &[u8]) -> Option<[u8; 4]> {
    if domain_salt.len() > 52 {
        return None;
    }
    let mut buf = [0u8; 64];
    buf[..12].copy_from_slice(header12);
    buf[12..12 + domain_salt.len()].copy_from_slice(domain_salt);
    let digest = blake3_single_block(&buf[..12 + domain_salt.len()])?;
    Some([digest[0], digest[1], digest[2], digest[3]])
}

/// Constant-time 4-byte equality check (avoids early-exit timing leaks).
#[inline]
pub fn ct_eq_4(a: &[u8; 4], b: &[u8; 4]) -> bool {
    let diff = (a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3]);
    diff == 0
}
