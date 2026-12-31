// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]`, `#![forbid(unsafe_code)]` content hashing primitives for Burlesque.
//!
//! Provides:
//! - Standard **BLAKE3-256** cryptographic hashing ([`Blake3Hasher`], [`blake3_hash`])
//!   for crash-safe CoW slide journal integrity and content addressing, using
//!   compile-time unrolled rounds and 4-way SIMD-vectorized Merkle chunk compression.
//! - Fast **FNV-1a 64-bit** hashing ([`Fnv1a64Hasher`], [`fnv1a_64`]) for 64-byte
//!   zero-copy frame descriptors and O(1) change detection.
//! - Paired [`ContentDigest`] combining both digests for fast comparison plus
//!   cryptographic collision resistance.

use core::fmt;

/// FNV-1a 64-bit offset basis (`0xcbf29ce484222325`).
pub const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime (`0x00000100000001b3`).
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

const fn pow_u64(mut base: u64, mut exp: u32) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc.wrapping_mul(base);
        }
        base = base.wrapping_mul(base);
        exp >>= 1;
    }
    acc
}

/// `FNV1A_64_PRIME^8 mod 2^64` for collapsing 8 consecutive zero bytes in 1 multiply.
const FNV_PRIME_POW8: u64 = pow_u64(FNV1A_64_PRIME, 8);
/// `FNV1A_64_PRIME^16 mod 2^64` for collapsing 4 consecutive zero `u32` words (16 bytes) in 1 multiply.
const FNV_PRIME_POW16: u64 = pow_u64(FNV1A_64_PRIME, 16);

/// Streaming FNV-1a 64-bit hasher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fnv1a64Hasher {
    state: u64,
}

impl Fnv1a64Hasher {
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: FNV1A_64_OFFSET_BASIS,
        }
    }

    #[inline(always)]
    fn step_byte(h: u64, b: u8) -> u64 {
        (h ^ (b as u64)).wrapping_mul(FNV1A_64_PRIME)
    }

    #[inline(always)]
    fn step_u32_le(mut h: u64, w: u32) -> u64 {
        h = Self::step_byte(h, w as u8);
        h = Self::step_byte(h, (w >> 8) as u8);
        h = Self::step_byte(h, (w >> 16) as u8);
        Self::step_byte(h, (w >> 24) as u8)
    }

    #[inline]
    pub fn update(&mut self, bytes: &[u8]) {
        let mut h = self.state;
        let mut chunks = bytes.chunks_exact(8);
        for c in chunks.by_ref() {
            let w0 = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let w1 = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
            if (w0 | w1) == 0 {
                h = h.wrapping_mul(FNV_PRIME_POW8);
            } else {
                h = Self::step_u32_le(h, w0);
                h = Self::step_u32_le(h, w1);
            }
        }
        for &b in chunks.remainder() {
            h = Self::step_byte(h, b);
        }
        self.state = h;
    }

    #[inline]
    pub fn update_u32_slice(&mut self, words: &[u32]) {
        let mut h = self.state;
        let mut chunks = words.chunks_exact(4);
        for c in chunks.by_ref() {
            if (c[0] | c[1] | c[2] | c[3]) == 0 {
                h = h.wrapping_mul(FNV_PRIME_POW16);
            } else {
                h = Self::step_u32_le(h, c[0]);
                h = Self::step_u32_le(h, c[1]);
                h = Self::step_u32_le(h, c[2]);
                h = Self::step_u32_le(h, c[3]);
            }
        }
        for &w in chunks.remainder() {
            h = Self::step_u32_le(h, w);
        }
        self.state = h;
    }

    #[inline]
    pub const fn finalize(self) -> u64 {
        self.state
    }
}

impl Default for Fnv1a64Hasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute the 64-bit FNV-1a hash of `bytes`.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = Fnv1a64Hasher::new();
    h.update(bytes);
    h.finalize()
}

/// Compute the 64-bit FNV-1a hash of a `u32` pixel slice (little-endian bytes).
#[inline]
pub fn fnv1a_64_u32(words: &[u32]) -> u64 {
    let mut h = Fnv1a64Hasher::new();
    h.update_u32_slice(words);
    h.finalize()
}

// ============================================================================
// Pure safe-Rust `#![no_std]` BLAKE3-256 implementation (4-way SIMD-friendly)
// ============================================================================

const BLAKE3_OUT_LEN: usize = 32;
const BLAKE3_BLOCK_LEN: usize = 64;
const BLAKE3_CHUNK_LEN: usize = 1024;
const BLAKE3_CHUNK_WORDS: usize = BLAKE3_CHUNK_LEN / 4; // 256

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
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

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

/// Precomputed message schedule permutations for all 7 rounds (eliminates array copying).
const ROUND_PERMS: [[usize; 16]; 7] = {
    let mut perms = [[0usize; 16]; 7];
    let mut i = 0;
    while i < 16 {
        perms[0][i] = i;
        i += 1;
    }
    let mut r = 1;
    while r < 7 {
        let mut j = 0;
        while j < 16 {
            perms[r][j] = perms[r - 1][MSG_PERMUTATION[j]];
            j += 1;
        }
        r += 1;
    }
    perms
};

#[inline(always)]
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline(always)]
fn round_indexed(state: &mut [u32; 16], m: &[u32; 16], p: &[usize; 16]) {
    // Columns
    g(state, 0, 4, 8, 12, m[p[0]], m[p[1]]);
    g(state, 1, 5, 9, 13, m[p[2]], m[p[3]]);
    g(state, 2, 6, 10, 14, m[p[4]], m[p[5]]);
    g(state, 3, 7, 11, 15, m[p[6]], m[p[7]]);
    // Diagonals
    g(state, 0, 5, 10, 15, m[p[8]], m[p[9]]);
    g(state, 1, 6, 11, 12, m[p[10]], m[p[11]]);
    g(state, 2, 7, 8, 13, m[p[12]], m[p[13]]);
    g(state, 3, 4, 9, 14, m[p[14]], m[p[15]]);
}

#[inline(always)]
fn compress(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];

    round_indexed(&mut state, block_words, &ROUND_PERMS[0]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[1]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[2]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[3]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[4]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[5]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[6]);

    let mut i = 0;
    while i < 8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
        i += 1;
    }
    state
}

#[inline(always)]
fn compress_cv(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 8] {
    let mut state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];

    round_indexed(&mut state, block_words, &ROUND_PERMS[0]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[1]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[2]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[3]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[4]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[5]);
    round_indexed(&mut state, block_words, &ROUND_PERMS[6]);

    [
        state[0] ^ state[8],
        state[1] ^ state[9],
        state[2] ^ state[10],
        state[3] ^ state[11],
        state[4] ^ state[12],
        state[5] ^ state[13],
        state[6] ^ state[14],
        state[7] ^ state[15],
    ]
}

// 4-way element-wise BLAKE3 compression (`[u32; 4]` maps cleanly to 128-bit SIMD lanes).
#[inline(always)]
fn g4(
    state: &mut [[u32; 4]; 16],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    mx: [u32; 4],
    my: [u32; 4],
) {
    let mut sa = state[a];
    let mut sb = state[b];
    let mut sc = state[c];
    let mut sd = state[d];

    for l in 0..4 {
        sa[l] = sa[l].wrapping_add(sb[l]).wrapping_add(mx[l]);
        sd[l] = (sd[l] ^ sa[l]).rotate_right(16);
        sc[l] = sc[l].wrapping_add(sd[l]);
        sb[l] = (sb[l] ^ sc[l]).rotate_right(12);
        sa[l] = sa[l].wrapping_add(sb[l]).wrapping_add(my[l]);
        sd[l] = (sd[l] ^ sa[l]).rotate_right(8);
        sc[l] = sc[l].wrapping_add(sd[l]);
        sb[l] = (sb[l] ^ sc[l]).rotate_right(7);
    }

    state[a] = sa;
    state[b] = sb;
    state[c] = sc;
    state[d] = sd;
}

#[inline(always)]
fn round4_indexed(state: &mut [[u32; 4]; 16], m: &[[u32; 4]; 16], p: &[usize; 16]) {
    g4(state, 0, 4, 8, 12, m[p[0]], m[p[1]]);
    g4(state, 1, 5, 9, 13, m[p[2]], m[p[3]]);
    g4(state, 2, 6, 10, 14, m[p[4]], m[p[5]]);
    g4(state, 3, 7, 11, 15, m[p[6]], m[p[7]]);
    g4(state, 0, 5, 10, 15, m[p[8]], m[p[9]]);
    g4(state, 1, 6, 11, 12, m[p[10]], m[p[11]]);
    g4(state, 2, 7, 8, 13, m[p[12]], m[p[13]]);
    g4(state, 3, 4, 9, 14, m[p[14]], m[p[15]]);
}

#[inline(always)]
fn compress_4chunks_step(
    cv: &mut [[u32; 4]; 8],
    m: &[[u32; 4]; 16],
    cnt_lo: [u32; 4],
    cnt_hi: [u32; 4],
    flags: u32,
) {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        [IV[0]; 4],
        [IV[1]; 4],
        [IV[2]; 4],
        [IV[3]; 4],
        cnt_lo,
        cnt_hi,
        [BLAKE3_BLOCK_LEN as u32; 4],
        [flags; 4],
    ];

    round4_indexed(&mut state, m, &ROUND_PERMS[0]);
    round4_indexed(&mut state, m, &ROUND_PERMS[1]);
    round4_indexed(&mut state, m, &ROUND_PERMS[2]);
    round4_indexed(&mut state, m, &ROUND_PERMS[3]);
    round4_indexed(&mut state, m, &ROUND_PERMS[4]);
    round4_indexed(&mut state, m, &ROUND_PERMS[5]);
    round4_indexed(&mut state, m, &ROUND_PERMS[6]);

    for i in 0..8 {
        for l in 0..4 {
            cv[i][l] = state[i][l] ^ state[i + 8][l];
        }
    }
}

#[inline(always)]
fn word_le_at(bytes: &[u8], word_idx: usize) -> u32 {
    let o = word_idx * 4;
    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

fn compress_4chunks_bytes(
    key_words: [u32; 8],
    input: &[u8], // len >= 4096
    base_counter: u64,
    flags: u32,
) -> [[u32; 8]; 4] {
    let mut cv = [
        [key_words[0]; 4],
        [key_words[1]; 4],
        [key_words[2]; 4],
        [key_words[3]; 4],
        [key_words[4]; 4],
        [key_words[5]; 4],
        [key_words[6]; 4],
        [key_words[7]; 4],
    ];

    let c0 = base_counter;
    let c1 = base_counter + 1;
    let c2 = base_counter + 2;
    let c3 = base_counter + 3;
    let cnt_lo = [c0 as u32, c1 as u32, c2 as u32, c3 as u32];
    let cnt_hi = [
        (c0 >> 32) as u32,
        (c1 >> 32) as u32,
        (c2 >> 32) as u32,
        (c3 >> 32) as u32,
    ];

    let ch0 = &input[0..1024];
    let ch1 = &input[1024..2048];
    let ch2 = &input[2048..3072];
    let ch3 = &input[3072..4096];

    for blk in 0..16usize {
        let base = blk * 64;
        let b0 = &ch0[base..base + 64];
        let b1 = &ch1[base..base + 64];
        let b2 = &ch2[base..base + 64];
        let b3 = &ch3[base..base + 64];

        let mut m = [[0u32; 4]; 16];
        for w in 0..16 {
            m[w] = [
                word_le_at(b0, w),
                word_le_at(b1, w),
                word_le_at(b2, w),
                word_le_at(b3, w),
            ];
        }

        let blk_flags = flags
            | if blk == 0 {
                CHUNK_START
            } else if blk == 15 {
                CHUNK_END
            } else {
                0
            };
        compress_4chunks_step(&mut cv, &m, cnt_lo, cnt_hi, blk_flags);
    }

    let mut out = [[0u32; 8]; 4];
    for l in 0..4 {
        for i in 0..8 {
            out[l][i] = cv[i][l];
        }
    }
    out
}

fn compress_4chunks_u32(
    key_words: [u32; 8],
    words: &[u32], // len >= 1024
    base_counter: u64,
    flags: u32,
) -> [[u32; 8]; 4] {
    let mut cv = [
        [key_words[0]; 4],
        [key_words[1]; 4],
        [key_words[2]; 4],
        [key_words[3]; 4],
        [key_words[4]; 4],
        [key_words[5]; 4],
        [key_words[6]; 4],
        [key_words[7]; 4],
    ];

    let c0 = base_counter;
    let c1 = base_counter + 1;
    let c2 = base_counter + 2;
    let c3 = base_counter + 3;
    let cnt_lo = [c0 as u32, c1 as u32, c2 as u32, c3 as u32];
    let cnt_hi = [
        (c0 >> 32) as u32,
        (c1 >> 32) as u32,
        (c2 >> 32) as u32,
        (c3 >> 32) as u32,
    ];

    let ch0 = &words[0..256];
    let ch1 = &words[256..512];
    let ch2 = &words[512..768];
    let ch3 = &words[768..1024];

    for blk in 0..16usize {
        let base = blk * 16;
        let b0 = &ch0[base..base + 16];
        let b1 = &ch1[base..base + 16];
        let b2 = &ch2[base..base + 16];
        let b3 = &ch3[base..base + 16];

        let mut m = [[0u32; 4]; 16];
        for w in 0..16 {
            m[w] = [b0[w], b1[w], b2[w], b3[w]];
        }

        let blk_flags = flags
            | if blk == 0 {
                CHUNK_START
            } else if blk == 15 {
                CHUNK_END
            } else {
                0
            };
        compress_4chunks_step(&mut cv, &m, cnt_lo, cnt_hi, blk_flags);
    }

    let mut out = [[0u32; 8]; 4];
    for l in 0..4 {
        for i in 0..8 {
            out[l][i] = cv[i][l];
        }
    }
    out
}

fn words_from_le_slice(bytes: &[u8]) -> [u32; 16] {
    [
        word_le_at(bytes, 0),
        word_le_at(bytes, 1),
        word_le_at(bytes, 2),
        word_le_at(bytes, 3),
        word_le_at(bytes, 4),
        word_le_at(bytes, 5),
        word_le_at(bytes, 6),
        word_le_at(bytes, 7),
        word_le_at(bytes, 8),
        word_le_at(bytes, 9),
        word_le_at(bytes, 10),
        word_le_at(bytes, 11),
        word_le_at(bytes, 12),
        word_le_at(bytes, 13),
        word_le_at(bytes, 14),
        word_le_at(bytes, 15),
    ]
}

#[derive(Clone, Copy)]
struct Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Output {
    #[inline]
    fn chaining_value(&self) -> [u32; 8] {
        compress_cv(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        )
    }

    fn root_hash_bytes(&self) -> [u8; BLAKE3_OUT_LEN] {
        let words = compress(
            &self.input_chaining_value,
            &self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        );
        let mut out = [0u8; BLAKE3_OUT_LEN];
        let mut i = 0;
        while i < 8 {
            let le = words[i].to_le_bytes();
            let base = i * 4;
            out[base] = le[0];
            out[base + 1] = le[1];
            out[base + 2] = le[2];
            out[base + 3] = le[3];
            i += 1;
        }
        out
    }
}

#[derive(Clone, Copy)]
struct ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLAKE3_BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
    flags: u32,
}

impl ChunkState {
    #[inline]
    fn new(key_words: [u32; 8], chunk_counter: u64, flags: u32) -> Self {
        Self {
            chaining_value: key_words,
            chunk_counter,
            block: [0u8; BLAKE3_BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
            flags,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        BLAKE3_BLOCK_LEN * (self.blocks_compressed as usize) + (self.block_len as usize)
    }

    #[inline]
    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        // Complete any partial buffered block first.
        if self.block_len > 0 && !input.is_empty() {
            if self.block_len as usize == BLAKE3_BLOCK_LEN {
                let block_words = words_from_le_slice(&self.block);
                self.chaining_value = compress_cv(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    BLAKE3_BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                );
                self.blocks_compressed += 1;
                self.block = [0u8; BLAKE3_BLOCK_LEN];
                self.block_len = 0;
            } else {
                let want = BLAKE3_BLOCK_LEN - self.block_len as usize;
                let take = want.min(input.len());
                self.block[self.block_len as usize..self.block_len as usize + take]
                    .copy_from_slice(&input[..take]);
                self.block_len += take as u8;
                input = &input[take..];
                if input.is_empty() {
                    return;
                }
                if self.block_len as usize == BLAKE3_BLOCK_LEN {
                    let block_words = words_from_le_slice(&self.block);
                    self.chaining_value = compress_cv(
                        &self.chaining_value,
                        &block_words,
                        self.chunk_counter,
                        BLAKE3_BLOCK_LEN as u32,
                        self.flags | self.start_flag(),
                    );
                    self.blocks_compressed += 1;
                    self.block = [0u8; BLAKE3_BLOCK_LEN];
                    self.block_len = 0;
                }
            }
        }

        // Fast path: compress full 64-byte blocks directly from `input`, leaving the last
        // 1..=64 bytes in `self.block` (note: a 1024-byte chunk leaves block 15 in `self.block`
        // so `output()` applies `CHUNK_END`, matching standard BLAKE3 streaming).
        while input.len() > BLAKE3_BLOCK_LEN {
            let block_words = words_from_le_slice(&input[..BLAKE3_BLOCK_LEN]);
            self.chaining_value = compress_cv(
                &self.chaining_value,
                &block_words,
                self.chunk_counter,
                BLAKE3_BLOCK_LEN as u32,
                self.flags | self.start_flag(),
            );
            self.blocks_compressed += 1;
            input = &input[BLAKE3_BLOCK_LEN..];
        }

        if !input.is_empty() {
            self.block = [0u8; BLAKE3_BLOCK_LEN];
            self.block[..input.len()].copy_from_slice(input);
            self.block_len = input.len() as u8;
        }
    }

    fn update_u32_chunk(&mut self, mut words: &[u32]) {
        debug_assert_eq!(self.block_len, 0);
        while words.len() > 16 {
            let block_words: [u32; 16] = [
                words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7],
                words[8], words[9], words[10], words[11], words[12], words[13], words[14],
                words[15],
            ];
            self.chaining_value = compress_cv(
                &self.chaining_value,
                &block_words,
                self.chunk_counter,
                BLAKE3_BLOCK_LEN as u32,
                self.flags | self.start_flag(),
            );
            self.blocks_compressed += 1;
            words = &words[16..];
        }
        if !words.is_empty() {
            self.block = [0u8; BLAKE3_BLOCK_LEN];
            for (i, &w) in words.iter().enumerate() {
                let le = w.to_le_bytes();
                let base = i * 4;
                self.block[base..base + 4].copy_from_slice(&le);
            }
            self.block_len = (words.len() * 4) as u8;
        }
    }

    fn output(&self) -> Output {
        let block_words = words_from_le_slice(&self.block);
        Output {
            input_chaining_value: self.chaining_value,
            block_words,
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.flags | self.start_flag() | CHUNK_END,
        }
    }
}

#[inline]
fn parent_output(
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> Output {
    let block_words = [
        left_child_cv[0],
        left_child_cv[1],
        left_child_cv[2],
        left_child_cv[3],
        left_child_cv[4],
        left_child_cv[5],
        left_child_cv[6],
        left_child_cv[7],
        right_child_cv[0],
        right_child_cv[1],
        right_child_cv[2],
        right_child_cv[3],
        right_child_cv[4],
        right_child_cv[5],
        right_child_cv[6],
        right_child_cv[7],
    ];
    Output {
        input_chaining_value: key_words,
        block_words,
        counter: 0,
        block_len: BLAKE3_BLOCK_LEN as u32,
        flags: PARENT | flags,
    }
}

#[inline]
fn parent_cv(
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> [u32; 8] {
    compress_cv(
        &key_words,
        &[
            left_child_cv[0],
            left_child_cv[1],
            left_child_cv[2],
            left_child_cv[3],
            left_child_cv[4],
            left_child_cv[5],
            left_child_cv[6],
            left_child_cv[7],
            right_child_cv[0],
            right_child_cv[1],
            right_child_cv[2],
            right_child_cv[3],
            right_child_cv[4],
            right_child_cv[5],
            right_child_cv[6],
            right_child_cv[7],
        ],
        0,
        BLAKE3_BLOCK_LEN as u32,
        PARENT | flags,
    )
}

/// Zero-allocation, `#![no_std]` streaming BLAKE3-256 hasher.
#[derive(Clone)]
pub struct Blake3Hasher {
    chunk_state: ChunkState,
    key_words: [u32; 8],
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: u8,
    flags: u32,
}

impl Blake3Hasher {
    /// Construct a new standard BLAKE3-256 hasher.
    pub fn new() -> Self {
        Self {
            chunk_state: ChunkState::new(IV, 0, 0),
            key_words: IV,
            cv_stack: [[0u32; 8]; 54],
            cv_stack_len: 0,
            flags: 0,
        }
    }

    #[inline]
    fn push_stack(&mut self, cv: [u32; 8]) {
        self.cv_stack[self.cv_stack_len as usize] = cv;
        self.cv_stack_len += 1;
    }

    #[inline]
    fn pop_stack(&mut self) -> [u32; 8] {
        self.cv_stack_len -= 1;
        self.cv_stack[self.cv_stack_len as usize]
    }

    #[inline]
    fn add_chunk_chaining_value(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            let left = self.pop_stack();
            new_cv = parent_cv(left, new_cv, self.key_words, self.flags);
            total_chunks >>= 1;
        }
        self.push_stack(new_cv);
    }

    /// Feed `input` bytes into the BLAKE3 Merkle tree.
    pub fn update(&mut self, mut input: &[u8]) {
        // Finish current partial chunk if we are mid-chunk.
        if self.chunk_state.len() > 0 && !input.is_empty() {
            if self.chunk_state.len() == BLAKE3_CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
            } else {
                let want = BLAKE3_CHUNK_LEN - self.chunk_state.len();
                let take = want.min(input.len());
                self.chunk_state.update(&input[..take]);
                input = &input[take..];
                if input.is_empty() {
                    return;
                }
                if self.chunk_state.len() == BLAKE3_CHUNK_LEN {
                    let chunk_cv = self.chunk_state.output().chaining_value();
                    let total_chunks = self.chunk_state.chunk_counter + 1;
                    self.add_chunk_chaining_value(chunk_cv, total_chunks);
                    self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
                }
            }
        }

        // Fast 4-way parallel chunk compression when chunk-aligned and >= 4 chunks + 1 byte
        // remain (the > check preserves the final chunk in `chunk_state` for root finalization).
        while input.len() > 4 * BLAKE3_CHUNK_LEN {
            let base_counter = self.chunk_state.chunk_counter;
            let cvs = compress_4chunks_bytes(self.key_words, input, base_counter, self.flags);
            self.add_chunk_chaining_value(cvs[0], base_counter + 1);
            self.add_chunk_chaining_value(cvs[1], base_counter + 2);
            self.add_chunk_chaining_value(cvs[2], base_counter + 3);
            self.add_chunk_chaining_value(cvs[3], base_counter + 4);
            self.chunk_state = ChunkState::new(self.key_words, base_counter + 4, self.flags);
            input = &input[4 * BLAKE3_CHUNK_LEN..];
        }

        while !input.is_empty() {
            if self.chunk_state.len() == BLAKE3_CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
            }
            let want = BLAKE3_CHUNK_LEN - self.chunk_state.len();
            let take = want.min(input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
    }

    /// Feed a `u32` slice (little-endian byte order) into the BLAKE3 hasher.
    pub fn update_u32_slice(&mut self, mut words: &[u32]) {
        // If unaligned to chunk boundary or mid-block, fall back to byte-wise path for prefix.
        if self.chunk_state.len() != 0 {
            let mut buf = [0u8; 64];
            let mut chunks = words.chunks_exact(16);
            for chunk in chunks.by_ref() {
                for (i, &w) in chunk.iter().enumerate() {
                    let le = w.to_le_bytes();
                    let base = i * 4;
                    buf[base..base + 4].copy_from_slice(&le);
                }
                self.update(&buf);
            }
            let rem = chunks.remainder();
            if !rem.is_empty() {
                let mut len = 0;
                for &w in rem {
                    let le = w.to_le_bytes();
                    buf[len..len + 4].copy_from_slice(&le);
                    len += 4;
                }
                self.update(&buf[..len]);
            }
            return;
        }

        // Fast 4-way parallel `u32` chunk compression (zero byte-packing overhead).
        while words.len() > 4 * BLAKE3_CHUNK_WORDS {
            let base_counter = self.chunk_state.chunk_counter;
            let cvs = compress_4chunks_u32(self.key_words, words, base_counter, self.flags);
            self.add_chunk_chaining_value(cvs[0], base_counter + 1);
            self.add_chunk_chaining_value(cvs[1], base_counter + 2);
            self.add_chunk_chaining_value(cvs[2], base_counter + 3);
            self.add_chunk_chaining_value(cvs[3], base_counter + 4);
            self.chunk_state = ChunkState::new(self.key_words, base_counter + 4, self.flags);
            words = &words[4 * BLAKE3_CHUNK_WORDS..];
        }

        while !words.is_empty() {
            if self.chunk_state.len() == BLAKE3_CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
            }
            let want_words = (BLAKE3_CHUNK_LEN - self.chunk_state.len()) / 4;
            let take = want_words.min(words.len());
            self.chunk_state.update_u32_chunk(&words[..take]);
            words = &words[take..];
        }
    }

    /// Finalize and return the 32-byte BLAKE3-256 digest without consuming `self`.
    pub fn finalize(&self) -> [u8; 32] {
        let mut output = self.chunk_state.output();
        let mut parent_nodes_remaining = self.cv_stack_len as usize;
        while parent_nodes_remaining > 0 {
            parent_nodes_remaining -= 1;
            output = parent_output(
                self.cv_stack[parent_nodes_remaining],
                output.chaining_value(),
                self.key_words,
                self.flags,
            );
        }
        output.root_hash_bytes()
    }
}

impl Default for Blake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute the standard 32-byte BLAKE3-256 digest of `bytes`.
pub fn blake3_hash(bytes: &[u8]) -> [u8; 32] {
    let mut h = Blake3Hasher::new();
    h.update(bytes);
    h.finalize()
}

/// Compute the standard 32-byte BLAKE3-256 digest of a `u32` slice (little-endian).
pub fn blake3_hash_u32(words: &[u32]) -> [u8; 32] {
    let mut h = Blake3Hasher::new();
    h.update_u32_slice(words);
    h.finalize()
}

/// Combined content-addressing digest pairing BLAKE3-256 with a fast FNV-1a-64 tag.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentDigest {
    pub blake3: [u8; 32],
    pub fnv64: u64,
}

impl ContentDigest {
    /// The all-zero sentinel digest (representing an empty / genesis parent state).
    pub const ZERO: Self = Self {
        blake3: [0u8; 32],
        fnv64: 0,
    };

    /// Hash an arbitrary byte slice into a [`ContentDigest`].
    pub fn hash_bytes(bytes: &[u8]) -> Self {
        Self {
            blake3: blake3_hash(bytes),
            fnv64: fnv1a_64(bytes),
        }
    }

    /// Serialize this digest into a fixed 40-byte little-endian array (`[blake3; 32] || fnv64_le`).
    pub fn to_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[..32].copy_from_slice(&self.blake3);
        out[32..40].copy_from_slice(&self.fnv64.to_le_bytes());
        out
    }

    /// Deserialize a [`ContentDigest`] from a fixed 40-byte array.
    pub fn from_bytes(bytes: &[u8; 40]) -> Self {
        let mut blake3 = [0u8; 32];
        blake3.copy_from_slice(&bytes[..32]);
        let fnv64 = u64::from_le_bytes([
            bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38], bytes[39],
        ]);
        Self { blake3, fnv64 }
    }

    /// Returns `true` if this is the all-zero genesis sentinel.
    pub fn is_zero(&self) -> bool {
        self.fnv64 == 0 && self.blake3 == [0u8; 32]
    }
}

impl Default for ContentDigest {
    fn default() -> Self {
        Self::ZERO
    }
}

impl fmt::Debug for ContentDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ContentDigest(fnv64={:#018x}, b3={:02x}{:02x}{:02x}{:02x}..{:02x}{:02x})",
            self.fnv64,
            self.blake3[0],
            self.blake3[1],
            self.blake3[2],
            self.blake3[3],
            self.blake3[30],
            self.blake3[31]
        )
    }
}
