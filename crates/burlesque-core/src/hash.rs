// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]`, `#![forbid(unsafe_code)]` content hashing primitives for Burlesque.
//!
//! Provides:
//! - Standard **BLAKE3-256** cryptographic hashing ([`Blake3Hasher`], [`blake3_hash`])
//!   for crash-safe CoW slide journal integrity and content addressing.
//! - Fast **FNV-1a 64-bit** hashing ([`Fnv1a64Hasher`], [`fnv1a_64`]) for 64-byte
//!   zero-copy frame descriptors and O(1) change detection.
//! - Paired [`ContentDigest`] combining both digests for fast comparison plus
//!   cryptographic collision resistance.

use core::fmt;

/// FNV-1a 64-bit offset basis (`0xcbf29ce484222325`).
pub const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime (`0x00000100000001b3`).
pub const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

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

    #[inline]
    pub fn update(&mut self, bytes: &[u8]) {
        let mut h = self.state;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(FNV1A_64_PRIME);
        }
        self.state = h;
    }

    #[inline]
    pub fn update_u32_slice(&mut self, words: &[u32]) {
        let mut h = self.state;
        for &w in words {
            for b in w.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(FNV1A_64_PRIME);
            }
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
// Pure safe-Rust `#![no_std]` BLAKE3-256 implementation
// ============================================================================

const BLAKE3_OUT_LEN: usize = 32;
const BLAKE3_BLOCK_LEN: usize = 64;
const BLAKE3_CHUNK_LEN: usize = 1024;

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

#[inline]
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

#[inline]
fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    // Columns
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    // Diagonals
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    let mut i = 0;
    while i < 16 {
        permuted[i] = m[MSG_PERMUTATION[i]];
        i += 1;
    }
    *m = permuted;
}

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
    let mut block = *block_words;

    round(&mut state, &block);
    permute(&mut block);
    round(&mut state, &block);
    permute(&mut block);
    round(&mut state, &block);
    permute(&mut block);
    round(&mut state, &block);
    permute(&mut block);
    round(&mut state, &block);
    permute(&mut block);
    round(&mut state, &block);
    permute(&mut block);
    round(&mut state, &block);

    let mut i = 0;
    while i < 8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
        i += 1;
    }
    state
}

#[inline]
fn first_8_words(state: [u32; 16]) -> [u32; 8] {
    [
        state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
    ]
}

#[inline]
fn words_from_le_bytes(bytes: &[u8; BLAKE3_BLOCK_LEN]) -> [u32; 16] {
    let mut words = [0u32; 16];
    let mut i = 0;
    while i < 16 {
        let base = i * 4;
        words[i] = u32::from_le_bytes([
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ]);
        i += 1;
    }
    words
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
    fn chaining_value(&self) -> [u32; 8] {
        first_8_words(compress(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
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

    fn len(&self) -> usize {
        BLAKE3_BLOCK_LEN * (self.blocks_compressed as usize) + (self.block_len as usize)
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.block_len as usize == BLAKE3_BLOCK_LEN {
                let block_words = words_from_le_bytes(&self.block);
                self.chaining_value = first_8_words(compress(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    BLAKE3_BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; BLAKE3_BLOCK_LEN];
                self.block_len = 0;
            }
            let want = BLAKE3_BLOCK_LEN - self.block_len as usize;
            let take = want.min(input.len());
            self.block[self.block_len as usize..self.block_len as usize + take]
                .copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Output {
        let block_words = words_from_le_bytes(&self.block);
        Output {
            input_chaining_value: self.chaining_value,
            block_words,
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.flags | self.start_flag() | CHUNK_END,
        }
    }
}

fn parent_output(
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left_child_cv);
    block_words[8..16].copy_from_slice(&right_child_cv);
    Output {
        input_chaining_value: key_words,
        block_words,
        counter: 0,
        block_len: BLAKE3_BLOCK_LEN as u32,
        flags: PARENT | flags,
    }
}

fn parent_cv(
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> [u32; 8] {
    parent_output(left_child_cv, right_child_cv, key_words, flags).chaining_value()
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

    fn push_stack(&mut self, cv: [u32; 8]) {
        self.cv_stack[self.cv_stack_len as usize] = cv;
        self.cv_stack_len += 1;
    }

    fn pop_stack(&mut self) -> [u32; 8] {
        self.cv_stack_len -= 1;
        self.cv_stack[self.cv_stack_len as usize]
    }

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
    pub fn update_u32_slice(&mut self, words: &[u32]) {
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
