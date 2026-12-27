// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust `#![no_std]` (`#![forbid(unsafe_code)]`) BLAKE3-256 implementation
//! and SOMA `blake3:<64-hex>` digest / tree-hash helpers.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::error::SomaError;
use crate::jcs::{self, JsonObject, JsonValue};

/// Length in bytes of a BLAKE3-256 digest.
pub const DIGEST_LEN: usize = 32;
/// Prefix required on all `soma-contract` v0.1 hash strings.
pub const HASH_PREFIX: &str = "blake3:";

const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;
const MAX_TREE_DEPTH: usize = 54;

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

macro_rules! g {
    ($v0:ident, $v1:ident, $v2:ident, $v3:ident, $mx:expr, $my:expr) => {
        $v0 = $v0.wrapping_add($v1).wrapping_add($mx);
        $v3 = ($v3 ^ $v0).rotate_right(16);
        $v2 = $v2.wrapping_add($v3);
        $v1 = ($v1 ^ $v2).rotate_right(12);
        $v0 = $v0.wrapping_add($v1).wrapping_add($my);
        $v3 = ($v3 ^ $v0).rotate_right(8);
        $v2 = $v2.wrapping_add($v3);
        $v1 = ($v1 ^ $v2).rotate_right(7);
    };
}

macro_rules! round_msg {
    (
        $v0:ident, $v1:ident, $v2:ident, $v3:ident,
        $v4:ident, $v5:ident, $v6:ident, $v7:ident,
        $v8:ident, $v9:ident, $v10:ident, $v11:ident,
        $v12:ident, $v13:ident, $v14:ident, $v15:ident,
        $m0:expr, $m1:expr, $m2:expr, $m3:expr,
        $m4:expr, $m5:expr, $m6:expr, $m7:expr,
        $m8:expr, $m9:expr, $m10:expr, $m11:expr,
        $m12:expr, $m13:expr, $m14:expr, $m15:expr
    ) => {
        g!($v0, $v4, $v8, $v12, $m0, $m1);
        g!($v1, $v5, $v9, $v13, $m2, $m3);
        g!($v2, $v6, $v10, $v14, $m4, $m5);
        g!($v3, $v7, $v11, $v15, $m6, $m7);
        g!($v0, $v5, $v10, $v15, $m8, $m9);
        g!($v1, $v6, $v11, $v12, $m10, $m11);
        g!($v2, $v7, $v8, $v13, $m12, $m13);
        g!($v3, $v4, $v9, $v14, $m14, $m15);
    };
}

#[inline(always)]
fn words_from_le_bytes_64(b: &[u8; BLOCK_LEN]) -> [u32; 16] {
    [
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
        u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
        u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
        u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
        u32::from_le_bytes([b[32], b[33], b[34], b[35]]),
        u32::from_le_bytes([b[36], b[37], b[38], b[39]]),
        u32::from_le_bytes([b[40], b[41], b[42], b[43]]),
        u32::from_le_bytes([b[44], b[45], b[46], b[47]]),
        u32::from_le_bytes([b[48], b[49], b[50], b[51]]),
        u32::from_le_bytes([b[52], b[53], b[54], b[55]]),
        u32::from_le_bytes([b[56], b[57], b[58], b[59]]),
        u32::from_le_bytes([b[60], b[61], b[62], b[63]]),
    ]
}

#[inline(always)]
fn digest_from_words(words: [u32; 8]) -> [u8; DIGEST_LEN] {
    let mut out = [0u8; DIGEST_LEN];
    let mut i = 0;
    while i < 8 {
        let le = words[i].to_le_bytes();
        let off = i * 4;
        out[off] = le[0];
        out[off + 1] = le[1];
        out[off + 2] = le[2];
        out[off + 3] = le[3];
        i += 1;
    }
    out
}

/// Core BLAKE3 compression returning only the first 8 words (chaining value / 256-bit root).
/// Fully unrolls the 7 rounds using the fixed message permutation `[2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8]`,
/// keeping state and message words in registers without stack copies or dead `state[8..16] ^= cv`.
#[inline]
fn compress8(
    cv: [u32; 8],
    m: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 8] {
    let mut v0 = cv[0];
    let mut v1 = cv[1];
    let mut v2 = cv[2];
    let mut v3 = cv[3];
    let mut v4 = cv[4];
    let mut v5 = cv[5];
    let mut v6 = cv[6];
    let mut v7 = cv[7];
    let mut v8 = IV[0];
    let mut v9 = IV[1];
    let mut v10 = IV[2];
    let mut v11 = IV[3];
    let mut v12 = counter as u32;
    let mut v13 = (counter >> 32) as u32;
    let mut v14 = block_len;
    let mut v15 = flags;

    let [m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15] = m;

    // Round 0
    round_msg!(
        v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
        m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15
    );
    // Round 1: [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
    round_msg!(
        v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
        m2, m6, m3, m10, m7, m0, m4, m13, m1, m11, m12, m5, m9, m14, m15, m8
    );
    // Round 2: [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1]
    round_msg!(
        v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
        m3, m4, m10, m12, m13, m2, m7, m14, m6, m5, m9, m0, m11, m15, m8, m1
    );
    // Round 3: [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6]
    round_msg!(
        v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
        m10, m7, m12, m9, m14, m3, m13, m15, m4, m0, m11, m2, m5, m8, m1, m6
    );
    // Round 4: [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4]
    round_msg!(
        v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
        m12, m13, m9, m11, m15, m10, m14, m8, m7, m2, m5, m3, m0, m1, m6, m4
    );
    // Round 5: [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7]
    round_msg!(
        v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
        m9, m14, m11, m5, m8, m12, m15, m1, m13, m3, m0, m10, m2, m6, m4, m7
    );
    // Round 6: [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13]
    round_msg!(
        v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
        m11, m15, m5, m0, m1, m9, m8, m6, m14, m10, m2, m12, m3, m4, m7, m13
    );

    [
        v0 ^ v8,
        v1 ^ v9,
        v2 ^ v10,
        v3 ^ v11,
        v4 ^ v12,
        v5 ^ v13,
        v6 ^ v14,
        v7 ^ v15,
    ]
}

#[inline]
fn compress_chunk_cv(
    key_words: [u32; 8],
    chunk_counter: u64,
    flags: u32,
    chunk: &[u8],
) -> [u32; 8] {
    debug_assert!(chunk.len() == CHUNK_LEN);
    let mut cv = key_words;
    let mut off = 0usize;
    let mut b = 0usize;
    while b < 16 {
        let block: &[u8; BLOCK_LEN] = chunk[off..off + BLOCK_LEN]
            .try_into()
            .expect("chunk is CHUNK_LEN bytes");
        let block_flags = flags
            | if b == 0 { CHUNK_START } else { 0 }
            | if b == 15 { CHUNK_END } else { 0 };
        cv = compress8(
            cv,
            words_from_le_bytes_64(block),
            chunk_counter,
            BLOCK_LEN as u32,
            block_flags,
        );
        off += BLOCK_LEN;
        b += 1;
    }
    cv
}

#[inline]
fn parent_words(left_cv: [u32; 8], right_cv: [u32; 8]) -> [u32; 16] {
    [
        left_cv[0], left_cv[1], left_cv[2], left_cv[3],
        left_cv[4], left_cv[5], left_cv[6], left_cv[7],
        right_cv[0], right_cv[1], right_cv[2], right_cv[3],
        right_cv[4], right_cv[5], right_cv[6], right_cv[7],
    ]
}

#[inline]
fn parent_cv(left_cv: [u32; 8], right_cv: [u32; 8], key_words: [u32; 8], flags: u32) -> [u32; 8] {
    compress8(
        key_words,
        parent_words(left_cv, right_cv),
        0,
        BLOCK_LEN as u32,
        flags | PARENT,
    )
}

struct ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLOCK_LEN],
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
            block: [0u8; BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
            flags,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        BLOCK_LEN * (self.blocks_compressed as usize) + (self.block_len as usize)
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
        // Flush a pending full block before accepting more bytes.
        while !input.is_empty() {
            if self.block_len as usize == BLOCK_LEN {
                self.chaining_value = compress8(
                    self.chaining_value,
                    words_from_le_bytes_64(&self.block),
                    self.chunk_counter,
                    BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                );
                self.blocks_compressed += 1;
                self.block_len = 0;
            }
            // Fast path: compress full non-final blocks directly from `input`.
            // Using strictly `>` guarantees at least 1 byte remains for the chunk's final block.
            if self.block_len == 0 {
                while input.len() > BLOCK_LEN {
                    let block: &[u8; BLOCK_LEN] = input[..BLOCK_LEN]
                        .try_into()
                        .expect("slice len > BLOCK_LEN");
                    self.chaining_value = compress8(
                        self.chaining_value,
                        words_from_le_bytes_64(block),
                        self.chunk_counter,
                        BLOCK_LEN as u32,
                        self.flags | self.start_flag(),
                    );
                    self.blocks_compressed += 1;
                    input = &input[BLOCK_LEN..];
                }
            }
            let want = BLOCK_LEN - (self.block_len as usize);
            let take = input.len().min(want);
            let start = self.block_len as usize;
            self.block[start..start + take].copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    #[inline]
    fn output_cv(&self, extra_flags: u32) -> [u32; 8] {
        let mut last_block = self.block;
        let len = self.block_len as usize;
        if len < BLOCK_LEN {
            last_block[len..].fill(0);
        }
        compress8(
            self.chaining_value,
            words_from_le_bytes_64(&last_block),
            self.chunk_counter,
            self.block_len as u32,
            self.flags | self.start_flag() | CHUNK_END | extra_flags,
        )
    }
}

/// Incremental pure-Rust BLAKE3-256 hasher.
pub struct Blake3Hasher {
    chunk_state: ChunkState,
    key_words: [u32; 8],
    cv_stack: [[u32; 8]; MAX_TREE_DEPTH],
    cv_stack_len: u8,
    flags: u32,
}

impl Default for Blake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3Hasher {
    /// Creates a new unkeyed BLAKE3-256 hasher.
    pub fn new() -> Self {
        Self {
            chunk_state: ChunkState::new(IV, 0, 0),
            key_words: IV,
            cv_stack: [[0u32; 8]; MAX_TREE_DEPTH],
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

    /// Feeds bytes into the hasher.
    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk_state.len() == CHUNK_LEN {
                let chunk_cv = self.chunk_state.output_cv(0);
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
            }
            // Fast path: compress full non-final chunks directly from `input`.
            // Strictly `>` guarantees at least 1 byte follows so this chunk is never ROOT.
            if self.chunk_state.len() == 0 {
                while input.len() > CHUNK_LEN {
                    let chunk_cv = compress_chunk_cv(
                        self.key_words,
                        self.chunk_state.chunk_counter,
                        self.flags,
                        &input[..CHUNK_LEN],
                    );
                    let total_chunks = self.chunk_state.chunk_counter + 1;
                    self.add_chunk_chaining_value(chunk_cv, total_chunks);
                    self.chunk_state.chunk_counter = total_chunks;
                    input = &input[CHUNK_LEN..];
                }
            }
            let want = CHUNK_LEN - self.chunk_state.len();
            let take = input.len().min(want);
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
    }

    /// Finalizes and returns the 32-byte BLAKE3-256 digest.
    pub fn finalize(&self) -> [u8; DIGEST_LEN] {
        let mut remaining = self.cv_stack_len as usize;
        if remaining == 0 {
            return digest_from_words(self.chunk_state.output_cv(ROOT));
        }
        let mut right_cv = self.chunk_state.output_cv(0);
        while remaining > 1 {
            remaining -= 1;
            right_cv = parent_cv(self.cv_stack[remaining], right_cv, self.key_words, self.flags);
        }
        let root_words = compress8(
            self.key_words,
            parent_words(self.cv_stack[0], right_cv),
            0,
            BLOCK_LEN as u32,
            self.flags | PARENT | ROOT,
        );
        digest_from_words(root_words)
    }
}

/// Computes the 32-byte BLAKE3-256 digest of `bytes`.
pub fn hash_raw(bytes: &[u8]) -> [u8; DIGEST_LEN] {
    if bytes.len() <= CHUNK_LEN {
        // Single-chunk fast path: avoids allocating and zeroing the 1,728-byte Merkle `cv_stack`.
        let mut cv = IV;
        let mut off = 0usize;
        let mut blocks_compressed = 0u32;
        while bytes.len() - off > BLOCK_LEN {
            let block: &[u8; BLOCK_LEN] = bytes[off..off + BLOCK_LEN]
                .try_into()
                .expect("remaining len > BLOCK_LEN");
            let flags = if blocks_compressed == 0 { CHUNK_START } else { 0 };
            cv = compress8(cv, words_from_le_bytes_64(block), 0, BLOCK_LEN as u32, flags);
            off += BLOCK_LEN;
            blocks_compressed += 1;
        }
        let rem = bytes.len() - off;
        let mut last = [0u8; BLOCK_LEN];
        last[..rem].copy_from_slice(&bytes[off..]);
        let flags = (if blocks_compressed == 0 { CHUNK_START } else { 0 }) | CHUNK_END | ROOT;
        return digest_from_words(compress8(
            cv,
            words_from_le_bytes_64(&last),
            0,
            rem as u32,
            flags,
        ));
    }

    let mut cv_stack = [[0u32; 8]; MAX_TREE_DEPTH];
    let mut cv_stack_len = 0usize;
    let mut chunk_counter = 0u64;
    let mut off = 0usize;

    while bytes.len() - off > CHUNK_LEN {
        let mut new_cv = compress_chunk_cv(IV, chunk_counter, 0, &bytes[off..off + CHUNK_LEN]);
        off += CHUNK_LEN;
        chunk_counter += 1;
        let mut total = chunk_counter;
        while total & 1 == 0 {
            cv_stack_len -= 1;
            new_cv = parent_cv(cv_stack[cv_stack_len], new_cv, IV, 0);
            total >>= 1;
        }
        cv_stack[cv_stack_len] = new_cv;
        cv_stack_len += 1;
    }

    // Final non-empty chunk (1..=CHUNK_LEN bytes).
    let mut tail = &bytes[off..];
    let mut cv = IV;
    let mut blocks_compressed = 0u32;
    while tail.len() > BLOCK_LEN {
        let block: &[u8; BLOCK_LEN] = tail[..BLOCK_LEN]
            .try_into()
            .expect("tail len > BLOCK_LEN");
        let flags = if blocks_compressed == 0 { CHUNK_START } else { 0 };
        cv = compress8(
            cv,
            words_from_le_bytes_64(block),
            chunk_counter,
            BLOCK_LEN as u32,
            flags,
        );
        tail = &tail[BLOCK_LEN..];
        blocks_compressed += 1;
    }
    let mut last = [0u8; BLOCK_LEN];
    last[..tail.len()].copy_from_slice(tail);
    let last_flags = (if blocks_compressed == 0 { CHUNK_START } else { 0 }) | CHUNK_END;
    let mut right_cv = compress8(
        cv,
        words_from_le_bytes_64(&last),
        chunk_counter,
        tail.len() as u32,
        last_flags,
    );

    while cv_stack_len > 1 {
        cv_stack_len -= 1;
        right_cv = parent_cv(cv_stack[cv_stack_len], right_cv, IV, 0);
    }
    let root_words = compress8(
        IV,
        parent_words(cv_stack[0], right_cv),
        0,
        BLOCK_LEN as u32,
        PARENT | ROOT,
    );
    digest_from_words(root_words)
}

/// Encodes a 32-byte digest as `"blake3:<64 lowercase hex>"`.
pub fn format_blake3(digest: &[u8; DIGEST_LEN]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 7 + DIGEST_LEN * 2];
    buf[..7].copy_from_slice(HASH_PREFIX.as_bytes());
    let mut i = 0;
    while i < DIGEST_LEN {
        let b = digest[i];
        buf[7 + i * 2] = HEX[(b >> 4) as usize];
        buf[7 + i * 2 + 1] = HEX[(b & 0x0f) as usize];
        i += 1;
    }
    let s = core::str::from_utf8(&buf).expect("ASCII hex is valid UTF-8");
    String::from(s)
}

/// Computes `"blake3:<64 lowercase hex>"` over `bytes`.
pub fn hash_bytes(bytes: &[u8]) -> String {
    format_blake3(&hash_raw(bytes))
}

/// Validates and decodes `"blake3:<64 lowercase hex>"` into raw 32 bytes.
pub fn parse_blake3(s: &str) -> Result<[u8; DIGEST_LEN], SomaError> {
    let hex = s
        .strip_prefix(HASH_PREFIX)
        .ok_or_else(|| SomaError::InvalidBlake3Hash(String::from(s)))?;
    if hex.len() != 64 {
        return Err(SomaError::InvalidBlake3Hash(String::from(s)));
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; DIGEST_LEN];
    let mut i = 0;
    while i < DIGEST_LEN {
        let hi = decode_lower_hex(bytes[i * 2])
            .ok_or_else(|| SomaError::InvalidBlake3Hash(String::from(s)))?;
        let lo = decode_lower_hex(bytes[i * 2 + 1])
            .ok_or_else(|| SomaError::InvalidBlake3Hash(String::from(s)))?;
        out[i] = (hi << 4) | lo;
        i += 1;
    }
    Ok(out)
}

#[inline]
fn decode_lower_hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

/// A file entry used to compute a SOMA base-model directory tree hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeFileEntry {
    /// Forward-slash relative path inside the directory (no dotfiles, no `..`, no symlinks).
    pub path: String,
    /// File byte length.
    pub size: u64,
    /// File content digest (`blake3:<64-hex>`).
    pub hash: String,
}

impl TreeFileEntry {
    /// Constructs a `TreeFileEntry` directly from file path and raw file bytes.
    pub fn from_bytes(path: impl Into<String>, bytes: &[u8]) -> Self {
        Self {
            path: path.into(),
            size: bytes.len() as u64,
            hash: hash_bytes(bytes),
        }
    }
}

/// Computes a SOMA directory tree hash per `CONTRACT.md`:
/// - Excludes dotfiles/dot-directories (if any appear, rejected so caller cannot sneak them in).
/// - Rejects empty entry list, duplicate paths, leading `/`, `..`, or backslashes.
/// - Sorts entries by path UTF-8 bytes.
/// - Serializes `[{path, size, hash}, ...]` as RFC 8785 canonical JSON and hashes the UTF-8 bytes.
pub fn tree_hash_entries(entries: &[TreeFileEntry]) -> Result<String, SomaError> {
    if entries.is_empty() {
        return Err(SomaError::InvalidField {
            path: String::from("tree"),
            detail: String::from("cannot compute tree hash of empty file list"),
        });
    }
    let mut sorted: Vec<&TreeFileEntry> = entries.iter().collect();
    for e in &sorted {
        if e.path.is_empty()
            || e.path.starts_with('/')
            || e.path.contains('\\')
            || e.path
                .split('/')
                .any(|seg| seg.is_empty() || seg == "." || seg == ".." || seg.starts_with('.'))
        {
            return Err(SomaError::InvalidField {
                path: format!("tree:{}", e.path),
                detail: String::from("invalid or dotfile relative path in tree"),
            });
        }
        parse_blake3(&e.hash)?;
    }
    sorted.sort_by(|a, b| a.path.as_bytes().cmp(b.path.as_bytes()));
    for w in sorted.windows(2) {
        if w[0].path == w[1].path {
            return Err(SomaError::DuplicateFilePath(w[0].path.clone()));
        }
    }

    let mut arr = Vec::with_capacity(sorted.len());
    for e in sorted {
        let mut obj = JsonObject::new();
        obj.insert(String::from("path"), JsonValue::String(e.path.clone()));
        let size_i64 = i64::try_from(e.size).map_err(|_| SomaError::InvalidField {
            path: format!("tree:{}", e.path),
            detail: String::from("file size exceeds i64::MAX"),
        })?;
        obj.insert(String::from("size"), JsonValue::Integer(size_i64));
        obj.insert(String::from("hash"), JsonValue::String(e.hash.clone()));
        arr.push(JsonValue::Object(obj));
    }
    let canon = jcs::canonical_json(&JsonValue::Array(arr))?;
    Ok(hash_bytes(&canon))
}
