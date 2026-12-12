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

fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    let mut i = 0;
    while i < 16 {
        permuted[i] = m[MSG_PERMUTATION[i]];
        i += 1;
    }
    *m = permuted;
}

fn words_from_le_bytes_64(bytes: &[u8]) -> [u32; 16] {
    let mut words = [0u32; 16];
    let mut i = 0;
    while i < 16 {
        let off = i * 4;
        words[i] = u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]);
        i += 1;
    }
    words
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

fn first_8_words(out: [u32; 16]) -> [u32; 8] {
    [
        out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
    ]
}

#[derive(Clone)]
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

    fn root_hash_256(&self) -> [u8; DIGEST_LEN] {
        let words = compress(
            &self.input_chaining_value,
            &self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        );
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
}

fn parent_output(
    left_cv: [u32; 8],
    right_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> Output {
    let mut block_words = [0u32; 16];
    let mut i = 0;
    while i < 8 {
        block_words[i] = left_cv[i];
        block_words[i + 8] = right_cv[i];
        i += 1;
    }
    Output {
        input_chaining_value: key_words,
        block_words,
        counter: 0,
        block_len: BLOCK_LEN as u32,
        flags: flags | PARENT,
    }
}

fn parent_cv(left_cv: [u32; 8], right_cv: [u32; 8], key_words: [u32; 8], flags: u32) -> [u32; 8] {
    parent_output(left_cv, right_cv, key_words, flags).chaining_value()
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

    fn len(&self) -> usize {
        BLOCK_LEN * (self.blocks_compressed as usize) + (self.block_len as usize)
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
            if self.block_len as usize == BLOCK_LEN {
                let block_words = words_from_le_bytes_64(&self.block);
                self.chaining_value = first_8_words(compress(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; BLOCK_LEN];
                self.block_len = 0;
            }
            let want = BLOCK_LEN - (self.block_len as usize);
            let take = if input.len() < want {
                input.len()
            } else {
                want
            };
            self.block[self.block_len as usize..self.block_len as usize + take]
                .copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Output {
        let block_words = words_from_le_bytes_64(&self.block);
        Output {
            input_chaining_value: self.chaining_value,
            block_words,
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.flags | self.start_flag() | CHUNK_END,
        }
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

    /// Feeds bytes into the hasher.
    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk_state.len() == CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
            }
            let want = CHUNK_LEN - self.chunk_state.len();
            let take = if input.len() < want {
                input.len()
            } else {
                want
            };
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
    }

    /// Finalizes and returns the 32-byte BLAKE3-256 digest.
    pub fn finalize(&self) -> [u8; DIGEST_LEN] {
        let mut output = self.chunk_state.output();
        let mut remaining = self.cv_stack_len as usize;
        while remaining > 0 {
            remaining -= 1;
            output = parent_output(
                self.cv_stack[remaining],
                output.chaining_value(),
                self.key_words,
                self.flags,
            );
        }
        output.root_hash_256()
    }
}

/// Computes the 32-byte BLAKE3-256 digest of `bytes`.
pub fn hash_raw(bytes: &[u8]) -> [u8; DIGEST_LEN] {
    let mut h = Blake3Hasher::new();
    h.update(bytes);
    h.finalize()
}

/// Encodes a 32-byte digest as `"blake3:<64 lowercase hex>"`.
pub fn format_blake3(digest: &[u8; DIGEST_LEN]) -> String {
    let mut out = String::with_capacity(HASH_PREFIX.len() + DIGEST_LEN * 2);
    out.push_str(HASH_PREFIX);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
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
            || e.path.split('/').any(|seg| seg.is_empty() || seg == "." || seg == ".." || seg.starts_with('.'))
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
