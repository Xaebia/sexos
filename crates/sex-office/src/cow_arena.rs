// SPDX-License-Identifier: GPL-3.0-only
//! Unified Copy-on-Write Object Store & RO-Sealed PKU Preview Arena for the
//! SexOS Office Suite (`assuit`, `abacus`, `spreadeagle`).
//!
//! - [`CowDocStore`]: content-addressed block-level CoW document snapshots
//!   backed by an append-only hash-chained WAL with torn-tail crash recovery,
//!   O(1) snapshot checkout/rollback, and live-set compaction.
//! - [`SharedDocPreviewArena`]: 64-byte cache-line-aligned double-buffered
//!   read-only PKU (`WD=1, AD=0`) page/sheet preview bank with RAII reader
//!   leases ([`PreviewLease`]) for zero-copy handoff to `silk-shell`, `files`,
//!   and `cabaret`.
//!
//! Pure `#![no_std]` + `alloc` with `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::mem::{align_of, size_of};
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

// ============================================================================
// Pure-Rust #![no_std] BLAKE3-256 (forbid(unsafe_code), zero external deps)
// ============================================================================

const BLAKE3_OUT_LEN: usize = 32;
const BLAKE3_BLOCK_LEN: usize = 64;
const BLAKE3_CHUNK_LEN: usize = 1024;

const FLAG_CHUNK_START: u8 = 1 << 0;
const FLAG_CHUNK_END: u8 = 1 << 1;
const FLAG_PARENT: u8 = 1 << 2;
const FLAG_ROOT: u8 = 1 << 3;

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
    0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

/// Pre-computed 7-round BLAKE3 message schedule (eliminates 6x 64-byte `permute()` copies per compression).
const MSG_SCHEDULE: [[usize; 16]; 7] = {
    let mut sched = [[0usize; 16]; 7];
    let mut i = 0;
    while i < 16 {
        sched[0][i] = i;
        i += 1;
    }
    let mut r = 1;
    while r < 7 {
        let mut j = 0;
        while j < 16 {
            sched[r][j] = sched[r - 1][MSG_PERMUTATION[j]];
            j += 1;
        }
        r += 1;
    }
    sched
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
fn round_sched(state: &mut [u32; 16], m: &[u32; 16], s: &[usize; 16]) {
    g(state, 0, 4, 8, 12, m[s[0]], m[s[1]]);
    g(state, 1, 5, 9, 13, m[s[2]], m[s[3]]);
    g(state, 2, 6, 10, 14, m[s[4]], m[s[5]]);
    g(state, 3, 7, 11, 15, m[s[6]], m[s[7]]);
    g(state, 0, 5, 10, 15, m[s[8]], m[s[9]]);
    g(state, 1, 6, 11, 12, m[s[10]], m[s[11]]);
    g(state, 2, 7, 8, 13, m[s[12]], m[s[13]]);
    g(state, 3, 4, 9, 14, m[s[14]], m[s[15]]);
}

#[inline(always)]
fn words_from_le_bytes(block: &[u8; BLAKE3_BLOCK_LEN]) -> [u32; 16] {
    [
        u32::from_le_bytes([block[0], block[1], block[2], block[3]]),
        u32::from_le_bytes([block[4], block[5], block[6], block[7]]),
        u32::from_le_bytes([block[8], block[9], block[10], block[11]]),
        u32::from_le_bytes([block[12], block[13], block[14], block[15]]),
        u32::from_le_bytes([block[16], block[17], block[18], block[19]]),
        u32::from_le_bytes([block[20], block[21], block[22], block[23]]),
        u32::from_le_bytes([block[24], block[25], block[26], block[27]]),
        u32::from_le_bytes([block[28], block[29], block[30], block[31]]),
        u32::from_le_bytes([block[32], block[33], block[34], block[35]]),
        u32::from_le_bytes([block[36], block[37], block[38], block[39]]),
        u32::from_le_bytes([block[40], block[41], block[42], block[43]]),
        u32::from_le_bytes([block[44], block[45], block[46], block[47]]),
        u32::from_le_bytes([block[48], block[49], block[50], block[51]]),
        u32::from_le_bytes([block[52], block[53], block[54], block[55]]),
        u32::from_le_bytes([block[56], block[57], block[58], block[59]]),
        u32::from_le_bytes([block[60], block[61], block[62], block[63]]),
    ]
}

#[inline(always)]
fn compress_cv(
    chaining_value: &[u32; 8],
    m: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u8,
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
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags as u32,
    ];
    round_sched(&mut state, m, &MSG_SCHEDULE[0]);
    round_sched(&mut state, m, &MSG_SCHEDULE[1]);
    round_sched(&mut state, m, &MSG_SCHEDULE[2]);
    round_sched(&mut state, m, &MSG_SCHEDULE[3]);
    round_sched(&mut state, m, &MSG_SCHEDULE[4]);
    round_sched(&mut state, m, &MSG_SCHEDULE[5]);
    round_sched(&mut state, m, &MSG_SCHEDULE[6]);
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

#[inline(always)]
fn words_to_hash(words: [u32; 8]) -> [u8; BLAKE3_OUT_LEN] {
    let mut out = [0u8; BLAKE3_OUT_LEN];
    for i in 0..8 {
        let b = words[i].to_le_bytes();
        out[i * 4] = b[0];
        out[i * 4 + 1] = b[1];
        out[i * 4 + 2] = b[2];
        out[i * 4 + 3] = b[3];
    }
    out
}

#[derive(Clone)]
struct Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u8,
}

impl Output {
    #[inline(always)]
    fn chaining_value(&self) -> [u32; 8] {
        compress_cv(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        )
    }

    #[inline(always)]
    fn root_hash(&self) -> [u8; BLAKE3_OUT_LEN] {
        words_to_hash(compress_cv(
            &self.input_chaining_value,
            &self.block_words,
            0,
            self.block_len,
            self.flags | FLAG_ROOT,
        ))
    }
}

/// Zero-copy compression of a full 1024-byte chunk (16x 64-byte blocks).
#[inline]
fn compress_full_chunk(chunk: &[u8], chunk_counter: u64) -> [u32; 8] {
    let b0: &[u8; BLAKE3_BLOCK_LEN] = chunk[0..BLAKE3_BLOCK_LEN].try_into().unwrap();
    let mut cv = compress_cv(
        &BLAKE3_IV,
        &words_from_le_bytes(b0),
        chunk_counter,
        BLAKE3_BLOCK_LEN as u32,
        FLAG_CHUNK_START,
    );
    for b in 1..15 {
        let block: &[u8; BLAKE3_BLOCK_LEN] = chunk[b * BLAKE3_BLOCK_LEN..(b + 1) * BLAKE3_BLOCK_LEN]
            .try_into()
            .unwrap();
        cv = compress_cv(
            &cv,
            &words_from_le_bytes(block),
            chunk_counter,
            BLAKE3_BLOCK_LEN as u32,
            0,
        );
    }
    let b15: &[u8; BLAKE3_BLOCK_LEN] = chunk[15 * BLAKE3_BLOCK_LEN..16 * BLAKE3_BLOCK_LEN]
        .try_into()
        .unwrap();
    compress_cv(
        &cv,
        &words_from_le_bytes(b15),
        chunk_counter,
        BLAKE3_BLOCK_LEN as u32,
        FLAG_CHUNK_END,
    )
}

/// Builds a BLAKE3 `Output` for a single chunk (`0..=1024` bytes) with zero heap allocs.
#[inline]
fn chunk_output(mut data: &[u8], chunk_counter: u64) -> Output {
    let mut cv = BLAKE3_IV;
    let mut blocks_compressed = 0u8;
    while data.len() > BLAKE3_BLOCK_LEN {
        let block: &[u8; BLAKE3_BLOCK_LEN] = data[..BLAKE3_BLOCK_LEN].try_into().unwrap();
        let words = words_from_le_bytes(block);
        let flags = if blocks_compressed == 0 { FLAG_CHUNK_START } else { 0 };
        cv = compress_cv(&cv, &words, chunk_counter, BLAKE3_BLOCK_LEN as u32, flags);
        blocks_compressed += 1;
        data = &data[BLAKE3_BLOCK_LEN..];
    }
    let mut tail = [0u8; BLAKE3_BLOCK_LEN];
    tail[..data.len()].copy_from_slice(data);
    let block_words = words_from_le_bytes(&tail);
    let flags = (if blocks_compressed == 0 { FLAG_CHUNK_START } else { 0 }) | FLAG_CHUNK_END;
    Output {
        input_chaining_value: cv,
        block_words,
        counter: chunk_counter,
        block_len: data.len() as u32,
        flags,
    }
}

struct ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLAKE3_BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
}

impl ChunkState {
    #[inline]
    fn new(chunk_counter: u64) -> Self {
        Self {
            chaining_value: BLAKE3_IV,
            chunk_counter,
            block: [0u8; BLAKE3_BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        BLAKE3_BLOCK_LEN * (self.blocks_compressed as usize) + (self.block_len as usize)
    }

    #[inline]
    fn start_flag(&self) -> u8 {
        if self.blocks_compressed == 0 {
            FLAG_CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.block_len as usize == BLAKE3_BLOCK_LEN {
                let block_words = words_from_le_bytes(&self.block);
                self.chaining_value = compress_cv(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    BLAKE3_BLOCK_LEN as u32,
                    self.start_flag(),
                );
                self.blocks_compressed += 1;
                self.block_len = 0;
            }
            // Zero-copy fast path when aligned on a 64B block boundary with more bytes following.
            if self.block_len == 0 && input.len() > BLAKE3_BLOCK_LEN {
                while input.len() > BLAKE3_BLOCK_LEN {
                    let blk: &[u8; BLAKE3_BLOCK_LEN] = input[..BLAKE3_BLOCK_LEN].try_into().unwrap();
                    let block_words = words_from_le_bytes(blk);
                    self.chaining_value = compress_cv(
                        &self.chaining_value,
                        &block_words,
                        self.chunk_counter,
                        BLAKE3_BLOCK_LEN as u32,
                        self.start_flag(),
                    );
                    self.blocks_compressed += 1;
                    input = &input[BLAKE3_BLOCK_LEN..];
                }
            }
            let want = BLAKE3_BLOCK_LEN - (self.block_len as usize);
            let take = want.min(input.len());
            self.block[self.block_len as usize..self.block_len as usize + take]
                .copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Output {
        let mut padded = [0u8; BLAKE3_BLOCK_LEN];
        let blen = self.block_len as usize;
        padded[..blen].copy_from_slice(&self.block[..blen]);
        let block_words = words_from_le_bytes(&padded);
        Output {
            input_chaining_value: self.chaining_value,
            block_words,
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.start_flag() | FLAG_CHUNK_END,
        }
    }
}

#[inline(always)]
fn parent_output(left_cv: [u32; 8], right_cv: [u32; 8]) -> Output {
    let block_words = [
        left_cv[0], left_cv[1], left_cv[2], left_cv[3],
        left_cv[4], left_cv[5], left_cv[6], left_cv[7],
        right_cv[0], right_cv[1], right_cv[2], right_cv[3],
        right_cv[4], right_cv[5], right_cv[6], right_cv[7],
    ];
    Output {
        input_chaining_value: BLAKE3_IV,
        block_words,
        counter: 0,
        block_len: BLAKE3_BLOCK_LEN as u32,
        flags: FLAG_PARENT,
    }
}

/// Incremental pure-Rust BLAKE3-256 hasher (`#![no_std]`, `#![forbid(unsafe_code)]`, zero heap allocs).
pub struct Blake3Hasher {
    chunk_state: ChunkState,
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: u8,
}

impl Blake3Hasher {
    /// Creates a new incremental BLAKE3 hasher.
    pub fn new() -> Self {
        Self {
            chunk_state: ChunkState::new(0),
            cv_stack: [[0u32; 8]; 54],
            cv_stack_len: 0,
        }
    }

    #[inline(always)]
    fn push_stack(&mut self, cv: [u32; 8]) {
        self.cv_stack[self.cv_stack_len as usize] = cv;
        self.cv_stack_len += 1;
    }

    #[inline(always)]
    fn pop_stack(&mut self) -> [u32; 8] {
        self.cv_stack_len -= 1;
        self.cv_stack[self.cv_stack_len as usize]
    }

    #[inline]
    fn add_chunk_chaining_value(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            let left = self.pop_stack();
            new_cv = parent_output(left, new_cv).chaining_value();
            total_chunks >>= 1;
        }
        self.push_stack(new_cv);
    }

    /// Absorbs `input` bytes into the hasher.
    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk_state.len() == BLAKE3_CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(total_chunks);
            }
            // Zero-copy fast path for full 1024-byte chunks when chunk_state is empty.
            if self.chunk_state.len() == 0 && input.len() > BLAKE3_CHUNK_LEN {
                let mut counter = self.chunk_state.chunk_counter;
                while input.len() > BLAKE3_CHUNK_LEN {
                    let chunk_cv = compress_full_chunk(&input[..BLAKE3_CHUNK_LEN], counter);
                    counter += 1;
                    self.add_chunk_chaining_value(chunk_cv, counter);
                    input = &input[BLAKE3_CHUNK_LEN..];
                }
                self.chunk_state = ChunkState::new(counter);
            }
            let want = BLAKE3_CHUNK_LEN - self.chunk_state.len();
            let take = want.min(input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
    }

    /// Finalizes the BLAKE3-256 digest.
    pub fn finalize(&self) -> BlockDigest {
        let mut output = self.chunk_state.output();
        let mut remaining = self.cv_stack_len as usize;
        while remaining > 0 {
            remaining -= 1;
            output = parent_output(self.cv_stack[remaining], output.chaining_value());
        }
        output.root_hash()
    }
}

impl Default for Blake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes the standard 32-byte BLAKE3-256 digest of `data` (zero heap allocations).
pub fn blake3_hash(data: &[u8]) -> BlockDigest {
    if data.len() <= BLAKE3_CHUNK_LEN {
        return chunk_output(data, 0).root_hash();
    }
    let mut cv_stack = [[0u32; 8]; 54];
    let mut cv_stack_len = 0usize;
    let mut rem = data;
    let mut chunk_counter = 0u64;
    while rem.len() > BLAKE3_CHUNK_LEN {
        let mut new_cv = compress_full_chunk(&rem[..BLAKE3_CHUNK_LEN], chunk_counter);
        chunk_counter += 1;
        let mut total_chunks = chunk_counter;
        while total_chunks & 1 == 0 {
            cv_stack_len -= 1;
            new_cv = parent_output(cv_stack[cv_stack_len], new_cv).chaining_value();
            total_chunks >>= 1;
        }
        cv_stack[cv_stack_len] = new_cv;
        cv_stack_len += 1;
        rem = &rem[BLAKE3_CHUNK_LEN..];
    }
    let mut output = chunk_output(rem, chunk_counter);
    while cv_stack_len > 0 {
        cv_stack_len -= 1;
        output = parent_output(cv_stack[cv_stack_len], output.chaining_value());
    }
    output.root_hash()
}

/// Zero-copy BLAKE3-256 directly over 64-byte aligned `CacheLine`s (16 lines = 1 BLAKE3 chunk).
fn blake3_hash_cache_lines(lines: &[CacheLine], byte_len: u64) -> BlockDigest {
    let total = byte_len as usize;
    if total == 0 {
        return chunk_output(&[], 0).root_hash();
    }
    let mut cv_stack = [[0u32; 8]; 54];
    let mut cv_stack_len = 0usize;
    let mut chunk_counter = 0u64;
    let mut line_idx = 0usize;
    let mut rem = total;

    // Every 16 CacheLines is exactly one 1024-byte BLAKE3 chunk.
    while rem > BLAKE3_CHUNK_LEN && line_idx + 16 <= lines.len() {
        let mut cv = BLAKE3_IV;
        for b in 0..16 {
            let words = words_from_le_bytes(&lines[line_idx + b].0);
            let flags = if b == 0 {
                FLAG_CHUNK_START
            } else if b == 15 {
                FLAG_CHUNK_END
            } else {
                0
            };
            cv = compress_cv(&cv, &words, chunk_counter, BLAKE3_BLOCK_LEN as u32, flags);
        }
        line_idx += 16;
        rem -= BLAKE3_CHUNK_LEN;
        chunk_counter += 1;
        let mut total_chunks = chunk_counter;
        while total_chunks & 1 == 0 {
            cv_stack_len -= 1;
            cv = parent_output(cv_stack[cv_stack_len], cv).chaining_value();
            total_chunks >>= 1;
        }
        cv_stack[cv_stack_len] = cv;
        cv_stack_len += 1;
    }

    // Final chunk (1..=1024 bytes) directly from remaining CacheLines.
    let mut cv = BLAKE3_IV;
    let mut blocks_compressed = 0u8;
    while rem > BLAKE3_BLOCK_LEN && line_idx < lines.len() {
        let words = words_from_le_bytes(&lines[line_idx].0);
        let flags = if blocks_compressed == 0 { FLAG_CHUNK_START } else { 0 };
        cv = compress_cv(&cv, &words, chunk_counter, BLAKE3_BLOCK_LEN as u32, flags);
        blocks_compressed += 1;
        line_idx += 1;
        rem -= BLAKE3_BLOCK_LEN;
    }
    let mut tail = [0u8; BLAKE3_BLOCK_LEN];
    let take = if line_idx < lines.len() {
        rem.min(BLAKE3_BLOCK_LEN)
    } else {
        0
    };
    if take > 0 {
        tail[..take].copy_from_slice(&lines[line_idx].0[..take]);
    }
    let mut output = Output {
        input_chaining_value: cv,
        block_words: words_from_le_bytes(&tail),
        counter: chunk_counter,
        block_len: take as u32,
        flags: (if blocks_compressed == 0 { FLAG_CHUNK_START } else { 0 }) | FLAG_CHUNK_END,
    };
    while cv_stack_len > 0 {
        cv_stack_len -= 1;
        output = parent_output(cv_stack[cv_stack_len], output.chaining_value());
    }
    output.root_hash()
}

/// Formats a 32-byte BLAKE3 digest as lowercase hex (`64` characters).
pub fn digest_hex(digest: &BlockDigest) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Formats a 32-byte BLAKE3 digest as a SexOS content-addressed URI (`hash://blake3:<hex>`).
pub fn format_blake3_uri(digest: &BlockDigest) -> String {
    format!("hash://blake3:{}", digest_hex(digest))
}

// ============================================================================
// Part 1: CowDocStore — Block-level CoW Snapshots + Hash-Chained WAL
// ============================================================================

/// 32-byte BLAKE3 content address for blocks, snapshots, and WAL frames.
pub type BlockDigest = [u8; 32];

/// Default CoW document block size (4 KiB page-aligned chunk).
pub const DEFAULT_BLOCK_SIZE: usize = 4096;
/// Minimum allowed block size for a [`CowDocStore`].
pub const MIN_BLOCK_SIZE: usize = 64;
/// Maximum allowed block size for a [`CowDocStore`] (1 MiB).
pub const MAX_BLOCK_SIZE: usize = 1024 * 1024;
/// Maximum allowed logical document size for a [`CowDocStore`] (256 MiB).
pub const MAX_DOCUMENT_BYTES: u64 = 256 * 1024 * 1024;

const WAL_MAGIC: [u8; 4] = *b"SXOW";
const WAL_VERSION: u16 = 1;
// magic(4) + version(2) + kind(1) + flags(1) + seq(8) + prev_chain(32) + payload_len(4) = 52
const WAL_HEADER_LEN: usize = 52;
const WAL_TRAILER_LEN: usize = 32; // BLAKE3 record_hash

/// Which Office Suite application owns a CoW document stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocKind {
    Assuit,
    Abacus,
    Spreadeagle,
    Custom(u16),
}

impl DocKind {
    fn encode(self) -> [u8; 3] {
        match self {
            DocKind::Assuit => [1, 0, 0],
            DocKind::Abacus => [2, 0, 0],
            DocKind::Spreadeagle => [3, 0, 0],
            DocKind::Custom(id) => {
                let b = id.to_le_bytes();
                [255, b[0], b[1]]
            }
        }
    }

    fn decode(bytes: [u8; 3]) -> Option<Self> {
        match bytes[0] {
            1 => Some(DocKind::Assuit),
            2 => Some(DocKind::Abacus),
            3 => Some(DocKind::Spreadeagle),
            255 => Some(DocKind::Custom(u16::from_le_bytes([bytes[1], bytes[2]]))),
            _ => None,
        }
    }
}

/// Monotonic snapshot identifier inside a [`CowDocStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SnapshotId(pub u64);

/// Metadata for a committed document snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotInfo {
    pub id: SnapshotId,
    pub parent: Option<SnapshotId>,
    pub kind: DocKind,
    pub byte_len: u64,
    pub block_size: usize,
    pub block_count: usize,
    pub root_hash: BlockDigest,
    pub wal_seq: u64,
    pub chain_hash: BlockDigest,
    pub label: String,
}

#[derive(Clone)]
struct SnapshotRecord {
    info: SnapshotInfo,
    /// Shared immutable slice of block hashes so checkout/rollback is O(1).
    blocks: Arc<[BlockDigest]>,
}

/// Result returned from a CoW commit or range patch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitReport {
    pub snapshot_id: SnapshotId,
    pub total_blocks: usize,
    pub new_blocks: usize,
    pub deduplicated_blocks: usize,
    pub wal_bytes_appended: usize,
    pub root_hash: BlockDigest,
    pub chain_hash: BlockDigest,
}

/// Policy controlling how [`CowDocStore::compact`] retains snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompactionPolicy {
    /// Keep only the active `head` snapshot (if any).
    KeepHeadOnly,
    /// Keep up to `n` most recent snapshots, always ensuring `head` is retained.
    KeepLatest(usize),
    /// Keep the exact set of snapshots specified (plus `head` if present).
    RetainIds(Vec<SnapshotId>),
}

/// Summary returned by [`CowDocStore::compact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionReport {
    pub snapshots_before: usize,
    pub snapshots_after: usize,
    pub blocks_before: usize,
    pub blocks_after: usize,
    pub blocks_reclaimed: usize,
    pub wal_bytes_before: usize,
    pub wal_bytes_after: usize,
}

/// Summary returned by [`CowDocStore::recover_from_wal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveryReport {
    pub valid_records: usize,
    pub valid_wal_bytes: usize,
    pub truncated_tail_bytes: usize,
    pub uncommitted_orphan_blocks: usize,
    pub recovered_head: Option<SnapshotId>,
    pub recovered_snapshots: usize,
    pub head_chain_hash: BlockDigest,
}

/// Summary returned by [`CowDocStore::verify_wal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalVerification {
    pub record_count: usize,
    pub wal_bytes: usize,
    pub head_hash: BlockDigest,
}

/// Errors produced by [`CowDocStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CowError {
    InvalidBlockSize(usize),
    SnapshotNotFound(SnapshotId),
    NoActiveHead,
    BlockIndexOutOfBounds { index: usize, count: usize },
    CorruptWalRecord { seq: u64, offset: usize },
    HashChainMismatch { seq: u64, offset: usize },
    MissingBlock(BlockDigest),
    IntegrityMismatch { expected: BlockDigest, actual: BlockDigest },
    OutOfRangePatch { offset: usize, len: usize, doc_len: usize },
    EmptyWal,
    TooLarge,
}

impl fmt::Display for CowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CowError::InvalidBlockSize(s) => write!(f, "invalid CoW block size: {s}"),
            CowError::SnapshotNotFound(id) => write!(f, "snapshot {} not found", id.0),
            CowError::NoActiveHead => write!(f, "no active snapshot head"),
            CowError::BlockIndexOutOfBounds { index, count } => {
                write!(f, "block index {index} out of bounds ({count})")
            }
            CowError::CorruptWalRecord { seq, offset } => {
                write!(f, "corrupt WAL record seq={seq} at byte {offset}")
            }
            CowError::HashChainMismatch { seq, offset } => {
                write!(f, "WAL hash chain mismatch seq={seq} at byte {offset}")
            }
            CowError::MissingBlock(h) => {
                write!(f, "missing CoW block {}", format_blake3_uri(h))
            }
            CowError::IntegrityMismatch { expected, actual } => write!(
                f,
                "integrity mismatch: expected {}, got {}",
                format_blake3_uri(expected),
                format_blake3_uri(actual)
            ),
            CowError::OutOfRangePatch {
                offset,
                len,
                doc_len,
            } => write!(
                f,
                "patch offset={offset} len={len} out of range for doc_len={doc_len}"
            ),
            CowError::EmptyWal => write!(f, "WAL is empty"),
            CowError::TooLarge => write!(f, "document or record exceeds bounds"),
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalOpKind {
    PutBlock = 1,
    CommitSnapshot = 2,
    Checkout = 3,
    Rollback = 4,
    CompactCheckpoint = 5,
}

impl WalOpKind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(WalOpKind::PutBlock),
            2 => Some(WalOpKind::CommitSnapshot),
            3 => Some(WalOpKind::Checkout),
            4 => Some(WalOpKind::Rollback),
            5 => Some(WalOpKind::CompactCheckpoint),
            _ => None,
        }
    }
}

/// Validates that `(byte_len, block_size, block_count)` satisfy the exact CoW
/// snapshot sizing invariants without integer overflow.
fn validate_snapshot_geometry(
    byte_len: u64,
    block_size: usize,
    block_count: usize,
) -> Option<()> {
    if !(MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE).contains(&block_size) || byte_len > MAX_DOCUMENT_BYTES {
        return None;
    }
    let bs = block_size as u64;
    let max_bytes = (block_count as u64).checked_mul(bs)?;
    if byte_len > max_bytes || (block_count as u64) != byte_len.div_ceil(bs) {
        return None;
    }
    Some(())
}

/// Validates that the block lengths referenced by a snapshot exactly match
/// `byte_len` and `block_size`: all non-last blocks equal `block_size`, and the
/// final block has length in `1..=block_size`.
fn validate_block_lengths<'a, F>(
    blocks: &'a [BlockDigest],
    byte_len: u64,
    block_size: usize,
    mut lookup: F,
) -> Result<(), CowError>
where
    F: FnMut(&BlockDigest) -> Option<&'a [u8]>,
{
    let mut total = 0u64;
    let last_idx = blocks.len().saturating_sub(1);
    for (idx, digest) in blocks.iter().enumerate() {
        let data = lookup(digest).ok_or(CowError::MissingBlock(*digest))?;
        let len = data.len();
        let valid_len = if idx < last_idx {
            len == block_size
        } else {
            len >= 1 && len <= block_size
        };
        if !valid_len {
            return Err(CowError::CorruptWalRecord { seq: 0, offset: 0 });
        }
        total = total.checked_add(len as u64).ok_or(CowError::TooLarge)?;
    }
    if total != byte_len {
        return Err(CowError::CorruptWalRecord { seq: 0, offset: 0 });
    }
    Ok(())
}

fn compute_root_hash(
    kind: DocKind,
    byte_len: u64,
    block_size: usize,
    block_hashes: &[BlockDigest],
) -> BlockDigest {
    let mut h = Blake3Hasher::new();
    let mut hdr = [0u8; 51];
    hdr[0..24].copy_from_slice(b"sexos.office.cow.root.v1");
    hdr[24..27].copy_from_slice(&kind.encode());
    hdr[27..35].copy_from_slice(&byte_len.to_le_bytes());
    hdr[35..43].copy_from_slice(&(block_size as u64).to_le_bytes());
    hdr[43..51].copy_from_slice(&(block_hashes.len() as u64).to_le_bytes());
    h.update(&hdr);
    for bh in block_hashes {
        h.update(bh);
    }
    h.finalize()
}

#[cfg(test)]
fn compute_wal_frame_hash(
    kind: u8,
    flags: u8,
    seq: u64,
    prev_chain_hash: &BlockDigest,
    payload: &[u8],
) -> BlockDigest {
    let mut h = Blake3Hasher::new();
    h.update(&WAL_MAGIC);
    h.update(&WAL_VERSION.to_le_bytes());
    h.update(&[kind, flags]);
    h.update(&seq.to_le_bytes());
    h.update(prev_chain_hash);
    h.update(&(payload.len() as u32).to_le_bytes());
    h.update(payload);
    h.finalize()
}

#[cfg(test)]
fn encode_put_block_payload(digest: &BlockDigest, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + 4 + data.len());
    out.extend_from_slice(digest);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    out
}

fn decode_put_block_payload(payload: &[u8]) -> Option<(BlockDigest, &[u8])> {
    if payload.len() < 36 {
        return None;
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&payload[..32]);
    let len = u32::from_le_bytes([payload[32], payload[33], payload[34], payload[35]]) as usize;
    if len == 0 || len > MAX_BLOCK_SIZE {
        return None;
    }
    let expected_len = 36usize.checked_add(len)?;
    if payload.len() != expected_len {
        return None;
    }
    let data = &payload[36..];
    if blake3_hash(data) != digest {
        return None;
    }
    Some((digest, data))
}

struct DecodedSnapshotPayload {
    id: SnapshotId,
    parent: Option<SnapshotId>,
    kind: DocKind,
    byte_len: u64,
    block_size: usize,
    root_hash: BlockDigest,
    label: String,
    blocks: Vec<BlockDigest>,
}

fn decode_commit_snapshot_payload(payload: &[u8]) -> Option<DecodedSnapshotPayload> {
    // 8 (id) + 1 (has_parent) + 8 (parent) + 3 (kind) + 8 (byte_len) + 4 (block_size) + 32 (root_hash) + 2 (label_len) = 66
    if payload.len() < 66 {
        return None;
    }
    let id = SnapshotId(u64::from_le_bytes(payload[0..8].try_into().ok()?));
    let has_parent = payload[8];
    let parent_raw = u64::from_le_bytes(payload[9..17].try_into().ok()?);
    let parent = match has_parent {
        0 => None,
        1 => Some(SnapshotId(parent_raw)),
        _ => return None,
    };
    let kind = DocKind::decode([payload[17], payload[18], payload[19]])?;
    let byte_len = u64::from_le_bytes(payload[20..28].try_into().ok()?);
    if byte_len > MAX_DOCUMENT_BYTES {
        return None;
    }
    let block_size = u32::from_le_bytes(payload[28..32].try_into().ok()?) as usize;
    if !(MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE).contains(&block_size) {
        return None;
    }
    let mut root_hash = [0u8; 32];
    root_hash.copy_from_slice(&payload[32..64]);
    let label_len = u16::from_le_bytes(payload[64..66].try_into().ok()?) as usize;
    let label_end = 66usize.checked_add(label_len)?;
    let blocks_start = label_end.checked_add(4)?;
    if payload.len() < blocks_start {
        return None;
    }
    let block_count = u32::from_le_bytes(
        payload[label_end..blocks_start].try_into().ok()?,
    ) as usize;
    let expected_end = blocks_start.checked_add(block_count.checked_mul(32)?)?;
    if payload.len() != expected_end {
        return None;
    }
    validate_snapshot_geometry(byte_len, block_size, block_count)?;
    let label = core::str::from_utf8(&payload[66..label_end]).ok()?.to_string();
    let mut blocks = Vec::new();
    blocks.try_reserve_exact(block_count).ok()?;
    for i in 0..block_count {
        let off = blocks_start + i * 32;
        let mut h = [0u8; 32];
        h.copy_from_slice(&payload[off..off + 32]);
        blocks.push(h);
    }
    if compute_root_hash(kind, byte_len, block_size, &blocks) != root_hash {
        return None;
    }
    Some(DecodedSnapshotPayload {
        id,
        parent,
        kind,
        byte_len,
        block_size,
        root_hash,
        label,
        blocks,
    })
}

fn encode_compact_checkpoint_payload(
    kind: DocKind,
    block_size: usize,
    next_snapshot_id: u64,
    head: Option<SnapshotId>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24);
    out.extend_from_slice(&kind.encode());
    out.extend_from_slice(&(block_size as u32).to_le_bytes());
    out.extend_from_slice(&next_snapshot_id.to_le_bytes());
    out.push(if head.is_some() { 1 } else { 0 });
    out.extend_from_slice(&head.map_or(0, |h| h.0).to_le_bytes());
    out
}

fn decode_compact_checkpoint_payload(
    payload: &[u8],
) -> Option<(DocKind, usize, u64, Option<SnapshotId>)> {
    if payload.len() != 24 {
        return None;
    }
    let kind = DocKind::decode([payload[0], payload[1], payload[2]])?;
    let block_size = u32::from_le_bytes(payload[3..7].try_into().ok()?) as usize;
    if !(MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE).contains(&block_size) {
        return None;
    }
    let next_snapshot_id = u64::from_le_bytes(payload[7..15].try_into().ok()?);
    if next_snapshot_id == 0 {
        return None;
    }
    let has_head = payload[15];
    let head_raw = u64::from_le_bytes(payload[16..24].try_into().ok()?);
    let head = match has_head {
        0 => None,
        1 => Some(SnapshotId(head_raw)),
        _ => return None,
    };
    Some((kind, block_size, next_snapshot_id, head))
}

/// Content-addressed block-level CoW document store with an append-only
/// hash-chained WAL, torn-tail crash recovery, O(1) snapshot checkout/rollback,
/// and live-set compaction.
pub struct CowDocStore {
    kind: DocKind,
    block_size: usize,
    next_snapshot_id: u64,
    head: Option<SnapshotId>,
    blocks: BTreeMap<BlockDigest, Arc<[u8]>>,
    snapshots: BTreeMap<SnapshotId, SnapshotRecord>,
    wal: Vec<u8>,
    wal_seq: u64,
    wal_head_hash: BlockDigest,
}

impl CowDocStore {
    /// Creates an empty CoW store with a custom `block_size` (64..=1 MiB).
    pub fn new(kind: DocKind, block_size: usize) -> Result<Self, CowError> {
        if !(MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE).contains(&block_size) {
            return Err(CowError::InvalidBlockSize(block_size));
        }
        Ok(Self {
            kind,
            block_size,
            next_snapshot_id: 1,
            head: None,
            blocks: BTreeMap::new(),
            snapshots: BTreeMap::new(),
            wal: Vec::new(),
            wal_seq: 0,
            wal_head_hash: [0u8; 32],
        })
    }

    /// Creates an empty CoW store using [`DEFAULT_BLOCK_SIZE`] (4096 bytes).
    pub fn with_default_blocks(kind: DocKind) -> Self {
        Self::new(kind, DEFAULT_BLOCK_SIZE).expect("DEFAULT_BLOCK_SIZE is valid")
    }

    /// Returns the application kind associated with this store.
    pub fn kind(&self) -> DocKind {
        self.kind
    }

    /// Returns the fixed CoW block size in bytes.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Returns the active snapshot head, if any.
    pub fn head(&self) -> Option<SnapshotId> {
        self.head
    }

    /// Returns metadata for the active head snapshot.
    pub fn head_info(&self) -> Option<&SnapshotInfo> {
        self.head.and_then(|id| self.snapshots.get(&id).map(|s| &s.info))
    }

    /// Returns metadata for a snapshot by ID in O(log S) without copying blocks.
    pub fn snapshot_info(&self, id: SnapshotId) -> Option<&SnapshotInfo> {
        self.snapshots.get(&id).map(|s| &s.info)
    }

    /// Returns all currently retained snapshot IDs in ascending order.
    pub fn snapshot_ids(&self) -> Vec<SnapshotId> {
        self.snapshots.keys().copied().collect()
    }

    /// Returns the number of unique deduplicated blocks currently stored.
    pub fn stored_block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Returns the total bytes stored across unique deduplicated blocks.
    pub fn stored_block_bytes(&self) -> usize {
        self.blocks.values().map(|b| b.len()).sum()
    }

    /// Returns a borrow of the append-only hash-chained WAL byte log.
    pub fn wal_bytes(&self) -> &[u8] {
        &self.wal
    }

    /// Returns the current WAL length in bytes.
    pub fn wal_len(&self) -> usize {
        self.wal.len()
    }

    /// Returns the sequence number of the latest WAL frame.
    pub fn wal_seq(&self) -> u64 {
        self.wal_seq
    }

    /// Returns the BLAKE3 hash-chain tip of the WAL.
    pub fn wal_head_hash(&self) -> BlockDigest {
        self.wal_head_hash
    }

    fn append_wal_frame_with<F>(
        &mut self,
        kind: WalOpKind,
        payload_len: usize,
        write_payload: F,
    ) -> Result<(u64, BlockDigest, usize), CowError>
    where
        F: FnOnce(&mut Vec<u8>),
    {
        let payload_len_u32 = u32::try_from(payload_len).map_err(|_| CowError::TooLarge)?;
        let seq = self.wal_seq.checked_add(1).ok_or(CowError::TooLarge)?;
        let frame_len = WAL_HEADER_LEN
            .checked_add(payload_len)
            .and_then(|n| n.checked_add(WAL_TRAILER_LEN))
            .ok_or(CowError::TooLarge)?;
        let prev = self.wal_head_hash;
        let before = self.wal.len();

        self.wal.try_reserve(frame_len).map_err(|_| CowError::TooLarge)?;
        self.wal.extend_from_slice(&WAL_MAGIC);
        self.wal.extend_from_slice(&WAL_VERSION.to_le_bytes());
        self.wal.push(kind as u8);
        self.wal.push(0);
        self.wal.extend_from_slice(&seq.to_le_bytes());
        self.wal.extend_from_slice(&prev);
        self.wal.extend_from_slice(&payload_len_u32.to_le_bytes());
        write_payload(&mut self.wal);
        debug_assert_eq!(self.wal.len(), before + WAL_HEADER_LEN + payload_len);
        let record_hash = blake3_hash(&self.wal[before..]);
        self.wal.extend_from_slice(&record_hash);

        self.wal_seq = seq;
        self.wal_head_hash = record_hash;
        Ok((seq, record_hash, self.wal.len() - before))
    }

    fn append_wal_frame(&mut self, kind: WalOpKind, payload: &[u8]) -> Result<(u64, BlockDigest, usize), CowError> {
        self.append_wal_frame_with(kind, payload.len(), |wal| {
            wal.extend_from_slice(payload);
        })
    }

    fn append_put_block_frame(&mut self, digest: &BlockDigest, data: &[u8]) -> Result<(u64, BlockDigest, usize), CowError> {
        let len_u32 = u32::try_from(data.len()).map_err(|_| CowError::TooLarge)?;
        let payload_len = 36usize.checked_add(data.len()).ok_or(CowError::TooLarge)?;
        self.append_wal_frame_with(WalOpKind::PutBlock, payload_len, |wal| {
            wal.extend_from_slice(digest);
            wal.extend_from_slice(&len_u32.to_le_bytes());
            wal.extend_from_slice(data);
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn append_commit_snapshot_frame(
        &mut self,
        id: SnapshotId,
        parent: Option<SnapshotId>,
        kind: DocKind,
        byte_len: u64,
        block_size: usize,
        root_hash: &BlockDigest,
        label: &str,
        blocks: &[BlockDigest],
    ) -> Result<(u64, BlockDigest, usize), CowError> {
        validate_snapshot_geometry(byte_len, block_size, blocks.len()).ok_or(CowError::TooLarge)?;
        let label_bytes = label.as_bytes();
        let label_len = u16::try_from(label_bytes.len()).map_err(|_| CowError::TooLarge)?;
        let block_count = u32::try_from(blocks.len()).map_err(|_| CowError::TooLarge)?;
        let payload_len = 70usize
            .checked_add(label_bytes.len())
            .and_then(|n| n.checked_add(blocks.len().checked_mul(32)?))
            .ok_or(CowError::TooLarge)?;
        self.append_wal_frame_with(WalOpKind::CommitSnapshot, payload_len, |wal| {
            wal.extend_from_slice(&id.0.to_le_bytes());
            wal.push(if parent.is_some() { 1 } else { 0 });
            wal.extend_from_slice(&parent.map_or(0, |p| p.0).to_le_bytes());
            wal.extend_from_slice(&kind.encode());
            wal.extend_from_slice(&byte_len.to_le_bytes());
            wal.extend_from_slice(&(block_size as u32).to_le_bytes());
            wal.extend_from_slice(root_hash);
            wal.extend_from_slice(&label_len.to_le_bytes());
            wal.extend_from_slice(label_bytes);
            wal.extend_from_slice(&block_count.to_le_bytes());
            for b in blocks {
                wal.extend_from_slice(b);
            }
        })
    }

    /// Commits a full document byte buffer as a content-addressed CoW snapshot.
    ///
    /// Unchanged blocks already present in the store are deduplicated and are
    /// NOT re-written to the WAL.
    pub fn commit_full(&mut self, bytes: &[u8], label: &str) -> Result<CommitReport, CowError> {
        if (bytes.len() as u64) > MAX_DOCUMENT_BYTES
            || self.next_snapshot_id == u64::MAX
            || label.len() > u16::MAX as usize
        {
            return Err(CowError::TooLarge);
        }
        let mut block_hashes = Vec::with_capacity(bytes.len().div_ceil(self.block_size));
        let mut new_blocks = 0usize;
        let mut deduplicated_blocks = 0usize;
        let mut wal_bytes_appended = 0usize;

        for chunk in bytes.chunks(self.block_size) {
            let digest = blake3_hash(chunk);
            if self.blocks.contains_key(&digest) {
                deduplicated_blocks += 1;
            } else {
                let (_, _, added) = self.append_put_block_frame(&digest, chunk)?;
                wal_bytes_appended += added;
                self.blocks.insert(digest, Arc::from(chunk));
                new_blocks += 1;
            }
            block_hashes.push(digest);
        }

        self.finish_commit(
            bytes.len() as u64,
            block_hashes,
            new_blocks,
            deduplicated_blocks,
            wal_bytes_appended,
            label,
        )
    }

    /// Commits an incremental byte-range patch on top of the current `head`,
    /// touching only the blocks intersecting `[offset .. offset + patch.len()]`
    /// (plus any trailing resize).
    pub fn commit_patch(
        &mut self,
        offset: usize,
        patch: &[u8],
        new_len: Option<usize>,
        label: &str,
    ) -> Result<CommitReport, CowError> {
        if self.next_snapshot_id == u64::MAX || label.len() > u16::MAX as usize {
            return Err(CowError::TooLarge);
        }
        let (old_len, old_blocks): (usize, Arc<[BlockDigest]>) = match self.head {
            Some(id) => {
                let rec = self
                    .snapshots
                    .get(&id)
                    .ok_or(CowError::SnapshotNotFound(id))?;
                let len = usize::try_from(rec.info.byte_len).map_err(|_| CowError::TooLarge)?;
                (len, Arc::clone(&rec.blocks))
            }
            None => (0, Arc::from([])),
        };

        if offset > old_len {
            return Err(CowError::OutOfRangePatch {
                offset,
                len: patch.len(),
                doc_len: old_len,
            });
        }
        let patch_end = offset.checked_add(patch.len()).ok_or(CowError::TooLarge)?;
        let target_len = match new_len {
            Some(l) => {
                if l < patch_end {
                    return Err(CowError::OutOfRangePatch {
                        offset,
                        len: patch.len(),
                        doc_len: l,
                    });
                }
                l
            }
            None => old_len.max(patch_end),
        };
        if (target_len as u64) > MAX_DOCUMENT_BYTES {
            return Err(CowError::TooLarge);
        }

        let bs = self.block_size;
        let old_block_count = old_blocks.len();
        let new_block_count = target_len.div_ceil(bs);
        let copy_n = old_block_count.min(new_block_count);
        let mut next_blocks = Vec::with_capacity(new_block_count);
        next_blocks.extend_from_slice(&old_blocks[..copy_n]);
        next_blocks.resize(new_block_count, [0u8; 32]);

        // Compute at most two dirty block index intervals: patched blocks + resized tail/growth.
        let (p0, p1) = if patch.is_empty() || new_block_count == 0 {
            (new_block_count, new_block_count)
        } else {
            ((offset / bs).min(new_block_count), patch_end.div_ceil(bs).min(new_block_count))
        };
        let (t0, t1) = if target_len > old_len {
            (old_block_count.saturating_sub(1).min(new_block_count), new_block_count)
        } else if target_len < old_len && new_block_count > 0 {
            (new_block_count - 1, new_block_count)
        } else {
            (new_block_count, new_block_count)
        };

        let intervals: [(usize, usize); 2] = if p0 == p1 {
            [(t0, t1), (0, 0)]
        } else if t0 == t1 {
            [(p0, p1), (0, 0)]
        } else if p1 >= t0 && t1 >= p0 {
            [(p0.min(t0), p1.max(t1)), (0, 0)]
        } else if p0 < t0 {
            [(p0, p1), (t0, t1)]
        } else {
            [(t0, t1), (p0, p1)]
        };

        let dirty_total = (intervals[0].1 - intervals[0].0) + (intervals[1].1 - intervals[1].0);
        let mut new_blocks = 0usize;
        let mut deduplicated_blocks = new_block_count - dirty_total;
        let mut wal_bytes_appended = 0usize;
        let mut scratch = Vec::new();

        for (start_blk, end_blk) in intervals {
            for blk_idx in start_blk..end_blk {
                let blk_start = blk_idx * bs;
                let blk_end = blk_idx
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(bs))
                    .unwrap_or(target_len)
                    .min(target_len);
                let blk_len = blk_end - blk_start;

                let touches_patch = !patch.is_empty() && blk_start < patch_end && blk_end > offset;
                let old_blk_len = if blk_idx < old_block_count {
                    if blk_idx + 1 < old_block_count {
                        bs
                    } else {
                        old_len - blk_idx * bs
                    }
                } else {
                    0
                };
                if !touches_patch && old_blk_len == blk_len && blk_idx < old_block_count {
                    deduplicated_blocks += 1;
                    continue;
                }

                scratch.clear();
                scratch.resize(blk_len, 0);
                if let Some(old_hash) = old_blocks.get(blk_idx) {
                    if let Some(old_data) = self.blocks.get(old_hash) {
                        let copy_len = old_data.len().min(blk_len);
                        scratch[..copy_len].copy_from_slice(&old_data[..copy_len]);
                    }
                }
                if touches_patch {
                    let ov_start = blk_start.max(offset);
                    let ov_end = blk_end.min(patch_end);
                    let dst_start = ov_start - blk_start;
                    let src_start = ov_start - offset;
                    let len = ov_end - ov_start;
                    scratch[dst_start..dst_start + len]
                        .copy_from_slice(&patch[src_start..src_start + len]);
                }

                let digest = blake3_hash(&scratch);
                if self.blocks.contains_key(&digest) {
                    deduplicated_blocks += 1;
                } else {
                    let (_, _, added) = self.append_put_block_frame(&digest, &scratch)?;
                    wal_bytes_appended += added;
                    self.blocks.insert(digest, Arc::from(scratch.as_slice()));
                    new_blocks += 1;
                }
                next_blocks[blk_idx] = digest;
            }
        }

        self.finish_commit(
            target_len as u64,
            next_blocks,
            new_blocks,
            deduplicated_blocks,
            wal_bytes_appended,
            label,
        )
    }

    fn finish_commit(
        &mut self,
        byte_len: u64,
        block_hashes: Vec<BlockDigest>,
        new_blocks: usize,
        deduplicated_blocks: usize,
        mut wal_bytes_appended: usize,
        label: &str,
    ) -> Result<CommitReport, CowError> {
        let id = SnapshotId(self.next_snapshot_id);
        let next_id = self.next_snapshot_id.checked_add(1).ok_or(CowError::TooLarge)?;
        let parent = self.head;
        let root_hash = compute_root_hash(self.kind, byte_len, self.block_size, &block_hashes);
        let (wal_seq, chain_hash, added) = self.append_commit_snapshot_frame(
            id,
            parent,
            self.kind,
            byte_len,
            self.block_size,
            &root_hash,
            label,
            &block_hashes,
        )?;
        self.next_snapshot_id = next_id;
        wal_bytes_appended += added;

        let total_blocks = block_hashes.len();
        let info = SnapshotInfo {
            id,
            parent,
            kind: self.kind,
            byte_len,
            block_size: self.block_size,
            block_count: total_blocks,
            root_hash,
            wal_seq,
            chain_hash,
            label: label.to_string(),
        };
        self.snapshots.insert(
            id,
            SnapshotRecord {
                info,
                blocks: Arc::from(block_hashes),
            },
        );
        self.head = Some(id);

        Ok(CommitReport {
            snapshot_id: id,
            total_blocks,
            new_blocks,
            deduplicated_blocks,
            wal_bytes_appended,
            root_hash,
            chain_hash,
        })
    }

    /// Non-destructively switches the active head to `id` in O(1) (no document
    /// bytes or blocks are copied) and records a `Checkout` frame in the WAL.
    pub fn checkout(&mut self, id: SnapshotId) -> Result<SnapshotInfo, CowError> {
        let info = self
            .snapshots
            .get(&id)
            .ok_or(CowError::SnapshotNotFound(id))?
            .info
            .clone();
        self.append_wal_frame(WalOpKind::Checkout, &id.0.to_le_bytes())?;
        self.head = Some(id);
        Ok(info)
    }

    /// Rolls the active head back to `id` in O(1) block work, discarding any
    /// forward snapshots with `snap_id > id`, and records a `Rollback` frame in
    /// the WAL. (Reclaim superseded blocks via [`CowDocStore::compact`].)
    pub fn rollback(&mut self, id: SnapshotId) -> Result<SnapshotInfo, CowError> {
        let info = self
            .snapshots
            .get(&id)
            .ok_or(CowError::SnapshotNotFound(id))?
            .info
            .clone();
        self.append_wal_frame(WalOpKind::Rollback, &id.0.to_le_bytes())?;
        if let Some(after) = id.0.checked_add(1) {
            let _discarded = self.snapshots.split_off(&SnapshotId(after));
        }
        self.head = Some(id);
        Ok(info)
    }

    /// Zero-copy borrow of a single block from `snap` (or active `head` if `None`).
    pub fn read_block(
        &self,
        snap: Option<SnapshotId>,
        block_index: usize,
    ) -> Result<&[u8], CowError> {
        let id = snap.or(self.head).ok_or(CowError::NoActiveHead)?;
        let rec = self
            .snapshots
            .get(&id)
            .ok_or(CowError::SnapshotNotFound(id))?;
        let digest = rec.blocks.get(block_index).ok_or(CowError::BlockIndexOutOfBounds {
            index: block_index,
            count: rec.blocks.len(),
        })?;
        let data = self.blocks.get(digest).ok_or(CowError::MissingBlock(*digest))?;
        Ok(data.as_ref())
    }

    /// Returns the content-addressed block hash list for `snap` (or `head`).
    pub fn block_hashes(&self, snap: Option<SnapshotId>) -> Result<&[BlockDigest], CowError> {
        let id = snap.or(self.head).ok_or(CowError::NoActiveHead)?;
        let rec = self
            .snapshots
            .get(&id)
            .ok_or(CowError::SnapshotNotFound(id))?;
        Ok(&rec.blocks)
    }

    /// Materializes the full document bytes for `snap` (or `head`), verifying
    /// the Merkle root hash.
    pub fn read_document(&self, snap: Option<SnapshotId>) -> Result<Vec<u8>, CowError> {
        let id = snap.or(self.head).ok_or(CowError::NoActiveHead)?;
        let rec = self
            .snapshots
            .get(&id)
            .ok_or(CowError::SnapshotNotFound(id))?;
        let actual_root = compute_root_hash(
            rec.info.kind,
            rec.info.byte_len,
            rec.info.block_size,
            &rec.blocks,
        );
        if actual_root != rec.info.root_hash {
            return Err(CowError::IntegrityMismatch {
                expected: rec.info.root_hash,
                actual: actual_root,
            });
        }
        validate_snapshot_geometry(rec.info.byte_len, rec.info.block_size, rec.blocks.len())
            .ok_or(CowError::TooLarge)?;
        let cap = usize::try_from(rec.info.byte_len).map_err(|_| CowError::TooLarge)?;
        let mut out = Vec::new();
        out.try_reserve_exact(cap).map_err(|_| CowError::TooLarge)?;
        let block_size = rec.info.block_size;
        let last_idx = rec.blocks.len().saturating_sub(1);
        for (idx, digest) in rec.blocks.iter().enumerate() {
            let block = self.blocks.get(digest).ok_or(CowError::MissingBlock(*digest))?;
            let len = block.len();
            let valid_len = if idx < last_idx {
                len == block_size
            } else {
                len >= 1 && len <= block_size
            };
            if !valid_len {
                return Err(CowError::IntegrityMismatch {
                    expected: rec.info.root_hash,
                    actual: actual_root,
                });
            }
            out.extend_from_slice(block.as_ref());
        }
        if (out.len() as u64) != rec.info.byte_len {
            return Err(CowError::IntegrityMismatch {
                expected: rec.info.root_hash,
                actual: actual_root,
            });
        }
        Ok(out)
    }

    /// Returns the block indices that differ between snapshots `a` and `b`.
    pub fn diff_blocks(&self, a: SnapshotId, b: SnapshotId) -> Result<Vec<usize>, CowError> {
        let ra = self.snapshots.get(&a).ok_or(CowError::SnapshotNotFound(a))?;
        let rb = self.snapshots.get(&b).ok_or(CowError::SnapshotNotFound(b))?;
        let max_len = ra.blocks.len().max(rb.blocks.len());
        let mut changed = Vec::new();
        for idx in 0..max_len {
            if ra.blocks.get(idx) != rb.blocks.get(idx) {
                changed.push(idx);
            }
        }
        Ok(changed)
    }

    /// Reclaims unreachable blocks and rewrites a clean hash-chained WAL
    /// containing only snapshots matched by `policy`.
    pub fn compact(&mut self, policy: CompactionPolicy) -> Result<CompactionReport, CowError> {
        let snapshots_before = self.snapshots.len();
        let blocks_before = self.blocks.len();
        let wal_bytes_before = self.wal.len();

        let mut keep_ids = BTreeSet::new();
        if let Some(head_id) = self.head {
            keep_ids.insert(head_id);
        }
        match policy {
            CompactionPolicy::KeepHeadOnly => {}
            CompactionPolicy::KeepLatest(n) => {
                for id in self.snapshots.keys().rev().take(n) {
                    keep_ids.insert(*id);
                }
            }
            CompactionPolicy::RetainIds(ids) => {
                for id in ids {
                    if self.snapshots.contains_key(&id) {
                        keep_ids.insert(id);
                    }
                }
            }
        }

        let mut retained_snaps = BTreeMap::new();
        let mut live_block_hashes = BTreeSet::new();
        for id in &keep_ids {
            if let Some(rec) = self.snapshots.get(id) {
                for bh in rec.blocks.iter() {
                    live_block_hashes.insert(*bh);
                }
                retained_snaps.insert(*id, rec.clone());
            }
        }

        let mut live_blocks = BTreeMap::new();
        for bh in &live_block_hashes {
            if let Some(data) = self.blocks.get(bh) {
                live_blocks.insert(*bh, Arc::clone(data));
            } else {
                return Err(CowError::MissingBlock(*bh));
            }
        }

        // Rebuild a fresh hash-chained WAL starting from CompactCheckpoint.
        self.wal.clear();
        self.wal_seq = 0;
        self.wal_head_hash = [0u8; 32];

        let ckpt_payload = encode_compact_checkpoint_payload(
            self.kind,
            self.block_size,
            self.next_snapshot_id,
            self.head,
        );
        self.append_wal_frame(WalOpKind::CompactCheckpoint, &ckpt_payload)?;

        for (digest, data) in &live_blocks {
            self.append_put_block_frame(digest, data.as_ref())?;
        }

        let mut last_committed = None;
        for (id, rec) in &mut retained_snaps {
            let parent = rec.info.parent.filter(|p| keep_ids.contains(p));
            rec.info.parent = parent;
            let (seq, chain, _) = self.append_commit_snapshot_frame(
                *id,
                parent,
                rec.info.kind,
                rec.info.byte_len,
                rec.info.block_size,
                &rec.info.root_hash,
                &rec.info.label,
                &rec.blocks,
            )?;
            rec.info.wal_seq = seq;
            rec.info.chain_hash = chain;
            last_committed = Some(*id);
        }

        if let Some(head_id) = self.head {
            if last_committed != Some(head_id) {
                self.append_wal_frame(WalOpKind::Checkout, &head_id.0.to_le_bytes())?;
            }
        }

        self.blocks = live_blocks;
        self.snapshots = retained_snaps;

        let blocks_after = self.blocks.len();
        Ok(CompactionReport {
            snapshots_before,
            snapshots_after: self.snapshots.len(),
            blocks_before,
            blocks_after,
            blocks_reclaimed: blocks_before.saturating_sub(blocks_after),
            wal_bytes_before,
            wal_bytes_after: self.wal.len(),
        })
    }

    /// Verifies every frame and hash-chain link in the current WAL without
    /// tolerating any truncated tail.
    pub fn verify_wal(&self) -> Result<WalVerification, CowError> {
        let mut offset = 0usize;
        let mut expected_seq = 1u64;
        let mut expected_prev = [0u8; 32];

        while offset < self.wal.len() {
            if self.wal.len().saturating_sub(offset) < WAL_HEADER_LEN + WAL_TRAILER_LEN {
                return Err(CowError::CorruptWalRecord {
                    seq: expected_seq,
                    offset,
                });
            }
            let hdr = &self.wal[offset..offset + WAL_HEADER_LEN];
            if hdr[0..4] != WAL_MAGIC {
                return Err(CowError::CorruptWalRecord {
                    seq: expected_seq,
                    offset,
                });
            }
            let version = u16::from_le_bytes([hdr[4], hdr[5]]);
            if version != WAL_VERSION || WalOpKind::from_u8(hdr[6]).is_none() {
                return Err(CowError::CorruptWalRecord {
                    seq: expected_seq,
                    offset,
                });
            }
            let seq = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
            if seq != expected_seq {
                return Err(CowError::CorruptWalRecord {
                    seq: expected_seq,
                    offset,
                });
            }
            let mut prev = [0u8; 32];
            prev.copy_from_slice(&hdr[16..48]);
            if prev != expected_prev {
                return Err(CowError::HashChainMismatch { seq, offset });
            }
            let payload_len = u32::from_le_bytes(hdr[48..52].try_into().unwrap()) as usize;
            let payload_start = offset + WAL_HEADER_LEN;
            let payload_end = match payload_start
                .checked_add(payload_len)
                .and_then(|end| end.checked_add(WAL_TRAILER_LEN).map(|total| (end, total)))
            {
                Some((end, total)) if total <= self.wal.len() => end,
                _ => {
                    return Err(CowError::CorruptWalRecord { seq, offset });
                }
            };
            let expected_hash = blake3_hash(&self.wal[offset..payload_end]);
            let stored_hash = &self.wal[payload_end..payload_end + WAL_TRAILER_LEN];
            if stored_hash != expected_hash {
                return Err(CowError::HashChainMismatch { seq, offset });
            }

            expected_prev = expected_hash;
            expected_seq += 1;
            offset = payload_end + WAL_TRAILER_LEN;
        }

        Ok(WalVerification {
            record_count: (expected_seq - 1) as usize,
            wal_bytes: self.wal.len(),
            head_hash: expected_prev,
        })
    }

    /// Recovers a [`CowDocStore`] from a persisted WAL image, cleanly
    /// truncating any torn tail (partial frame, truncated payload, or broken
    /// tail hash) and discarding uncommitted orphan blocks.
    pub fn recover_from_wal(wal_bytes: &[u8]) -> Result<(Self, RecoveryReport), CowError> {
        if wal_bytes.is_empty() {
            return Err(CowError::EmptyWal);
        }

        let mut offset = 0usize;
        let mut expected_seq = 1u64;
        let mut expected_prev = [0u8; 32];
        let mut valid_records = 0usize;

        let mut kind = DocKind::Assuit;
        let mut block_size = DEFAULT_BLOCK_SIZE;
        let mut next_snapshot_id = 1u64;
        let mut head: Option<SnapshotId> = None;
        let mut seen_checkpoint = false;
        let mut blocks: BTreeMap<BlockDigest, Arc<[u8]>> = BTreeMap::new();
        let mut snapshots: BTreeMap<SnapshotId, SnapshotRecord> = BTreeMap::new();

        while offset < wal_bytes.len() {
            if wal_bytes.len().saturating_sub(offset) < WAL_HEADER_LEN + WAL_TRAILER_LEN {
                break; // Torn header/trailer tail
            }
            let hdr = &wal_bytes[offset..offset + WAL_HEADER_LEN];
            if hdr[0..4] != WAL_MAGIC {
                break;
            }
            let version = u16::from_le_bytes([hdr[4], hdr[5]]);
            let Some(op) = WalOpKind::from_u8(hdr[6]) else {
                break;
            };
            if version != WAL_VERSION {
                break;
            }
            let seq = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
            let mut prev = [0u8; 32];
            prev.copy_from_slice(&hdr[16..48]);
            if seq != expected_seq || prev != expected_prev {
                break;
            }
            let payload_len = u32::from_le_bytes(hdr[48..52].try_into().unwrap()) as usize;
            let payload_start = offset + WAL_HEADER_LEN;
            let Some(payload_end) = payload_start.checked_add(payload_len) else {
                break;
            };
            let Some(frame_end) = payload_end.checked_add(WAL_TRAILER_LEN) else {
                break;
            };
            if frame_end > wal_bytes.len() {
                break; // Torn payload tail
            }
            let payload = &wal_bytes[payload_start..payload_end];
            let computed = blake3_hash(&wal_bytes[offset..payload_end]);
            if &wal_bytes[payload_end..frame_end] != &computed {
                break; // Torn/corrupted hash tail
            }

            match op {
                WalOpKind::PutBlock => {
                    let Some((digest, data)) = decode_put_block_payload(payload) else {
                        break;
                    };
                    blocks.entry(digest).or_insert_with(|| Arc::from(data));
                }
                WalOpKind::CommitSnapshot => {
                    let Some(decoded) = decode_commit_snapshot_payload(payload) else {
                        break;
                    };
                    if (seen_checkpoint || !snapshots.is_empty())
                        && (decoded.block_size != block_size || decoded.kind != kind)
                    {
                        break;
                    }
                    if validate_block_lengths(
                        &decoded.blocks,
                        decoded.byte_len,
                        decoded.block_size,
                        |bh| blocks.get(bh).map(AsRef::as_ref),
                    )
                    .is_err()
                    {
                        break;
                    }
                    let Some(next_id_candidate) = decoded.id.0.checked_add(1) else {
                        break;
                    };
                    kind = decoded.kind;
                    block_size = decoded.block_size;
                    next_snapshot_id = next_snapshot_id.max(next_id_candidate);
                    let info = SnapshotInfo {
                        id: decoded.id,
                        parent: decoded.parent,
                        kind: decoded.kind,
                        byte_len: decoded.byte_len,
                        block_size: decoded.block_size,
                        block_count: decoded.blocks.len(),
                        root_hash: decoded.root_hash,
                        wal_seq: seq,
                        chain_hash: computed,
                        label: decoded.label,
                    };
                    snapshots.insert(
                        decoded.id,
                        SnapshotRecord {
                            info,
                            blocks: Arc::from(decoded.blocks),
                        },
                    );
                    head = Some(decoded.id);
                }
                WalOpKind::Checkout => {
                    if payload.len() != 8 {
                        break;
                    }
                    let target = SnapshotId(u64::from_le_bytes(payload[0..8].try_into().unwrap()));
                    if !snapshots.contains_key(&target) {
                        break;
                    }
                    head = Some(target);
                }
                WalOpKind::Rollback => {
                    if payload.len() != 8 {
                        break;
                    }
                    let target = SnapshotId(u64::from_le_bytes(payload[0..8].try_into().unwrap()));
                    if !snapshots.contains_key(&target) {
                        break;
                    }
                    if let Some(after) = target.0.checked_add(1) {
                        let _ = snapshots.split_off(&SnapshotId(after));
                    }
                    head = Some(target);
                }
                WalOpKind::CompactCheckpoint => {
                    if valid_records != 0 {
                        break;
                    }
                    let Some((ck_kind, ck_bs, ck_next, ck_head)) =
                        decode_compact_checkpoint_payload(payload)
                    else {
                        break;
                    };
                    kind = ck_kind;
                    block_size = ck_bs;
                    next_snapshot_id = ck_next;
                    head = ck_head;
                    seen_checkpoint = true;
                }
            }

            expected_prev = computed;
            expected_seq += 1;
            valid_records += 1;
            offset = frame_end;
        }

        if valid_records == 0 {
            return Err(CowError::CorruptWalRecord { seq: 1, offset: 0 });
        }

        // Prevent a dangling head if a WAL was truncated right after CompactCheckpoint.
        head = head.filter(|id| snapshots.contains_key(id));

        // Reclaim any PutBlock records written before a crash that never reached CommitSnapshot.
        let mut referenced = BTreeSet::new();
        for rec in snapshots.values() {
            for bh in rec.blocks.iter() {
                referenced.insert(*bh);
            }
        }
        let before_blocks = blocks.len();
        blocks.retain(|bh, _| referenced.contains(bh));
        let uncommitted_orphan_blocks = before_blocks - blocks.len();

        let truncated_tail_bytes = wal_bytes.len() - offset;
        let recovered_snapshots = snapshots.len();

        let store = Self {
            kind,
            block_size,
            next_snapshot_id,
            head,
            blocks,
            snapshots,
            wal: wal_bytes[..offset].to_vec(),
            wal_seq: expected_seq - 1,
            wal_head_hash: expected_prev,
        };

        let report = RecoveryReport {
            valid_records,
            valid_wal_bytes: offset,
            truncated_tail_bytes,
            uncommitted_orphan_blocks,
            recovered_head: head,
            recovered_snapshots,
            head_chain_hash: expected_prev,
        };

        Ok((store, report))
    }
}

// ============================================================================
// Part 2: SharedDocPreviewArena — 64B-Aligned Double-Buffered RO PKU Bank
// ============================================================================

/// L1 cache-line size on x86_64/ARM64 SexOS targets.
pub const CACHE_LINE_BYTES: usize = 64;
/// Minimum user-domain PKU key (`0` is reserved for the base kernel/domain).
pub const PKU_KEY_MIN: u8 = 1;
/// Maximum x86_64 PKU key (`0..=15`).
pub const PKU_KEY_MAX: u8 = 15;

/// A single 64-byte cache-line-aligned storage line.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheLine(pub [u8; CACHE_LINE_BYTES]);

impl CacheLine {
    /// Zeroed 64-byte cache line.
    pub const ZERO: Self = Self([0u8; CACHE_LINE_BYTES]);

    /// Borrows the 64 bytes of this cache line.
    #[inline]
    pub fn as_bytes(&self) -> &[u8; CACHE_LINE_BYTES] {
        &self.0
    }
}

/// Hardware PKU protection key (`1..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PkuKey(u8);

/// Access rights encoded in x86_64 PKRU (`(WD << 1) | AD` per key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PkuRights {
    /// `WD=0, AD=0` (`0b00`) — read/write allowed for staging producer.
    ReadWrite,
    /// `WD=1, AD=0` (`0b10`) — RO-sealed for zero-copy preview consumers.
    ReadOnly,
    /// `WD=1, AD=1` (`0b11`) — access & write disabled.
    Disabled,
}

impl PkuKey {
    /// Validates a user-domain PKU protection key (`1..=15`).
    pub const fn new(key: u8) -> Result<Self, ArenaError> {
        if key >= PKU_KEY_MIN && key <= PKU_KEY_MAX {
            Ok(Self(key))
        } else {
            Err(ArenaError::InvalidPkuKey(key))
        }
    }

    /// Raw protection key index (`1..=15`).
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    /// Returns the 2-bit PKRU field `(WD << 1) | AD` shifted to this key's slot.
    pub const fn pkru_field(self, rights: PkuRights) -> u32 {
        let bits = match rights {
            PkuRights::ReadWrite => 0b00u32,
            PkuRights::ReadOnly => 0b10u32,  // WD=1, AD=0
            PkuRights::Disabled => 0b11u32,
        };
        bits << (2 * self.0 as u32)
    }

    /// Canonical consumer PKRU value: key `0` open (`0b00`), this key
    /// RO-sealed (`WD=1, AD=0` => `0b10`), and all other keys disabled (`0b11`).
    pub const fn reader_pkru(self) -> u32 {
        let mut pkru = 0u32;
        let mut k = 1u8;
        while k <= PKU_KEY_MAX {
            let bits = if k == self.0 { 0b10u32 } else { 0b11u32 };
            pkru |= bits << (2 * k as u32);
            k += 1;
        }
        pkru
    }

    /// Returns `true` iff `pkru` grants read-only access (`WD=1, AD=0`) on this key.
    pub const fn is_ro_sealed_in_pkru(self, pkru: u32) -> bool {
        ((pkru >> (2 * self.0 as u32)) & 0b11) == 0b10
    }
}

/// Zero-copy preview consumer domain.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewConsumer {
    SilkShell = 1,
    Files = 2,
    Cabaret = 3,
    Other = 255,
}

/// Pixel or tile payload encoding stored in a preview buffer.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewFormat {
    /// Native SexOS `0x00RRGGBB` canvas pixels (4 bytes/pixel).
    Xrgb8888 = 1,
    /// 8-bit RGBA pixels (4 bytes/pixel).
    Rgba8888 = 2,
    /// Pre-rasterized spreadsheet cell tile / metadata stream.
    SheetCells = 3,
    /// Pre-rasterized document page tile / metadata stream.
    TextPage = 4,
}

impl PreviewFormat {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(PreviewFormat::Xrgb8888),
            2 => Some(PreviewFormat::Rgba8888),
            3 => Some(PreviewFormat::SheetCells),
            4 => Some(PreviewFormat::TextPage),
            _ => None,
        }
    }
}

/// Identifier of a double-buffered page/sheet slot inside [`SharedDocPreviewArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PreviewSlotId(pub usize);

/// Errors returned by [`SharedDocPreviewArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    InvalidPkuKey(u8),
    SlotNotFound(PreviewSlotId),
    WriteAlreadyInProgress(PreviewSlotId),
    BackBufferBusy {
        slot: PreviewSlotId,
        active_leases: u32,
    },
    NotPublished(PreviewSlotId),
    NotRoSealed(PreviewSlotId),
    OutOfBounds {
        offset: usize,
        len: usize,
        capacity: usize,
    },
    AlignmentViolation,
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArenaError::InvalidPkuKey(k) => write!(f, "invalid PKU key {k} (must be 1..=15)"),
            ArenaError::SlotNotFound(s) => write!(f, "preview slot {} not found", s.0),
            ArenaError::WriteAlreadyInProgress(s) => {
                write!(f, "preview slot {} already has an active write guard", s.0)
            }
            ArenaError::BackBufferBusy {
                slot,
                active_leases,
            } => write!(
                f,
                "preview slot {} back buffer busy with {active_leases} active reader lease(s)",
                slot.0
            ),
            ArenaError::NotPublished(s) => write!(f, "preview slot {} has not been published", s.0),
            ArenaError::NotRoSealed(s) => write!(f, "preview slot {} is not RO-sealed", s.0),
            ArenaError::OutOfBounds {
                offset,
                len,
                capacity,
            } => write!(
                f,
                "write offset={offset} len={len} exceeds max_bytes={capacity}"
            ),
            ArenaError::AlignmentViolation => write!(f, "64-byte cache-line alignment violated"),
        }
    }
}

/// 64-byte cache-line-aligned PKU seal & frame metadata for one preview buffer.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PkuSealDescriptor {
    pub pku_key: u8,
    /// Hardware PKU Write-Disable bit (`1` when RO-sealed).
    pub wd: u8,
    /// Hardware PKU Access-Disable bit (`0` when readable by consumers).
    pub ad: u8,
    /// `1` when sealed read-only (`WD=1, AD=0`), `0` while staging.
    pub sealed_ro: u8,
    pub consumer_pkru: u32,
    pub generation: u64,
    pub byte_len: u64,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub format: u32,
    pub doc_id: u64,
    pub page_or_sheet: u32,
    pub reserved: u32,
    pub content_hash: BlockDigest,
}

impl PkuSealDescriptor {
    const fn unsealed(doc_id: u64, page_or_sheet: u32, key: PkuKey) -> Self {
        Self {
            pku_key: key.as_u8(),
            wd: 0,
            ad: 0,
            sealed_ro: 0,
            consumer_pkru: key.pkru_field(PkuRights::Disabled),
            generation: 0,
            byte_len: 0,
            width: 0,
            height: 0,
            stride_bytes: 0,
            format: PreviewFormat::Xrgb8888 as u32,
            doc_id,
            page_or_sheet,
            reserved: 0,
            content_hash: [0u8; 32],
        }
    }

    /// Returns `true` iff this descriptor is RO-sealed with `WD=1, AD=0` and
    /// its `consumer_pkru` enforces `WD=1, AD=0` for `pku_key`.
    pub fn is_ro_sealed(&self) -> bool {
        let Ok(key) = PkuKey::new(self.pku_key) else {
            return false;
        };
        self.sealed_ro == 1
            && self.wd == 1
            && self.ad == 0
            && key.is_ro_sealed_in_pkru(self.consumer_pkru)
    }

    /// Returns the decoded [`PreviewFormat`].
    pub fn preview_format(&self) -> Option<PreviewFormat> {
        PreviewFormat::from_u32(self.format)
    }
}

/// Separate 64-byte cache line for reader lease refcounts to avoid false
/// sharing with [`PkuSealDescriptor`] or payload cache lines.
#[repr(C, align(64))]
struct LeaseCounter {
    active: AtomicU32,
}

impl LeaseCounter {
    const fn new() -> Self {
        Self {
            active: AtomicU32::new(0),
        }
    }
}

/// 64-byte cache-line-aligned preview buffer inside a double-buffered slot.
#[repr(C, align(64))]
pub struct PreviewBuffer {
    seal: PkuSealDescriptor,
    leases: LeaseCounter,
    lines: Vec<CacheLine>,
    max_bytes: Option<usize>,
}

impl PreviewBuffer {
    fn new(
        doc_id: u64,
        page_or_sheet: u32,
        key: PkuKey,
        initial_capacity_bytes: usize,
        max_bytes: Option<usize>,
    ) -> Self {
        let line_cap = initial_capacity_bytes.div_ceil(CACHE_LINE_BYTES);
        let lines = vec![CacheLine::ZERO; line_cap];
        Self {
            seal: PkuSealDescriptor::unsealed(doc_id, page_or_sheet, key),
            leases: LeaseCounter::new(),
            lines,
            max_bytes,
        }
    }

    fn compute_hash(&self) -> BlockDigest {
        blake3_hash_cache_lines(&self.lines, self.seal.byte_len)
    }
}

#[repr(C, align(64))]
struct PreviewChannel {
    slot_id: PreviewSlotId,
    doc_id: u64,
    page_or_sheet: u32,
    pku_key: PkuKey,
    front: AtomicU8,
    published_gen: AtomicU64,
    staging_idx: Option<u8>,
    buffers: [Arc<PreviewBuffer>; 2],
}

/// Receipt returned when a staged back buffer is sealed RO (`WD=1, AD=0`) and
/// flipped to the front.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreviewPublishReceipt {
    pub slot: PreviewSlotId,
    pub front_buffer_index: u8,
    pub generation: u64,
    pub byte_len: usize,
    pub consumer_pkru: u32,
    pub content_hash: BlockDigest,
}

/// Exclusive producer guard over the unsealed back buffer of a preview slot.
///
/// Call [`PreviewWriteGuard::commit`] to seal the buffer RO (`WD=1, AD=0`) and
/// atomically flip it to the front. Dropping without committing aborts cleanly
/// without disturbing the published front buffer.
pub struct PreviewWriteGuard<'a> {
    channel: &'a mut PreviewChannel,
    back_idx: usize,
    committed: bool,
}

impl<'a> PreviewWriteGuard<'a> {
    fn buf_mut(&mut self) -> &mut PreviewBuffer {
        Arc::get_mut(&mut self.channel.buffers[self.back_idx])
            .expect("back buffer verified unleased before guard creation")
    }

    /// Configures page/sheet pixel dimensions and format for this preview frame.
    pub fn set_geometry(
        &mut self,
        width: u32,
        height: u32,
        stride_bytes: u32,
        format: PreviewFormat,
    ) {
        let buf = self.buf_mut();
        buf.seal.width = width;
        buf.seal.height = height;
        buf.seal.stride_bytes = stride_bytes;
        buf.seal.format = format as u32;
    }

    /// Writes `data` at `offset` into the 64B-aligned back buffer, extending
    /// logical `byte_len` if `offset + data.len() > byte_len`.
    pub fn write_bytes(&mut self, offset: usize, data: &[u8]) -> Result<(), ArenaError> {
        let end = offset.checked_add(data.len()).ok_or(ArenaError::OutOfBounds {
            offset,
            len: data.len(),
            capacity: usize::MAX,
        })?;
        let buf = self.buf_mut();
        if let Some(limit) = buf.max_bytes {
            if end > limit {
                return Err(ArenaError::OutOfBounds {
                    offset,
                    len: data.len(),
                    capacity: limit,
                });
            }
        }
        let needed_lines = end.div_ceil(CACHE_LINE_BYTES);
        if buf.lines.len() < needed_lines {
            let add = needed_lines - buf.lines.len();
            buf.lines.try_reserve(add).map_err(|_| ArenaError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: buf.lines.len().saturating_mul(CACHE_LINE_BYTES),
            })?;
            buf.lines.resize(needed_lines, CacheLine::ZERO);
        }

        let mut pos = offset;
        let mut src = data;
        while !src.is_empty() {
            let line_idx = pos / CACHE_LINE_BYTES;
            let line_off = pos % CACHE_LINE_BYTES;
            let take = (CACHE_LINE_BYTES - line_off).min(src.len());
            buf.lines[line_idx].0[line_off..line_off + take].copy_from_slice(&src[..take]);
            pos += take;
            src = &src[take..];
        }
        if (end as u64) > buf.seal.byte_len {
            buf.seal.byte_len = end as u64;
        }
        Ok(())
    }

    /// Replaces the entire staged payload with `data` starting at byte 0.
    pub fn write_all(&mut self, data: &[u8]) -> Result<(), ArenaError> {
        {
            let buf = self.buf_mut();
            buf.seal.byte_len = 0;
        }
        self.write_bytes(0, data)
    }

    /// Convenience helper for `sex-office` `Canvas` `0x00RRGGBB` pixel buffers.
    pub fn write_pixels_xrgb(
        &mut self,
        width: u32,
        height: u32,
        pixels: &[u32],
    ) -> Result<(), ArenaError> {
        let stride_bytes = width.checked_mul(4).ok_or(ArenaError::OutOfBounds {
            offset: 0,
            len: pixels.len(),
            capacity: usize::MAX,
        })?;
        let needed_bytes = pixels.len().checked_mul(4).ok_or(ArenaError::OutOfBounds {
            offset: 0,
            len: pixels.len(),
            capacity: usize::MAX,
        })?;
        let buf = self.buf_mut();
        if let Some(limit) = buf.max_bytes {
            if needed_bytes > limit {
                return Err(ArenaError::OutOfBounds {
                    offset: 0,
                    len: needed_bytes,
                    capacity: limit,
                });
            }
        }
        let needed_lines = needed_bytes.div_ceil(CACHE_LINE_BYTES);
        if buf.lines.len() < needed_lines {
            let add = needed_lines - buf.lines.len();
            buf.lines.try_reserve(add).map_err(|_| ArenaError::OutOfBounds {
                offset: 0,
                len: needed_bytes,
                capacity: buf.lines.len().saturating_mul(CACHE_LINE_BYTES),
            })?;
            buf.lines.resize(needed_lines, CacheLine::ZERO);
        }
        buf.seal.byte_len = needed_bytes as u64;
        buf.seal.width = width;
        buf.seal.height = height;
        buf.seal.stride_bytes = stride_bytes;
        buf.seal.format = PreviewFormat::Xrgb8888 as u32;
        let mut chunks = pixels.chunks_exact(16);
        let mut line_idx = 0usize;
        for chunk in &mut chunks {
            let dst = &mut buf.lines[line_idx].0;
            for j in 0..16 {
                let b = chunk[j].to_le_bytes();
                let off = j * 4;
                dst[off] = b[0];
                dst[off + 1] = b[1];
                dst[off + 2] = b[2];
                dst[off + 3] = b[3];
            }
            line_idx += 1;
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let dst = &mut buf.lines[line_idx].0;
            for (j, &px) in rem.iter().enumerate() {
                let b = px.to_le_bytes();
                let off = j * 4;
                dst[off] = b[0];
                dst[off + 1] = b[1];
                dst[off + 2] = b[2];
                dst[off + 3] = b[3];
            }
        }
        Ok(())
    }

    /// Seals the staged buffer read-only under PKU (`WD=1, AD=0`), hashes the
    /// payload, and atomically flips it to the published front buffer.
    pub fn commit(mut self) -> PreviewPublishReceipt {
        let next_gen = self.channel.published_gen.load(Ordering::Acquire) + 1;
        let key = self.channel.pku_key;
        let slot = self.channel.slot_id;
        let back_idx = self.back_idx;

        let (byte_len, consumer_pkru, content_hash) = {
            let buf = self.buf_mut();
            let hash = buf.compute_hash();
            let pkru = key.reader_pkru();
            buf.seal.pku_key = key.as_u8();
            buf.seal.wd = 1;
            buf.seal.ad = 0;
            buf.seal.sealed_ro = 1;
            buf.seal.consumer_pkru = pkru;
            buf.seal.generation = next_gen;
            buf.seal.content_hash = hash;
            (buf.seal.byte_len as usize, pkru, hash)
        };

        self.channel.published_gen.store(next_gen, Ordering::Release);
        self.channel.front.store(back_idx as u8, Ordering::Release);
        self.channel.staging_idx = None;
        self.committed = true;

        PreviewPublishReceipt {
            slot,
            front_buffer_index: back_idx as u8,
            generation: next_gen,
            byte_len,
            consumer_pkru,
            content_hash,
        }
    }
}

impl Drop for PreviewWriteGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.channel.staging_idx = None;
        }
    }
}

/// RAII zero-copy reader lease on a RO-sealed PKU (`WD=1, AD=0`) preview buffer.
///
/// Holding a `PreviewLease` guarantees the underlying 64B-aligned buffer cannot
/// be overwritten by the producer until all leases on that buffer drop.
pub struct PreviewLease {
    buf: Arc<PreviewBuffer>,
    consumer: PreviewConsumer,
    buffer_index: u8,
}

impl PreviewLease {
    /// Returns which consumer (`silk-shell`, `files`, `cabaret`, etc.) holds this lease.
    pub fn consumer(&self) -> PreviewConsumer {
        self.consumer
    }

    /// Returns which buffer (`0` or `1`) in the double-buffered slot this lease pins.
    pub fn buffer_index(&self) -> u8 {
        self.buffer_index
    }

    /// Returns the 64B-aligned PKU seal descriptor for this preview frame.
    pub fn seal(&self) -> &PkuSealDescriptor {
        &self.buf.seal
    }

    /// Verifies that the leased buffer is RO-sealed with `WD=1, AD=0`.
    pub fn is_ro_sealed(&self) -> bool {
        self.buf.seal.is_ro_sealed()
    }

    /// Verifies that both the [`PreviewBuffer`] header and backing [`CacheLine`]
    /// slice are 64-byte cache-line aligned.
    pub fn is_64b_aligned(&self) -> bool {
        let buf_ptr = (&*self.buf as *const PreviewBuffer) as usize;
        let data_ok = if self.buf.lines.is_empty() {
            true
        } else {
            (self.buf.lines.as_ptr() as usize) % CACHE_LINE_BYTES == 0
        };
        align_of::<PreviewBuffer>() == CACHE_LINE_BYTES
            && align_of::<PkuSealDescriptor>() == CACHE_LINE_BYTES
            && size_of::<PkuSealDescriptor>() % CACHE_LINE_BYTES == 0
            && buf_ptr % CACHE_LINE_BYTES == 0
            && data_ok
    }

    /// Returns the logical byte length of the published preview payload.
    pub fn byte_len(&self) -> usize {
        self.buf.seal.byte_len as usize
    }

    /// Returns the BLAKE3 digest of the published preview payload.
    pub fn content_hash(&self) -> BlockDigest {
        self.buf.seal.content_hash
    }

    /// Zero-copy slice of 64-byte aligned cache lines covering the payload.
    pub fn cache_lines(&self) -> &[CacheLine] {
        let used = self.byte_len().div_ceil(CACHE_LINE_BYTES);
        &self.buf.lines[..used.min(self.buf.lines.len())]
    }

    /// Zero-copy borrow of cache line `line_idx`, clamped to `byte_len` on the
    /// final line.
    pub fn line_bytes(&self, line_idx: usize) -> Option<&[u8]> {
        let total = self.byte_len();
        let start = line_idx.checked_mul(CACHE_LINE_BYTES)?;
        if start >= total {
            return None;
        }
        let line = self.buf.lines.get(line_idx)?;
        let valid = (total - start).min(CACHE_LINE_BYTES);
        Some(&line.0[..valid])
    }

    /// Copies bytes starting at `offset` into `dst`, returning the number of
    /// bytes read.
    pub fn copy_out(&self, offset: usize, dst: &mut [u8]) -> usize {
        let total = self.byte_len();
        if offset >= total || dst.is_empty() {
            return 0;
        }
        let mut rem = (total - offset).min(dst.len());
        let mut written = 0usize;
        let mut pos = offset;
        while rem > 0 {
            let line_idx = pos / CACHE_LINE_BYTES;
            let line_off = pos % CACHE_LINE_BYTES;
            let Some(line) = self.buf.lines.get(line_idx) else {
                break;
            };
            let take = (CACHE_LINE_BYTES - line_off).min(rem);
            dst[written..written + take]
                .copy_from_slice(&line.0[line_off..line_off + take]);
            written += take;
            pos += take;
            rem -= take;
        }
        written
    }

    /// Reads an `Xrgb8888` pixel at `(x, y)` directly from the RO-sealed 64B
    /// cache lines without copying the buffer.
    pub fn read_pixel_xrgb(&self, x: u32, y: u32) -> Option<u32> {
        let s = &self.buf.seal;
        if x >= s.width || y >= s.height {
            return None;
        }
        let row_off = (y as usize).checked_mul(s.stride_bytes as usize)?;
        let col_off = (x as usize).checked_mul(4)?;
        let byte_off = row_off.checked_add(col_off)?;
        if byte_off.checked_add(4)? > self.byte_len() {
            return None;
        }
        let line_idx = byte_off / CACHE_LINE_BYTES;
        let line_off = byte_off % CACHE_LINE_BYTES;
        let line = self.buf.lines.get(line_idx)?;
        if line_off + 4 <= CACHE_LINE_BYTES {
            Some(u32::from_le_bytes([
                line.0[line_off],
                line.0[line_off + 1],
                line.0[line_off + 2],
                line.0[line_off + 3],
            ]))
        } else {
            let mut raw = [0u8; 4];
            self.copy_out(byte_off, &mut raw);
            Some(u32::from_le_bytes(raw))
        }
    }

    /// Re-computes BLAKE3 over the leased payload and checks it against the
    /// sealed `content_hash`.
    pub fn verify_integrity(&self) -> bool {
        self.is_ro_sealed() && self.buf.compute_hash() == self.buf.seal.content_hash
    }

    /// Number of active reader leases currently pinning this exact buffer.
    pub fn active_leases_on_buffer(&self) -> u32 {
        self.buf.leases.active.load(Ordering::Acquire)
    }
}

impl Drop for PreviewLease {
    fn drop(&mut self) {
        self.buf.leases.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// 64B cache-line-aligned double-buffered RO-sealed PKU (`WD=1, AD=0`) preview
/// bank for zero-copy handoff from `assuit`/`abacus`/`spreadeagle` to
/// `silk-shell`, `files`, and `cabaret`.
pub struct SharedDocPreviewArena {
    channels: Vec<PreviewChannel>,
}

impl SharedDocPreviewArena {
    /// Creates an empty preview bank.
    pub fn new() -> Self {
        Self {
            channels: Vec::new(),
        }
    }

    /// Allocates a new double-buffered preview slot bound to `pku_key` (`1..=15`)
    /// with `initial_capacity_bytes` pre-reserved per buffer.
    pub fn allocate_slot(
        &mut self,
        doc_id: u64,
        page_or_sheet: u32,
        pku_key: PkuKey,
        initial_capacity_bytes: usize,
        max_bytes: Option<usize>,
    ) -> PreviewSlotId {
        let slot_id = PreviewSlotId(self.channels.len());
        let buf_a = Arc::new(PreviewBuffer::new(
            doc_id,
            page_or_sheet,
            pku_key,
            initial_capacity_bytes,
            max_bytes,
        ));
        let buf_b = Arc::new(PreviewBuffer::new(
            doc_id,
            page_or_sheet,
            pku_key,
            initial_capacity_bytes,
            max_bytes,
        ));
        self.channels.push(PreviewChannel {
            slot_id,
            doc_id,
            page_or_sheet,
            pku_key,
            front: AtomicU8::new(0),
            published_gen: AtomicU64::new(0),
            staging_idx: None,
            buffers: [buf_a, buf_b],
        });
        slot_id
    }

    /// Number of allocated preview slots.
    pub fn slot_count(&self) -> usize {
        self.channels.len()
    }

    /// Returns `(doc_id, page_or_sheet, pku_key)` for `slot`.
    pub fn slot_metadata(&self, slot: PreviewSlotId) -> Result<(u64, u32, PkuKey), ArenaError> {
        let ch = self
            .channels
            .get(slot.0)
            .ok_or(ArenaError::SlotNotFound(slot))?;
        Ok((ch.doc_id, ch.page_or_sheet, ch.pku_key))
    }

    /// Acquires exclusive producer write access to the inactive back buffer of
    /// `slot`. Fails with [`ArenaError::BackBufferBusy`] if any RAII
    /// [`PreviewLease`] is still pinning that back buffer.
    pub fn begin_write(&mut self, slot: PreviewSlotId) -> Result<PreviewWriteGuard<'_>, ArenaError> {
        let ch = self
            .channels
            .get_mut(slot.0)
            .ok_or(ArenaError::SlotNotFound(slot))?;
        if ch.staging_idx.is_some() {
            return Err(ArenaError::WriteAlreadyInProgress(slot));
        }
        let front_idx = ch.front.load(Ordering::Acquire) as usize;
        let back_idx = 1 - front_idx;

        let active = ch.buffers[back_idx].leases.active.load(Ordering::Acquire);
        if active > 0 || Arc::strong_count(&ch.buffers[back_idx]) > 1 {
            return Err(ArenaError::BackBufferBusy {
                slot,
                active_leases: active.max(1),
            });
        }

        // Unseal the back buffer for producer staging (WD=0, AD=0).
        let buf = Arc::get_mut(&mut ch.buffers[back_idx]).ok_or(ArenaError::BackBufferBusy {
            slot,
            active_leases: 1,
        })?;
        buf.seal.wd = 0;
        buf.seal.ad = 0;
        buf.seal.sealed_ro = 0;
        buf.seal.consumer_pkru = ch.pku_key.pkru_field(PkuRights::Disabled);

        ch.staging_idx = Some(back_idx as u8);
        Ok(PreviewWriteGuard {
            channel: ch,
            back_idx,
            committed: false,
        })
    }

    /// Acquires a zero-copy RAII reader lease on the currently published front
    /// buffer of `slot`, verifying it is RO-sealed under PKU (`WD=1, AD=0`).
    pub fn acquire_lease(
        &self,
        slot: PreviewSlotId,
        consumer: PreviewConsumer,
    ) -> Result<PreviewLease, ArenaError> {
        let ch = self
            .channels
            .get(slot.0)
            .ok_or(ArenaError::SlotNotFound(slot))?;
        if ch.published_gen.load(Ordering::Acquire) == 0 {
            return Err(ArenaError::NotPublished(slot));
        }
        let front_idx = ch.front.load(Ordering::Acquire) as usize;
        let buf = Arc::clone(&ch.buffers[front_idx]);
        if !buf.seal.is_ro_sealed() {
            return Err(ArenaError::NotRoSealed(slot));
        }
        buf.leases.active.fetch_add(1, Ordering::AcqRel);
        Ok(PreviewLease {
            buf,
            consumer,
            buffer_index: front_idx as u8,
        })
    }

    /// Inspects the published front buffer's [`PkuSealDescriptor`].
    pub fn front_seal(&self, slot: PreviewSlotId) -> Result<PkuSealDescriptor, ArenaError> {
        let ch = self
            .channels
            .get(slot.0)
            .ok_or(ArenaError::SlotNotFound(slot))?;
        if ch.published_gen.load(Ordering::Acquire) == 0 {
            return Err(ArenaError::NotPublished(slot));
        }
        let front_idx = ch.front.load(Ordering::Acquire) as usize;
        Ok(ch.buffers[front_idx].seal)
    }

    /// Returns `(front_leases, back_leases)` currently active on `slot`.
    pub fn active_leases(&self, slot: PreviewSlotId) -> Result<(u32, u32), ArenaError> {
        let ch = self
            .channels
            .get(slot.0)
            .ok_or(ArenaError::SlotNotFound(slot))?;
        let front_idx = ch.front.load(Ordering::Acquire) as usize;
        let back_idx = 1 - front_idx;
        Ok((
            ch.buffers[front_idx].leases.active.load(Ordering::Acquire),
            ch.buffers[back_idx].leases.active.load(Ordering::Acquire),
        ))
    }
}

impl Default for SharedDocPreviewArena {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Comprehensive Host Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_matches_official_vectors() {
        // Official BLAKE3 empty string vector
        assert_eq!(
            digest_hex(&blake3_hash(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        // Official BLAKE3 "abc" vector
        assert_eq!(
            digest_hex(&blake3_hash(b"abc")),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        // Multi-chunk (> 1024 B) deterministic vector & incremental equivalence
        let mut msg = Vec::with_capacity(4097);
        for i in 0..4097 {
            msg.push((i % 251) as u8);
        }
        let oneshot = blake3_hash(&msg);
        let mut inc = Blake3Hasher::new();
        inc.update(&msg[..1000]);
        inc.update(&msg[1000..2500]);
        inc.update(&msg[2500..]);
        assert_eq!(oneshot, inc.finalize());
        assert_eq!(
            format_blake3_uri(&oneshot),
            format!("hash://blake3:{}", digest_hex(&oneshot))
        );
    }

    #[test]
    fn cow_store_deduplicates_unchanged_blocks_across_saves() {
        let mut store = CowDocStore::new(DocKind::Spreadeagle, 128).unwrap();
        let mut doc = vec![0xAAu8; 512]; // 4 blocks of 128 bytes
        for (i, b) in doc.iter_mut().enumerate() {
            *b = ((i / 128) as u8).wrapping_mul(17).wrapping_add((i % 128) as u8);
        }

        let r1 = store.commit_full(&doc, "initial").unwrap();
        assert_eq!(r1.total_blocks, 4);
        assert_eq!(r1.new_blocks, 4);
        assert_eq!(r1.deduplicated_blocks, 0);
        assert_eq!(store.stored_block_count(), 4);

        // Mutate only block 2 via full save -> 3 blocks must deduplicate!
        let mut doc2 = doc.clone();
        doc2[260] ^= 0xFF;
        let r2 = store.commit_full(&doc2, "cell-edit").unwrap();
        assert_eq!(r2.total_blocks, 4);
        assert_eq!(r2.new_blocks, 1);
        assert_eq!(r2.deduplicated_blocks, 3);
        assert_eq!(store.stored_block_count(), 5);
        assert!(r2.wal_bytes_appended < r1.wal_bytes_appended);

        // Incremental range patch touching only block 1
        let r3 = store
            .commit_patch(140, b"ABACUS-FORMULA", None, "patch-b1")
            .unwrap();
        assert_eq!(r3.total_blocks, 4);
        assert_eq!(r3.new_blocks, 1);
        assert_eq!(r3.deduplicated_blocks, 3);
        assert_eq!(store.stored_block_count(), 6);

        assert_eq!(store.diff_blocks(r1.snapshot_id, r2.snapshot_id).unwrap(), vec![2]);
        assert_eq!(store.diff_blocks(r2.snapshot_id, r3.snapshot_id).unwrap(), vec![1]);

        let expected_v3 = {
            let mut d = doc2.clone();
            d[140..140 + 14].copy_from_slice(b"ABACUS-FORMULA");
            d
        };
        assert_eq!(store.read_document(None).unwrap(), expected_v3);
        assert_eq!(store.read_document(Some(r1.snapshot_id)).unwrap(), doc);
        store.verify_wal().unwrap();
    }

    #[test]
    fn cow_store_o1_checkout_and_rollback_preserve_blocks() {
        let mut store = CowDocStore::new(DocKind::Assuit, 64).unwrap();
        let s1 = store.commit_full(&vec![1u8; 256], "v1").unwrap().snapshot_id;
        let s2 = store.commit_full(&vec![2u8; 256], "v2").unwrap().snapshot_id;
        let s3 = store.commit_full(&vec![3u8; 256], "v3").unwrap().snapshot_id;

        // Non-destructive O(1) checkout to v1 and back to v3
        store.checkout(s1).unwrap();
        assert_eq!(store.head(), Some(s1));
        assert_eq!(store.read_block(None, 0).unwrap(), &[1u8; 64]);
        store.checkout(s3).unwrap();
        assert_eq!(store.read_document(None).unwrap(), vec![3u8; 256]);

        // O(1) rollback to v2 drops v3 from active snapshots
        store.rollback(s2).unwrap();
        assert_eq!(store.head(), Some(s2));
        assert_eq!(store.snapshot_ids(), vec![s1, s2]);
        assert_eq!(store.read_document(None).unwrap(), vec![2u8; 256]);
        assert_eq!(
            store.read_document(Some(s3)).unwrap_err(),
            CowError::SnapshotNotFound(s3)
        );
        store.verify_wal().unwrap();
    }

    fn make_distinct_doc(seed: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add((i / 64) as u8).wrapping_mul(31).wrapping_add((i % 64) as u8))
            .collect()
    }

    #[test]
    fn cow_store_torn_tail_crash_recovery_at_every_byte_offset() {
        let mut store = CowDocStore::new(DocKind::Abacus, 64).unwrap();
        let mut payload1 = make_distinct_doc(1, 192);
        payload1[100] = 0x42;
        let s1 = store.commit_full(&payload1, "save-1").unwrap().snapshot_id;

        let mut payload2 = payload1.clone();
        payload2[150] = 0x99;
        let s2 = store.commit_full(&payload2, "save-2").unwrap().snapshot_id;

        let full_wal = store.wal_bytes().to_vec();
        let s1_wal_end = {
            let mut probe = CowDocStore::new(DocKind::Abacus, 64).unwrap();
            probe.commit_full(&payload1, "save-1").unwrap();
            probe.wal_len()
        };

        // Simulate power loss truncating the WAL anywhere inside s2's PutBlock or CommitSnapshot!
        for cut in (s1_wal_end + 1)..full_wal.len() {
            let (recovered, report) = CowDocStore::recover_from_wal(&full_wal[..cut]).unwrap();
            assert_eq!(report.recovered_head, Some(s1));
            assert_eq!(report.valid_wal_bytes + report.truncated_tail_bytes, cut);
            assert!(
                report.truncated_tail_bytes > 0 || report.uncommitted_orphan_blocks == 1,
                "cut={cut} must either truncate torn tail or reclaim uncommitted PutBlock"
            );
            assert_eq!(recovered.read_document(None).unwrap(), payload1);
            // Any orphan PutBlock from s2 must be reclaimed automatically
            assert_eq!(recovered.stored_block_count(), 3);
            recovered.verify_wal().unwrap();
        }

        // Also test corrupting the trailing hash byte (bit-flip on last WAL byte)
        let mut flipped = full_wal.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        let (recovered, report) = CowDocStore::recover_from_wal(&flipped).unwrap();
        assert_eq!(report.recovered_head, Some(s1));
        assert!(report.truncated_tail_bytes > 0);
        assert_eq!(recovered.read_document(None).unwrap(), payload1);

        // Full intact WAL recovers s2 cleanly
        let (full_rec, full_rep) = CowDocStore::recover_from_wal(&full_wal).unwrap();
        assert_eq!(full_rep.recovered_head, Some(s2));
        assert_eq!(full_rep.truncated_tail_bytes, 0);
        assert_eq!(full_rec.read_document(None).unwrap(), payload2);
    }

    #[test]
    fn cow_store_compaction_reclaims_blocks_and_rebuilds_valid_wal() {
        let mut store = CowDocStore::new(DocKind::Assuit, 64).unwrap();
        let d1 = make_distinct_doc(1, 256);
        let d2 = make_distinct_doc(10, 256);
        let d3 = make_distinct_doc(20, 256);
        let d4 = make_distinct_doc(30, 256);
        let s1 = store.commit_full(&d1, "v1").unwrap().snapshot_id;
        let _s2 = store.commit_full(&d2, "v2").unwrap().snapshot_id;
        let s3 = store.commit_full(&d3, "v3").unwrap().snapshot_id;
        let s4 = store.commit_full(&d4, "v4").unwrap().snapshot_id;

        // Checkout s3 so head != newest before compacting to head-only
        store.checkout(s3).unwrap();
        let rep = store.compact(CompactionPolicy::KeepHeadOnly).unwrap();
        assert_eq!(rep.snapshots_before, 4);
        assert_eq!(rep.snapshots_after, 1);
        assert_eq!(rep.blocks_before, 16);
        assert_eq!(rep.blocks_after, 4);
        assert_eq!(rep.blocks_reclaimed, 12);
        assert!(rep.wal_bytes_after < rep.wal_bytes_before);

        assert_eq!(store.head(), Some(s3));
        assert_eq!(store.snapshot_ids(), vec![s3]);
        assert_eq!(store.read_document(None).unwrap(), d3);
        assert_eq!(
            store.read_document(Some(s4)).unwrap_err(),
            CowError::SnapshotNotFound(s4)
        );
        assert_eq!(
            store.read_document(Some(s1)).unwrap_err(),
            CowError::SnapshotNotFound(s1)
        );
        store.verify_wal().unwrap();

        // Compacted WAL must recover identically and continue accepting commits
        let (mut rec, rrep) = CowDocStore::recover_from_wal(store.wal_bytes()).unwrap();
        assert_eq!(rrep.recovered_head, Some(s3));
        assert_eq!(rrep.truncated_tail_bytes, 0);
        assert_eq!(rec.read_document(None).unwrap(), d3);

        let s5 = rec.commit_patch(0, b"NEXT", None, "v5").unwrap().snapshot_id;
        assert!(s5 > s4);
        rec.verify_wal().unwrap();
    }

    #[test]
    fn cow_store_patch_resize_and_compaction_policies() {
        let mut store = CowDocStore::new(DocKind::Custom(77), 64).unwrap();
        let s1 = store.commit_full(&make_distinct_doc(1, 100), "init").unwrap().snapshot_id;
        // Grow from 100 -> 200 bytes via patch
        let s2 = store.commit_patch(100, &[0xAB; 100], None, "grow").unwrap().snapshot_id;
        assert_eq!(store.head_info().unwrap().byte_len, 200);
        assert_eq!(store.block_hashes(Some(s2)).unwrap().len(), 4);

        // Shrink from 200 -> 80 bytes via patch
        let s3 = store.commit_patch(10, b"SHORT", Some(80), "shrink").unwrap().snapshot_id;
        assert_eq!(store.head_info().unwrap().byte_len, 80);
        assert_eq!(store.block_hashes(Some(s3)).unwrap().len(), 2);

        // RetainIds keeps s1 + head (s3), dropping s2
        let rep = store.compact(CompactionPolicy::RetainIds(vec![s1])).unwrap();
        assert_eq!(rep.snapshots_before, 3);
        assert_eq!(rep.snapshots_after, 2);
        assert_eq!(store.snapshot_ids(), vec![s1, s3]);

        // Recover preserves Custom(77) kind
        let (rec, _) = CowDocStore::recover_from_wal(store.wal_bytes()).unwrap();
        assert_eq!(rec.kind(), DocKind::Custom(77));
        assert_eq!(rec.block_size(), 64);
        assert_eq!(rec.snapshot_ids(), vec![s1, s3]);

        // KeepLatest(1) leaves only head
        let mut store2 = CowDocStore::with_default_blocks(DocKind::Assuit);
        store2.commit_full(b"alpha", "a").unwrap();
        let b = store2.commit_full(b"beta", "b").unwrap().snapshot_id;
        let rep2 = store2.compact(CompactionPolicy::KeepLatest(1)).unwrap();
        assert_eq!(rep2.snapshots_after, 1);
        assert_eq!(store2.snapshot_ids(), vec![b]);
    }

    #[test]
    fn pku_key_encoding_matches_wd1_ad0_contract() {
        assert_eq!(PkuKey::new(0), Err(ArenaError::InvalidPkuKey(0)));
        assert_eq!(PkuKey::new(16), Err(ArenaError::InvalidPkuKey(16)));

        let k5 = PkuKey::new(5).unwrap();
        let pkru = k5.reader_pkru();
        assert!(k5.is_ro_sealed_in_pkru(pkru));
        // Key 5 bits [11:10] must be 0b10 (WD=1, AD=0)
        assert_eq!((pkru >> 10) & 0b11, 0b10);
        // Key 0 stays RW (0b00)
        assert_eq!(pkru & 0b11, 0b00);
        // Other user keys stay disabled (0b11)
        assert_eq!((pkru >> 2) & 0b11, 0b11);
        assert!(!k5.is_ro_sealed_in_pkru(k5.pkru_field(PkuRights::ReadWrite)));
        assert!(!k5.is_ro_sealed_in_pkru(k5.pkru_field(PkuRights::Disabled)));
    }

    #[test]
    fn preview_arena_64b_alignment_double_buffer_and_raii_leases() {
        assert_eq!(align_of::<CacheLine>(), 64);
        assert_eq!(size_of::<CacheLine>(), 64);
        assert_eq!(align_of::<PkuSealDescriptor>(), 64);
        assert_eq!(size_of::<PkuSealDescriptor>() % 64, 0);
        assert_eq!(align_of::<PreviewBuffer>(), 64);
        assert_eq!(align_of::<PreviewChannel>(), 64);

        let mut arena = SharedDocPreviewArena::new();
        let key = PkuKey::new(7).unwrap();
        let slot = arena.allocate_slot(42, 0, key, 256, Some(4096));

        // Un-published slot rejects reader leases
        assert_eq!(
            arena.acquire_lease(slot, PreviewConsumer::SilkShell).err(),
            Some(ArenaError::NotPublished(slot))
        );

        // Producer writes frame 1 into back buffer (idx 1) and seals RO
        let mut wg1 = arena.begin_write(slot).unwrap();
        let pixels1 = [0x0011_2233u32; 16]; // 4x4 XRGB8888 (64 bytes)
        wg1.write_pixels_xrgb(4, 4, &pixels1).unwrap();
        let rec1 = wg1.commit();
        assert_eq!(rec1.generation, 1);
        assert_eq!(rec1.front_buffer_index, 1);
        assert!(key.is_ro_sealed_in_pkru(rec1.consumer_pkru));

        // Reader (silk-shell) acquires RAII lease on buffer 1
        let lease_shell = arena.acquire_lease(slot, PreviewConsumer::SilkShell).unwrap();
        assert!(lease_shell.is_ro_sealed());
        assert!(lease_shell.is_64b_aligned());
        assert!(lease_shell.verify_integrity());
        assert_eq!(lease_shell.buffer_index(), 1);
        assert_eq!(lease_shell.read_pixel_xrgb(2, 3), Some(0x0011_2233));

        // While silk-shell holds buffer 1, producer can STILL stage & commit frame 2 into buffer 0!
        let mut wg2 = arena.begin_write(slot).unwrap();
        let pixels2 = [0x00AA_BBCCu32; 16];
        wg2.write_pixels_xrgb(4, 4, &pixels2).unwrap();
        let rec2 = wg2.commit();
        assert_eq!(rec2.generation, 2);
        assert_eq!(rec2.front_buffer_index, 0);

        // Cabaret acquires lease on new front (buffer 0) while silk-shell still holds buffer 1!
        let lease_cabaret = arena.acquire_lease(slot, PreviewConsumer::Cabaret).unwrap();
        assert_eq!(lease_cabaret.buffer_index(), 0);
        assert_eq!(lease_cabaret.read_pixel_xrgb(0, 0), Some(0x00AA_BBCC));
        assert_eq!(lease_shell.read_pixel_xrgb(0, 0), Some(0x0011_2233));
        assert_eq!(arena.active_leases(slot).unwrap(), (1, 1));

        // Next begin_write targets back buffer (idx 1), which is STILL pinned by lease_shell!
        assert_eq!(
            arena.begin_write(slot).err(),
            Some(ArenaError::BackBufferBusy {
                slot,
                active_leases: 1,
            })
        );

        // Dropping silk-shell's RAII lease frees buffer 1 for producer overwrite
        drop(lease_shell);
        assert_eq!(arena.active_leases(slot).unwrap(), (1, 0));

        let mut wg3 = arena.begin_write(slot).unwrap();
        wg3.write_all(b"abacus-sheet-preview-v3").unwrap();
        let rec3 = wg3.commit();
        assert_eq!(rec3.generation, 3);
        assert_eq!(rec3.front_buffer_index, 1);

        let lease_files = arena.acquire_lease(slot, PreviewConsumer::Files).unwrap();
        assert_eq!(lease_files.line_bytes(0), Some(&b"abacus-sheet-preview-v3"[..]));
        assert!(lease_files.verify_integrity());

        // Original Cabaret lease on buffer 0 remained completely uncorrupted!
        assert!(lease_cabaret.verify_integrity());
        assert_eq!(lease_cabaret.read_pixel_xrgb(3, 3), Some(0x00AA_BBCC));
    }

    #[test]
    fn preview_arena_aborted_write_does_not_disturb_front_buffer() {
        let mut arena = SharedDocPreviewArena::new();
        let key = PkuKey::new(3).unwrap();
        let slot = arena.allocate_slot(99, 2, key, 128, Some(256));

        let mut wg = arena.begin_write(slot).unwrap();
        wg.write_all(b"stable-front-page").unwrap();
        wg.commit();

        // Start a write and drop without committing (abort).
        // Rust's &mut borrow on `PreviewWriteGuard` statically prevents a second
        // concurrent `begin_write` until the guard is dropped.
        {
            let mut aborted = arena.begin_write(slot).unwrap();
            aborted.write_all(b"partial-uncommitted").unwrap();
        }

        // Front buffer stays intact, and back buffer is reusable again
        let lease = arena.acquire_lease(slot, PreviewConsumer::Files).unwrap();
        assert_eq!(lease.line_bytes(0), Some(&b"stable-front-page"[..]));
        assert!(lease.verify_integrity());
        assert!(arena.begin_write(slot).is_ok());
    }

    #[test]
    fn preview_arena_enforces_bounds_and_multi_line_copy_out() {
        let mut arena = SharedDocPreviewArena::new();
        let key = PkuKey::new(15).unwrap();
        let slot = arena.allocate_slot(7, 1, key, 64, Some(200));

        let mut wg = arena.begin_write(slot).unwrap();
        assert_eq!(
            wg.write_bytes(150, &[0u8; 51]),
            Err(ArenaError::OutOfBounds {
                offset: 150,
                len: 51,
                capacity: 200
            })
        );
        let payload: Vec<u8> = (0..180u8).collect();
        wg.write_all(&payload).unwrap();
        wg.commit();

        let lease = arena.acquire_lease(slot, PreviewConsumer::SilkShell).unwrap();
        assert_eq!(lease.cache_lines().len(), 3);
        assert_eq!(lease.line_bytes(0).unwrap().len(), 64);
        assert_eq!(lease.line_bytes(1).unwrap().len(), 64);
        assert_eq!(lease.line_bytes(2).unwrap().len(), 52);
        assert_eq!(lease.line_bytes(3), None);

        let mut out = [0u8; 100];
        let n = lease.copy_out(50, &mut out);
        assert_eq!(n, 100);
        assert_eq!(&out[..], &payload[50..150]);
    }

    fn build_wal_frame(kind: WalOpKind, seq: u64, prev: &BlockDigest, payload: &[u8]) -> Vec<u8> {
        let hash = compute_wal_frame_hash(kind as u8, 0, seq, prev, payload);
        let mut frame = Vec::with_capacity(WAL_HEADER_LEN + payload.len() + WAL_TRAILER_LEN);
        frame.extend_from_slice(&WAL_MAGIC);
        frame.extend_from_slice(&WAL_VERSION.to_le_bytes());
        frame.push(kind as u8);
        frame.push(0);
        frame.extend_from_slice(&seq.to_le_bytes());
        frame.extend_from_slice(prev);
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload);
        frame.extend_from_slice(&hash);
        frame
    }

    fn build_raw_commit_payload(
        id: SnapshotId,
        parent: Option<SnapshotId>,
        kind: DocKind,
        byte_len: u64,
        block_size: usize,
        label: &str,
        blocks: &[BlockDigest],
    ) -> Vec<u8> {
        let root_hash = compute_root_hash(kind, byte_len, block_size, blocks);
        let label_bytes = label.as_bytes();
        let mut out = Vec::new();
        out.extend_from_slice(&id.0.to_le_bytes());
        out.push(if parent.is_some() { 1 } else { 0 });
        out.extend_from_slice(&parent.map_or(0, |p| p.0).to_le_bytes());
        out.extend_from_slice(&kind.encode());
        out.extend_from_slice(&byte_len.to_le_bytes());
        out.extend_from_slice(&(block_size as u32).to_le_bytes());
        out.extend_from_slice(&root_hash);
        out.extend_from_slice(&(label_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(label_bytes);
        out.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
        for b in blocks {
            out.extend_from_slice(b);
        }
        out
    }

    #[test]
    fn wal_rejects_crafted_byte_len_u64_max_without_allocating() {
        let payload = build_raw_commit_payload(
            SnapshotId(1),
            None,
            DocKind::Assuit,
            u64::MAX,
            DEFAULT_BLOCK_SIZE,
            "oom",
            &[],
        );
        assert!(decode_commit_snapshot_payload(&payload).is_none());

        let wal = build_wal_frame(WalOpKind::CommitSnapshot, 1, &[0u8; 32], &payload);
        assert_eq!(
            CowDocStore::recover_from_wal(&wal).err(),
            Some(CowError::CorruptWalRecord { seq: 1, offset: 0 })
        );
    }

    #[test]
    fn wal_rejects_byte_len_exceeding_blocks_times_block_size() {
        let data = [0x42u8; 64];
        let digest = blake3_hash(&data);
        let put_payload = encode_put_block_payload(&digest, &data);
        let wal1 = build_wal_frame(WalOpKind::PutBlock, 1, &[0u8; 32], &put_payload);
        let prev = compute_wal_frame_hash(WalOpKind::PutBlock as u8, 0, 1, &[0u8; 32], &put_payload);

        // Claims 65 bytes with only 1 block of 64 bytes -> must reject CommitSnapshot
        let commit_payload = build_raw_commit_payload(
            SnapshotId(1),
            None,
            DocKind::Spreadeagle,
            65,
            64,
            "too-long",
            &[digest],
        );
        assert!(decode_commit_snapshot_payload(&commit_payload).is_none());

        let mut wal = wal1;
        wal.extend_from_slice(&build_wal_frame(
            WalOpKind::CommitSnapshot,
            2,
            &prev,
            &commit_payload,
        ));
        let (store, rep) = CowDocStore::recover_from_wal(&wal).unwrap();
        assert_eq!(rep.recovered_head, None);
        assert_eq!(rep.recovered_snapshots, 0);
        assert_eq!(rep.uncommitted_orphan_blocks, 1);
        assert!(rep.truncated_tail_bytes > 0);
        assert_eq!(store.stored_block_count(), 0);
    }

    #[test]
    fn wal_rejects_huge_block_count_and_oversized_document() {
        let data = [0x11u8; 64];
        let digest = blake3_hash(&data);
        // Crafted block_count = u32::MAX with short payload
        let mut crafted = build_raw_commit_payload(
            SnapshotId(1),
            None,
            DocKind::Abacus,
            64,
            64,
            "huge-blocks",
            &[],
        );
        let len = crafted.len();
        crafted[len - 4..len].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_commit_snapshot_payload(&crafted).is_none());

        // Claims 0 bytes with 1 block -> invalid geometry
        let empty_with_block = build_raw_commit_payload(
            SnapshotId(1),
            None,
            DocKind::Abacus,
            0,
            64,
            "empty-with-block",
            &[digest],
        );
        assert!(decode_commit_snapshot_payload(&empty_with_block).is_none());

        // Claims MAX_DOCUMENT_BYTES + 1
        let over_cap = build_raw_commit_payload(
            SnapshotId(1),
            None,
            DocKind::Assuit,
            MAX_DOCUMENT_BYTES + 1,
            MAX_BLOCK_SIZE,
            "over-cap",
            &[],
        );
        assert!(decode_commit_snapshot_payload(&over_cap).is_none());

        // PutBlock rejects len == 0 and len > MAX_BLOCK_SIZE
        let mut empty_blk = Vec::new();
        empty_blk.extend_from_slice(&blake3_hash(b""));
        empty_blk.extend_from_slice(&0u32.to_le_bytes());
        assert!(decode_put_block_payload(&empty_blk).is_none());

        let mut huge_blk = Vec::new();
        huge_blk.extend_from_slice(&[0u8; 32]);
        huge_blk.extend_from_slice(&((MAX_BLOCK_SIZE as u32) + 1).to_le_bytes());
        assert!(decode_put_block_payload(&huge_blk).is_none());

        // CompactCheckpoint rejects next_snapshot_id == 0
        let bad_ckpt = encode_compact_checkpoint_payload(DocKind::Assuit, 64, 0, None);
        assert!(decode_compact_checkpoint_payload(&bad_ckpt).is_none());
    }

    #[test]
    fn wal_truncated_after_checkpoint_clears_dangling_head() {
        let ckpt = encode_compact_checkpoint_payload(DocKind::Assuit, 64, 5, Some(SnapshotId(4)));
        let wal = build_wal_frame(WalOpKind::CompactCheckpoint, 1, &[0u8; 32], &ckpt);
        let (store, rep) = CowDocStore::recover_from_wal(&wal).unwrap();
        assert_eq!(rep.recovered_head, None);
        assert_eq!(store.head(), None);
        assert_eq!(rep.recovered_snapshots, 0);
    }

    #[test]
    fn wal_rejects_mid_stream_compact_checkpoint() {
        let mut store = CowDocStore::new(DocKind::Assuit, 64).unwrap();
        let doc = make_distinct_doc(7, 96);
        let s1 = store.commit_full(&doc, "v1").unwrap().snapshot_id;
        let orig_wal_len = store.wal_len();
        let orig_seq = store.wal_seq();
        let orig_head_hash = store.wal_head_hash();

        // Append a crafted mid-stream CompactCheckpoint trying to mutate kind, block_size, next_snapshot_id, and head.
        let bad_ckpt = encode_compact_checkpoint_payload(DocKind::Custom(999), 512, 999, None);
        let mut wal = store.wal_bytes().to_vec();
        wal.extend_from_slice(&build_wal_frame(
            WalOpKind::CompactCheckpoint,
            orig_seq + 1,
            &orig_head_hash,
            &bad_ckpt,
        ));

        let (rec, rep) = CowDocStore::recover_from_wal(&wal).unwrap();
        assert_eq!(rep.valid_wal_bytes, orig_wal_len);
        assert!(rep.truncated_tail_bytes > 0);
        assert_eq!(rec.kind(), DocKind::Assuit);
        assert_eq!(rec.block_size(), 64);
        assert_eq!(rec.head(), Some(s1));
        assert_eq!(rec.next_snapshot_id, 2);
        assert_eq!(rec.read_document(Some(s1)).unwrap(), doc);
        rec.verify_wal().unwrap();
    }

    #[test]
    fn commit_precheck_leaves_wal_and_blocks_clean_on_rejection() {
        let mut store = CowDocStore::new(DocKind::Abacus, 64).unwrap();
        let huge_label = "x".repeat((u16::MAX as usize) + 1);
        assert_eq!(store.commit_full(b"alpha", &huge_label).err(), Some(CowError::TooLarge));
        assert_eq!(store.wal_len(), 0);
        assert_eq!(store.stored_block_count(), 0);

        store.next_snapshot_id = u64::MAX;
        assert_eq!(store.commit_full(b"beta", "ok").err(), Some(CowError::TooLarge));
        assert_eq!(store.wal_len(), 0);
        assert_eq!(store.stored_block_count(), 0);
        assert_eq!(store.commit_patch(0, b"beta", None, "ok").err(), Some(CowError::TooLarge));
        assert_eq!(store.wal_len(), 0);
        assert_eq!(store.stored_block_count(), 0);
    }

    #[test]
    fn preview_arena_rejects_huge_offset_without_oom() {
        let mut arena = SharedDocPreviewArena::new();
        let key = PkuKey::new(2).unwrap();
        let slot = arena.allocate_slot(1, 0, key, 64, None);
        let mut wg = arena.begin_write(slot).unwrap();
        assert!(matches!(
            wg.write_bytes(usize::MAX - 10, b"hi"),
            Err(ArenaError::OutOfBounds { .. })
        ));
    }

    #[test]
    fn wal_rejects_mismatched_actual_block_bytes_on_recovery() {
        // Real stored block is only 10 bytes, but snapshot claims byte_len = 64 with block_size = 64.
        let data = [0x5Au8; 10];
        let digest = blake3_hash(&data);
        let put_payload = encode_put_block_payload(&digest, &data);
        let wal1 = build_wal_frame(WalOpKind::PutBlock, 1, &[0u8; 32], &put_payload);
        let prev = compute_wal_frame_hash(WalOpKind::PutBlock as u8, 0, 1, &[0u8; 32], &put_payload);

        let commit_payload = build_raw_commit_payload(
            SnapshotId(1),
            None,
            DocKind::Assuit,
            64,
            64,
            "short-block",
            &[digest],
        );
        let mut wal = wal1;
        wal.extend_from_slice(&build_wal_frame(
            WalOpKind::CommitSnapshot,
            2,
            &prev,
            &commit_payload,
        ));
        let (store, rep) = CowDocStore::recover_from_wal(&wal).unwrap();
        assert_eq!(rep.recovered_head, None);
        assert_eq!(rep.recovered_snapshots, 0);
        assert!(rep.truncated_tail_bytes > 0);
        assert_eq!(store.stored_block_count(), 0);
    }

    #[test]
    fn read_document_rejects_tampered_byte_len_without_allocating() {
        let mut store = CowDocStore::new(DocKind::Assuit, 64).unwrap();
        let snap = store.commit_full(b"hello world", "v1").unwrap().snapshot_id;
        // Tamper snapshot metadata in-place as if corrupted in memory
        let rec = store.snapshots.get_mut(&snap).unwrap();
        rec.info.byte_len = u64::MAX;
        rec.info.root_hash = compute_root_hash(
            rec.info.kind,
            rec.info.byte_len,
            rec.info.block_size,
            &rec.blocks,
        );
        assert_eq!(store.read_document(Some(snap)).err(), Some(CowError::TooLarge));
    }

    #[test]
    fn wal_valid_roundtrip_and_rollback_u64_max_guard() {
        let mut store = CowDocStore::new(DocKind::Assuit, 64).unwrap();
        // Empty document round-trip
        let s0 = store.commit_full(b"", "empty").unwrap().snapshot_id;
        let s1 = store.commit_full(&make_distinct_doc(5, 130), "three-blocks").unwrap().snapshot_id;
        let (rec, rep) = CowDocStore::recover_from_wal(store.wal_bytes()).unwrap();
        assert_eq!(rep.recovered_head, Some(s1));
        assert_eq!(rep.recovered_snapshots, 2);
        assert_eq!(rep.truncated_tail_bytes, 0);
        assert_eq!(rec.read_document(Some(s0)).unwrap(), b"");
        assert_eq!(rec.read_document(Some(s1)).unwrap(), make_distinct_doc(5, 130));
        rec.verify_wal().unwrap();

        // Rollback target == u64::MAX must not panic or wrap (finish_commit refuses ID wrap)
        let mut store2 = CowDocStore::new(DocKind::Abacus, 64).unwrap();
        store2.next_snapshot_id = u64::MAX;
        assert_eq!(store2.commit_full(b"edge", "max-id").err(), Some(CowError::TooLarge));
        assert_eq!(store2.head(), None);

        // Even if an existing snapshot has id = u64::MAX, rollback keeps it without wrapping
        let mut store3 = CowDocStore::new(DocKind::Abacus, 64).unwrap();
        let s_ok = store3.commit_full(b"edge", "ok").unwrap().snapshot_id;
        let max_id = SnapshotId(u64::MAX);
        let rec = store3.snapshots.remove(&s_ok).unwrap();
        store3.snapshots.insert(max_id, rec);
        store3.head = Some(max_id);
        store3.rollback(max_id).unwrap();
        assert_eq!(store3.read_document(Some(max_id)).unwrap(), b"edge");
    }
}
