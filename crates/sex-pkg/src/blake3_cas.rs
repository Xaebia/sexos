// SPDX-License-Identifier: GPL-3.0-only
//! Unified BLAKE3 content-addressed object index (`hash://blake3:<hex>`).
//!
//! Deduplicates immutable byte payloads across all four SexOS storage subsystems:
//! - [`CasNamespace::Kaleidoscope`] — Kaleidoscope browser web/WASM/subresource cache
//! - [`CasNamespace::Patchwork`] — Patchwork signed `.sexpkg` packages & payloads
//! - [`CasNamespace::Sexbuild`] — `sexbuild` reproducible compiler/linker artifacts
//! - [`CasNamespace::SomaCraft`] — SOMA `.craft` agent/knowledge bundles
//!
//! Every object is addressed by its canonical `hash://blake3:<64-hex>` URI,
//! tracked with per-namespace reference counts and explicit GC pins, scrubbed
//! via BLAKE3-256 integrity verification, and reclaimed cleanly via pin/refcount GC.
//!
//! This module is strictly `#![no_std]` + `alloc` with `#![forbid(unsafe_code)]`
//! (inherited from the `sex-pkg` crate root) and includes a self-contained,
//! specification-exact BLAKE3-256 implementation with zero external dependencies.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Canonical URI scheme prefix for BLAKE3 content-addressed objects.
pub const HASH_URI_PREFIX: &str = "hash://blake3:";

// ---------------------------------------------------------------------------
// Specification-exact pure-Rust BLAKE3-256 hasher (no_std, forbid(unsafe_code))
// ---------------------------------------------------------------------------

const BLAKE3_OUT_LEN: usize = 32;
const BLAKE3_BLOCK_LEN: usize = 64;
const BLAKE3_CHUNK_LEN: usize = 1024;

const FLAG_CHUNK_START: u32 = 1 << 0;
const FLAG_CHUNK_END: u32 = 1 << 1;
const FLAG_PARENT: u32 = 1 << 2;
const FLAG_ROOT: u32 = 1 << 3;

const BLAKE3_IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[inline]
fn blake3_g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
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
fn blake3_round(state: &mut [u32; 16], m: &[u32; 16]) {
    // Columns
    blake3_g(state, 0, 4, 8, 12, m[0], m[1]);
    blake3_g(state, 1, 5, 9, 13, m[2], m[3]);
    blake3_g(state, 2, 6, 10, 14, m[4], m[5]);
    blake3_g(state, 3, 7, 11, 15, m[6], m[7]);
    // Diagonals
    blake3_g(state, 0, 5, 10, 15, m[8], m[9]);
    blake3_g(state, 1, 6, 11, 12, m[10], m[11]);
    blake3_g(state, 2, 7, 8, 13, m[12], m[13]);
    blake3_g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    for i in 0..16 {
        permuted[i] = m[MSG_PERMUTATION[i]];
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
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut block = *block_words;

    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);

    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
    }
    state
}

#[inline]
fn first_8_words(out: [u32; 16]) -> [u32; 8] {
    [
        out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
    ]
}

#[inline]
fn words_from_le_bytes(bytes: &[u8; BLAKE3_BLOCK_LEN]) -> [u32; 16] {
    let mut out = [0u32; 16];
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        out[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    out
}

#[derive(Clone, Copy)]
struct Blake3Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Blake3Output {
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
        let words = first_8_words(compress(
            &self.input_chaining_value,
            &self.block_words,
            0,
            self.block_len,
            self.flags | FLAG_ROOT,
        ));
        let mut out = [0u8; BLAKE3_OUT_LEN];
        for (i, word) in words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }
}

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
        BLAKE3_BLOCK_LEN * self.blocks_compressed as usize + self.block_len as usize
    }

    fn start_flag(&self) -> u32 {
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

    fn output(&self) -> Blake3Output {
        let block_words = words_from_le_bytes(&self.block);
        Blake3Output {
            input_chaining_value: self.chaining_value,
            block_words,
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.flags | self.start_flag() | FLAG_CHUNK_END,
        }
    }
}

fn parent_output(
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> Blake3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left_child_cv);
    block_words[8..].copy_from_slice(&right_child_cv);
    Blake3Output {
        input_chaining_value: key_words,
        block_words,
        counter: 0,
        block_len: BLAKE3_BLOCK_LEN as u32,
        flags: FLAG_PARENT | flags,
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

/// Incremental BLAKE3-256 streaming hasher (`#![no_std]`, `#![forbid(unsafe_code)]`).
pub struct Blake3Hasher {
    chunk_state: ChunkState,
    key_words: [u32; 8],
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: u8,
    flags: u32,
}

impl Default for Blake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3Hasher {
    /// Creates a new BLAKE3-256 hasher.
    pub fn new() -> Self {
        Self {
            chunk_state: ChunkState::new(BLAKE3_IV, 0, 0),
            key_words: BLAKE3_IV,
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

    /// Feeds bytes into the hasher.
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

    /// Finalizes the stream and returns its 32-byte [`Blake3Digest`].
    pub fn finalize(&self) -> Blake3Digest {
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
        Blake3Digest(output.root_hash_bytes())
    }
}

/// Computes the BLAKE3-256 digest of `data`.
pub fn blake3(data: &[u8]) -> Blake3Digest {
    let mut hasher = Blake3Hasher::new();
    hasher.update(data);
    hasher.finalize()
}

// ---------------------------------------------------------------------------
// Content-addressed digest & URI
// ---------------------------------------------------------------------------

/// 32-byte BLAKE3-256 content address (`hash://blake3:<64 lowercase hex>`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Blake3Digest(pub [u8; BLAKE3_OUT_LEN]);

impl Blake3Digest {
    /// Computes the BLAKE3-256 digest of `data`.
    pub fn hash(data: &[u8]) -> Self {
        blake3(data)
    }

    /// Returns the raw 32-byte digest.
    pub const fn as_bytes(&self) -> &[u8; BLAKE3_OUT_LEN] {
        &self.0
    }

    /// Formats the digest as 64 lowercase hex characters.
    pub fn to_hex(&self) -> String {
        crate::hex(&self.0)
    }

    /// Parses 64 hex characters into a [`Blake3Digest`].
    pub fn from_hex(hex: &str) -> Option<Self> {
        crate::unhex::<BLAKE3_OUT_LEN>(hex.as_bytes()).map(Self)
    }

    /// Formats the canonical `hash://blake3:<64 lowercase hex>` URI.
    pub fn to_uri(&self) -> String {
        format!("{HASH_URI_PREFIX}{}", self.to_hex())
    }

    /// Parses a `hash://blake3:<64 hex>` URI into a [`Blake3Digest`].
    pub fn parse_uri(uri: &str) -> Result<Self, CasError> {
        let hex = uri.strip_prefix(HASH_URI_PREFIX).ok_or(CasError::InvalidUri)?;
        if hex.len() != BLAKE3_OUT_LEN * 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CasError::InvalidUri);
        }
        Self::from_hex(hex).ok_or(CasError::InvalidUri)
    }
}

impl fmt::Display for Blake3Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(HASH_URI_PREFIX)?;
        for b in &self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Unified CAS namespaces, metadata, GC, and integrity verification
// ---------------------------------------------------------------------------

/// Subsystem domain referencing objects inside [`Blake3CasIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CasNamespace {
    /// Kaleidoscope web browser HTTP/asset/WASM cache.
    Kaleidoscope,
    /// Patchwork signed `.sexpkg` packages and extracted assets.
    Patchwork,
    /// `sexbuild` incremental compiler/linker build artifacts.
    Sexbuild,
    /// SOMA `.craft` agent, workflow, and knowledge bundles.
    SomaCraft,
}

impl CasNamespace {
    pub const ALL: [CasNamespace; 4] = [
        CasNamespace::Kaleidoscope,
        CasNamespace::Patchwork,
        CasNamespace::Sexbuild,
        CasNamespace::SomaCraft,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            CasNamespace::Kaleidoscope => "kaleidoscope",
            CasNamespace::Patchwork => "patchwork",
            CasNamespace::Sexbuild => "sexbuild",
            CasNamespace::SomaCraft => "soma-craft",
        }
    }
}

/// Logical named handle binding a subsystem key (URL, package ID, build target,
/// or `.craft` bundle path) to a `hash://blake3:<hex>` object.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CasRefKey {
    pub namespace: CasNamespace,
    pub key: String,
}

impl CasRefKey {
    pub fn new(namespace: CasNamespace, key: impl Into<String>) -> Self {
        Self { namespace, key: key.into() }
    }
}

/// Errors returned by [`Blake3CasIndex`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CasError {
    /// URI is not a valid `hash://blake3:<64-hex>` string.
    InvalidUri,
    /// Object digest or logical key does not exist in the index.
    NotFound,
    /// Stored or supplied bytes do not match the expected BLAKE3-256 digest.
    DigestMismatch {
        expected: Blake3Digest,
        actual: Blake3Digest,
    },
    /// Inserting the object would exceed the configured byte budget even after GC.
    QuotaExceeded,
    /// Attempted to decrement a refcount or pin count below zero.
    RefUnderflow,
    /// Reference count or pin count overflowed `u32::MAX`.
    RefOverflow,
}

/// Per-object accounting metadata in [`Blake3CasIndex`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CasObjectMeta {
    pub digest: Blake3Digest,
    pub size_bytes: u64,
    /// Active reference count (named bindings + direct retains).
    pub refcount: u32,
    /// Explicit GC pin count. Objects with `pin_count > 0` are exempt from GC even
    /// when `refcount == 0`.
    pub pin_count: u32,
    /// Per-namespace reference counts for cross-subsystem deduplication visibility.
    pub namespace_refs: BTreeMap<CasNamespace, u32>,
    /// Monotonic logical tick when the object was first inserted.
    pub created_tick: u64,
    /// Monotonic logical tick of the most recent read or deduplicated write.
    pub last_accessed_tick: u64,
}

impl CasObjectMeta {
    /// Returns the canonical `hash://blake3:<hex>` URI for this object.
    pub fn uri(&self) -> String {
        self.digest.to_uri()
    }

    /// Returns `true` when the object is eligible for garbage collection
    /// (`refcount == 0 && pin_count == 0`).
    pub const fn is_collectible(&self) -> bool {
        self.refcount == 0 && self.pin_count == 0
    }

    /// Returns the set of namespaces currently holding references to this object.
    pub fn active_namespaces(&self) -> BTreeSet<CasNamespace> {
        self.namespace_refs
            .iter()
            .filter_map(|(&ns, &count)| (count > 0).then_some(ns))
            .collect()
    }
}

#[derive(Clone, Debug)]
struct CasRecord {
    meta: CasObjectMeta,
    payload: Vec<u8>,
}

/// Summary of one garbage-collection pass over [`Blake3CasIndex`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CasGcReport {
    pub collected_objects: usize,
    pub freed_bytes: u64,
    pub remaining_objects: usize,
    pub remaining_bytes: u64,
}

/// Summary of a full-store BLAKE3 integrity scrub.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CasIntegrityReport {
    pub checked_objects: usize,
    pub verified_bytes: u64,
    pub corrupted: Vec<Blake3Digest>,
}

impl CasIntegrityReport {
    pub fn is_clean(&self) -> bool {
        self.corrupted.is_empty()
    }
}

/// Aggregate operational statistics for [`Blake3CasIndex`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CasStats {
    pub object_count: usize,
    pub named_ref_count: usize,
    pub total_bytes: u64,
    pub max_bytes: Option<u64>,
    pub pinned_objects: usize,
    pub unreferenced_objects: usize,
    pub dedup_hits: u64,
    pub bytes_saved_by_dedup: u64,
    pub gc_runs: u64,
    pub gc_collected_objects: u64,
    pub gc_freed_bytes: u64,
    pub integrity_checks: u64,
    pub integrity_failures: u64,
    /// Count of unique objects currently referenced by each subsystem namespace.
    pub objects_by_namespace: BTreeMap<CasNamespace, usize>,
}

/// Unified `#![no_std]` + `alloc` BLAKE3 content-addressed object index.
///
/// Maps `hash://blake3:<hex>` digests across Kaleidoscope web cache, Patchwork
/// packages, `sexbuild` artifacts, and SOMA `.craft` bundles with cross-subsystem
/// deduplication, pin/refcount garbage collection, and BLAKE3 integrity verification.
#[derive(Clone, Debug, Default)]
pub struct Blake3CasIndex {
    objects: BTreeMap<Blake3Digest, CasRecord>,
    named_refs: BTreeMap<CasRefKey, Blake3Digest>,
    total_bytes: u64,
    max_bytes: Option<u64>,
    tick: u64,
    dedup_hits: u64,
    bytes_saved_by_dedup: u64,
    gc_runs: u64,
    gc_collected_objects: u64,
    gc_freed_bytes: u64,
    integrity_checks: u64,
    integrity_failures: u64,
}

impl Blake3CasIndex {
    /// Creates an unbounded unified BLAKE3 CAS index.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a unified BLAKE3 CAS index enforcing a maximum byte budget.
    ///
    /// When a new (non-deduplicated) insert would exceed `max_bytes`, the index
    /// automatically collects unreferenced, unpinned objects in LRU order before
    /// failing with [`CasError::QuotaExceeded`].
    pub fn with_budget(max_bytes: u64) -> Self {
        Self {
            max_bytes: Some(max_bytes),
            ..Self::default()
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    /// Verifies that `payload` hashes to `expected_uri` (`hash://blake3:<hex>`).
    pub fn verify_bytes_against_uri(expected_uri: &str, payload: &[u8]) -> Result<Blake3Digest, CasError> {
        let expected = Blake3Digest::parse_uri(expected_uri)?;
        let actual = blake3(payload);
        if !crate::ct_eq_32(&actual.0, &expected.0) {
            return Err(CasError::DigestMismatch { expected, actual });
        }
        Ok(expected)
    }

    /// Inserts or deduplicates `payload` under `namespace`, returning its
    /// [`Blake3Digest`] (`hash://blake3:<hex>`).
    ///
    /// Increments the object's `refcount` and `namespace` refcount by 1.
    pub fn put(&mut self, namespace: CasNamespace, payload: &[u8]) -> Result<Blake3Digest, CasError> {
        let digest = blake3(payload);
        self.insert_with_digest(namespace, digest, payload)?;
        Ok(digest)
    }

    /// Inserts `payload` only if its BLAKE3-256 digest matches `expected_uri`.
    pub fn put_verified(
        &mut self,
        namespace: CasNamespace,
        expected_uri: &str,
        payload: &[u8],
    ) -> Result<Blake3Digest, CasError> {
        let digest = Self::verify_bytes_against_uri(expected_uri, payload)?;
        self.insert_with_digest(namespace, digest, payload)?;
        Ok(digest)
    }

    /// Inserts or deduplicates `payload` and binds `(namespace, key)` to its digest.
    ///
    /// If `(namespace, key)` was previously bound to a *different* digest, the old
    /// digest's reference count is decremented automatically (making it eligible for
    /// GC once unreferenced and unpinned). Rebinding to the *same* digest is idempotent
    /// and does not double-count references.
    pub fn put_named(
        &mut self,
        namespace: CasNamespace,
        key: impl Into<String>,
        payload: &[u8],
    ) -> Result<Blake3Digest, CasError> {
        let digest = blake3(payload);
        let ref_key = CasRefKey::new(namespace, key);

        if let Some(&existing) = self.named_refs.get(&ref_key) {
            if existing == digest {
                let tick = self.next_tick();
                if let Some(rec) = self.objects.get_mut(&digest) {
                    rec.meta.last_accessed_tick = tick;
                    self.dedup_hits = self.dedup_hits.saturating_add(1);
                    self.bytes_saved_by_dedup =
                        self.bytes_saved_by_dedup.saturating_add(payload.len() as u64);
                }
                return Ok(digest);
            }
        }

        // Insert/retain the new digest first so failure (e.g. QuotaExceeded) leaves
        // any previous binding intact.
        self.insert_with_digest(namespace, digest, payload)?;

        if let Some(prev) = self.named_refs.insert(ref_key, digest) {
            let _ = self.decrement_ref(prev, Some(namespace));
        }

        Ok(digest)
    }

    /// Binds an existing `hash://blake3:<hex>` URI to a logical `(namespace, key)`.
    pub fn bind_uri(
        &mut self,
        namespace: CasNamespace,
        key: impl Into<String>,
        uri: &str,
    ) -> Result<Blake3Digest, CasError> {
        let digest = Blake3Digest::parse_uri(uri)?;
        let ref_key = CasRefKey::new(namespace, key);

        if let Some(&existing) = self.named_refs.get(&ref_key) {
            if existing == digest {
                if !self.objects.contains_key(&digest) {
                    return Err(CasError::NotFound);
                }
                return Ok(digest);
            }
        }

        self.retain(digest, namespace)?;
        if let Some(prev) = self.named_refs.insert(ref_key, digest) {
            let _ = self.decrement_ref(prev, Some(namespace));
        }
        Ok(digest)
    }

    /// Removes a logical `(namespace, key)` binding and decrements the object's refcount.
    pub fn unbind_named(&mut self, namespace: CasNamespace, key: &str) -> Result<Blake3Digest, CasError> {
        let ref_key = CasRefKey::new(namespace, key);
        let digest = self.named_refs.remove(&ref_key).ok_or(CasError::NotFound)?;
        self.decrement_ref(digest, Some(namespace))?;
        Ok(digest)
    }

    /// Looks up the digest bound to `(namespace, key)`.
    pub fn resolve_named(&self, namespace: CasNamespace, key: &str) -> Option<Blake3Digest> {
        self.named_refs
            .get(&CasRefKey::new(namespace, String::from(key)))
            .copied()
    }

    /// Looks up metadata for a `hash://blake3:<hex>` URI without reading the payload.
    pub fn resolve_uri(&self, uri: &str) -> Result<&CasObjectMeta, CasError> {
        let digest = Blake3Digest::parse_uri(uri)?;
        self.meta(&digest).ok_or(CasError::NotFound)
    }

    /// Returns object metadata for `digest`, if present.
    pub fn meta(&self, digest: &Blake3Digest) -> Option<&CasObjectMeta> {
        self.objects.get(digest).map(|r| &r.meta)
    }

    /// Returns `true` if `digest` is stored in the index.
    pub fn contains(&self, digest: &Blake3Digest) -> bool {
        self.objects.contains_key(digest)
    }

    /// Reads an object by digest, verifying its BLAKE3-256 integrity on read and
    /// updating its LRU access tick.
    pub fn get(&mut self, digest: &Blake3Digest) -> Result<&[u8], CasError> {
        let tick = self.next_tick();
        let actual = {
            let rec = self.objects.get(digest).ok_or(CasError::NotFound)?;
            blake3(&rec.payload)
        };
        self.integrity_checks = self.integrity_checks.saturating_add(1);
        if !crate::ct_eq_32(&actual.0, &digest.0) {
            self.integrity_failures = self.integrity_failures.saturating_add(1);
            return Err(CasError::DigestMismatch {
                expected: *digest,
                actual,
            });
        }
        let rec = self.objects.get_mut(digest).ok_or(CasError::NotFound)?;
        rec.meta.last_accessed_tick = tick;
        Ok(rec.payload.as_slice())
    }

    /// Reads an object by `hash://blake3:<hex>` URI with BLAKE3 integrity verification.
    pub fn get_by_uri(&mut self, uri: &str) -> Result<&[u8], CasError> {
        let digest = Blake3Digest::parse_uri(uri)?;
        self.get(&digest)
    }

    /// Resolves `(namespace, key)` and reads its verified payload.
    pub fn get_named(
        &mut self,
        namespace: CasNamespace,
        key: &str,
    ) -> Result<(Blake3Digest, &[u8]), CasError> {
        let digest = self.resolve_named(namespace, key).ok_or(CasError::NotFound)?;
        let bytes = self.get(&digest)?;
        Ok((digest, bytes))
    }

    /// Increments the reference count for an existing object under `namespace`.
    pub fn retain(&mut self, digest: Blake3Digest, namespace: CasNamespace) -> Result<u32, CasError> {
        let tick = self.next_tick();
        let rec = self.objects.get_mut(&digest).ok_or(CasError::NotFound)?;
        let new_rc = rec.meta.refcount.checked_add(1).ok_or(CasError::RefOverflow)?;
        let ns_entry = rec.meta.namespace_refs.entry(namespace).or_insert(0);
        *ns_entry = ns_entry.checked_add(1).ok_or(CasError::RefOverflow)?;
        rec.meta.refcount = new_rc;
        rec.meta.last_accessed_tick = tick;
        Ok(new_rc)
    }

    /// Decrements a direct reference count for `digest` under `namespace`.
    pub fn release(
        &mut self,
        digest: Blake3Digest,
        namespace: CasNamespace,
    ) -> Result<u32, CasError> {
        self.decrement_ref(digest, Some(namespace))
    }

    /// Adds a GC pin to `digest` so garbage collection never evicts it even if
    /// `refcount` reaches `0`. Returns the new pin count.
    pub fn pin(&mut self, digest: Blake3Digest) -> Result<u32, CasError> {
        let rec = self.objects.get_mut(&digest).ok_or(CasError::NotFound)?;
        let next = rec.meta.pin_count.checked_add(1).ok_or(CasError::RefOverflow)?;
        rec.meta.pin_count = next;
        Ok(next)
    }

    /// Adds a GC pin to the object identified by `hash://blake3:<hex>`.
    pub fn pin_uri(&mut self, uri: &str) -> Result<u32, CasError> {
        let digest = Blake3Digest::parse_uri(uri)?;
        self.pin(digest)
    }

    /// Removes one GC pin from `digest`. Returns the remaining pin count.
    pub fn unpin(&mut self, digest: Blake3Digest) -> Result<u32, CasError> {
        let rec = self.objects.get_mut(&digest).ok_or(CasError::NotFound)?;
        let next = rec.meta.pin_count.checked_sub(1).ok_or(CasError::RefUnderflow)?;
        rec.meta.pin_count = next;
        Ok(next)
    }

    /// Removes one GC pin from the object identified by `hash://blake3:<hex>`.
    pub fn unpin_uri(&mut self, uri: &str) -> Result<u32, CasError> {
        let digest = Blake3Digest::parse_uri(uri)?;
        self.unpin(digest)
    }

    /// Verifies the stored payload of `digest` against its BLAKE3-256 key.
    pub fn verify_object(&mut self, digest: &Blake3Digest) -> Result<(), CasError> {
        let actual = {
            let rec = self.objects.get(digest).ok_or(CasError::NotFound)?;
            blake3(&rec.payload)
        };
        self.integrity_checks = self.integrity_checks.saturating_add(1);
        if !crate::ct_eq_32(&actual.0, &digest.0) {
            self.integrity_failures = self.integrity_failures.saturating_add(1);
            return Err(CasError::DigestMismatch {
                expected: *digest,
                actual,
            });
        }
        Ok(())
    }

    /// Verifies the stored payload of `hash://blake3:<hex>` against its digest.
    pub fn verify_uri(&mut self, uri: &str) -> Result<(), CasError> {
        let digest = Blake3Digest::parse_uri(uri)?;
        self.verify_object(&digest)
    }

    /// Scrubs every stored object in the CAS and reports any digest mismatches.
    pub fn verify_all(&mut self) -> CasIntegrityReport {
        let mut report = CasIntegrityReport::default();
        for (&expected, rec) in &self.objects {
            report.checked_objects += 1;
            self.integrity_checks = self.integrity_checks.saturating_add(1);
            let actual = blake3(&rec.payload);
            if crate::ct_eq_32(&actual.0, &expected.0) {
                report.verified_bytes = report.verified_bytes.saturating_add(rec.meta.size_bytes);
            } else {
                self.integrity_failures = self.integrity_failures.saturating_add(1);
                report.corrupted.push(expected);
            }
        }
        report
    }

    /// Reclaims all objects that are both unreferenced (`refcount == 0`) and
    /// unpinned (`pin_count == 0`).
    pub fn gc(&mut self) -> CasGcReport {
        let candidates: Vec<Blake3Digest> = self
            .objects
            .iter()
            .filter_map(|(&d, r)| r.meta.is_collectible().then_some(d))
            .collect();

        let mut collected_objects = 0usize;
        let mut freed_bytes = 0u64;
        for digest in candidates {
            if let Some(rec) = self.objects.remove(&digest) {
                self.total_bytes = self.total_bytes.saturating_sub(rec.meta.size_bytes);
                collected_objects += 1;
                freed_bytes = freed_bytes.saturating_add(rec.meta.size_bytes);
            }
        }

        self.gc_runs = self.gc_runs.saturating_add(1);
        self.gc_collected_objects = self
            .gc_collected_objects
            .saturating_add(collected_objects as u64);
        self.gc_freed_bytes = self.gc_freed_bytes.saturating_add(freed_bytes);

        CasGcReport {
            collected_objects,
            freed_bytes,
            remaining_objects: self.objects.len(),
            remaining_bytes: self.total_bytes,
        }
    }

    /// Reclaims unreferenced, unpinned objects in LRU order (`last_accessed_tick`
    /// ascending) until `total_bytes <= target_bytes` or no collectible objects remain.
    pub fn gc_to_budget(&mut self, target_bytes: u64) -> CasGcReport {
        if self.total_bytes <= target_bytes {
            self.gc_runs = self.gc_runs.saturating_add(1);
            return CasGcReport {
                collected_objects: 0,
                freed_bytes: 0,
                remaining_objects: self.objects.len(),
                remaining_bytes: self.total_bytes,
            };
        }

        let mut candidates: Vec<(u64, Blake3Digest)> = self
            .objects
            .iter()
            .filter_map(|(&d, r)| {
                r.meta
                    .is_collectible()
                    .then_some((r.meta.last_accessed_tick, d))
            })
            .collect();
        candidates.sort_unstable();

        let mut collected_objects = 0usize;
        let mut freed_bytes = 0u64;
        for (_, digest) in candidates {
            if self.total_bytes <= target_bytes {
                break;
            }
            if let Some(rec) = self.objects.remove(&digest) {
                self.total_bytes = self.total_bytes.saturating_sub(rec.meta.size_bytes);
                collected_objects += 1;
                freed_bytes = freed_bytes.saturating_add(rec.meta.size_bytes);
            }
        }

        self.gc_runs = self.gc_runs.saturating_add(1);
        self.gc_collected_objects = self
            .gc_collected_objects
            .saturating_add(collected_objects as u64);
        self.gc_freed_bytes = self.gc_freed_bytes.saturating_add(freed_bytes);

        CasGcReport {
            collected_objects,
            freed_bytes,
            remaining_objects: self.objects.len(),
            remaining_bytes: self.total_bytes,
        }
    }

    /// Lists all `hash://blake3:<hex>` objects currently referenced by `namespace`.
    pub fn list_namespace(&self, namespace: CasNamespace) -> Vec<Blake3Digest> {
        self.objects
            .iter()
            .filter_map(|(&d, r)| {
                r.meta
                    .namespace_refs
                    .get(&namespace)
                    .copied()
                    .unwrap_or(0)
                    .gt(&0)
                    .then_some(d)
            })
            .collect()
    }

    /// Returns aggregate telemetry and per-namespace object counts.
    pub fn stats(&self) -> CasStats {
        let mut pinned_objects = 0usize;
        let mut unreferenced_objects = 0usize;
        let mut objects_by_namespace: BTreeMap<CasNamespace, usize> = BTreeMap::new();
        for ns in CasNamespace::ALL {
            objects_by_namespace.insert(ns, 0);
        }

        for rec in self.objects.values() {
            if rec.meta.pin_count > 0 {
                pinned_objects += 1;
            }
            if rec.meta.refcount == 0 {
                unreferenced_objects += 1;
            }
            for (&ns, &count) in &rec.meta.namespace_refs {
                if count > 0 {
                    *objects_by_namespace.entry(ns).or_insert(0) += 1;
                }
            }
        }

        CasStats {
            object_count: self.objects.len(),
            named_ref_count: self.named_refs.len(),
            total_bytes: self.total_bytes,
            max_bytes: self.max_bytes,
            pinned_objects,
            unreferenced_objects,
            dedup_hits: self.dedup_hits,
            bytes_saved_by_dedup: self.bytes_saved_by_dedup,
            gc_runs: self.gc_runs,
            gc_collected_objects: self.gc_collected_objects,
            gc_freed_bytes: self.gc_freed_bytes,
            integrity_checks: self.integrity_checks,
            integrity_failures: self.integrity_failures,
            objects_by_namespace,
        }
    }

    fn insert_with_digest(
        &mut self,
        namespace: CasNamespace,
        digest: Blake3Digest,
        payload: &[u8],
    ) -> Result<(), CasError> {
        let tick = self.next_tick();
        if let Some(rec) = self.objects.get_mut(&digest) {
            let new_rc = rec.meta.refcount.checked_add(1).ok_or(CasError::RefOverflow)?;
            let ns_entry = rec.meta.namespace_refs.entry(namespace).or_insert(0);
            *ns_entry = ns_entry.checked_add(1).ok_or(CasError::RefOverflow)?;
            rec.meta.refcount = new_rc;
            rec.meta.last_accessed_tick = tick;
            self.dedup_hits = self.dedup_hits.saturating_add(1);
            self.bytes_saved_by_dedup =
                self.bytes_saved_by_dedup.saturating_add(payload.len() as u64);
            return Ok(());
        }

        let size_bytes = payload.len() as u64;
        if let Some(limit) = self.max_bytes {
            if size_bytes > limit {
                return Err(CasError::QuotaExceeded);
            }
            if self.total_bytes.saturating_add(size_bytes) > limit {
                let target = limit.saturating_sub(size_bytes);
                let _ = self.gc_to_budget(target);
                if self.total_bytes.saturating_add(size_bytes) > limit {
                    return Err(CasError::QuotaExceeded);
                }
            }
        }

        let mut namespace_refs = BTreeMap::new();
        namespace_refs.insert(namespace, 1);

        let record = CasRecord {
            meta: CasObjectMeta {
                digest,
                size_bytes,
                refcount: 1,
                pin_count: 0,
                namespace_refs,
                created_tick: tick,
                last_accessed_tick: tick,
            },
            payload: payload.to_vec(),
        };
        self.objects.insert(digest, record);
        self.total_bytes = self.total_bytes.saturating_add(size_bytes);
        Ok(())
    }

    fn decrement_ref(
        &mut self,
        digest: Blake3Digest,
        namespace: Option<CasNamespace>,
    ) -> Result<u32, CasError> {
        let rec = self.objects.get_mut(&digest).ok_or(CasError::NotFound)?;
        let next_rc = rec.meta.refcount.checked_sub(1).ok_or(CasError::RefUnderflow)?;
        if let Some(ns) = namespace {
            let count = rec
                .meta
                .namespace_refs
                .get_mut(&ns)
                .ok_or(CasError::RefUnderflow)?;
            *count = count.checked_sub(1).ok_or(CasError::RefUnderflow)?;
            if *count == 0 {
                rec.meta.namespace_refs.remove(&ns);
            }
        }
        rec.meta.refcount = next_rc;
        Ok(next_rc)
    }

    #[cfg(test)]
    fn corrupt_byte_for_test(&mut self, digest: &Blake3Digest, index: usize) {
        if let Some(rec) = self.objects.get_mut(digest) {
            if let Some(b) = rec.payload.get_mut(index) {
                *b ^= 0xFF;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Generates the official BLAKE3 test input pattern: `input[i] = (i % 251) as u8`.
    fn official_input(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn blake3_matches_official_vectors_across_single_and_multi_chunk_inputs() {
        // Official BLAKE3 test vectors (verified against blake3 1.8.7):
        let vectors: &[(usize, &str)] = &[
            (0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
            (1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"),
            (63, "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b"),
            (64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"),
            (65, "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"),
            (1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"),
            (1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"),
            (2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"),
            (2049, "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"),
            (3072, "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2"),
            (4096, "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969"),
            (102400, "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085"),
        ];

        assert_eq!(
            blake3(b"abc").to_hex(),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );

        for &(len, expected_hex) in vectors {
            let input = official_input(len);
            let digest = blake3(&input);
            assert_eq!(digest.to_hex(), expected_hex, "BLAKE3 mismatch for len={len}");

            // Streaming in odd chunk sizes must produce identical digest.
            let mut hasher = Blake3Hasher::new();
            for chunk in input.chunks(37) {
                hasher.update(chunk);
            }
            assert_eq!(hasher.finalize(), digest, "streaming mismatch for len={len}");
        }
    }

    #[test]
    fn uri_roundtrip_and_strict_parsing() {
        let digest = blake3(b"SexOS unified CAS");
        let uri = digest.to_uri();
        assert!(uri.starts_with(HASH_URI_PREFIX));
        assert_eq!(uri.len(), HASH_URI_PREFIX.len() + 64);
        assert_eq!(Blake3Digest::parse_uri(&uri).unwrap(), digest);
        assert_eq!(format!("{digest}"), uri);

        // Reject malformed URIs.
        for bad in [
            "",
            "sha256:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
            "hash://blake3:af1349",
            "hash://blake3:zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
            "hash://blake3:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f326200",
        ] {
            assert_eq!(Blake3Digest::parse_uri(bad), Err(CasError::InvalidUri), "{bad}");
        }
    }

    #[test]
    fn cross_subsystem_deduplication_across_all_four_namespaces() {
        let mut cas = Blake3CasIndex::new();
        let shared_wasm = b"\0asm\x01\0\0\0shared-module-payload-across-subsystems";

        // Same payload ingested across Kaleidoscope, Patchwork, sexbuild, and SOMA .craft.
        let d_web = cas
            .put_named(CasNamespace::Kaleidoscope, "https://sexos.dev/runtime.wasm", shared_wasm)
            .unwrap();
        let d_pkg = cas
            .put_named(CasNamespace::Patchwork, "pkg:runtime@1.0.0/bin/runtime.wasm", shared_wasm)
            .unwrap();
        let d_bld = cas
            .put_named(CasNamespace::Sexbuild, "out/wasm32/runtime.wasm", shared_wasm)
            .unwrap();
        let d_craft = cas
            .put_named(CasNamespace::SomaCraft, "agents/coder.craft#runtime.wasm", shared_wasm)
            .unwrap();

        assert_eq!(d_web, d_pkg);
        assert_eq!(d_pkg, d_bld);
        assert_eq!(d_bld, d_craft);

        let meta = cas.resolve_uri(&d_web.to_uri()).unwrap();
        assert_eq!(meta.refcount, 4);
        assert_eq!(meta.pin_count, 0);
        assert_eq!(meta.active_namespaces().len(), 4);

        let stats = cas.stats();
        assert_eq!(stats.object_count, 1);
        assert_eq!(stats.named_ref_count, 4);
        assert_eq!(stats.total_bytes, shared_wasm.len() as u64);
        assert_eq!(stats.dedup_hits, 3);
        assert_eq!(stats.bytes_saved_by_dedup, 3 * shared_wasm.len() as u64);
        for ns in CasNamespace::ALL {
            assert_eq!(stats.objects_by_namespace[&ns], 1);
            assert_eq!(cas.list_namespace(ns), vec![d_web]);
        }

        // Unbinding three namespaces keeps the object alive for the fourth.
        assert_eq!(cas.unbind_named(CasNamespace::Kaleidoscope, "https://sexos.dev/runtime.wasm").unwrap(), d_web);
        assert_eq!(cas.unbind_named(CasNamespace::Patchwork, "pkg:runtime@1.0.0/bin/runtime.wasm").unwrap(), d_web);
        assert_eq!(cas.unbind_named(CasNamespace::Sexbuild, "out/wasm32/runtime.wasm").unwrap(), d_web);
        assert_eq!(cas.meta(&d_web).unwrap().refcount, 1);
        assert_eq!(cas.gc().collected_objects, 0);

        // Unbinding the final SOMA .craft reference allows GC to collect it.
        assert_eq!(cas.unbind_named(CasNamespace::SomaCraft, "agents/coder.craft#runtime.wasm").unwrap(), d_web);
        assert_eq!(cas.meta(&d_web).unwrap().refcount, 0);
        let gc = cas.gc();
        assert_eq!(gc.collected_objects, 1);
        assert_eq!(gc.freed_bytes, shared_wasm.len() as u64);
        assert_eq!(gc.remaining_objects, 0);
        assert!(!cas.contains(&d_web));
    }

    #[test]
    fn pin_protects_unreferenced_objects_until_unpinned() {
        let mut cas = Blake3CasIndex::new();
        let craft_bundle = b"SOMA-CRAFT-v1\0knowledge-graph-snapshot";

        let digest = cas
            .put_named(CasNamespace::SomaCraft, "bundles/core.craft", craft_bundle)
            .unwrap();
        let uri = digest.to_uri();

        // Pin twice, then drop the named reference.
        assert_eq!(cas.pin_uri(&uri).unwrap(), 1);
        assert_eq!(cas.pin(digest).unwrap(), 2);
        cas.unbind_named(CasNamespace::SomaCraft, "bundles/core.craft").unwrap();
        assert_eq!(cas.meta(&digest).unwrap().refcount, 0);
        assert_eq!(cas.meta(&digest).unwrap().pin_count, 2);

        // GC must NOT collect while pinned.
        let r1 = cas.gc();
        assert_eq!(r1.collected_objects, 0);
        assert!(cas.contains(&digest));

        // Unpin once -> still pinned (pin_count == 1).
        assert_eq!(cas.unpin_uri(&uri).unwrap(), 1);
        assert_eq!(cas.gc().collected_objects, 0);

        // Final unpin -> pin_count == 0, refcount == 0 -> GC collects.
        assert_eq!(cas.unpin(digest).unwrap(), 0);
        assert_eq!(cas.unpin(digest), Err(CasError::RefUnderflow));
        let r2 = cas.gc();
        assert_eq!(r2.collected_objects, 1);
        assert_eq!(r2.freed_bytes, craft_bundle.len() as u64);
    }

    #[test]
    fn rebinding_named_key_releases_previous_object_and_preserves_idempotency() {
        let mut cas = Blake3CasIndex::new();
        let v1 = cas.put_named(CasNamespace::Patchwork, "pkg:lua", b"lua-5.4.6").unwrap();
        // Idempotent re-put of same content for same key keeps refcount == 1.
        let v1_again = cas.put_named(CasNamespace::Patchwork, "pkg:lua", b"lua-5.4.6").unwrap();
        assert_eq!(v1, v1_again);
        assert_eq!(cas.meta(&v1).unwrap().refcount, 1);

        // Upgrade key to v2 -> v1 refcount drops to 0, v2 refcount == 1.
        let v2 = cas.put_named(CasNamespace::Patchwork, "pkg:lua", b"lua-5.4.7").unwrap();
        assert_ne!(v1, v2);
        assert_eq!(cas.meta(&v1).unwrap().refcount, 0);
        assert_eq!(cas.meta(&v2).unwrap().refcount, 1);

        let gc = cas.gc();
        assert_eq!(gc.collected_objects, 1);
        assert!(!cas.contains(&v1));
        assert!(cas.contains(&v2));
        let (got_d, got_bytes) = cas.get_named(CasNamespace::Patchwork, "pkg:lua").unwrap();
        assert_eq!(got_d, v2);
        assert_eq!(got_bytes, b"lua-5.4.7");
    }

    #[test]
    fn budget_eviction_collects_unreferenced_lru_and_respects_pins() {
        let mut cas = Blake3CasIndex::with_budget(20);
        let a = cas.put(CasNamespace::Kaleidoscope, &[1u8; 8]).unwrap();
        let b = cas.put(CasNamespace::Sexbuild, &[2u8; 8]).unwrap();
        // Release both so they are collectible; pin `a` so only `b` can be evicted.
        cas.pin(a).unwrap();
        cas.release(a, CasNamespace::Kaleidoscope).unwrap();
        cas.release(b, CasNamespace::Sexbuild).unwrap();

        // Inserting 10 bytes requires evicting `b` (8 bytes) while preserving pinned `a`.
        let c = cas.put(CasNamespace::Patchwork, &[3u8; 10]).unwrap();
        assert!(cas.contains(&a));
        assert!(!cas.contains(&b));
        assert!(cas.contains(&c));
        assert_eq!(cas.stats().total_bytes, 18);

        // Inserting 5 more bytes exceeds budget (18 + 5 > 20) and nothing is collectible.
        assert_eq!(cas.put(CasNamespace::SomaCraft, &[4u8; 5]), Err(CasError::QuotaExceeded));

        // Deduplicated put of existing `c` succeeds even near budget limit!
        assert_eq!(cas.put(CasNamespace::SomaCraft, &[3u8; 10]).unwrap(), c);
        assert_eq!(cas.meta(&c).unwrap().refcount, 2);
    }

    #[test]
    fn integrity_verification_detects_bit_rot_and_mismatch_on_insert() {
        let mut cas = Blake3CasIndex::new();
        let data = b"verified-sexbuild-rlib-bytes";
        let good_uri = blake3(data).to_uri();
        let wrong_uri = blake3(b"different-bytes").to_uri();

        assert!(matches!(
            cas.put_verified(CasNamespace::Sexbuild, &wrong_uri, data),
            Err(CasError::DigestMismatch { .. })
        ));
        let digest = cas.put_verified(CasNamespace::Sexbuild, &good_uri, data).unwrap();
        assert_eq!(cas.get_by_uri(&good_uri).unwrap(), data);
        assert!(cas.verify_uri(&good_uri).is_ok());

        let clean = cas.verify_all();
        assert!(clean.is_clean());
        assert_eq!(clean.checked_objects, 1);
        assert_eq!(clean.verified_bytes, data.len() as u64);

        // Simulate storage bit-rot.
        cas.corrupt_byte_for_test(&digest, 4);
        assert!(matches!(cas.get(&digest), Err(CasError::DigestMismatch { .. })));
        assert!(matches!(cas.verify_object(&digest), Err(CasError::DigestMismatch { .. })));

        let dirty = cas.verify_all();
        assert!(!dirty.is_clean());
        assert_eq!(dirty.corrupted, vec![digest]);
        assert!(cas.stats().integrity_failures >= 3);
    }
}
