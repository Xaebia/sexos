// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` + `alloc` zero-hallucination `.handbook` eidetic clamp store
//! and `WoodshopRouter` (`#![forbid(unsafe_code)]`, zero external deps).
//!
//! Enforces Soma's `proof_a` Woodshop Split:
//! - [`HandbookStore`]: immutable, content-addressed verbatim technical entries
//!   (syscalls, PCI/NVK register maps, API signatures, constants) indexed by a
//!   flat open-addressed Robin-Hood hash table over BLAKE3-64 key hashes plus
//!   exact key equality checks (zero `std::collections::HashMap`).
//! - [`WoodshopRouter`]: deterministic classifier routing exact technical
//!   queries to [`WoodshopRoute::HandbookExact`], procedural skills to
//!   [`WoodshopRoute::SpectralCraft`], episodic recall to
//!   [`WoodshopRoute::HolographicEngram`], and open-ended synthesis to
//!   [`WoodshopRoute::FallbackSpine`].
//!
//! Reuses [`crate::crypto::blake3_hash`] and [`crate::crypto::ct_eq_32`]
//! exclusively with zero duplicate cryptographic primitives.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::crypto::{blake3_hash, ct_eq_32};

/// Length in bytes of a BLAKE3-256 digest used for entry and root sealing.
pub const HANDBOOK_DIGEST_LEN: usize = 32;

/// Binary magic prefix for the `SOMA-HB1` handbook container format.
pub const HANDBOOK_MAGIC: [u8; 8] = *b"SOMA-HB1";

/// Current `SOMA-HB1` binary format version.
pub const HANDBOOK_VERSION: u16 = 1;

/// Fixed byte length of the `SOMA-HB1` header.
///
/// Layout: `magic[8] | version(2) | flags(2) | entry_count(4) | root_digest[32]`.
pub const HANDBOOK_HEADER_LEN: usize = 8 + 2 + 2 + 4 + HANDBOOK_DIGEST_LEN;

/// Minimum encoded byte length of one entry (3 length words + digest + 1-byte key).
const MIN_ENTRY_WIRE_LEN: usize = 4 + 4 + 4 + HANDBOOK_DIGEST_LEN + 1;

/// Initial power-of-two capacity for the Robin-Hood index table.
const MIN_INDEX_CAP: usize = 16;

/// Domain-separation tags for canonical Merkle/BLAKE3 root computation.
const LEAF_TAG: &[u8; 13] = b"SOMA-HB1\0LEAF";
const NODE_TAG: &[u8; 13] = b"SOMA-HB1\0NODE";
const ROOT_TAG: &[u8; 13] = b"SOMA-HB1\0ROOT";
const EMPTY_ROOT_TAG: &[u8; 19] = b"SOMA-HB1\0ROOT\0EMPTY";

/// Structured error returned by [`HandbookStore`] insertion and `SOMA-HB1` decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HandbookError {
    /// Entry key was empty.
    EmptyKey,
    /// Attempted to insert a key already present in the store.
    DuplicateKey(String),
    /// Entry key, namespace, or verbatim payload exceeded `u32::MAX` bytes.
    FieldTooLarge,
    /// Store reached `u32::MAX` addressable entries.
    EntryCountOverflow,
    /// `SOMA-HB1` header magic did not match [`HANDBOOK_MAGIC`].
    InvalidMagic,
    /// `SOMA-HB1` format version is unsupported.
    UnsupportedVersion(u16),
    /// Reserved `SOMA-HB1` header flags were non-zero.
    UnsupportedFlags(u16),
    /// Encoded buffer ended before completing a header, length field, or entry body.
    Truncated,
    /// Encoded buffer contained unconsumed bytes after the final entry.
    TrailingBytes,
    /// Encoded key, namespace, or verbatim payload was not valid UTF-8.
    InvalidUtf8,
    /// Recomputed BLAKE3 digest of `verbatim` did not match `blake3_digest`.
    DigestMismatch { key: String },
    /// Recomputed Merkle/BLAKE3 root digest did not match the `SOMA-HB1` header.
    RootDigestMismatch,
}

impl fmt::Display for HandbookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyKey => write!(f, "handbook key must not be empty"),
            Self::DuplicateKey(k) => write!(f, "duplicate handbook key: {k}"),
            Self::FieldTooLarge => write!(f, "handbook field exceeds u32::MAX bytes"),
            Self::EntryCountOverflow => write!(f, "handbook entry count exceeds u32::MAX"),
            Self::InvalidMagic => write!(f, "invalid SOMA-HB1 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SOMA-HB1 version: {v}"),
            Self::UnsupportedFlags(fl) => write!(f, "unsupported SOMA-HB1 flags: {fl:#x}"),
            Self::Truncated => write!(f, "truncated SOMA-HB1 payload"),
            Self::TrailingBytes => write!(f, "trailing bytes in SOMA-HB1 payload"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 in SOMA-HB1 entry"),
            Self::DigestMismatch { key } => {
                write!(f, "BLAKE3 digest mismatch for handbook key: {key}")
            }
            Self::RootDigestMismatch => write!(f, "SOMA-HB1 Merkle root digest mismatch"),
        }
    }
}

/// Immutable, content-addressed verbatim technical entry in a [`HandbookStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandbookEntry {
    /// Unique lookup key (e.g., `"SYS_ENDPOINT"`, `"AWCC_GMODE"`, `"NV90B5"`).
    pub key: String,
    /// Logical namespace (e.g., `"syscall"`, `"acpi"`, `"nvk"`, `"ipc"`).
    pub namespace: String,
    /// Exact verbatim technical fact returned without weight hallucination.
    pub verbatim: String,
    /// Content digest `blake3_hash(verbatim.as_bytes())`.
    pub blake3_digest: [u8; HANDBOOK_DIGEST_LEN],
}

impl HandbookEntry {
    /// Constructs a new [`HandbookEntry`] and seals its `blake3_digest` over `verbatim`.
    pub fn new(
        key: impl Into<String>,
        namespace: impl Into<String>,
        verbatim: impl Into<String>,
    ) -> Self {
        let key = key.into();
        let namespace = namespace.into();
        let verbatim = verbatim.into();
        let blake3_digest = blake3_hash(verbatim.as_bytes());
        Self {
            key,
            namespace,
            verbatim,
            blake3_digest,
        }
    }

    /// Verifies `verbatim` against the stored `blake3_digest` in constant time.
    #[inline]
    pub fn verify(&self) -> bool {
        let computed = blake3_hash(self.verbatim.as_bytes());
        ct_eq_32(&computed, &self.blake3_digest)
    }
}

/// One slot in the flat open-addressed Robin-Hood hash index.
#[derive(Clone, Copy, Debug)]
struct IndexSlot {
    /// Truncated BLAKE3-64 hash of the entry's key (first 8 bytes, little-endian).
    hash: u64,
    /// Index into [`HandbookStore::entries`].
    entry_idx: u32,
    /// Probe sequence length + 1 (`0` denotes an empty slot).
    psl: u32,
}

impl IndexSlot {
    const EMPTY: Self = Self {
        hash: 0,
        entry_idx: 0,
        psl: 0,
    };
}

/// Computes the 64-bit little-endian BLAKE3-64 prefix hash of `key`.
#[inline]
fn hash_key(key: &str) -> u64 {
    let digest = blake3_hash(key.as_bytes());
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

/// Computes the domain-separated Merkle leaf digest for `entry`.
///
/// Binds key, namespace, verbatim length, freshly computed `blake3_hash(verbatim)`,
/// and stored `blake3_digest` so tampering with any field invalidates the root.
fn compute_leaf_digest(entry: &HandbookEntry) -> [u8; HANDBOOK_DIGEST_LEN] {
    let key_bytes = entry.key.as_bytes();
    let ns_bytes = entry.namespace.as_bytes();
    let actual_verbatim_digest = blake3_hash(entry.verbatim.as_bytes());

    let mut buf = Vec::with_capacity(
        LEAF_TAG.len() + 4 + key_bytes.len() + 4 + ns_bytes.len() + 4 + HANDBOOK_DIGEST_LEN * 2,
    );
    buf.extend_from_slice(LEAF_TAG);
    buf.extend_from_slice(&(key_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(key_bytes);
    buf.extend_from_slice(&(ns_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(ns_bytes);
    buf.extend_from_slice(&(entry.verbatim.len() as u32).to_le_bytes());
    buf.extend_from_slice(&actual_verbatim_digest);
    buf.extend_from_slice(&entry.blake3_digest);
    blake3_hash(&buf)
}

/// Reduces ordered leaf digests to a single domain-separated Merkle/BLAKE3 root.
fn merkle_root_from_leaves(
    mut level: Vec<[u8; HANDBOOK_DIGEST_LEN]>,
    entry_count: u64,
) -> [u8; HANDBOOK_DIGEST_LEN] {
    if level.is_empty() {
        return blake3_hash(EMPTY_ROOT_TAG);
    }

    let mut node_buf = [0u8; NODE_TAG.len() + HANDBOOK_DIGEST_LEN * 2];
    node_buf[..NODE_TAG.len()].copy_from_slice(NODE_TAG);

    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i + 1 < level.len() {
            let off = NODE_TAG.len();
            node_buf[off..off + HANDBOOK_DIGEST_LEN].copy_from_slice(&level[i]);
            node_buf[off + HANDBOOK_DIGEST_LEN..].copy_from_slice(&level[i + 1]);
            next.push(blake3_hash(&node_buf));
            i += 2;
        }
        if i < level.len() {
            // Promote lone odd node directly; entry_count commitment prevents ambiguity.
            next.push(level[i]);
        }
        level = next;
    }

    let mut root_buf = [0u8; ROOT_TAG.len() + 8 + HANDBOOK_DIGEST_LEN];
    root_buf[..ROOT_TAG.len()].copy_from_slice(ROOT_TAG);
    root_buf[ROOT_TAG.len()..ROOT_TAG.len() + 8].copy_from_slice(&entry_count.to_le_bytes());
    root_buf[ROOT_TAG.len() + 8..].copy_from_slice(&level[0]);
    blake3_hash(&root_buf)
}

/// Computes the power-of-two table size keeping load factor <= 0.50.
#[inline]
fn required_index_cap(entry_count: usize) -> Result<usize, HandbookError> {
    let doubled = entry_count
        .checked_mul(2)
        .ok_or(HandbookError::EntryCountOverflow)?;
    Ok(doubled
        .checked_next_power_of_two()
        .ok_or(HandbookError::EntryCountOverflow)?
        .max(MIN_INDEX_CAP))
}

/// Append-only, content-addressed `.handbook` eidetic clamp store backed by a
/// flat open-addressed Robin-Hood hash index over BLAKE3-64 key hashes.
#[derive(Clone, Debug)]
pub struct HandbookStore {
    entries: Vec<HandbookEntry>,
    index: Vec<IndexSlot>,
}

impl Default for HandbookStore {
    fn default() -> Self {
        Self::new()
    }
}

impl HandbookStore {
    /// Creates an empty [`HandbookStore`] with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: Vec::new(),
        }
    }

    /// Creates an empty [`HandbookStore`] pre-sized for `entry_capacity` entries
    /// at load factor <= 0.50.
    pub fn with_capacity(entry_capacity: usize) -> Self {
        if entry_capacity == 0 {
            return Self::new();
        }
        let cap = required_index_cap(entry_capacity).unwrap_or(MIN_INDEX_CAP);
        Self {
            entries: Vec::with_capacity(entry_capacity),
            index: vec![IndexSlot::EMPTY; cap],
        }
    }

    /// Returns the number of stored verbatim entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the store contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the number of slots in the Robin-Hood hash index.
    #[inline]
    pub fn index_capacity(&self) -> usize {
        self.index.len()
    }

    /// Returns the maximum 1-based probe sequence length currently in the index.
    pub fn max_psl(&self) -> u32 {
        self.index.iter().map(|s| s.psl).max().unwrap_or(0)
    }

    /// Returns an immutable slice of all stored entries in insertion order.
    #[inline]
    pub fn entries(&self) -> &[HandbookEntry] {
        &self.entries
    }

    /// Inserts a verbatim technical entry and returns its sealed BLAKE3-256 digest.
    pub fn insert(
        &mut self,
        key: impl Into<String>,
        namespace: impl Into<String>,
        verbatim: impl Into<String>,
    ) -> Result<[u8; HANDBOOK_DIGEST_LEN], HandbookError> {
        let entry = HandbookEntry::new(key, namespace, verbatim);
        let digest = entry.blake3_digest;
        self.insert_entry(entry)?;
        Ok(digest)
    }

    /// Inserts a pre-built [`HandbookEntry`] after verifying key uniqueness and
    /// constant-time BLAKE3 payload integrity.
    pub fn insert_entry(&mut self, entry: HandbookEntry) -> Result<(), HandbookError> {
        if entry.key.is_empty() {
            return Err(HandbookError::EmptyKey);
        }
        if entry.key.len() > u32::MAX as usize
            || entry.namespace.len() > u32::MAX as usize
            || entry.verbatim.len() > u32::MAX as usize
        {
            return Err(HandbookError::FieldTooLarge);
        }
        if self.entries.len() >= u32::MAX as usize {
            return Err(HandbookError::EntryCountOverflow);
        }
        if !entry.verify() {
            return Err(HandbookError::DigestMismatch { key: entry.key });
        }

        let hash = hash_key(&entry.key);
        if self.find_entry_idx(&entry.key, hash).is_some() {
            return Err(HandbookError::DuplicateKey(entry.key));
        }

        self.ensure_slot_capacity()?;
        let entry_idx = self.entries.len() as u32;
        self.entries.push(entry);
        Self::insert_slot_into(&mut self.index, hash, entry_idx);
        Ok(())
    }

    /// Looks up an entry by exact key in O(1) expected time.
    #[inline]
    pub fn get(&self, key: &str) -> Option<&HandbookEntry> {
        if key.is_empty() || self.index.is_empty() {
            return None;
        }
        let hash = hash_key(key);
        let idx = self.find_entry_idx(key, hash)?;
        Some(&self.entries[idx])
    }

    /// Looks up an entry's exact verbatim payload by key.
    #[inline]
    pub fn get_verbatim(&self, key: &str) -> Option<&str> {
        self.get(key).map(|e| e.verbatim.as_str())
    }

    /// Returns `true` if `key` is present in the store.
    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// Re-hashes the stored verbatim payload for `key` and compares it against
    /// its stored `blake3_digest` in constant time (`ct_eq_32`).
    ///
    /// Returns `false` if the key is absent or if the digest does not match.
    #[inline]
    pub fn verify_entry(&self, key: &str) -> bool {
        match self.get(key) {
            Some(entry) => entry.verify(),
            None => false,
        }
    }

    /// Verifies every entry's payload digest in constant time and checks that
    /// every entry is reachable via the Robin-Hood index.
    pub fn verify_all(&self) -> bool {
        if self.entries.is_empty() {
            return true;
        }
        if self.index.is_empty() {
            return false;
        }
        for (idx, entry) in self.entries.iter().enumerate() {
            if !entry.verify() {
                return false;
            }
            let hash = hash_key(&entry.key);
            if self.find_entry_idx(&entry.key, hash) != Some(idx) {
                return false;
            }
        }
        true
    }

    /// Computes the deterministic, insertion-order-independent Merkle/BLAKE3
    /// root digest over all entries sorted by `(key, namespace)`.
    pub fn seal_root_digest(&self) -> [u8; HANDBOOK_DIGEST_LEN] {
        let order = self.sorted_indices();
        self.root_digest_from_order(&order)
    }

    /// Encodes the store into the canonical, deterministic `SOMA-HB1` binary format
    /// with entries sorted by `(key, namespace)`.
    pub fn encode_bytes(&self) -> Vec<u8> {
        let order = self.sorted_indices();
        let root = self.root_digest_from_order(&order);

        let body_len: usize = order
            .iter()
            .map(|&idx| {
                let e = &self.entries[idx];
                12 + HANDBOOK_DIGEST_LEN + e.key.len() + e.namespace.len() + e.verbatim.len()
            })
            .sum();

        let mut out = Vec::with_capacity(HANDBOOK_HEADER_LEN + body_len);
        out.extend_from_slice(&HANDBOOK_MAGIC);
        out.extend_from_slice(&HANDBOOK_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&root);

        for &idx in &order {
            let e = &self.entries[idx];
            out.extend_from_slice(&(e.key.len() as u32).to_le_bytes());
            out.extend_from_slice(&(e.namespace.len() as u32).to_le_bytes());
            out.extend_from_slice(&(e.verbatim.len() as u32).to_le_bytes());
            out.extend_from_slice(&e.blake3_digest);
            out.extend_from_slice(e.key.as_bytes());
            out.extend_from_slice(e.namespace.as_bytes());
            out.extend_from_slice(e.verbatim.as_bytes());
        }
        out
    }

    /// Decodes a `SOMA-HB1` byte slice with strict bounds checking, UTF-8
    /// validation, duplicate-key rejection, per-entry constant-time BLAKE3
    /// verification, and Merkle root verification.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, HandbookError> {
        if bytes.len() < HANDBOOK_HEADER_LEN {
            return Err(HandbookError::Truncated);
        }
        if bytes[0..8] != HANDBOOK_MAGIC {
            return Err(HandbookError::InvalidMagic);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != HANDBOOK_VERSION {
            return Err(HandbookError::UnsupportedVersion(version));
        }
        let flags = u16::from_le_bytes([bytes[10], bytes[11]]);
        if flags != 0 {
            return Err(HandbookError::UnsupportedFlags(flags));
        }
        let entry_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let mut expected_root = [0u8; HANDBOOK_DIGEST_LEN];
        expected_root.copy_from_slice(&bytes[16..HANDBOOK_HEADER_LEN]);

        let remaining = bytes.len() - HANDBOOK_HEADER_LEN;
        if entry_count > remaining / MIN_ENTRY_WIRE_LEN {
            return Err(HandbookError::Truncated);
        }

        let mut store = Self::with_capacity(entry_count);
        let mut pos = HANDBOOK_HEADER_LEN;

        for _ in 0..entry_count {
            let key_len = read_u32_le(bytes, &mut pos)? as usize;
            let ns_len = read_u32_le(bytes, &mut pos)? as usize;
            let verb_len = read_u32_le(bytes, &mut pos)? as usize;
            let digest_slice = take_slice(bytes, &mut pos, HANDBOOK_DIGEST_LEN)?;
            let mut blake3_digest = [0u8; HANDBOOK_DIGEST_LEN];
            blake3_digest.copy_from_slice(digest_slice);

            let key_bytes = take_slice(bytes, &mut pos, key_len)?;
            let ns_bytes = take_slice(bytes, &mut pos, ns_len)?;
            let verb_bytes = take_slice(bytes, &mut pos, verb_len)?;

            let key = core::str::from_utf8(key_bytes).map_err(|_| HandbookError::InvalidUtf8)?;
            let namespace =
                core::str::from_utf8(ns_bytes).map_err(|_| HandbookError::InvalidUtf8)?;
            let verbatim =
                core::str::from_utf8(verb_bytes).map_err(|_| HandbookError::InvalidUtf8)?;

            let entry = HandbookEntry {
                key: String::from(key),
                namespace: String::from(namespace),
                verbatim: String::from(verbatim),
                blake3_digest,
            };
            store.insert_entry(entry)?;
        }

        if pos != bytes.len() {
            return Err(HandbookError::TrailingBytes);
        }

        let actual_root = store.seal_root_digest();
        if !ct_eq_32(&actual_root, &expected_root) {
            return Err(HandbookError::RootDigestMismatch);
        }

        Ok(store)
    }

    fn sorted_indices(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            let ea = &self.entries[a];
            let eb = &self.entries[b];
            ea.key
                .as_bytes()
                .cmp(eb.key.as_bytes())
                .then_with(|| ea.namespace.as_bytes().cmp(eb.namespace.as_bytes()))
        });
        order
    }

    fn root_digest_from_order(&self, order: &[usize]) -> [u8; HANDBOOK_DIGEST_LEN] {
        if order.is_empty() {
            return blake3_hash(EMPTY_ROOT_TAG);
        }
        let mut leaves = Vec::with_capacity(order.len());
        for &idx in order {
            leaves.push(compute_leaf_digest(&self.entries[idx]));
        }
        merkle_root_from_leaves(leaves, order.len() as u64)
    }

    fn ensure_slot_capacity(&mut self) -> Result<(), HandbookError> {
        if self.index.is_empty() {
            self.index = vec![IndexSlot::EMPTY; MIN_INDEX_CAP];
            return Ok(());
        }
        let needed = self
            .entries
            .len()
            .checked_add(1)
            .and_then(|n| n.checked_mul(2))
            .ok_or(HandbookError::EntryCountOverflow)?;
        if needed <= self.index.len() {
            return Ok(());
        }
        let new_cap = self
            .index
            .len()
            .checked_mul(2)
            .ok_or(HandbookError::EntryCountOverflow)?;
        let mut new_index = vec![IndexSlot::EMPTY; new_cap];
        for slot in &self.index {
            if slot.psl != 0 {
                Self::insert_slot_into(&mut new_index, slot.hash, slot.entry_idx);
            }
        }
        self.index = new_index;
        Ok(())
    }

    #[inline]
    fn insert_slot_into(table: &mut [IndexSlot], hash: u64, entry_idx: u32) {
        let mask = table.len() - 1;
        let mut pos = (hash as usize) & mask;
        let mut candidate = IndexSlot {
            hash,
            entry_idx,
            psl: 1,
        };
        loop {
            let slot = table[pos];
            if slot.psl == 0 {
                table[pos] = candidate;
                return;
            }
            if candidate.psl > slot.psl {
                table[pos] = candidate;
                candidate = slot;
            }
            pos = (pos + 1) & mask;
            candidate.psl += 1;
        }
    }

    #[inline]
    fn find_entry_idx(&self, key: &str, hash: u64) -> Option<usize> {
        if self.index.is_empty() {
            return None;
        }
        let mask = self.index.len() - 1;
        let mut pos = (hash as usize) & mask;
        let mut dist: u32 = 1;
        loop {
            let slot = self.index[pos];
            if slot.psl == 0 || dist > slot.psl {
                return None;
            }
            if slot.hash == hash {
                let idx = slot.entry_idx as usize;
                if self.entries[idx].key == key {
                    return Some(idx);
                }
            }
            pos = (pos + 1) & mask;
            dist += 1;
        }
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], pos: &mut usize) -> Result<u32, HandbookError> {
    let slice = take_slice(bytes, pos, 4)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn take_slice<'a>(bytes: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], HandbookError> {
    let end = pos.checked_add(len).ok_or(HandbookError::Truncated)?;
    let slice = bytes.get(*pos..end).ok_or(HandbookError::Truncated)?;
    *pos = end;
    Ok(slice)
}

// ---------------------------------------------------------------------------
// WoodshopRouter (Soma `proof_a` Woodshop Split)
// ---------------------------------------------------------------------------

/// Destination selected by [`WoodshopRouter`] under Soma's `proof_a` Woodshop Split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WoodshopRoute {
    /// Verbatim lookup hit or exact register/syscall/hex/constant/API signature query.
    /// Zero weight hallucination allowed.
    HandbookExact,
    /// Procedural coding, repair, or phrasing skill mapped to an 8-byte `.craft` coordinate.
    SpectralCraft,
    /// Associative episodic recall mapped to a 16 KiB holographic Engram.
    HolographicEngram,
    /// General open-ended synthesis routed to the frozen base spine.
    FallbackSpine,
}

/// Deterministic, zero-allocation router enforcing Soma's `proof_a` Woodshop Split.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WoodshopRouter;

impl WoodshopRouter {
    /// Creates a new [`WoodshopRouter`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Classifies `query` deterministically given whether an exact `.handbook`
    /// entry hit and/or a `.craft` skill matched.
    pub fn route(
        &self,
        query: &str,
        has_handbook_hit: bool,
        has_craft_match: bool,
    ) -> WoodshopRoute {
        if has_handbook_hit {
            return WoodshopRoute::HandbookExact;
        }
        if targets_code_or_synthesis(query) {
            return if has_craft_match {
                WoodshopRoute::SpectralCraft
            } else {
                WoodshopRoute::FallbackSpine
            };
        }
        if targets_exact_technical_fact(query) {
            return WoodshopRoute::HandbookExact;
        }
        if has_craft_match || targets_procedural_craft(query) {
            return WoodshopRoute::SpectralCraft;
        }
        if targets_episodic_engram(query) {
            return WoodshopRoute::HolographicEngram;
        }
        WoodshopRoute::FallbackSpine
    }

    /// Convenience helper combining a direct [`HandbookStore`] lookup with routing.
    #[inline]
    pub fn route_with_store<'a>(
        &self,
        store: &'a HandbookStore,
        query: &str,
        has_craft_match: bool,
    ) -> (WoodshopRoute, Option<&'a HandbookEntry>) {
        let hit = store.get(query.trim());
        let route = self.route(query, hit.is_some(), has_craft_match);
        (route, hit)
    }
}

/// Returns `true` if `query` is a code-completion, FIM, or `SXUI_TASK:` synthesis prompt
/// that must route to generative inference rather than an exact `.handbook` fact abstain.
fn targets_code_or_synthesis(query: &str) -> bool {
    let trimmed = query.trim_start();
    if trimmed.starts_with("SXUI_TASK:") {
        return true;
    }
    if query.contains("<fim_prefix>")
        || query.contains("<fim_suffix>")
        || query.contains("<fim_middle>")
        || query.contains("<|fim_")
    {
        return true;
    }
    query
        .as_bytes()
        .iter()
        .any(|&b| matches!(b, b'{' | b'}' | b';' | b'\n'))
}

/// Returns `true` if `query` targets an exact register, syscall, hex literal,
/// uppercase constant, hardware code (e.g., `NV90B5`), or API signature.
fn targets_exact_technical_fact(query: &str) -> bool {
    let bytes = query.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if bytes.windows(2).any(|w| w == b"::" || w == b"->") {
        return true;
    }
    if has_hex_literal(bytes) || has_api_call_syntax(bytes) || has_fn_signature(bytes) {
        return true;
    }

    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && !is_token_char(bytes[i]) {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && is_token_char(bytes[i]) {
            i += 1;
        }
        if start == i {
            continue;
        }
        let tok = &bytes[start..i];
        if is_uppercase_constant_token(tok)
            || is_hardware_code_token(tok)
            || matches_exact_keyword(tok)
        {
            return true;
        }
    }
    false
}

/// Returns `true` if `query` expresses a procedural coding, repair, or phrasing task.
fn targets_procedural_craft(query: &str) -> bool {
    let bytes = query.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && !is_word_char(bytes[i]) {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && is_word_char(bytes[i]) {
            i += 1;
        }
        if start == i {
            continue;
        }
        if matches_craft_keyword(&bytes[start..i]) {
            return true;
        }
    }
    false
}

/// Returns `true` if `query` asks for associative or episodic memory recall.
fn targets_episodic_engram(query: &str) -> bool {
    let bytes = query.as_bytes();
    if contains_phrase_ci(bytes, b"last time")
        || contains_phrase_ci(bytes, b"last session")
        || contains_phrase_ci(bytes, b"last week")
        || contains_phrase_ci(bytes, b"earlier today")
        || contains_phrase_ci(bytes, b"before we")
        || contains_phrase_ci(bytes, b"we tried")
        || contains_phrase_ci(bytes, b"did we")
        || contains_phrase_ci(bytes, b"have we")
        || contains_phrase_ci(bytes, b"what did i")
        || contains_phrase_ci(bytes, b"what did we")
        || contains_phrase_ci(bytes, b"remind me")
    {
        return true;
    }

    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && !is_word_char(bytes[i]) {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && is_word_char(bytes[i]) {
            i += 1;
        }
        if start == i {
            continue;
        }
        if matches_engram_keyword(&bytes[start..i]) {
            return true;
        }
    }
    false
}

#[inline]
fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_word_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn has_hex_literal(bytes: &[u8]) -> bool {
    if bytes.len() < 3 {
        return false;
    }
    let mut i = 0;
    while i + 2 < bytes.len() {
        let prev_ok = i == 0 || !is_token_char(bytes[i - 1]);
        if prev_ok
            && bytes[i] == b'0'
            && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
            && bytes[i + 2].is_ascii_hexdigit()
        {
            return true;
        }
        i += 1;
    }
    false
}

fn has_api_call_syntax(bytes: &[u8]) -> bool {
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'(' && i > 0 && is_token_char(bytes[i - 1]) {
            if bytes[i + 1..].contains(&b')') {
                return true;
            }
        }
    }
    false
}

fn has_fn_signature(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 3 < bytes.len() {
        let prev_ok = i == 0 || !is_token_char(bytes[i - 1]);
        if prev_ok
            && bytes[i].eq_ignore_ascii_case(&b'f')
            && bytes[i + 1].eq_ignore_ascii_case(&b'n')
            && bytes[i + 2] == b' '
        {
            let mut j = i + 3;
            while j < bytes.len() && bytes[j] == b' ' {
                j += 1;
            }
            if j < bytes.len() && (bytes[j].is_ascii_alphabetic() || bytes[j] == b'_') {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Detects `SYS_ENDPOINT`, `AWCC_GMODE`, `SXP9_MAGIC`, `CAP_NET`, etc.
fn is_uppercase_constant_token(tok: &[u8]) -> bool {
    if tok.len() < 4 || !tok.contains(&b'_') {
        return false;
    }
    let mut upper_count = 0usize;
    for &b in tok {
        if b.is_ascii_uppercase() {
            upper_count += 1;
        } else if !b.is_ascii_digit() && b != b'_' {
            return false;
        }
    }
    upper_count >= 2
}

/// Detects hardware/engine identifiers like `NV90B5`, `NVC7C0`, `BAR0`, `IRQ11`.
fn is_hardware_code_token(tok: &[u8]) -> bool {
    if tok.len() >= 6
        && tok[0].eq_ignore_ascii_case(&b'n')
        && tok[1].eq_ignore_ascii_case(&b'v')
        && tok[2..].iter().all(|b| b.is_ascii_hexdigit())
        && tok[2..].iter().any(|b| b.is_ascii_digit())
    {
        return true;
    }
    if tok.len() == 4
        && eq_ignore_case(&tok[..3], b"bar")
        && matches!(tok[3], b'0'..=b'5')
    {
        return true;
    }
    if tok.len() >= 4
        && eq_ignore_case(&tok[..3], b"irq")
        && tok[3..].iter().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    false
}

#[inline]
fn eq_ignore_case(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.eq_ignore_ascii_case(y))
}

fn contains_phrase_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let max_start = haystack.len() - needle.len();
    for start in 0..=max_start {
        let prev_ok = start == 0 || !is_word_char(haystack[start - 1]);
        let end = start + needle.len();
        let next_ok = end == haystack.len() || !is_word_char(haystack[end]);
        if prev_ok && next_ok && eq_ignore_case(&haystack[start..end], needle) {
            return true;
        }
    }
    false
}

fn matches_exact_keyword(tok: &[u8]) -> bool {
    const EXACT_KEYWORDS: &[&[u8]] = &[
        b"syscall",
        b"syscalls",
        b"register",
        b"registers",
        b"regmap",
        b"opcode",
        b"opcodes",
        b"mmio",
        b"msr",
        b"pci",
        b"offset",
        b"offsets",
        b"constant",
        b"constants",
        b"magic",
        b"abi",
        b"signature",
        b"signatures",
        b"ioctl",
        b"errno",
        b"bitmask",
        b"bitfield",
        b"handbook",
        b"verbatim",
        b"endpoint",
        b"hex",
    ];
    EXACT_KEYWORDS.iter().any(|kw| eq_ignore_case(tok, kw))
}

fn matches_craft_keyword(tok: &[u8]) -> bool {
    const CRAFT_KEYWORDS: &[&[u8]] = &[
        b"implement",
        b"refactor",
        b"debug",
        b"patch",
        b"fix",
        b"repair",
        b"rewrite",
        b"optimize",
        b"compile",
        b"scaffold",
        b"format",
        b"rephrase",
        b"summarize",
        b"draft",
        b"translate",
        b"proofread",
        b"lint",
        b"bench",
        b"benchmark",
        b"phrasing",
        b"coding",
        b"procedural",
        b"craft",
        b"kintsugi",
        b"write",
    ];
    CRAFT_KEYWORDS.iter().any(|kw| eq_ignore_case(tok, kw))
}

fn matches_engram_keyword(tok: &[u8]) -> bool {
    const ENGRAM_KEYWORDS: &[&[u8]] = &[
        b"remember",
        b"recall",
        b"yesterday",
        b"earlier",
        b"previously",
        b"episode",
        b"episodic",
        b"engram",
        b"memory",
        b"conversation",
        b"discussed",
        b"mentioned",
        b"forgot",
        b"history",
    ];
    ENGRAM_KEYWORDS.iter().any(|kw| eq_ignore_case(tok, kw))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_routes_code_fim_and_sxui_synthesis_to_spine_or_craft_without_breaking_exact_facts() {
        let router = WoodshopRouter::new();

        // Code body / FIM / SXUI_TASK prompts route to FallbackSpine (or SpectralCraft when craft matched).
        assert_eq!(
            router.route("fn add(a: i32, b: i32) -> i32 { ", false, false),
            WoodshopRoute::FallbackSpine
        );
        assert_eq!(
            router.route("fn add(a: i32, b: i32) -> i32 { ", false, true),
            WoodshopRoute::SpectralCraft
        );
        assert_eq!(
            router.route("<fim_prefix>let x = <fim_suffix>;<fim_middle>", false, false),
            WoodshopRoute::FallbackSpine
        );
        assert_eq!(
            router.route("<|fim_prefix|>fn f() {<|fim_suffix|>}<|fim_middle|>", false, false),
            WoodshopRoute::FallbackSpine
        );
        assert_eq!(
            router.route("SXUI_TASK: summarize [n1] page", false, false),
            WoodshopRoute::FallbackSpine
        );
        assert_eq!(
            router.route("SXUI_TASK:summarize\nSOURCE:x9://local/doc\n[node 1] text\n", false, false),
            WoodshopRoute::FallbackSpine
        );

        // Handbook hit always wins, even over code/FIM/SXUI syntax.
        assert_eq!(
            router.route("fn add(a: i32, b: i32) -> i32 { ", true, true),
            WoodshopRoute::HandbookExact
        );

        // Exact technical facts still route to HandbookExact on miss.
        for exact in [
            "SYS_ENDPOINT",
            "AWCC_GMODE",
            "NV90B5",
            "0x0044",
            "sex_soma_abi::AdvisoryPolicySlot",
            "what is the signature of sys_send(u64, u64)?",
        ] {
            assert_eq!(
                router.route(exact, false, false),
                WoodshopRoute::HandbookExact,
                "expected HandbookExact for `{exact}`"
            );
        }
    }
}
