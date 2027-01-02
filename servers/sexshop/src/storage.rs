// SPDX-License-Identifier: GPL-3.0-only
//! Atomic `/store` backends implementing `sex_pkg::journal::StoreBackend`.
//!
//! Provides:
//! - [`MemoryStore`]: path-validated, budget-bounded in-memory backend with deterministic
//!   write/remove failure injection for unit testing.
//! - [`DurableBacking`] & [`DurableStore`]: crash-safe, dual-slot A/B BLAKE3-checksummed
//!   persistent backend for bare-metal `x86_64-sex` services (and host persistence tests).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Bound;
use sex_pkg::blake3_cas::blake3;
use sex_pkg::journal::{BackendError, StoreBackend};

/// Maximum store-relative path length in bytes.
pub const MAX_STORE_PATH_BYTES: usize = 256;
/// Default store byte ceiling (16 MiB) preventing unbounded memory growth.
pub const DEFAULT_MAX_STORE_BYTES: usize = 16 * 1024 * 1024;
/// Magic header for [`DurableStore`] dual-slot superblocks (`SXSHOP01`).
pub const DURABLE_MAGIC: [u8; 8] = *b"SXSHOP01";
/// Current on-media format version for [`DurableStore`].
pub const DURABLE_VERSION: u32 = 1;
/// Size of each slot's superblock header in bytes:
/// `[magic:8][version:4][flags:4][generation:8][payload_len:8][blake3:32]`.
pub const DURABLE_HEADER_BYTES: usize = 64;
/// Minimum total capacity for a dual-slot [`DurableBacking`] (two 4 KiB slots).
pub const MIN_DURABLE_CAPACITY_BYTES: usize = 8192;

/// Validates that `path` is a clean, relative, traversal-free store path without
/// control characters (C0 `0x00..=0x1F`, DEL `0x7F`, or C1 `U+0080..=U+009F`).
pub fn validate_store_path(path: &str) -> Result<(), BackendError> {
    let bytes = path.as_bytes();
    if bytes.is_empty()
        || bytes.len() > MAX_STORE_PATH_BYTES
        || bytes[0] == b'/'
        || bytes[bytes.len() - 1] == b'/'
    {
        return Err(BackendError::Io(format!("invalid store path: '{path}'")));
    }
    let mut comp_start = 0usize;
    let mut has_non_ascii = false;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'/' {
            let comp = &bytes[comp_start..i];
            if comp.is_empty() || comp == b"." || comp == b".." {
                return Err(BackendError::Io(format!("unsafe store path: '{path}'")));
            }
            comp_start = i + 1;
        } else if b < 0x20 || b == 0x7F || b == b'\\' {
            return Err(BackendError::Io(format!("invalid store path: '{path}'")));
        } else if b >= 0x80 {
            has_non_ascii = true;
        }
    }
    let last = &bytes[comp_start..];
    if last.is_empty() || last == b"." || last == b".." {
        return Err(BackendError::Io(format!("unsafe store path: '{path}'")));
    }
    if has_non_ascii && path.chars().any(char::is_control) {
        return Err(BackendError::Io(format!("invalid store path: '{path}'")));
    }
    Ok(())
}

/// Validates a listing prefix (empty prefix lists the whole store).
fn validate_prefix(prefix: &str) -> Result<(), BackendError> {
    if prefix.is_empty() {
        return Ok(());
    }
    let bytes = prefix.as_bytes();
    if bytes.len() > MAX_STORE_PATH_BYTES || bytes[0] == b'/' {
        return Err(BackendError::Io(format!("invalid store prefix: '{prefix}'")));
    }
    let trimmed = prefix.trim_end_matches('/').as_bytes();
    if trimmed.is_empty() {
        return Err(BackendError::Io(format!("unsafe store prefix: '{prefix}'")));
    }
    let mut comp_start = 0usize;
    let mut has_non_ascii = false;
    for (i, &b) in trimmed.iter().enumerate() {
        if b == b'/' {
            let comp = &trimmed[comp_start..i];
            if comp.is_empty() || comp == b"." || comp == b".." {
                return Err(BackendError::Io(format!("unsafe store prefix: '{prefix}'")));
            }
            comp_start = i + 1;
        } else if b < 0x20 || b == 0x7F || b == b'\\' {
            return Err(BackendError::Io(format!("invalid store prefix: '{prefix}'")));
        } else if b >= 0x80 {
            has_non_ascii = true;
        }
    }
    let last = &trimmed[comp_start..];
    if last.is_empty() || last == b"." || last == b".." {
        return Err(BackendError::Io(format!("unsafe store prefix: '{prefix}'")));
    }
    if has_non_ascii && prefix.chars().any(char::is_control) {
        return Err(BackendError::Io(format!("invalid store prefix: '{prefix}'")));
    }
    Ok(())
}

/// O(log N + K) sorted-range prefix listing over a `BTreeMap<String, Vec<u8>>`.
#[inline]
fn btree_list_prefix(files: &BTreeMap<String, Vec<u8>>, prefix: &str) -> Vec<String> {
    if prefix.is_empty() {
        return files.keys().cloned().collect();
    }
    files
        .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
        .take_while(|(k, _)| k.starts_with(prefix))
        .map(|(k, _)| k.clone())
        .collect()
}

/// Atomic in-memory `/store` holding CAS blobs, executables, package data, registry
/// records, epoch floors, trust keys, and BLAKE3-checksummed WAL journals.
#[derive(Clone, Debug)]
pub struct MemoryStore {
    files: BTreeMap<String, Vec<u8>>,
    total_bytes: usize,
    max_total_bytes: usize,
    fail_write_prefix: Option<String>,
    fail_remove_prefix: Option<String>,
}

impl Default for MemoryStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryStore {
    pub fn new() -> Self {
        Self::with_budget(DEFAULT_MAX_STORE_BYTES)
    }

    pub fn with_budget(max_total_bytes: usize) -> Self {
        Self {
            files: BTreeMap::new(),
            total_bytes: 0,
            max_total_bytes,
            fail_write_prefix: None,
            fail_remove_prefix: None,
        }
    }

    /// Causes subsequent writes matching `prefix` to fail with `BackendError::Io`
    /// so rollback behavior can be exercised deterministically.
    pub fn inject_write_failure(&mut self, prefix: impl Into<String>) {
        self.fail_write_prefix = Some(prefix.into());
    }

    pub fn clear_write_failure(&mut self) {
        self.fail_write_prefix = None;
    }

    /// Causes subsequent removals matching `prefix` to fail with `BackendError::Io`
    /// so prune rollback behavior can be exercised deterministically.
    pub fn inject_remove_failure(&mut self, prefix: impl Into<String>) {
        self.fail_remove_prefix = Some(prefix.into());
    }

    pub fn clear_remove_failure(&mut self) {
        self.fail_remove_prefix = None;
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes as u64
    }

    pub fn max_total_bytes(&self) -> usize {
        self.max_total_bytes
    }
}

impl StoreBackend for MemoryStore {
    fn read(&self, path: &str) -> Result<Vec<u8>, BackendError> {
        validate_store_path(path)?;
        self.files.get(path).cloned().ok_or(BackendError::NotFound)
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), BackendError> {
        validate_store_path(path)?;
        if let Some(ref prefix) = self.fail_write_prefix {
            if path.starts_with(prefix.as_str()) {
                return Err(BackendError::Io(format!("write rejected on '{path}'")));
            }
        }
        if let Some(slot) = self.files.get_mut(path) {
            let projected = self
                .total_bytes
                .saturating_sub(slot.len())
                .checked_add(data.len())
                .ok_or_else(|| BackendError::Io("store byte counter overflow".into()))?;
            if projected > self.max_total_bytes {
                return Err(BackendError::Io(format!(
                    "store capacity exceeded ({projected} > {})",
                    self.max_total_bytes
                )));
            }
            slot.clear();
            slot.extend_from_slice(data);
            self.total_bytes = projected;
            return Ok(());
        }
        let projected = self
            .total_bytes
            .checked_add(data.len())
            .ok_or_else(|| BackendError::Io("store byte counter overflow".into()))?;
        if projected > self.max_total_bytes {
            return Err(BackendError::Io(format!(
                "store capacity exceeded ({projected} > {})",
                self.max_total_bytes
            )));
        }
        self.files.insert(path.to_string(), data.to_vec());
        self.total_bytes = projected;
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), BackendError> {
        validate_store_path(path)?;
        if let Some(ref prefix) = self.fail_remove_prefix {
            if path.starts_with(prefix.as_str()) {
                return Err(BackendError::Io(format!("remove rejected on '{path}'")));
            }
        }
        if let Some(removed) = self.files.remove(path) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.len());
        }
        Ok(())
    }

    fn exists(&self, path: &str) -> bool {
        validate_store_path(path).is_ok() && self.files.contains_key(path)
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError> {
        validate_prefix(prefix)?;
        Ok(btree_list_prefix(&self.files, prefix))
    }
}

/// Byte-addressable durable backing medium for [`DurableStore`].
///
/// Implementations may wrap a SexFiles persistent file, a raw block/NVMe partition,
/// a persistent memory region, or an in-memory buffer for host tests.
pub trait DurableBacking {
    /// Total byte capacity of the backing medium (divided equally into Slot A and Slot B).
    fn capacity_bytes(&self) -> usize;
    /// Reads `buf.len()` bytes starting at byte `offset`.
    fn read_at(&self, offset: usize, buf: &mut [u8]) -> Result<(), BackendError>;
    /// Writes `data` starting at byte `offset`.
    fn write_at(&mut self, offset: usize, data: &[u8]) -> Result<(), BackendError>;
    /// Flushes all prior writes durably to stable storage.
    fn sync(&mut self) -> Result<(), BackendError>;
}

/// In-memory [`DurableBacking`] with deterministic torn-write and sync-failure injection
/// for persistence and crash-recovery verification.
#[derive(Clone, Debug)]
pub struct MemoryBacking {
    bytes: Vec<u8>,
    fail_write_after: Option<usize>,
    fail_sync: bool,
    sync_count: u64,
}

impl MemoryBacking {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            bytes: vec![0u8; capacity_bytes],
            fail_write_after: None,
            fail_sync: false,
            sync_count: 0,
        }
    }

    /// Simulates a power cut / torn write: writes at most `allow_bytes` on the next
    /// `write_at` call, then fails with `BackendError::Io`.
    pub fn inject_torn_write(&mut self, allow_bytes: usize) {
        self.fail_write_after = Some(allow_bytes);
    }

    pub fn clear_write_fault(&mut self) {
        self.fail_write_after = None;
    }

    pub fn inject_sync_failure(&mut self) {
        self.fail_sync = true;
    }

    pub fn clear_sync_failure(&mut self) {
        self.fail_sync = false;
    }

    pub fn sync_count(&self) -> u64 {
        self.sync_count
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn raw_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl DurableBacking for MemoryBacking {
    fn capacity_bytes(&self) -> usize {
        self.bytes.len()
    }

    fn read_at(&self, offset: usize, buf: &mut [u8]) -> Result<(), BackendError> {
        let end = offset
            .checked_add(buf.len())
            .ok_or_else(|| BackendError::Io("backing read offset overflow".into()))?;
        let slice = self
            .bytes
            .get(offset..end)
            .ok_or_else(|| BackendError::Io("backing read out of bounds".into()))?;
        buf.copy_from_slice(slice);
        Ok(())
    }

    fn write_at(&mut self, offset: usize, data: &[u8]) -> Result<(), BackendError> {
        let end = offset
            .checked_add(data.len())
            .ok_or_else(|| BackendError::Io("backing write offset overflow".into()))?;
        if end > self.bytes.len() {
            return Err(BackendError::Io("backing write out of bounds".into()));
        }
        if let Some(limit) = self.fail_write_after {
            let partial = limit.min(data.len());
            self.bytes[offset..offset + partial].copy_from_slice(&data[..partial]);
            return Err(BackendError::Io("simulated torn write".into()));
        }
        self.bytes[offset..end].copy_from_slice(data);
        Ok(())
    }

    fn sync(&mut self) -> Result<(), BackendError> {
        if self.fail_sync {
            return Err(BackendError::Io("simulated sync failure".into()));
        }
        self.sync_count = self.sync_count.saturating_add(1);
        Ok(())
    }
}

struct ParsedSlot {
    generation: u64,
    files: BTreeMap<String, Vec<u8>>,
    total_bytes: usize,
}

/// Crash-safe, dual-slot A/B BLAKE3-checksummed persistent [`StoreBackend`].
///
/// Every mutation serializes the store snapshot and commits it to the inactive slot
/// (`active_slot ^ 1`) with `generation + 1`, followed by `backing.sync()`. If power is
/// lost or I/O fails mid-write, the previously committed slot stays intact and is
/// recovered automatically on the next [`DurableStore::open`].
pub struct DurableStore<D: DurableBacking> {
    backing: D,
    slot_size: usize,
    active_slot: usize,
    generation: u64,
    files: BTreeMap<String, Vec<u8>>,
    total_bytes: usize,
    frame_scratch: Vec<u8>,
    fail_write_prefix: Option<String>,
    fail_remove_prefix: Option<String>,
}

impl<D: DurableBacking> DurableStore<D> {
    /// Opens an existing durable store or initializes a blank backing medium.
    pub fn open(backing: D) -> Result<Self, BackendError> {
        let cap = backing.capacity_bytes();
        if cap < MIN_DURABLE_CAPACITY_BYTES {
            return Err(BackendError::Io(format!(
                "durable backing too small ({cap} < {MIN_DURABLE_CAPACITY_BYTES})"
            )));
        }
        let slot_size = cap / 2;
        if slot_size <= DURABLE_HEADER_BYTES {
            return Err(BackendError::Io("durable slot too small for header".into()));
        }

        let mut blank_a = false;
        let mut blank_b = false;
        let slot_a = Self::read_slot(&backing, 0, slot_size, &mut blank_a)?;
        let slot_b = Self::read_slot(&backing, slot_size, slot_size, &mut blank_b)?;

        let build = |active_slot, generation, files, total_bytes| Self {
            backing,
            slot_size,
            active_slot,
            generation,
            files,
            total_bytes,
            frame_scratch: Vec::new(),
            fail_write_prefix: None,
            fail_remove_prefix: None,
        };

        match (slot_a, slot_b) {
            (Some(a), Some(b)) => {
                if b.generation > a.generation {
                    Ok(build(1, b.generation, b.files, b.total_bytes))
                } else {
                    Ok(build(0, a.generation, a.files, a.total_bytes))
                }
            }
            (Some(a), None) => Ok(build(0, a.generation, a.files, a.total_bytes)),
            (None, Some(b)) => Ok(build(1, b.generation, b.files, b.total_bytes)),
            (None, None) => {
                if blank_a && blank_b {
                    Ok(build(1, 0, BTreeMap::new(), 0))
                } else {
                    Err(BackendError::Io(
                        "corrupt durable store: neither slot A nor slot B has a valid BLAKE3 superblock"
                            .into(),
                    ))
                }
            }
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn active_slot(&self) -> usize {
        self.active_slot
    }

    pub fn slot_size(&self) -> usize {
        self.slot_size
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes as u64
    }

    pub fn backing(&self) -> &D {
        &self.backing
    }

    pub fn backing_mut(&mut self) -> &mut D {
        &mut self.backing
    }

    pub fn into_backing(self) -> D {
        self.backing
    }

    pub fn inject_write_failure(&mut self, prefix: impl Into<String>) {
        self.fail_write_prefix = Some(prefix.into());
    }

    pub fn clear_write_failure(&mut self) {
        self.fail_write_prefix = None;
    }

    pub fn inject_remove_failure(&mut self, prefix: impl Into<String>) {
        self.fail_remove_prefix = Some(prefix.into());
    }

    pub fn clear_remove_failure(&mut self) {
        self.fail_remove_prefix = None;
    }

    fn read_slot(
        backing: &D,
        offset: usize,
        slot_size: usize,
        is_blank: &mut bool,
    ) -> Result<Option<ParsedSlot>, BackendError> {
        let mut header = [0u8; DURABLE_HEADER_BYTES];
        backing.read_at(offset, &mut header)?;
        if header.iter().all(|&b| b == 0) {
            *is_blank = true;
            return Ok(None);
        }
        *is_blank = false;
        if header[0..8] != DURABLE_MAGIC {
            return Ok(None);
        }
        let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
        let flags = u32::from_le_bytes(header[12..16].try_into().unwrap());
        let generation = u64::from_le_bytes(header[16..24].try_into().unwrap());
        let payload_len_u64 = u64::from_le_bytes(header[24..32].try_into().unwrap());
        if version != DURABLE_VERSION || flags != 0 || generation == 0 {
            return Ok(None);
        }
        let Ok(payload_len) = usize::try_from(payload_len_u64) else {
            return Ok(None);
        };
        if payload_len > slot_size - DURABLE_HEADER_BYTES {
            return Ok(None);
        }

        // Single allocation for `[header[0..32] || payload]` so BLAKE3 hashes in place
        // with zero extra buffer or payload memcpy.
        let mut hash_and_payload = vec![0u8; 32 + payload_len];
        hash_and_payload[0..32].copy_from_slice(&header[0..32]);
        if payload_len > 0 {
            backing.read_at(offset + DURABLE_HEADER_BYTES, &mut hash_and_payload[32..])?;
        }

        let actual_digest = blake3(&hash_and_payload);
        if actual_digest.0 != header[32..64] {
            return Ok(None);
        }

        let Some((files, total_bytes)) = Self::decode_payload(&hash_and_payload[32..]) else {
            return Ok(None);
        };
        Ok(Some(ParsedSlot {
            generation,
            files,
            total_bytes,
        }))
    }

    fn payload_encoded_len(files: &BTreeMap<String, Vec<u8>>) -> Result<usize, BackendError> {
        let mut total = 4usize;
        for (k, v) in files {
            total = total
                .checked_add(8)
                .and_then(|n| n.checked_add(k.len()))
                .and_then(|n| n.checked_add(v.len()))
                .ok_or_else(|| BackendError::Io("durable snapshot size overflow".into()))?;
        }
        Ok(total)
    }

    fn encode_payload_into(
        files: &BTreeMap<String, Vec<u8>>,
        out: &mut Vec<u8>,
    ) -> Result<(), BackendError> {
        let count = u32::try_from(files.len())
            .map_err(|_| BackendError::Io("too many files in durable store".into()))?;
        out.extend_from_slice(&count.to_le_bytes());
        for (k, v) in files {
            let k_len = u32::try_from(k.len())
                .map_err(|_| BackendError::Io("store key too large".into()))?;
            let v_len = u32::try_from(v.len())
                .map_err(|_| BackendError::Io("store value too large".into()))?;
            out.extend_from_slice(&k_len.to_le_bytes());
            out.extend_from_slice(&v_len.to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(v);
        }
        Ok(())
    }

    fn decode_payload(payload: &[u8]) -> Option<(BTreeMap<String, Vec<u8>>, usize)> {
        if payload.len() < 4 {
            return None;
        }
        let count = u32::from_le_bytes(payload[0..4].try_into().ok()?) as usize;
        let mut at = 4usize;
        let mut files = BTreeMap::new();
        let mut total_bytes = 0usize;
        for _ in 0..count {
            if at.checked_add(8)? > payload.len() {
                return None;
            }
            let k_len = u32::from_le_bytes(payload[at..at + 4].try_into().ok()?) as usize;
            let v_len = u32::from_le_bytes(payload[at + 4..at + 8].try_into().ok()?) as usize;
            at += 8;
            let k_end = at.checked_add(k_len)?;
            let v_end = k_end.checked_add(v_len)?;
            if v_end > payload.len() {
                return None;
            }
            let path = core::str::from_utf8(&payload[at..k_end]).ok()?;
            if validate_store_path(path).is_err() || files.contains_key(path) {
                return None;
            }
            total_bytes = total_bytes.checked_add(v_len)?;
            files.insert(path.to_string(), payload[k_end..v_end].to_vec());
            at = v_end;
        }
        if at != payload.len() {
            return None;
        }
        Some((files, total_bytes))
    }

    fn commit_snapshot(&mut self) -> Result<(), BackendError> {
        let payload_len = Self::payload_encoded_len(&self.files)?;
        let needed = DURABLE_HEADER_BYTES
            .checked_add(payload_len)
            .ok_or_else(|| BackendError::Io("durable image size overflow".into()))?;
        if needed > self.slot_size {
            return Err(BackendError::Io(format!(
                "durable slot capacity exceeded ({needed} > {})",
                self.slot_size
            )));
        }

        let next_gen = self
            .generation
            .checked_add(1)
            .ok_or_else(|| BackendError::Io("durable generation counter exhausted".into()))?;
        let next_slot = self.active_slot ^ 1;
        let slot_offset = next_slot * self.slot_size;

        // Reuse a single scratch frame buffer:
        // 1. Place `header[0..32]` temporarily at `[32..64]` and encode payload at `[64..needed]`,
        //    so `[32..needed]` is already the exact contiguous BLAKE3 input `[header[0..32] || payload]`.
        // 2. Hash `&frame[32..needed]` in place (zero extra alloc, zero extra memcpy).
        // 3. Move `header[0..32]` into `[0..32]` and write digest into `[32..64]`.
        self.frame_scratch.clear();
        if self.frame_scratch.capacity() < needed {
            self.frame_scratch.reserve(needed - self.frame_scratch.len());
        }
        self.frame_scratch.resize(DURABLE_HEADER_BYTES, 0);
        self.frame_scratch[32..40].copy_from_slice(&DURABLE_MAGIC);
        self.frame_scratch[40..44].copy_from_slice(&DURABLE_VERSION.to_le_bytes());
        self.frame_scratch[44..48].copy_from_slice(&0u32.to_le_bytes());
        self.frame_scratch[48..56].copy_from_slice(&next_gen.to_le_bytes());
        self.frame_scratch[56..64].copy_from_slice(&(payload_len as u64).to_le_bytes());
        Self::encode_payload_into(&self.files, &mut self.frame_scratch)?;

        let digest = blake3(&self.frame_scratch[32..]);
        self.frame_scratch.copy_within(32..64, 0);
        self.frame_scratch[32..64].copy_from_slice(&digest.0);

        self.backing.write_at(slot_offset, &self.frame_scratch)?;
        self.backing.sync()?;
        self.active_slot = next_slot;
        self.generation = next_gen;
        Ok(())
    }
}

impl<D: DurableBacking> StoreBackend for DurableStore<D> {
    fn read(&self, path: &str) -> Result<Vec<u8>, BackendError> {
        validate_store_path(path)?;
        self.files.get(path).cloned().ok_or(BackendError::NotFound)
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), BackendError> {
        validate_store_path(path)?;
        if let Some(ref prefix) = self.fail_write_prefix {
            if path.starts_with(prefix.as_str()) {
                return Err(BackendError::Io(format!("write rejected on '{path}'")));
            }
        }
        let prev = self.files.insert(path.to_string(), data.to_vec());
        let prev_len = prev.as_ref().map_or(0, Vec::len);
        if let Err(err) = self.commit_snapshot() {
            match prev {
                Some(old) => {
                    self.files.insert(path.to_string(), old);
                }
                None => {
                    self.files.remove(path);
                }
            }
            return Err(err);
        }
        self.total_bytes = self
            .total_bytes
            .saturating_sub(prev_len)
            .saturating_add(data.len());
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), BackendError> {
        validate_store_path(path)?;
        if let Some(ref prefix) = self.fail_remove_prefix {
            if path.starts_with(prefix.as_str()) {
                return Err(BackendError::Io(format!("remove rejected on '{path}'")));
            }
        }
        let Some(prev) = self.files.remove(path) else {
            return Ok(());
        };
        let prev_len = prev.len();
        if let Err(err) = self.commit_snapshot() {
            self.files.insert(path.to_string(), prev);
            return Err(err);
        }
        self.total_bytes = self.total_bytes.saturating_sub(prev_len);
        Ok(())
    }

    fn exists(&self, path: &str) -> bool {
        validate_store_path(path).is_ok() && self.files.contains_key(path)
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError> {
        validate_prefix(prefix)?;
        Ok(btree_list_prefix(&self.files, prefix))
    }
}
