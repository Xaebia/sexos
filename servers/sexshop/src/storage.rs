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

/// Validates that `path` is a clean, relative, traversal-free store path.
pub fn validate_store_path(path: &str) -> Result<(), BackendError> {
    if path.is_empty()
        || path.len() > MAX_STORE_PATH_BYTES
        || path.starts_with('/')
        || path.ends_with('/')
        || path.contains('\\')
        || path.contains('\0')
    {
        return Err(BackendError::Io(format!("invalid store path: '{path}'")));
    }
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return Err(BackendError::Io(format!("unsafe store path: '{path}'")));
        }
    }
    Ok(())
}

/// Validates a listing prefix (empty prefix lists the whole store).
fn validate_prefix(prefix: &str) -> Result<(), BackendError> {
    if prefix.is_empty() {
        return Ok(());
    }
    if prefix.len() > MAX_STORE_PATH_BYTES
        || prefix.starts_with('/')
        || prefix.contains('\\')
        || prefix.contains('\0')
    {
        return Err(BackendError::Io(format!("invalid store prefix: '{prefix}'")));
    }
    for comp in prefix.trim_end_matches('/').split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return Err(BackendError::Io(format!("unsafe store prefix: '{prefix}'")));
        }
    }
    Ok(())
}

/// Atomic in-memory `/store` holding CAS blobs, executables, package data, registry
/// records, epoch floors, trust keys, and BLAKE3-checksummed WAL journals.
#[derive(Clone, Debug)]
pub struct MemoryStore {
    files: BTreeMap<String, Vec<u8>>,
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
        self.files.values().map(|v| v.len() as u64).sum()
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
        let existing_len = self.files.get(path).map_or(0, Vec::len);
        let current_total = self.total_bytes() as usize;
        let projected = current_total
            .saturating_sub(existing_len)
            .checked_add(data.len())
            .ok_or_else(|| BackendError::Io("store byte counter overflow".into()))?;
        if projected > self.max_total_bytes {
            return Err(BackendError::Io(format!(
                "store capacity exceeded ({projected} > {})",
                self.max_total_bytes
            )));
        }
        self.files.insert(path.to_string(), data.to_vec());
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), BackendError> {
        validate_store_path(path)?;
        if let Some(ref prefix) = self.fail_remove_prefix {
            if path.starts_with(prefix.as_str()) {
                return Err(BackendError::Io(format!("remove rejected on '{path}'")));
            }
        }
        self.files.remove(path);
        Ok(())
    }

    fn exists(&self, path: &str) -> bool {
        validate_store_path(path).is_ok() && self.files.contains_key(path)
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError> {
        validate_prefix(prefix)?;
        Ok(self
            .files
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect())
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

        match (slot_a, slot_b) {
            (Some(a), Some(b)) => {
                if b.generation > a.generation {
                    Ok(Self {
                        backing,
                        slot_size,
                        active_slot: 1,
                        generation: b.generation,
                        files: b.files,
                        fail_write_prefix: None,
                        fail_remove_prefix: None,
                    })
                } else {
                    Ok(Self {
                        backing,
                        slot_size,
                        active_slot: 0,
                        generation: a.generation,
                        files: a.files,
                        fail_write_prefix: None,
                        fail_remove_prefix: None,
                    })
                }
            }
            (Some(a), None) => Ok(Self {
                backing,
                slot_size,
                active_slot: 0,
                generation: a.generation,
                files: a.files,
                fail_write_prefix: None,
                fail_remove_prefix: None,
            }),
            (None, Some(b)) => Ok(Self {
                backing,
                slot_size,
                active_slot: 1,
                generation: b.generation,
                files: b.files,
                fail_write_prefix: None,
                fail_remove_prefix: None,
            }),
            (None, None) => {
                if blank_a && blank_b {
                    Ok(Self {
                        backing,
                        slot_size,
                        active_slot: 1,
                        generation: 0,
                        files: BTreeMap::new(),
                        fail_write_prefix: None,
                        fail_remove_prefix: None,
                    })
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
        self.files.values().map(|v| v.len() as u64).sum()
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

        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 {
            backing.read_at(offset + DURABLE_HEADER_BYTES, &mut payload)?;
        }

        let mut hash_input = Vec::with_capacity(32 + payload_len);
        hash_input.extend_from_slice(&header[0..32]);
        hash_input.extend_from_slice(&payload);
        let actual_digest = blake3(&hash_input);
        if actual_digest.0 != header[32..64] {
            return Ok(None);
        }

        let Some(files) = Self::decode_payload(&payload) else {
            return Ok(None);
        };
        Ok(Some(ParsedSlot { generation, files }))
    }

    fn encode_payload(files: &BTreeMap<String, Vec<u8>>) -> Result<Vec<u8>, BackendError> {
        let count = u32::try_from(files.len())
            .map_err(|_| BackendError::Io("too many files in durable store".into()))?;
        let mut total = 4usize;
        for (k, v) in files {
            total = total
                .checked_add(8)
                .and_then(|n| n.checked_add(k.len()))
                .and_then(|n| n.checked_add(v.len()))
                .ok_or_else(|| BackendError::Io("durable snapshot size overflow".into()))?;
        }
        let mut out = Vec::with_capacity(total);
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
        Ok(out)
    }

    fn decode_payload(payload: &[u8]) -> Option<BTreeMap<String, Vec<u8>>> {
        if payload.len() < 4 {
            return None;
        }
        let count = u32::from_le_bytes(payload[0..4].try_into().ok()?) as usize;
        let mut at = 4usize;
        let mut files = BTreeMap::new();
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
            files.insert(path.to_string(), payload[k_end..v_end].to_vec());
            at = v_end;
        }
        if at != payload.len() {
            return None;
        }
        Some(files)
    }

    fn commit_snapshot(&mut self) -> Result<(), BackendError> {
        let payload = Self::encode_payload(&self.files)?;
        let needed = DURABLE_HEADER_BYTES
            .checked_add(payload.len())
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

        let mut header = [0u8; DURABLE_HEADER_BYTES];
        header[0..8].copy_from_slice(&DURABLE_MAGIC);
        header[8..12].copy_from_slice(&DURABLE_VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&0u32.to_le_bytes());
        header[16..24].copy_from_slice(&next_gen.to_le_bytes());
        header[24..32].copy_from_slice(&(payload.len() as u64).to_le_bytes());

        let mut hash_input = Vec::with_capacity(32 + payload.len());
        hash_input.extend_from_slice(&header[0..32]);
        hash_input.extend_from_slice(&payload);
        let digest = blake3(&hash_input);
        header[32..64].copy_from_slice(&digest.0);

        let mut frame = Vec::with_capacity(needed);
        frame.extend_from_slice(&header);
        frame.extend_from_slice(&payload);

        self.backing.write_at(slot_offset, &frame)?;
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
        if let Err(err) = self.commit_snapshot() {
            self.files.insert(path.to_string(), prev);
            return Err(err);
        }
        Ok(())
    }

    fn exists(&self, path: &str) -> bool {
        validate_store_path(path).is_ok() && self.files.contains_key(path)
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError> {
        validate_prefix(prefix)?;
        Ok(self
            .files
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect())
    }
}
