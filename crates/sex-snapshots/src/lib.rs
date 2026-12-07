// SPDX-License-Identifier: GPL-3.0-only
//! Copy-on-Write (CoW) content-addressed snapshot store, GFS retention pruner,
//! and `SXBK` v1 incremental backup stream engine for SexOS `sexfs` v2 volumes.
//!
//! Design guarantees:
//! - `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external dependencies.
//! - Pure integer arithmetic (`+soft-float` safe).
//! - Pure-Rust FIPS 180-4 SHA-256 content addressing over `sexfs` v2 extent blocks.
//! - Exact reference counting (`refcount`) across the active volume and all snapshots:
//!   unchanged blocks consume zero extra storage, and blocks are garbage-collected
//!   only when their `refcount` reaches `0`.
//! - Atomic rollback to any prior snapshot without corrupting other snapshots or
//!   requiring a Reboot.
//! - GFS (Grandfather-Father-Son) retention pruning across `Hourly`, `Daily`,
//!   `Weekly`, and `Monthly` tiers with pinned-snapshot protection.
//! - `SXBK` v1 incremental backup wire format sealed with FIPS 180-4 SHA-256,
//!   transmitting only new/changed block payloads and refusing tampered or
//!   truncated streams before mutating store state.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Default `sexfs` v2 data block size in bytes (4 KiB).
pub const SEXFS_V2_BLOCK_SIZE: usize = 4096;

/// Maximum side-by-side blocks in a single `sexfs` v2 extent (`sexfs::EXT_MAX`).
pub const SEXFS_V2_EXTENT_MAX_BLOCKS: usize = 32;

/// `SXBK` v1 incremental backup stream magic bytes.
pub const SXBK_MAGIC: [u8; 4] = *b"SXBK";

/// `SXBK` wire format version 1.
pub const SXBK_VERSION: u16 = 1;

/// Flag indicating a full snapshot stream (no base snapshot required).
const SXBK_FLAG_FULL: u16 = 0x0001;

/// Maximum UTF-8 byte length of a snapshot label in `SXBK` v1.
pub const MAX_LABEL_LEN: usize = 1024;

/// 256-bit FIPS 180-4 SHA-256 content digest.
pub type ContentHash = [u8; 32];

/// Unique monotonic snapshot identifier within a store.
pub type SnapshotId = u64;

/// Logical block index within a grafted `sexfs` v2 volume.
pub type BlockIndex = u64;

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256
// ============================================================================

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher (pure integer math, `#![no_std]`).
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    /// Create a new SHA-256 hasher initialized to FIPS 180-4 IVs.
    pub const fn new() -> Self {
        Self {
            state: SHA256_H0,
            buffer: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    /// Feed bytes into the SHA-256 state.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buffer[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buf_len = 0;
            }
        }

        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// Finalize the hash and return the 32-byte digest.
    pub fn finalize(mut self) -> ContentHash {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            for b in &mut self.buffer[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buffer;
            self.compress(&block);
            self.buffer = [0u8; 64];
            self.buf_len = 0;
        } else {
            for b in &mut self.buffer[self.buf_len..56] {
                *b = 0;
            }
        }

        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute the FIPS 180-4 SHA-256 digest of a byte slice.
pub fn sha256(data: &[u8]) -> ContentHash {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Compute a canonical SHA-256 root hash over a sorted `(BlockIndex, ContentHash)` map.
pub fn compute_manifest_hash(block_map: &BTreeMap<BlockIndex, ContentHash>) -> ContentHash {
    let mut h = Sha256::new();
    h.update(b"SXMF1");
    h.update(&(block_map.len() as u64).to_be_bytes());
    for (idx, block_hash) in block_map {
        h.update(&idx.to_be_bytes());
        h.update(block_hash);
    }
    h.finalize()
}

// ============================================================================
// Core Types & Error Definitions
// ============================================================================

/// Retention tier for GFS (Grandfather-Father-Son) snapshot scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum SnapshotTier {
    Hourly = 0,
    Daily = 1,
    Weekly = 2,
    Monthly = 3,
}

impl SnapshotTier {
    fn from_u8(v: u8) -> Result<Self, SnapshotError> {
        match v {
            0 => Ok(Self::Hourly),
            1 => Ok(Self::Daily),
            2 => Ok(Self::Weekly),
            3 => Ok(Self::Monthly),
            other => Err(SnapshotError::InvalidTier(other)),
        }
    }
}

/// GFS retention policy controlling how many newest snapshots to retain per tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetentionPolicy {
    pub keep_hourly: usize,
    pub keep_daily: usize,
    pub keep_weekly: usize,
    pub keep_monthly: usize,
}

impl RetentionPolicy {
    /// Return the configured retention count for a given tier.
    pub const fn limit_for(&self, tier: SnapshotTier) -> usize {
        match tier {
            SnapshotTier::Hourly => self.keep_hourly,
            SnapshotTier::Daily => self.keep_daily,
            SnapshotTier::Weekly => self.keep_weekly,
            SnapshotTier::Monthly => self.keep_monthly,
        }
    }
}

/// Summary returned by pruning operations (`prune_by_policy` and `prune_snapshot`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PruneReport {
    /// Snapshot IDs removed by the prune pass.
    pub pruned_snapshots: Vec<SnapshotId>,
    /// Expired snapshot IDs preserved because they were pinned.
    pub skipped_pinned: Vec<SnapshotId>,
    /// Number of unique content-addressed blocks garbage-collected (`refcount == 0`).
    pub freed_blocks: usize,
    /// Total physical bytes reclaimed by garbage collection.
    pub freed_bytes: u64,
}

/// Metadata and block-map manifest of an immutable CoW snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    pub id: SnapshotId,
    pub label: String,
    pub timestamp_unix: u64,
    pub tier: SnapshotTier,
    pub pinned: bool,
    pub root_hash: ContentHash,
    pub block_map: BTreeMap<BlockIndex, ContentHash>,
}

/// Decoded summary of an `SXBK` v1 backup stream without mutating a store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SxbkStreamSummary {
    pub version: u16,
    pub is_full: bool,
    pub base_snap_id: Option<SnapshotId>,
    pub target_snap_id: SnapshotId,
    pub target_timestamp_unix: u64,
    pub target_tier: SnapshotTier,
    pub target_label: String,
    pub new_block_count: u32,
    pub new_payload_bytes: u64,
    pub updated_entry_count: u32,
    pub removed_entry_count: u32,
    pub total_wire_bytes: usize,
}

/// Errors produced by snapshot, rollback, pruning, and `SXBK` v1 stream operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    SnapshotNotFound(SnapshotId),
    SnapshotPinned(SnapshotId),
    ExtentTooLarge(usize),
    LabelTooLong(usize),
    InvalidMagic,
    UnsupportedVersion(u16),
    TruncatedStream,
    TrailingBytes(usize),
    IntegrityCheckFailed,
    InvalidTier(u8),
    InvalidUtf8,
    BlockHashMismatch(ContentHash),
    MissingBlock(ContentHash),
    BaseSnapshotMismatch {
        expected: ContentHash,
        actual: ContentHash,
    },
    ManifestHashMismatch {
        expected: ContentHash,
        actual: ContentHash,
    },
    RefcountInvariantViolation {
        hash: ContentHash,
        stored: u64,
        expected: u64,
    },
}

#[derive(Debug, Clone)]
struct StoredBlock {
    data: Vec<u8>,
    refcount: u64,
}

// ============================================================================
// Content-Addressed CoW Snapshot Store
// ============================================================================

/// Content-addressed Copy-on-Write snapshot store for `sexfs` v2 extent blocks.
///
/// All unique block payloads are stored once in `blocks` keyed by their
/// FIPS 180-4 SHA-256 digest and reference-counted across both the active
/// volume (`active_blocks`) and every live snapshot (`snapshots`).
#[derive(Debug, Clone)]
pub struct CowSnapshotStore {
    blocks: BTreeMap<ContentHash, StoredBlock>,
    active_blocks: BTreeMap<BlockIndex, ContentHash>,
    snapshots: BTreeMap<SnapshotId, Snapshot>,
    next_snapshot_id: SnapshotId,
    active_parent_snapshot: Option<SnapshotId>,
}

impl CowSnapshotStore {
    /// Create an empty CoW snapshot store for a freshly grafted `sexfs` v2 volume.
    pub fn new() -> Self {
        Self {
            blocks: BTreeMap::new(),
            active_blocks: BTreeMap::new(),
            snapshots: BTreeMap::new(),
            next_snapshot_id: 1,
            active_parent_snapshot: None,
        }
    }

    /// Write a single block into the active volume using CoW content addressing.
    ///
    /// If the block content already exists anywhere in the store, its physical
    /// payload is deduplicated and only its `refcount` is incremented. If the
    /// logical index previously pointed to a different block whose `refcount`
    /// drops to `0`, that unreferenced block is immediately reclaimed.
    pub fn write_block(&mut self, idx: BlockIndex, data: &[u8]) -> ContentHash {
        let new_hash = sha256(data);

        if let Some(&old_hash) = self.active_blocks.get(&idx) {
            if old_hash == new_hash {
                return new_hash;
            }
            self.insert_or_retain_block(new_hash, data);
            self.active_blocks.insert(idx, new_hash);
            let _ = self.release_block(&old_hash);
        } else {
            self.insert_or_retain_block(new_hash, data);
            self.active_blocks.insert(idx, new_hash);
        }

        new_hash
    }

    /// Write a contiguous `sexfs` v2 extent (up to [`SEXFS_V2_EXTENT_MAX_BLOCKS`] blocks).
    pub fn write_extent(
        &mut self,
        start_block: BlockIndex,
        blocks: &[&[u8]],
    ) -> Result<Vec<ContentHash>, SnapshotError> {
        if blocks.len() > SEXFS_V2_EXTENT_MAX_BLOCKS {
            return Err(SnapshotError::ExtentTooLarge(blocks.len()));
        }
        let mut hashes = Vec::with_capacity(blocks.len());
        for (offset, payload) in blocks.iter().enumerate() {
            let idx = start_block.saturating_add(offset as u64);
            hashes.push(self.write_block(idx, payload));
        }
        Ok(hashes)
    }

    /// Remove (unmap) a logical block from the active volume, garbage-collecting
    /// the underlying physical block if no snapshot still references it.
    pub fn remove_block(&mut self, idx: BlockIndex) -> bool {
        if let Some(old_hash) = self.active_blocks.remove(&idx) {
            let _ = self.release_block(&old_hash);
            true
        } else {
            false
        }
    }

    /// Read a block's bytes from the active volume.
    pub fn read_block(&self, idx: BlockIndex) -> Option<&[u8]> {
        let hash = self.active_blocks.get(&idx)?;
        self.blocks.get(hash).map(|b| b.data.as_slice())
    }

    /// Read a block's bytes from a specific snapshot.
    pub fn read_snapshot_block(
        &self,
        snap_id: SnapshotId,
        idx: BlockIndex,
    ) -> Result<Option<&[u8]>, SnapshotError> {
        let snap = self
            .snapshots
            .get(&snap_id)
            .ok_or(SnapshotError::SnapshotNotFound(snap_id))?;
        let Some(hash) = snap.block_map.get(&idx) else {
            return Ok(None);
        };
        Ok(self.blocks.get(hash).map(|b| b.data.as_slice()))
    }

    /// Return the number of mapped logical blocks in the active volume.
    pub fn active_block_count(&self) -> usize {
        self.active_blocks.len()
    }

    /// Compute the canonical SHA-256 manifest hash of the active volume.
    pub fn active_root_hash(&self) -> ContentHash {
        compute_manifest_hash(&self.active_blocks)
    }

    /// Return the most recent snapshot ID that the active volume was created from or rolled back to.
    pub fn active_parent_snapshot(&self) -> Option<SnapshotId> {
        self.active_parent_snapshot
    }

    /// Create a Copy-on-Write snapshot of the current active volume state.
    ///
    /// Zero block payload bytes are copied; every block referenced by the active
    /// volume has its `refcount` pinned (incremented by 1).
    pub fn create_snapshot(
        &mut self,
        label: &str,
        timestamp_unix: u64,
        tier: SnapshotTier,
    ) -> SnapshotId {
        let id = self.next_snapshot_id;
        self.next_snapshot_id = self.next_snapshot_id.saturating_add(1);

        let block_map = self.active_blocks.clone();
        for hash in block_map.values() {
            if let Some(stored) = self.blocks.get_mut(hash) {
                stored.refcount = stored.refcount.saturating_add(1);
            }
        }
        let root_hash = compute_manifest_hash(&block_map);

        let snapshot = Snapshot {
            id,
            label: String::from(label),
            timestamp_unix,
            tier,
            pinned: false,
            root_hash,
            block_map,
        };

        self.snapshots.insert(id, snapshot);
        self.active_parent_snapshot = Some(id);
        id
    }

    /// Pin a snapshot so it cannot be pruned manually or by GFS retention policies.
    pub fn pin_snapshot(&mut self, snap_id: SnapshotId) -> Result<(), SnapshotError> {
        let snap = self
            .snapshots
            .get_mut(&snap_id)
            .ok_or(SnapshotError::SnapshotNotFound(snap_id))?;
        snap.pinned = true;
        Ok(())
    }

    /// Unpin a previously pinned snapshot, allowing it to be pruned.
    pub fn unpin_snapshot(&mut self, snap_id: SnapshotId) -> Result<(), SnapshotError> {
        let snap = self
            .snapshots
            .get_mut(&snap_id)
            .ok_or(SnapshotError::SnapshotNotFound(snap_id))?;
        snap.pinned = false;
        Ok(())
    }

    /// Atomically roll back the active volume to the exact state of `snap_id`.
    ///
    /// Target block refcounts are pinned before old active block refcounts are
    /// released, ensuring shared blocks never transiently hit zero and no other
    /// snapshot is corrupted.
    pub fn rollback_to_snapshot(&mut self, snap_id: SnapshotId) -> Result<(), SnapshotError> {
        let target_map = self
            .snapshots
            .get(&snap_id)
            .ok_or(SnapshotError::SnapshotNotFound(snap_id))?
            .block_map
            .clone();

        // Pin target blocks first so shared blocks are never prematurely reclaimed.
        for hash in target_map.values() {
            if let Some(stored) = self.blocks.get_mut(hash) {
                stored.refcount = stored.refcount.saturating_add(1);
            }
        }

        // Hotswap the active volume block map atomically.
        let old_active = core::mem::replace(&mut self.active_blocks, target_map);

        // Release old active volume references and GC any blocks that hit refcount 0.
        for hash in old_active.values() {
            let _ = self.release_block(hash);
        }

        self.active_parent_snapshot = Some(snap_id);
        Ok(())
    }

    /// Prune a single unpinned snapshot and garbage-collect any blocks whose
    /// `refcount` reaches `0`.
    pub fn prune_snapshot(&mut self, snap_id: SnapshotId) -> Result<PruneReport, SnapshotError> {
        let Some(snap) = self.snapshots.get(&snap_id) else {
            return Err(SnapshotError::SnapshotNotFound(snap_id));
        };
        if snap.pinned {
            return Err(SnapshotError::SnapshotPinned(snap_id));
        }

        let removed = self
            .snapshots
            .remove(&snap_id)
            .ok_or(SnapshotError::SnapshotNotFound(snap_id))?;

        let mut freed_blocks = 0usize;
        let mut freed_bytes = 0u64;
        for hash in removed.block_map.values() {
            if let Some(bytes) = self.release_block(hash) {
                freed_blocks += 1;
                freed_bytes = freed_bytes.saturating_add(bytes);
            }
        }

        if self.active_parent_snapshot == Some(snap_id) {
            self.active_parent_snapshot = None;
        }

        Ok(PruneReport {
            pruned_snapshots: vec![snap_id],
            skipped_pinned: Vec::new(),
            freed_blocks,
            freed_bytes,
        })
    }

    /// Apply a GFS retention policy across all four tiers (`Hourly`, `Daily`,
    /// `Weekly`, `Monthly`).
    ///
    /// Within each tier, snapshots are ranked newest-first by `(timestamp_unix, id)`.
    /// The newest `keep_<tier>` snapshots are retained. Older snapshots are pruned
    /// unless pinned, and any physical block whose `refcount` reaches `0` is
    /// garbage-collected immediately.
    pub fn prune_by_policy(&mut self, policy: &RetentionPolicy) -> PruneReport {
        let mut to_prune = Vec::new();
        let mut skipped_pinned = Vec::new();

        for tier in [
            SnapshotTier::Hourly,
            SnapshotTier::Daily,
            SnapshotTier::Weekly,
            SnapshotTier::Monthly,
        ] {
            let keep = policy.limit_for(tier);
            let mut tier_snaps: Vec<(u64, SnapshotId, bool)> = self
                .snapshots
                .values()
                .filter(|s| s.tier == tier)
                .map(|s| (s.timestamp_unix, s.id, s.pinned))
                .collect();

            // Sort newest-first: descending timestamp_unix, then descending SnapshotId.
            tier_snaps.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

            for &(_, snap_id, pinned) in tier_snaps.iter().skip(keep) {
                if pinned {
                    skipped_pinned.push(snap_id);
                } else {
                    to_prune.push(snap_id);
                }
            }
        }

        let mut freed_blocks = 0usize;
        let mut freed_bytes = 0u64;
        let mut pruned_snapshots = Vec::with_capacity(to_prune.len());

        for snap_id in to_prune {
            if let Some(removed) = self.snapshots.remove(&snap_id) {
                pruned_snapshots.push(snap_id);
                for hash in removed.block_map.values() {
                    if let Some(bytes) = self.release_block(hash) {
                        freed_blocks += 1;
                        freed_bytes = freed_bytes.saturating_add(bytes);
                    }
                }
                if self.active_parent_snapshot == Some(snap_id) {
                    self.active_parent_snapshot = None;
                }
            }
        }

        PruneReport {
            pruned_snapshots,
            skipped_pinned,
            freed_blocks,
            freed_bytes,
        }
    }

    // ========================================================================
    // SXBK v1 Incremental Backup Stream Engine
    // ========================================================================

    /// Export a full `SXBK` v1 snapshot stream (no base snapshot required on import).
    pub fn export_full(&self, target_snap_id: SnapshotId) -> Result<Vec<u8>, SnapshotError> {
        self.export_incremental(None, target_snap_id)
    }

    /// Export an `SXBK` v1 incremental backup stream from `base_snap_id` to `target_snap_id`.
    ///
    /// When `base_snap_id` is `Some(base_id)`, ONLY block payloads whose content
    /// hash did not exist in `base_id` are emitted, along with the minimal set of
    /// updated and removed logical block-map entries. The entire stream is sealed
    /// with a trailing FIPS 180-4 SHA-256 digest.
    pub fn export_incremental(
        &self,
        base_snap_id: Option<SnapshotId>,
        target_snap_id: SnapshotId,
    ) -> Result<Vec<u8>, SnapshotError> {
        let target = self
            .snapshots
            .get(&target_snap_id)
            .ok_or(SnapshotError::SnapshotNotFound(target_snap_id))?;

        let label_bytes = target.label.as_bytes();
        if label_bytes.len() > MAX_LABEL_LEN {
            return Err(SnapshotError::LabelTooLong(label_bytes.len()));
        }

        let base = match base_snap_id {
            Some(bid) => Some(
                self.snapshots
                    .get(&bid)
                    .ok_or(SnapshotError::SnapshotNotFound(bid))?,
            ),
            None => None,
        };

        // Collect all content hashes already present in the base snapshot.
        let mut base_hashes = BTreeSet::new();
        if let Some(b) = base {
            for hash in b.block_map.values() {
                base_hashes.insert(*hash);
            }
        }

        let mut new_hashes = BTreeSet::new();
        let mut updated_entries: Vec<(BlockIndex, ContentHash)> = Vec::new();
        let mut removed_entries: Vec<BlockIndex> = Vec::new();

        for (&idx, &target_hash) in &target.block_map {
            let unchanged = base
                .and_then(|b| b.block_map.get(&idx))
                .map(|&h| h == target_hash)
                .unwrap_or(false);
            if !unchanged {
                updated_entries.push((idx, target_hash));
                if !base_hashes.contains(&target_hash) {
                    new_hashes.insert(target_hash);
                }
            }
        }

        if let Some(b) = base {
            for &idx in b.block_map.keys() {
                if !target.block_map.contains_key(&idx) {
                    removed_entries.push(idx);
                }
            }
        }

        let mut wire = Vec::new();

        // Header
        wire.extend_from_slice(&SXBK_MAGIC);
        wire.extend_from_slice(&SXBK_VERSION.to_be_bytes());
        let flags: u16 = if base.is_none() { SXBK_FLAG_FULL } else { 0 };
        wire.extend_from_slice(&flags.to_be_bytes());

        if let Some(b) = base {
            wire.push(1u8);
            wire.extend_from_slice(&b.id.to_be_bytes());
            wire.extend_from_slice(&b.root_hash);
        } else {
            wire.push(0u8);
            wire.extend_from_slice(&0u64.to_be_bytes());
            wire.extend_from_slice(&[0u8; 32]);
        }

        wire.extend_from_slice(&target.id.to_be_bytes());
        wire.extend_from_slice(&target.timestamp_unix.to_be_bytes());
        wire.push(target.tier as u8);
        wire.extend_from_slice(&(label_bytes.len() as u16).to_be_bytes());
        wire.extend_from_slice(label_bytes);
        wire.extend_from_slice(&target.root_hash);

        // Section 1: New unique block payloads
        wire.extend_from_slice(&(new_hashes.len() as u32).to_be_bytes());
        for hash in &new_hashes {
            let stored = self
                .blocks
                .get(hash)
                .ok_or(SnapshotError::MissingBlock(*hash))?;
            wire.extend_from_slice(hash);
            wire.extend_from_slice(&(stored.data.len() as u32).to_be_bytes());
            wire.extend_from_slice(&stored.data);
        }

        // Section 2: Updated block-map entries
        wire.extend_from_slice(&(updated_entries.len() as u32).to_be_bytes());
        for (idx, hash) in &updated_entries {
            wire.extend_from_slice(&idx.to_be_bytes());
            wire.extend_from_slice(hash);
        }

        // Section 3: Removed block-map entries
        wire.extend_from_slice(&(removed_entries.len() as u32).to_be_bytes());
        for idx in &removed_entries {
            wire.extend_from_slice(&idx.to_be_bytes());
        }

        // Integrity trailer: FIPS 180-4 SHA-256 over the entire stream body
        let seal = sha256(&wire);
        wire.extend_from_slice(&seal);

        Ok(wire)
    }

    /// Inspect and verify an `SXBK` v1 stream without modifying any store state.
    pub fn inspect_stream(wire: &[u8]) -> Result<SxbkStreamSummary, SnapshotError> {
        let parsed = parse_sxbk_v1(wire)?;
        let mut new_payload_bytes = 0u64;
        for (_, data) in &parsed.new_blocks {
            new_payload_bytes = new_payload_bytes.saturating_add(data.len() as u64);
        }
        Ok(SxbkStreamSummary {
            version: parsed.version,
            is_full: parsed.base_snap_id.is_none(),
            base_snap_id: parsed.base_snap_id,
            target_snap_id: parsed.target_snap_id,
            target_timestamp_unix: parsed.target_timestamp_unix,
            target_tier: parsed.target_tier,
            target_label: parsed.target_label,
            new_block_count: parsed.new_blocks.len() as u32,
            new_payload_bytes,
            updated_entry_count: parsed.updated_entries.len() as u32,
            removed_entry_count: parsed.removed_entries.len() as u32,
            total_wire_bytes: wire.len(),
        })
    }

    /// Verify and import an `SXBK` v1 full or incremental backup stream.
    ///
    /// Performs full validation before mutating the store:
    /// 1. Checks magic, version, bounds, and trailing-byte hygiene.
    /// 2. Verifies the outer FIPS 180-4 SHA-256 stream seal.
    /// 3. Verifies every transmitted block payload matches its declared SHA-256 hash.
    /// 4. Verifies the base snapshot exists and matches `base_root_hash` (for incrementals).
    /// 5. Reconstructs the target block map and verifies `target_root_hash`.
    ///
    /// Only if all checks succeed are new blocks grafted into the pool and the
    /// reconstructed snapshot registered with exact refcounts.
    pub fn import_incremental(&mut self, wire: &[u8]) -> Result<SnapshotId, SnapshotError> {
        let parsed = parse_sxbk_v1(wire)?;

        // Verify base snapshot if incremental
        let mut reconstructed_map = if let Some(base_id) = parsed.base_snap_id {
            let base = self
                .snapshots
                .get(&base_id)
                .ok_or(SnapshotError::SnapshotNotFound(base_id))?;
            if base.root_hash != parsed.base_root_hash {
                return Err(SnapshotError::BaseSnapshotMismatch {
                    expected: parsed.base_root_hash,
                    actual: base.root_hash,
                });
            }
            base.block_map.clone()
        } else {
            BTreeMap::new()
        };

        // Verify every transmitted block payload against its declared SHA-256 hash
        let mut staged_blocks: BTreeMap<ContentHash, &[u8]> = BTreeMap::new();
        for (declared_hash, payload) in &parsed.new_blocks {
            let actual_hash = sha256(payload);
            if actual_hash != *declared_hash {
                return Err(SnapshotError::BlockHashMismatch(*declared_hash));
            }
            staged_blocks.insert(*declared_hash, *payload);
        }

        // Apply removals
        for idx in &parsed.removed_entries {
            reconstructed_map.remove(idx);
        }

        // Apply updates and ensure every referenced block exists in either staged or local pool
        for (idx, hash) in &parsed.updated_entries {
            if !staged_blocks.contains_key(hash) && !self.blocks.contains_key(hash) {
                return Err(SnapshotError::MissingBlock(*hash));
            }
            reconstructed_map.insert(*idx, *hash);
        }

        // Verify reconstructed manifest root hash matches sealed target root hash
        let actual_root = compute_manifest_hash(&reconstructed_map);
        if actual_root != parsed.target_root_hash {
            return Err(SnapshotError::ManifestHashMismatch {
                expected: parsed.target_root_hash,
                actual: actual_root,
            });
        }

        // All validation passed — commit atomically into the block pool and snapshot table.
        for hash in reconstructed_map.values() {
            if let Some(stored) = self.blocks.get_mut(hash) {
                stored.refcount = stored.refcount.saturating_add(1);
            } else {
                let payload = staged_blocks
                    .get(hash)
                    .ok_or(SnapshotError::MissingBlock(*hash))?;
                self.blocks.insert(
                    *hash,
                    StoredBlock {
                        data: payload.to_vec(),
                        refcount: 1,
                    },
                );
            }
        }

        // Preserve target_snap_id if unused so chained incrementals resolve seamlessly.
        let assigned_id = if !self.snapshots.contains_key(&parsed.target_snap_id)
            && parsed.target_snap_id > 0
        {
            if parsed.target_snap_id >= self.next_snapshot_id {
                self.next_snapshot_id = parsed.target_snap_id.saturating_add(1);
            }
            parsed.target_snap_id
        } else {
            let id = self.next_snapshot_id;
            self.next_snapshot_id = self.next_snapshot_id.saturating_add(1);
            id
        };

        let snapshot = Snapshot {
            id: assigned_id,
            label: parsed.target_label,
            timestamp_unix: parsed.target_timestamp_unix,
            tier: parsed.target_tier,
            pinned: false,
            root_hash: actual_root,
            block_map: reconstructed_map,
        };

        self.snapshots.insert(assigned_id, snapshot);
        Ok(assigned_id)
    }

    // ========================================================================
    // Accounting, Inspection & Refcount Audit
    // ========================================================================

    /// Number of unique physical blocks currently stored in the content-addressed pool.
    pub fn unique_block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Total physical payload bytes stored across all unique blocks.
    pub fn physical_bytes(&self) -> u64 {
        self.blocks
            .values()
            .fold(0u64, |acc, b| acc.saturating_add(b.data.len() as u64))
    }

    /// Total logical payload bytes referenced across the active volume and all snapshots.
    pub fn logical_bytes(&self) -> u64 {
        self.blocks.values().fold(0u64, |acc, b| {
            acc.saturating_add((b.data.len() as u64).saturating_mul(b.refcount))
        })
    }

    /// Total logical bytes currently mapped in the active volume.
    pub fn active_logical_bytes(&self) -> u64 {
        self.active_blocks.values().fold(0u64, |acc, hash| {
            let len = self
                .blocks
                .get(hash)
                .map(|b| b.data.len() as u64)
                .unwrap_or(0);
            acc.saturating_add(len)
        })
    }

    /// Physical bytes saved by CoW and content-addressed deduplication.
    pub fn dedup_saved_bytes(&self) -> u64 {
        self.logical_bytes().saturating_sub(self.physical_bytes())
    }

    /// Current reference count for a content hash (`0` if not stored).
    pub fn block_refcount(&self, hash: &ContentHash) -> u64 {
        self.blocks.get(hash).map(|b| b.refcount).unwrap_or(0)
    }

    /// Number of live snapshots in the store.
    pub fn snapshot_count(&self) -> usize {
        self.snapshots.len()
    }

    /// Look up a snapshot by ID.
    pub fn get_snapshot(&self, snap_id: SnapshotId) -> Option<&Snapshot> {
        self.snapshots.get(&snap_id)
    }

    /// List all live snapshots ordered by `SnapshotId`.
    pub fn list_snapshots(&self) -> Vec<&Snapshot> {
        self.snapshots.values().collect()
    }

    /// Audit all block reference counts across the active volume and every snapshot.
    ///
    /// Proves zero leaked blocks (`refcount > 0` for all stored blocks), zero
    /// dangling references, and exact refcount equality.
    pub fn verify_refcounts(&self) -> Result<(), SnapshotError> {
        let mut expected: BTreeMap<ContentHash, u64> = BTreeMap::new();

        for hash in self.active_blocks.values() {
            if !self.blocks.contains_key(hash) {
                return Err(SnapshotError::MissingBlock(*hash));
            }
            *expected.entry(*hash).or_insert(0) += 1;
        }

        for snap in self.snapshots.values() {
            for hash in snap.block_map.values() {
                if !self.blocks.contains_key(hash) {
                    return Err(SnapshotError::MissingBlock(*hash));
                }
                *expected.entry(*hash).or_insert(0) += 1;
            }
        }

        for (hash, stored) in &self.blocks {
            let exp = expected.get(hash).copied().unwrap_or(0);
            if stored.refcount == 0 || stored.refcount != exp {
                return Err(SnapshotError::RefcountInvariantViolation {
                    hash: *hash,
                    stored: stored.refcount,
                    expected: exp,
                });
            }
        }

        Ok(())
    }

    // Internal helpers

    fn insert_or_retain_block(&mut self, hash: ContentHash, data: &[u8]) {
        if let Some(stored) = self.blocks.get_mut(&hash) {
            stored.refcount = stored.refcount.saturating_add(1);
        } else {
            self.blocks.insert(
                hash,
                StoredBlock {
                    data: data.to_vec(),
                    refcount: 1,
                },
            );
        }
    }

    /// Decrement `refcount` for `hash`; if it reaches `0`, remove the block and
    /// return its freed byte length.
    fn release_block(&mut self, hash: &ContentHash) -> Option<u64> {
        let should_remove = if let Some(stored) = self.blocks.get_mut(hash) {
            stored.refcount = stored.refcount.saturating_sub(1);
            stored.refcount == 0
        } else {
            false
        };

        if should_remove {
            self.blocks.remove(hash).map(|b| b.data.len() as u64)
        } else {
            None
        }
    }
}

impl Default for CowSnapshotStore {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// SXBK v1 Binary Decoder
// ============================================================================

struct ParsedSxbk<'a> {
    version: u16,
    base_snap_id: Option<SnapshotId>,
    base_root_hash: ContentHash,
    target_snap_id: SnapshotId,
    target_timestamp_unix: u64,
    target_tier: SnapshotTier,
    target_label: String,
    target_root_hash: ContentHash,
    new_blocks: Vec<(ContentHash, &'a [u8])>,
    updated_entries: Vec<(BlockIndex, ContentHash)>,
    removed_entries: Vec<BlockIndex>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], SnapshotError> {
        if self.remaining() < n {
            return Err(SnapshotError::TruncatedStream);
        }
        let slice = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, SnapshotError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, SnapshotError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, SnapshotError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, SnapshotError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_hash(&mut self) -> Result<ContentHash, SnapshotError> {
        let b = self.read_bytes(32)?;
        let mut h = [0u8; 32];
        h.copy_from_slice(b);
        Ok(h)
    }
}

fn parse_sxbk_v1(wire: &[u8]) -> Result<ParsedSxbk<'_>, SnapshotError> {
    // Minimum valid frame: 4 (magic) + 2 (version) + 2 (flags) + 1 (has_base)
    // + 8 (base_id) + 32 (base_root) + 8 (target_id) + 8 (ts) + 1 (tier)
    // + 2 (label_len) + 32 (target_root) + 4*3 (counts) + 32 (sha256 trailer) = 144 bytes.
    if wire.len() < 4 + 2 + 32 {
        return Err(SnapshotError::TruncatedStream);
    }

    if wire[0..4] != SXBK_MAGIC {
        return Err(SnapshotError::InvalidMagic);
    }

    let version = u16::from_be_bytes([wire[4], wire[5]]);
    if version != SXBK_VERSION {
        return Err(SnapshotError::UnsupportedVersion(version));
    }

    // Verify outer SHA-256 seal before parsing body
    let body_len = wire.len() - 32;
    let body = &wire[..body_len];
    let expected_seal = &wire[body_len..];
    let actual_seal = sha256(body);
    if actual_seal.as_slice() != expected_seal {
        return Err(SnapshotError::IntegrityCheckFailed);
    }

    let mut cur = Cursor::new(body);
    let _magic = cur.read_bytes(4)?;
    let _ver = cur.read_u16()?;
    let flags = cur.read_u16()?;

    let has_base = cur.read_u8()?;
    let base_id_raw = cur.read_u64()?;
    let base_root_hash = cur.read_hash()?;

    let is_full_flag = (flags & SXBK_FLAG_FULL) != 0;
    let base_snap_id = match has_base {
        0 => {
            if !is_full_flag {
                return Err(SnapshotError::IntegrityCheckFailed);
            }
            None
        }
        1 => {
            if is_full_flag {
                return Err(SnapshotError::IntegrityCheckFailed);
            }
            Some(base_id_raw)
        }
        _ => return Err(SnapshotError::IntegrityCheckFailed),
    };

    let target_snap_id = cur.read_u64()?;
    let target_timestamp_unix = cur.read_u64()?;
    let target_tier = SnapshotTier::from_u8(cur.read_u8()?)?;

    let label_len = cur.read_u16()? as usize;
    if label_len > MAX_LABEL_LEN {
        return Err(SnapshotError::LabelTooLong(label_len));
    }
    let label_bytes = cur.read_bytes(label_len)?;
    let target_label = core::str::from_utf8(label_bytes)
        .map(String::from)
        .map_err(|_| SnapshotError::InvalidUtf8)?;

    let target_root_hash = cur.read_hash()?;

    let new_block_count = cur.read_u32()? as usize;
    let mut new_blocks = Vec::with_capacity(new_block_count.min(1024));
    for _ in 0..new_block_count {
        let hash = cur.read_hash()?;
        let data_len = cur.read_u32()? as usize;
        let payload = cur.read_bytes(data_len)?;
        new_blocks.push((hash, payload));
    }

    let updated_entry_count = cur.read_u32()? as usize;
    let mut updated_entries = Vec::with_capacity(updated_entry_count.min(1024));
    for _ in 0..updated_entry_count {
        let idx = cur.read_u64()?;
        let hash = cur.read_hash()?;
        updated_entries.push((idx, hash));
    }

    let removed_entry_count = cur.read_u32()? as usize;
    let mut removed_entries = Vec::with_capacity(removed_entry_count.min(1024));
    for _ in 0..removed_entry_count {
        let idx = cur.read_u64()?;
        removed_entries.push(idx);
    }

    if cur.remaining() != 0 {
        return Err(SnapshotError::TrailingBytes(cur.remaining()));
    }

    Ok(ParsedSxbk {
        version,
        base_snap_id,
        base_root_hash,
        target_snap_id,
        target_timestamp_unix,
        target_tier,
        target_label,
        target_root_hash,
        new_blocks,
        updated_entries,
        removed_entries,
    })
}

// ============================================================================
// Unit Tests (22 tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_hash(hex: &str) -> ContentHash {
        assert_eq!(hex.len(), 64);
        let bytes = hex.as_bytes();
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = (bytes[i * 2] as char).to_digit(16).unwrap() as u8;
            let lo = (bytes[i * 2 + 1] as char).to_digit(16).unwrap() as u8;
            out[i] = (hi << 4) | lo;
        }
        out
    }

    fn make_4k_block(seed: u8) -> Vec<u8> {
        let mut buf = vec![0u8; SEXFS_V2_BLOCK_SIZE];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = seed.wrapping_add((i & 0xff) as u8).wrapping_mul(31);
        }
        buf
    }

    #[test]
    fn test_sha256_fips_180_4_vectors() {
        assert_eq!(
            sha256(b""),
            hex_to_hash("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        );
        assert_eq!(
            sha256(b"abc"),
            hex_to_hash("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        );
        assert_eq!(
            sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            hex_to_hash("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
        );
        // Streaming update matches one-shot digest
        let mut h = Sha256::new();
        h.update(b"abcdbcdecdefdefg");
        h.update(b"efghfghighijhijk");
        h.update(b"ijkljklmklmnlmnomnopnopq");
        assert_eq!(
            h.finalize(),
            hex_to_hash("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
        );
    }

    #[test]
    fn test_cow_snapshot_zero_extra_storage_for_unchanged_blocks() {
        let mut store = CowSnapshotStore::new();
        let mut hashes = Vec::new();
        for i in 0..8u8 {
            let blk = make_4k_block(i);
            hashes.push(store.write_block(i as u64, &blk));
        }

        let baseline_phys = store.physical_bytes();
        assert_eq!(baseline_phys, 8 * SEXFS_V2_BLOCK_SIZE as u64);
        assert_eq!(store.unique_block_count(), 8);

        // Take 5 snapshots without modifying any blocks
        for n in 1..=5u64 {
            store.create_snapshot("hourly", 1_700_000_000 + n * 3600, SnapshotTier::Hourly);
        }

        // Physical storage must remain strictly unchanged (zero extra storage)
        assert_eq!(store.physical_bytes(), baseline_phys);
        assert_eq!(store.unique_block_count(), 8);
        // Logical storage = active + 5 snapshots = 6x
        assert_eq!(store.logical_bytes(), baseline_phys * 6);
        assert_eq!(store.dedup_saved_bytes(), baseline_phys * 5);

        for h in &hashes {
            assert_eq!(store.block_refcount(h), 6);
        }
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_content_dedup_within_active_volume_and_across_snapshots() {
        let mut store = CowSnapshotStore::new();
        let identical = make_4k_block(42);
        let h0 = store.write_block(0, &identical);
        let h1 = store.write_block(1, &identical);
        let h2 = store.write_block(2, &identical);

        assert_eq!(h0, h1);
        assert_eq!(h1, h2);
        assert_eq!(store.unique_block_count(), 1);
        assert_eq!(store.physical_bytes(), SEXFS_V2_BLOCK_SIZE as u64);
        assert_eq!(store.block_refcount(&h0), 3);

        store.create_snapshot("dedup-snap", 1_700_000_100, SnapshotTier::Daily);
        assert_eq!(store.unique_block_count(), 1);
        assert_eq!(store.block_refcount(&h0), 6);
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_cow_write_isolation_after_snapshot() {
        let mut store = CowSnapshotStore::new();
        let b0 = make_4k_block(1);
        let b1 = make_4k_block(2);
        let h0 = store.write_block(0, &b0);
        let h1 = store.write_block(1, &b1);

        let snap1 = store.create_snapshot("s1", 1000, SnapshotTier::Hourly);

        // Overwrite block 0 on active volume
        let b0_new = make_4k_block(99);
        let h0_new = store.write_block(0, &b0_new);
        assert_ne!(h0, h0_new);

        // Active volume sees b0_new; snap1 still sees original b0
        assert_eq!(store.read_block(0), Some(b0_new.as_slice()));
        assert_eq!(store.read_snapshot_block(snap1, 0), Ok(Some(b0.as_slice())));
        assert_eq!(store.read_snapshot_block(snap1, 1), Ok(Some(b1.as_slice())));

        assert_eq!(store.unique_block_count(), 3);
        assert_eq!(store.block_refcount(&h0), 1);
        assert_eq!(store.block_refcount(&h0_new), 1);
        assert_eq!(store.block_refcount(&h1), 2);
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_sexfs_v2_extent_write_and_limit() {
        let mut store = CowSnapshotStore::new();
        let blocks: Vec<Vec<u8>> = (0..SEXFS_V2_EXTENT_MAX_BLOCKS)
            .map(|i| make_4k_block(i as u8))
            .collect();
        let refs: Vec<&[u8]> = blocks.iter().map(|b| b.as_slice()).collect();

        let hashes = store.write_extent(100, &refs).unwrap();
        assert_eq!(hashes.len(), SEXFS_V2_EXTENT_MAX_BLOCKS);
        assert_eq!(store.active_block_count(), SEXFS_V2_EXTENT_MAX_BLOCKS);
        assert_eq!(store.read_block(100), Some(blocks[0].as_slice()));
        assert_eq!(
            store.read_block(100 + (SEXFS_V2_EXTENT_MAX_BLOCKS as u64 - 1)),
            Some(blocks[SEXFS_V2_EXTENT_MAX_BLOCKS - 1].as_slice())
        );

        // Exceeding SEXFS_V2_EXTENT_MAX_BLOCKS must fail cleanly
        let mut too_many = refs.clone();
        too_many.push(blocks[0].as_slice());
        assert_eq!(
            store.write_extent(200, &too_many),
            Err(SnapshotError::ExtentTooLarge(SEXFS_V2_EXTENT_MAX_BLOCKS + 1))
        );
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_overwrite_same_content_is_noop() {
        let mut store = CowSnapshotStore::new();
        let b0 = make_4k_block(7);
        let h0 = store.write_block(0, &b0);
        assert_eq!(store.block_refcount(&h0), 1);

        let h0_again = store.write_block(0, &b0);
        assert_eq!(h0, h0_again);
        assert_eq!(store.block_refcount(&h0), 1);
        assert_eq!(store.unique_block_count(), 1);
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_remove_block_gc_when_unreferenced_vs_pinned_by_snapshot() {
        let mut store = CowSnapshotStore::new();
        let b0 = make_4k_block(10);
        let b1 = make_4k_block(11);
        let h0 = store.write_block(0, &b0);
        let h1 = store.write_block(1, &b1);

        // Remove unreferenced b0 -> GC immediately
        assert!(store.remove_block(0));
        assert_eq!(store.block_refcount(&h0), 0);
        assert_eq!(store.unique_block_count(), 1);

        // Snapshot b1, then remove b1 from active -> stays alive for snapshot
        let s1 = store.create_snapshot("keep-b1", 2000, SnapshotTier::Hourly);
        assert_eq!(store.block_refcount(&h1), 2);
        assert!(store.remove_block(1));
        assert_eq!(store.block_refcount(&h1), 1);
        assert_eq!(store.read_block(1), None);
        assert_eq!(store.read_snapshot_block(s1, 1), Ok(Some(b1.as_slice())));
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_rollback_restores_active_state_without_corrupting_other_snapshots() {
        let mut store = CowSnapshotStore::new();
        let v1_b0 = make_4k_block(1);
        let v1_b1 = make_4k_block(2);
        store.write_block(0, &v1_b0);
        store.write_block(1, &v1_b1);
        let s1 = store.create_snapshot("v1", 1000, SnapshotTier::Hourly);

        let v2_b0 = make_4k_block(3);
        let v2_b2 = make_4k_block(4);
        store.write_block(0, &v2_b0);
        store.write_block(2, &v2_b2);
        let s2 = store.create_snapshot("v2", 2000, SnapshotTier::Hourly);

        let v3_b1 = make_4k_block(5);
        store.write_block(1, &v3_b1);
        store.remove_block(2);
        let s3 = store.create_snapshot("v3", 3000, SnapshotTier::Hourly);

        // Roll back active volume to s1
        store.rollback_to_snapshot(s1).unwrap();
        assert_eq!(store.active_parent_snapshot(), Some(s1));
        assert_eq!(store.read_block(0), Some(v1_b0.as_slice()));
        assert_eq!(store.read_block(1), Some(v1_b1.as_slice()));
        assert_eq!(store.read_block(2), None);

        // s2 and s3 must remain 100% intact and uncorrupted
        assert_eq!(store.read_snapshot_block(s2, 0), Ok(Some(v2_b0.as_slice())));
        assert_eq!(store.read_snapshot_block(s2, 1), Ok(Some(v1_b1.as_slice())));
        assert_eq!(store.read_snapshot_block(s2, 2), Ok(Some(v2_b2.as_slice())));

        assert_eq!(store.read_snapshot_block(s3, 0), Ok(Some(v2_b0.as_slice())));
        assert_eq!(store.read_snapshot_block(s3, 1), Ok(Some(v3_b1.as_slice())));
        assert_eq!(store.read_snapshot_block(s3, 2), Ok(None));

        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_rollback_divergent_write_and_forward_rollback() {
        let mut store = CowSnapshotStore::new();
        let a = make_4k_block(10);
        store.write_block(0, &a);
        let s1 = store.create_snapshot("s1", 100, SnapshotTier::Daily);

        let b = make_4k_block(20);
        store.write_block(0, &b);
        let s2 = store.create_snapshot("s2", 200, SnapshotTier::Daily);

        // Roll back to s1, write an uncommitted divergent block c
        store.rollback_to_snapshot(s1).unwrap();
        let c = make_4k_block(30);
        let hc = store.write_block(0, &c);
        assert_eq!(store.block_refcount(&hc), 1);

        // Roll forward to s2 -> divergent uncommitted block c must be GC'd!
        store.rollback_to_snapshot(s2).unwrap();
        assert_eq!(store.read_block(0), Some(b.as_slice()));
        assert_eq!(store.block_refcount(&hc), 0);
        assert_eq!(store.unique_block_count(), 2);
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_rollback_nonexistent_snapshot_fails() {
        let mut store = CowSnapshotStore::new();
        store.write_block(0, b"active-data");
        assert_eq!(
            store.rollback_to_snapshot(999),
            Err(SnapshotError::SnapshotNotFound(999))
        );
        assert_eq!(store.read_block(0), Some(b"active-data".as_slice()));
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_gfs_retention_pruner_multi_tier_and_gc() {
        let mut store = CowSnapshotStore::new();
        let shared = make_4k_block(1);
        let shared_hash = store.write_block(0, &shared);

        // Create 4 Hourly snapshots, each with a unique block at idx 1
        let mut hourly_ids = Vec::new();
        let mut hourly_hashes = Vec::new();
        for i in 0..4u8 {
            let uniq = make_4k_block(10 + i);
            let h = store.write_block(1, &uniq);
            hourly_hashes.push(h);
            hourly_ids.push(store.create_snapshot(
                "h",
                1_700_000_000 + (i as u64) * 3600,
                SnapshotTier::Hourly,
            ));
        }

        // Create 3 Daily snapshots
        let mut daily_ids = Vec::new();
        for i in 0..3u8 {
            let uniq = make_4k_block(40 + i);
            store.write_block(1, &uniq);
            daily_ids.push(store.create_snapshot(
                "d",
                1_700_100_000 + (i as u64) * 86_400,
                SnapshotTier::Daily,
            ));
        }

        // Create 2 Weekly snapshots
        let mut weekly_ids = Vec::new();
        for i in 0..2u8 {
            let uniq = make_4k_block(70 + i);
            store.write_block(1, &uniq);
            weekly_ids.push(store.create_snapshot(
                "w",
                1_700_500_000 + (i as u64) * 604_800,
                SnapshotTier::Weekly,
            ));
        }

        // Create 2 Monthly snapshots
        let mut monthly_ids = Vec::new();
        for i in 0..2u8 {
            let uniq = make_4k_block(90 + i);
            store.write_block(1, &uniq);
            monthly_ids.push(store.create_snapshot(
                "m",
                1_702_000_000 + (i as u64) * 2_592_000,
                SnapshotTier::Monthly,
            ));
        }

        let policy = RetentionPolicy {
            keep_hourly: 2,
            keep_daily: 1,
            keep_weekly: 1,
            keep_monthly: 1,
        };

        let report = store.prune_by_policy(&policy);
        // Should prune: 2 oldest hourly, 2 oldest daily, 1 oldest weekly, 1 oldest monthly = 6 snapshots
        assert_eq!(report.pruned_snapshots.len(), 6);
        assert!(report.skipped_pinned.is_empty());
        assert_eq!(report.freed_blocks, 6);
        assert_eq!(report.freed_bytes, 6 * SEXFS_V2_BLOCK_SIZE as u64);

        // Oldest hourly snapshots pruned, newest 2 kept
        assert!(store.get_snapshot(hourly_ids[0]).is_none());
        assert!(store.get_snapshot(hourly_ids[1]).is_none());
        assert!(store.get_snapshot(hourly_ids[2]).is_some());
        assert!(store.get_snapshot(hourly_ids[3]).is_some());

        // Their unique blocks were GC'd
        assert_eq!(store.block_refcount(&hourly_hashes[0]), 0);
        assert_eq!(store.block_refcount(&hourly_hashes[1]), 0);
        // Kept hourly blocks still alive
        assert_eq!(store.block_refcount(&hourly_hashes[2]), 1);
        assert_eq!(store.block_refcount(&hourly_hashes[3]), 1);

        // Shared block at idx 0 was NEVER prematurely freed (active + 5 kept snapshots = 6)
        assert_eq!(store.block_refcount(&shared_hash), 6);
        assert_eq!(store.snapshot_count(), 5);
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_gfs_retention_pruner_zero_leaked_blocks_when_all_pruned() {
        let mut store = CowSnapshotStore::new();
        for i in 0..5u8 {
            store.write_block(i as u64, &make_4k_block(i));
            store.create_snapshot("tmp", 1000 + i as u64, SnapshotTier::Hourly);
        }
        // Clear active volume
        for i in 0..5u64 {
            store.remove_block(i);
        }
        assert_eq!(store.active_block_count(), 0);
        assert!(store.unique_block_count() > 0);

        let report = store.prune_by_policy(&RetentionPolicy {
            keep_hourly: 0,
            keep_daily: 0,
            keep_weekly: 0,
            keep_monthly: 0,
        });
        assert_eq!(report.pruned_snapshots.len(), 5);
        assert_eq!(store.snapshot_count(), 0);
        assert_eq!(store.unique_block_count(), 0);
        assert_eq!(store.physical_bytes(), 0);
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_pinned_snapshot_protection_against_policy_and_manual_prune() {
        let mut store = CowSnapshotStore::new();
        let b1 = make_4k_block(1);
        store.write_block(0, &b1);
        let s1 = store.create_snapshot("release-golden", 1000, SnapshotTier::Hourly);
        store.pin_snapshot(s1).unwrap();

        let b2 = make_4k_block(2);
        store.write_block(0, &b2);
        let s2 = store.create_snapshot("h2", 2000, SnapshotTier::Hourly);

        let b3 = make_4k_block(3);
        store.write_block(0, &b3);
        let s3 = store.create_snapshot("h3", 3000, SnapshotTier::Hourly);

        // Manual prune must refuse pinned snapshot
        assert_eq!(
            store.prune_snapshot(s1),
            Err(SnapshotError::SnapshotPinned(s1))
        );

        // Policy keeping only 1 hourly must prune s2, keep s3, and SKIP pinned s1
        let report = store.prune_by_policy(&RetentionPolicy {
            keep_hourly: 1,
            keep_daily: 0,
            keep_weekly: 0,
            keep_monthly: 0,
        });
        assert_eq!(report.pruned_snapshots, vec![s2]);
        assert_eq!(report.skipped_pinned, vec![s1]);
        assert!(store.get_snapshot(s1).is_some());
        assert!(store.get_snapshot(s2).is_none());
        assert!(store.get_snapshot(s3).is_some());
        assert_eq!(store.read_snapshot_block(s1, 0), Ok(Some(b1.as_slice())));

        // Once unpinned, manual prune succeeds and frees b1
        store.unpin_snapshot(s1).unwrap();
        let manual = store.prune_snapshot(s1).unwrap();
        assert_eq!(manual.pruned_snapshots, vec![s1]);
        assert_eq!(manual.freed_blocks, 1);
        assert_eq!(store.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_sxbk_v1_full_and_incremental_export_import_roundtrip() {
        let mut src = CowSnapshotStore::new();
        for i in 0..16u8 {
            src.write_block(i as u64, &make_4k_block(i));
        }
        let s1 = src.create_snapshot("base-daily", 1_700_000_000, SnapshotTier::Daily);

        // Modify ONLY 2 of the 16 4 KiB blocks for s2
        let mod3 = make_4k_block(203);
        let mod11 = make_4k_block(211);
        src.write_block(3, &mod3);
        src.write_block(11, &mod11);
        let s2 = src.create_snapshot("inc-hourly", 1_700_003_600, SnapshotTier::Hourly);

        let full_wire = src.export_full(s1).unwrap();
        let inc_wire = src.export_incremental(Some(s1), s2).unwrap();

        // Inspect streams: prove incremental stream transmits ONLY the 2 changed blocks!
        let full_summary = CowSnapshotStore::inspect_stream(&full_wire).unwrap();
        assert!(full_summary.is_full);
        assert_eq!(full_summary.new_block_count, 16);
        assert_eq!(full_summary.new_payload_bytes, 16 * SEXFS_V2_BLOCK_SIZE as u64);

        let inc_summary = CowSnapshotStore::inspect_stream(&inc_wire).unwrap();
        assert!(!inc_summary.is_full);
        assert_eq!(inc_summary.base_snap_id, Some(s1));
        assert_eq!(inc_summary.new_block_count, 2);
        assert_eq!(inc_summary.new_payload_bytes, 2 * SEXFS_V2_BLOCK_SIZE as u64);
        assert_eq!(inc_summary.updated_entry_count, 2);
        assert_eq!(inc_summary.removed_entry_count, 0);
        assert!(inc_wire.len() < full_wire.len() / 4);

        // Import into a brand-new replica store
        let mut dst = CowSnapshotStore::new();
        let imported_s1 = dst.import_incremental(&full_wire).unwrap();
        assert_eq!(imported_s1, s1);
        let imported_s2 = dst.import_incremental(&inc_wire).unwrap();
        assert_eq!(imported_s2, s2);

        // Verify byte-for-byte equality across every block in s1 and s2
        for idx in 0..16u64 {
            assert_eq!(
                dst.read_snapshot_block(imported_s1, idx),
                src.read_snapshot_block(s1, idx)
            );
            assert_eq!(
                dst.read_snapshot_block(imported_s2, idx),
                src.read_snapshot_block(s2, idx)
            );
        }
        assert_eq!(
            dst.get_snapshot(imported_s2).unwrap().root_hash,
            src.get_snapshot(s2).unwrap().root_hash
        );
        assert_eq!(dst.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_sxbk_v1_incremental_identical_snapshots_transmits_zero_blocks() {
        let mut src = CowSnapshotStore::new();
        for i in 0..4u8 {
            src.write_block(i as u64, &make_4k_block(i));
        }
        let s1 = src.create_snapshot("s1", 1000, SnapshotTier::Hourly);
        let s2 = src.create_snapshot("s2-same", 2000, SnapshotTier::Hourly);

        let inc_wire = src.export_incremental(Some(s1), s2).unwrap();
        let summary = CowSnapshotStore::inspect_stream(&inc_wire).unwrap();
        assert_eq!(summary.new_block_count, 0);
        assert_eq!(summary.new_payload_bytes, 0);
        assert_eq!(summary.updated_entry_count, 0);
        assert_eq!(summary.removed_entry_count, 0);

        let mut dst = CowSnapshotStore::new();
        dst.import_incremental(&src.export_full(s1).unwrap()).unwrap();
        let id2 = dst.import_incremental(&inc_wire).unwrap();
        assert_eq!(
            dst.get_snapshot(id2).unwrap().root_hash,
            src.get_snapshot(s2).unwrap().root_hash
        );
        assert_eq!(dst.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_sxbk_v1_incremental_handles_deletions_and_dedup_block_copies() {
        let mut src = CowSnapshotStore::new();
        let b0 = make_4k_block(1);
        let b1 = make_4k_block(2);
        let b2 = make_4k_block(3);
        src.write_block(0, &b0);
        src.write_block(1, &b1);
        src.write_block(2, &b2);
        let s1 = src.create_snapshot("s1", 100, SnapshotTier::Daily);

        // Delete block 1, and copy existing block 0 content to new index 5
        src.remove_block(1);
        src.write_block(5, &b0);
        let s2 = src.create_snapshot("s2", 200, SnapshotTier::Daily);

        let inc_wire = src.export_incremental(Some(s1), s2).unwrap();
        let summary = CowSnapshotStore::inspect_stream(&inc_wire).unwrap();
        // Zero new payloads needed because b0 already exists in s1!
        assert_eq!(summary.new_block_count, 0);
        assert_eq!(summary.updated_entry_count, 1);
        assert_eq!(summary.removed_entry_count, 1);

        let mut dst = CowSnapshotStore::new();
        dst.import_incremental(&src.export_full(s1).unwrap()).unwrap();
        let id2 = dst.import_incremental(&inc_wire).unwrap();

        assert_eq!(dst.read_snapshot_block(id2, 0), Ok(Some(b0.as_slice())));
        assert_eq!(dst.read_snapshot_block(id2, 1), Ok(None));
        assert_eq!(dst.read_snapshot_block(id2, 2), Ok(Some(b2.as_slice())));
        assert_eq!(dst.read_snapshot_block(id2, 5), Ok(Some(b0.as_slice())));
        assert_eq!(dst.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_sxbk_v1_chained_incremental_backups() {
        let mut src = CowSnapshotStore::new();
        src.write_block(0, b"gen1-a");
        src.write_block(1, b"gen1-b");
        let s1 = src.create_snapshot("s1", 10, SnapshotTier::Weekly);

        src.write_block(1, b"gen2-b");
        let s2 = src.create_snapshot("s2", 20, SnapshotTier::Daily);

        src.write_block(2, b"gen3-c");
        let s3 = src.create_snapshot("s3", 30, SnapshotTier::Hourly);

        src.remove_block(0);
        src.write_block(3, b"gen4-d");
        let s4 = src.create_snapshot("s4", 40, SnapshotTier::Hourly);

        let w1 = src.export_full(s1).unwrap();
        let w2 = src.export_incremental(Some(s1), s2).unwrap();
        let w3 = src.export_incremental(Some(s2), s3).unwrap();
        let w4 = src.export_incremental(Some(s3), s4).unwrap();

        let mut dst = CowSnapshotStore::new();
        dst.import_incremental(&w1).unwrap();
        dst.import_incremental(&w2).unwrap();
        dst.import_incremental(&w3).unwrap();
        let id4 = dst.import_incremental(&w4).unwrap();

        dst.rollback_to_snapshot(id4).unwrap();
        assert_eq!(dst.read_block(0), None);
        assert_eq!(dst.read_block(1), Some(b"gen2-b".as_slice()));
        assert_eq!(dst.read_block(2), Some(b"gen3-c".as_slice()));
        assert_eq!(dst.read_block(3), Some(b"gen4-d".as_slice()));
        assert_eq!(dst.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_sxbk_v1_refuses_tampered_stream_header_payload_and_trailer() {
        let mut src = CowSnapshotStore::new();
        src.write_block(0, &make_4k_block(55));
        let s1 = src.create_snapshot("sealed", 5000, SnapshotTier::Monthly);
        let wire = src.export_full(s1).unwrap();

        let mut dst = CowSnapshotStore::new();

        // Tamper with header byte (timestamp)
        let mut bad_header = wire.clone();
        bad_header[60] ^= 0x01;
        assert_eq!(
            dst.import_incremental(&bad_header),
            Err(SnapshotError::IntegrityCheckFailed)
        );

        // Tamper with payload byte
        let mut bad_payload = wire.clone();
        let mid = bad_payload.len() / 2;
        bad_payload[mid] ^= 0x80;
        assert_eq!(
            dst.import_incremental(&bad_payload),
            Err(SnapshotError::IntegrityCheckFailed)
        );

        // Tamper with SHA-256 trailer byte
        let mut bad_trailer = wire.clone();
        let last = bad_trailer.len() - 1;
        bad_trailer[last] ^= 0x04;
        assert_eq!(
            dst.import_incremental(&bad_trailer),
            Err(SnapshotError::IntegrityCheckFailed)
        );

        // Store must remain completely clean after all rejected imports
        assert_eq!(dst.snapshot_count(), 0);
        assert_eq!(dst.unique_block_count(), 0);
        assert_eq!(dst.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_sxbk_v1_refuses_truncated_and_trailing_garbage_streams() {
        let mut src = CowSnapshotStore::new();
        src.write_block(0, b"payload-0");
        let s1 = src.create_snapshot("snap", 1234, SnapshotTier::Hourly);
        let wire = src.export_full(s1).unwrap();

        let mut dst = CowSnapshotStore::new();

        // Empty and very short streams
        assert_eq!(dst.import_incremental(&[]), Err(SnapshotError::TruncatedStream));
        assert_eq!(
            dst.import_incremental(&wire[..3]),
            Err(SnapshotError::TruncatedStream)
        );
        assert_eq!(
            dst.import_incremental(&wire[..20]),
            Err(SnapshotError::TruncatedStream)
        );

        // Truncated by 1 byte, half-way, or missing trailer -> fails integrity/truncation
        assert!(dst.import_incremental(&wire[..wire.len() - 1]).is_err());
        assert!(dst.import_incremental(&wire[..wire.len() / 2]).is_err());
        assert!(dst.import_incremental(&wire[..wire.len() - 32]).is_err());

        // Appended trailing garbage byte -> fails integrity check
        let mut extra = wire.clone();
        extra.push(0xAA);
        assert_eq!(
            dst.import_incremental(&extra),
            Err(SnapshotError::IntegrityCheckFailed)
        );

        // Trailing bytes inside a validly re-sealed stream -> refused with TrailingBytes
        let mut resealed = wire[..wire.len() - 32].to_vec();
        resealed.extend_from_slice(&[0xDE, 0xAD]);
        let seal = sha256(&resealed);
        resealed.extend_from_slice(&seal);
        assert_eq!(
            dst.import_incremental(&resealed),
            Err(SnapshotError::TrailingBytes(2))
        );

        assert_eq!(dst.snapshot_count(), 0);
    }

    #[test]
    fn test_sxbk_v1_refuses_invalid_magic_and_version() {
        let mut src = CowSnapshotStore::new();
        src.write_block(0, b"hello");
        let s1 = src.create_snapshot("s1", 1, SnapshotTier::Hourly);
        let wire = src.export_full(s1).unwrap();

        let mut dst = CowSnapshotStore::new();

        let mut bad_magic = wire.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            dst.import_incremental(&bad_magic),
            Err(SnapshotError::InvalidMagic)
        );

        let mut bad_ver = wire.clone();
        bad_ver[4..6].copy_from_slice(&2u16.to_be_bytes());
        assert_eq!(
            dst.import_incremental(&bad_ver),
            Err(SnapshotError::UnsupportedVersion(2))
        );
    }

    #[test]
    fn test_sxbk_v1_refuses_missing_or_mismatched_base_snapshot() {
        let mut src = CowSnapshotStore::new();
        src.write_block(0, b"base-v1");
        let s1 = src.create_snapshot("s1", 100, SnapshotTier::Daily);
        src.write_block(0, b"base-v2");
        let s2 = src.create_snapshot("s2", 200, SnapshotTier::Daily);

        let inc_wire = src.export_incremental(Some(s1), s2).unwrap();

        // Empty destination lacks base snapshot s1
        let mut dst = CowSnapshotStore::new();
        assert_eq!(
            dst.import_incremental(&inc_wire),
            Err(SnapshotError::SnapshotNotFound(s1))
        );

        // Destination has a DIFFERENT snapshot with ID 1
        dst.write_block(0, b"completely-different-base");
        let wrong_s1 = dst.create_snapshot("wrong", 100, SnapshotTier::Daily);
        assert_eq!(wrong_s1, s1);

        let expected = src.get_snapshot(s1).unwrap().root_hash;
        let actual = dst.get_snapshot(wrong_s1).unwrap().root_hash;
        assert_eq!(
            dst.import_incremental(&inc_wire),
            Err(SnapshotError::BaseSnapshotMismatch { expected, actual })
        );
        assert_eq!(dst.snapshot_count(), 1);
        assert_eq!(dst.verify_refcounts(), Ok(()));
    }

    #[test]
    fn test_sxbk_v1_refuses_forged_block_hash_with_valid_outer_sha256() {
        let mut src = CowSnapshotStore::new();
        let payload = b"original-block-content";
        let expected_hash = src.write_block(0, payload);
        let s1 = src.create_snapshot("s1", 100, SnapshotTier::Hourly);
        let wire = src.export_full(s1).unwrap();

        // Locate payload inside body, corrupt it, and recompute the outer SHA-256 seal
        let mut body = wire[..wire.len() - 32].to_vec();
        let pos = body
            .windows(payload.len())
            .position(|w| w == payload)
            .expect("payload must appear in full stream");
        body[pos] ^= 0xFF;

        let forged_seal = sha256(&body);
        body.extend_from_slice(&forged_seal);

        let mut dst = CowSnapshotStore::new();
        assert_eq!(
            dst.import_incremental(&body),
            Err(SnapshotError::BlockHashMismatch(expected_hash))
        );
        assert_eq!(dst.snapshot_count(), 0);
        assert_eq!(dst.unique_block_count(), 0);
    }
}
