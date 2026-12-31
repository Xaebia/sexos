// SPDX-License-Identifier: Apache-2.0
//! ODP (Offloaded Disaggregated Prefill) + Janus/LM-CXD Chunk-Aware Sparse KV Pager.
//!
//! Zero-external-dependency, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, panic-free
//! implementation of:
//!
//! 1. **Chunk-Aware Sparse KV Page Table ([`SparseKvPageTable`]):**
//!    - Fixed-size aligned SSD/NVMe KV-block directory (`4 KiB` / `64 KiB` / custom power-of-two).
//!    - BLAKE3-chained [`PrefixHash`] lookup for zero-copy prefix reuse across agentic turns.
//!    - Deterministic, overflow-proof attention-importance + LRU sparse eviction under VRAM
//!      pressure (`i128` retention scoring with pin protection for attention sinks).
//!    - Contiguous-run LBA coalescing ([`CoalesceReport`]) that merges adjacent NVMe chunk reads
//!      into aligned multi-chunk bursts (up to `max_coalesce_bytes`), cutting random 4 KiB IOPS.
//!
//! 2. **ODP Double-Buffered Layer-Streaming Pipeline Planner ([`OdpPipelinePlanner`]):**
//!    - Schedules layer `L+1` NVMe->VRAM DMA prefetch using `Elope` [`PinPairSlot`] double-buffer
//!      toggling (`BufA` <-> `BufB`) overlapped with GPU compute on layer `L`.
//!    - Tracks disaggregated quantization precision modes ([`PrecisionMode::PrefillCompute`] vs
//!      [`PrecisionMode::DecodeLowBit`]).
//!    - Computes exact cycle-accurate pipeline timelines, proving zero steady-state DMA stall when
//!      `t_compute >= t_dma` and exact stall accounting when `t_dma > t_compute`.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

use crate::blake3::Blake3Hasher;

/// 4 KiB aligned NVMe page / sector burst unit.
pub const NVME_CHUNK_4KIB: u32 = 4 * 1024;
/// 64 KiB LM-CXD / Janus large NVMe KV chunk unit.
pub const NVME_CHUNK_64KIB: u32 = 64 * 1024;
/// Default maximum single coalesced NVMe burst size (2 MiB, aligned with SASOS huge pages).
pub const DEFAULT_MAX_COALESCE_BYTES: u64 = 2 * 1024 * 1024;

/// Fixed-point Q16.16 unit (`1.0 == 65_536`) for deterministic attention-importance scores.
pub const ATTENTION_SCORE_ONE_Q16: u32 = 1 << 16;

/// Domain separator for chained KV prefix hashing.
const PREFIX_HASH_DOMAIN: &[u8] = b"soma.odp.kv.prefix/v1";

/// Errors returned by [`SparseKvPageTable`] and [`OdpPipelinePlanner`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PagerError {
    /// Chunk alignment must be a power of two and at least `4096` bytes (`NVME_CHUNK_4KIB`).
    InvalidChunkSize(u32),
    /// NVMe byte offset is not aligned to the table's chunk size.
    UnalignedNvmeOffset { offset: u64, chunk_bytes: u32 },
    /// `max_coalesce_bytes` must be at least `chunk_bytes`.
    InvalidMaxCoalesceBytes { max_coalesce_bytes: u64, chunk_bytes: u32 },
    /// Cannot allocate a VRAM slot because `vram_capacity_chunks == 0`.
    ZeroVramCapacity,
    /// All resident VRAM chunks are pinned; no victim can be evicted.
    VramFullAllPinned,
    /// Requested chunk prefix hash is not present in the page table.
    ChunkNotFound(PrefixHash),
    /// Arithmetic overflow prevented while computing an address or bandwidth duration.
    Overflow(&'static str),
}

impl fmt::Display for PagerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidChunkSize(sz) => {
                write!(f, "invalid chunk size {sz}: must be power of two >= 4096")
            }
            Self::UnalignedNvmeOffset { offset, chunk_bytes } => {
                write!(
                    f,
                    "unaligned NVMe offset {offset} for {chunk_bytes}-byte chunks"
                )
            }
            Self::InvalidMaxCoalesceBytes {
                max_coalesce_bytes,
                chunk_bytes,
            } => write!(
                f,
                "max_coalesce_bytes ({max_coalesce_bytes}) must be >= chunk_bytes ({chunk_bytes})"
            ),
            Self::ZeroVramCapacity => write!(f, "cannot allocate VRAM slot: capacity is 0"),
            Self::VramFullAllPinned => {
                write!(f, "VRAM is full and every resident chunk is pinned")
            }
            Self::ChunkNotFound(_) => write!(f, "KV chunk prefix hash not found"),
            Self::Overflow(ctx) => write!(f, "arithmetic overflow in {ctx}"),
        }
    }
}

/// Supported fixed-chunk alignments for SSD/NVMe KV-block storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkAlignment {
    /// 4 KiB standard NVMe page alignment.
    Page4KiB,
    /// 64 KiB LM-CXD / Janus block alignment.
    Block64KiB,
    /// Custom power-of-two chunk size (`>= 4096` bytes).
    Custom(u32),
}

impl ChunkAlignment {
    /// Validates and returns the chunk size in bytes.
    pub const fn validated_bytes(self) -> Result<u32, PagerError> {
        let bytes = match self {
            Self::Page4KiB => NVME_CHUNK_4KIB,
            Self::Block64KiB => NVME_CHUNK_64KIB,
            Self::Custom(sz) => sz,
        };
        if bytes >= NVME_CHUNK_4KIB && bytes.is_power_of_two() {
            Ok(bytes)
        } else {
            Err(PagerError::InvalidChunkSize(bytes))
        }
    }
}

/// 256-bit BLAKE3-chained content hash identifying a unique KV prefix chunk.
///
/// Chaining `parent_hash -> (layer_id, chunk_seq, tokens)` guarantees that any two agentic
/// turns sharing a common prompt prefix resolve to identical [`PrefixHash`] keys for
/// zero-copy KV prefix reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct PrefixHash(pub [u8; 32]);

impl PrefixHash {
    /// Root sentinel hash for the beginning of a token sequence.
    pub const ROOT: Self = Self([0u8; 32]);

    /// Constructs a [`PrefixHash`] from raw bytes.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Returns the underlying 32-byte digest.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Computes the next chained [`PrefixHash`] from `parent`, `layer_id`, `chunk_seq`,
    /// and the chunk's token IDs using pure-Rust BLAKE3-256.
    pub fn chain(parent: Self, layer_id: u16, chunk_seq: u32, tokens: &[u32]) -> Self {
        let mut hasher = Blake3Hasher::new();
        hasher.update(PREFIX_HASH_DOMAIN);
        hasher.update(&parent.0);
        hasher.update(&layer_id.to_le_bytes());
        hasher.update(&chunk_seq.to_le_bytes());
        hasher.update(&(tokens.len() as u64).to_le_bytes());
        for &tok in tokens {
            hasher.update(&tok.to_le_bytes());
        }
        Self(hasher.finalize())
    }
}

/// Physical residency tier of a KV chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvTier {
    /// Resident in GPU VRAM (zero-copy hit, 0 NVMe DMA).
    VramHot,
    /// Offloaded to aligned NVMe chunk storage (requires coalesced DMA fetch).
    NvmeCold,
}

/// Aligned NVMe backing address for a KV chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvmeChunkAddr {
    /// Aligned byte offset on the NVMe namespace.
    pub lba_offset_bytes: u64,
    /// Logical chunk index (`lba_offset_bytes / chunk_bytes`).
    pub chunk_index: u64,
    /// Exact byte length of this chunk (`chunk_bytes`).
    pub byte_len: u32,
}

/// Directory entry for a single fixed-size KV cache chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvChunkEntry {
    pub prefix_hash: PrefixHash,
    pub layer_id: u16,
    pub chunk_seq: u32,
    pub tier: KvTier,
    /// Physical VRAM block slot index when `tier == KvTier::VramHot`.
    pub vram_slot: Option<u32>,
    /// Aligned NVMe backing location.
    pub nvme_addr: NvmeChunkAddr,
    /// Q16.16 fixed-point attention-importance score (higher = retain longer in VRAM).
    pub attention_score_q16: u32,
    /// Monotonic logical access clock for LRU tie-breaking and recency decay.
    pub last_access_tick: u64,
    /// When `true`, this chunk (e.g. attention sink or active layer) cannot be evicted.
    pub pinned: bool,
    /// Total prefix-cache hits observed for this chunk.
    pub hit_count: u64,
}

/// Sparse eviction weighting policy combining attention importance and LRU recency.
///
/// Retention score for a candidate unpinned `VramHot` chunk at `current_tick` is:
///
/// `score: i128 = (attention_score_q16 as i128) * (importance_weight as i128)`
/// `            - (age as i128) * (recency_weight as i128)`
///
/// where `age = current_tick.saturating_sub(last_access_tick)`.
/// Because `u64::MAX * u32::MAX < 2^96 < i128::MAX`, this calculation can never overflow.
/// The unpinned chunk with the smallest `(score, attention_score_q16, last_access_tick, prefix_hash)`
/// is selected for eviction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictionPolicy {
    /// Weight applied to `attention_score_q16`. Set to `0` for pure LRU.
    pub importance_weight: u32,
    /// Weight applied to logical age (`current_tick - last_access_tick`). Set to `0` for pure importance.
    pub recency_weight: u32,
}

impl EvictionPolicy {
    /// Pure LRU eviction policy (evicts least-recently-used unpinned chunk).
    pub const PURE_LRU: Self = Self {
        importance_weight: 0,
        recency_weight: 1,
    };

    /// Pure attention-importance eviction policy (evicts lowest attention score, LRU tie-break).
    pub const PURE_IMPORTANCE: Self = Self {
        importance_weight: 1,
        recency_weight: 0,
    };

    /// Balanced Janus/LM-CXD sparse policy: keeps heavy-hitter attention chunks while aging out stale ones.
    pub const BALANCED_SPARSE: Self = Self {
        importance_weight: 1,
        recency_weight: 256,
    };

    /// Computes the overflow-proof `i128` retention score (higher = keep longer in VRAM).
    #[inline]
    pub const fn retention_score(self, attention_score_q16: u32, age_ticks: u64) -> i128 {
        let imp = (attention_score_q16 as i128) * (self.importance_weight as i128);
        let pen = (age_ticks as i128) * (self.recency_weight as i128);
        imp - pen
    }
}

impl Default for EvictionPolicy {
    fn default() -> Self {
        Self::BALANCED_SPARSE
    }
}

/// A single aligned, contiguous multi-chunk NVMe read burst.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedNvmeBurst {
    /// Aligned starting byte offset on the NVMe namespace.
    pub start_lba_bytes: u64,
    /// Total contiguous bytes transferred by this burst.
    pub total_bytes: u64,
    /// Number of individual KV chunks merged into this burst.
    pub chunk_count: u32,
    /// Starting logical chunk index.
    pub first_chunk_index: u64,
    /// Chunks satisfied by this burst, ordered by ascending LBA.
    pub prefix_hashes: Vec<PrefixHash>,
}

/// Summary of contiguous-run NVMe read coalescing.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CoalesceReport {
    /// Coalesced multi-chunk NVMe read bursts sorted by ascending LBA.
    pub bursts: Vec<CoalescedNvmeBurst>,
    /// Number of unique cold chunks requested prior to coalescing.
    pub raw_chunk_reads: usize,
    /// Number of NVMe I/O commands required after coalescing (`bursts.len()`).
    pub coalesced_iops: usize,
    /// Total bytes read across all bursts.
    pub total_bytes: u64,
    /// Number of NVMe IOPS eliminated (`raw_chunk_reads - coalesced_iops`).
    pub iops_saved: usize,
    /// IOPS reduction in basis points (`0..=10_000`, where `7500 == 75.00%`).
    pub iops_reduction_bps: u32,
}

/// Result of looking up a sequence of chained prefix hashes in [`SparseKvPageTable`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PrefixLookupResult {
    /// Length of the longest contiguous prefix match (VRAM + NVMe) starting from index 0.
    pub matched_prefix_chunks: usize,
    /// Chunks hit directly in VRAM (zero-copy, 0 NVMe DMA).
    pub vram_hits: Vec<PrefixHash>,
    /// Chunks hit in NVMe cold storage (require DMA fetch).
    pub nvme_hits: Vec<PrefixHash>,
    /// Chunks absent from the directory (must be computed during prefill).
    pub misses: Vec<PrefixHash>,
    /// Automatically coalesced NVMe burst plan for all `nvme_hits`.
    pub nvme_fetch_plan: CoalesceReport,
}

/// Cumulative runtime telemetry for [`SparseKvPageTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PagerStats {
    pub total_lookups: u64,
    pub vram_hits: u64,
    pub nvme_hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub promotions: u64,
    pub raw_chunks_planned: u64,
    pub coalesced_bursts_planned: u64,
}

/// LM-CXD / Janus Chunk-Aware Sparse KV Page Table.
///
/// Manages fixed-size aligned NVMe KV chunks with BLAKE3 prefix-hash lookup,
/// attention-importance + LRU sparse VRAM eviction, and contiguous-run NVMe read coalescing.
#[derive(Debug, Clone)]
pub struct SparseKvPageTable {
    chunk_bytes: u32,
    vram_capacity_chunks: usize,
    max_coalesce_bytes: u64,
    eviction_policy: EvictionPolicy,
    entries: BTreeMap<PrefixHash, KvChunkEntry>,
    free_vram_slots: Vec<u32>,
    next_nvme_chunk_index: u64,
    tick: u64,
    stats: PagerStats,
}

impl SparseKvPageTable {
    /// Creates a new [`SparseKvPageTable`].
    ///
    /// `vram_capacity_chunks` may be `0` (pure NVMe-cold mode).
    /// Returns [`PagerError`] if `alignment` is invalid or `max_coalesce_bytes < chunk_bytes`.
    pub fn new(
        alignment: ChunkAlignment,
        vram_capacity_chunks: usize,
        max_coalesce_bytes: u64,
        eviction_policy: EvictionPolicy,
    ) -> Result<Self, PagerError> {
        let chunk_bytes = alignment.validated_bytes()?;
        if max_coalesce_bytes < chunk_bytes as u64 {
            return Err(PagerError::InvalidMaxCoalesceBytes {
                max_coalesce_bytes,
                chunk_bytes,
            });
        }
        let slot_cap = vram_capacity_chunks.min(u32::MAX as usize);
        let mut free_vram_slots = Vec::with_capacity(slot_cap);
        for slot in (0..slot_cap as u32).rev() {
            free_vram_slots.push(slot);
        }
        Ok(Self {
            chunk_bytes,
            vram_capacity_chunks: slot_cap,
            max_coalesce_bytes,
            eviction_policy,
            entries: BTreeMap::new(),
            free_vram_slots,
            next_nvme_chunk_index: 0,
            tick: 0,
            stats: PagerStats::default(),
        })
    }

    /// Returns the configured aligned chunk size in bytes.
    pub const fn chunk_bytes(&self) -> u32 {
        self.chunk_bytes
    }

    /// Returns the configured VRAM chunk capacity.
    pub const fn vram_capacity_chunks(&self) -> usize {
        self.vram_capacity_chunks
    }

    /// Returns the maximum single coalesced NVMe burst size in bytes.
    pub const fn max_coalesce_bytes(&self) -> u64 {
        self.max_coalesce_bytes
    }

    /// Returns the number of chunks currently resident in VRAM.
    pub fn vram_resident_count(&self) -> usize {
        self.vram_capacity_chunks
            .saturating_sub(self.free_vram_slots.len())
    }

    /// Returns the number of chunks currently residing in NVMe cold storage.
    pub fn nvme_cold_count(&self) -> usize {
        self.entries
            .len()
            .saturating_sub(self.vram_resident_count())
    }

    /// Returns the total number of tracked KV chunks across VRAM and NVMe.
    pub fn total_chunks(&self) -> usize {
        self.entries.len()
    }

    /// Returns cumulative pager telemetry.
    pub const fn stats(&self) -> PagerStats {
        self.stats
    }

    /// Looks up a chunk entry without mutating access clocks.
    pub fn get(&self, prefix_hash: &PrefixHash) -> Option<&KvChunkEntry> {
        self.entries.get(prefix_hash)
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    fn alloc_nvme_addr(&mut self, explicit_offset: Option<u64>) -> Result<NvmeChunkAddr, PagerError> {
        let cb = self.chunk_bytes as u64;
        if let Some(offset) = explicit_offset {
            if offset % cb != 0 {
                return Err(PagerError::UnalignedNvmeOffset {
                    offset,
                    chunk_bytes: self.chunk_bytes,
                });
            }
            let chunk_index = offset / cb;
            let next_after = chunk_index.saturating_add(1);
            if next_after > self.next_nvme_chunk_index {
                self.next_nvme_chunk_index = next_after;
            }
            Ok(NvmeChunkAddr {
                lba_offset_bytes: offset,
                chunk_index,
                byte_len: self.chunk_bytes,
            })
        } else {
            let chunk_index = self.next_nvme_chunk_index;
            let lba_offset_bytes = chunk_index
                .checked_mul(cb)
                .ok_or(PagerError::Overflow("nvme lba_offset_bytes"))?;
            self.next_nvme_chunk_index = chunk_index
                .checked_add(1)
                .ok_or(PagerError::Overflow("next_nvme_chunk_index"))?;
            Ok(NvmeChunkAddr {
                lba_offset_bytes,
                chunk_index,
                byte_len: self.chunk_bytes,
            })
        }
    }

    fn acquire_vram_slot(&mut self) -> Result<u32, PagerError> {
        if self.vram_capacity_chunks == 0 {
            return Err(PagerError::ZeroVramCapacity);
        }
        if let Some(slot) = self.free_vram_slots.pop() {
            return Ok(slot);
        }
        // VRAM is full; evict one unpinned victim according to the sparse policy.
        let _ = self.evict_one()?;
        self.free_vram_slots
            .pop()
            .ok_or(PagerError::VramFullAllPinned)
    }

    /// Inserts or updates a KV chunk directly in `VramHot`, evicting a sparse victim if needed.
    ///
    /// Fails with [`PagerError::ZeroVramCapacity`] if VRAM capacity is 0 or
    /// [`PagerError::VramFullAllPinned`] if VRAM is full and every resident chunk is pinned.
    pub fn insert_hot(
        &mut self,
        prefix_hash: PrefixHash,
        layer_id: u16,
        chunk_seq: u32,
        attention_score_q16: u32,
        pinned: bool,
        explicit_nvme_offset: Option<u64>,
    ) -> Result<KvChunkEntry, PagerError> {
        let now = self.next_tick();
        if let Some(existing) = self.entries.get(&prefix_hash).copied() {
            let vram_slot = match existing.tier {
                KvTier::VramHot => existing.vram_slot,
                KvTier::NvmeCold => Some(self.acquire_vram_slot()?),
            };
            if let Some(entry) = self.entries.get_mut(&prefix_hash) {
                entry.attention_score_q16 = attention_score_q16;
                entry.pinned = pinned;
                entry.last_access_tick = now;
                if entry.tier == KvTier::NvmeCold {
                    entry.tier = KvTier::VramHot;
                    entry.vram_slot = vram_slot;
                    self.stats.promotions = self.stats.promotions.saturating_add(1);
                }
                return Ok(*entry);
            }
        }

        let slot = self.acquire_vram_slot()?;
        let nvme_addr = match self.alloc_nvme_addr(explicit_nvme_offset) {
            Ok(addr) => addr,
            Err(err) => {
                self.free_vram_slots.push(slot);
                return Err(err);
            }
        };
        let entry = KvChunkEntry {
            prefix_hash,
            layer_id,
            chunk_seq,
            tier: KvTier::VramHot,
            vram_slot: Some(slot),
            nvme_addr,
            attention_score_q16,
            last_access_tick: now,
            pinned,
            hit_count: 0,
        };
        self.entries.insert(prefix_hash, entry);
        Ok(entry)
    }

    /// Inserts or updates a KV chunk directly in `NvmeCold` (no VRAM slot consumed).
    pub fn insert_cold(
        &mut self,
        prefix_hash: PrefixHash,
        layer_id: u16,
        chunk_seq: u32,
        attention_score_q16: u32,
        explicit_nvme_offset: Option<u64>,
    ) -> Result<KvChunkEntry, PagerError> {
        let now = self.next_tick();
        if let Some(entry) = self.entries.get_mut(&prefix_hash) {
            entry.attention_score_q16 = attention_score_q16;
            entry.last_access_tick = now;
            return Ok(*entry);
        }
        let nvme_addr = self.alloc_nvme_addr(explicit_nvme_offset)?;
        let entry = KvChunkEntry {
            prefix_hash,
            layer_id,
            chunk_seq,
            tier: KvTier::NvmeCold,
            vram_slot: None,
            nvme_addr,
            attention_score_q16,
            last_access_tick: now,
            pinned: false,
            hit_count: 0,
        };
        self.entries.insert(prefix_hash, entry);
        Ok(entry)
    }

    /// Inserts into `VramHot` when possible, automatically spilling to `NvmeCold` if VRAM
    /// capacity is 0 or all VRAM slots are pinned.
    pub fn insert_auto(
        &mut self,
        prefix_hash: PrefixHash,
        layer_id: u16,
        chunk_seq: u32,
        attention_score_q16: u32,
        pinned: bool,
        explicit_nvme_offset: Option<u64>,
    ) -> Result<KvChunkEntry, PagerError> {
        match self.insert_hot(
            prefix_hash,
            layer_id,
            chunk_seq,
            attention_score_q16,
            pinned,
            explicit_nvme_offset,
        ) {
            Ok(entry) => Ok(entry),
            Err(PagerError::ZeroVramCapacity | PagerError::VramFullAllPinned) => self.insert_cold(
                prefix_hash,
                layer_id,
                chunk_seq,
                attention_score_q16,
                explicit_nvme_offset,
            ),
            Err(other) => Err(other),
        }
    }

    /// Updates the Q16.16 attention-importance score of an existing chunk.
    pub fn update_attention_score(
        &mut self,
        prefix_hash: PrefixHash,
        attention_score_q16: u32,
    ) -> Result<(), PagerError> {
        let entry = self
            .entries
            .get_mut(&prefix_hash)
            .ok_or(PagerError::ChunkNotFound(prefix_hash))?;
        entry.attention_score_q16 = attention_score_q16;
        Ok(())
    }

    /// Pins or unpins an existing chunk against VRAM eviction.
    pub fn set_pinned(&mut self, prefix_hash: PrefixHash, pinned: bool) -> Result<(), PagerError> {
        let entry = self
            .entries
            .get_mut(&prefix_hash)
            .ok_or(PagerError::ChunkNotFound(prefix_hash))?;
        entry.pinned = pinned;
        Ok(())
    }

    /// Evicts a single unpinned `VramHot` chunk to `NvmeCold` using the configured
    /// [`EvictionPolicy`], returning the evicted chunk's [`PrefixHash`].
    ///
    /// Returns `Ok(None)` if no chunks are resident in VRAM.
    /// Returns `Err(PagerError::VramFullAllPinned)` if VRAM has resident chunks but all are pinned.
    pub fn evict_one(&mut self) -> Result<Option<PrefixHash>, PagerError> {
        if self.vram_resident_count() == 0 {
            return Ok(None);
        }
        let current_tick = self.tick;
        let policy = self.eviction_policy;

        let mut victim: Option<(i128, u32, u64, PrefixHash)> = None;
        for entry in self.entries.values() {
            if entry.tier != KvTier::VramHot || entry.pinned {
                continue;
            }
            let age = current_tick.saturating_sub(entry.last_access_tick);
            let score = policy.retention_score(entry.attention_score_q16, age);
            let key = (score, entry.attention_score_q16, entry.last_access_tick, entry.prefix_hash);
            if victim.map_or(true, |best| key < best) {
                victim = Some(key);
            }
        }

        let Some((_, _, _, victim_hash)) = victim else {
            return Err(PagerError::VramFullAllPinned);
        };

        if let Some(entry) = self.entries.get_mut(&victim_hash) {
            if let Some(slot) = entry.vram_slot.take() {
                self.free_vram_slots.push(slot);
            }
            entry.tier = KvTier::NvmeCold;
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        Ok(Some(victim_hash))
    }

    /// Evicts unpinned `VramHot` chunks until `vram_resident_count() <= target_vram_chunks`.
    pub fn evict_to_target(
        &mut self,
        target_vram_chunks: usize,
    ) -> Result<Vec<PrefixHash>, PagerError> {
        let mut evicted = Vec::new();
        while self.vram_resident_count() > target_vram_chunks {
            match self.evict_one()? {
                Some(h) => evicted.push(h),
                None => break,
            }
        }
        Ok(evicted)
    }

    /// Promotes an `NvmeCold` chunk into `VramHot`, evicting a sparse victim if needed.
    ///
    /// If the chunk is already `VramHot`, touches its access tick and returns its existing slot.
    pub fn promote_to_vram(&mut self, prefix_hash: PrefixHash) -> Result<u32, PagerError> {
        let now = self.next_tick();
        let current_tier = self
            .entries
            .get(&prefix_hash)
            .ok_or(PagerError::ChunkNotFound(prefix_hash))?
            .tier;
        if current_tier == KvTier::VramHot {
            if let Some(entry) = self.entries.get_mut(&prefix_hash) {
                entry.last_access_tick = now;
                if let Some(slot) = entry.vram_slot {
                    return Ok(slot);
                }
            }
        }
        let slot = self.acquire_vram_slot()?;
        if let Some(entry) = self.entries.get_mut(&prefix_hash) {
            entry.tier = KvTier::VramHot;
            entry.vram_slot = Some(slot);
            entry.last_access_tick = now;
            self.stats.promotions = self.stats.promotions.saturating_add(1);
        }
        Ok(slot)
    }

    /// Looks up a sequence of chained [`PrefixHash`] keys (e.g. an agentic turn's prompt chunks).
    ///
    /// - Records zero-copy `VramHot` hits, `NvmeCold` hits, and misses.
    /// - Tracks the longest contiguous prefix match starting from chunk 0.
    /// - Automatically coalesces all `NvmeCold` hits into aligned multi-chunk NVMe read bursts.
    pub fn lookup_prefix_chain(&mut self, hashes: &[PrefixHash]) -> PrefixLookupResult {
        let mut result = PrefixLookupResult::default();
        let mut prefix_open = true;

        for &hash in hashes {
            let now = self.next_tick();
            self.stats.total_lookups = self.stats.total_lookups.saturating_add(1);

            if let Some(entry) = self.entries.get_mut(&hash) {
                entry.last_access_tick = now;
                entry.hit_count = entry.hit_count.saturating_add(1);
                if prefix_open {
                    result.matched_prefix_chunks = result.matched_prefix_chunks.saturating_add(1);
                }
                match entry.tier {
                    KvTier::VramHot => {
                        self.stats.vram_hits = self.stats.vram_hits.saturating_add(1);
                        result.vram_hits.push(hash);
                    }
                    KvTier::NvmeCold => {
                        self.stats.nvme_hits = self.stats.nvme_hits.saturating_add(1);
                        result.nvme_hits.push(hash);
                    }
                }
            } else {
                prefix_open = false;
                self.stats.misses = self.stats.misses.saturating_add(1);
                result.misses.push(hash);
            }
        }

        result.nvme_fetch_plan = self.coalesce_nvme_reads(&result.nvme_hits);
        self.stats.raw_chunks_planned = self
            .stats
            .raw_chunks_planned
            .saturating_add(result.nvme_fetch_plan.raw_chunk_reads as u64);
        self.stats.coalesced_bursts_planned = self
            .stats
            .coalesced_bursts_planned
            .saturating_add(result.nvme_fetch_plan.coalesced_iops as u64);
        result
    }

    /// Coalesces a set of chunk hashes into aligned, contiguous multi-chunk NVMe read bursts.
    ///
    /// - Unknown hashes are ignored (panic-free).
    /// - Duplicate hashes / LBAs are deduplicated.
    /// - Adjacent LBAs (`prev_end == next_start`) are merged into a single burst up to
    ///   `max_coalesce_bytes`.
    pub fn coalesce_nvme_reads(&self, hashes: &[PrefixHash]) -> CoalesceReport {
        if hashes.is_empty() {
            return CoalesceReport::default();
        }

        let mut items: Vec<(u64, u64, u32, PrefixHash)> = Vec::with_capacity(hashes.len());
        for hash in hashes {
            if let Some(entry) = self.entries.get(hash) {
                items.push((
                    entry.nvme_addr.lba_offset_bytes,
                    entry.nvme_addr.chunk_index,
                    entry.nvme_addr.byte_len,
                    entry.prefix_hash,
                ));
            }
        }

        if items.is_empty() {
            return CoalesceReport::default();
        }

        items.sort_unstable_by_key(|&(lba, _, _, hash)| (lba, hash));
        items.dedup_by_key(|item| item.0);

        let raw_chunk_reads = items.len();
        let mut bursts: Vec<CoalescedNvmeBurst> = Vec::new();
        let mut total_bytes: u64 = 0;

        for (lba, chunk_idx, byte_len, hash) in items {
            let len_u64 = byte_len as u64;
            total_bytes = total_bytes.saturating_add(len_u64);

            let can_merge = if let Some(last) = bursts.last() {
                let expected_next = last.start_lba_bytes.checked_add(last.total_bytes);
                let new_total = last.total_bytes.checked_add(len_u64);
                matches!(
                    (expected_next, new_total),
                    (Some(next_lba), Some(tot))
                        if next_lba == lba
                            && tot <= self.max_coalesce_bytes
                            && last.chunk_count < u32::MAX
                )
            } else {
                false
            };

            if can_merge {
                if let Some(last) = bursts.last_mut() {
                    last.total_bytes = last.total_bytes.saturating_add(len_u64);
                    last.chunk_count = last.chunk_count.saturating_add(1);
                    last.prefix_hashes.push(hash);
                }
            } else {
                let mut prefix_hashes = Vec::new();
                prefix_hashes.push(hash);
                bursts.push(CoalescedNvmeBurst {
                    start_lba_bytes: lba,
                    total_bytes: len_u64,
                    chunk_count: 1,
                    first_chunk_index: chunk_idx,
                    prefix_hashes,
                });
            }
        }

        let coalesced_iops = bursts.len();
        let iops_saved = raw_chunk_reads.saturating_sub(coalesced_iops);
        let iops_reduction_bps = if raw_chunk_reads == 0 {
            0
        } else {
            (((iops_saved as u128).saturating_mul(10_000)) / (raw_chunk_reads as u128)) as u32
        };

        CoalesceReport {
            bursts,
            raw_chunk_reads,
            coalesced_iops,
            total_bytes,
            iops_saved,
            iops_reduction_bps,
        }
    }
}

// ============================================================================
// Part 2: ODP Double-Buffered Layer-Streaming Pipeline Planner
// ============================================================================

/// Disaggregated quantization precision mode for a transformer layer pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionMode {
    /// Compute-bound prefill pass (e.g. 16-bit FP16/BF16 or 8-bit FP8).
    PrefillCompute { bits_per_weight: u8 },
    /// Memory-bandwidth-bound decode pass (e.g. 4-bit INT4/NF4 or 2-bit/3-bit).
    DecodeLowBit { bits_per_weight: u8 },
}

impl PrecisionMode {
    /// Standard FP16 prefill mode.
    pub const PREFILL_FP16: Self = Self::PrefillCompute { bits_per_weight: 16 };
    /// Standard FP8 prefill mode.
    pub const PREFILL_FP8: Self = Self::PrefillCompute { bits_per_weight: 8 };
    /// Standard INT4 decode mode.
    pub const DECODE_INT4: Self = Self::DecodeLowBit { bits_per_weight: 4 };
    /// Ultra-low-bit 2-bit decode mode.
    pub const DECODE_INT2: Self = Self::DecodeLowBit { bits_per_weight: 2 };

    /// Returns the bit-width per weight parameter.
    pub const fn bits_per_weight(self) -> u8 {
        match self {
            Self::PrefillCompute { bits_per_weight } | Self::DecodeLowBit { bits_per_weight } => {
                bits_per_weight
            }
        }
    }

    /// Returns `true` if this is a prefill compute mode.
    pub const fn is_prefill(self) -> bool {
        matches!(self, Self::PrefillCompute { .. })
    }

    /// Returns `true` if this is a low-bit decode mode.
    pub const fn is_decode(self) -> bool {
        matches!(self, Self::DecodeLowBit { .. })
    }

    /// Computes exact packed byte footprint for `param_count` weights without overflow.
    pub const fn weight_bytes_for_params(self, param_count: u64) -> u64 {
        let bits = (param_count as u128) * (self.bits_per_weight() as u128);
        let bytes = bits.div_ceil(8);
        if bytes > u64::MAX as u128 {
            u64::MAX
        } else {
            bytes as u64
        }
    }
}

/// `Elope` `PinPair` double-buffer VRAM staging slot (`BufA` <-> `BufB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinPairSlot {
    BufA,
    BufB,
}

impl PinPairSlot {
    /// Toggles `BufA -> BufB` and `BufB -> BufA`.
    #[inline]
    pub const fn toggle(self) -> Self {
        match self {
            Self::BufA => Self::BufB,
            Self::BufB => Self::BufA,
        }
    }
}

/// Per-layer workload descriptor for the ODP streaming pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerWorkload {
    pub layer_id: u16,
    pub precision: PrecisionMode,
    /// Total bytes transferred from NVMe -> VRAM for this layer (weights + cold KV bursts).
    pub dma_bytes: u64,
    /// Estimated GPU compute duration in microseconds.
    pub compute_us: u64,
    /// Estimated NVMe -> VRAM DMA duration in microseconds.
    pub dma_us: u64,
}

impl LayerWorkload {
    /// Constructs a [`LayerWorkload`] directly from measured or modeled microsecond timings.
    pub const fn new(
        layer_id: u16,
        precision: PrecisionMode,
        dma_bytes: u64,
        compute_us: u64,
        dma_us: u64,
    ) -> Self {
        Self {
            layer_id,
            precision,
            dma_bytes,
            compute_us,
            dma_us,
        }
    }

    /// Constructs a [`LayerWorkload`] by deriving `dma_us = ceil(dma_bytes / nvme_mb_per_s)`.
    ///
    /// Note: `1 MB/s == 1 byte/us` (decimal SI megabytes per second, e.g. `7_000` for PCIe Gen4 NVMe).
    /// Returns `dma_us = 0` when `dma_bytes == 0`, and `u64::MAX` if `nvme_mb_per_s == 0` with `dma_bytes > 0`.
    pub const fn from_nvme_bandwidth(
        layer_id: u16,
        precision: PrecisionMode,
        dma_bytes: u64,
        compute_us: u64,
        nvme_mb_per_s: u64,
    ) -> Self {
        let dma_us = if dma_bytes == 0 {
            0
        } else if nvme_mb_per_s == 0 {
            u64::MAX
        } else {
            dma_bytes.div_ceil(nvme_mb_per_s)
        };
        Self {
            layer_id,
            precision,
            dma_bytes,
            compute_us,
            dma_us,
        }
    }
}

/// Scheduled execution and DMA overlap record for a single transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerScheduleStep {
    pub layer_id: u16,
    pub precision: PrecisionMode,
    /// `PinPair` slot consumed by GPU compute for this layer.
    pub compute_slot: PinPairSlot,
    /// Next layer prefetched concurrently during this layer's compute (`None` on last layer).
    pub prefetch_layer_id: Option<u16>,
    /// Opposite `PinPair` slot receiving `prefetch_layer_id`'s DMA (`None` on last layer).
    pub prefetch_slot: Option<PinPairSlot>,
    pub dma_start_us: u64,
    pub dma_end_us: u64,
    pub compute_start_us: u64,
    pub compute_end_us: u64,
    /// Steady-state GPU stall waiting for this layer's DMA after the previous layer finished
    /// computing (`0` on layer 0, which is accounted in `cold_start_dma_us`).
    pub dma_stall_us: u64,
    /// Microseconds of `L+1`'s DMA overlapped with `L`'s GPU compute window.
    pub overlapped_next_dma_us: u64,
}

/// Complete ODP double-buffered layer-streaming schedule and exact stall/speedup analysis.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OdpPipelinePlan {
    pub steps: Vec<LayerScheduleStep>,
    /// Baseline serialized wall-clock time without overlap: `sum(dma_us + compute_us)`.
    pub serialized_total_us: u64,
    /// Double-buffered ODP wall-clock time (`compute_end_us` of the last layer).
    pub pipelined_total_us: u64,
    /// Initial layer-0 DMA fill latency before GPU compute can start.
    pub cold_start_dma_us: u64,
    /// Sum of steady-state GPU DMA stalls across layers `1..N` (`0` when `t_compute >= t_dma`).
    pub steady_state_stall_us: u64,
    /// Total DMA microseconds hidden behind GPU compute windows.
    pub total_overlapped_dma_us: u64,
    /// Total prefill layers scheduled.
    pub prefill_layers: usize,
    /// Total low-bit decode layers scheduled.
    pub decode_layers: usize,
    /// Speedup in basis points (`10_000 == 1.00x`, `18_000 == 1.80x`).
    pub speedup_bps: u64,
}

impl OdpPipelinePlan {
    /// Returns `true` iff there were zero steady-state DMA stalls across layers `1..N`.
    pub const fn is_zero_steady_state_stall(&self) -> bool {
        self.steady_state_stall_us == 0
    }
}

/// Stateless ODP double-buffered layer-streaming pipeline planner.
#[derive(Debug, Clone, Copy, Default)]
pub struct OdpPipelinePlanner;

impl OdpPipelinePlanner {
    /// Schedules `layers` onto a 2-slot `Elope` [`PinPairSlot`] (`BufA` / `BufB`) pipeline.
    ///
    /// Hardware constraints modeled accurately:
    /// - Single NVMe -> VRAM DMA queue (`dma_engine_free_us`).
    /// - Single GPU compute queue (`compute_engine_free_us`).
    /// - Double-buffered slot reuse: layer `i` cannot begin DMA into `slot(i)` until layer `i-2`
    ///   has finished computing on `slot(i)`.
    ///
    /// Panic-free on empty slices and `u64::MAX` durations (uses saturating arithmetic throughout).
    pub fn plan(layers: &[LayerWorkload]) -> OdpPipelinePlan {
        if layers.is_empty() {
            return OdpPipelinePlan::default();
        }

        let mut steps = Vec::with_capacity(layers.len());
        let mut slot_free_us = [0u64; 2]; // [BufA, BufB]
        let mut dma_engine_free_us: u64 = 0;
        let mut compute_engine_free_us: u64 = 0;

        let mut serialized_total_us: u64 = 0;
        let mut steady_state_stall_us: u64 = 0;
        let mut prefill_layers: usize = 0;
        let mut decode_layers: usize = 0;

        let mut current_slot = PinPairSlot::BufA;

        for (idx, layer) in layers.iter().enumerate() {
            serialized_total_us = serialized_total_us
                .saturating_add(layer.dma_us)
                .saturating_add(layer.compute_us);

            if layer.precision.is_prefill() {
                prefill_layers = prefill_layers.saturating_add(1);
            } else {
                decode_layers = decode_layers.saturating_add(1);
            }

            let slot_idx = match current_slot {
                PinPairSlot::BufA => 0,
                PinPairSlot::BufB => 1,
            };

            let dma_start_us = dma_engine_free_us.max(slot_free_us[slot_idx]);
            let dma_end_us = dma_start_us.saturating_add(layer.dma_us);
            dma_engine_free_us = dma_end_us;

            let prev_compute_end = compute_engine_free_us;
            let compute_start_us = prev_compute_end.max(dma_end_us);
            let compute_end_us = compute_start_us.saturating_add(layer.compute_us);
            compute_engine_free_us = compute_end_us;
            slot_free_us[slot_idx] = compute_end_us;

            let dma_stall_us = if idx == 0 {
                0
            } else {
                compute_start_us.saturating_sub(prev_compute_end)
            };
            steady_state_stall_us = steady_state_stall_us.saturating_add(dma_stall_us);

            let (prefetch_layer_id, prefetch_slot) = if let Some(next_layer) = layers.get(idx + 1) {
                (Some(next_layer.layer_id), Some(current_slot.toggle()))
            } else {
                (None, None)
            };

            steps.push(LayerScheduleStep {
                layer_id: layer.layer_id,
                precision: layer.precision,
                compute_slot: current_slot,
                prefetch_layer_id,
                prefetch_slot,
                dma_start_us,
                dma_end_us,
                compute_start_us,
                compute_end_us,
                dma_stall_us,
                overlapped_next_dma_us: 0,
            });

            current_slot = current_slot.toggle();
        }

        // Compute exact overlap of layer L+1's DMA interval with layer L's compute interval.
        let mut total_overlapped_dma_us: u64 = 0;
        for i in 0..steps.len().saturating_sub(1) {
            let c_start = steps[i].compute_start_us;
            let c_end = steps[i].compute_end_us;
            let next_d_start = steps[i + 1].dma_start_us;
            let next_d_end = steps[i + 1].dma_end_us;

            let ov_start = c_start.max(next_d_start);
            let ov_end = c_end.min(next_d_end);
            let overlap = ov_end.saturating_sub(ov_start);
            steps[i].overlapped_next_dma_us = overlap;
            total_overlapped_dma_us = total_overlapped_dma_us.saturating_add(overlap);
        }

        let cold_start_dma_us = steps[0].dma_end_us;
        let pipelined_total_us = compute_engine_free_us;

        let speedup_bps = if pipelined_total_us == 0 {
            10_000
        } else {
            let num = (serialized_total_us as u128).saturating_mul(10_000);
            let q = num / (pipelined_total_us as u128);
            if q > u64::MAX as u128 {
                u64::MAX
            } else {
                q as u64
            }
        };

        OdpPipelinePlan {
            steps,
            serialized_total_us,
            pipelined_total_us,
            cold_start_dma_us,
            steady_state_stall_us,
            total_overlapped_dma_us,
            prefill_layers,
            decode_layers,
            speedup_bps,
        }
    }
}

/// Combined result of resolving per-layer KV prefix caches through [`SparseKvPageTable`]
/// and scheduling the resulting NVMe -> VRAM transfers on [`OdpPipelinePlanner`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IntegratedOdpPlan {
    pub pipeline: OdpPipelinePlan,
    pub total_vram_prefix_hits: usize,
    pub total_nvme_prefix_hits: usize,
    pub total_prefix_misses: usize,
    pub total_raw_nvme_chunks: usize,
    pub total_coalesced_nvme_iops: usize,
    pub total_nvme_kv_bytes: u64,
    pub iops_reduction_bps: u32,
}

/// Descriptor for a single layer in an integrated KV-paged ODP prefill/decode pass.
#[derive(Debug, Clone, Copy)]
pub struct LayerKvRequest<'a> {
    pub layer_id: u16,
    pub precision: PrecisionMode,
    pub weight_dma_bytes: u64,
    pub compute_us: u64,
    pub kv_prefix_hashes: &'a [PrefixHash],
}

/// Resolves each layer's KV prefix chain against `pager` (avoiding DMA for zero-copy VRAM hits
/// and coalescing cold NVMe hits into aligned bursts), then plans the double-buffered ODP stream.
pub fn plan_integrated_odp_pass(
    pager: &mut SparseKvPageTable,
    requests: &[LayerKvRequest<'_>],
    nvme_mb_per_s: u64,
) -> IntegratedOdpPlan {
    if requests.is_empty() {
        return IntegratedOdpPlan::default();
    }

    let mut workloads = Vec::with_capacity(requests.len());
    let mut total_vram_prefix_hits: usize = 0;
    let mut total_nvme_prefix_hits: usize = 0;
    let mut total_prefix_misses: usize = 0;
    let mut total_raw_nvme_chunks: usize = 0;
    let mut total_coalesced_nvme_iops: usize = 0;
    let mut total_nvme_kv_bytes: u64 = 0;

    for req in requests {
        let lookup = pager.lookup_prefix_chain(req.kv_prefix_hashes);
        total_vram_prefix_hits = total_vram_prefix_hits.saturating_add(lookup.vram_hits.len());
        total_nvme_prefix_hits = total_nvme_prefix_hits.saturating_add(lookup.nvme_hits.len());
        total_prefix_misses = total_prefix_misses.saturating_add(lookup.misses.len());
        total_raw_nvme_chunks =
            total_raw_nvme_chunks.saturating_add(lookup.nvme_fetch_plan.raw_chunk_reads);
        total_coalesced_nvme_iops =
            total_coalesced_nvme_iops.saturating_add(lookup.nvme_fetch_plan.coalesced_iops);
        total_nvme_kv_bytes =
            total_nvme_kv_bytes.saturating_add(lookup.nvme_fetch_plan.total_bytes);

        let total_dma_bytes = req
            .weight_dma_bytes
            .saturating_add(lookup.nvme_fetch_plan.total_bytes);
        workloads.push(LayerWorkload::from_nvme_bandwidth(
            req.layer_id,
            req.precision,
            total_dma_bytes,
            req.compute_us,
            nvme_mb_per_s,
        ));
    }

    let pipeline = OdpPipelinePlanner::plan(&workloads);
    let iops_saved = total_raw_nvme_chunks.saturating_sub(total_coalesced_nvme_iops);
    let iops_reduction_bps = if total_raw_nvme_chunks == 0 {
        0
    } else {
        (((iops_saved as u128).saturating_mul(10_000)) / (total_raw_nvme_chunks as u128)) as u32
    };

    IntegratedOdpPlan {
        pipeline,
        total_vram_prefix_hits,
        total_nvme_prefix_hits,
        total_prefix_misses,
        total_raw_nvme_chunks,
        total_coalesced_nvme_iops,
        total_nvme_kv_bytes,
        iops_reduction_bps,
    }
}
