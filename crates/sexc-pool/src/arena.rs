// SPDX-License-Identifier: GPL-3.0-only
//! Per-worker PKU-isolated 2 MiB huge-page bump allocator (`HugePageArena`).
//!
//! Each resident compiler worker owns a private `HugePageArena` mapped into a
//! dedicated `GLOBAL_VAS` window protected by the worker's Intel PKU key
//! (`pku_key` in `1..=15`). All AST, HIR, MIR, and codegen scratch allocations
//! are served via O(1) bump-pointer increments. Between crate compilations,
//! [`HugePageArena::reset`] rewinds the bump cursor in O(1) time without
//! freeing individual objects or tearing down page tables.
//!
//! Completed `.rcgu.o` codegen buffers can be tagged via
//! [`HugePageArena::mark_cold_completed`] and inspected through
//! [`HugePageArena::cold_completed_ranges`] so SexOS's Denim compressed-RAM
//! daemon can compress cold object pages while downstream linking waits.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Logical 2 MiB x86_64 huge-page size (`2 * 1024 * 1024` bytes).
pub const HUGE_PAGE_SIZE: usize = 2 * 1024 * 1024;

/// 4 KiB base page size used by Denim page compression.
pub const PAGE_SIZE: usize = 4096;

/// Default cache-line alignment for compiler IR and object buffers.
pub const DEFAULT_ALIGN: usize = 64;

/// Configuration for a worker's [`HugePageArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaConfig {
    /// Logical huge-page stride in `GLOBAL_VAS` (defaults to [`HUGE_PAGE_SIZE`], 2 MiB).
    pub logical_page_size: usize,
    /// Physical backing chunk size allocated per chunk. Equals `logical_page_size`
    /// in production; may be set smaller (e.g. 64 KiB) in host tests while keeping
    /// 2 MiB logical huge-page alignment.
    pub backing_chunk_size: usize,
    /// Maximum number of chunks this arena may commit.
    pub max_chunks: usize,
    /// Base virtual address of this arena in `GLOBAL_VAS` (must be aligned to `logical_page_size`).
    pub base_vaddr: u64,
    /// Intel PKU protection key (`1..=15`) isolating this worker's arena.
    pub pku_key: u8,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        Self {
            logical_page_size: HUGE_PAGE_SIZE,
            backing_chunk_size: HUGE_PAGE_SIZE,
            max_chunks: 256, // 512 MiB default ceiling per worker
            base_vaddr: 0x0000_2000_0000_0000,
            pku_key: 1,
        }
    }
}

impl ArenaConfig {
    /// Host-test friendly configuration keeping 2 MiB logical huge-page geometry
    /// with a smaller backing chunk size (e.g. 64 KiB) so stress tests stay fast.
    pub fn for_host_tests(backing_chunk_size: usize, max_chunks: usize, pku_key: u8) -> Self {
        Self {
            logical_page_size: HUGE_PAGE_SIZE,
            backing_chunk_size,
            max_chunks,
            base_vaddr: 0x0000_2000_0000_0000,
            pku_key,
        }
    }

    /// Validates alignment, power-of-two geometry, and PKU key bounds.
    pub fn validate(&self) -> Result<(), ArenaError> {
        if !self.logical_page_size.is_power_of_two() || self.logical_page_size < PAGE_SIZE {
            return Err(ArenaError::InvalidConfig(
                "logical_page_size must be a power of two >= 4 KiB",
            ));
        }
        if !self.backing_chunk_size.is_power_of_two()
            || self.backing_chunk_size < PAGE_SIZE
            || self.backing_chunk_size > self.logical_page_size
        {
            return Err(ArenaError::InvalidConfig(
                "backing_chunk_size must be a power of two in [4 KiB, logical_page_size]",
            ));
        }
        if self.max_chunks == 0 {
            return Err(ArenaError::InvalidConfig("max_chunks must be > 0"));
        }
        if self.base_vaddr % (self.logical_page_size as u64) != 0 {
            return Err(ArenaError::InvalidConfig(
                "base_vaddr must be aligned to logical_page_size",
            ));
        }
        if self.pku_key == 0 || self.pku_key > 15 {
            return Err(ArenaError::InvalidConfig("pku_key must be in 1..=15"));
        }
        Ok(())
    }
}

/// Errors returned by [`HugePageArena`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    InvalidConfig(&'static str),
    InvalidAlign(usize),
    AllocationTooLarge {
        requested: usize,
        chunk_capacity: usize,
    },
    CapacityExhausted {
        max_chunks: usize,
    },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid arena config: {msg}"),
            Self::InvalidAlign(a) => write!(f, "alignment {a} is not a valid power of two"),
            Self::AllocationTooLarge {
                requested,
                chunk_capacity,
            } => write!(
                f,
                "allocation of {requested} bytes exceeds chunk capacity {chunk_capacity}"
            ),
            Self::CapacityExhausted { max_chunks } => {
                write!(f, "arena exhausted max_chunks={max_chunks}")
            }
        }
    }
}

/// Handle to a bump-allocated region inside a [`HugePageArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaAllocation {
    pub chunk_index: usize,
    pub offset: usize,
    pub len: usize,
    /// Logical `GLOBAL_VAS` address of this allocation.
    pub vaddr: u64,
}

/// Classification of cold completed buffers hinted to Denim compressed RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdObjectTag {
    /// Completed `.rcgu.o` object file waiting for downstream linking.
    RcguObject,
    /// Serialized `.rmeta` staging buffer after publication into `SharedMetaSlab`.
    MetadataStaging,
    /// Completed LLVM bitcode module waiting for ThinLTO/link.
    LlvmBitcode,
}

/// Hint describing a completed, read-mostly buffer eligible for Denim RAM compression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColdRange {
    pub vaddr: u64,
    pub chunk_index: usize,
    pub offset: usize,
    pub len: usize,
    pub tag: ColdObjectTag,
    pub crate_id: u32,
    pub cgu_index: u16,
    pub acked_by_denim: bool,
}

impl ColdRange {
    /// Returns the 4 KiB page-aligned `(start_vaddr, aligned_len)` covering this range
    /// for Denim's `denim::pack` page compressor.
    #[inline]
    pub fn page_aligned_range(&self) -> (u64, usize) {
        let page = PAGE_SIZE as u64;
        let start = self.vaddr & !(page - 1);
        let end = self.vaddr.saturating_add(self.len as u64);
        let aligned_end = (end.saturating_add(page - 1)) & !(page - 1);
        (start, aligned_end.saturating_sub(start) as usize)
    }
}

/// Snapshot of [`HugePageArena`] utilization and lifecycle counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaStats {
    /// Bytes currently live since the last [`HugePageArena::reset`].
    pub live_bytes: usize,
    /// Peak live bytes observed across all compilation cycles.
    pub high_water_mark_bytes: usize,
    /// Total backing bytes currently retained across warm chunks.
    pub committed_backing_bytes: usize,
    /// Number of 2 MiB logical huge-page slots backed by chunks.
    pub logical_huge_pages_mapped: usize,
    /// Number of chunks touched in the current compilation cycle.
    pub active_chunks: usize,
    /// Total chunks currently allocated and kept warm across resets.
    pub total_chunks_allocated: usize,
    /// Cumulative number of bump allocations served.
    pub alloc_count: u64,
    /// Cumulative number of O(1) arena resets performed.
    pub reset_count: u64,
    /// Cumulative number of Denim cold-object hints emitted.
    pub cold_ranges_hinted: u64,
    /// Cumulative bytes hinted to Denim as cold completed buffers.
    pub cold_bytes_hinted: u64,
}

/// Per-worker PKU-isolated 2 MiB huge-page bump allocator.
#[derive(Debug)]
pub struct HugePageArena {
    config: ArenaConfig,
    chunks: Vec<Vec<u8>>,
    /// High-water offset ever handed out in each chunk since allocation.
    /// Bytes at offsets `>= chunk_dirty_end[c]` are guaranteed zeroed from the
    /// initial `vec![0u8; backing_chunk_size]`, eliminating redundant double-zeroing
    /// on first-touch `alloc_zeroed`.
    chunk_dirty_end: Vec<usize>,
    current_chunk: usize,
    current_offset: usize,
    live_bytes: usize,
    high_water_mark_bytes: usize,
    alloc_count: u64,
    reset_count: u64,
    cold_ranges: Vec<ColdRange>,
    /// Index of the first cold range not yet acknowledged by Denim (O(1) ack cursor).
    first_unacked_cold: usize,
    cold_ranges_hinted: u64,
    cold_bytes_hinted: u64,
}

impl HugePageArena {
    /// Creates a new [`HugePageArena`] with 1 warm initial chunk pre-committed.
    pub fn new(config: ArenaConfig) -> Result<Self, ArenaError> {
        config.validate()?;
        let mut chunks = Vec::with_capacity(1);
        chunks.push(vec![0u8; config.backing_chunk_size]);
        let mut chunk_dirty_end = Vec::with_capacity(1);
        chunk_dirty_end.push(0);
        Ok(Self {
            config,
            chunks,
            chunk_dirty_end,
            current_chunk: 0,
            current_offset: 0,
            live_bytes: 0,
            high_water_mark_bytes: 0,
            alloc_count: 0,
            reset_count: 0,
            cold_ranges: Vec::new(),
            first_unacked_cold: 0,
            cold_ranges_hinted: 0,
            cold_bytes_hinted: 0,
        })
    }

    /// Returns the arena's configuration.
    #[inline]
    pub fn config(&self) -> &ArenaConfig {
        &self.config
    }

    /// Returns the Intel PKU protection key (`1..=15`) bound to this arena.
    #[inline]
    pub fn pku_key(&self) -> u8 {
        self.config.pku_key
    }

    /// Returns the 2 MiB-aligned `GLOBAL_VAS` base virtual address.
    #[inline]
    pub fn base_vaddr(&self) -> u64 {
        self.config.base_vaddr
    }

    /// Computes the 2 MiB-aligned `GLOBAL_VAS` virtual address of `chunk_index`.
    #[inline]
    pub fn chunk_base_vaddr(&self, chunk_index: usize) -> u64 {
        self.config.base_vaddr.saturating_add(
            (chunk_index as u64).saturating_mul(self.config.logical_page_size as u64),
        )
    }

    /// Checks whether a freshly reset arena can accommodate `total_bytes` split
    /// into chunk-sized `alloc_raw(_, DEFAULT_ALIGN)` slices without failing.
    #[inline]
    pub(crate) fn can_fit_fresh_bytes(&self, total_bytes: usize) -> bool {
        if total_bytes == 0 {
            return true;
        }
        let chunk_cap = self.config.backing_chunk_size;
        let needed_chunks = total_bytes.div_ceil(chunk_cap);
        needed_chunks <= self.config.max_chunks
    }

    #[inline]
    fn alloc_raw_with_prev_dirty(
        &mut self,
        len: usize,
        align: usize,
    ) -> Result<(ArenaAllocation, usize), ArenaError> {
        let chunk_cap = self.config.backing_chunk_size;
        if !align.is_power_of_two() || align > chunk_cap {
            return Err(ArenaError::InvalidAlign(align));
        }
        if len > chunk_cap {
            return Err(ArenaError::AllocationTooLarge {
                requested: len,
                chunk_capacity: chunk_cap,
            });
        }

        let (chunk_index, offset, padding) = match align_up_checked(self.current_offset, align)
            .and_then(|aligned| aligned.checked_add(len).map(|end| (aligned, end)))
        {
            Some((aligned, end)) if end <= chunk_cap => {
                (self.current_chunk, aligned, aligned - self.current_offset)
            }
            _ => {
                let next_chunk = self.current_chunk + 1;
                if next_chunk >= self.config.max_chunks {
                    return Err(ArenaError::CapacityExhausted {
                        max_chunks: self.config.max_chunks,
                    });
                }
                if next_chunk >= self.chunks.len() {
                    self.chunks.push(vec![0u8; chunk_cap]);
                    self.chunk_dirty_end.push(0);
                }
                self.current_chunk = next_chunk;
                self.current_offset = 0;
                (next_chunk, 0, 0)
            }
        };

        let new_offset = offset + len;
        self.current_offset = new_offset;
        self.live_bytes = self.live_bytes.saturating_add(padding).saturating_add(len);
        if self.live_bytes > self.high_water_mark_bytes {
            self.high_water_mark_bytes = self.live_bytes;
        }
        self.alloc_count = self.alloc_count.saturating_add(1);

        let dirty_slot = &mut self.chunk_dirty_end[chunk_index];
        let prev_dirty = *dirty_slot;
        if new_offset > prev_dirty {
            *dirty_slot = new_offset;
        }

        let vaddr = self.chunk_base_vaddr(chunk_index).saturating_add(offset as u64);
        Ok((
            ArenaAllocation {
                chunk_index,
                offset,
                len,
                vaddr,
            },
            prev_dirty,
        ))
    }

    /// O(1) bump allocation of `len` bytes aligned to `align`.
    #[inline]
    pub fn alloc_raw(&mut self, len: usize, align: usize) -> Result<ArenaAllocation, ArenaError> {
        self.alloc_raw_with_prev_dirty(len, align).map(|(alloc, _)| alloc)
    }

    /// O(1) bump allocation initialized by copying `data`.
    #[inline]
    pub fn alloc_slice(
        &mut self,
        data: &[u8],
        align: usize,
    ) -> Result<ArenaAllocation, ArenaError> {
        let alloc = self.alloc_raw(data.len(), align)?;
        let end = alloc.offset + data.len();
        self.chunks[alloc.chunk_index][alloc.offset..end].copy_from_slice(data);
        Ok(alloc)
    }

    /// O(1) bump allocation guaranteed to be zero-initialized.
    #[inline]
    pub fn alloc_zeroed(
        &mut self,
        len: usize,
        align: usize,
    ) -> Result<ArenaAllocation, ArenaError> {
        let (alloc, prev_dirty) = self.alloc_raw_with_prev_dirty(len, align)?;
        let zero_end = (alloc.offset + len).min(prev_dirty);
        if zero_end > alloc.offset {
            self.chunks[alloc.chunk_index][alloc.offset..zero_end].fill(0);
        }
        Ok(alloc)
    }

    /// Returns a read-only view of a live allocation.
    #[inline]
    pub fn slice(&self, alloc: &ArenaAllocation) -> Option<&[u8]> {
        let chunk = self.chunks.get(alloc.chunk_index)?;
        let end = alloc.offset.checked_add(alloc.len)?;
        chunk.get(alloc.offset..end)
    }

    /// Returns a mutable view of a live allocation.
    #[inline]
    pub fn slice_mut(&mut self, alloc: &ArenaAllocation) -> Option<&mut [u8]> {
        let chunk = self.chunks.get_mut(alloc.chunk_index)?;
        let end = alloc.offset.checked_add(alloc.len)?;
        let slice = chunk.get_mut(alloc.offset..end)?;
        let dirty_slot = &mut self.chunk_dirty_end[alloc.chunk_index];
        if end > *dirty_slot {
            *dirty_slot = end;
        }
        Some(slice)
    }

    /// Records a completed buffer (e.g., `.rcgu.o`) as cold so Denim can compress
    /// its pages in RAM while downstream linking waits.
    #[inline]
    pub fn mark_cold_completed(
        &mut self,
        alloc: ArenaAllocation,
        crate_id: u32,
        cgu_index: u16,
        tag: ColdObjectTag,
    ) -> ColdRange {
        let range = ColdRange {
            vaddr: alloc.vaddr,
            chunk_index: alloc.chunk_index,
            offset: alloc.offset,
            len: alloc.len,
            tag,
            crate_id,
            cgu_index,
            acked_by_denim: false,
        };
        self.cold_ranges.push(range);
        self.cold_ranges_hinted = self.cold_ranges_hinted.saturating_add(1);
        self.cold_bytes_hinted = self.cold_bytes_hinted.saturating_add(alloc.len as u64);
        range
    }

    /// Returns all Denim cold-object hints registered in the current arena epoch.
    #[inline]
    pub fn cold_completed_ranges(&self) -> &[ColdRange] {
        &self.cold_ranges
    }

    /// Marks all pending cold ranges as acknowledged by Denim and returns the
    /// newly acknowledged ranges in O(k) time (where k is newly acked ranges).
    pub fn ack_cold_ranges(&mut self) -> Vec<ColdRange> {
        let total = self.cold_ranges.len();
        if self.first_unacked_cold >= total {
            return Vec::new();
        }
        let pending = total - self.first_unacked_cold;
        let mut acked = Vec::with_capacity(pending);
        for range in &mut self.cold_ranges[self.first_unacked_cold..total] {
            if !range.acked_by_denim {
                range.acked_by_denim = true;
                acked.push(*range);
            }
        }
        self.first_unacked_cold = total;
        acked
    }

    /// O(1) arena reset between crate compilations.
    ///
    /// Rewinds the bump cursor to chunk 0 offset 0 without freeing any
    /// individual objects or unmapping warm huge-page chunks (zero fragmentation,
    /// zero page-table teardown).
    #[inline]
    pub fn reset(&mut self) {
        self.current_chunk = 0;
        self.current_offset = 0;
        self.live_bytes = 0;
        self.cold_ranges.clear();
        self.first_unacked_cold = 0;
        self.reset_count = self.reset_count.saturating_add(1);
    }

    /// Optionally releases excess backing chunks down to `keep_chunks` (at least 1)
    /// when the arena is idle under system memory pressure.
    pub fn shrink_to_chunks(&mut self, keep_chunks: usize) {
        let target = keep_chunks.max(1).max(self.current_chunk + 1);
        if self.chunks.len() > target {
            self.chunks.truncate(target);
            self.chunk_dirty_end.truncate(target);
        }
    }

    /// Returns a snapshot of current arena statistics.
    #[inline]
    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            live_bytes: self.live_bytes,
            high_water_mark_bytes: self.high_water_mark_bytes,
            committed_backing_bytes: self
                .chunks
                .len()
                .saturating_mul(self.config.backing_chunk_size),
            logical_huge_pages_mapped: self.chunks.len(),
            active_chunks: if self.live_bytes == 0 && self.current_chunk == 0 {
                0
            } else {
                self.current_chunk + 1
            },
            total_chunks_allocated: self.chunks.len(),
            alloc_count: self.alloc_count,
            reset_count: self.reset_count,
            cold_ranges_hinted: self.cold_ranges_hinted,
            cold_bytes_hinted: self.cold_bytes_hinted,
        }
    }
}

#[inline]
const fn align_up_checked(value: usize, align: usize) -> Option<usize> {
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_page_alignment_and_chunk_rollover() {
        let cfg = ArenaConfig::for_host_tests(16 * 1024, 8, 3);
        let mut arena = HugePageArena::new(cfg).expect("valid config");
        assert_eq!(arena.pku_key(), 3);
        assert_eq!(arena.base_vaddr() % (HUGE_PAGE_SIZE as u64), 0);

        let a1 = arena.alloc_raw(10_000, DEFAULT_ALIGN).unwrap();
        assert_eq!(a1.chunk_index, 0);
        assert_eq!(a1.offset, 0);
        assert_eq!(a1.vaddr, cfg.base_vaddr);

        // Next 10_000 bytes won't fit in 16 KiB chunk 0 -> rolls into chunk 1
        // which starts at base_vaddr + 2 MiB (logical huge-page boundary).
        let a2 = arena.alloc_raw(10_000, DEFAULT_ALIGN).unwrap();
        assert_eq!(a2.chunk_index, 1);
        assert_eq!(a2.offset, 0);
        assert_eq!(a2.vaddr, cfg.base_vaddr + HUGE_PAGE_SIZE as u64);
        assert_eq!(a2.vaddr % (HUGE_PAGE_SIZE as u64), 0);

        let stats = arena.stats();
        assert_eq!(stats.active_chunks, 2);
        assert_eq!(stats.logical_huge_pages_mapped, 2);
        assert_eq!(stats.live_bytes, 20_000);
        assert_eq!(stats.high_water_mark_bytes, 20_000);
    }

    #[test]
    fn o1_reset_retains_warm_chunks_and_tracks_hwm() {
        let cfg = ArenaConfig::for_host_tests(8 * 1024, 4, 2);
        let mut arena = HugePageArena::new(cfg).unwrap();

        let _ = arena.alloc_slice(&[0xAB; 6000], 64).unwrap();
        let _ = arena.alloc_slice(&[0xCD; 6000], 64).unwrap();
        assert_eq!(arena.stats().total_chunks_allocated, 2);
        assert_eq!(arena.stats().high_water_mark_bytes, 12_000);

        // O(1) reset rewinds cursor, clears live bytes, keeps warm chunks.
        arena.reset();
        let after_reset = arena.stats();
        assert_eq!(after_reset.live_bytes, 0);
        assert_eq!(after_reset.active_chunks, 0);
        assert_eq!(after_reset.total_chunks_allocated, 2);
        assert_eq!(after_reset.high_water_mark_bytes, 12_000);
        assert_eq!(after_reset.reset_count, 1);

        // Re-allocating reuses chunk 0 at offset 0 with zero fragmentation.
        let reused = arena.alloc_slice(&[0xEF; 4096], 64).unwrap();
        assert_eq!(reused.chunk_index, 0);
        assert_eq!(reused.offset, 0);
        assert_eq!(arena.slice(&reused).unwrap(), &[0xEF; 4096]);
    }

    #[test]
    fn denim_cold_object_hints_and_page_alignment() {
        let cfg = ArenaConfig::for_host_tests(32 * 1024, 4, 5);
        let mut arena = HugePageArena::new(cfg).unwrap();

        let _scratch = arena.alloc_raw(128, 64).unwrap();
        let rcgu = arena.alloc_slice(&[0x5A; 5000], 64).unwrap();
        let range = arena.mark_cold_completed(rcgu, 42, 3, ColdObjectTag::RcguObject);

        assert_eq!(arena.cold_completed_ranges().len(), 1);
        assert_eq!(range.crate_id, 42);
        assert_eq!(range.cgu_index, 3);
        assert!(!range.acked_by_denim);

        let (aligned_start, aligned_len) = range.page_aligned_range();
        assert_eq!(aligned_start % (PAGE_SIZE as u64), 0);
        assert_eq!(aligned_len % PAGE_SIZE, 0);
        assert!(aligned_len >= 5000);

        let acked = arena.ack_cold_ranges();
        assert_eq!(acked.len(), 1);
        assert!(arena.cold_completed_ranges()[0].acked_by_denim);
        assert!(arena.ack_cold_ranges().is_empty());

        arena.reset();
        assert!(arena.cold_completed_ranges().is_empty());
        assert_eq!(arena.stats().cold_ranges_hinted, 1);
        assert_eq!(arena.stats().cold_bytes_hinted, 5000);
    }

    #[test]
    fn rejects_invalid_config_and_oversized_alloc() {
        let mut bad = ArenaConfig::default();
        bad.pku_key = 0;
        assert!(matches!(
            HugePageArena::new(bad),
            Err(ArenaError::InvalidConfig(_))
        ));

        let mut bad_base = ArenaConfig::default();
        bad_base.base_vaddr = 0x1000;
        assert!(matches!(
            HugePageArena::new(bad_base),
            Err(ArenaError::InvalidConfig(_))
        ));

        let cfg = ArenaConfig::for_host_tests(4096, 1, 1);
        let mut arena = HugePageArena::new(cfg).unwrap();
        assert!(matches!(
            arena.alloc_raw(8192, 64),
            Err(ArenaError::AllocationTooLarge { .. })
        ));
        let _ = arena.alloc_raw(4096, 64).unwrap();
        assert!(matches!(
            arena.alloc_raw(64, 64),
            Err(ArenaError::CapacityExhausted { max_chunks: 1 })
        ));
    }
}
