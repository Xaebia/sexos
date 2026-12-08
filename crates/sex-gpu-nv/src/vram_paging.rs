// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! 48-bit Per-Client GPU Virtual Address Space (`ClientVas48`) and dynamic
//! 8 GiB GDDR6 VRAM oversubscription & LRU eviction pager (`VramPager`).
//!
//! Each client Protection Domain receives an isolated 48-bit GPU virtual
//! address allocator (`0x1_2000_0000..1 << 38` by default, 64 KiB / 2 MiB
//! aligned with automatic neighbor coalescing). Physical GDDR6 residency is
//! managed globally by [`VramPager`] over [`crate::vram_alloc::VramAllocator`]:
//!
//! - When a new allocation or on-demand promotion exceeds available GDDR6,
//!   [`VramPager`] selects the least-recently-used cold non-pinned resident
//!   buffers, emits `AMPERE_DMA_COPY_B` (`0xC7B5`) `EvictToSysmem` transfer
//!   descriptors, frees their GDDR6 extents, and retries allocation.
//! - Pinned buffers (active display scanout surfaces, channel rings, page
//!   tables) are strictly protected from eviction.
//! - Accessing an evicted buffer via [`VramPager::promote`] migrates it back
//!   into GDDR6 with a `PromoteToVram` `0xC7B5` DMA transfer descriptor.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::vram_alloc::{VramAlloc, VramAllocator, VramError, PAGE_2M, PAGE_64K};

/// NVIDIA Ampere Copy Engine B class (`AMPERE_DMA_COPY_B`, `clc7b5.h`).
pub const AMPERE_DMA_COPY_B: u32 = 0xC7B5;
/// Subchannel index bound to Copy Engine (`AMPERE_DMA_COPY_B`).
pub const SUBC_COPY: u32 = 4;

/// Default base GPU virtual address for per-client 48-bit allocations (`4.5 GiB`).
pub const CLIENT_VAS48_BASE: u64 = 0x1_2000_0000;
/// Default exclusive upper bound for per-client 48-bit allocations (`256 GiB`, `1 << 38`).
pub const CLIENT_VAS48_LIMIT: u64 = 1u64 << 38;
/// Architectural 48-bit GPU virtual address space ceiling (`1 << 48`).
pub const GPU_VA48_MAX: u64 = 1u64 << 48;

/// Default base bus/IOVA address for evicted sysmem backing storage.
pub const DEFAULT_SYSMEM_BASE: u64 = 0x0000_0010_0000_0000;
/// Default capacity of the sysmem eviction backing pool (64 GiB).
pub const DEFAULT_SYSMEM_CAPACITY: u64 = 64 * 1024 * 1024 * 1024;

/// `AMPERE_DMA_COPY_B` (`0xC7B5`) method offsets used when encoding eviction
/// and promotion DMA descriptors.
pub mod c7b5_methods {
    pub const SET_OBJECT: u32 = 0x0000;
    pub const LAUNCH_DMA: u32 = 0x0300;
    pub const OFFSET_IN_UPPER: u32 = 0x0400;
    pub const OFFSET_IN_LOWER: u32 = 0x0404;
    pub const OFFSET_OUT_UPPER: u32 = 0x0408;
    pub const OFFSET_OUT_LOWER: u32 = 0x040C;
    pub const PITCH_IN: u32 = 0x0410;
    pub const PITCH_OUT: u32 = 0x0414;
    pub const LINE_LENGTH_IN: u32 = 0x0418;
    pub const LINE_COUNT: u32 = 0x041C;

    /// `LAUNCH_DMA` flags: `DATA_TRANSFER_TYPE_NON_PIPELINED` (2),
    /// `FLUSH_ENABLE` (1 << 2), `SRC_MEMORY_LAYOUT_PITCH` (1 << 7),
    /// `DST_MEMORY_LAYOUT_PITCH` (1 << 8).
    pub const LAUNCH_DMA_PITCH_LINEAR: u32 = 0x0000_0186;
}

/// Unique identifier for a paged buffer managed by [`VramPager`].
pub type BufferId = u64;

/// Errors returned by [`ClientVas48`] and [`VramPager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagingError {
    /// Virtual address range is empty, misaligned to 64 KiB, or exceeds 48 bits.
    InvalidVasRange,
    /// Requested size is zero or overflows on page alignment.
    InvalidSize,
    /// Requested alignment is not a power of two or is smaller than 64 KiB.
    InvalidAlignment,
    /// Client 48-bit virtual address space has no free range large enough.
    VasOutOfSpace {
        requested: u64,
        alignment: u64,
        free_bytes: u64,
    },
    /// No virtual mapping exists at the requested GPU virtual address.
    MappingNotFound { gpu_va: u64 },
    /// Buffer ID does not exist in the pager.
    BufferNotFound { buffer_id: BufferId },
    /// Physical GDDR6 VRAM cannot satisfy the allocation even after evicting
    /// all cold non-pinned buffers (e.g. pinned buffers fill VRAM or single
    /// request exceeds total heap capacity).
    OutOfVram {
        requested: u64,
        alignment: u64,
        pinned_bytes: u64,
        free_bytes: u64,
    },
    /// System-memory eviction backing pool is exhausted.
    OutOfSysmem { requested: u64, free_bytes: u64 },
    /// Underlying physical VRAM allocator returned an unexpected error.
    Vram(VramError),
}

impl From<VramError> for PagingError {
    fn from(err: VramError) -> Self {
        Self::Vram(err)
    }
}

/// Checked power-of-two upward alignment. Returns `None` on overflow.
#[inline]
const fn checked_align_up(value: u64, align: u64) -> Option<u64> {
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Access/residency flags attached to a [`ClientVas48`] virtual mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VasMapFlags {
    pub read: bool,
    pub write: bool,
    pub cached: bool,
}

impl VasMapFlags {
    pub const READ_ONLY: Self = Self {
        read: true,
        write: false,
        cached: true,
    };
    pub const READ_WRITE: Self = Self {
        read: true,
        write: true,
        cached: true,
    };
}

/// A live virtual address mapping inside a client's 48-bit GPU VAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VasMapping {
    /// 64 KiB or 2 MiB aligned 48-bit GPU virtual address.
    pub gpu_va: u64,
    /// Virtual length in bytes (rounded up to at least 64 KiB).
    pub size: u64,
    /// Power-of-two alignment applied (`PAGE_64K`, `PAGE_2M`, or larger).
    pub alignment: u64,
    /// Associated paged buffer ID (or 0 for raw external mappings).
    pub buffer_id: BufferId,
    /// Owning client Protection Domain ID.
    pub owner_pd: u32,
    /// Access flags.
    pub flags: VasMapFlags,
}

impl VasMapping {
    /// Exclusive end GPU virtual address (`gpu_va + size`).
    pub const fn end(&self) -> u64 {
        self.gpu_va + self.size
    }

    /// Returns `true` if `addr` lies within `[gpu_va, gpu_va + size)`.
    pub const fn contains(&self, addr: u64) -> bool {
        addr >= self.gpu_va && addr < self.end()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreeRange {
    start: u64,
    size: u64,
}

impl FreeRange {
    const fn end(self) -> u64 {
        self.start + self.size
    }
}

/// Per-client 48-bit GPU virtual address allocator (`0x1_2000_0000..1 << 38`).
///
/// Allocates 64 KiB or 2 MiB aligned ranges using deterministic best-fit
/// selection and automatically coalesces adjacent free ranges on `unmap`.
pub struct ClientVas48 {
    owner_pd: u32,
    base: u64,
    limit: u64,
    free_bytes: u64,
    mapped_bytes: u64,
    /// Address-ordered, non-overlapping, maximally coalesced free ranges.
    free_ranges: Vec<FreeRange>,
    /// Live mappings keyed by starting GPU VA.
    mappings: BTreeMap<u64, VasMapping>,
}

impl ClientVas48 {
    /// Create a per-client 48-bit GPU VAS over the default window
    /// `[0x1_2000_0000, 1 << 38)`.
    pub fn new(owner_pd: u32) -> Self {
        Self::with_range(owner_pd, CLIENT_VAS48_BASE, CLIENT_VAS48_LIMIT)
            .expect("default ClientVas48 range is valid")
    }

    /// Create a per-client 48-bit GPU VAS over a custom `[base, limit)` window.
    ///
    /// Both `base` and `limit` must be 64 KiB aligned, `base < limit`, and
    /// `limit <= (1 << 48)`.
    pub fn with_range(owner_pd: u32, base: u64, limit: u64) -> Result<Self, PagingError> {
        if base >= limit || limit > GPU_VA48_MAX || base % PAGE_64K != 0 || limit % PAGE_64K != 0 {
            return Err(PagingError::InvalidVasRange);
        }
        let total = limit - base;
        Ok(Self {
            owner_pd,
            base,
            limit,
            free_bytes: total,
            mapped_bytes: 0,
            free_ranges: vec![FreeRange {
                start: base,
                size: total,
            }],
            mappings: BTreeMap::new(),
        })
    }

    /// Owning client Protection Domain ID.
    pub const fn owner_pd(&self) -> u32 {
        self.owner_pd
    }

    /// Inclusive start of this VAS window.
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Exclusive upper bound of this VAS window.
    pub const fn limit(&self) -> u64 {
        self.limit
    }

    /// Total unmapped virtual bytes remaining.
    pub const fn free_bytes(&self) -> u64 {
        self.free_bytes
    }

    /// Total mapped virtual bytes currently live.
    pub const fn mapped_bytes(&self) -> u64 {
        self.mapped_bytes
    }

    /// Number of disjoint free VA ranges (1 when fully coalesced).
    pub fn free_range_count(&self) -> usize {
        self.free_ranges.len()
    }

    /// Number of live virtual mappings.
    pub fn mapping_count(&self) -> usize {
        self.mappings.len()
    }

    /// Allocate and map a GPU virtual address range of `size` bytes (rounded up
    /// to [`PAGE_64K`]) aligned to `alignment` (power of two, at least
    /// [`PAGE_64K`], e.g. [`PAGE_64K`] or [`PAGE_2M`]).
    pub fn map(
        &mut self,
        size: u64,
        alignment: u64,
        buffer_id: BufferId,
        flags: VasMapFlags,
    ) -> Result<VasMapping, PagingError> {
        if size == 0 {
            return Err(PagingError::InvalidSize);
        }
        if alignment < PAGE_64K || !alignment.is_power_of_two() {
            return Err(PagingError::InvalidAlignment);
        }
        let aligned_size = checked_align_up(size, PAGE_64K).ok_or(PagingError::InvalidSize)?;

        let mut best: Option<(usize, u64, u64)> = None;
        for (idx, range) in self.free_ranges.iter().enumerate() {
            if range.size < aligned_size {
                continue;
            }
            let Some(addr) = checked_align_up(range.start, alignment) else {
                continue;
            };
            let Some(end) = addr.checked_add(aligned_size) else {
                continue;
            };
            if end > range.end() {
                continue;
            }
            let is_better = match best {
                None => true,
                Some((_, _, best_size)) => range.size < best_size,
            };
            if is_better {
                best = Some((idx, addr, range.size));
                if range.size == aligned_size {
                    break;
                }
            }
        }

        let Some((best_idx, gpu_va, _)) = best else {
            return Err(PagingError::VasOutOfSpace {
                requested: aligned_size,
                alignment,
                free_bytes: self.free_bytes,
            });
        };

        let range = self.free_ranges[best_idx];
        let alloc_end = gpu_va + aligned_size;
        let prefix = gpu_va - range.start;
        let suffix = range.end() - alloc_end;

        match (prefix > 0, suffix > 0) {
            (false, false) => {
                self.free_ranges.remove(best_idx);
            }
            (true, false) => {
                self.free_ranges[best_idx] = FreeRange {
                    start: range.start,
                    size: prefix,
                };
            }
            (false, true) => {
                self.free_ranges[best_idx] = FreeRange {
                    start: alloc_end,
                    size: suffix,
                };
            }
            (true, true) => {
                self.free_ranges[best_idx] = FreeRange {
                    start: range.start,
                    size: prefix,
                };
                self.free_ranges.insert(
                    best_idx + 1,
                    FreeRange {
                        start: alloc_end,
                        size: suffix,
                    },
                );
            }
        }

        let mapping = VasMapping {
            gpu_va,
            size: aligned_size,
            alignment,
            buffer_id,
            owner_pd: self.owner_pd,
            flags,
        };
        let prev = self.mappings.insert(gpu_va, mapping);
        debug_assert!(prev.is_none(), "VAS mapping overlapped existing entry");

        self.mapped_bytes += aligned_size;
        self.free_bytes -= aligned_size;
        Ok(mapping)
    }

    /// Unmap a live mapping by its exact starting `gpu_va` and coalesce its
    /// virtual range with adjacent free ranges.
    pub fn unmap(&mut self, gpu_va: u64) -> Result<VasMapping, PagingError> {
        let mapping = self
            .mappings
            .remove(&gpu_va)
            .ok_or(PagingError::MappingNotFound { gpu_va })?;

        self.mapped_bytes -= mapping.size;
        self.free_bytes += mapping.size;
        self.insert_free_and_coalesce(mapping.gpu_va, mapping.size);
        Ok(mapping)
    }

    /// Look up the live mapping containing `gpu_va` (supports both base and
    /// interior addresses within `[mapping.gpu_va, mapping.end())`).
    pub fn lookup(&self, gpu_va: u64) -> Option<VasMapping> {
        self.mappings
            .range(..=gpu_va)
            .next_back()
            .and_then(|(_, m)| m.contains(gpu_va).then_some(*m))
    }

    /// Look up a live mapping by its exact starting `gpu_va`.
    pub fn lookup_exact(&self, gpu_va: u64) -> Option<VasMapping> {
        self.mappings.get(&gpu_va).copied()
    }

    /// Unmap every live mapping in this VAS and reset to a single coalesced
    /// free range. Returns the number of unmapped entries.
    pub fn clear(&mut self) -> usize {
        let count = self.mappings.len();
        self.mappings.clear();
        let total = self.limit - self.base;
        self.mapped_bytes = 0;
        self.free_bytes = total;
        self.free_ranges.clear();
        self.free_ranges.push(FreeRange {
            start: self.base,
            size: total,
        });
        count
    }

    fn insert_free_and_coalesce(&mut self, start: u64, size: u64) {
        let pos = self.free_ranges.partition_point(|r| r.start < start);
        let merge_left = pos > 0 && self.free_ranges[pos - 1].end() == start;
        let merge_right = pos < self.free_ranges.len() && start + size == self.free_ranges[pos].start;

        match (merge_left, merge_right) {
            (true, true) => {
                let right_size = self.free_ranges[pos].size;
                self.free_ranges[pos - 1].size += size + right_size;
                self.free_ranges.remove(pos);
            }
            (true, false) => {
                self.free_ranges[pos - 1].size += size;
            }
            (false, true) => {
                self.free_ranges[pos].start = start;
                self.free_ranges[pos].size += size;
            }
            (false, false) => {
                self.free_ranges.insert(pos, FreeRange { start, size });
            }
        }
    }
}

/// Direction of an `AMPERE_DMA_COPY_B` (`0xC7B5`) paging DMA transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaTransferKind {
    /// Evict cold GDDR6 buffer contents to host coherent sysmem backing.
    EvictToSysmem,
    /// Promote previously evicted buffer contents from sysmem back to GDDR6.
    PromoteToVram,
}

/// Hardware copy-engine transfer descriptor emitted by [`VramPager`] whenever
/// a buffer is evicted to sysmem or promoted back to GDDR6 VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaTransferDescriptor {
    /// NVIDIA copy engine class (`AMPERE_DMA_COPY_B` = `0xC7B5`).
    pub engine_class: u32,
    /// Eviction (`EvictToSysmem`) or promotion (`PromoteToVram`).
    pub kind: DmaTransferKind,
    /// Paged buffer ID being migrated.
    pub buffer_id: BufferId,
    /// Owning client Protection Domain ID.
    pub owner_pd: u32,
    /// Source physical/IOVA address (VRAM for eviction, sysmem for promotion).
    pub src_addr: u64,
    /// Destination physical/IOVA address (sysmem for eviction, VRAM for promotion).
    pub dst_addr: u64,
    /// Transfer length in bytes.
    pub size: u64,
    /// Monotonic paging fence sequence number for ordering DMA before reuse.
    pub fence_value: u64,
}

impl DmaTransferDescriptor {
    /// Encode a pushbuffer method header (`INCR`) for `SUBC_COPY`.
    const fn method_inc(method: u32, count: u32) -> u32 {
        (2u32 << 29) | ((count & 0x1FFF) << 16) | ((SUBC_COPY & 0x7) << 13) | ((method >> 2) & 0xFFF)
    }

    /// Encode this transfer into a 14-dword `AMPERE_DMA_COPY_B` (`0xC7B5`)
    /// pushbuffer method packet ready for submission to the copy engine.
    ///
    /// Returns `None` if `size` exceeds the 32-bit `LINE_LENGTH_IN` limit
    /// (callers chunk >4 GiB transfers into multiple 2 GiB spans if needed).
    pub const fn encode_c7b5_methods(&self) -> Option<[u32; 14]> {
        if self.size == 0 || self.size > u32::MAX as u64 {
            return None;
        }
        let len = self.size as u32;
        Some([
            Self::method_inc(c7b5_methods::SET_OBJECT, 1),
            self.engine_class,
            Self::method_inc(c7b5_methods::OFFSET_IN_UPPER, 8),
            (self.src_addr >> 32) as u32,
            self.src_addr as u32,
            (self.dst_addr >> 32) as u32,
            self.dst_addr as u32,
            len, // PITCH_IN
            len, // PITCH_OUT
            len, // LINE_LENGTH_IN
            1,   // LINE_COUNT
            Self::method_inc(c7b5_methods::LAUNCH_DMA, 1),
            c7b5_methods::LAUNCH_DMA_PITCH_LINEAR,
            0,   // NOP padding for 8-byte alignment
        ])
    }
}

/// Residency location of a buffer tracked by [`VramPager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidencyState {
    /// Currently resident in physical GDDR6 VRAM at `vram_addr`.
    Resident { vram_addr: u64 },
    /// Currently evicted to host sysmem backing at `sysmem_addr`.
    Evicted { sysmem_addr: u64 },
}

/// Public snapshot of a tracked buffer's residency and LRU metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferResidency {
    pub buffer_id: BufferId,
    pub owner_pd: u32,
    pub size: u64,
    pub alignment: u64,
    pub pinned: bool,
    pub state: ResidencyState,
    pub last_used_tick: u64,
}

/// Residency and migration telemetry tracked by [`VramPager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PagingStats {
    /// Total bytes currently resident in physical GDDR6 VRAM.
    pub resident_bytes: u64,
    /// Total bytes currently evicted to host sysmem backing.
    pub evicted_bytes: u64,
    /// Cumulative number of `EvictToSysmem` migrations executed.
    pub eviction_count: u64,
    /// Cumulative number of `PromoteToVram` migrations executed.
    pub promotion_count: u64,
    /// Subset of `resident_bytes` locked against eviction (e.g. scanout).
    pub pinned_bytes: u64,
}

/// Result returned by [`VramPager::alloc_buffer`] and [`VramPager::promote`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PagingResult {
    /// Managed buffer identifier.
    pub buffer_id: BufferId,
    /// Physical GDDR6 VRAM address where the buffer is now resident.
    pub vram_addr: u64,
    /// Allocated byte size (aligned to at least 4 KiB).
    pub size: u64,
    /// Ordered list of `AMPERE_DMA_COPY_B` (`0xC7B5`) DMA transfers emitted to
    /// satisfy this operation (any `EvictToSysmem` followed by `PromoteToVram`).
    pub dma_transfers: Vec<DmaTransferDescriptor>,
}

/// Summary returned by [`VramPager::free_owner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PagerReclaimSummary {
    pub owner_pd: u32,
    pub freed_buffers: usize,
    pub freed_resident_bytes: u64,
    pub freed_evicted_bytes: u64,
}

/// Simple coalescing sysmem address allocator for evicted buffer backing.
struct SysmemBackingPool {
    free_bytes: u64,
    free_ranges: Vec<FreeRange>,
}

impl SysmemBackingPool {
    fn new(base: u64, capacity: u64) -> Self {
        Self {
            free_bytes: capacity,
            free_ranges: vec![FreeRange {
                start: base,
                size: capacity,
            }],
        }
    }

    fn alloc(&mut self, size: u64) -> Result<u64, PagingError> {
        let mut best: Option<(usize, u64)> = None;
        for (idx, r) in self.free_ranges.iter().enumerate() {
            if r.size < size {
                continue;
            }
            let is_better = match best {
                None => true,
                Some((_, best_size)) => r.size < best_size,
            };
            if is_better {
                best = Some((idx, r.size));
                if r.size == size {
                    break;
                }
            }
        }
        let Some((idx, _)) = best else {
            return Err(PagingError::OutOfSysmem {
                requested: size,
                free_bytes: self.free_bytes,
            });
        };
        let range = self.free_ranges[idx];
        let addr = range.start;
        if range.size == size {
            self.free_ranges.remove(idx);
        } else {
            self.free_ranges[idx] = FreeRange {
                start: range.start + size,
                size: range.size - size,
            };
        }
        self.free_bytes -= size;
        Ok(addr)
    }

    fn free(&mut self, start: u64, size: u64) {
        self.free_bytes += size;
        let pos = self.free_ranges.partition_point(|r| r.start < start);
        let merge_left = pos > 0 && self.free_ranges[pos - 1].end() == start;
        let merge_right = pos < self.free_ranges.len() && start + size == self.free_ranges[pos].start;

        match (merge_left, merge_right) {
            (true, true) => {
                let right_size = self.free_ranges[pos].size;
                self.free_ranges[pos - 1].size += size + right_size;
                self.free_ranges.remove(pos);
            }
            (true, false) => {
                self.free_ranges[pos - 1].size += size;
            }
            (false, true) => {
                self.free_ranges[pos].start = start;
                self.free_ranges[pos].size += size;
            }
            (false, false) => {
                self.free_ranges.insert(pos, FreeRange { start, size });
            }
        }
    }
}

struct BufferRecord {
    owner_pd: u32,
    size: u64,
    alignment: u64,
    pinned: bool,
    state: ResidencyState,
    last_used_tick: u64,
}

/// Dynamic GDDR6 VRAM residency manager with automatic LRU oversubscription,
/// eviction to sysmem, and on-demand promotion back to GDDR6.
///
/// Wraps a physical [`VramAllocator`] (e.g. the RTX 3070 8 GiB GDDR6 heap) and
/// emits `AMPERE_DMA_COPY_B` (`0xC7B5`) [`DmaTransferDescriptor`] records for
/// every migration.
pub struct VramPager {
    vram: VramAllocator,
    sysmem: SysmemBackingPool,
    buffers: BTreeMap<BufferId, BufferRecord>,
    next_buffer_id: BufferId,
    lru_clock: u64,
    dma_fence: u64,
    stats: PagingStats,
    pending_dma: Vec<DmaTransferDescriptor>,
}

impl VramPager {
    /// Create a new [`VramPager`] over `vram` using the default 64 GiB sysmem
    /// eviction backing pool.
    pub fn new(vram: VramAllocator) -> Self {
        Self::with_sysmem_pool(vram, DEFAULT_SYSMEM_BASE, DEFAULT_SYSMEM_CAPACITY)
    }

    /// Create a new [`VramPager`] with an explicit sysmem backing window.
    pub fn with_sysmem_pool(vram: VramAllocator, sysmem_base: u64, sysmem_capacity: u64) -> Self {
        Self {
            vram,
            sysmem: SysmemBackingPool::new(sysmem_base, sysmem_capacity),
            buffers: BTreeMap::new(),
            next_buffer_id: 1,
            lru_clock: 0,
            dma_fence: 0,
            stats: PagingStats::default(),
            pending_dma: Vec::new(),
        }
    }

    /// Current paging and residency telemetry.
    pub const fn stats(&self) -> PagingStats {
        self.stats
    }

    /// Read-only access to the underlying physical GDDR6 [`VramAllocator`].
    pub const fn vram(&self) -> &VramAllocator {
        &self.vram
    }

    /// Pending `AMPERE_DMA_COPY_B` (`0xC7B5`) descriptors accumulated since the
    /// last [`Self::drain_dma_transfers`] call.
    pub fn pending_dma_transfers(&self) -> &[DmaTransferDescriptor] {
        &self.pending_dma
    }

    /// Drain all queued `AMPERE_DMA_COPY_B` (`0xC7B5`) descriptors in execution order.
    pub fn drain_dma_transfers(&mut self) -> Vec<DmaTransferDescriptor> {
        core::mem::take(&mut self.pending_dma)
    }

    /// Look up current residency and metadata for `buffer_id`.
    pub fn buffer_info(&self, buffer_id: BufferId) -> Option<BufferResidency> {
        self.buffers.get(&buffer_id).map(|b| BufferResidency {
            buffer_id,
            owner_pd: b.owner_pd,
            size: b.size,
            alignment: b.alignment,
            pinned: b.pinned,
            state: b.state,
            last_used_tick: b.last_used_tick,
        })
    }

    /// Number of tracked buffers (resident + evicted).
    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    /// Mark `buffer_id` as recently used in the LRU tracker.
    pub fn touch(&mut self, buffer_id: BufferId) -> Result<u64, PagingError> {
        let tick = self.next_tick();
        let rec = self
            .buffers
            .get_mut(&buffer_id)
            .ok_or(PagingError::BufferNotFound { buffer_id })?;
        rec.last_used_tick = tick;
        Ok(tick)
    }

    /// Allocate a new buffer in GDDR6 VRAM for `owner_pd`.
    ///
    /// If free GDDR6 is insufficient, automatically evicts cold non-pinned
    /// buffers in strict LRU order, emitting `AMPERE_DMA_COPY_B` (`0xC7B5`)
    /// `EvictToSysmem` descriptors until the allocation succeeds.
    pub fn alloc_buffer(
        &mut self,
        size: u64,
        alignment: u64,
        owner_pd: u32,
        pinned: bool,
    ) -> Result<PagingResult, PagingError> {
        let (alloc, transfers) = self.alloc_vram_with_eviction(size, alignment, owner_pd, None)?;
        let buffer_id = self.next_buffer_id;
        self.next_buffer_id += 1;
        let tick = self.next_tick();

        self.buffers.insert(
            buffer_id,
            BufferRecord {
                owner_pd,
                size: alloc.size,
                alignment: alloc.alignment,
                pinned,
                state: ResidencyState::Resident {
                    vram_addr: alloc.addr,
                },
                last_used_tick: tick,
            },
        );

        self.stats.resident_bytes += alloc.size;
        if pinned {
            self.stats.pinned_bytes += alloc.size;
        }

        Ok(PagingResult {
            buffer_id,
            vram_addr: alloc.addr,
            size: alloc.size,
            dma_transfers: transfers,
        })
    }

    /// Ensure `buffer_id` is resident in physical GDDR6 VRAM.
    ///
    /// - If already resident, updates its LRU timestamp and returns immediately
    ///   with zero DMA transfers.
    /// - If evicted, allocates GDDR6 space (evicting cold non-pinned buffers as
    ///   needed), emits a `PromoteToVram` `0xC7B5` DMA transfer descriptor,
    ///   releases the sysmem backing slot, and returns the new GDDR6 address.
    pub fn promote(&mut self, buffer_id: BufferId) -> Result<PagingResult, PagingError> {
        let (owner_pd, size, alignment, current_state) = {
            let rec = self
                .buffers
                .get(&buffer_id)
                .ok_or(PagingError::BufferNotFound { buffer_id })?;
            (rec.owner_pd, rec.size, rec.alignment, rec.state)
        };

        match current_state {
            ResidencyState::Resident { vram_addr } => {
                self.touch(buffer_id)?;
                Ok(PagingResult {
                    buffer_id,
                    vram_addr,
                    size,
                    dma_transfers: Vec::new(),
                })
            }
            ResidencyState::Evicted { sysmem_addr } => {
                let (alloc, mut transfers) =
                    self.alloc_vram_with_eviction(size, alignment, owner_pd, Some(buffer_id))?;

                let fence_value = self.next_fence();
                let desc = DmaTransferDescriptor {
                    engine_class: AMPERE_DMA_COPY_B,
                    kind: DmaTransferKind::PromoteToVram,
                    buffer_id,
                    owner_pd,
                    src_addr: sysmem_addr,
                    dst_addr: alloc.addr,
                    size,
                    fence_value,
                };
                self.pending_dma.push(desc);
                transfers.push(desc);

                self.sysmem.free(sysmem_addr, size);
                let tick = self.next_tick();
                let rec = self.buffers.get_mut(&buffer_id).expect("buffer exists");
                rec.state = ResidencyState::Resident {
                    vram_addr: alloc.addr,
                };
                rec.last_used_tick = tick;

                self.stats.evicted_bytes -= size;
                self.stats.resident_bytes += size;
                self.stats.promotion_count += 1;

                Ok(PagingResult {
                    buffer_id,
                    vram_addr: alloc.addr,
                    size,
                    dma_transfers: transfers,
                })
            }
        }
    }

    /// Pin a buffer so it can never be evicted (e.g., active display scanout).
    /// If the buffer is currently evicted, promotes it to GDDR6 first.
    pub fn pin(&mut self, buffer_id: BufferId) -> Result<PagingResult, PagingError> {
        let already_pinned = self
            .buffers
            .get(&buffer_id)
            .ok_or(PagingError::BufferNotFound { buffer_id })?
            .pinned;

        let result = self.promote(buffer_id)?;
        if !already_pinned {
            let rec = self.buffers.get_mut(&buffer_id).expect("buffer exists");
            rec.pinned = true;
            self.stats.pinned_bytes += rec.size;
        }
        Ok(result)
    }

    /// Unpin a buffer, allowing future LRU eviction under VRAM pressure.
    pub fn unpin(&mut self, buffer_id: BufferId) -> Result<(), PagingError> {
        let rec = self
            .buffers
            .get_mut(&buffer_id)
            .ok_or(PagingError::BufferNotFound { buffer_id })?;
        if rec.pinned {
            rec.pinned = false;
            self.stats.pinned_bytes -= rec.size;
        }
        Ok(())
    }

    /// Free a tracked buffer, releasing its GDDR6 VRAM or sysmem backing.
    pub fn free_buffer(&mut self, buffer_id: BufferId) -> Result<BufferResidency, PagingError> {
        let rec = self
            .buffers
            .remove(&buffer_id)
            .ok_or(PagingError::BufferNotFound { buffer_id })?;

        match rec.state {
            ResidencyState::Resident { vram_addr } => {
                self.vram.free(vram_addr)?;
                self.stats.resident_bytes -= rec.size;
                if rec.pinned {
                    self.stats.pinned_bytes -= rec.size;
                }
            }
            ResidencyState::Evicted { sysmem_addr } => {
                self.sysmem.free(sysmem_addr, rec.size);
                self.stats.evicted_bytes -= rec.size;
            }
        }

        Ok(BufferResidency {
            buffer_id,
            owner_pd: rec.owner_pd,
            size: rec.size,
            alignment: rec.alignment,
            pinned: rec.pinned,
            state: rec.state,
            last_used_tick: rec.last_used_tick,
        })
    }

    /// Reclaim all resident and evicted buffers owned by `owner_pd`.
    pub fn free_owner(&mut self, owner_pd: u32) -> PagerReclaimSummary {
        let ids: Vec<BufferId> = self
            .buffers
            .iter()
            .filter_map(|(&id, rec)| (rec.owner_pd == owner_pd).then_some(id))
            .collect();

        let mut summary = PagerReclaimSummary {
            owner_pd,
            freed_buffers: ids.len(),
            freed_resident_bytes: 0,
            freed_evicted_bytes: 0,
        };

        for id in ids {
            if let Ok(info) = self.free_buffer(id) {
                match info.state {
                    ResidencyState::Resident { .. } => summary.freed_resident_bytes += info.size,
                    ResidencyState::Evicted { .. } => summary.freed_evicted_bytes += info.size,
                }
            }
        }

        summary
    }

    fn alloc_vram_with_eviction(
        &mut self,
        size: u64,
        alignment: u64,
        owner_pd: u32,
        exclude_id: Option<BufferId>,
    ) -> Result<(VramAlloc, Vec<DmaTransferDescriptor>), PagingError> {
        let mut emitted = Vec::new();
        loop {
            match self.vram.alloc(size, alignment, owner_pd) {
                Ok(alloc) => return Ok((alloc, emitted)),
                Err(VramError::OutOfMemory {
                    requested,
                    alignment: eff_align,
                    free_bytes,
                    ..
                }) => {
                    let Some(victim_id) = self.select_lru_victim(exclude_id) else {
                        return Err(PagingError::OutOfVram {
                            requested,
                            alignment: eff_align,
                            pinned_bytes: self.stats.pinned_bytes,
                            free_bytes,
                        });
                    };
                    let desc = self.evict_buffer(victim_id)?;
                    emitted.push(desc);
                }
                Err(VramError::InvalidSize) => return Err(PagingError::InvalidSize),
                Err(VramError::InvalidAlignment) => return Err(PagingError::InvalidAlignment),
                Err(other) => return Err(PagingError::Vram(other)),
            }
        }
    }

    fn select_lru_victim(&self, exclude_id: Option<BufferId>) -> Option<BufferId> {
        self.buffers
            .iter()
            .filter(|(&id, rec)| {
                Some(id) != exclude_id
                    && !rec.pinned
                    && matches!(rec.state, ResidencyState::Resident { .. })
            })
            .min_by_key(|(&id, rec)| (rec.last_used_tick, id))
            .map(|(&id, _)| id)
    }

    fn evict_buffer(&mut self, victim_id: BufferId) -> Result<DmaTransferDescriptor, PagingError> {
        let (owner_pd, size, vram_addr) = {
            let rec = self
                .buffers
                .get(&victim_id)
                .ok_or(PagingError::BufferNotFound {
                    buffer_id: victim_id,
                })?;
            match rec.state {
                ResidencyState::Resident { vram_addr } => (rec.owner_pd, rec.size, vram_addr),
                ResidencyState::Evicted { .. } => {
                    return Err(PagingError::BufferNotFound {
                        buffer_id: victim_id,
                    });
                }
            }
        };

        let sysmem_addr = self.sysmem.alloc(size)?;
        self.vram.free(vram_addr)?;

        let fence_value = self.next_fence();
        let desc = DmaTransferDescriptor {
            engine_class: AMPERE_DMA_COPY_B,
            kind: DmaTransferKind::EvictToSysmem,
            buffer_id: victim_id,
            owner_pd,
            src_addr: vram_addr,
            dst_addr: sysmem_addr,
            size,
            fence_value,
        };
        self.pending_dma.push(desc);

        let rec = self.buffers.get_mut(&victim_id).expect("victim exists");
        rec.state = ResidencyState::Evicted { sysmem_addr };

        self.stats.resident_bytes -= size;
        self.stats.evicted_bytes += size;
        self.stats.eviction_count += 1;

        Ok(desc)
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.lru_clock += 1;
        self.lru_clock
    }

    #[inline]
    fn next_fence(&mut self) -> u64 {
        self.dma_fence += 1;
        self.dma_fence
    }
}

/// Convenience alias for [`PAGE_2M`] so callers can import page alignments directly.
pub const VAS_ALIGN_2M: u64 = PAGE_2M;
/// Convenience alias for [`PAGE_64K`] so callers can import page alignments directly.
pub const VAS_ALIGN_64K: u64 = PAGE_64K;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram_alloc::RTX_3070_VRAM_BYTES;

    #[test]
    fn client_vas48_maps_64k_and_2m_and_coalesces() {
        let mut vas = ClientVas48::new(7);
        assert_eq!(vas.base(), CLIENT_VAS48_BASE);
        assert_eq!(vas.limit(), CLIENT_VAS48_LIMIT);
        assert_eq!(vas.free_range_count(), 1);

        let m1 = vas.map(PAGE_64K, PAGE_64K, 1, VasMapFlags::READ_WRITE).unwrap();
        let m2 = vas.map(PAGE_2M, PAGE_2M, 2, VasMapFlags::READ_ONLY).unwrap();
        let m3 = vas.map(128 * 1024, PAGE_64K, 3, VasMapFlags::READ_WRITE).unwrap();

        assert_eq!(m1.gpu_va % PAGE_64K, 0);
        assert_eq!(m2.gpu_va % PAGE_2M, 0);
        assert_eq!(m3.gpu_va % PAGE_64K, 0);
        assert!(m1.gpu_va >= CLIENT_VAS48_BASE && m2.end() <= CLIENT_VAS48_LIMIT);

        // Interior lookup works.
        assert_eq!(vas.lookup(m2.gpu_va + 4096), Some(m2));
        assert_eq!(vas.lookup_exact(m2.gpu_va + 4096), None);
        assert_eq!(vas.lookup_exact(m2.gpu_va), Some(m2));

        // Unmap all and verify full coalescing back to 1 free range.
        vas.unmap(m2.gpu_va).unwrap();
        vas.unmap(m1.gpu_va).unwrap();
        vas.unmap(m3.gpu_va).unwrap();
        assert_eq!(vas.mapped_bytes(), 0);
        assert_eq!(vas.free_bytes(), CLIENT_VAS48_LIMIT - CLIENT_VAS48_BASE);
        assert_eq!(vas.free_range_count(), 1);
    }

    #[test]
    fn client_vas48_rejects_invalid_alignment_and_zero_size() {
        let mut vas = ClientVas48::new(1);
        assert_eq!(
            vas.map(0, PAGE_64K, 1, VasMapFlags::READ_WRITE),
            Err(PagingError::InvalidSize)
        );
        assert_eq!(
            vas.map(PAGE_64K, 4096, 1, VasMapFlags::READ_WRITE),
            Err(PagingError::InvalidAlignment)
        );
        assert_eq!(
            vas.map(PAGE_64K, 96 * 1024, 1, VasMapFlags::READ_WRITE),
            Err(PagingError::InvalidAlignment)
        );
    }

    #[test]
    fn vram_pager_lru_evicts_cold_and_promotes_on_demand() {
        let gib = 1024 * 1024 * 1024u64;
        let vram = VramAllocator::new(0, 4 * gib).unwrap();
        let mut pager = VramPager::new(vram);

        // Allocate 4 x 1 GiB buffers (fills all 4 GiB).
        let b1 = pager.alloc_buffer(gib, PAGE_2M, 1, false).unwrap();
        let b2 = pager.alloc_buffer(gib, PAGE_2M, 1, false).unwrap();
        let b3 = pager.alloc_buffer(gib, PAGE_2M, 1, false).unwrap();
        let b4 = pager.alloc_buffer(gib, PAGE_2M, 1, false).unwrap();

        // Touch b1 so b2 becomes the coldest LRU buffer.
        pager.touch(b1.buffer_id).unwrap();

        // 5th 1 GiB allocation must evict b2 (not b1!).
        let b5 = pager.alloc_buffer(gib, PAGE_2M, 2, false).unwrap();
        assert_eq!(b5.dma_transfers.len(), 1);
        let evict = b5.dma_transfers[0];
        assert_eq!(evict.engine_class, AMPERE_DMA_COPY_B);
        assert_eq!(evict.kind, DmaTransferKind::EvictToSysmem);
        assert_eq!(evict.buffer_id, b2.buffer_id);
        assert_eq!(evict.src_addr, b2.vram_addr);
        assert_eq!(evict.size, gib);
        assert!(evict.encode_c7b5_methods().is_some());

        assert!(matches!(
            pager.buffer_info(b2.buffer_id).unwrap().state,
            ResidencyState::Evicted { .. }
        ));
        assert!(matches!(
            pager.buffer_info(b1.buffer_id).unwrap().state,
            ResidencyState::Resident { .. }
        ));

        // Promote b2 back into VRAM -> must evict b3 (next coldest) and emit PromoteToVram.
        let promo = pager.promote(b2.buffer_id).unwrap();
        assert_eq!(promo.dma_transfers.len(), 2);
        assert_eq!(promo.dma_transfers[0].kind, DmaTransferKind::EvictToSysmem);
        assert_eq!(promo.dma_transfers[0].buffer_id, b3.buffer_id);
        assert_eq!(promo.dma_transfers[1].kind, DmaTransferKind::PromoteToVram);
        assert_eq!(promo.dma_transfers[1].buffer_id, b2.buffer_id);
        assert_eq!(promo.dma_transfers[1].dst_addr, promo.vram_addr);

        let stats = pager.stats();
        assert_eq!(stats.resident_bytes, 4 * gib);
        assert_eq!(stats.evicted_bytes, gib);
        assert_eq!(stats.eviction_count, 2);
        assert_eq!(stats.promotion_count, 1);
        assert_eq!(stats.pinned_bytes, 0);

        // Clean up b4 and b5 to silence unused warnings and verify free_buffer.
        pager.free_buffer(b4.buffer_id).unwrap();
        pager.free_buffer(b5.buffer_id).unwrap();
    }

    #[test]
    fn vram_pager_protects_pinned_scanout_buffers() {
        let mib = 1024 * 1024u64;
        let vram = VramAllocator::new(0, 64 * mib).unwrap();
        let mut pager = VramPager::new(vram);

        // Pin a 32 MiB scanout framebuffer first (oldest LRU tick).
        let scanout = pager.alloc_buffer(32 * mib, PAGE_2M, 1, true).unwrap();
        let cold_tex = pager.alloc_buffer(32 * mib, PAGE_2M, 2, false).unwrap();

        // Request another 32 MiB: scanout is older, but pinned, so cold_tex must be evicted.
        let new_buf = pager.alloc_buffer(32 * mib, PAGE_2M, 3, true).unwrap();
        assert_eq!(new_buf.dma_transfers.len(), 1);
        assert_eq!(new_buf.dma_transfers[0].buffer_id, cold_tex.buffer_id);
        assert!(matches!(
            pager.buffer_info(scanout.buffer_id).unwrap().state,
            ResidencyState::Resident { vram_addr } if vram_addr == scanout.vram_addr
        ));

        // Now all 64 MiB is pinned: another allocation must fail with OutOfVram.
        let err = pager.alloc_buffer(16 * mib, PAGE_64K, 4, false).unwrap_err();
        assert!(matches!(
            err,
            PagingError::OutOfVram {
                pinned_bytes,
                ..
            } if pinned_bytes == 64 * mib
        ));
    }

    #[test]
    fn vram_pager_8gib_rtx3070_oversubscription_and_owner_reclaim() {
        let gib = 1024 * 1024 * 1024u64;
        let vram = VramAllocator::new(0, RTX_3070_VRAM_BYTES).unwrap();
        let mut pager = VramPager::new(vram);

        let mut ids = Vec::new();
        for i in 0..10u32 {
            let res = pager.alloc_buffer(gib, PAGE_2M, 100 + (i % 2), false).unwrap();
            ids.push(res.buffer_id);
        }

        let stats = pager.stats();
        assert_eq!(stats.resident_bytes, 8 * gib);
        assert_eq!(stats.evicted_bytes, 2 * gib);
        assert_eq!(stats.eviction_count, 2);

        let r0 = pager.free_owner(100);
        let r1 = pager.free_owner(101);
        assert_eq!(r0.freed_buffers + r1.freed_buffers, 10);
        assert_eq!(pager.stats().resident_bytes, 0);
        assert_eq!(pager.stats().evicted_bytes, 0);
        assert_eq!(pager.vram().stats().free_bytes, RTX_3070_VRAM_BYTES);
    }
}
