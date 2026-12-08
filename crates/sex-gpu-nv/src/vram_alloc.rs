// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Physical GDDR6 VRAM allocator (`DEVICE_LOCAL` heap) for Ampere GPUs.
//!
//! Manages the RTX 3070's 8 GiB GDDR6 VRAM outside reserved GSP-RM, WPR2,
//! display scanout, and firmware regions. Uses an address-ordered free list
//! with deterministic best-fit selection and automatic neighbor coalescing on
//! free. Every live allocation is tagged with its owning Protection Domain
//! (`owner_pd: u32`) so client crash or exit can reclaim 100% of that client's
//! VRAM in a single call with zero leaks.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::layout::FbLayout;

/// 4 KiB standard GPU page alignment.
pub const PAGE_4K: u64 = 4 * 1024;
/// 64 KiB large GPU page alignment.
pub const PAGE_64K: u64 = 64 * 1024;
/// 2 MiB huge GPU page alignment.
pub const PAGE_2M: u64 = 2 * 1024 * 1024;
/// RTX 3070 Laptop GPU (GA104) physical GDDR6 VRAM capacity (8 GiB).
pub const RTX_3070_VRAM_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Errors returned by [`VramAllocator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramError {
    /// Managed VRAM region is empty, unaligned to [`PAGE_4K`], or overflows `u64`.
    InvalidRange,
    /// Requested allocation size is zero or overflows when rounded to [`PAGE_4K`].
    InvalidSize,
    /// Requested alignment is zero or not a power of two.
    InvalidAlignment,
    /// No free extent can satisfy the requested size and alignment.
    OutOfMemory {
        requested: u64,
        alignment: u64,
        free_bytes: u64,
        largest_free_block: u64,
    },
    /// Address does not correspond to a currently live allocation (including double-free).
    NotFound { addr: u64 },
    /// Live allocation exists at `addr`, but belongs to a different Protection Domain.
    OwnerMismatch {
        addr: u64,
        expected_owner: u32,
        actual_owner: u32,
    },
}

/// Receipt describing a live or freed physical VRAM allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramAlloc {
    /// Physical VRAM byte offset, aligned to `alignment` (and at least [`PAGE_4K`]).
    pub addr: u64,
    /// Allocated physical byte length (rounded up to [`PAGE_4K`]).
    pub size: u64,
    /// Effective power-of-two alignment applied to this allocation.
    pub alignment: u64,
    /// Owning client Protection Domain ID.
    pub owner_pd: u32,
}

impl VramAlloc {
    /// Exclusive end address of this allocation (`addr + size`).
    pub const fn end(&self) -> u64 {
        self.addr + self.size
    }
}

/// Summary returned by [`VramAllocator::free_owner`] upon per-client teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ReclaimSummary {
    /// Protection Domain whose allocations were reclaimed.
    pub owner_pd: u32,
    /// Number of distinct allocations freed.
    pub freed_blocks: usize,
    /// Total physical VRAM bytes returned to the free list.
    pub freed_bytes: u64,
}

/// Snapshot of physical VRAM allocator utilization and fragmentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VramStats {
    /// Total managed VRAM bytes in this heap.
    pub total_bytes: u64,
    /// Currently unallocated VRAM bytes.
    pub free_bytes: u64,
    /// Currently allocated VRAM bytes across all owners.
    pub allocated_bytes: u64,
    /// Largest single contiguous free extent in bytes (0 when completely full).
    pub largest_free_block: u64,
    /// Number of currently live allocations.
    pub active_allocations: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreeExtent {
    addr: u64,
    size: u64,
}

impl FreeExtent {
    const fn end(self) -> u64 {
        self.addr + self.size
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllocationEntry {
    size: u64,
    alignment: u64,
    owner_pd: u32,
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

/// Physical GDDR6 VRAM allocator with best-fit selection, neighbor coalescing,
/// and per-owner (`owner_pd`) bulk reclamation.
pub struct VramAllocator {
    base: u64,
    total_bytes: u64,
    free_bytes: u64,
    allocated_bytes: u64,
    /// Strictly address-ordered, non-overlapping, maximally coalesced free extents.
    free_list: Vec<FreeExtent>,
    /// Active allocations indexed by physical start address.
    allocations: BTreeMap<u64, AllocationEntry>,
}

impl VramAllocator {
    /// Create a physical VRAM allocator managing `[base, base + size)`.
    ///
    /// Both `base` and `size` must be non-zero multiples of [`PAGE_4K`] (except
    /// `base` may be `0`) and `base + size` must not overflow `u64`.
    pub fn new(base: u64, size: u64) -> Result<Self, VramError> {
        if size == 0 || base % PAGE_4K != 0 || size % PAGE_4K != 0 {
            return Err(VramError::InvalidRange);
        }
        if base.checked_add(size).is_none() {
            return Err(VramError::InvalidRange);
        }
        Ok(Self {
            base,
            total_bytes: size,
            free_bytes: size,
            allocated_bytes: 0,
            free_list: vec![FreeExtent { addr: base, size }],
            allocations: BTreeMap::new(),
        })
    }

    /// Create a `DEVICE_LOCAL` heap from a computed GA104 [`FbLayout`], carving
    /// out `[0, reserved_low_bytes)` for display/boot/page-table reservations and
    /// `[layout.non_wpr_heap.addr, layout.fb_size)` for GSP-RM/WPR2/VGA.
    pub fn from_fb_layout(layout: &FbLayout, reserved_low_bytes: u64) -> Result<Self, VramError> {
        let low = checked_align_up(reserved_low_bytes, PAGE_4K).ok_or(VramError::InvalidRange)?;
        let high = layout.non_wpr_heap.addr & !(PAGE_4K - 1);
        if high <= low || high > layout.fb_size {
            return Err(VramError::InvalidRange);
        }
        Self::new(low, high - low)
    }

    /// Start physical address of the managed VRAM heap.
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Exclusive end physical address of the managed VRAM heap.
    pub const fn end(&self) -> u64 {
        self.base + self.total_bytes
    }

    /// Number of disjoint free extents currently tracked (useful for fragmentation diagnostics).
    pub fn free_extent_count(&self) -> usize {
        self.free_list.len()
    }

    /// Current utilization and fragmentation statistics.
    pub fn stats(&self) -> VramStats {
        let largest_free_block = self.free_list.iter().map(|e| e.size).max().unwrap_or(0);
        VramStats {
            total_bytes: self.total_bytes,
            free_bytes: self.free_bytes,
            allocated_bytes: self.allocated_bytes,
            largest_free_block,
            active_allocations: self.allocations.len(),
        }
    }

    /// Allocate `size` bytes aligned to `alignment` (any power of two; minimum
    /// [`PAGE_4K`]) on behalf of Protection Domain `owner_pd`.
    ///
    /// Uses deterministic best-fit selection (smallest free extent that fits;
    /// ties broken by lowest physical address).
    pub fn alloc(&mut self, size: u64, alignment: u64, owner_pd: u32) -> Result<VramAlloc, VramError> {
        if size == 0 {
            return Err(VramError::InvalidSize);
        }
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(VramError::InvalidAlignment);
        }

        let eff_align = alignment.max(PAGE_4K);
        let alloc_size = checked_align_up(size, PAGE_4K).ok_or(VramError::InvalidSize)?;

        let mut best: Option<(usize, u64, u64)> = None; // (index, aligned_addr, extent_size)
        for (idx, ext) in self.free_list.iter().enumerate() {
            if ext.size < alloc_size {
                continue;
            }
            let Some(aligned_addr) = checked_align_up(ext.addr, eff_align) else {
                continue;
            };
            let Some(alloc_end) = aligned_addr.checked_add(alloc_size) else {
                continue;
            };
            if alloc_end > ext.end() {
                continue;
            }
            let is_better = match best {
                None => true,
                Some((_, _, best_ext_size)) => ext.size < best_ext_size,
            };
            if is_better {
                best = Some((idx, aligned_addr, ext.size));
                if ext.size == alloc_size {
                    break;
                }
            }
        }

        let Some((best_idx, aligned_addr, _)) = best else {
            let largest_free_block = self.free_list.iter().map(|e| e.size).max().unwrap_or(0);
            return Err(VramError::OutOfMemory {
                requested: alloc_size,
                alignment: eff_align,
                free_bytes: self.free_bytes,
                largest_free_block,
            });
        };

        let ext = self.free_list[best_idx];
        let alloc_end = aligned_addr + alloc_size;
        let prefix_len = aligned_addr - ext.addr;
        let suffix_len = ext.end() - alloc_end;

        match (prefix_len > 0, suffix_len > 0) {
            (false, false) => {
                self.free_list.remove(best_idx);
            }
            (true, false) => {
                self.free_list[best_idx] = FreeExtent {
                    addr: ext.addr,
                    size: prefix_len,
                };
            }
            (false, true) => {
                self.free_list[best_idx] = FreeExtent {
                    addr: alloc_end,
                    size: suffix_len,
                };
            }
            (true, true) => {
                self.free_list[best_idx] = FreeExtent {
                    addr: ext.addr,
                    size: prefix_len,
                };
                self.free_list.insert(
                    best_idx + 1,
                    FreeExtent {
                        addr: alloc_end,
                        size: suffix_len,
                    },
                );
            }
        }

        let prev = self.allocations.insert(
            aligned_addr,
            AllocationEntry {
                size: alloc_size,
                alignment: eff_align,
                owner_pd,
            },
        );
        debug_assert!(prev.is_none(), "allocated address overlapped live allocation");

        self.allocated_bytes += alloc_size;
        self.free_bytes -= alloc_size;

        Ok(VramAlloc {
            addr: aligned_addr,
            size: alloc_size,
            alignment: eff_align,
            owner_pd,
        })
    }

    /// Free a previously allocated block by its physical start address.
    ///
    /// Automatically coalesces with adjacent free neighbors on both sides.
    /// Rejects unknown addresses and double-frees with [`VramError::NotFound`].
    pub fn free(&mut self, addr: u64) -> Result<VramAlloc, VramError> {
        let entry = self
            .allocations
            .remove(&addr)
            .ok_or(VramError::NotFound { addr })?;

        self.allocated_bytes -= entry.size;
        self.free_bytes += entry.size;
        self.insert_free_and_coalesce(addr, entry.size);

        Ok(VramAlloc {
            addr,
            size: entry.size,
            alignment: entry.alignment,
            owner_pd: entry.owner_pd,
        })
    }

    /// Free a block only if it belongs to `owner_pd`.
    pub fn free_checked(&mut self, addr: u64, owner_pd: u32) -> Result<VramAlloc, VramError> {
        let entry = self
            .allocations
            .get(&addr)
            .ok_or(VramError::NotFound { addr })?;
        if entry.owner_pd != owner_pd {
            return Err(VramError::OwnerMismatch {
                addr,
                expected_owner: owner_pd,
                actual_owner: entry.owner_pd,
            });
        }
        self.free(addr)
    }

    /// Reclaim 100% of physical VRAM owned by `owner_pd` (e.g., on client crash
    /// or clean process exit), coalescing all freed extents back into the free list.
    pub fn free_owner(&mut self, owner_pd: u32) -> ReclaimSummary {
        let owned: Vec<(u64, u64)> = self
            .allocations
            .iter()
            .filter_map(|(&addr, entry)| (entry.owner_pd == owner_pd).then_some((addr, entry.size)))
            .collect();

        let mut freed_bytes = 0u64;
        for &(addr, size) in &owned {
            self.allocations.remove(&addr);
            self.allocated_bytes -= size;
            self.free_bytes += size;
            self.insert_free_and_coalesce(addr, size);
            freed_bytes += size;
        }

        ReclaimSummary {
            owner_pd,
            freed_blocks: owned.len(),
            freed_bytes,
        }
    }

    /// Look up a currently active allocation by physical start address.
    pub fn lookup(&self, addr: u64) -> Option<VramAlloc> {
        self.allocations.get(&addr).map(|entry| VramAlloc {
            addr,
            size: entry.size,
            alignment: entry.alignment,
            owner_pd: entry.owner_pd,
        })
    }

    /// Total bytes currently held by `owner_pd`.
    pub fn owner_allocated_bytes(&self, owner_pd: u32) -> u64 {
        self.allocations
            .values()
            .filter(|e| e.owner_pd == owner_pd)
            .map(|e| e.size)
            .sum()
    }

    /// Number of active allocations currently held by `owner_pd`.
    pub fn owner_allocation_count(&self, owner_pd: u32) -> usize {
        self.allocations
            .values()
            .filter(|e| e.owner_pd == owner_pd)
            .count()
    }

    fn insert_free_and_coalesce(&mut self, addr: u64, size: u64) {
        let pos = self.free_list.partition_point(|e| e.addr < addr);
        let merge_left = pos > 0 && self.free_list[pos - 1].end() == addr;
        let merge_right = pos < self.free_list.len() && addr + size == self.free_list[pos].addr;

        match (merge_left, merge_right) {
            (true, true) => {
                let right_size = self.free_list[pos].size;
                self.free_list[pos - 1].size += size + right_size;
                self.free_list.remove(pos);
            }
            (true, false) => {
                self.free_list[pos - 1].size += size;
            }
            (false, true) => {
                self.free_list[pos].addr = addr;
                self.free_list[pos].size += size;
            }
            (false, false) => {
                self.free_list.insert(pos, FreeExtent { addr, size });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::FbLayout;

    #[test]
    fn manages_full_8gib_rtx3070_range_above_reserved_regions() {
        // Simulated GA104 8 GiB VRAM layout with 64 MiB low display/system reservation
        // and GSP-RM WPR2/non-WPR carveout at the top of VRAM.
        let layout = FbLayout::compute(RTX_3070_VRAM_BYTES, None, 64 << 10, 32 << 20).unwrap();
        let low_reserved = 64 << 20;
        let mut alloc = VramAllocator::from_fb_layout(&layout, low_reserved).unwrap();

        assert_eq!(alloc.base(), low_reserved);
        assert_eq!(alloc.end(), layout.non_wpr_heap.addr & !(PAGE_4K - 1));
        assert!(alloc.stats().total_bytes > 7 * (1u64 << 30));

        // Allocate across >4 GiB boundary to ensure 64-bit addressing has no 32-bit truncation.
        let a = alloc.alloc(3 << 30, PAGE_2M, 1).unwrap();
        let b = alloc.alloc(3 << 30, PAGE_2M, 1).unwrap();
        assert_eq!(a.addr % PAGE_2M, 0);
        assert_eq!(b.addr % PAGE_2M, 0);
        assert!(b.addr >= (3 << 30));
        assert!(b.end() > (1u64 << 32));
        assert!(b.end() <= alloc.end());

        let stats = alloc.stats();
        assert_eq!(stats.allocated_bytes, 6 << 30);
        assert_eq!(stats.free_bytes + stats.allocated_bytes, stats.total_bytes);
        assert_eq!(stats.active_allocations, 2);

        alloc.free(a.addr).unwrap();
        alloc.free(b.addr).unwrap();
        assert_eq!(alloc.free_extent_count(), 1);
        assert_eq!(alloc.stats().largest_free_block, stats.total_bytes);
    }

    #[test]
    fn enforces_4k_64k_and_2m_alignments_and_preserves_prefix_fragments() {
        let base = 0x10_0000; // 1 MiB (not 2 MiB aligned)
        let size = 32 << 20; // 32 MiB
        let mut alloc = VramAllocator::new(base, size).unwrap();

        // 4 KiB allocation at base (0x10_0000).
        let a4k = alloc.alloc(PAGE_4K, PAGE_4K, 10).unwrap();
        assert_eq!(a4k.addr, base);
        assert_eq!(a4k.size, PAGE_4K);

        // 64 KiB aligned allocation must skip to 0x11_0000, leaving a 60 KiB prefix hole.
        let a64k = alloc.alloc(PAGE_64K, PAGE_64K, 10).unwrap();
        assert_eq!(a64k.addr % PAGE_64K, 0);
        assert_eq!(a64k.addr, 0x11_0000);

        // 2 MiB aligned allocation must skip to 0x20_0000, leaving a prefix hole between 0x12_0000..0x20_0000.
        let a2m = alloc.alloc(PAGE_2M, PAGE_2M, 10).unwrap();
        assert_eq!(a2m.addr % PAGE_2M, 0);
        assert_eq!(a2m.addr, 0x20_0000);

        // Subsequent 4 KiB allocation should deterministically pick the smallest fitting hole (best-fit: 60 KiB hole at 0x10_1000).
        let best_fit = alloc.alloc(PAGE_4K, PAGE_4K, 11).unwrap();
        assert_eq!(best_fit.addr, 0x10_1000);

        // Free everything and confirm 100% coalescing back to 1 extent.
        alloc.free(a4k.addr).unwrap();
        alloc.free(best_fit.addr).unwrap();
        alloc.free(a64k.addr).unwrap();
        alloc.free(a2m.addr).unwrap();
        assert_eq!(alloc.free_extent_count(), 1);
        assert_eq!(alloc.stats().free_bytes, size);
        assert_eq!(alloc.stats().largest_free_block, size);
    }

    #[test]
    fn coalesces_across_three_plus_adjacent_frees_in_any_order() {
        let size = 16 << 20;
        let mut alloc = VramAllocator::new(0, size).unwrap();

        let b0 = alloc.alloc(PAGE_2M, PAGE_2M, 1).unwrap();
        let b1 = alloc.alloc(PAGE_2M, PAGE_2M, 1).unwrap();
        let b2 = alloc.alloc(PAGE_2M, PAGE_2M, 1).unwrap();
        let b3 = alloc.alloc(PAGE_2M, PAGE_2M, 1).unwrap();
        let b4 = alloc.alloc(PAGE_2M, PAGE_2M, 1).unwrap();

        // Free non-adjacent b0 and b2 first -> creates two isolated holes + tail free block (3 extents).
        alloc.free(b0.addr).unwrap();
        alloc.free(b2.addr).unwrap();
        assert_eq!(alloc.free_extent_count(), 3);

        // Free b1 in the middle -> coalesces b0 + b1 + b2 into a single 6 MiB extent!
        alloc.free(b1.addr).unwrap();
        assert_eq!(alloc.free_extent_count(), 2);

        // Free b4 (merges with tail) then b3 (bridges left 6 MiB and right tail) -> 1 single 16 MiB extent.
        alloc.free(b4.addr).unwrap();
        assert_eq!(alloc.free_extent_count(), 2);
        alloc.free(b3.addr).unwrap();
        assert_eq!(alloc.free_extent_count(), 1);
        assert_eq!(alloc.stats().largest_free_block, size);
        assert_eq!(alloc.stats().allocated_bytes, 0);
    }

    #[test]
    fn rejects_oom_and_invalid_parameters() {
        let mut alloc = VramAllocator::new(0, 4 << 20).unwrap();

        assert_eq!(alloc.alloc(0, PAGE_4K, 1), Err(VramError::InvalidSize));
        assert_eq!(alloc.alloc(PAGE_4K, 0, 1), Err(VramError::InvalidAlignment));
        assert_eq!(alloc.alloc(PAGE_4K, 3 * PAGE_4K, 1), Err(VramError::InvalidAlignment));
        assert_eq!(alloc.alloc(u64::MAX, PAGE_4K, 1), Err(VramError::InvalidSize));

        let a = alloc.alloc(3 << 20, PAGE_4K, 1).unwrap();
        assert_eq!(a.size, 3 << 20);

        // Request 2 MiB when only 1 MiB remains.
        assert_eq!(
            alloc.alloc(2 << 20, PAGE_64K, 1),
            Err(VramError::OutOfMemory {
                requested: 2 << 20,
                alignment: PAGE_64K,
                free_bytes: 1 << 20,
                largest_free_block: 1 << 20,
            })
        );

        // Request 4 KiB with 4 MiB alignment when remaining free block [3 MiB, 4 MiB) has no 4 MiB-aligned offset.
        assert_eq!(
            alloc.alloc(PAGE_4K, 4 << 20, 1),
            Err(VramError::OutOfMemory {
                requested: PAGE_4K,
                alignment: 4 << 20,
                free_bytes: 1 << 20,
                largest_free_block: 1 << 20,
            })
        );
    }

    #[test]
    fn per_owner_bulk_teardown_reclaims_all_without_touching_other_owners() {
        let total = 64 << 20;
        let mut alloc = VramAllocator::new(0, total).unwrap();

        let p1_a = alloc.alloc(4 << 20, PAGE_2M, 101).unwrap();
        let p2_a = alloc.alloc(2 << 20, PAGE_64K, 202).unwrap();
        let p1_b = alloc.alloc(8 << 20, PAGE_2M, 101).unwrap();
        let p2_b = alloc.alloc(1 << 20, PAGE_4K, 202).unwrap();
        let p1_c = alloc.alloc(2 << 20, PAGE_64K, 101).unwrap();

        assert_eq!(alloc.owner_allocation_count(101), 3);
        assert_eq!(alloc.owner_allocated_bytes(101), 14 << 20);
        assert_eq!(alloc.owner_allocation_count(202), 2);
        assert_eq!(alloc.owner_allocated_bytes(202), 3 << 20);

        // Client 101 crashes -> bulk reclaim must recover 100% of its 14 MiB across 3 blocks.
        let summary = alloc.free_owner(101);
        assert_eq!(
            summary,
            ReclaimSummary {
                owner_pd: 101,
                freed_blocks: 3,
                freed_bytes: 14 << 20,
            }
        );
        assert_eq!(alloc.owner_allocation_count(101), 0);
        assert_eq!(alloc.owner_allocated_bytes(101), 0);
        assert!(alloc.lookup(p1_a.addr).is_none());
        assert!(alloc.lookup(p1_b.addr).is_none());
        assert!(alloc.lookup(p1_c.addr).is_none());

        // Client 202's allocations remain intact.
        assert_eq!(alloc.lookup(p2_a.addr), Some(p2_a));
        assert_eq!(alloc.lookup(p2_b.addr), Some(p2_b));
        assert_eq!(alloc.stats().allocated_bytes, 3 << 20);
        assert_eq!(alloc.stats().active_allocations, 2);

        // Reclaiming an already-empty owner is a clean no-op.
        assert_eq!(
            alloc.free_owner(101),
            ReclaimSummary {
                owner_pd: 101,
                freed_blocks: 0,
                freed_bytes: 0,
            }
        );

        // Reclaim client 202 -> 100% of heap coalesced back into a single extent.
        let summary2 = alloc.free_owner(202);
        assert_eq!(summary2.freed_blocks, 2);
        assert_eq!(summary2.freed_bytes, 3 << 20);
        assert_eq!(alloc.free_extent_count(), 1);
        assert_eq!(alloc.stats().largest_free_block, total);
        assert_eq!(alloc.stats().allocated_bytes, 0);
    }

    #[test]
    fn rejects_double_free_unknown_address_and_owner_mismatch() {
        let mut alloc = VramAllocator::new(0x10_0000, 16 << 20).unwrap();

        let blk = alloc.alloc(PAGE_64K, PAGE_64K, 7).unwrap();

        // Owner-checked free rejects wrong PD without freeing.
        assert_eq!(
            alloc.free_checked(blk.addr, 99),
            Err(VramError::OwnerMismatch {
                addr: blk.addr,
                expected_owner: 99,
                actual_owner: 7,
            })
        );
        assert_eq!(alloc.stats().active_allocations, 1);

        // First free succeeds.
        assert_eq!(alloc.free_checked(blk.addr, 7), Ok(blk));

        // Second free (double-free) is rejected with NotFound.
        assert_eq!(alloc.free(blk.addr), Err(VramError::NotFound { addr: blk.addr }));

        // Arbitrary unallocated address is rejected.
        assert_eq!(alloc.free(0xdead_0000), Err(VramError::NotFound { addr: 0xdead_0000 }));
    }
}
