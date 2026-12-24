// SPDX-License-Identifier: GPL-3.0-only
//! Persistent dual-domain IOMMU `PinPair` slab descriptors & 2 MiB superpage planner.
//!
//! A `PinPair` maps one buffer into both the storage domain (e.g. `sexdrive`, write) and
//! the GPU domain (e.g. `sexgpu-nv`, read) once under a single kernel lock. Streaming
//! consecutive 32 MiB Elope chunks then reuses the persistent IOVAs with zero IOMMU locks,
//! zero PTE rewrites, and zero IOTLB flushes.

use crate::{Error, BLOCK, SLOT_MAX};
use sex_satin::device::Buffer;

/// Size of one x86-64 / VT-d / AMD-Vi 2 MiB superpage in bytes.
pub const SUPERPAGE_BYTES: u64 = 2 * 1024 * 1024;
/// Number of 4 KiB pages covered by a single 2 MiB superpage.
pub const SUPERPAGE_PAGES: usize = (SUPERPAGE_BYTES / BLOCK) as usize;

/// Summary of how a frame list maps onto 2 MiB superpages and 4 KiB pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuperpagePlan {
    /// Number of 2 MiB-aligned contiguous runs eligible for a single 2 MiB PDE.
    pub superpages_2m: usize,
    /// Remaining 4 KiB pages that require individual leaf PTEs.
    pub pages_4k: usize,
    /// Total hardware page-table entries required (`superpages_2m + pages_4k`).
    pub total_ptes: usize,
}

impl SuperpagePlan {
    /// True when every page in the mapping collapses into 2 MiB superpages.
    pub const fn fully_superpaged(self) -> bool {
        self.superpages_2m > 0 && self.pages_4k == 0
    }
}

/// Plans 2 MiB superpage vs 4 KiB leaf mapping for a slice of physical 4 KiB frames.
///
/// Returns `None` if `frames` is empty, `iova` or any frame is not 4 KiB-aligned, any
/// physical frame is 0, or any address arithmetic overflows `u64`.
pub fn plan_superpages(iova: u64, frames: &[u64]) -> Option<SuperpagePlan> {
    if frames.is_empty() || iova % BLOCK != 0 {
        return None;
    }
    let total_bytes = (frames.len() as u64).checked_mul(BLOCK)?;
    let _ = iova.checked_add(total_bytes)?;
    for &f in frames {
        if f == 0 || f % BLOCK != 0 || f.checked_add(BLOCK).is_none() {
            return None;
        }
    }

    let mut superpages_2m = 0usize;
    let mut pages_4k = 0usize;
    let mut idx = 0usize;

    while idx < frames.len() {
        let cur_iova = iova.checked_add((idx as u64).checked_mul(BLOCK)?)?;
        let base_frame = frames[idx];
        let can_2m = cur_iova % SUPERPAGE_BYTES == 0
            && base_frame % SUPERPAGE_BYTES == 0
            && frames.len() - idx >= SUPERPAGE_PAGES
            && frames[idx..idx + SUPERPAGE_PAGES]
                .iter()
                .enumerate()
                .all(|(k, &f)| base_frame.checked_add((k as u64) * BLOCK) == Some(f));
        if can_2m {
            superpages_2m += 1;
            idx += SUPERPAGE_PAGES;
        } else {
            pages_4k += 1;
            idx += 1;
        }
    }

    Some(SuperpagePlan {
        superpages_2m,
        pages_4k,
        total_ptes: superpages_2m + pages_4k,
    })
}

/// True when `[iova, iova + frames.len() * 4096)` is 100% eligible for 2 MiB superpages.
pub fn is_2m_superpage_eligible(iova: u64, frames: &[u64]) -> bool {
    plan_superpages(iova, frames).is_some_and(SuperpagePlan::fully_superpaged)
}

/// Immutable descriptor of a persistent dual-domain IOMMU `PinPair` slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinPairDescriptor {
    /// Monotonic kernel generation handle (never 0, never recycled).
    pub handle_id: u64,
    /// Domain authorized to unpin this slab.
    pub owner_pd: u32,
    /// Client program whose pages back the slab (0 for service-owned memory).
    pub client_pd: u32,
    /// Producer domain (e.g. `sexdrive`, device write; must be non-zero).
    pub domain_a_pd: u32,
    /// Persistent IOVA mapped in `domain_a_pd`.
    pub iova_a: u64,
    /// Consumer domain (e.g. `sexgpu-nv`, device read; must be non-zero).
    pub domain_b_pd: u32,
    /// Persistent IOVA mapped in `domain_b_pd`.
    pub iova_b: u64,
    /// Slab size in bytes (whole 4 KiB blocks, `<= SLOT_MAX`).
    pub bytes: u64,
}

impl PinPairDescriptor {
    /// Validates basic invariants (non-zero generation/owner/domains, distinct domains, aligned bounds).
    pub fn validate(&self) -> Result<(), Error> {
        if self.handle_id == 0
            || self.owner_pd == 0
            || self.domain_a_pd == 0
            || self.domain_b_pd == 0
            || self.domain_a_pd == self.domain_b_pd
            || self.bytes == 0
            || self.bytes > SLOT_MAX
            || self.bytes % BLOCK != 0
            || self.iova_a % BLOCK != 0
            || self.iova_b % BLOCK != 0
            || self.iova_a.checked_add(self.bytes).is_none()
            || self.iova_b.checked_add(self.bytes).is_none()
        {
            return Err(Error::Layout);
        }
        Ok(())
    }

    /// Computes `(iova_a + offset, iova_b + offset)` for a sub-chunk with overflow & bounds checks.
    pub fn chunk_iovas(&self, offset: u64, len: u64) -> Option<(u64, u64)> {
        if len == 0 || offset % BLOCK != 0 {
            return None;
        }
        let end = offset.checked_add(len)?;
        if end > self.bytes {
            return None;
        }
        Some((self.iova_a.checked_add(offset)?, self.iova_b.checked_add(offset)?))
    }

    /// Returns the GPU-side [`Buffer`] descriptor for [`crate::Elope::new`].
    pub const fn gpu_buffer(&self) -> Buffer {
        Buffer { va: self.iova_b, bytes: self.bytes }
    }
}

/// Real streaming counters recorded by [`PinPairSlot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamAccounting {
    pub chunks_streamed: u64,
    pub bytes_streamed: u64,
}

/// A validated `PinPair` slot ready for zero-repin Elope streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinPairSlot {
    desc: PinPairDescriptor,
    chunks_streamed: u64,
    bytes_streamed: u64,
}

impl PinPairSlot {
    pub fn new(desc: PinPairDescriptor) -> Result<Self, Error> {
        desc.validate()?;
        Ok(Self { desc, chunks_streamed: 0, bytes_streamed: 0 })
    }

    pub const fn descriptor(&self) -> PinPairDescriptor {
        self.desc
    }

    /// Records one steady-state chunk transfer reusing the persistent IOVA pair.
    pub fn stream_chunk(&mut self, offset: u64, len: u64) -> Option<(u64, u64)> {
        let iovas = self.desc.chunk_iovas(offset, len)?;
        self.chunks_streamed = self.chunks_streamed.checked_add(1)?;
        self.bytes_streamed = self.bytes_streamed.checked_add(len)?;
        Some(iovas)
    }

    pub const fn accounting(&self) -> StreamAccounting {
        StreamAccounting {
            chunks_streamed: self.chunks_streamed,
            bytes_streamed: self.bytes_streamed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn superpage_plan_collapses_32_mib_slab_to_16_ptes() {
        let pages = (SLOT_MAX / BLOCK) as usize; // 8,192 pages = 32 MiB
        let base_pa = 0x1_0000_0000u64; // 4 GiB, 2 MiB-aligned
        let base_iova = 0x4000_0000u64; // 1 GiB, 2 MiB-aligned
        let frames: Vec<u64> = (0..pages).map(|i| base_pa + (i as u64) * BLOCK).collect();

        let plan = plan_superpages(base_iova, &frames).expect("valid 32 MiB slab");
        assert_eq!(plan.superpages_2m, 16);
        assert_eq!(plan.pages_4k, 0);
        assert_eq!(plan.total_ptes, 16);
        assert!(plan.fully_superpaged());
        assert!(is_2m_superpage_eligible(base_iova, &frames));
    }

    #[test]
    fn superpage_plan_handles_alignment_and_length_edge_cases() {
        let base_pa = 0x2000_0000u64;
        let base_iova = 0x4000_0000u64;

        // 511 frames (1 page shy of 2 MiB): 0 superpages.
        let f511: Vec<u64> = (0..511).map(|i| base_pa + (i as u64) * BLOCK).collect();
        assert_eq!(
            plan_superpages(base_iova, &f511),
            Some(SuperpagePlan { superpages_2m: 0, pages_4k: 511, total_ptes: 511 })
        );

        // 513 frames (2 MiB + 1 page): 1 superpage + 1 4K page.
        let f513: Vec<u64> = (0..513).map(|i| base_pa + (i as u64) * BLOCK).collect();
        assert_eq!(
            plan_superpages(base_iova, &f513),
            Some(SuperpagePlan { superpages_2m: 1, pages_4k: 1, total_ptes: 2 })
        );

        // Phys-aligned, IOVA-misaligned: 0 superpages.
        let f512: Vec<u64> = (0..512).map(|i| base_pa + (i as u64) * BLOCK).collect();
        assert_eq!(
            plan_superpages(base_iova + BLOCK, &f512),
            Some(SuperpagePlan { superpages_2m: 0, pages_4k: 512, total_ptes: 512 })
        );

        // IOVA-aligned, phys-misaligned: 0 superpages.
        let f_phys_unaligned: Vec<u64> = (0..512).map(|i| base_pa + BLOCK + (i as u64) * BLOCK).collect();
        assert_eq!(
            plan_superpages(base_iova, &f_phys_unaligned),
            Some(SuperpagePlan { superpages_2m: 0, pages_4k: 512, total_ptes: 512 })
        );

        // Break contiguity in first 2 MiB block only; second 2 MiB block stays eligible.
        let mut mixed: Vec<u64> = (0..SUPERPAGE_PAGES * 2).map(|i| base_pa + (i as u64) * BLOCK).collect();
        mixed[10] += 0x10_0000;
        let plan = plan_superpages(base_iova, &mixed).expect("valid mixed slab");
        assert_eq!(plan.superpages_2m, 1);
        assert_eq!(plan.pages_4k, SUPERPAGE_PAGES);
        assert!(!plan.fully_superpaged());
    }

    #[test]
    fn superpage_plan_rejects_zero_frame_overflow_and_misalignment() {
        assert_eq!(plan_superpages(0x4000_0000, &[]), None);
        assert_eq!(plan_superpages(0x4000_0000, &[0]), None);
        assert_eq!(plan_superpages(0x4000_0001, &[0x1000]), None);
        assert_eq!(plan_superpages(0x4000_0000, &[0x1001]), None);
        assert_eq!(plan_superpages(u64::MAX - 0xFFF, &[0x1000, 0x2000]), None);
        assert_eq!(plan_superpages(0x4000_0000, &[u64::MAX - 0xFFF]), None);
    }

    #[test]
    fn pin_pair_descriptor_rejects_zero_domains_and_streams_16_chunks() {
        let base = PinPairDescriptor {
            handle_id: 1,
            owner_pd: 7,
            client_pd: 42,
            domain_a_pd: 3,
            iova_a: 0x4000_0000,
            domain_b_pd: 9,
            iova_b: 0x1_0000_0000,
            bytes: SLOT_MAX,
        };
        assert_eq!(PinPairDescriptor { domain_a_pd: 0, ..base }.validate(), Err(Error::Layout));
        assert_eq!(PinPairDescriptor { domain_b_pd: 0, ..base }.validate(), Err(Error::Layout));
        assert_eq!(PinPairDescriptor { domain_b_pd: 3, ..base }.validate(), Err(Error::Layout));
        assert_eq!(PinPairDescriptor { owner_pd: 0, ..base }.validate(), Err(Error::Layout));
        assert_eq!(PinPairDescriptor { handle_id: 0, ..base }.validate(), Err(Error::Layout));

        let mut slot = PinPairSlot::new(base).expect("valid descriptor");
        for _ in 0..16 {
            let (ia, ib) = slot.stream_chunk(0, SLOT_MAX).expect("valid chunk");
            assert_eq!(ia, 0x4000_0000);
            assert_eq!(ib, 0x1_0000_0000);
        }
        let acc = slot.accounting();
        assert_eq!(acc.chunks_streamed, 16);
        assert_eq!(acc.bytes_streamed, 16 * SLOT_MAX);

        assert_eq!(base.chunk_iovas(SLOT_MAX, BLOCK), None);
        assert_eq!(base.chunk_iovas(u64::MAX - BLOCK + 1, BLOCK), None);
        assert_eq!(base.chunk_iovas(0, 0), None);
    }
}
