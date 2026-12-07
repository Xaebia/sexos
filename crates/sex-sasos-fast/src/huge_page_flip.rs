//! Zero-copy 2 MiB huge-page ownership transfer via PKU key flipping.
//!
//! In a SASOS, multi-megabyte media frames (`dav1d -> sexdisplay -> sexgpu-nv`)
//! and gigabyte LLM weight slabs (`sexdrive -> sexfiles -> zebra`) never need
//! `memcpy` or page-table unmap/remap across protection domains. Transferring
//! ownership atomically retags the 2 MiB PDE protection key and updates the
//! exclusive owner, guaranteeing:
//! - `bytes_copied == 0`
//! - Strict zero-aliasing (never writable in two PDs simultaneously)
//! - Exact `512x` dTLB entry savings compared to 4 KiB pages.

use crate::pku_direct_ipc::{
    compute_domain_pkru, pkru_allows_write, KERNEL_SHARED_RO_KEY, MAX_DOMAINS, MAX_PKU_KEYS,
};

/// Standard 4 KiB base page size in bytes.
pub const PAGE_4K_BYTES: u64 = 4_096;

/// x86_64 2 MiB huge-page size in bytes (`2_097_152`).
pub const HUGE_PAGE_2M_BYTES: u64 = 2_097_152;

/// Exact dTLB entry reduction ratio (`2 MiB / 4 KiB = 512`).
pub const DTLB_SAVINGS_FACTOR: u64 = HUGE_PAGE_2M_BYTES / PAGE_4K_BYTES;

/// Maximum number of tracked 2 MiB huge-page slabs.
pub const MAX_SLABS: usize = 64;

/// Errors returned by [`HugePagePkuFlipper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HugePageError {
    /// Key `0` is reserved for kernel/shared-RO.
    ReservedKernelKey,
    /// PKU key is outside `1..=15`.
    KeyOutOfRange,
    /// Protection domain table is full.
    DomainTableFull,
    /// Domain ID is already registered.
    DuplicateDomainId,
    /// Another domain already owns this PKU key (would violate zero-aliasing).
    DuplicatePkuKey,
    /// Domain ID is not registered.
    UnknownDomain,
    /// Slab table is full.
    SlabTableFull,
    /// Slab ID is already registered.
    DuplicateSlabId,
    /// Slab ID does not exist.
    UnknownSlab,
    /// Base virtual address is not aligned to `2 MiB` (`2_097_152 B`).
    UnalignedBaseAddress,
    /// Slab size must be non-zero and a multiple of `2 MiB`.
    InvalidSlabSize,
    /// Base address + size overflows `u64`.
    AddressOverflow,
    /// Virtual address range overlaps an already registered slab.
    SlabOverlap,
    /// `from_pd` is not the current exclusive owner of the slab.
    NotCurrentOwner,
    /// Flipping ownership from a domain to itself is a no-op error.
    SameDomainFlip,
}

/// Public immutable snapshot of a registered 2 MiB huge-page slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabInfo {
    pub slab_id: u32,
    pub base_vaddr: u64,
    pub size_bytes: u64,
    pub owner_pd: u16,
    pub pku_key: u8,
    pub huge_pages: u64,
    pub equivalent_4k_pages: u64,
    pub dtlb_entries_saved: u64,
    pub generation: u32,
    pub flip_count: u64,
}

/// Receipt returned by [`HugePagePkuFlipper::flip_ownership`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlipReceipt {
    pub slab_id: u32,
    pub from_pd: u16,
    pub to_pd: u16,
    pub old_pku_key: u8,
    pub new_pku_key: u8,
    pub size_bytes: u64,
    /// Always `0`: ownership transfers via PKU retag with zero copies.
    pub bytes_copied: u64,
    pub huge_pages_count: u64,
    pub equivalent_4k_pages: u64,
    /// Exact dTLB entries saved (`equivalent_4k_pages - huge_pages_count`).
    pub dtlb_entries_saved: u64,
    /// Exact ratio (`512x` vs 4 KiB pages).
    pub dtlb_savings_ratio: u64,
    pub generation: u32,
}

#[derive(Debug, Clone, Copy)]
struct PdKeyEntry {
    pd_id: u16,
    pku_key: u8,
    pkru: u32,
    active: bool,
}

impl PdKeyEntry {
    const EMPTY: Self = Self {
        pd_id: 0,
        pku_key: 0,
        pkru: 0,
        active: false,
    };
}

#[derive(Debug, Clone, Copy)]
struct SlabEntry {
    slab_id: u32,
    base_vaddr: u64,
    size_bytes: u64,
    owner_pd: u16,
    pku_key: u8,
    generation: u32,
    flip_count: u64,
    active: bool,
}

impl SlabEntry {
    const EMPTY: Self = Self {
        slab_id: 0,
        base_vaddr: 0,
        size_bytes: 0,
        owner_pd: 0,
        pku_key: 0,
        generation: 0,
        flip_count: 0,
        active: false,
    };

    const fn to_info(self) -> SlabInfo {
        let huge_pages = self.size_bytes / HUGE_PAGE_2M_BYTES;
        let equivalent_4k_pages = self.size_bytes / PAGE_4K_BYTES;
        SlabInfo {
            slab_id: self.slab_id,
            base_vaddr: self.base_vaddr,
            size_bytes: self.size_bytes,
            owner_pd: self.owner_pd,
            pku_key: self.pku_key,
            huge_pages,
            equivalent_4k_pages,
            dtlb_entries_saved: equivalent_4k_pages - huge_pages,
            generation: self.generation,
            flip_count: self.flip_count,
        }
    }
}

/// Manages 2 MiB huge-page slabs and atomic zero-copy PKU ownership flips.
pub struct HugePagePkuFlipper {
    domains: [PdKeyEntry; MAX_DOMAINS],
    domain_count: usize,
    slabs: [SlabEntry; MAX_SLABS],
    slab_count: usize,
    total_flips: u64,
    total_bytes_copied: u64,
}

impl Default for HugePagePkuFlipper {
    fn default() -> Self {
        Self::new()
    }
}

impl HugePagePkuFlipper {
    /// Creates an empty huge-page PKU flipper.
    pub const fn new() -> Self {
        Self {
            domains: [PdKeyEntry::EMPTY; MAX_DOMAINS],
            domain_count: 0,
            slabs: [SlabEntry::EMPTY; MAX_SLABS],
            slab_count: 0,
            total_flips: 0,
            total_bytes_copied: 0,
        }
    }

    /// Registers a protection domain with its exclusive writable PKU key (`1..=15`).
    pub fn register_pd(&mut self, pd_id: u16, pku_key: u8) -> Result<(), HugePageError> {
        if pku_key == KERNEL_SHARED_RO_KEY {
            return Err(HugePageError::ReservedKernelKey);
        }
        if (pku_key as usize) >= MAX_PKU_KEYS {
            return Err(HugePageError::KeyOutOfRange);
        }

        let mut i = 0;
        while i < self.domain_count {
            if self.domains[i].active {
                if self.domains[i].pd_id == pd_id {
                    return Err(HugePageError::DuplicateDomainId);
                }
                if self.domains[i].pku_key == pku_key {
                    return Err(HugePageError::DuplicatePkuKey);
                }
            }
            i += 1;
        }

        if self.domain_count >= MAX_DOMAINS {
            return Err(HugePageError::DomainTableFull);
        }

        // Each PD can only write its own exclusive PKU key (and read kernel key 0).
        let pkru = match compute_domain_pkru(pku_key, 1u16 << KERNEL_SHARED_RO_KEY) {
            Ok(v) => v,
            Err(_) => return Err(HugePageError::KeyOutOfRange),
        };

        self.domains[self.domain_count] = PdKeyEntry {
            pd_id,
            pku_key,
            pkru,
            active: true,
        };
        self.domain_count += 1;
        Ok(())
    }

    /// Registers a `2 MiB`-aligned huge-page slab owned exclusively by `initial_owner_pd`.
    pub fn register_slab(
        &mut self,
        slab_id: u32,
        base_vaddr: u64,
        size_bytes: u64,
        initial_owner_pd: u16,
    ) -> Result<SlabInfo, HugePageError> {
        if (base_vaddr & (HUGE_PAGE_2M_BYTES - 1)) != 0 {
            return Err(HugePageError::UnalignedBaseAddress);
        }
        if size_bytes == 0 || (size_bytes & (HUGE_PAGE_2M_BYTES - 1)) != 0 {
            return Err(HugePageError::InvalidSlabSize);
        }
        let end_vaddr = base_vaddr
            .checked_add(size_bytes)
            .ok_or(HugePageError::AddressOverflow)?;

        let owner_idx = self
            .find_domain_index(initial_owner_pd)
            .ok_or(HugePageError::UnknownDomain)?;
        let owner_key = self.domains[owner_idx].pku_key;

        let mut i = 0;
        while i < self.slab_count {
            let s = self.slabs[i];
            if s.active {
                if s.slab_id == slab_id {
                    return Err(HugePageError::DuplicateSlabId);
                }
                let s_end = s.base_vaddr + s.size_bytes;
                if base_vaddr < s_end && end_vaddr > s.base_vaddr {
                    return Err(HugePageError::SlabOverlap);
                }
            }
            i += 1;
        }

        if self.slab_count >= MAX_SLABS {
            return Err(HugePageError::SlabTableFull);
        }

        let entry = SlabEntry {
            slab_id,
            base_vaddr,
            size_bytes,
            owner_pd: initial_owner_pd,
            pku_key: owner_key,
            generation: 1,
            flip_count: 0,
            active: true,
        };
        self.slabs[self.slab_count] = entry;
        self.slab_count += 1;
        Ok(entry.to_info())
    }

    /// Atomically flips ownership and PKU key tag of `slab_id` from `from_pd`
    /// to `to_pd` with `bytes_copied == 0` and strict zero-aliasing.
    pub fn flip_ownership(
        &mut self,
        slab_id: u32,
        from_pd: u16,
        to_pd: u16,
    ) -> Result<FlipReceipt, HugePageError> {
        if from_pd == to_pd {
            return Err(HugePageError::SameDomainFlip);
        }

        let slab_idx = self
            .find_slab_index(slab_id)
            .ok_or(HugePageError::UnknownSlab)?;
        let to_idx = self
            .find_domain_index(to_pd)
            .ok_or(HugePageError::UnknownDomain)?;

        if self.slabs[slab_idx].owner_pd != from_pd {
            return Err(HugePageError::NotCurrentOwner);
        }

        let old_pku_key = self.slabs[slab_idx].pku_key;
        let new_pku_key = self.domains[to_idx].pku_key;

        // Atomic ownership + PKU key retag (zero bytes copied).
        self.slabs[slab_idx].owner_pd = to_pd;
        self.slabs[slab_idx].pku_key = new_pku_key;
        self.slabs[slab_idx].generation = self.slabs[slab_idx].generation.wrapping_add(1);
        self.slabs[slab_idx].flip_count += 1;
        self.total_flips += 1;

        let size_bytes = self.slabs[slab_idx].size_bytes;
        let huge_pages_count = size_bytes / HUGE_PAGE_2M_BYTES;
        let equivalent_4k_pages = size_bytes / PAGE_4K_BYTES;
        let dtlb_entries_saved = equivalent_4k_pages - huge_pages_count;

        Ok(FlipReceipt {
            slab_id,
            from_pd,
            to_pd,
            old_pku_key,
            new_pku_key,
            size_bytes,
            bytes_copied: 0,
            huge_pages_count,
            equivalent_4k_pages,
            dtlb_entries_saved,
            dtlb_savings_ratio: DTLB_SAVINGS_FACTOR,
            generation: self.slabs[slab_idx].generation,
        })
    }

    /// Returns the current [`SlabInfo`] for `slab_id`.
    pub fn slab_info(&self, slab_id: u32) -> Result<SlabInfo, HugePageError> {
        let idx = self
            .find_slab_index(slab_id)
            .ok_or(HugePageError::UnknownSlab)?;
        Ok(self.slabs[idx].to_info())
    }

    /// Counts how many registered PDs currently have write access to `slab_id`'s
    /// PKU key. Strict zero-aliasing invariant: MUST always equal `1`.
    pub fn writable_owners_for_slab(&self, slab_id: u32) -> Result<usize, HugePageError> {
        let idx = self
            .find_slab_index(slab_id)
            .ok_or(HugePageError::UnknownSlab)?;
        let key = self.slabs[idx].pku_key;

        let mut writers = 0usize;
        let mut i = 0;
        while i < self.domain_count {
            if self.domains[i].active && pkru_allows_write(self.domains[i].pkru, key) {
                writers += 1;
            }
            i += 1;
        }
        Ok(writers)
    }

    /// Returns `true` if `pd_id` currently has write access to `slab_id`.
    pub fn pd_can_write_slab(&self, pd_id: u16, slab_id: u32) -> Result<bool, HugePageError> {
        let pd_idx = self
            .find_domain_index(pd_id)
            .ok_or(HugePageError::UnknownDomain)?;
        let slab_idx = self
            .find_slab_index(slab_id)
            .ok_or(HugePageError::UnknownSlab)?;
        Ok(pkru_allows_write(
            self.domains[pd_idx].pkru,
            self.slabs[slab_idx].pku_key,
        ))
    }

    /// Total ownership flips completed.
    pub const fn total_flips(&self) -> u64 {
        self.total_flips
    }

    /// Total bytes copied across all ownership flips (always `0`).
    pub const fn total_bytes_copied(&self) -> u64 {
        self.total_bytes_copied
    }

    /// Sum of dTLB entries saved across all currently registered 2 MiB slabs.
    pub fn total_dtlb_entries_saved(&self) -> u64 {
        let mut saved = 0u64;
        let mut i = 0;
        while i < self.slab_count {
            if self.slabs[i].active {
                let info = self.slabs[i].to_info();
                saved += info.dtlb_entries_saved;
            }
            i += 1;
        }
        saved
    }

    fn find_domain_index(&self, pd_id: u16) -> Option<usize> {
        let mut i = 0;
        while i < self.domain_count {
            if self.domains[i].active && self.domains[i].pd_id == pd_id {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_slab_index(&self, slab_id: u32) -> Option<usize> {
        let mut i = 0;
        while i < self.slab_count {
            if self.slabs[i].active && self.slabs[i].slab_id == slab_id {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PD_DAV1D: u16 = 10;
    const PD_SEXDISPLAY: u16 = 11;
    const PD_SEXGPU_NV: u16 = 12;

    const PD_SEXDRIVE: u16 = 20;
    const PD_SEXFILES: u16 = 21;
    const PD_ZEBRA: u16 = 22;

    #[test]
    fn video_4k_zero_copy_pipeline_dav1d_to_sexdisplay_to_sexgpu_nv() {
        let mut flipper = HugePagePkuFlipper::new();
        flipper.register_pd(PD_DAV1D, 1).unwrap();
        flipper.register_pd(PD_SEXDISPLAY, 2).unwrap();
        flipper.register_pd(PD_SEXGPU_NV, 3).unwrap();

        // 4K RGBA frame buffer slab: 32 MiB = 16 huge pages.
        let frame_size = 16 * HUGE_PAGE_2M_BYTES;
        let info = flipper
            .register_slab(100, 0x0000_1000_0000_0000, frame_size, PD_DAV1D)
            .unwrap();
        assert_eq!(info.huge_pages, 16);
        assert_eq!(info.equivalent_4k_pages, 8_192);
        assert_eq!(info.dtlb_entries_saved, 8_176);

        // dav1d -> sexdisplay
        let r1 = flipper
            .flip_ownership(100, PD_DAV1D, PD_SEXDISPLAY)
            .unwrap();
        assert_eq!(r1.bytes_copied, 0);
        assert_eq!(r1.old_pku_key, 1);
        assert_eq!(r1.new_pku_key, 2);
        assert_eq!(r1.dtlb_savings_ratio, 512);
        assert_eq!(r1.dtlb_entries_saved, 8_176);
        assert_eq!(flipper.writable_owners_for_slab(100).unwrap(), 1);
        assert!(!flipper.pd_can_write_slab(PD_DAV1D, 100).unwrap());
        assert!(flipper.pd_can_write_slab(PD_SEXDISPLAY, 100).unwrap());

        // sexdisplay -> sexgpu-nv
        let r2 = flipper
            .flip_ownership(100, PD_SEXDISPLAY, PD_SEXGPU_NV)
            .unwrap();
        assert_eq!(r2.bytes_copied, 0);
        assert_eq!(r2.old_pku_key, 2);
        assert_eq!(r2.new_pku_key, 3);
        assert_eq!(flipper.writable_owners_for_slab(100).unwrap(), 1);
        assert!(!flipper.pd_can_write_slab(PD_SEXDISPLAY, 100).unwrap());
        assert!(flipper.pd_can_write_slab(PD_SEXGPU_NV, 100).unwrap());

        assert_eq!(flipper.total_flips(), 2);
        assert_eq!(flipper.total_bytes_copied(), 0);
    }

    #[test]
    fn llm_8b_weights_zero_copy_pipeline_sexdrive_to_sexfiles_to_zebra() {
        let mut flipper = HugePagePkuFlipper::new();
        flipper.register_pd(PD_SEXDRIVE, 4).unwrap();
        flipper.register_pd(PD_SEXFILES, 5).unwrap();
        flipper.register_pd(PD_ZEBRA, 6).unwrap();

        // 4 GiB quantized 8B LLM weight slab = 2,048 huge pages.
        let weights_size = 2_048 * HUGE_PAGE_2M_BYTES;
        flipper
            .register_slab(200, 0x0000_2000_0000_0000, weights_size, PD_SEXDRIVE)
            .unwrap();

        let r1 = flipper
            .flip_ownership(200, PD_SEXDRIVE, PD_SEXFILES)
            .unwrap();
        assert_eq!(r1.bytes_copied, 0);
        assert_eq!(r1.huge_pages_count, 2_048);
        assert_eq!(r1.equivalent_4k_pages, 1_048_576);
        assert_eq!(r1.dtlb_entries_saved, 1_046_528);
        assert_eq!(r1.dtlb_savings_ratio, DTLB_SAVINGS_FACTOR);

        let r2 = flipper.flip_ownership(200, PD_SEXFILES, PD_ZEBRA).unwrap();
        assert_eq!(r2.bytes_copied, 0);
        assert_eq!(flipper.slab_info(200).unwrap().owner_pd, PD_ZEBRA);
        assert_eq!(flipper.slab_info(200).unwrap().flip_count, 2);
        assert_eq!(flipper.writable_owners_for_slab(200).unwrap(), 1);
        assert_eq!(flipper.total_bytes_copied(), 0);
        assert_eq!(flipper.total_dtlb_entries_saved(), 1_046_528);
    }

    #[test]
    fn rejects_unaligned_base_address_and_non_2m_sizes() {
        let mut flipper = HugePagePkuFlipper::new();
        flipper.register_pd(1, 1).unwrap();

        // Unaligned by 4 KiB.
        assert_eq!(
            flipper.register_slab(1, HUGE_PAGE_2M_BYTES + PAGE_4K_BYTES, HUGE_PAGE_2M_BYTES, 1),
            Err(HugePageError::UnalignedBaseAddress)
        );
        // Zero size.
        assert_eq!(
            flipper.register_slab(2, HUGE_PAGE_2M_BYTES, 0, 1),
            Err(HugePageError::InvalidSlabSize)
        );
        // Non-2MiB-multiple size (3 MiB).
        assert_eq!(
            flipper.register_slab(3, HUGE_PAGE_2M_BYTES, 3 * 1_048_576, 1),
            Err(HugePageError::InvalidSlabSize)
        );
    }

    #[test]
    fn rejects_overlapping_slab_virtual_ranges() {
        let mut flipper = HugePagePkuFlipper::new();
        flipper.register_pd(1, 1).unwrap();

        flipper
            .register_slab(1, 10 * HUGE_PAGE_2M_BYTES, 4 * HUGE_PAGE_2M_BYTES, 1)
            .unwrap();

        // Overlaps tail of slab 1.
        assert_eq!(
            flipper.register_slab(2, 13 * HUGE_PAGE_2M_BYTES, 2 * HUGE_PAGE_2M_BYTES, 1),
            Err(HugePageError::SlabOverlap)
        );
        // Adjacent non-overlapping slab succeeds.
        flipper
            .register_slab(3, 14 * HUGE_PAGE_2M_BYTES, 2 * HUGE_PAGE_2M_BYTES, 1)
            .unwrap();
    }

    #[test]
    fn rejects_stale_owner_and_self_flip_and_duplicate_pku_key() {
        let mut flipper = HugePagePkuFlipper::new();
        flipper.register_pd(1, 7).unwrap();
        assert_eq!(
            flipper.register_pd(2, 7),
            Err(HugePageError::DuplicatePkuKey)
        );
        assert_eq!(
            flipper.register_pd(2, 0),
            Err(HugePageError::ReservedKernelKey)
        );
        flipper.register_pd(2, 8).unwrap();

        flipper
            .register_slab(1, 2 * HUGE_PAGE_2M_BYTES, HUGE_PAGE_2M_BYTES, 1)
            .unwrap();

        assert_eq!(
            flipper.flip_ownership(1, 1, 1),
            Err(HugePageError::SameDomainFlip)
        );
        assert_eq!(
            flipper.flip_ownership(1, 2, 1),
            Err(HugePageError::NotCurrentOwner)
        );

        // Legitimate flip 1 -> 2, then stale attempt by 1 fails.
        flipper.flip_ownership(1, 1, 2).unwrap();
        assert_eq!(
            flipper.flip_ownership(1, 1, 2),
            Err(HugePageError::NotCurrentOwner)
        );
    }

    #[test]
    fn exact_512x_dtlb_savings_for_single_2m_huge_page() {
        let mut flipper = HugePagePkuFlipper::new();
        flipper.register_pd(1, 1).unwrap();
        flipper.register_pd(2, 2).unwrap();
        flipper
            .register_slab(1, 0x4000_0000, HUGE_PAGE_2M_BYTES, 1)
            .unwrap();

        let receipt = flipper.flip_ownership(1, 1, 2).unwrap();
        assert_eq!(receipt.huge_pages_count, 1);
        assert_eq!(receipt.equivalent_4k_pages, 512);
        assert_eq!(receipt.dtlb_entries_saved, 511);
        assert_eq!(receipt.dtlb_savings_ratio, 512);
        assert_eq!(receipt.bytes_copied, 0);
    }
}
