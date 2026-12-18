// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ampere (`GA10x`) GMMU v2 page-table descriptors and walker.
//!
//! Ampere uses a 5-level GPU virtual address space (49-bit VA; 48-bit subset
//! when only PD3 entries 0..1 are used):
//!
//! ```text
//!   bits 48:47 -> PD3 (root, 4 entries x 8 B, 128 TiB / entry)
//!   bits 46:38 -> PD2 (512 entries x 8 B, 256 GiB / entry)
//!   bits 37:29 -> PD1 (512 entries x 8 B, 512 MiB / entry)
//!   bits 28:21 -> PD0 (256 dual-entries x 16 B, 2 MiB / entry)
//!   bits 20:12 -> PTE (512 entries x 8 B, 4 KiB / entry)
//!   bits 11:0  -> 4 KiB page offset
//! ```
//!
//! Each PD0 entry is 128 bits (`[u64; 2]`):
//! - Word 0 (`lo`): either a 2 MiB leaf PTE (`bit 0 == 1`) or a 64 KiB big-page
//!   PDE (`bit 0 == 0`).
//! - Word 1 (`hi`): 4 KiB small-page PDE (`bit 0 == 0`).
//!
//! Physical addresses are shifted right by 4 bits and placed in bits `53:8`
//! (since every table and page is at least 4 KiB aligned, bits `11:0` are zero
//! and bit 12 lands at bit 8).
//!
//! Sources (re-implemented in Rust, `#![no_std]`, zero dependencies):
//! - `alesha-pro/llm.asm` (`00-engine/baremetal/drivers/nvidia_ga10x/gmmu_v2.asm`, MIT);
//! - NVIDIA `open-gpu-kernel-modules` (`uvm_ampere_mmu.c`, `uvm_turing_mmu.c`, MIT/GPL).

use crate::{rd64, wr64, Error};

/// Standard 4 KiB GPU page / page-table size.
pub const PAGE_SIZE_4K: usize = 4096;
/// Large 64 KiB ("big") GPU page size.
pub const PAGE_SIZE_64K: usize = 64 * 1024;
/// Huge 2 MiB GPU page size (leaf directly in PD0).
pub const PAGE_SIZE_2M: usize = 2 * 1024 * 1024;

/// Maximum GPU virtual address width supported by Ampere GMMU v2 (49 bits).
pub const VA_BITS: u32 = 49;
/// Maximum physical address width for video memory (FB / GDDR6X, 37 bits = 128 GiB).
pub const VIDMEM_PA_BITS: u32 = 37;
/// Maximum physical address width for system memory (58 bits).
pub const SYSMEM_PA_BITS: u32 = 58;

/// Bit mask of the shifted physical address field in a 64-bit PDE/PTE (bits 53:8).
pub const ADDR_FIELD_MASK: u64 = 0x003f_ffff_ffff_ff00;

/// Bit 0: 1 = leaf PTE (valid translation), 0 = directory pointer (PDE) or invalid.
pub const ENTRY_VALID_LEAF: u64 = 1 << 0;
/// Bit 3: volatile (bypass GPU L2 caching; required for coherent sysmem / UVM pointers).
pub const ENTRY_VOLATILE: u64 = 1 << 3;
/// Bit 5: `NO_ATS` / raw non-ATS PDE policy flag.
pub const PDE_NO_ATS: u64 = 1 << 5;
/// Default generic pitch-linear memory kind (`NV_MMU_PTE_KIND_GENERIC_MEMORY = 6`).
pub const PTE_KIND_GENERIC_MEMORY: u8 = 6;

/// Leaf PTE backing memory aperture (bits `2:1`).
///
/// Note that Ampere encodes video memory as `0` in leaf PTEs, whereas directory
/// pointers (PDEs) encode video memory as `1` (see [`PdeAperture`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PteAperture {
    /// Local GPU video memory (FB / VRAM).
    VideoMemory = 0,
    /// Coherent system memory (PCIe / host RAM).
    SysmemCoherent = 2,
    /// Non-coherent system memory.
    SysmemNonCoherent = 3,
}

impl PteAperture {
    pub const fn from_bits(bits: u64) -> Option<Self> {
        match bits & 0x3 {
            0 => Some(Self::VideoMemory),
            2 => Some(Self::SysmemCoherent),
            3 => Some(Self::SysmemNonCoherent),
            _ => None,
        }
    }

    pub const fn pa_bits(self) -> u32 {
        match self {
            Self::VideoMemory => VIDMEM_PA_BITS,
            Self::SysmemCoherent | Self::SysmemNonCoherent => SYSMEM_PA_BITS,
        }
    }
}

/// Page-directory pointer (PDE) backing memory aperture (bits `2:1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PdeAperture {
    /// Empty / not present.
    Invalid = 0,
    /// Child page table lives in GPU video memory (FB / VRAM).
    VideoMemory = 1,
    /// Child page table lives in coherent system memory.
    SysmemCoherent = 2,
    /// Child page table lives in non-coherent system memory.
    SysmemNonCoherent = 3,
}

impl PdeAperture {
    pub const fn from_bits(bits: u64) -> Option<Self> {
        match bits & 0x3 {
            0 => Some(Self::Invalid),
            1 => Some(Self::VideoMemory),
            2 => Some(Self::SysmemCoherent),
            3 => Some(Self::SysmemNonCoherent),
            _ => None,
        }
    }

    pub const fn pa_bits(self) -> u32 {
        match self {
            Self::Invalid => 0,
            Self::VideoMemory => VIDMEM_PA_BITS,
            Self::SysmemCoherent | Self::SysmemNonCoherent => SYSMEM_PA_BITS,
        }
    }
}

/// Pointer policy for intermediate page-directory entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerPolicy {
    /// Raw driver `NO_ATS` convention (sets bit 5 on PDEs / dual-PDE lo word).
    RawNoAts,
    /// Ampere UVM volatile pointer convention (sets bit 3 on PDEs).
    UvmVolatile,
}

/// Supported leaf page sizes for GMMU v2 mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageSize {
    /// 4 KiB small page (mapped in 5th-level PTE table via PD0 upper qword).
    Small4K,
    /// 64 KiB big page (mapped in big PTE table via PD0 lower qword).
    Big64K,
    /// 2 MiB huge page (mapped directly as a leaf in PD0 lower qword).
    Huge2M,
}

impl PageSize {
    pub const fn shift(self) -> u32 {
        match self {
            Self::Small4K => 12,
            Self::Big64K => 16,
            Self::Huge2M => 21,
        }
    }

    pub const fn bytes(self) -> u64 {
        1u64 << self.shift()
    }
}

/// Breakdown of a 49-bit Ampere GPU virtual address into GMMU v2 level indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaIndices {
    /// PD3 index (bits `48:47`, `0..4`).
    pub pd3: usize,
    /// PD2 index (bits `46:38`, `0..512`).
    pub pd2: usize,
    /// PD1 index (bits `37:29`, `0..512`).
    pub pd1: usize,
    /// PD0 dual-entry index (bits `28:21`, `0..256`).
    pub pd0: usize,
    /// 4 KiB PTE index (bits `20:12`, `0..512`).
    pub pte_4k: usize,
    /// 64 KiB big-page PTE index (bits `20:16`, `0..32`).
    pub pte_64k: usize,
    /// Byte offset inside a 4 KiB page (bits `11:0`).
    pub offset_4k: u64,
    /// Byte offset inside a 2 MiB page (bits `20:0`).
    pub offset_2m: u64,
}

impl VaIndices {
    /// Split a GPU virtual address into its 5-level indices.
    ///
    /// Returns `None` if `va` exceeds the 49-bit VA range (`va >> 49 != 0`).
    pub const fn split(va: u64) -> Option<Self> {
        if (va >> VA_BITS) != 0 {
            return None;
        }
        Some(Self {
            pd3: ((va >> 47) & 0x3) as usize,
            pd2: ((va >> 38) & 0x1ff) as usize,
            pd1: ((va >> 29) & 0x1ff) as usize,
            pd0: ((va >> 21) & 0xff) as usize,
            pte_4k: ((va >> 12) & 0x1ff) as usize,
            pte_64k: ((va >> 16) & 0x1f) as usize,
            offset_4k: va & 0xfff,
            offset_2m: va & 0x1f_ffff,
        })
    }

    /// Reconstruct the 4 KiB-aligned GPU virtual address from 5-level indices.
    pub const fn join_4k(pd3: usize, pd2: usize, pd1: usize, pd0: usize, pte_4k: usize) -> u64 {
        ((pd3 as u64 & 0x3) << 47)
            | ((pd2 as u64 & 0x1ff) << 38)
            | ((pd1 as u64 & 0x1ff) << 29)
            | ((pd0 as u64 & 0xff) << 21)
            | ((pte_4k as u64 & 0x1ff) << 12)
    }

    /// Reconstruct the 2 MiB-aligned GPU virtual address from 4-level indices.
    pub const fn join_2m(pd3: usize, pd2: usize, pd1: usize, pd0: usize) -> u64 {
        ((pd3 as u64 & 0x3) << 47)
            | ((pd2 as u64 & 0x1ff) << 38)
            | ((pd1 as u64 & 0x1ff) << 29)
            | ((pd0 as u64 & 0xff) << 21)
    }
}

/// Decoded 64-bit leaf Page Table Entry (4 KiB PTE or 2 MiB PD0 leaf).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pte {
    /// Physical address (must be aligned to the page size).
    pub phys_addr: u64,
    /// Backing memory aperture (FB or system memory).
    pub aperture: PteAperture,
    /// Volatile bit (bypass GPU L2 cache; true for coherent host-visible memory).
    pub volatile: bool,
    /// Memory kind (bits `63:56`; [`PTE_KIND_GENERIC_MEMORY`] = `6` for pitch linear).
    pub kind: u8,
}

impl Pte {
    /// Construct a standard linear PTE with [`PTE_KIND_GENERIC_MEMORY`].
    pub const fn linear(phys_addr: u64, aperture: PteAperture, volatile: bool) -> Self {
        Self { phys_addr, aperture, volatile, kind: PTE_KIND_GENERIC_MEMORY }
    }

    /// Encode this leaf PTE into its 64-bit hardware descriptor.
    ///
    /// Returns `None` if `phys_addr` is not 4 KiB aligned or exceeds the
    /// aperture's physical address width.
    pub const fn encode(self) -> Option<u64> {
        if (self.phys_addr & 0xfff) != 0 {
            return None;
        }
        if (self.phys_addr >> self.aperture.pa_bits()) != 0 {
            return None;
        }
        let mut raw = ENTRY_VALID_LEAF;
        raw |= (self.aperture as u64) << 1;
        if self.volatile {
            raw |= ENTRY_VOLATILE;
        }
        raw |= (self.phys_addr >> 4) & ADDR_FIELD_MASK;
        raw |= (self.kind as u64) << 56;
        Some(raw)
    }

    /// Decode a 64-bit hardware leaf PTE. Returns `None` if bit 0 is clear or
    /// the aperture encoding is reserved (`1`).
    pub const fn decode(raw: u64) -> Option<Self> {
        if (raw & ENTRY_VALID_LEAF) == 0 {
            return None;
        }
        let Some(aperture) = PteAperture::from_bits(raw >> 1) else {
            return None;
        };
        let phys_addr = (raw & ADDR_FIELD_MASK) << 4;
        let volatile = (raw & ENTRY_VOLATILE) != 0;
        let kind = (raw >> 56) as u8;
        Some(Self { phys_addr, aperture, volatile, kind })
    }
}

/// Decoded 64-bit Page Directory Entry (PD3 / PD2 / PD1 pointer, or half of PD0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pde {
    /// Physical address of the child table (4 KiB aligned).
    pub table_addr: u64,
    /// Aperture where the child table resides (must not be `Invalid` to encode).
    pub aperture: PdeAperture,
    /// Volatile bit (bit 3, UVM volatile pointer policy).
    pub volatile: bool,
    /// `NO_ATS` flag (bit 5, raw non-ATS pointer policy).
    pub no_ats: bool,
}

impl Pde {
    /// Construct a PDE using a [`PointerPolicy`].
    pub const fn with_policy(table_addr: u64, aperture: PdeAperture, policy: PointerPolicy) -> Self {
        match policy {
            PointerPolicy::RawNoAts => Self { table_addr, aperture, volatile: false, no_ats: true },
            PointerPolicy::UvmVolatile => Self { table_addr, aperture, volatile: true, no_ats: false },
        }
    }

    /// Encode this PDE into its 64-bit hardware descriptor.
    pub const fn encode(self) -> Option<u64> {
        if matches!(self.aperture, PdeAperture::Invalid) {
            return None;
        }
        if (self.table_addr & 0xfff) != 0 {
            return None;
        }
        if (self.table_addr >> self.aperture.pa_bits()) != 0 {
            return None;
        }
        let mut raw = (self.aperture as u64) << 1;
        if self.volatile {
            raw |= ENTRY_VOLATILE;
        }
        if self.no_ats {
            raw |= PDE_NO_ATS;
        }
        raw |= (self.table_addr >> 4) & ADDR_FIELD_MASK;
        Some(raw)
    }

    /// Decode a 64-bit hardware PDE. Returns `None` if it is a leaf (`bit 0 == 1`)
    /// or empty (`aperture == Invalid`).
    pub const fn decode(raw: u64) -> Option<Self> {
        if (raw & ENTRY_VALID_LEAF) != 0 {
            return None;
        }
        let Some(aperture) = PdeAperture::from_bits(raw >> 1) else {
            return None;
        };
        if matches!(aperture, PdeAperture::Invalid) {
            return None;
        }
        let table_addr = (raw & ADDR_FIELD_MASK) << 4;
        let volatile = (raw & ENTRY_VOLATILE) != 0;
        let no_ats = (raw & PDE_NO_ATS) != 0;
        Some(Self { table_addr, aperture, volatile, no_ats })
    }
}

/// 128-bit Dual-PDE at level PD0 (covers 2 MiB of GPU virtual address space).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualPde {
    /// Empty / unmapped 2 MiB region.
    Empty,
    /// Direct 2 MiB huge-page leaf stored in word 0 (`lo`).
    Huge2M(Pte),
    /// Directory pointing to big (64 KiB) and/or small (4 KiB) PTE tables.
    SubTables {
        /// Big-page (64 KiB) PTE table pointer (word 0), if present.
        big: Option<Pde>,
        /// Small-page (4 KiB) PTE table pointer (word 1), if present.
        small: Option<Pde>,
        /// Set bit 5 (`NO_ATS`) on word 0 when `big` is `None` (raw policy).
        raw_no_ats_lo: bool,
    },
}

impl DualPde {
    /// Encode into `[lo, hi]` 64-bit hardware words.
    pub const fn encode(self) -> Option<[u64; 2]> {
        match self {
            Self::Empty => Some([0, 0]),
            Self::Huge2M(pte) => {
                // 2 MiB leaf must be 2 MiB aligned.
                if (pte.phys_addr & (PAGE_SIZE_2M as u64 - 1)) != 0 {
                    return None;
                }
                match pte.encode() {
                    Some(lo) => Some([lo, 0]),
                    None => None,
                }
            }
            Self::SubTables { big, small, raw_no_ats_lo } => {
                let lo = match big {
                    Some(p) => match p.encode() {
                        Some(v) => v,
                        None => return None,
                    },
                    None => if raw_no_ats_lo { PDE_NO_ATS } else { 0 },
                };
                let hi = match small {
                    Some(p) => match p.encode() {
                        Some(v) => v,
                        None => return None,
                    },
                    None => 0,
                };
                Some([lo, hi])
            }
        }
    }

    /// Decode a 128-bit PD0 entry `[lo, hi]`.
    pub const fn decode(words: [u64; 2]) -> Option<Self> {
        let [lo, hi] = words;
        if (lo & ENTRY_VALID_LEAF) != 0 {
            if hi != 0 {
                return None;
            }
            return match Pte::decode(lo) {
                Some(pte) => Some(Self::Huge2M(pte)),
                None => None,
            };
        }
        let big = Pde::decode(lo);
        let small = Pde::decode(hi);
        let raw_no_ats_lo = big.is_none() && (lo & PDE_NO_ATS) != 0;
        if big.is_none() && small.is_none() && !raw_no_ats_lo {
            if lo == 0 && hi == 0 {
                Some(Self::Empty)
            } else {
                None
            }
        } else {
            Some(Self::SubTables { big, small, raw_no_ats_lo })
        }
    }
}

/// Result of walking a GPU virtual address through a [`PageTableArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkResult {
    /// Translated physical address (including page offset).
    pub phys_addr: u64,
    /// Backing memory aperture.
    pub aperture: PteAperture,
    /// Leaf page size (`4 KiB` or `2 MiB`).
    pub page_size: PageSize,
    /// Volatile bit from the leaf PTE.
    pub volatile: bool,
}

/// Contiguous, zero-heap Ampere GMMU v2 page-table arena.
///
/// Mirrors `gmmu_v2.asm` from `llm.asm`: page 0 of the arena is the root PD3
/// table (whose bus address `table_bus_base` is passed to GSP-RM's
/// `SET_PAGE_DIRECTORY` RPC). Subsequent 4 KiB pages are bump-allocated on
/// demand as `map_4k` / `map_2m` populate PD2, PD1, PD0, and PTE tables.
pub struct PageTableArena<'a> {
    buf: &'a mut [u8],
    table_bus_base: u64,
    capacity_pages: usize,
    used_pages: usize,
    table_aperture: PdeAperture,
    policy: PointerPolicy,
}

impl<'a> PageTableArena<'a> {
    /// Initialize a new page-table arena, zeroing page 0 (root PD3).
    pub fn init(
        buf: &'a mut [u8],
        table_bus_base: u64,
        table_aperture: PdeAperture,
        policy: PointerPolicy,
    ) -> Result<Self, Error> {
        if matches!(table_aperture, PdeAperture::Invalid) {
            return Err(Error::Gsp("gmmu: invalid table aperture"));
        }
        if (table_bus_base & 0xfff) != 0 {
            return Err(Error::Gsp("gmmu: table bus base not 4 KiB aligned"));
        }
        let capacity_pages = buf.len() / PAGE_SIZE_4K;
        if capacity_pages == 0 {
            return Err(Error::BufferTooSmall { need: PAGE_SIZE_4K, have: buf.len() });
        }
        let last_byte = table_bus_base
            .checked_add((capacity_pages as u64) * (PAGE_SIZE_4K as u64) - 1)
            .ok_or(Error::Gsp("gmmu: table arena address overflow"))?;
        if (last_byte >> table_aperture.pa_bits()) != 0 {
            return Err(Error::Gsp("gmmu: table arena exceeds aperture address width"));
        }
        buf[..PAGE_SIZE_4K].fill(0);
        Ok(Self {
            buf,
            table_bus_base,
            capacity_pages,
            used_pages: 1, // page 0 is root PD3
            table_aperture,
            policy,
        })
    }

    /// Physical/bus address of the root PD3 table (for `SET_PAGE_DIRECTORY`).
    pub fn pd3_bus_addr(&self) -> u64 { self.table_bus_base }

    /// Number of 4 KiB pages currently allocated in the arena.
    pub fn used_pages(&self) -> usize { self.used_pages }

    /// Total capacity of the arena in 4 KiB pages.
    pub fn capacity_pages(&self) -> usize { self.capacity_pages }

    /// Map a single 4 KiB page (`va -> pa`).
    pub fn map_4k(&mut self, va: u64, pa: u64, aperture: PteAperture, volatile: bool) -> Result<(), Error> {
        self.map_leaf(va, pa, PageSize::Small4K, aperture, volatile)
    }

    /// Map a single 2 MiB huge page (`va -> pa`) directly in PD0.
    pub fn map_2m(&mut self, va: u64, pa: u64, aperture: PteAperture, volatile: bool) -> Result<(), Error> {
        self.map_leaf(va, pa, PageSize::Huge2M, aperture, volatile)
    }

    fn alloc_page(&mut self) -> Result<(usize, u64), Error> {
        if self.used_pages >= self.capacity_pages {
            return Err(Error::BufferTooSmall {
                need: (self.used_pages + 1) * PAGE_SIZE_4K,
                have: self.capacity_pages * PAGE_SIZE_4K,
            });
        }
        let page_idx = self.used_pages;
        self.used_pages += 1;
        let off = page_idx * PAGE_SIZE_4K;
        self.buf[off..off + PAGE_SIZE_4K].fill(0);
        let bus = self.table_bus_base + (off as u64);
        Ok((off, bus))
    }

    fn decode_child_offset(&self, raw: u64) -> Option<usize> {
        let pde = Pde::decode(raw)?;
        if pde.aperture != self.table_aperture {
            return None;
        }
        let rel = pde.table_addr.checked_sub(self.table_bus_base)?;
        let page_idx = (rel as usize) / PAGE_SIZE_4K;
        if page_idx >= self.used_pages || (rel & 0xfff) != 0 {
            return None;
        }
        Some(rel as usize)
    }

    fn map_leaf(
        &mut self,
        va: u64,
        pa: u64,
        page_size: PageSize,
        aperture: PteAperture,
        volatile: bool,
    ) -> Result<(), Error> {
        if matches!(page_size, PageSize::Big64K) {
            return Err(Error::Gsp("gmmu: 64 KiB arena mapping not supported; use 4K or 2M"));
        }
        let align_mask = page_size.bytes() - 1;
        if ((va | pa) & align_mask) != 0 {
            return Err(Error::Gsp("gmmu: VA or PA misaligned for page size"));
        }
        let idx = VaIndices::split(va).ok_or(Error::Gsp("gmmu: VA exceeds 49 bits"))?;
        let leaf_raw = Pte::linear(pa, aperture, volatile)
            .encode()
            .ok_or(Error::Gsp("gmmu: invalid leaf PA or aperture"))?;

        // Descend PD3 -> PD2 -> PD1 -> PD0, allocating missing directory pages.
        let pd3_entry_off = idx.pd3 * 8;
        let pd2_off = self.ensure_child_table(pd3_entry_off, 3, page_size)?;
        let pd2_entry_off = pd2_off + idx.pd2 * 8;
        let pd1_off = self.ensure_child_table(pd2_entry_off, 2, page_size)?;
        let pd1_entry_off = pd1_off + idx.pd1 * 8;
        let pd0_off = self.ensure_child_table(pd1_entry_off, 1, page_size)?;

        // PD0 dual-entry (16 bytes per entry).
        let pd0_lo_off = pd0_off + idx.pd0 * 16;
        let pd0_hi_off = pd0_lo_off + 8;
        let cur_lo = rd64(self.buf, pd0_lo_off).unwrap_or(0);
        let cur_hi = rd64(self.buf, pd0_hi_off).unwrap_or(0);

        if (cur_lo & ENTRY_VALID_LEAF) != 0 {
            return Err(Error::Gsp("gmmu: 2 MiB leaf already mapped at PD0"));
        }

        match page_size {
            PageSize::Huge2M => {
                if cur_hi != 0 {
                    return Err(Error::Gsp("gmmu: 4 KiB subtable already present at PD0"));
                }
                wr64(self.buf, pd0_lo_off, leaf_raw);
                Ok(())
            }
            PageSize::Small4K => {
                let pte_table_off = if cur_hi != 0 {
                    self.decode_child_offset(cur_hi)
                        .ok_or(Error::Gsp("gmmu: corrupt PD0 small-page pointer"))?
                } else {
                    let (off, bus) = self.alloc_page()?;
                    let pde = match self.policy {
                        PointerPolicy::UvmVolatile => {
                            Pde { table_addr: bus, aperture: self.table_aperture, volatile: true, no_ats: false }
                        }
                        PointerPolicy::RawNoAts => {
                            // Raw NO_ATS sets bit 5 on PD0 lo qword, not hi qword.
                            wr64(self.buf, pd0_lo_off, cur_lo | PDE_NO_ATS);
                            Pde { table_addr: bus, aperture: self.table_aperture, volatile: false, no_ats: false }
                        }
                    };
                    let raw = pde.encode().ok_or(Error::Gsp("gmmu: failed to encode PD0 small PDE"))?;
                    wr64(self.buf, pd0_hi_off, raw);
                    off
                };
                let pte_off = pte_table_off + idx.pte_4k * 8;
                if rd64(self.buf, pte_off).unwrap_or(0) != 0 {
                    return Err(Error::Gsp("gmmu: 4 KiB PTE already mapped"));
                }
                wr64(self.buf, pte_off, leaf_raw);
                Ok(())
            }
            PageSize::Big64K => unreachable!(),
        }
    }

    /// Ensure the child table at `entry_off` exists, preflighting capacity for
    /// the remaining suffix before allocating any page so failures leave the
    /// tree unmodified.
    fn ensure_child_table(&mut self, entry_off: usize, remaining_dirs: usize, page_size: PageSize) -> Result<usize, Error> {
        let cur = rd64(self.buf, entry_off).unwrap_or(0);
        if cur != 0 {
            return self
                .decode_child_offset(cur)
                .ok_or(Error::Gsp("gmmu: corrupt PDE pointer"));
        }
        let need_pages = remaining_dirs + usize::from(matches!(page_size, PageSize::Small4K));
        if self.used_pages + need_pages > self.capacity_pages {
            return Err(Error::BufferTooSmall {
                need: (self.used_pages + need_pages) * PAGE_SIZE_4K,
                have: self.capacity_pages * PAGE_SIZE_4K,
            });
        }
        let (off, bus) = self.alloc_page()?;
        let pde = Pde::with_policy(bus, self.table_aperture, self.policy);
        let raw = pde.encode().ok_or(Error::Gsp("gmmu: failed to encode PDE"))?;
        wr64(self.buf, entry_off, raw);
        Ok(off)
    }

    /// Walk `va` through the page tables and return its physical translation.
    pub fn walk(&self, va: u64) -> Option<WalkResult> {
        let idx = VaIndices::split(va)?;
        let pd2_off = self.decode_child_offset(rd64(self.buf, idx.pd3 * 8)?)?;
        let pd1_off = self.decode_child_offset(rd64(self.buf, pd2_off + idx.pd2 * 8)?)?;
        let pd0_off = self.decode_child_offset(rd64(self.buf, pd1_off + idx.pd1 * 8)?)?;

        let pd0_lo = rd64(self.buf, pd0_off + idx.pd0 * 16)?;
        if (pd0_lo & ENTRY_VALID_LEAF) != 0 {
            let pte = Pte::decode(pd0_lo)?;
            return Some(WalkResult {
                phys_addr: pte.phys_addr | idx.offset_2m,
                aperture: pte.aperture,
                page_size: PageSize::Huge2M,
                volatile: pte.volatile,
            });
        }

        let pd0_hi = rd64(self.buf, pd0_off + idx.pd0 * 16 + 8)?;
        let pte_table_off = self.decode_child_offset(pd0_hi)?;
        let pte_raw = rd64(self.buf, pte_table_off + idx.pte_4k * 8)?;
        let pte = Pte::decode(pte_raw)?;
        Some(WalkResult {
            phys_addr: pte.phys_addr | idx.offset_4k,
            aperture: pte.aperture,
            page_size: PageSize::Small4K,
            volatile: pte.volatile,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn va_indices_split_and_join_49bit() {
        let va = 0x0001_ab34_5678_9abc;
        let idx = VaIndices::split(va).expect("valid 49-bit VA");
        assert_eq!(idx.pd3, 3); // bits 48:47 = 0b11
        assert_eq!(idx.pd2, ((va >> 38) & 0x1ff) as usize);
        assert_eq!(idx.pd1, ((va >> 29) & 0x1ff) as usize);
        assert_eq!(idx.pd0, ((va >> 21) & 0xff) as usize);
        assert_eq!(idx.pte_4k, ((va >> 12) & 0x1ff) as usize);
        assert_eq!(idx.offset_4k, 0xabc);
        assert_eq!(
            VaIndices::join_4k(idx.pd3, idx.pd2, idx.pd1, idx.pd0, idx.pte_4k) | idx.offset_4k,
            va
        );
        // 50-bit VA must be rejected.
        assert!(VaIndices::split(1u64 << 49).is_none());
    }

    #[test]
    fn pte_encode_decode_matches_ampere_gmmu_v2() {
        // Coherent sysmem, volatile, generic kind 6 (as used in llm.asm gmmu_v2.asm).
        let pa = 0x0000_0001_2345_6000;
        let pte = Pte::linear(pa, PteAperture::SysmemCoherent, true);
        let raw = pte.encode().unwrap();
        // Bit 0 = valid(1), bits 2:1 = 2 (0x4), bit 3 = vol(0x8) -> low nibble 0xd
        // PA >> 4 = 0x0000_0000_1234_5600, kind = 6 << 56
        assert_eq!(raw, (6u64 << 56) | (pa >> 4) | 0x0d);
        assert_eq!(Pte::decode(raw), Some(pte));

        // Video memory (FB), cacheable (non-volatile), 2 MiB aligned.
        let fb_pa = 0x0000_0000_4020_0000;
        let fb_pte = Pte::linear(fb_pa, PteAperture::VideoMemory, false);
        let fb_raw = fb_pte.encode().unwrap();
        assert_eq!(fb_raw, (6u64 << 56) | (fb_pa >> 4) | 0x01);
        assert_eq!(Pte::decode(fb_raw), Some(fb_pte));

        // Vidmem PA >= 2^37 must fail; misaligned PA must fail.
        assert!(Pte::linear(1u64 << 37, PteAperture::VideoMemory, false).encode().is_none());
        assert!(Pte::linear(0x1001, PteAperture::SysmemCoherent, true).encode().is_none());
    }

    #[test]
    fn pde_and_dual_pde_roundtrip() {
        let tbl = 0x0000_0000_8000_2000;
        let pde = Pde::with_policy(tbl, PdeAperture::SysmemCoherent, PointerPolicy::UvmVolatile);
        let raw = pde.encode().unwrap();
        // bit 0 = 0 (not leaf), bits 2:1 = 2 (0x4), bit 3 = vol (0x8) -> 0xc
        assert_eq!(raw, (tbl >> 4) | 0x0c);
        assert_eq!(Pde::decode(raw), Some(pde));

        // DualPde with 2 MiB huge page.
        let huge = DualPde::Huge2M(Pte::linear(0x0040_0000, PteAperture::VideoMemory, false));
        let words = huge.encode().unwrap();
        assert_eq!(words[1], 0);
        assert_eq!(DualPde::decode(words), Some(huge));

        // DualPde with 4 KiB small subtable.
        let small = DualPde::SubTables { big: None, small: Some(pde), raw_no_ats_lo: false };
        let words = small.encode().unwrap();
        assert_eq!(words[0], 0);
        assert_eq!(words[1], raw);
        assert_eq!(DualPde::decode(words), Some(small));
    }

    #[test]
    fn arena_map_4k_and_2m_and_walk() {
        let mut backing = [0u8; 16 * PAGE_SIZE_4K];
        let mut arena = PageTableArena::init(
            &mut backing,
            0x1000_0000,
            PdeAperture::SysmemCoherent,
            PointerPolicy::UvmVolatile,
        )
        .unwrap();
        assert_eq!(arena.used_pages(), 1);

        // Map a 4 KiB coherent sysmem page at 64 GiB (M2_VA_GPFIFO_COMP).
        let va_4k = 0x0000_0010_0000_0000;
        let pa_4k = 0x0000_0000_2000_5000;
        arena.map_4k(va_4k, pa_4k, PteAperture::SysmemCoherent, true).unwrap();
        // PD3(1) + PD2 + PD1 + PD0 + PTE = 5 pages.
        assert_eq!(arena.used_pages(), 5);

        let w4 = arena.walk(va_4k + 0x345).unwrap();
        assert_eq!(w4.phys_addr, pa_4k + 0x345);
        assert_eq!(w4.aperture, PteAperture::SysmemCoherent);
        assert_eq!(w4.page_size, PageSize::Small4K);
        assert!(w4.volatile);

        // Map a 2 MiB GDDR6X VRAM page at 128 GiB (M2_VA_SMOKE_VRAM).
        let va_2m = 0x0000_0020_0000_0000;
        let pa_2m = 0x0000_0000_0040_0000;
        arena.map_2m(va_2m, pa_2m, PteAperture::VideoMemory, false).unwrap();

        let w2 = arena.walk(va_2m + 0x12_3456).unwrap();
        assert_eq!(w2.phys_addr, pa_2m + 0x12_3456);
        assert_eq!(w2.aperture, PteAperture::VideoMemory);
        assert_eq!(w2.page_size, PageSize::Huge2M);
        assert!(!w2.volatile);

        // Conflict checks: mapping 2M over existing 4K or 4K over existing 2M must fail.
        assert!(arena.map_2m(va_4k, 0x0020_0000, PteAperture::VideoMemory, false).is_err());
        assert!(arena.map_4k(va_2m, 0x0000_1000, PteAperture::SysmemCoherent, true).is_err());
        // Unmapped address returns None.
        assert!(arena.walk(0x0000_0030_0000_0000).is_none());
    }

    #[test]
    fn arena_preflight_prevents_partial_allocation_on_oom() {
        // Only 3 pages total: PD3(1) + 2 free, not enough for a 4K map (needs 4 more).
        let mut backing = [0u8; 3 * PAGE_SIZE_4K];
        let mut arena = PageTableArena::init(
            &mut backing,
            0x2000_0000,
            PdeAperture::SysmemCoherent,
            PointerPolicy::RawNoAts,
        )
        .unwrap();
        assert!(arena.map_4k(0x10_0000_0000, 0x4000, PteAperture::SysmemCoherent, true).is_err());
        assert_eq!(arena.used_pages(), 1);
    }
}
