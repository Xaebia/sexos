// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! GA104 small-page leaf for a linear copy buffer. TU102 uses GP100's 4 KiB
//! descriptor and MMU VER2 encoding. This module only produces a word; the
//! caller supplies the actual pinned allocation bounds in the chosen aperture.

use core::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    /// GPU-visible IOVA for the coherent host allocation.
    CoherentSystem,
    /// Byte offset in GPU-local framebuffer memory.
    LocalVideo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    ReadOnly,
    ReadWrite,
}

/// Encode one unprivileged, pitch-kind, non-atomic leaf. A full 4 KiB page
/// must fit in the caller's backing range. The intended staging policy excludes
/// system IOVA page zero and permits no peer or noncoherent apertures.
pub fn copy_leaf(aperture: Aperture, owned: Range<u64>, page: u64, access: Access) -> Option<u64> {
    const PAGE: u64 = 4096;
    let end = page.checked_add(PAGE)?;
    if page % PAGE != 0 || page < owned.start || end > owned.end {
        return None;
    }

    let aperture_bits = match aperture {
        // tu102_mmu.dma_bits is 47, narrower than VER2 ADDRESS_SYS.
        Aperture::CoherentSystem if page != 0 && end <= 1 << 47 => (2 << 1) | (1 << 3),
        // ADDRESS_VID[32:8] holds PA[36:12]; higher bits include PEER.
        Aperture::LocalVideo if end <= 1 << 37 => 0,
        _ => return None,
    };
    let read_only = u64::from(access == Access::ReadOnly) << 6;
    // VALID = 1, ATOMIC_DISABLE = 1. Kind zero is uncompressed pitch.
    Some((page >> 4) | aperture_bits | read_only | (1 << 7) | 1)
}

/// GP100/TU102 MMU VER2 sparse leaf: `VALID = 0`, `VOL = 1` (bit 3).
/// Hardware returns zeroes on read and drops writes without raising a fault
/// (Nouveau `gp100_vmm_sparse`).
pub const SPARSE_LEAF: u64 = 1 << 3;

/// Encode one unprivileged program leaf with an explicit 8-bit PTE kind
/// (bits 63:56, matching the pinned UVM encoder vectors in `tests/pte.rs`).
/// `LocalVideo` allows GPU atomics (`ATOMIC_DISABLE = 0`); `CoherentSystem`
/// keeps `ATOMIC_DISABLE = 1` over PCIe.
pub fn program_leaf(
    aperture: Aperture,
    owned: Range<u64>,
    page: u64,
    access: Access,
    kind: u8,
) -> Option<u64> {
    let mut word = copy_leaf(aperture, owned, page, access)?;
    if aperture == Aperture::LocalVideo {
        word &= !(1 << 7);
    }
    Some(word | (u64::from(kind) << 56))
}

/// `leaf` for CPU memory, with the GPU's L2 cache allowed to keep it (`VOL = 0`, bit 3).
/// Whoever maps it must drop those lines before work that reads what the CPU has written
/// since, and write them back before the CPU reads (`nvk_queue::push`).
pub const fn cached(leaf: u64) -> u64 {
    leaf & !(1 << 3)
}

/// GA104 big-page size (64 KiB, `gp100_vmm_desc_16`).
pub const BIG_PAGE_BYTES: u64 = 65536;

/// Encode one unprivileged 64 KiB big-page leaf with an explicit 8-bit PTE
/// kind (bits 63:56). GP100/TU102/GA104 MMU VER2 uses the same 64-bit PTE word
/// layout for 64 KiB leaves as 4 KiB leaves, requiring 64 KiB alignment (so
/// `ADDRESS[11:8]` is zero) and full 64 KiB containment inside `owned`.
pub fn big_page_leaf(
    aperture: Aperture,
    owned: Range<u64>,
    page: u64,
    access: Access,
    kind: u8,
) -> Option<u64> {
    let end = page.checked_add(BIG_PAGE_BYTES)?;
    if page % BIG_PAGE_BYTES != 0 || page < owned.start || end > owned.end {
        return None;
    }
    let limit = match aperture {
        Aperture::CoherentSystem => 1 << 47,
        Aperture::LocalVideo => 1 << 37,
    };
    if end > limit {
        return None;
    }
    program_leaf(aperture, owned, page, access, kind)
}

/// GP100 local-video leaf for Nouveau R535 GR context buffers. Nouveau maps
/// these with `.priv = 1`, optional `.ro`, pitch kind, and no atomic-disable
/// bit. Keep this distinct from the CE copy-buffer leaf above.
pub fn gr_context_leaf(owned: Range<u64>, page: u64, access: Access) -> Option<u64> {
    const PAGE: u64 = 4096;
    let end = page.checked_add(PAGE)?;
    if page % PAGE != 0 || page < owned.start || end > owned.end || end > 1 << 37 {
        return None;
    }
    Some((page >> 4) | (1 << 5) | (u64::from(access == Access::ReadOnly) << 6) | 1)
}
