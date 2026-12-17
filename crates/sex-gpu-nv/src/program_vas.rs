// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! A program's client VA range, grown on demand below the R535 image's PD1.
//!
//! The R535 local image (gr_vm) gives every program VAS a root, one PD2 page
//! and one PD1 page whose entries each cover 512 MiB; PD2 entry 0 spans the
//! first 256 GiB. NVK's client range (device facts selectors 13/14) is
//! [0x1_2000_0000, 1 << 38): all of it lies under that one PD1 page, above
//! the image's own region (PD1 entry 0) and R535's reserved 512 MiB at
//! 4 GiB (entry 8). So a client mapping only ever adds, below entries 9..511:
//! a PD0 page (256 dual entries, 2 MiB each), a 4 KiB small-page table, and
//! leaves. Directory and table pages come zeroed from the caller's local
//! VRAM pool; nothing here is ever freed while the VAS lives.
//!
//! Formats follow Nouveau v6.13 gp100_vmm (pd1 = gp100_vmm_pde, pd0 dual
//! entry with the small-page table in the high word, desc_12 leaves) as the
//! image builder already writes them. After a batch of `map`/`unmap` the
//! caller invalidates the VAS's TLB.
use core::ops::Range;
use crate::{pde, pte::Aperture, Error};

const PAGE: u64 = 4096;
const PD1_SPAN: u64 = 1 << 29;
const PD0_SPAN: u64 = 1 << 21;
/// NVK's client VA range (device facts selectors 13 and 14).
pub const CLIENT_VA: Range<u64> = 0x1_2000_0000..1 << 38;

/// Local VRAM page-table memory: zeroed pages and 64-bit entry access.
pub trait TableMemory {
    /// A zeroed, owned local-VRAM page.
    fn alloc_table(&mut self) -> Result<u64, Error>;
    fn read(&mut self, address: u64) -> Result<u64, Error>;
    /// Writes `value`, returns the previous entry.
    fn write(&mut self, address: u64, value: u64) -> Result<u64, Error>;
    /// The pool every table page comes from (PDE pointer bounds).
    fn pool(&self) -> Range<u64>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrowVas {
    pd1: u64,
}

fn decode(entry: u64) -> u64 { (entry & !0xff) << 4 }

impl GrowVas {
    /// `pd1` is the local VRAM address of the image's PD1 page.
    pub fn new(pd1: u64) -> Self { Self { pd1 } }

    pub fn contains(va: u64, bytes: u64) -> bool {
        va % PAGE == 0 && bytes % PAGE == 0 && bytes != 0
            && va >= CLIENT_VA.start && va.checked_add(bytes).is_some_and(|end| end <= CLIENT_VA.end)
    }

    fn table(&self, m: &mut impl TableMemory, va: u64, grow: bool) -> Result<Option<u64>, Error> {
        if !Self::contains(va, PAGE) { return Err(Error::Gsp("VA outside the client range")); }
        let pool = m.pool();
        let pd1_at = self.pd1 + (va / PD1_SPAN % 512) * 8;
        let mut pd1e = m.read(pd1_at)?;
        if pd1e == 0 {
            if !grow { return Ok(None); }
            let pd0 = m.alloc_table()?;
            pd1e = pde::table_pointer(pool.clone(), pd0, Aperture::LocalVideo)
                .ok_or(Error::Gsp("PD0 outside the table pool"))?;
            if m.write(pd1_at, pd1e)? != 0 { return Err(Error::Gsp("PD1 entry raced")); }
        }
        let pd0 = decode(pd1e);
        let pd0_at = pd0 + (va % PD1_SPAN / PD0_SPAN) * 16 + 8;
        let mut pd0e = m.read(pd0_at)?;
        if pd0e == 0 {
            if !grow { return Ok(None); }
            let table = m.alloc_table()?;
            pd0e = pde::table_pointer(pool, table, Aperture::LocalVideo)
                .ok_or(Error::Gsp("table outside the table pool"))?;
            if m.write(pd0_at, pd0e)? != 0 { return Err(Error::Gsp("PD0 entry raced")); }
        }
        Ok(Some(decode(pd0e) + (va % PD0_SPAN / PAGE) * 8))
    }

    /// Map one page; the slot must be empty.
    pub fn map(&self, m: &mut impl TableMemory, va: u64, leaf: u64) -> Result<(), Error> {
        if leaf & 1 == 0 { return Err(Error::Gsp("leaf not valid")); }
        let at = self.table(m, va, true)?.ok_or(Error::Gsp("no table"))?;
        if m.read(at)? != 0 { return Err(Error::Gsp("VA already mapped")); }
        m.write(at, leaf)?;
        Ok(())
    }

    /// Unmap one page; the old leaf (0 if nothing was mapped).
    pub fn unmap(&self, m: &mut impl TableMemory, va: u64) -> Result<u64, Error> {
        match self.table(m, va, false)? {
            Some(at) => m.write(at, 0),
            None => Ok(0),
        }
    }

    /// The current leaf of `va` (0 if none).
    pub fn leaf(&self, m: &mut impl TableMemory, va: u64) -> Result<u64, Error> {
        match self.table(m, va, false)? { Some(at) => m.read(at), None => Ok(0) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::collections::BTreeMap;

    struct Vram { words: BTreeMap<u64, u64>, next: u64, pool: Range<u64>, allocs: u32 }
    impl TableMemory for Vram {
        fn alloc_table(&mut self) -> Result<u64, Error> {
            if self.next + PAGE > self.pool.end { return Err(Error::Gsp("pool full")); }
            let at = self.next; self.next += PAGE; self.allocs += 1; Ok(at)
        }
        fn read(&mut self, a: u64) -> Result<u64, Error> { Ok(*self.words.get(&a).unwrap_or(&0)) }
        fn write(&mut self, a: u64, v: u64) -> Result<u64, Error> { Ok(self.words.insert(a, v).unwrap_or(0)) }
        fn pool(&self) -> Range<u64> { self.pool.clone() }
    }
    const PD1: u64 = 0x0400_0000;
    fn vram() -> Vram { Vram { words: BTreeMap::new(), next: 0x0500_0000, pool: 0x0500_0000..0x0510_0000, allocs: 0 } }

    #[test]
    fn first_map_adds_pd0_and_table_then_reuses_them() {
        let vas = GrowVas::new(PD1);
        let mut m = vram();
        let va = 0x1_2000_0000;
        vas.map(&mut m, va, 0x1234_5001).unwrap();
        assert_eq!(m.allocs, 2);
        // PD1 entry 9 -> PD0 at 0x0500_0000 (LocalVideo flag 1 << 1).
        assert_eq!(m.words[&(PD1 + 9 * 8)], (0x0500_0000 >> 4) | 2);
        // PD0 dual entry 0, small table in the high word.
        assert_eq!(m.words[&(0x0500_0000 + 8)], (0x0500_1000 >> 4) | 2);
        assert_eq!(m.words[&0x0500_1000], 0x1234_5001);
        vas.map(&mut m, va + PAGE, 0x1234_6001).unwrap();
        assert_eq!(m.allocs, 2);
        assert_eq!(m.words[&(0x0500_1000 + 8)], 0x1234_6001);
        // Next 2 MiB window: one new table, same PD0.
        vas.map(&mut m, va + PD0_SPAN, 0x1234_7001).unwrap();
        assert_eq!(m.allocs, 3);
        assert_eq!(m.words[&(0x0500_0000 + 16 + 8)], (0x0500_2000 >> 4) | 2);
    }

    #[test]
    fn refuses_outside_client_range_double_map_and_invalid_leaf() {
        let vas = GrowVas::new(PD1);
        let mut m = vram();
        assert!(vas.map(&mut m, 0x1_0000_0000, 1).is_err()); // R535 reserved 4 GiB entry
        assert!(vas.map(&mut m, 0x60_0000, 1).is_err()); // image region
        assert!(vas.map(&mut m, 1 << 38, 1).is_err());
        assert!(vas.map(&mut m, 0x1_2000_0000, 0x1000).is_err());
        vas.map(&mut m, 0x1_2000_0000, 0x1001).unwrap();
        assert!(vas.map(&mut m, 0x1_2000_0000, 0x2001).is_err());
        assert_eq!(m.words[&0x0500_1000], 0x1001);
    }

    #[test]
    fn unmap_clears_only_the_leaf_and_never_grows() {
        let vas = GrowVas::new(PD1);
        let mut m = vram();
        assert_eq!(vas.unmap(&mut m, 0x2_0000_0000).unwrap(), 0);
        assert_eq!(m.allocs, 0);
        vas.map(&mut m, 0x2_0000_0000, 0x5001).unwrap();
        assert_eq!(vas.unmap(&mut m, 0x2_0000_0000).unwrap(), 0x5001);
        assert_eq!(vas.leaf(&mut m, 0x2_0000_0000).unwrap(), 0);
        vas.map(&mut m, 0x2_0000_0000, 0x6001).unwrap();
        assert_eq!(m.allocs, 2);
    }

    #[test]
    fn top_of_range_uses_pd1_entry_511() {
        let vas = GrowVas::new(PD1);
        let mut m = vram();
        let va = (1u64 << 38) - PAGE;
        vas.map(&mut m, va, 0x7001).unwrap();
        assert!(m.words.contains_key(&(PD1 + 511 * 8)));
        // Last dual entry (255) of that PD0, last leaf (511) of its table.
        assert!(m.words.contains_key(&(0x0500_0000 + 255 * 16 + 8)));
        assert_eq!(m.words[&(0x0500_1000 + 511 * 8)], 0x7001);
    }
}
