// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! SMN (System Management Network) access through the root complex, and where the SMU
//! mailbox window is.
//!
//! The root complex (bus 0, device 0, function 0) has an index/data pair in its PCI
//! configuration space: write the SMN address at 0x60, then read or write the value at 0x64
//! (Linux `arch/x86/kernel/amd_node.c`, `SMN_INDEX_OFFSET`/`SMN_DATA_OFFSET`). A read of all
//! ones is a PCI error response, not a value (`amd_smn_read`).
//!
//! Callers must only use this on an AMD root complex: on other chipsets 0x60 is something
//! else (PCIEXBAR on Intel's Q35, which QEMU models).

/// PCI configuration access to the root complex (00:00.0).
pub trait Config {
    fn read32(&mut self, offset: u16) -> Option<u32>;
    fn write32(&mut self, offset: u16, value: u32) -> bool;
}

pub const INDEX: u16 = 0x60;
pub const DATA: u16 = 0x64;

/// SMN registers holding the SMU window base (Linux `AMD_PMC_BASE_ADDR_LO/HI`, the same in
/// amd-pmf): bits 31:20 of the low register, bits 15:0 of the high one.
pub const BASE_LO: u32 = 0x13B1_02E8;
pub const BASE_HI: u32 = 0x13B1_02EC;
/// The mailbox registers sit this far into the window (`AMD_PMC_BASE_ADDR_OFFSET`).
pub const MAILBOX_OFFSET: u64 = 0x1_0000;
/// The mailbox window is one page (`AMD_PMC_MAPPING_SIZE`).
pub const MAILBOX_SIZE: u64 = 0x1000;

pub fn read(cfg: &mut impl Config, address: u32) -> Option<u32> {
    if !cfg.write32(INDEX, address) { return None; }
    cfg.read32(DATA).filter(|v| *v != u32::MAX)
}

pub fn write(cfg: &mut impl Config, address: u32, value: u32) -> bool {
    cfg.write32(INDEX, address) && cfg.write32(DATA, value)
}

/// The physical base of the mailbox page from the two base registers. Linux maps whatever
/// they give; a zero base is refused here because it can only mean the registers read as
/// zero (ours, so that page 0x10000 of RAM is never written).
pub fn mailbox_base(lo: u32, hi: u32) -> Option<u64> {
    let base = ((hi & 0xFFFF) as u64) << 32 | (lo & 0xFFF0_0000) as u64;
    (base != 0).then_some(base + MAILBOX_OFFSET)
}

/// Reads both base registers and returns the mailbox page.
pub fn find_mailbox(cfg: &mut impl Config) -> Option<u64> {
    let lo = read(cfg, BASE_LO)?;
    let hi = read(cfg, BASE_HI)?;
    mailbox_base(lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_masks() {
        // Low bits of LO and high bits of HI are not address bits.
        assert_eq!(mailbox_base(0xFED0_0ABC, 0xABCD_0000), Some(0xFED1_0000));
        assert_eq!(mailbox_base(0x0010_0000, 0x0000_0001), Some(0x1_0011_0000));
        assert_eq!(mailbox_base(0, 0), None);
    }

    #[test]
    fn index_data() {
        let mut rc = crate::sim::RootComplex::new(0xFED0_0000, 0);
        assert_eq!(read(&mut rc, BASE_LO), Some(0xFED0_0000));
        assert_eq!(read(&mut rc, 0x1234), Some(0));
        assert_eq!(find_mailbox(&mut rc), Some(0xFED1_0000));
        assert!(write(&mut rc, 0x03E3_0600, 0xC600_0001));
        assert_eq!(rc.smn_writes, [(0x03E3_0600, 0xC600_0001)]);
        // A PCI error response (all ones) is no value.
        rc.smn.insert(BASE_HI, u32::MAX);
        assert_eq!(read(&mut rc, BASE_HI), None);
        assert_eq!(find_mailbox(&mut rc), None);
    }
}
