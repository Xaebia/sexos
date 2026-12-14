// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! GA104 BAR0 instance-memory aperture for staging private VRAM pages.

use core::ops::Range;
use crate::{copy_vm::PAGE_BYTES, Error, Mmio};

// GA104 uses Nouveau's NV50 instance-memory aperture: a 1 MiB view, with
// the window base encoded in the selector in 64 KiB units.
const SELECTOR: u32 = 0x001700;
const APERTURE: u32 = 0x700000;
const WINDOW: u64 = 1 << 20;

/// Inspect the existing window selector. No aperture access or remap occurs.
pub(crate) fn observe_ga104_local_window(
    mmio: &mut impl Mmio, expected_boot0: u32, fb_bytes: u64,
) -> Result<u64, Error> {
    let chip = crate::chip::Chip::decode(mmio.read(crate::regs::PMC_BOOT_0));
    if !chip.is_some_and(|chip| chip.chipset == 0x174 && chip.boot0 == expected_boot0) {
        return Err(Error::Gsp("unverified GA104 PRAMIN device"));
    }
    let selector = mmio.read(SELECTOR);
    if selector == u32::MAX {
        return Err(Error::Gsp("PRAMIN selector unreadable"));
    }
    // NVIDIA R535 dev_bus.h documents PBUS_BAR0_WINDOW target[25:24],
    // where zero selects video memory. Nouveau GA104 uses the same selector.
    if (selector >> 24) & 3 != 0 {
        return Err(Error::Gsp("PRAMIN window is not targeting local VRAM"));
    }
    let base = u64::from(selector & 0x00ff_ffff) << 16;
    if !base.checked_add(WINDOW).is_some_and(|end| end <= fb_bytes) {
        return Err(Error::Gsp("PRAMIN window outside local VRAM"));
    }
    Ok(base)
}

/// Write and verify one unpublished VRAM page, then restore the selector.
///
/// # Safety
/// The caller owns the allocation in local VRAM, has verified that the enabled
/// aperture targets local VRAM, and has exclusive use of the selector for the
/// transaction. Engines must have no reference to the page during the write.
/// An error leaves the page unpublished with potentially incomplete contents.
pub unsafe fn stage_page(
    mmio: &mut impl Mmio, owned_vram: Range<u64>, address: u64, bytes: &[u8; PAGE_BYTES],
) -> Result<(), Error> {
    check_owned_page(owned_vram, address)?;
    with_window(mmio, address, |mmio, offset| write_and_verify(mmio, offset, bytes))
}

/// Zero an owned, page-aligned local VRAM range in 1 MiB PRAMIN window chunks
/// using 64-bit posted writes, flushing and verifying the first and last word
/// of each window slice before advancing.
///
/// # Safety
/// Same invariants as [`stage_page`]: caller owns `owned_vram`, has verified
/// the PRAMIN aperture targets local VRAM, has exclusive use of the selector,
/// and no engine maps `range` during the clear.
pub unsafe fn zero_range(
    mmio: &mut impl Mmio, owned_vram: Range<u64>, range: Range<u64>,
) -> Result<(), Error> {
    let page = PAGE_BYTES as u64;
    if range.start >= range.end
        || range.start % page != 0
        || range.end % page != 0
        || range.start < owned_vram.start
        || range.end > owned_vram.end.min(1 << 37)
    {
        return Err(Error::Gsp("PRAMIN zero range outside owned VRAM"));
    }
    let saved = mmio.read(SELECTOR);
    if saved == u32::MAX {
        return Err(Error::Gsp("PRAMIN selector unreadable"));
    }
    let mut cursor = range.start;
    let mut result = Ok(());
    while cursor < range.end {
        let win_base = cursor & !(WINDOW - 1);
        let win_end = (win_base + WINDOW).min(range.end);
        let target = (win_base >> 16) as u32;
        mmio.write(SELECTOR, target);
        if mmio.read(SELECTOR) != target {
            result = Err(Error::Gsp("PRAMIN selector did not latch"));
            break;
        }
        let start_off = APERTURE + (cursor - win_base) as u32;
        let len = (win_end - cursor) as u32;
        let mut at = start_off;
        let end_off = start_off + len;
        while at < end_off {
            mmio.write64(at, 0);
            at += 8;
        }
        // Flush the PCIe posted-write buffer and confirm the window landed.
        if mmio.read(start_off) != 0 || mmio.read(end_off - 4) != 0 {
            result = Err(Error::Gsp("PRAMIN zero readback mismatch"));
            break;
        }
        cursor = win_end;
    }
    mmio.write(SELECTOR, saved);
    if mmio.read(SELECTOR) != saved {
        return Err(Error::Gsp("PRAMIN selector restore failed"));
    }
    result
}

/// Read one owned local VRAM page through PRAMIN, then restore the selector.
///
/// # Safety
/// The caller retains the local allocation, has verified the aperture, has
/// exclusive use of the selector, and has synchronized with any GPU writer.
pub unsafe fn read_page(
    mmio: &mut impl Mmio, owned_vram: Range<u64>, address: u64, bytes: &mut [u8; PAGE_BYTES],
) -> Result<(), Error> {
    check_owned_page(owned_vram, address)?;
    with_window(mmio, address, |mmio, offset| {
        for (index, word) in bytes.chunks_exact_mut(4).enumerate() {
            word.copy_from_slice(&mmio.read(offset + index as u32 * 4).to_le_bytes());
        }
        Ok(())
    })
}

/// Replace one 64-bit page-table entry in owned VRAM, returning the old one.
/// An entry becoming valid gets its high word first; one becoming invalid
/// loses its low (VALID) word first, so the walker never sees half of a new
/// translation. Nouveau writes leaves the same way (nvkm_wo64), then flushes.
///
/// # Safety
/// The caller owns the table page, has exclusive use of the selector, keeps
/// the old target alive until it has invalidated the GPU TLB, and only
/// removes a translation no engine still uses.
pub unsafe fn replace_entry(
    mmio: &mut impl Mmio, owned_vram: Range<u64>, address: u64, value: u64,
) -> Result<u64, Error> {
    check_owned_page(owned_vram, address & !(PAGE_BYTES as u64 - 1))?;
    if address % 8 != 0 { return Err(Error::Gsp("PRAMIN entry not 8-byte aligned")); }
    with_window(mmio, address, |mmio, at| {
        let old = u64::from(mmio.read(at)) | u64::from(mmio.read(at + 4)) << 32;
        let (low, high) = (value as u32, (value >> 32) as u32);
        if value & 1 != 0 {
            mmio.write(at + 4, high);
            mmio.write(at, low);
        } else {
            mmio.write(at, low);
            mmio.write(at + 4, high);
        }
        if mmio.read(at) != low || mmio.read(at + 4) != high {
            return Err(Error::Gsp("PRAMIN entry readback mismatch"));
        }
        Ok(old)
    })
}

fn check_owned_page(owned_vram: Range<u64>, address: u64) -> Result<(), Error> {
    let page = PAGE_BYTES as u64;
    let fits = address.checked_add(page).is_some_and(|end| end <= owned_vram.end.min(1 << 37));
    if address % page != 0 || address < owned_vram.start || !fits {
        return Err(Error::Gsp("PRAMIN page outside owned VRAM"));
    }
    Ok(())
}

pub(crate) fn with_window<M: Mmio, T>(
    mmio: &mut M, address: u64,
    access: impl FnOnce(&mut M, u32) -> Result<T, Error>,
) -> Result<T, Error> {
    let saved = mmio.read(SELECTOR);
    if saved == u32::MAX { return Err(Error::Gsp("PRAMIN selector unreadable")); }

    let base = address & !(WINDOW - 1);
    let offset = APERTURE + (address - base) as u32;
    let target = (base >> 16) as u32;
    mmio.write(SELECTOR, target);
    let result = if mmio.read(SELECTOR) == target {
        access(mmio, offset)
    } else {
        Err(Error::Gsp("PRAMIN selector did not latch"))
    };
    mmio.write(SELECTOR, saved);
    if mmio.read(SELECTOR) != saved { return Err(Error::Gsp("PRAMIN selector restore failed")); }
    result
}

fn write_and_verify(mmio: &mut impl Mmio, start: u32, bytes: &[u8; PAGE_BYTES]) -> Result<(), Error> {
    let words = || bytes.chunks_exact(4).enumerate().map(|(index, word)| {
        (start + index as u32 * 4, u32::from_le_bytes(word.try_into().unwrap()))
    });
    for (at, word) in words() { mmio.write(at, word); }
    if !words().all(|(at, word)| mmio.read(at) == word) {
        return Err(Error::Gsp("PRAMIN page readback mismatch"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Aperture {
        selector: u32,
        reads: usize,
        writes: usize,
    }

    impl Mmio for Aperture {
        fn read(&mut self, offset: u32) -> u32 {
            if offset == SELECTOR { return self.selector; }
            assert!((APERTURE + 0xf_f000..APERTURE + WINDOW as u32).contains(&offset));
            assert_eq!(self.selector, 0x20);
            self.reads += 1;
            offset
        }

        fn write(&mut self, offset: u32, value: u32) {
            assert_eq!(offset, SELECTOR);
            self.selector = value;
            self.writes += 1;
        }
    }

    #[test]
    fn reads_only_owned_vram_and_restores_selector() {
        let mut mmio = Aperture { selector: 7, reads: 0, writes: 0 };
        let mut page = [0; PAGE_BYTES];
        let owned = 0x2f_f000..0x30_0000;
        assert!(unsafe { read_page(&mut mmio, owned.clone(), owned.end, &mut page) }.is_err());
        assert_eq!((mmio.reads, mmio.writes), (0, 0));
        unsafe { read_page(&mut mmio, owned.clone(), owned.start, &mut page) }.unwrap();
        assert_eq!(&page[..4], &(APERTURE + 0xf_f000).to_le_bytes());
        assert_eq!(&page[PAGE_BYTES - 4..], &(APERTURE + WINDOW as u32 - 4).to_le_bytes());
        assert_eq!((mmio.selector, mmio.reads, mmio.writes), (7, PAGE_BYTES / 4, 2));
    }

    extern crate std;
    struct Entries { selector: u32, words: [u32; 4], log: std::vec::Vec<u32> }

    impl Mmio for Entries {
        fn read(&mut self, offset: u32) -> u32 {
            if offset == SELECTOR { return self.selector; }
            self.words[((offset - APERTURE - 0xf_3010) / 4) as usize]
        }
        fn write(&mut self, offset: u32, value: u32) {
            if offset == SELECTOR { self.selector = value; return; }
            self.log.push(offset);
            self.words[((offset - APERTURE - 0xf_3010) / 4) as usize] = value;
        }
    }

    #[test]
    fn entries_go_valid_high_first_and_invalid_low_first() {
        let owned = 0x2f_0000..0x30_0000;
        let at = 0x2f_3010;
        let mut io = Entries { selector: 7, words: [0; 4], log: std::vec::Vec::new() };
        let old = unsafe { replace_entry(&mut io, owned.clone(), at, 0x1234_5678_9abc_def1) }.unwrap();
        assert_eq!(old, 0);
        assert_eq!(io.log, [APERTURE + 0xf_3014, APERTURE + 0xf_3010]);
        assert_eq!((io.words[0], io.words[1], io.selector), (0x9abc_def1, 0x1234_5678, 7));
        io.log.clear();
        let old = unsafe { replace_entry(&mut io, owned.clone(), at, 0) }.unwrap();
        assert_eq!(old, 0x1234_5678_9abc_def1);
        assert_eq!(io.log, [APERTURE + 0xf_3010, APERTURE + 0xf_3014]);
        assert!(unsafe { replace_entry(&mut io, owned.clone(), at + 4, 1) }.is_err());
        assert!(unsafe { replace_entry(&mut io, owned, 0x30_0000, 1) }.is_err());
    }

    struct ZeroMock {
        selector: u32,
        selector_writes: usize,
        writes64: usize,
        reads: usize,
    }

    impl Mmio for ZeroMock {
        fn read(&mut self, offset: u32) -> u32 {
            if offset == SELECTOR { return self.selector; }
            assert!((APERTURE..APERTURE + WINDOW as u32).contains(&offset));
            self.reads += 1;
            0
        }
        fn write(&mut self, offset: u32, value: u32) {
            if offset == SELECTOR {
                self.selector = value;
                self.selector_writes += 1;
                return;
            }
            assert_eq!(value, 0);
        }
        fn write64(&mut self, offset: u32, value: u64) {
            assert!((APERTURE..APERTURE + WINDOW as u32).contains(&offset));
            assert_eq!(value, 0);
            self.writes64 += 1;
        }
    }

    #[test]
    fn zero_range_streams_64bit_across_window_boundary_with_minimal_reads() {
        // Spans the 1 MiB boundary at 0x20_0000: 1 page below + 2 pages above.
        let owned = 0x10_0000..0x30_0000;
        let range = 0x1f_f000..0x20_2000;
        let mut io = ZeroMock { selector: 9, selector_writes: 0, writes64: 0, reads: 0 };
        unsafe { zero_range(&mut io, owned.clone(), range) }.unwrap();
        // 3 pages = 12288 bytes -> 1536 64-bit writes, 2 window switches + 1 restore, 4 verify reads.
        assert_eq!(io.selector, 9);
        assert_eq!(io.selector_writes, 3);
        assert_eq!(io.writes64, 3 * PAGE_BYTES / 8);
        assert_eq!(io.reads, 4);
        // Bounds checks reject unaligned / out-of-range.
        assert!(unsafe { zero_range(&mut io, owned.clone(), 0x1f_f000..0x30_1000) }.is_err());
        assert!(unsafe { zero_range(&mut io, owned, 0x1f_f004..0x20_0000) }.is_err());
    }
}
