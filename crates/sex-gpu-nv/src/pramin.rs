// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! GA104 BAR0 instance-memory aperture for staging private VRAM pages.

use core::ops::Range;
use crate::{copy_vm::PAGE_BYTES, Error, Mmio};

// GA104 uses Nouveau's NV50 instance-memory aperture: a 1 MiB view, with
// the window base encoded in the selector in 64 KiB units.
const SELECTOR: u32 = 0x001700;
const APERTURE: u32 = 0x700000;
const WINDOW: u64 = 1 << 20;

/// Static 4 KiB zero page for single-burst PRAMIN page-table and context zeroing.
pub static ZERO_PAGE: [u8; PAGE_BYTES] = [0u8; PAGE_BYTES];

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

/// Write and verify one unpublished VRAM page using a single 4 KiB burst write,
/// then restore the selector.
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
    with_window(mmio, address, |mmio, offset| write_slice_and_verify(mmio, offset, bytes))
}

/// Zero and verify one unpublished VRAM page through PRAMIN using a single
/// 4 KiB burst write of [`ZERO_PAGE`], then restore the selector.
///
/// # Safety
/// Same safety preconditions as [`stage_page`].
pub unsafe fn zero_page(
    mmio: &mut impl Mmio, owned_vram: Range<u64>, address: u64,
) -> Result<(), Error> {
    unsafe { stage_page(mmio, owned_vram, address, &ZERO_PAGE) }
}

/// Write and verify a contiguous 4-byte-aligned byte slice in owned,
/// unpublished local VRAM through PRAMIN using batched [`Mmio::write_burst`]
/// calls (one per 1 MiB PRAMIN window crossed), then restore the selector.
///
/// # Safety
/// The caller owns `owned_vram`, has verified that the enabled aperture
/// targets local VRAM, and has exclusive use of the selector for the
/// transaction. Engines must have no reference to the range during the write.
/// An error leaves the range unpublished with potentially incomplete contents.
pub unsafe fn write_burst(
    mmio: &mut impl Mmio, owned_vram: Range<u64>, address: u64, bytes: &[u8],
) -> Result<(), Error> {
    if bytes.is_empty() || bytes.len() % 4 != 0 || address % 4 != 0 {
        return Err(Error::Gsp("PRAMIN burst not 4-byte aligned or empty"));
    }
    let end = address
        .checked_add(bytes.len() as u64)
        .ok_or(Error::Gsp("PRAMIN burst address overflow"))?;
    if address < owned_vram.start || end > owned_vram.end.min(1 << 37) {
        return Err(Error::Gsp("PRAMIN burst outside owned VRAM"));
    }
    let mut cursor = address;
    let mut rest = bytes;
    while !rest.is_empty() {
        let window_end = (cursor & !(WINDOW - 1)) + WINDOW;
        let chunk_len = ((window_end - cursor) as usize).min(rest.len());
        let (chunk, tail) = rest.split_at(chunk_len);
        with_window(mmio, cursor, |mmio, offset| {
            write_slice_and_verify(mmio, offset, chunk)
        })?;
        cursor += chunk_len as u64;
        rest = tail;
    }
    Ok(())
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

fn write_slice_and_verify(mmio: &mut impl Mmio, start: u32, bytes: &[u8]) -> Result<(), Error> {
    mmio.write_burst(start, bytes);
    let matches = bytes.chunks_exact(4).enumerate().all(|(index, word)| {
        let expected = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        mmio.read(start + index as u32 * 4) == expected
    });
    if !matches {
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

    struct BurstVram {
        selector: u32,
        base: u64,
        mem: std::vec::Vec<u8>,
        word_writes: usize,
        burst_calls: usize,
        burst_bytes: usize,
    }

    impl BurstVram {
        fn new(base: u64, len: usize, fill: u8) -> Self {
            Self {
                selector: 7,
                base,
                mem: std::vec![fill; len],
                word_writes: 0,
                burst_calls: 0,
                burst_bytes: 0,
            }
        }

        fn vram_index(&self, offset: u32) -> usize {
            let vram_addr = (u64::from(self.selector) << 16) + u64::from(offset - APERTURE);
            (vram_addr - self.base) as usize
        }
    }

    impl Mmio for BurstVram {
        fn read(&mut self, offset: u32) -> u32 {
            if offset == SELECTOR {
                return self.selector;
            }
            let idx = self.vram_index(offset);
            u32::from_le_bytes(self.mem[idx..idx + 4].try_into().unwrap())
        }

        fn write(&mut self, offset: u32, value: u32) {
            if offset == SELECTOR {
                self.selector = value;
                return;
            }
            self.word_writes += 1;
            let idx = self.vram_index(offset);
            self.mem[idx..idx + 4].copy_from_slice(&value.to_le_bytes());
        }

        fn write_burst(&mut self, offset: u32, bytes: &[u8]) {
            assert_ne!(offset, SELECTOR);
            self.burst_calls += 1;
            self.burst_bytes += bytes.len();
            let idx = self.vram_index(offset);
            // Exercise the real volatile 64-bit burst helper to prove equivalence.
            unsafe { crate::write_volatile_burst(self.mem.as_mut_ptr().add(idx), bytes) };
        }
    }

    #[test]
    fn zero_page_uses_single_burst_write_and_matches_word_by_word() {
        let base = 0x0400_0000;
        let owned = base..base + PAGE_BYTES as u64;
        let mut batched = BurstVram::new(base, PAGE_BYTES, 0xa5);
        unsafe { zero_page(&mut batched, owned.clone(), base) }.unwrap();

        // 1 batched write_burst call per 4 KiB page instead of 1024 word writes.
        assert_eq!(batched.burst_calls, 1);
        assert_eq!(batched.burst_bytes, PAGE_BYTES);
        assert_eq!(batched.word_writes, 0);
        assert_eq!(batched.selector, 7);
        assert_eq!(batched.mem.as_slice(), &ZERO_PAGE);

        // Compare byte-for-byte against a word-by-word Mmio implementation.
        struct WordOnly(BurstVram);
        impl Mmio for WordOnly {
            fn read(&mut self, offset: u32) -> u32 { self.0.read(offset) }
            fn write(&mut self, offset: u32, value: u32) { self.0.write(offset, value) }
        }
        let mut word_only = WordOnly(BurstVram::new(base, PAGE_BYTES, 0xa5));
        unsafe { zero_page(&mut word_only, owned.clone(), base) }.unwrap();
        assert_eq!(word_only.0.word_writes, PAGE_BYTES / 4);
        assert_eq!(word_only.0.burst_calls, 0);
        assert_eq!(batched.mem, word_only.0.mem);

        // Out-of-bounds zero_page is rejected without touching VRAM.
        assert!(unsafe { zero_page(&mut batched, owned, base + PAGE_BYTES as u64) }.is_err());
        assert_eq!(batched.burst_calls, 1);
    }

    #[test]
    fn write_burst_stages_contiguous_slices_across_window_and_matches_word_by_word() {
        // Span across a 1 MiB PRAMIN window boundary (0x040f_f800..0x0410_0800).
        let base = 0x040f_f000u64;
        let len = 2 * PAGE_BYTES;
        let owned = base..base + len as u64;
        let payload: std::vec::Vec<u8> = (0..PAGE_BYTES).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();

        // Intra-window burst: 1 write_burst call.
        let mut intra = BurstVram::new(base, len, 0);
        unsafe { write_burst(&mut intra, owned.clone(), base + 0x104, &payload[..256]) }.unwrap();
        assert_eq!(intra.burst_calls, 1);
        assert_eq!(intra.word_writes, 0);
        assert_eq!(&intra.mem[0x104..0x204], &payload[..256]);

        // Cross-window burst: splits cleanly into 2 write_burst calls.
        let mut cross = BurstVram::new(base, len, 0xff);
        let start = base + 0x800;
        unsafe { write_burst(&mut cross, owned.clone(), start, &payload) }.unwrap();
        assert_eq!(cross.burst_calls, 2);
        assert_eq!(cross.burst_bytes, PAGE_BYTES);
        assert_eq!(cross.word_writes, 0);
        assert_eq!(cross.selector, 7);

        // Byte-for-byte equivalence with default word-by-word writes.
        struct WordOnly(BurstVram);
        impl Mmio for WordOnly {
            fn read(&mut self, offset: u32) -> u32 { self.0.read(offset) }
            fn write(&mut self, offset: u32, value: u32) { self.0.write(offset, value) }
        }
        let mut word_only = WordOnly(BurstVram::new(base, len, 0xff));
        unsafe { write_burst(&mut word_only, owned.clone(), start, &payload) }.unwrap();
        assert_eq!(word_only.0.word_writes, PAGE_BYTES / 4);
        assert_eq!(cross.mem, word_only.0.mem);

        // Rejects empty, unaligned, or out-of-bounds slices.
        assert!(unsafe { write_burst(&mut cross, owned.clone(), start, &[]) }.is_err());
        assert!(unsafe { write_burst(&mut cross, owned.clone(), start + 2, &payload[..4]) }.is_err());
        assert!(unsafe { write_burst(&mut cross, owned.clone(), start, &payload[..6]) }.is_err());
        assert!(unsafe { write_burst(&mut cross, owned, base + len as u64 - 4, &payload[..8]) }.is_err());
    }
}
