// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust SWAR 64-bit `WRPKRU` (`0F 01 EF`), `XRSTOR` (`0F AE /5`), and
//! `XRSTORS` (`0F C7 /3`) executable-segment safety scanner.
//!
//! Replaces `scripts/key_bytes.py` in `#![no_std]` + `alloc` Rust with
//! `#![forbid(unsafe_code)]`, scanning 8 bytes per iteration via SWAR
//! `0x0F`-prefix detection and parsing ELF64 `PT_LOAD` (`PF_X`) segments and
//! `ET_REL` `SHT_PROGBITS` (`SHF_EXECINSTR`) sections directly.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

const SWAR_LO: u64 = 0x0101_0101_0101_0101;
const SWAR_HI: u64 = 0x8080_8080_8080_8080;
const SWAR_0F: u64 = 0x0F0F_0F0F_0F0F_0F0F;

/// Forbidden x86_64 PKU / XSAVE state-manipulation instruction sequences
/// refused by the SexOS program loader (`sex_pdx::program_code::refused`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ForbiddenInstruction {
    /// `WRPKRU` (`0F 01 EF`) — mutates PKRU protection keys directly.
    Wrpkru,
    /// `XRSTOR` (`0F AE /5`, memory form `mod != 3`) — restores PKRU via XSAVE area.
    Xrstor,
    /// `XRSTORS` (`0F C7 /3`, memory form `mod != 3`) — supervisor XSAVE restore.
    Xrstors,
}

impl ForbiddenInstruction {
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Wrpkru => "WRPKRU",
            Self::Xrstor => "XRSTOR",
            Self::Xrstors => "XRSTORS",
        }
    }
}

impl fmt::Display for ForbiddenInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic())
    }
}

/// Classifies the two bytes following a `0x0F` escape prefix.
///
/// Exact rule matching `sex_pdx::program_code::refused` and `scripts/key_bytes.py`:
/// - `0F 01 EF`: `WRPKRU`
/// - `0F AE /5` (`(b2 >> 3) & 7 == 5 && (b2 >> 6) != 3`): `XRSTOR` (memory form)
/// - `0F C7 /3` (`(b2 >> 3) & 7 == 3 && (b2 >> 6) != 3`): `XRSTORS` (memory form)
#[inline]
pub const fn classify_after_0f(b1: u8, b2: u8) -> Option<ForbiddenInstruction> {
    if b1 == 0x01 && b2 == 0xEF {
        Some(ForbiddenInstruction::Wrpkru)
    } else if b1 == 0xAE && (b2 & 0x38) == 0x28 && b2 < 0xC0 {
        Some(ForbiddenInstruction::Xrstor)
    } else if b1 == 0xC7 && (b2 & 0x38) == 0x18 && b2 < 0xC0 {
        Some(ForbiddenInstruction::Xrstors)
    } else {
        None
    }
}

/// A single forbidden instruction byte sequence hit inside an executable region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanFinding {
    pub region: String,
    pub file_offset: u64,
    pub virtual_address: u64,
    pub instruction: ForbiddenInstruction,
    pub bytes: [u8; 3],
}

/// Overall safety verdict returned by the scanner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanVerdict {
    Clean {
        bytes_scanned: u64,
        regions_scanned: usize,
    },
    Forbidden {
        bytes_scanned: u64,
        regions_scanned: usize,
        findings: Vec<ScanFinding>,
    },
}

impl ScanVerdict {
    pub fn is_clean(&self) -> bool {
        matches!(self, Self::Clean { .. })
    }

    pub fn bytes_scanned(&self) -> u64 {
        match self {
            Self::Clean { bytes_scanned, .. } | Self::Forbidden { bytes_scanned, .. } => {
                *bytes_scanned
            }
        }
    }

    pub fn regions_scanned(&self) -> usize {
        match self {
            Self::Clean {
                regions_scanned, ..
            }
            | Self::Forbidden {
                regions_scanned, ..
            } => *regions_scanned,
        }
    }

    pub fn findings(&self) -> &[ScanFinding] {
        match self {
            Self::Clean { .. } => &[],
            Self::Forbidden { findings, .. } => findings,
        }
    }
}

/// Errors encountered while parsing an ELF64 container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanError {
    UnsupportedElfClass,
    TruncatedProgramHeaders,
    TruncatedSectionHeaders,
    SegmentOutOfBounds,
    OverlappingSegments,
}

impl fmt::Display for ScanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedElfClass => {
                write!(f, "expected 64-bit little-endian ELF (ELFCLASS64 + ELFDATA2LSB)")
            }
            Self::TruncatedProgramHeaders => write!(f, "truncated ELF64 program header table"),
            Self::TruncatedSectionHeaders => write!(f, "truncated ELF64 section header table"),
            Self::SegmentOutOfBounds => write!(f, "ELF64 executable segment extends past EOF"),
            Self::OverlappingSegments => {
                write!(f, "ELF64 executable segments overlap in file or virtual memory")
            }
        }
    }
}

#[inline(always)]
fn scan_swar_word<F: FnMut(usize, ForbiddenInstruction)>(
    data: &[u8],
    base: usize,
    word: u64,
    x: u64,
    mut mask: u64,
    on_hit: &mut F,
) {
    while mask != 0 {
        let lane = (mask.trailing_zeros() >> 3) as usize;
        mask &= mask - 1;
        // Filter the rare SWAR borrow false positive (`0x0F`, `0x0E`) directly
        // from the XORed register without reloading `data[pos]`.
        if ((x >> (lane * 8)) & 0xFF) == 0 {
            let pos = base + lane;
            let (b1, b2) = if lane <= 5 {
                let shifted = word >> ((lane + 1) * 8);
                (shifted as u8, (shifted >> 8) as u8)
            } else {
                (data[pos + 1], data[pos + 2])
            };
            if let Some(inst) = classify_after_0f(b1, b2) {
                on_hit(pos, inst);
            }
        }
    }
}

/// Zero-allocation 64-byte SIMD-friendly `0x0F` pre-filter + 64-bit SWAR scanner
/// invoking `on_hit` in strict ascending offset order for every forbidden 3-byte sequence.
pub(crate) fn scan_slice_swar_each<F: FnMut(usize, ForbiddenInstruction)>(
    data: &[u8],
    mut on_hit: F,
) {
    if data.len() < 3 {
        return;
    }
    let limit = data.len() - 2;
    let scan_head = &data[..limit];

    let mut base = 0usize;
    let mut chunks64 = scan_head.chunks_exact(64);
    for chunk in &mut chunks64 {
        // 4x16-byte lane-parallel reduction with zero loop-carried dependency:
        // LLVM lowers this to 4x NEON `cmeq.16b` / SSE2 `pcmpeqb` + 3x `or`.
        let mut lanes = [0u8; 16];
        for i in 0..16 {
            lanes[i] = u8::from(chunk[i] == 0x0F)
                | u8::from(chunk[i + 16] == 0x0F)
                | u8::from(chunk[i + 32] == 0x0F)
                | u8::from(chunk[i + 48] == 0x0F);
        }
        if u128::from_ne_bytes(lanes) != 0 {
            let mut sub = 0usize;
            while sub < 64 {
                let word = u64::from_le_bytes([
                    chunk[sub],
                    chunk[sub + 1],
                    chunk[sub + 2],
                    chunk[sub + 3],
                    chunk[sub + 4],
                    chunk[sub + 5],
                    chunk[sub + 6],
                    chunk[sub + 7],
                ]);
                let x = word ^ SWAR_0F;
                let mask = x.wrapping_sub(SWAR_LO) & !x & SWAR_HI;
                if mask != 0 {
                    scan_swar_word(data, base + sub, word, x, mask, &mut on_hit);
                }
                sub += 8;
            }
        }
        base += 64;
    }

    let mut chunks8 = chunks64.remainder().chunks_exact(8);
    for chunk in &mut chunks8 {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let x = word ^ SWAR_0F;
        let mask = x.wrapping_sub(SWAR_LO) & !x & SWAR_HI;
        if mask != 0 {
            scan_swar_word(data, base, word, x, mask, &mut on_hit);
        }
        base += 8;
    }

    // Scalar tail for the remaining `< 8` positions up to `limit`.
    for pos in base..limit {
        if data[pos] == 0x0F {
            if let Some(inst) = classify_after_0f(data[pos + 1], data[pos + 2]) {
                on_hit(pos, inst);
            }
        }
    }
}

/// Scans a raw executable byte slice using 64-bit SWAR `0x0F`-byte detection.
///
/// Returns `(byte_offset, ForbiddenInstruction)` for every matching 3-byte
/// sequence at any alignment, including sequences crossing 8-byte word boundaries.
pub fn scan_slice_swar(data: &[u8]) -> Vec<(usize, ForbiddenInstruction)> {
    let mut hits = Vec::new();
    scan_slice_swar_each(data, |pos, inst| hits.push((pos, inst)));
    hits
}

/// Scans a raw executable buffer and returns a [`ScanVerdict`].
pub fn scan_raw_bytes(data: &[u8]) -> ScanVerdict {
    let mut findings = Vec::new();
    scan_slice_swar_each(data, |off, instruction| {
        findings.push(ScanFinding {
            region: "raw".to_string(),
            file_offset: off as u64,
            virtual_address: off as u64,
            instruction,
            bytes: [data[off], data[off + 1], data[off + 2]],
        });
    });
    if findings.is_empty() {
        ScanVerdict::Clean {
            bytes_scanned: data.len() as u64,
            regions_scanned: 1,
        }
    } else {
        ScanVerdict::Forbidden {
            bytes_scanned: data.len() as u64,
            regions_scanned: 1,
            findings,
        }
    }
}

#[inline]
fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn le64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        b[o],
        b[o + 1],
        b[o + 2],
        b[o + 3],
        b[o + 4],
        b[o + 5],
        b[o + 6],
        b[o + 7],
    ])
}

fn cstr_from_table(table: &[u8], offset: usize) -> String {
    if offset >= table.len() {
        return String::new();
    }
    let slice = &table[offset..];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    core::str::from_utf8(&slice[..end])
        .unwrap_or("<non-utf8>")
        .to_string()
}

/// Metadata for one executable region inside an ELF64 container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecRegion {
    pub segment_idx: usize,
    pub name: String,
    pub file_offset: usize,
    pub size: usize,
    pub virtual_address: u64,
}

/// Enumerates executable regions in an ELF64 binary (`PT_LOAD` + `PF_X` for
/// `ET_EXEC`/`ET_DYN`, or `SHT_PROGBITS` + `SHF_EXECINSTR` for `ET_REL`).
///
/// Callers must pass a buffer starting with `\x7fELF` and at least 64 bytes long.
pub fn list_exec_regions(data: &[u8]) -> Result<Vec<ExecRegion>, ScanError> {
    if data.len() < 64 || &data[0..4] != b"\x7fELF" || data[4] != 2 || data[5] != 1 {
        return Err(ScanError::UnsupportedElfClass);
    }

    let e_type = le16(data, 16);
    let mut regions = Vec::new();
    let mut file_ranges: Vec<(u64, u64)> = Vec::new();
    let mut va_ranges: Vec<(u64, u64)> = Vec::new();

    match e_type {
        1 => {
            // ET_REL: SHT_PROGBITS (1) sections with SHF_EXECINSTR (0x4).
            let e_shoff =
                usize::try_from(le64(data, 40)).map_err(|_| ScanError::TruncatedSectionHeaders)?;
            let e_shentsize = le16(data, 58) as usize;
            let e_shnum = le16(data, 60) as usize;
            let e_shstrndx = le16(data, 62) as usize;

            let table_bytes = e_shentsize
                .checked_mul(e_shnum)
                .ok_or(ScanError::TruncatedSectionHeaders)?;
            let table_end = e_shoff
                .checked_add(table_bytes)
                .ok_or(ScanError::TruncatedSectionHeaders)?;
            if e_shentsize < 64 || table_end > data.len() {
                return Err(ScanError::TruncatedSectionHeaders);
            }

            let shstrtab: &[u8] = if e_shstrndx < e_shnum {
                let s = &data[e_shoff + e_shstrndx * e_shentsize..][..e_shentsize];
                let off_ok = usize::try_from(le64(s, 24)).ok();
                let sz_ok = usize::try_from(le64(s, 32)).ok();
                match (off_ok, sz_ok) {
                    (Some(off), Some(sz)) => match off.checked_add(sz) {
                        Some(end) => data.get(off..end).unwrap_or(&[]),
                        None => &[],
                    },
                    _ => &[],
                }
            } else {
                &[]
            };

            for idx in 0..e_shnum {
                let sh = &data[e_shoff + idx * e_shentsize..][..e_shentsize];
                let sh_name_off = le32(sh, 0) as usize;
                let sh_type = le32(sh, 4);
                let sh_flags = le64(sh, 8);
                let sh_addr = le64(sh, 16);
                let sh_offset_u64 = le64(sh, 24);
                let sh_size_u64 = le64(sh, 32);

                const SHT_PROGBITS: u32 = 1;
                const SHF_EXECINSTR: u64 = 0x4;
                if sh_type == SHT_PROGBITS && (sh_flags & SHF_EXECINSTR) != 0 {
                    let sh_offset =
                        usize::try_from(sh_offset_u64).map_err(|_| ScanError::SegmentOutOfBounds)?;
                    let sh_size =
                        usize::try_from(sh_size_u64).map_err(|_| ScanError::SegmentOutOfBounds)?;
                    let end = sh_offset
                        .checked_add(sh_size)
                        .ok_or(ScanError::SegmentOutOfBounds)?;
                    if end > data.len() {
                        return Err(ScanError::SegmentOutOfBounds);
                    }
                    let va_end = sh_addr
                        .checked_add(sh_size_u64)
                        .ok_or(ScanError::SegmentOutOfBounds)?;
                    if sh_size > 0 {
                        file_ranges.push((sh_offset_u64, end as u64));
                        if sh_addr != 0 {
                            va_ranges.push((sh_addr, va_end));
                        }
                    }
                    regions.push(ExecRegion {
                        segment_idx: idx,
                        name: cstr_from_table(shstrtab, sh_name_off),
                        file_offset: sh_offset,
                        size: sh_size,
                        virtual_address: sh_addr,
                    });
                }
            }
        }
        2 | 3 => {
            // ET_EXEC (2) / ET_DYN (3): PT_LOAD (1) segments with PF_X (0x1).
            let e_phoff =
                usize::try_from(le64(data, 32)).map_err(|_| ScanError::TruncatedProgramHeaders)?;
            let e_phentsize = le16(data, 54) as usize;
            let e_phnum = le16(data, 56) as usize;

            let table_bytes = e_phentsize
                .checked_mul(e_phnum)
                .ok_or(ScanError::TruncatedProgramHeaders)?;
            let table_end = e_phoff
                .checked_add(table_bytes)
                .ok_or(ScanError::TruncatedProgramHeaders)?;
            if e_phentsize < 56 || table_end > data.len() {
                return Err(ScanError::TruncatedProgramHeaders);
            }

            for idx in 0..e_phnum {
                let ph = &data[e_phoff + idx * e_phentsize..][..e_phentsize];
                let p_type = le32(ph, 0);
                let p_flags = le32(ph, 4);
                let p_offset_u64 = le64(ph, 8);
                let p_vaddr = le64(ph, 16);
                let p_filesz_u64 = le64(ph, 32);
                let p_memsz = le64(ph, 40);

                const PT_LOAD: u32 = 1;
                const PF_X: u32 = 0x1;
                if p_type == PT_LOAD && (p_flags & PF_X) != 0 {
                    if p_filesz_u64 > p_memsz {
                        return Err(ScanError::SegmentOutOfBounds);
                    }
                    let p_offset =
                        usize::try_from(p_offset_u64).map_err(|_| ScanError::SegmentOutOfBounds)?;
                    let p_filesz =
                        usize::try_from(p_filesz_u64).map_err(|_| ScanError::SegmentOutOfBounds)?;
                    let end = p_offset
                        .checked_add(p_filesz)
                        .ok_or(ScanError::SegmentOutOfBounds)?;
                    if end > data.len() {
                        return Err(ScanError::SegmentOutOfBounds);
                    }
                    let va_end = p_vaddr
                        .checked_add(p_memsz)
                        .ok_or(ScanError::SegmentOutOfBounds)?;
                    if p_filesz > 0 {
                        file_ranges.push((p_offset_u64, end as u64));
                    }
                    if p_memsz > 0 {
                        va_ranges.push((p_vaddr, va_end));
                    }
                    regions.push(ExecRegion {
                        segment_idx: idx,
                        name: "LOAD".to_string(),
                        file_offset: p_offset,
                        size: p_filesz,
                        virtual_address: p_vaddr,
                    });
                }
            }
        }
        _ => return Err(ScanError::UnsupportedElfClass),
    }

    // Reject overlapping executable file or virtual-address ranges so seams
    // cannot be missed and hits cannot be double-counted or ambiguously aliased.
    if file_ranges.len() > 1 {
        file_ranges.sort_unstable_by_key(|&(start, _)| start);
        for pair in file_ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(ScanError::OverlappingSegments);
            }
        }
    }
    if va_ranges.len() > 1 {
        va_ranges.sort_unstable_by_key(|&(start, _)| start);
        for pair in va_ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(ScanError::OverlappingSegments);
            }
        }
    }

    Ok(regions)
}

/// Scans an ELF64 binary (executable, PIE, kernel, or `.o` relocatable object)
/// or falls back to scanning a raw binary buffer if the `\x7fELF` magic is absent.
pub fn scan_elf_or_raw(data: &[u8]) -> Result<ScanVerdict, ScanError> {
    if data.len() < 64 || &data[0..4] != b"\x7fELF" {
        return Ok(scan_raw_bytes(data));
    }

    let regions = list_exec_regions(data)?;
    let mut findings = Vec::new();
    let mut bytes_scanned = 0u64;
    let regions_scanned = regions.len();

    for region in regions {
        let slice = &data[region.file_offset..region.file_offset + region.size];
        bytes_scanned = bytes_scanned.saturating_add(slice.len() as u64);

        scan_slice_swar_each(slice, |rel_off, instruction| {
            findings.push(ScanFinding {
                region: region.name.clone(),
                file_offset: (region.file_offset + rel_off) as u64,
                virtual_address: region.virtual_address.saturating_add(rel_off as u64),
                instruction,
                bytes: [slice[rel_off], slice[rel_off + 1], slice[rel_off + 2]],
            });
        });
    }

    if findings.is_empty() {
        Ok(ScanVerdict::Clean {
            bytes_scanned,
            regions_scanned,
        })
    } else {
        Ok(ScanVerdict::Forbidden {
            bytes_scanned,
            regions_scanned,
            findings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn naive_oracle(data: &[u8]) -> Vec<(usize, ForbiddenInstruction)> {
        if data.len() < 3 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for i in 0..data.len() - 2 {
            if data[i] == 0x0F {
                if let Some(inst) = classify_after_0f(data[i + 1], data[i + 2]) {
                    out.push((i, inst));
                }
            }
        }
        out
    }

    #[test]
    fn swar_matches_oracle_across_all_alignments_and_borrow_edge_cases() {
        // Test every alignment offset 0..16, including cross-u64-word boundaries (offsets 6 & 7)
        // and the `0x0F, 0x0E` SWAR borrow edge case!
        let patterns: [([u8; 3], Option<ForbiddenInstruction>); 6] = [
            ([0x0F, 0x01, 0xEF], Some(ForbiddenInstruction::Wrpkru)),
            ([0x0F, 0xAE, 0x28], Some(ForbiddenInstruction::Xrstor)), // mod=0, reg=5
            ([0x0F, 0xC7, 0x18], Some(ForbiddenInstruction::Xrstors)), // mod=0, reg=3
            ([0x0F, 0xAE, 0xE8], None),                               // register form mod=3 -> allowed
            ([0x0F, 0xC7, 0xD8], None),                               // register form mod=3 -> allowed
            ([0x0F, 0x0E, 0xEF], None),                               // SWAR borrow trap -> allowed
        ];

        for (pat, expected) in patterns {
            for offset in 0..16 {
                let mut buf = vec![0x90u8; 32];
                buf[offset..offset + 3].copy_from_slice(&pat);
                let swar = scan_slice_swar(&buf);
                let oracle = naive_oracle(&buf);
                assert_eq!(swar, oracle, "mismatch at offset {offset} for {pat:02x?}");
                if let Some(inst) = expected {
                    assert_eq!(swar, vec![(offset, inst)]);
                } else {
                    assert!(swar.is_empty());
                }
            }
        }
    }

    #[test]
    fn scans_synthetic_elf64_exec_segment_and_ignores_non_exec_data() {
        // Build a minimal 64-bit little-endian ELF with 2 PT_LOAD segments:
        // - Seg 0 (PF_R | PF_X) at file offset 0x100, vaddr 0x401000: contains WRPKRU at +7
        // - Seg 1 (PF_R only)   at file offset 0x120, vaddr 0x402000: contains WRPKRU (must be ignored!)
        let mut elf = vec![0u8; 0x140];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff = 64
        elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize = 56
        elf[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum = 2

        // Program header 0: PT_LOAD, PF_R|PF_X (5), off=0x100, vaddr=0x401000, filesz=0x20, memsz=0x20
        let ph0 = 64;
        elf[ph0..ph0 + 4].copy_from_slice(&1u32.to_le_bytes());
        elf[ph0 + 4..ph0 + 8].copy_from_slice(&5u32.to_le_bytes());
        elf[ph0 + 8..ph0 + 16].copy_from_slice(&0x100u64.to_le_bytes());
        elf[ph0 + 16..ph0 + 24].copy_from_slice(&0x401000u64.to_le_bytes());
        elf[ph0 + 32..ph0 + 40].copy_from_slice(&0x20u64.to_le_bytes());
        elf[ph0 + 40..ph0 + 48].copy_from_slice(&0x20u64.to_le_bytes());

        // Program header 1: PT_LOAD, PF_R (4), off=0x120, vaddr=0x402000, filesz=0x20, memsz=0x20
        let ph1 = 64 + 56;
        elf[ph1..ph1 + 4].copy_from_slice(&1u32.to_le_bytes());
        elf[ph1 + 4..ph1 + 8].copy_from_slice(&4u32.to_le_bytes());
        elf[ph1 + 8..ph1 + 16].copy_from_slice(&0x120u64.to_le_bytes());
        elf[ph1 + 16..ph1 + 24].copy_from_slice(&0x402000u64.to_le_bytes());
        elf[ph1 + 32..ph1 + 40].copy_from_slice(&0x20u64.to_le_bytes());
        elf[ph1 + 40..ph1 + 48].copy_from_slice(&0x20u64.to_le_bytes());

        // Put WRPKRU in Seg 0 at +7 (crosses 8-byte SWAR boundary!)
        elf[0x100 + 7..0x100 + 10].copy_from_slice(&[0x0F, 0x01, 0xEF]);
        // Put WRPKRU in non-executable Seg 1 at +4 (should NOT be flagged)
        elf[0x120 + 4..0x120 + 7].copy_from_slice(&[0x0F, 0x01, 0xEF]);

        let verdict = scan_elf_or_raw(&elf).unwrap();
        assert!(!verdict.is_clean());
        assert_eq!(verdict.regions_scanned(), 1);
        assert_eq!(verdict.bytes_scanned(), 0x20);
        assert_eq!(verdict.findings().len(), 1);
        let f = &verdict.findings()[0];
        assert_eq!(f.instruction, ForbiddenInstruction::Wrpkru);
        assert_eq!(f.file_offset, 0x107);
        assert_eq!(f.virtual_address, 0x401007);
    }
}
