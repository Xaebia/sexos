// SPDX-License-Identifier: GPL-3.0-only
//! Linux x86_64 ELF64 loader for Crossdress Drag cells:
//! parses `ET_EXEC` and `ET_DYN` (PIE) ELF64 executables and dynamic interpreters
//! (`PT_INTERP`, e.g. `ld-linux-x86-64.so.2`), maps `PT_LOAD` segments with strict W^X,
//! applies `DT_RELA` / `DT_RELR` relative relocations for static-PIE, sets up Variant-II
//! `%fs` TLS (`PT_TLS`), and lays out the initial Linux x86_64 stack (`argc`, `argv`,
//! `envp`, `auxv`).

use crate::cell::{Access, Cell, PAGE};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

pub const ET_EXEC: u16 = 2;
pub const ET_DYN: u16 = 3;
pub const EM_X86_64: u16 = 62;

pub const PT_LOAD: u32 = 1;
pub const PT_DYNAMIC: u32 = 2;
pub const PT_INTERP: u32 = 3;
pub const PT_PHDR: u32 = 6;
pub const PT_TLS: u32 = 7;
pub const PT_GNU_STACK: u32 = 0x6474_E551;
pub const PT_GNU_RELRO: u32 = 0x6474_E552;

pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;
pub const PF_R: u32 = 4;

// Auxiliary vector types (Linux x86_64 ABI)
pub const AT_NULL: u64 = 0;
pub const AT_PHDR: u64 = 3;
pub const AT_PHENT: u64 = 4;
pub const AT_PHNUM: u64 = 5;
pub const AT_PAGESZ: u64 = 6;
pub const AT_BASE: u64 = 7;
pub const AT_FLAGS: u64 = 8;
pub const AT_ENTRY: u64 = 9;
pub const AT_UID: u64 = 11;
pub const AT_EUID: u64 = 12;
pub const AT_GID: u64 = 13;
pub const AT_EGID: u64 = 14;
pub const AT_PLATFORM: u64 = 15;
pub const AT_HWCAP: u64 = 16;
pub const AT_CLKTCK: u64 = 17;
pub const AT_SECURE: u64 = 23;
pub const AT_RANDOM: u64 = 25;
pub const AT_EXECFN: u64 = 31;

/// Default base address for `ET_DYN` main executables when `p_vaddr` starts at 0.
pub const PIE_BASE: u64 = 0x0000_0000_0040_0000;
/// Default base address for `PT_INTERP` (`ld-linux-x86-64.so.2`).
pub const INTERP_BASE: u64 = 0x0000_7F00_0000_0000;
/// Linux guest user stack top (leaves room below `USER_TOP`).
pub const LINUX_STACK_TOP: u64 = 0x0000_7FF7_FF00_0000;
pub const LINUX_STACK_BYTES: u64 = 2 << 20;
/// Linux TLS region base (`%fs` TCB).
pub const LINUX_TLS_VA: u64 = 0x0000_7FF7_FFE0_0000;
/// Initial `brk` starts at the page-aligned end of the main image.
pub const MAX_ELF_IMAGE: u64 = 256 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotElf,
    WrongArch,
    Bounds,
    WxViolation,
    TooBig,
    MissingInterpreter,
    Cell(crate::cell::Error),
}

impl From<crate::cell::Error> for Error {
    fn from(e: crate::cell::Error) -> Self {
        Error::Cell(e)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Phdr {
    pub p_type: u32,
    pub p_flags: u32,
    pub p_offset: u64,
    pub p_vaddr: u64,
    pub p_filesz: u64,
    pub p_memsz: u64,
    pub p_align: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlsTemplate {
    pub vaddr: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub align: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Elf64 {
    pub e_type: u16,
    pub e_entry: u64,
    pub e_phoff: u64,
    pub e_phentsize: u16,
    pub e_phnum: u16,
    pub phdrs: Vec<Phdr>,
    pub interp: Option<String>,
    pub tls: Option<TlsTemplate>,
    pub dynamic_va: Option<(u64, u64)>,
}

fn u16_at(d: &[u8], o: usize) -> Result<u16, Error> {
    let b = d.get(o..o.checked_add(2).ok_or(Error::Bounds)?).ok_or(Error::Bounds)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}
fn u32_at(d: &[u8], o: usize) -> Result<u32, Error> {
    let b = d.get(o..o.checked_add(4).ok_or(Error::Bounds)?).ok_or(Error::Bounds)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}
fn u64_at(d: &[u8], o: usize) -> Result<u64, Error> {
    let b = d.get(o..o.checked_add(8).ok_or(Error::Bounds)?).ok_or(Error::Bounds)?;
    Ok(u64::from_le_bytes(b.try_into().unwrap()))
}

fn is_allowed_interp(path: &str) -> bool {
    matches!(
        path,
        "/lib64/ld-linux-x86-64.so.2"
            | "/lib/ld-linux-x86-64.so.2"
            | "/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
            | "/usr/lib/ld-linux-x86-64.so.2"
            | "/lib/ld-musl-x86_64.so.1"
    )
}

pub(crate) fn hardware_random_bytes(out: &mut [u8]) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    {
        for chunk in out.chunks_mut(8) {
            let mut v = 0u64;
            let mut success = false;
            for _ in 0..64 {
                let word: u64;
                let ok: u8;
                // SAFETY: x86_64 RDRAND hardware instruction; CF=1 indicates valid entropy.
                unsafe {
                    core::arch::asm!(
                        "rdrand {word}",
                        "setc {ok}",
                        word = out(reg) word,
                        ok = out(reg_byte) ok,
                        options(nomem, nostack),
                    );
                }
                if ok != 0 {
                    v = word;
                    success = true;
                    break;
                }
            }
            if !success {
                return Err(Error::Bounds);
            }
            let b = v.to_le_bytes();
            chunk.copy_from_slice(&b[..chunk.len()]);
        }
        return Ok(());
    }
    #[cfg(all(not(target_arch = "x86_64"), target_os = "macos"))]
    {
        extern "C" {
            fn arc4random_buf(buf: *mut u8, nbytes: usize);
        }
        // SAFETY: macOS libSystem OS CSPRNG fills `out.len()` valid bytes.
        unsafe { arc4random_buf(out.as_mut_ptr(), out.len()) };
        return Ok(());
    }
    #[cfg(all(not(target_arch = "x86_64"), not(target_os = "macos")))]
    {
        let _ = out;
        Err(Error::Bounds)
    }
}

impl Elf64 {
    pub fn parse(file: &[u8]) -> Result<Self, Error> {
        if file.len() < 64 || file.get(0..4) != Some(b"\x7fELF") {
            return Err(Error::NotElf);
        }
        // EI_CLASS=2 (ELF64), EI_DATA=1 (little-endian), EI_VERSION=1
        if file[4] != 2 || file[5] != 1 || file[6] != 1 {
            return Err(Error::NotElf);
        }
        let e_type = u16_at(file, 16)?;
        let e_machine = u16_at(file, 18)?;
        if (e_type != ET_EXEC && e_type != ET_DYN) || e_machine != EM_X86_64 {
            return Err(Error::WrongArch);
        }
        let e_entry = u64_at(file, 24)?;
        let e_phoff = u64_at(file, 32)?;
        let e_phentsize = u16_at(file, 54)?;
        let e_phnum = u16_at(file, 56)?;
        if e_phentsize != 56 || e_phnum == 0 || e_phnum > 128 {
            return Err(Error::Bounds);
        }
        let ph_end = e_phoff.checked_add((e_phnum as u64) * 56).ok_or(Error::Bounds)?;
        if ph_end > file.len() as u64 {
            return Err(Error::Bounds);
        }

        let mut phdrs = Vec::with_capacity(e_phnum as usize);
        let mut interp = None;
        let mut tls = None;
        let mut dynamic_va = None;

        for i in 0..e_phnum as usize {
            let off = e_phoff as usize + i * 56;
            let p_type = u32_at(file, off)?;
            let p_flags = u32_at(file, off + 4)?;
            let p_offset = u64_at(file, off + 8)?;
            let p_vaddr = u64_at(file, off + 16)?;
            let p_filesz = u64_at(file, off + 32)?;
            let p_memsz = u64_at(file, off + 40)?;
            let p_align = u64_at(file, off + 48)?;

            if p_filesz > 0 {
                let end = p_offset.checked_add(p_filesz).ok_or(Error::Bounds)?;
                if end > file.len() as u64 {
                    return Err(Error::Bounds);
                }
            }
            match p_type {
                PT_LOAD => {
                    if p_filesz > p_memsz || p_memsz > MAX_ELF_IMAGE {
                        return Err(Error::Bounds);
                    }
                    if p_align != 0 && !p_align.is_power_of_two() {
                        return Err(Error::Bounds);
                    }
                    let vend = p_vaddr.checked_add(p_memsz).ok_or(Error::Bounds)?;
                    let _ = vend.checked_next_multiple_of(PAGE).ok_or(Error::Bounds)?;
                    if e_type == ET_EXEC && vend > crate::cell::USER_TOP + 1 {
                        return Err(Error::Bounds);
                    }
                    if p_flags & PF_W != 0 && p_flags & PF_X != 0 {
                        return Err(Error::WxViolation);
                    }
                }
                PT_INTERP => {
                    if p_filesz == 0 || p_filesz > 512 {
                        return Err(Error::Bounds);
                    }
                    let end = p_offset.checked_add(p_filesz).ok_or(Error::Bounds)?;
                    let slice = file
                        .get(p_offset as usize..end as usize)
                        .ok_or(Error::Bounds)?;
                    let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
                    let s = core::str::from_utf8(&slice[..nul]).map_err(|_| Error::Bounds)?;
                    if s.is_empty() || s.contains("..") || !is_allowed_interp(s) {
                        return Err(Error::Bounds);
                    }
                    interp = Some(String::from(s));
                }
                PT_TLS => {
                    if p_filesz > p_memsz || p_memsz > (1 << 20) {
                        return Err(Error::Bounds);
                    }
                    if p_align != 0 && !p_align.is_power_of_two() {
                        return Err(Error::Bounds);
                    }
                    let align = p_align.max(16);
                    if align > PAGE {
                        return Err(Error::Bounds);
                    }
                    let _ = p_vaddr.checked_add(p_filesz).ok_or(Error::Bounds)?;
                    let _ = p_memsz.checked_next_multiple_of(align).ok_or(Error::Bounds)?;
                    tls = Some(TlsTemplate {
                        vaddr: p_vaddr,
                        filesz: p_filesz,
                        memsz: p_memsz,
                        align,
                    });
                }
                PT_DYNAMIC => {
                    let _ = p_vaddr.checked_add(p_memsz).ok_or(Error::Bounds)?;
                    dynamic_va = Some((p_vaddr, p_memsz));
                }
                _ => {}
            }
            phdrs.push(Phdr {
                p_type,
                p_flags,
                p_offset,
                p_vaddr,
                p_filesz,
                p_memsz,
                p_align,
            });
        }

        if !phdrs.iter().any(|p| p.p_type == PT_LOAD) {
            return Err(Error::Bounds);
        }

        Ok(Self {
            e_type,
            e_entry,
            e_phoff,
            e_phentsize,
            e_phnum,
            phdrs,
            interp,
            tls,
            dynamic_va,
        })
    }

    pub fn load_bias(&self, default_pie_base: u64) -> u64 {
        if self.e_type == ET_DYN {
            let min_vaddr = self
                .phdrs
                .iter()
                .filter(|p| p.p_type == PT_LOAD)
                .map(|p| p.p_vaddr & !(PAGE - 1))
                .min()
                .unwrap_or(0);
            default_pie_base.saturating_sub(min_vaddr)
        } else {
            0
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedElf {
    pub entry_rip: u64,
    pub main_entry: u64,
    pub phdr_va: u64,
    pub phent: u64,
    pub phnum: u64,
    pub interp_base: u64,
    pub brk_start: u64,
    pub initial_rsp: u64,
    pub fs_base: u64,
}

/// Maps `elf`'s `PT_LOAD` segments into `cell` with W^X, returning `(highest_va_end, phdr_va)`.
fn map_segments(cell: &mut Cell, file: &[u8], elf: &Elf64, bias: u64) -> Result<(u64, u64), Error> {
    // Collect page ranges and merge permissions carefully while strictly forbidding W^X.
    #[derive(Clone, Copy)]
    struct PageReq {
        va: u64,
        write: bool,
        exec: bool,
    }
    let mut pages_map: Vec<PageReq> = Vec::new();
    let mut highest_va = 0u64;
    let mut phdr_va = 0u64;

    for p in &elf.phdrs {
        if p.p_type == PT_PHDR {
            phdr_va = bias.checked_add(p.p_vaddr).ok_or(Error::Bounds)?;
        }
        if p.p_type != PT_LOAD || p.p_memsz == 0 {
            continue;
        }
        let vstart = bias.checked_add(p.p_vaddr).ok_or(Error::Bounds)?;
        let vend = vstart.checked_add(p.p_memsz).ok_or(Error::Bounds)?;
        if vend > crate::cell::USER_TOP + 1 {
            return Err(Error::Bounds);
        }
        let f_end = p.p_offset.checked_add(p.p_filesz).ok_or(Error::Bounds)?;
        if p.p_offset <= elf.e_phoff && elf.e_phoff < f_end && phdr_va == 0 {
            phdr_va = vstart.checked_add(elf.e_phoff - p.p_offset).ok_or(Error::Bounds)?;
        }
        let p1 = vend.checked_next_multiple_of(PAGE).ok_or(Error::Bounds)?;
        highest_va = highest_va.max(p1);
        let p0 = vstart & !(PAGE - 1);
        let write = p.p_flags & PF_W != 0;
        let exec = p.p_flags & PF_X != 0;
        if (pages_map.len() as u64).saturating_add((p1 - p0) / PAGE) > MAX_ELF_IMAGE / PAGE {
            return Err(Error::TooBig);
        }
        let mut cur = p0;
        while cur < p1 {
            if let Some(existing) = pages_map.iter_mut().find(|r| r.va == cur) {
                existing.write |= write;
                existing.exec |= exec;
                if existing.write && existing.exec {
                    return Err(Error::WxViolation);
                }
            } else {
                pages_map.push(PageReq { va: cur, write, exec });
            }
            cur += PAGE;
        }
    }

    if highest_va == 0 {
        return Err(Error::Bounds);
    }

    // Group contiguous pages with identical access flags into single Cell::map calls.
    pages_map.sort_by_key(|r| r.va);
    let mut idx = 0;
    while idx < pages_map.len() {
        let start = pages_map[idx];
        let mut count = 1u64;
        while idx + (count as usize) < pages_map.len() {
            let next = pages_map[idx + (count as usize)];
            if next.va == start.va + count * PAGE
                && next.write == start.write
                && next.exec == start.exec
            {
                count += 1;
            } else {
                break;
            }
        }
        let access = Access {
            write: start.write,
            execute: start.exec,
            user: true,
        };
        cell.map(start.va, count, access)?;
        idx += count as usize;
    }

    // Write initialized file bytes into mapped pages (cell.write ignores read-only flags).
    for p in &elf.phdrs {
        if p.p_type == PT_LOAD && p.p_filesz > 0 {
            let va = bias.checked_add(p.p_vaddr).ok_or(Error::Bounds)?;
            let f_end = p.p_offset.checked_add(p.p_filesz).ok_or(Error::Bounds)?;
            let data = file.get(p.p_offset as usize..f_end as usize).ok_or(Error::Bounds)?;
            cell.write(va, data).ok_or(Error::Bounds)?;
        }
    }

    // Apply DT_RELA (R_X86_64_RELATIVE = 8) & DT_RELR if ET_DYN has dynamic relocs and bias != 0.
    if elf.e_type == ET_DYN && bias != 0 {
        if let Some((dyn_vaddr, dyn_memsz)) = elf.dynamic_va {
            let dyn_va = bias.checked_add(dyn_vaddr).ok_or(Error::Bounds)?;
            apply_relative_relocs(cell, dyn_va, dyn_memsz, bias)?;
        }
    }

    if phdr_va == 0 {
        // Fallback: place phdrs at base + e_phoff if within first PT_LOAD.
        if let Some(first) = elf.phdrs.iter().find(|p| p.p_type == PT_LOAD) {
            phdr_va = bias
                .checked_add(first.p_vaddr)
                .and_then(|v| v.checked_add(elf.e_phoff.saturating_sub(first.p_offset)))
                .ok_or(Error::Bounds)?;
        }
    }

    Ok((highest_va, phdr_va))
}

fn apply_relative_relocs(cell: &mut Cell, dyn_va: u64, dyn_sz: u64, bias: u64) -> Result<(), Error> {
    let mut rela_va = 0u64;
    let mut rela_sz = 0u64;
    let mut relr_va = 0u64;
    let mut relr_sz = 0u64;
    let entries = (dyn_sz / 16).min(512);
    for i in 0..entries {
        let entry_va = i.checked_mul(16).and_then(|o| dyn_va.checked_add(o)).ok_or(Error::Bounds)?;
        let val_va = entry_va.checked_add(8).ok_or(Error::Bounds)?;
        let tag = cell.read_u64(entry_va).ok_or(Error::Bounds)?;
        let val = cell.read_u64(val_va).ok_or(Error::Bounds)?;
        match tag {
            0 => break,
            7 => rela_va = val,  // DT_RELA
            8 => rela_sz = val,  // DT_RELASZ
            36 => relr_va = val, // DT_RELR
            35 => relr_sz = val, // DT_RELRSZ
            _ => {}
        }
    }
    if rela_va != 0 && rela_sz > 0 {
        let base_rela = if rela_va < bias { bias.checked_add(rela_va).ok_or(Error::Bounds)? } else { rela_va };
        let count = (rela_sz / 24).min(65_536);
        for i in 0..count {
            let off = i.checked_mul(24).and_then(|d| base_rela.checked_add(d)).ok_or(Error::Bounds)?;
            let r_offset = cell.read_u64(off).ok_or(Error::Bounds)?;
            let r_info = cell.read_u64(off.checked_add(8).ok_or(Error::Bounds)?).ok_or(Error::Bounds)?;
            let r_addend = cell.read_u64(off.checked_add(16).ok_or(Error::Bounds)?).ok_or(Error::Bounds)? as i64;
            if (r_info & 0xFFFF_FFFF) == 8 {
                let target = bias.checked_add(r_offset).ok_or(Error::Bounds)?;
                let val = (bias as i64).wrapping_add(r_addend) as u64;
                let _ = cell.write_u64(target, val);
            }
        }
    }
    if relr_va != 0 && relr_sz > 0 {
        let base_relr = if relr_va < bias { bias.checked_add(relr_va).ok_or(Error::Bounds)? } else { relr_va };
        let count = (relr_sz / 8).min(65_536);
        let mut where_va = 0u64;
        for i in 0..count {
            let ptr = i.checked_mul(8).and_then(|d| base_relr.checked_add(d)).ok_or(Error::Bounds)?;
            let entry = cell.read_u64(ptr).ok_or(Error::Bounds)?;
            if entry & 1 == 0 {
                where_va = bias.checked_add(entry).ok_or(Error::Bounds)?;
                if let Some(old) = cell.read_u64(where_va) {
                    let _ = cell.write_u64(where_va, bias.wrapping_add(old));
                }
                where_va = where_va.checked_add(8).ok_or(Error::Bounds)?;
            } else {
                let mut bits = entry >> 1;
                for j in 0..63u64 {
                    if bits & 1 != 0 {
                        let addr = where_va.checked_add(j * 8).ok_or(Error::Bounds)?;
                        if let Some(old) = cell.read_u64(addr) {
                            let _ = cell.write_u64(addr, bias.wrapping_add(old));
                        }
                    }
                    bits >>= 1;
                }
                where_va = where_va.checked_add(63 * 8).ok_or(Error::Bounds)?;
            }
        }
    }
    Ok(())
}

/// Allocates Variant-II x86_64 TLS (`tcbhead_t` at `%fs:0`) if `PT_TLS` is present,
/// or a minimal zeroed TCB for static binaries using `%fs:0x28` stack guard.
fn setup_tls(cell: &mut Cell, tls: Option<TlsTemplate>, bias: u64) -> Result<u64, Error> {
    let tls_bytes = match tls {
        Some(t) => {
            if t.align == 0 || !t.align.is_power_of_two() || t.align > PAGE {
                return Err(Error::Bounds);
            }
            t.memsz.checked_next_multiple_of(t.align).ok_or(Error::Bounds)?
        }
        None => 0,
    };
    let total_bytes = tls_bytes.checked_add(PAGE).ok_or(Error::Bounds)?;
    let total_pages = total_bytes.div_ceil(PAGE).max(1);
    let map_bytes = total_pages.checked_mul(PAGE).ok_or(Error::Bounds)?;
    let base = cell.find_free_va(LINUX_TLS_VA, map_bytes).ok_or(Error::TooBig)?;
    cell.map(base, total_pages, Access::USER_RW)?;
    let fs_base = base.checked_add(tls_bytes).ok_or(Error::Bounds)?;
    if let Some(t) = tls {
        if t.filesz > 0 {
            let mut init = vec![0u8; t.filesz as usize];
            let src = bias.checked_add(t.vaddr).ok_or(Error::Bounds)?;
            cell.read(src, &mut init).ok_or(Error::Bounds)?;
            let dst = fs_base - tls_bytes;
            cell.write(dst, &init).ok_or(Error::Bounds)?;
        }
    }
    let mut canary = [0u8; 8];
    hardware_random_bytes(&mut canary)?;
    let canary_u64 = u64::from_le_bytes(canary);
    // x86_64 TCB: fs:[0] = self, fs:[0x10] = self, fs:[0x28] = stack canary
    cell.write_u64(fs_base, fs_base).ok_or(Error::Bounds)?;
    cell.write_u64(fs_base + 0x10, fs_base).ok_or(Error::Bounds)?;
    cell.write_u64(fs_base + 0x28, canary_u64).ok_or(Error::Bounds)?;
    Ok(fs_base)
}

/// Loads an ELF64 executable (and optional `PT_INTERP` dynamic loader bytes) into `cell`,
/// builds the Linux stack (`argc`, `argv`, `envp`, `auxv`), and configures TLS `%fs`.
pub fn load_elf_into_cell(
    cell: &mut Cell,
    file: &[u8],
    interp_file: Option<&[u8]>,
    argv: &[&str],
    envp: &[&str],
) -> Result<LoadedElf, Error> {
    let main_elf = Elf64::parse(file)?;
    let interp_elf = if main_elf.interp.is_some() {
        let Some(ibytes) = interp_file else {
            return Err(Error::MissingInterpreter);
        };
        Some((ibytes, Elf64::parse(ibytes)?))
    } else {
        None
    };

    let main_bias = main_elf.load_bias(PIE_BASE);
    let (highest_va, phdr_va) = map_segments(cell, file, &main_elf, main_bias)?;
    let main_entry = main_bias.checked_add(main_elf.e_entry).ok_or(Error::Bounds)?;

    let (entry_rip, interp_base) = if let Some((ibytes, ielf)) = interp_elf {
        let ibias = ielf.load_bias(INTERP_BASE);
        let _ = map_segments(cell, ibytes, &ielf, ibias)?;
        let entry = ibias.checked_add(ielf.e_entry).ok_or(Error::Bounds)?;
        (entry, ibias)
    } else {
        (main_entry, 0)
    };

    let fs_base = setup_tls(cell, main_elf.tls, main_bias)?;

    // Map user stack.
    let stack_base = LINUX_STACK_TOP - LINUX_STACK_BYTES;
    cell.map(stack_base, LINUX_STACK_BYTES / PAGE, Access::USER_RW)?;

    let initial_rsp = build_initial_stack(
        cell,
        LINUX_STACK_TOP,
        argv,
        envp,
        phdr_va,
        main_elf.e_phentsize as u64,
        main_elf.e_phnum as u64,
        interp_base,
        main_entry,
    )?;

    Ok(LoadedElf {
        entry_rip,
        main_entry,
        phdr_va,
        phent: main_elf.e_phentsize as u64,
        phnum: main_elf.e_phnum as u64,
        interp_base,
        brk_start: highest_va.next_multiple_of(PAGE),
        initial_rsp,
        fs_base,
    })
}

/// Writes `argv`, `envp`, `auxv`, platform string, and 16 random bytes onto the Linux
/// user stack and returns the 16-byte-aligned initial `RSP` pointing at `argc`.
#[allow(clippy::too_many_arguments)]
pub fn build_initial_stack(
    cell: &mut Cell,
    stack_top: u64,
    argv: &[&str],
    envp: &[&str],
    phdr_va: u64,
    phent: u64,
    phnum: u64,
    interp_base: u64,
    main_entry: u64,
) -> Result<u64, Error> {
    let mut sp = stack_top;

    // Push strings & auxiliary data from top downward.
    let mut push_bytes = |b: &[u8]| -> Result<u64, Error> {
        sp = sp.checked_sub(b.len() as u64).ok_or(Error::Bounds)?;
        cell.write_user(sp, b).ok_or(Error::Bounds)?;
        Ok(sp)
    };

    let mut rnd16 = [0u8; 16];
    hardware_random_bytes(&mut rnd16)?;
    let random_va = push_bytes(&rnd16)?;
    let platform_va = push_bytes(b"x86_64\0")?;

    let mut env_vas = Vec::with_capacity(envp.len());
    for s in envp {
        let mut z = s.as_bytes().to_vec();
        z.push(0);
        env_vas.push(push_bytes(&z)?);
    }
    let mut arg_vas = Vec::with_capacity(argv.len());
    for s in argv {
        let mut z = s.as_bytes().to_vec();
        z.push(0);
        arg_vas.push(push_bytes(&z)?);
    }
    let execfn_va = arg_vas.first().copied().unwrap_or(platform_va);

    let auxv: [(u64, u64); 17] = [
        (AT_PHDR, phdr_va),
        (AT_PHENT, phent),
        (AT_PHNUM, phnum),
        (AT_PAGESZ, PAGE),
        (AT_BASE, interp_base),
        (AT_FLAGS, 0),
        (AT_ENTRY, main_entry),
        (AT_UID, 1000),
        (AT_EUID, 1000),
        (AT_GID, 1000),
        (AT_EGID, 1000),
        (AT_PLATFORM, platform_va),
        (AT_HWCAP, 0x178b_fbff),
        (AT_CLKTCK, 100),
        (AT_SECURE, 0),
        (AT_RANDOM, random_va),
        (AT_EXECFN, execfn_va),
    ];

    // Total qwords: argc(1) + argv(N+1) + envp(M+1) + auxv((17+1)*2)
    let qwords = 1 + (arg_vas.len() + 1) + (env_vas.len() + 1) + (auxv.len() + 1) * 2;
    sp = (sp & !0xF).saturating_sub((qwords as u64) * 8) & !0xF;
    let initial_rsp = sp;

    let mut cursor = sp;
    let mut write_q = |v: u64| -> Result<(), Error> {
        cell.write_user(cursor, &v.to_le_bytes()).ok_or(Error::Bounds)?;
        cursor += 8;
        Ok(())
    };

    write_q(arg_vas.len() as u64)?;
    for a in arg_vas {
        write_q(a)?;
    }
    write_q(0)?;
    for e in env_vas {
        write_q(e)?;
    }
    write_q(0)?;
    for (k, v) in auxv {
        write_q(k)?;
        write_q(v)?;
    }
    write_q(AT_NULL)?;
    write_q(0)?;

    Ok(initial_rsp)
}

/// Builds a valid static x86_64 ELF64 binary in memory (used by host tests & verification).
pub fn build_test_elf64(entry_vaddr: u64, code: &[u8], interp: Option<&str>) -> Vec<u8> {
    let hdr_bytes = 64u64;
    let phnum: u16 = if interp.is_some() { 3 } else { 2 };
    let phoff = hdr_bytes;
    let phentsize = 56u16;
    let base_vaddr = entry_vaddr & !(PAGE - 1);
    let interp_bytes = interp.map(|s| {
        let mut b = s.as_bytes().to_vec();
        b.push(0);
        b
    });
    let interp_off = phoff + (phnum as u64) * 56;
    let interp_len = interp_bytes.as_ref().map_or(0, |b| b.len() as u64);
    let code_off = (interp_off + interp_len).next_multiple_of(16);
    let code_vaddr = base_vaddr + code_off;
    let total_size = (code_off + code.len() as u64) as usize;

    let mut out = vec![0u8; total_size];
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2; // ELF64
    out[5] = 1; // little-endian
    out[6] = 1; // EV_CURRENT
    out[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    out[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[24..32].copy_from_slice(&code_vaddr.to_le_bytes());
    out[32..40].copy_from_slice(&phoff.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[54..56].copy_from_slice(&phentsize.to_le_bytes());
    out[56..58].copy_from_slice(&phnum.to_le_bytes());

    let write_phdr = |buf: &mut [u8], idx: usize, ty: u32, flags: u32, off: u64, va: u64, fsz: u64, msz: u64| {
        let at = phoff as usize + idx * 56;
        buf[at..at + 4].copy_from_slice(&ty.to_le_bytes());
        buf[at + 4..at + 8].copy_from_slice(&flags.to_le_bytes());
        buf[at + 8..at + 16].copy_from_slice(&off.to_le_bytes());
        buf[at + 16..at + 24].copy_from_slice(&va.to_le_bytes());
        buf[at + 24..at + 32].copy_from_slice(&va.to_le_bytes());
        buf[at + 32..at + 40].copy_from_slice(&fsz.to_le_bytes());
        buf[at + 40..at + 48].copy_from_slice(&msz.to_le_bytes());
        buf[at + 48..at + 56].copy_from_slice(&PAGE.to_le_bytes());
    };

    // PT_LOAD (RX) for headers + code
    write_phdr(&mut out, 0, PT_LOAD, PF_R | PF_X, 0, base_vaddr, total_size as u64, total_size as u64);
    // PT_LOAD (RW) data page right after
    write_phdr(&mut out, 1, PT_LOAD, PF_R | PF_W, 0, base_vaddr + PAGE, 0, PAGE);
    if let Some(ref ib) = interp_bytes {
        write_phdr(&mut out, 2, PT_INTERP, PF_R, interp_off, base_vaddr + interp_off, ib.len() as u64, ib.len() as u64);
        out[interp_off as usize..(interp_off + interp_len) as usize].copy_from_slice(ib);
    }
    out[code_off as usize..].copy_from_slice(code);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use drag_vmm::memory::Ram;

    #[test]
    fn elf64_loads_with_auxv_tls_and_wx_enforced() {
        let elf = build_test_elf64(0x40_0000, &[0xC3], None);
        let parsed = Elf64::parse(&elf).unwrap();
        assert_eq!(parsed.e_type, ET_EXEC);
        assert!(parsed.interp.is_none());

        let ram = Ram::new(8 << 20).unwrap();
        let mut cell = Cell::new(ram).unwrap();
        let loaded = load_elf_into_cell(
            &mut cell,
            &elf,
            None,
            &["/usr/bin/rg", "--version"],
            &["HOME=/home", "WAYLAND_DISPLAY=wayland-0"],
        )
        .unwrap();

        assert_eq!(loaded.initial_rsp % 16, 0);
        assert_eq!(cell.read_u64(loaded.initial_rsp), Some(2));
        // Verify %fs TCB self-pointer and stack guard.
        assert_eq!(cell.read_u64(loaded.fs_base), Some(loaded.fs_base));
        assert_ne!(cell.read_u64(loaded.fs_base + 0x28), Some(0));
        // Verify W^X across every cell mapping.
        for m in cell.maps() {
            assert!(!(m.access.write && m.access.execute), "W^X violated at {:#x}", m.va);
        }
    }

    #[test]
    fn elf64_loads_pt_interp_ld_linux_and_rejects_wx_or_hostile_bounds() {
        let main_elf = build_test_elf64(0x40_0000, &[0x90, 0xC3], Some("/lib64/ld-linux-x86-64.so.2"));
        let mut interp_elf = build_test_elf64(0, &[0xC3], None);
        // Mark interp as ET_DYN PIE.
        interp_elf[16..18].copy_from_slice(&ET_DYN.to_le_bytes());

        let ram = Ram::new(8 << 20).unwrap();
        let mut cell = Cell::new(ram).unwrap();
        assert_eq!(
            load_elf_into_cell(&mut cell, &main_elf, None, &["app"], &[]).unwrap_err(),
            Error::MissingInterpreter
        );
        let loaded = load_elf_into_cell(&mut cell, &main_elf, Some(&interp_elf), &["app"], &[]).unwrap();
        assert_eq!(loaded.interp_base, INTERP_BASE);
        assert!(loaded.entry_rip >= INTERP_BASE);
        assert!(loaded.main_entry < INTERP_BASE);

        // Hostile W^X segment is refused.
        let mut bad = build_test_elf64(0x40_0000, &[0xC3], None);
        bad[64 + 4..64 + 8].copy_from_slice(&(PF_R | PF_W | PF_X).to_le_bytes());
        assert_eq!(Elf64::parse(&bad).unwrap_err(), Error::WxViolation);

        // Truncated header is refused.
        assert_eq!(Elf64::parse(&[0x7f, b'E', b'L', b'F']).unwrap_err(), Error::NotElf);

        // Overflowing p_memsz / p_vaddr + p_memsz and overflowing PT_TLS p_align are refused cleanly.
        let mut ovf = build_test_elf64(0x40_0000, &[0xC3], None);
        ovf[64 + 16..64 + 24].copy_from_slice(&(u64::MAX - 32).to_le_bytes()); // p_vaddr
        ovf[64 + 40..64 + 48].copy_from_slice(&4096u64.to_le_bytes()); // p_memsz
        assert_eq!(Elf64::parse(&ovf).unwrap_err(), Error::Bounds);

        let mut bad_align = build_test_elf64(0x40_0000, &[0xC3], None);
        bad_align[64..68].copy_from_slice(&PT_TLS.to_le_bytes());
        bad_align[64 + 48..64 + 56].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(Elf64::parse(&bad_align).unwrap_err(), Error::Bounds);

        // Non-allowlisted / escaping PT_INTERP is refused.
        let evil = build_test_elf64(0x40_0000, &[0xC3], Some("/tmp/evil-ld.so"));
        assert_eq!(Elf64::parse(&evil).unwrap_err(), Error::Bounds);
    }
}
