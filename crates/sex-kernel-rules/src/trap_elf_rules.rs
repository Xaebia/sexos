// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free rules for ELF64 loading/relocation/W^X validation,
//! protection-view table synchronization and PCID tracking, and x86_64
//! exception/page-fault/GPF error decoding & interrupt bookkeeping.
//!
//! Nothing here touches Ring-0 hardware, inline assembly, or kernel locks.

use crate::views_rules::{self as vr, Tables, FRAME, PRESENT, USER};
use core::fmt;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

// ── ELF64 Validation, Segment Planning & Relocation Rules ───────────────────

pub mod elf {
    /// Minimal ELF64 Header structure.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct ElfHeader {
        pub magic: [u8; 4],
        pub class: u8,
        pub data: u8,
        pub version: u8,
        pub osabi: u8,
        pub abiversion: u8,
        pub pad: [u8; 7],
        pub elf_type: u16,
        pub machine: u16,
        pub version2: u32,
        pub entry: u64,
        pub phoff: u64,
        pub shoff: u64,
        pub flags: u32,
        pub ehsize: u16,
        pub phentsize: u16,
        pub phnum: u16,
        pub shentsize: u16,
        pub shnum: u16,
        pub shstrndx: u16,
    }

    /// Minimal ELF64 Program Header structure.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct ProgramHeader {
        pub p_type: u32,
        pub p_flags: u32,
        pub p_offset: u64,
        pub p_vaddr: u64,
        pub p_paddr: u64,
        pub p_filesz: u64,
        pub p_memsz: u64,
        pub p_align: u64,
    }

    pub const PT_LOAD: u32 = 1;
    pub const PT_DYNAMIC: u32 = 2;
    pub const PF_X: u32 = 1;
    pub const PF_W: u32 = 2;
    pub const PF_R: u32 = 4;

    /// ELF64 Dynamic Entry structure.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct DynamicEntry {
        pub d_tag: u64,
        pub d_val: u64,
    }

    // Dynamic tags relevant to relocation
    pub const DT_NULL: u64 = 0;
    pub const DT_RELA: u64 = 7;
    pub const DT_RELASZ: u64 = 8;
    pub const DT_RELAENT: u64 = 9;
    pub const DT_RELACOUNT: u64 = 0x6ffffff9;

    /// ELF64 RELA relocation entry.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct RelaEntry {
        pub r_offset: u64, // Location to apply relocation (virtual address)
        pub r_info: u64,   // Type and symbol index
        pub r_addend: i64, // Constant addend
    }

    pub const R_X86_64_RELATIVE: u64 = 8;

    // Standard x86_64 page-table flag bits (hardware-independent bit positions).
    pub const PTE_PRESENT: u64 = 1 << 0;
    pub const PTE_WRITABLE: u64 = 1 << 1;
    pub const PTE_USER_ACCESSIBLE: u64 = 1 << 2;
    pub const PTE_NO_EXECUTE: u64 = 1 << 63;

    /// Stage-1 mapping flags for kernel copy path: PRESENT | WRITABLE | USER_ACCESSIBLE.
    pub const STAGE1_MAP_FLAGS: u64 = PTE_PRESENT | PTE_WRITABLE | PTE_USER_ACCESSIBLE;

    /// Get the type from a rela info field (lower 32 bits on x86_64).
    #[inline]
    pub const fn rela_type(info: u64) -> u64 {
        info & 0xffff_ffff
    }

    /// Parse and validate the ELF64 header magic and length.
    pub fn parse_header(elf_data: &[u8]) -> Result<ElfHeader, &'static str> {
        if elf_data.len() < core::mem::size_of::<ElfHeader>() {
            return Err("ELF: truncated header");
        }
        let header = unsafe { core::ptr::read_unaligned(elf_data.as_ptr() as *const ElfHeader) };
        if header.magic != [0x7f, b'E', b'L', b'F'] {
            return Err("ELF: Invalid magic number");
        }
        Ok(header)
    }

    /// Read the `index`-th program header if it lies within `elf_data`.
    pub fn read_phdr(elf_data: &[u8], header: &ElfHeader, index: usize) -> Option<ProgramHeader> {
        let ph_size = header.phentsize as usize;
        if ph_size < core::mem::size_of::<ProgramHeader>() {
            return None;
        }
        let offset = (header.phoff as usize).checked_add(index.checked_mul(ph_size)?)?;
        let end = offset.checked_add(core::mem::size_of::<ProgramHeader>())?;
        if end > elf_data.len() {
            return None;
        }
        Some(unsafe {
            core::ptr::read_unaligned(elf_data.as_ptr().add(offset) as *const ProgramHeader)
        })
    }

    /// Lowest `p_vaddr` among non-empty `PT_LOAD` segments.
    pub fn load_bias(elf_data: &[u8], header: &ElfHeader) -> Result<u64, &'static str> {
        let mut min_vaddr = u64::MAX;
        for i in 0..header.phnum as usize {
            let Some(ph) = read_phdr(elf_data, header, i) else {
                continue;
            };
            if ph.p_type == PT_LOAD && ph.p_memsz > 0 && ph.p_vaddr < min_vaddr {
                min_vaddr = ph.p_vaddr;
            }
        }
        if min_vaddr == u64::MAX {
            return Err("ELF: no PT_LOAD segments");
        }
        Ok(min_vaddr)
    }

    /// Compute final user-visible PTE flag bits from ELF segment `p_flags`.
    #[inline]
    pub const fn final_segment_pte_flags(p_flags: u32) -> u64 {
        let mut flags = PTE_PRESENT | PTE_USER_ACCESSIBLE;
        if (p_flags & PF_W) != 0 {
            flags |= PTE_WRITABLE;
        }
        if (p_flags & PF_X) == 0 {
            flags |= PTE_NO_EXECUTE;
        }
        flags
    }

    /// Validated layout plan for a single `PT_LOAD` segment.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct LoadSegmentPlan {
        pub index: usize,
        pub p_vaddr: u64,
        pub segment_vaddr: u64,
        pub p_offset: u64,
        pub p_filesz: u64,
        pub p_memsz: u64,
        pub p_flags: u32,
        pub page_count: u64,
        pub final_pte_flags: u64,
    }

    impl LoadSegmentPlan {
        pub const fn from_phdr(
            index: usize,
            ph: &ProgramHeader,
            load_base: u64,
            min_vaddr: u64,
        ) -> Self {
            let relocated = ph.p_vaddr.saturating_sub(min_vaddr);
            let segment_vaddr = load_base.wrapping_add(relocated);
            Self {
                index,
                p_vaddr: ph.p_vaddr,
                segment_vaddr,
                p_offset: ph.p_offset,
                p_filesz: ph.p_filesz,
                p_memsz: ph.p_memsz,
                p_flags: ph.p_flags,
                page_count: ph.p_memsz.saturating_add(4095) / 4096,
                final_pte_flags: final_segment_pte_flags(ph.p_flags),
            }
        }

        #[inline]
        pub const fn r_flag(&self) -> &'static str {
            if (self.p_flags & PF_R) != 0 { "+" } else { "-" }
        }

        #[inline]
        pub const fn w_flag(&self) -> &'static str {
            if (self.p_flags & PF_W) != 0 { "+" } else { "-" }
        }

        #[inline]
        pub const fn x_flag(&self) -> &'static str {
            if (self.p_flags & PF_X) != 0 { "+" } else { "-" }
        }

        #[inline]
        pub const fn zero_len(&self) -> usize {
            self.p_memsz.saturating_sub(self.p_filesz) as usize
        }

        #[inline]
        pub const fn contains_addr(&self, addr: u64) -> bool {
            self.segment_vaddr <= addr && addr < self.segment_vaddr.saturating_add(self.p_memsz)
        }

        #[inline]
        pub const fn last_byte_vaddr(&self) -> u64 {
            self.segment_vaddr.saturating_add(self.p_memsz.saturating_sub(1))
        }

        #[inline]
        pub fn src_slice<'a>(&self, elf_data: &'a [u8]) -> &'a [u8] {
            let start = self.p_offset as usize;
            &elf_data[start..start + self.p_filesz as usize]
        }
    }

    impl core::fmt::Display for LoadSegmentPlan {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write!(
                f,
                "ELF: PT_LOAD idx={} vstart={:#x} vend={:#x} filesz={:#x} memsz={:#x} flags=R{}W{}X{} pages={}",
                self.index,
                self.segment_vaddr,
                self.segment_vaddr.saturating_add(self.p_memsz),
                self.p_filesz,
                self.p_memsz,
                self.r_flag(),
                self.w_flag(),
                self.x_flag(),
                self.page_count
            )
        }
    }

    /// Invoke `f` for each `PT_LOAD` segment in `header`.
    pub fn for_each_load_segment<E>(
        elf_data: &[u8],
        header: &ElfHeader,
        load_base: u64,
        min_vaddr: u64,
        mut f: impl FnMut(LoadSegmentPlan) -> Result<(), E>,
    ) -> Result<(), E> {
        for i in 0..header.phnum as usize {
            if let Some(ph) = read_phdr(elf_data, header, i) {
                if ph.p_type == PT_LOAD {
                    f(LoadSegmentPlan::from_phdr(i, &ph, load_base, min_vaddr))?;
                }
            }
        }
        Ok(())
    }

    /// Resolved `DT_RELA` table location from `PT_DYNAMIC`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DynamicRelaPlan {
        /// No `PT_DYNAMIC` segment or no relative relocations present.
        None,
        /// Relocations declared, but RELA table does not map into any `PT_LOAD` segment.
        NotInLoadSegment,
        /// Valid RELA table range inside `elf_data`.
        Table {
            file_off: usize,
            count: u64,
            ent_size: u64,
        },
    }

    /// Locate the `DT_RELA` table in `elf_data` via `PT_DYNAMIC` and `PT_LOAD`.
    pub fn plan_dynamic_relocations(elf_data: &[u8], header: &ElfHeader) -> DynamicRelaPlan {
        let ph_count = header.phnum as usize;
        for i in 0..ph_count {
            let Some(ph) = read_phdr(elf_data, header, i) else {
                continue;
            };
            if ph.p_type != PT_DYNAMIC {
                continue;
            }
            let mut rel_offset: u64 = 0;
            let mut rel_size: u64 = 0;
            let mut rel_ent: u64 = 24; // default RELA entry size
            let mut rel_count: u64 = 0;

            let dyn_file_off = ph.p_offset as usize;
            let num_dyn = ph.p_memsz / 16;
            for j in 0..num_dyn {
                let off = dyn_file_off.saturating_add((j * 16) as usize);
                if off.saturating_add(core::mem::size_of::<DynamicEntry>()) > elf_data.len() {
                    break;
                }
                let entry = unsafe {
                    core::ptr::read_unaligned(elf_data.as_ptr().add(off) as *const DynamicEntry)
                };
                match entry.d_tag {
                    DT_RELA => rel_offset = entry.d_val,
                    DT_RELASZ => rel_size = entry.d_val,
                    DT_RELAENT => rel_ent = entry.d_val,
                    DT_RELACOUNT => rel_count = entry.d_val,
                    DT_NULL => break,
                    _ => {}
                }
            }

            if rel_count == 0 || rel_size == 0 || rel_ent == 0 {
                return DynamicRelaPlan::None;
            }

            let mut rela_file_off: u64 = 0;
            for k in 0..ph_count {
                let Some(ph2) = read_phdr(elf_data, header, k) else {
                    continue;
                };
                if ph2.p_type == PT_LOAD {
                    let lo = ph2.p_vaddr;
                    let hi = ph2.p_vaddr.saturating_add(ph2.p_filesz);
                    if rel_offset >= lo && rel_offset < hi {
                        rela_file_off = ph2.p_offset.saturating_add(rel_offset - lo);
                        break;
                    }
                }
            }

            let table_bytes = (rel_count as usize).saturating_mul(rel_ent as usize);
            if rela_file_off > 0 && (rela_file_off as usize).saturating_add(table_bytes) <= elf_data.len()
            {
                return DynamicRelaPlan::Table {
                    file_off: rela_file_off as usize,
                    count: rel_count,
                    ent_size: rel_ent,
                };
            }
            return DynamicRelaPlan::NotInLoadSegment;
        }
        DynamicRelaPlan::None
    }

    /// Yield `(target_vaddr, write_val)` for each `R_X86_64_RELATIVE` entry; returns count applied.
    pub fn for_each_relative_reloc(
        elf_data: &[u8],
        file_off: usize,
        count: u64,
        ent_size: u64,
        load_base: u64,
        min_vaddr: u64,
        mut apply: impl FnMut(u64, u64),
    ) -> u64 {
        let mut applied: u64 = 0;
        for k in 0..count {
            let off = file_off + (k * ent_size) as usize;
            let rela = unsafe {
                core::ptr::read_unaligned(elf_data.as_ptr().add(off) as *const RelaEntry)
            };
            if rela_type(rela.r_info) == R_X86_64_RELATIVE {
                let target_vaddr = load_base.wrapping_add(rela.r_offset.saturating_sub(min_vaddr));
                let write_val = load_base.wrapping_add(rela.r_addend as u64);
                apply(target_vaddr, write_val);
                applied += 1;
            }
        }
        applied
    }

    /// Enforce W^X on executable `PT_LOAD` segments and invoke `inspect(seg_idx, vaddr, memsz)`.
    pub fn check_exec_segments(
        elf_data: &[u8],
        header: &ElfHeader,
        load_base: u64,
        min_vaddr: u64,
        mut inspect: impl FnMut(usize, u64, usize) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        for i in 0..header.phnum as usize {
            let Some(ph) = read_phdr(elf_data, header, i) else {
                continue;
            };
            if ph.p_type != PT_LOAD || ph.p_flags & PF_X == 0 {
                continue;
            }
            if ph.p_flags & PF_W != 0 {
                return Err("ELF: writable and executable segment");
            }
            let at = load_base.wrapping_add(ph.p_vaddr.saturating_sub(min_vaddr));
            inspect(i, at, ph.p_memsz as usize)?;
        }
        Ok(())
    }

    /// Compute the relocated entry point virtual address.
    #[inline]
    pub const fn relocated_entry(header: &ElfHeader, load_base: u64, min_vaddr: u64) -> u64 {
        load_base.wrapping_add(header.entry.saturating_sub(min_vaddr))
    }
}

// ── Protection-View Table Sync & PCID State Machine ─────────────────────────

pub mod views {
    use super::*;

    /// `(canonical_table, private_table, level, covered_base_va)`.
    pub type CopyEntry = (u64, u64, u32, u64);

    pub const WRITABLE: u64 = 1 << 1;

    /// Align `va` down to its 2 MiB protection-view span boundary.
    #[inline]
    pub const fn align_span(va: u64) -> u64 {
        va & !(vr::SPAN - 1)
    }

    /// Populate empty kernel-half PML4 entries (256..512) so every view shares them.
    pub fn init_kernel_half<T: Tables>(
        t: &mut T,
        root: u64,
        mut alloc_zeroed: impl FnMut(&mut T) -> Option<u64>,
    ) -> Result<(), &'static str> {
        for i in 256..512 {
            if t.read(root, i) & PRESENT != 0 {
                continue;
            }
            let frame = alloc_zeroed(t).ok_or("VIEWS_KERNEL_TABLE")?;
            t.write(root, i, frame | PRESENT | WRITABLE);
        }
        Ok(())
    }

    /// Create private root copies for views `1..count`, calling `on_view(view_idx, copy_frame)`.
    pub fn init_view_roots<T: Tables>(
        t: &mut T,
        root: u64,
        count: usize,
        mut on_view: impl FnMut(usize, u64),
    ) -> Result<(), &'static str> {
        for v in 1..count {
            let copy = t.copy(root).ok_or("VIEWS_ROOT_COPY")?;
            on_view(v, copy);
        }
        Ok(())
    }

    /// Clear `USER` on `va`'s page-directory entry in the canonical tables.
    /// Returns `Some((pd_table, pd_index))` if the span was open and closed now.
    pub fn close_canonical_span<T: Tables>(t: &mut T, root: u64, va: u64) -> Option<(u64, usize)> {
        let mut table = root;
        for level in [3, 2] {
            table = t.read(table, vr::index(va, level)) & FRAME;
        }
        let i = vr::index(va, 1);
        let before = t.read(table, i);
        if before & USER == 0 {
            return None;
        }
        t.write(table, i, before & !USER);
        Some((table, i))
    }

    /// Clear `USER` at `index` in every private copy of `canonical_table`.
    pub fn clear_user_in_copies<T: Tables>(
        t: &mut T,
        canonical_table: u64,
        index: usize,
        copies: &[CopyEntry],
    ) {
        for &(_, private, _, _) in copies.iter().filter(|copy| copy.0 == canonical_table) {
            let e = t.read(private, index);
            t.write(private, index, e & !USER);
        }
    }

    /// Propagate a single canonical entry change at `(canonical_table, index)` to private copies.
    pub fn mirror_entry<T: Tables>(
        t: &mut T,
        canonical_table: u64,
        index: usize,
        copies: &[CopyEntry],
    ) {
        let c = t.read(canonical_table, index);
        for &(_, private, _, _) in copies.iter().filter(|copy| copy.0 == canonical_table) {
            let p = t.read(private, index);
            t.write(private, index, vr::merged(c, p));
        }
    }

    /// Propagate newly mapped canonical range `[va, va + bytes)` into a view's private copies.
    pub fn sync_mapped_range<T: Tables>(t: &mut T, va: u64, bytes: u64, copies: &[CopyEntry]) {
        let end = va.saturating_add(bytes);
        for &(canonical, private, level, base) in copies {
            for i in vr::reaching(level, base, va, end) {
                let p = t.read(private, i);
                t.write(private, i, vr::merged(t.read(canonical, i), p));
            }
        }
    }

    /// Resynchronize all 512 entries of each private copy from its canonical counterpart.
    pub fn resync_copies<T: Tables>(t: &mut T, copies: &[CopyEntry]) {
        for &(canonical, private, _, _) in copies {
            for i in 0..512 {
                let p = t.read(private, i);
                t.write(private, i, vr::merged(t.read(canonical, i), p));
            }
        }
    }

    /// Private table copies and opened 2 MiB spans tracked for one protection view.
    pub struct ViewSlot {
        pub copies: alloc::vec::Vec<CopyEntry>,
        pub spans: alloc::vec::Vec<u64>,
    }

    impl ViewSlot {
        pub const fn new() -> Self {
            Self {
                copies: alloc::vec::Vec::new(),
                spans: alloc::vec::Vec::new(),
            }
        }
    }

    /// Pure hardware-free registry of protection views (`COUNT` views, index 0 canonical).
    pub struct ViewRegistry<const COUNT: usize> {
        views: [ViewSlot; COUNT],
    }

    impl<const COUNT: usize> ViewRegistry<COUNT> {
        pub const fn new() -> Self {
            Self {
                views: [const { ViewSlot::new() }; COUNT],
            }
        }

        pub fn init<T: Tables>(
            &mut self,
            t: &mut T,
            root: u64,
            alloc_zeroed: impl FnMut(&mut T) -> Option<u64>,
            mut on_view_root: impl FnMut(usize, u64),
        ) -> Result<(), &'static str> {
            init_kernel_half(t, root, alloc_zeroed)?;
            init_view_roots(t, root, COUNT, |v, copy| {
                self.views[v].copies.push((root, copy, 3, 0));
                on_view_root(v, copy);
            })
        }

        pub fn open<T: Tables>(
            &mut self,
            t: &mut T,
            canonical_root: u64,
            view: usize,
            view_root: u64,
            va: u64,
        ) -> Result<bool, ()> {
            let span = align_span(va);
            let entry = &mut self.views[view];
            let mut made = alloc::vec::Vec::new();
            let closed = vr::open(t, canonical_root, view_root, span, &mut |level, c, p| {
                made.push((c, p, level, span));
            })?;
            entry.copies.extend(made);
            if let Err(i) = entry.spans.binary_search(&span) {
                entry.spans.insert(i, span);
            }
            Ok(closed)
        }

        /// Close `va`'s span in canonical tables and every view except `owner`.
        /// Returns `true` if the span was open and callers must flush TLBs everywhere.
        pub fn close<T: Tables>(&self, t: &mut T, canonical_root: u64, owner: usize, va: u64) -> bool {
            let Some((table, index)) = close_canonical_span(t, canonical_root, va) else {
                return false;
            };
            for (v, view) in self.views.iter().enumerate() {
                if v != owner {
                    clear_user_in_copies(t, table, index, &view.copies);
                }
            }
            true
        }

        pub fn mirror<T: Tables>(&self, t: &mut T, table: u64, index: usize) {
            for view in &self.views {
                mirror_entry(t, table, index, &view.copies);
            }
        }

        pub fn mapped<T: Tables>(&self, t: &mut T, va: u64, bytes: u64) {
            for view in &self.views {
                sync_mapped_range(t, va, bytes, &view.copies);
            }
        }

        pub fn resync<T: Tables>(&self, t: &mut T) {
            for view in &self.views {
                resync_copies(t, &view.copies);
            }
        }
    }

    /// Hardware action plan returned by `ViewPcidState::plan_enter`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct EnterPlan {
        pub view: usize,
        pub core: usize,
        pub cr3_val: u64,
        pub enable_pcid_cr4: bool,
        pub first_entry: bool,
        pub switches: u64,
        pub flushed: u64,
        pub log_switch: bool,
        pub pcid: bool,
    }

    impl fmt::Display for EnterPlan {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "[views.switch] switches={} flushed={} view={} core={} pcid={}",
                self.switches, self.flushed, self.view, self.core, self.pcid as u8
            )
        }
    }

    /// Pure boot diagnostic banner for `[boot.views]`.
    #[derive(Debug, Clone, Copy)]
    pub struct ViewsBootLog {
        pub count: usize,
        pub pcid: bool,
        pub invpcid: bool,
        pub root: u64,
    }

    impl fmt::Display for ViewsBootLog {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "[boot.views] views={} pcid={} invpcid={} root={:#x}",
                self.count, self.pcid as u8, self.invpcid as u8, self.root
            )
        }
    }

    /// Decode CPUID leaf 1 ECX[17] (PCID) and leaf 7 subleaf 0 EBX[10] (INVPCID).
    #[inline]
    pub const fn decode_pcid_caps(cpuid1_ecx: u32, cpuid7_ebx: u32) -> (bool, bool) {
        let pcid = cpuid1_ecx & (1 << 17) != 0;
        let invpcid = pcid && cpuid7_ebx & (1 << 10) != 0;
        (pcid, invpcid)
    }

    /// Iterator over set view indices in an INVPCID target bitmask.
    #[derive(Debug, Clone, Copy)]
    pub struct ViewMaskIter(u64);

    impl ViewMaskIter {
        #[inline]
        pub const fn new(mask: u64) -> Self {
            Self(mask)
        }
    }

    impl Iterator for ViewMaskIter {
        type Item = u64;
        #[inline]
        fn next(&mut self) -> Option<u64> {
            if self.0 == 0 {
                return None;
            }
            let view = self.0.trailing_zeros() as u64;
            self.0 &= self.0 - 1;
            Some(view)
        }
    }

    /// Hardware action plan returned by `ViewPcidState::plan_invalidate`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum InvalidatePlan {
        /// `INVPCID` type 3 (all non-global translations in every PCID).
        InvpcidAllNonGlobal,
        /// Reload `CR3` with bit 63 cleared (flush current PCID; others marked stale if tagged).
        ReloadCr3(u64),
        /// `INVLPG va` only (other views already marked stale if tagged).
        InvlpgOnly,
        /// `INVLPG va` plus `INVPCID` type 0 for each view bit set in `view_mask`.
        InvlpgAndInvpcid { view_mask: u64 },
    }

    /// Pure atomic state machine for per-core PCID staleness, entered views, and switch census.
    pub struct ViewPcidState<const CORES: usize> {
        pcid: AtomicBool,
        invpcid: AtomicBool,
        stale: [AtomicU64; CORES],
        entered: [AtomicU64; CORES],
        switches: AtomicU64,
        flushed: AtomicU64,
    }

    impl<const CORES: usize> ViewPcidState<CORES> {
        pub const fn new() -> Self {
            Self {
                pcid: AtomicBool::new(false),
                invpcid: AtomicBool::new(false),
                stale: [const { AtomicU64::new(!0) }; CORES],
                entered: [const { AtomicU64::new(0) }; CORES],
                switches: AtomicU64::new(0),
                flushed: AtomicU64::new(0),
            }
        }

        pub fn set_caps(&self, pcid: bool, invpcid: bool) {
            self.pcid.store(pcid, Ordering::Release);
            self.invpcid.store(invpcid, Ordering::Release);
        }

        pub fn pcid_enabled(&self) -> bool {
            self.pcid.load(Ordering::Relaxed)
        }

        pub fn census(&self) -> (u64, u64) {
            (
                self.switches.load(Ordering::Relaxed),
                self.flushed.load(Ordering::Relaxed),
            )
        }

        /// Plan a view entry on `apic_id`. Returns `None` if already in `view` with clean CR3.
        pub fn plan_enter(
            &self,
            view: usize,
            root: u64,
            now_cr3: u64,
            cr4_pcid: bool,
            apic_id: u32,
        ) -> Option<EnterPlan> {
            let pcid = self.pcid.load(Ordering::Relaxed);
            if now_cr3 == vr::cr3(root, view, pcid, true) {
                return None;
            }
            let core = apic_id as usize % CORES;
            let enable_pcid_cr4 = pcid && !cr4_pcid;
            if enable_pcid_cr4 {
                self.stale[core].store(!1, Ordering::Release);
            }
            let stale =
                self.stale[core].fetch_and(!(1 << view), Ordering::AcqRel) & (1 << view) != 0;
            let cr3_val = vr::cr3(root, view, pcid, stale);
            let first_entry =
                self.entered[core].fetch_or(1 << view, Ordering::Relaxed) & (1 << view) == 0;
            let switches = self.switches.fetch_add(1, Ordering::Relaxed) + 1;
            let inc = (stale || !pcid) as u64;
            let flushed = self.flushed.fetch_add(inc, Ordering::Relaxed) + inc;
            Some(EnterPlan {
                view,
                core,
                cr3_val,
                enable_pcid_cr4,
                first_entry,
                switches,
                flushed,
                log_switch: switches.is_power_of_two(),
                pcid,
            })
        }

        /// Plan TLB invalidation for `va` (`u64::MAX` for full flush) and update `stale` masks.
        pub fn plan_invalidate(
            &self,
            va: u64,
            ready: bool,
            cr4_pcid: bool,
            now_cr3: u64,
            apic_id: u32,
        ) -> InvalidatePlan {
            let tags = ready && self.pcid.load(Ordering::Relaxed) && cr4_pcid;
            let precise = tags && self.invpcid.load(Ordering::Relaxed);
            if va == u64::MAX {
                if precise {
                    return InvalidatePlan::InvpcidAllNonGlobal;
                }
                if tags {
                    let current = (now_cr3 & 0xFFF) as usize;
                    let core = apic_id as usize % CORES;
                    self.stale[core]
                        .fetch_or(vr::stale_after_invalidate(current), Ordering::AcqRel);
                }
                return InvalidatePlan::ReloadCr3(now_cr3 & !vr::NOFLUSH);
            }
            if !tags {
                return InvalidatePlan::InvlpgOnly;
            }
            let current = (now_cr3 & 0xFFF) as usize;
            let core = apic_id as usize % CORES;
            if precise {
                let view_mask =
                    vr::invpcid_views(self.entered[core].load(Ordering::Acquire), current);
                return InvalidatePlan::InvlpgAndInvpcid { view_mask };
            }
            self.stale[core].fetch_or(vr::stale_after_invalidate(current), Ordering::AcqRel);
            InvalidatePlan::InvlpgOnly
        }
    }
}

// ── Exception, Page-Fault, GPF Decoding & Interrupt Bookkeeping ─────────────

pub mod traps {
    use super::*;

    /// Register frame passed from `syscall_entry` to `syscall_handler` and syscall dispatch.
    #[repr(C)]
    pub struct SyscallRegs {
        pub rax: u64,
        pub rdi: u64,
        pub rsi: u64,
        pub rdx: u64,
        pub r10: u64,
        pub r8: u64,
        pub r9: u64,
        pub rcx: u64,
        pub r11: u64,
    }

    /// RFLAGS bits masked by `IA32_FMASK` on `SYSCALL` entry:
    /// TF (8) | IF (9) | DF (10) | IOPL (12..13) | NT (14) | AC (18).
    pub const SYSCALL_RFLAGS_MASK: u64 =
        (1 << 8) | (1 << 9) | (1 << 10) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 18);

    /// Deny-all PKRU value used when a task has a null protection domain pointer.
    pub const DENY_ALL_PKRU: u64 = 0xFFFF_FFFF;

    /// Bytes between the stub's saved IRET frame base and `kstack_top` (15 GPRs + 1 dummy).
    pub const IRET_BASE_TO_KSTACK_TOP: u64 = 128;

    /// Bytes between `kstack_top` and the empty kernel-stack top (`TSS.RSP0`).
    pub const KSTACK_TOP_TO_TSS_RSP0: u64 = 168;

    /// Inbox message posted to a domain when a routed external IRQ fires.
    pub const ROUTED_IRQ_MSG: [u64; 6] = [0xFF, 1, 0, 0, 0, 0];

    /// Human-readable name for CPU exception vectors handled by `cpu_fault_handler`.
    pub const fn fault_name(vector: u64) -> &'static str {
        match vector {
            0 => "divide_error",
            4 => "overflow",
            5 => "bound_range",
            6 => "invalid_opcode",
            13 => "general_protection",
            16 => "x87_floating_point",
            17 => "alignment_check",
            19 => "simd_floating_point",
            _ => "unknown",
        }
    }

    #[inline]
    pub const fn is_user_cpl(cs: u16) -> bool {
        cs & 3 == 3
    }

    #[inline]
    pub const fn is_kernel_cpl(cs: u16) -> bool {
        cs & 3 == 0
    }

    #[inline]
    pub const fn kstack_top_from_iret_base(base: u64) -> u64 {
        base - IRET_BASE_TO_KSTACK_TOP
    }

    #[inline]
    pub const fn tss_rsp0_from_kstack_top(kstack_top: u64) -> u64 {
        kstack_top + KSTACK_TOP_TO_TSS_RSP0
    }

    #[inline]
    pub const fn resolve_pkru(mask: Option<u32>) -> u64 {
        match mask {
            Some(m) => m as u64,
            None => DENY_ALL_PKRU,
        }
    }

    /// Decoded 15 general-purpose registers saved by the interrupt/fault stub
    /// directly below the dummy/hardware error code and IRET frame.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct SavedGprs {
        pub rax: u64,
        pub rbx: u64,
        pub rcx: u64,
        pub rdx: u64,
        pub rbp: u64,
        pub rsi: u64,
        pub rdi: u64,
        pub r8: u64,
        pub r9: u64,
        pub r10: u64,
        pub r11: u64,
        pub r12: u64,
        pub r13: u64,
        pub r14: u64,
        pub r15: u64,
    }

    impl SavedGprs {
        /// Decode from the 15 contiguous qwords at `[iret_base - 16 .. iret_base - 1]`.
        /// Layout from lowest address upward: `[rax, rbx, rcx, rdx, rbp, rsi, rdi, r8..r15]`.
        pub const fn from_stub_stack_words(words: &[u64; 15]) -> Self {
            Self {
                rax: words[0],
                rbx: words[1],
                rcx: words[2],
                rdx: words[3],
                rbp: words[4],
                rsi: words[5],
                rdi: words[6],
                r8: words[7],
                r9: words[8],
                r10: words[9],
                r11: words[10],
                r12: words[11],
                r13: words[12],
                r14: words[13],
                r15: words[14],
            }
        }
    }

    /// Decoded x86_64 Page Fault (`#PF`, vector 14) error code.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct PageFaultError {
        pub present: bool,
        pub write: bool,
        pub user: bool,
        pub reserved_write: bool,
        pub instruction_fetch: bool,
        pub protection_key: bool,
    }

    impl PageFaultError {
        pub const fn decode(error_code: u64) -> Self {
            Self {
                present: (error_code & (1 << 0)) != 0,
                write: (error_code & (1 << 1)) != 0,
                user: (error_code & (1 << 2)) != 0,
                reserved_write: (error_code & (1 << 3)) != 0,
                instruction_fetch: (error_code & (1 << 4)) != 0,
                protection_key: (error_code & (1 << 5)) != 0,
            }
        }

        /// True for a not-present user-mode data read/write (eligible for on-demand stack/pixel commit).
        #[inline]
        pub const fn is_user_not_present_data_access(error_code: u64) -> bool {
            error_code & 0b1_0101 == 0b0_0100
        }

        /// Aligned stack-dump window `[low, high]` around `fault_rsp` for kernel `#PF` diagnostics.
        #[inline]
        pub const fn kernel_stack_dump_bounds(fault_rsp: u64) -> (u64, u64) {
            let low = fault_rsp.wrapping_sub(64) & !7;
            (low, low.wrapping_add(255))
        }
    }

    /// Terminal classification for a user-mode `#PF` that did not resolve via on-demand commit or gate unwind.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PageFaultKill {
        OwnerNotParkable { pd: u32 },
        DispatchFailed { pd: u32, status: u64 },
        Ineligible { pd: u32, error_code: u64 },
    }

    impl PageFaultKill {
        #[inline]
        pub const fn notify_workers(&self) -> bool {
            matches!(self, Self::Ineligible { .. })
        }
    }

    impl fmt::Display for PageFaultKill {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match *self {
                Self::OwnerNotParkable { pd } => {
                    write!(f, "fault.kill [paging.fault.terminal] pd={} reason=owner_not_parkable", pd)
                }
                Self::DispatchFailed { pd, status } => {
                    write!(f, "fault.kill [paging.fault.terminal] pd={} reason=dispatch_failed status={}", pd, status)
                }
                Self::Ineligible { pd, error_code } => {
                    write!(f, "fault.kill [paging.fault.terminal] pd={} reason=ineligible error={:#x}", pd, error_code)
                }
            }
        }
    }

    /// Decoded x86_64 General Protection Fault (`#GP`, vector 13) error code.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct GpfErrorCode {
        pub external: bool,
        pub idt: bool,
        pub ldt: bool,
        pub selector_index: u16,
    }

    impl GpfErrorCode {
        pub const fn decode(error_code: u64) -> Self {
            Self {
                external: (error_code & 1) != 0,
                idt: (error_code & 2) != 0,
                ldt: (error_code & 4) != 0,
                selector_index: ((error_code >> 3) & 0x1fff) as u16,
            }
        }
    }

    /// Pure diagnostic classification of an IRET frame captured on `#GP`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct IretDiagnostic {
        pub rsp_canonical: bool,
        pub rsp_align16: u64,
        pub cs_gdt_index: isize,
        pub ss_gdt_index: isize,
    }

    impl IretDiagnostic {
        pub const fn from_iret_frame(actual_rsp: u64, cs_sel: u64, ss_sel: u64) -> Self {
            let top16 = actual_rsp >> 48;
            Self {
                rsp_canonical: top16 == 0 || top16 == 0xffff,
                rsp_align16: actual_rsp & 0xF,
                cs_gdt_index: ((cs_sel & !0x7) >> 3) as isize,
                ss_gdt_index: ((ss_sel & !0x7) >> 3) as isize,
            }
        }
    }

    /// Pure diagnostic report for a Ring-0 `#GP` fault, formatting all 5 diagnostic lines.
    #[derive(Debug, Clone, Copy)]
    pub struct GpfDiagnosticReport {
        pub iret: [u64; 6],
        pub diag: IretDiagnostic,
        pub gdtr_base: u64,
        pub gdtr_limit: u16,
        pub tr_sel: u16,
        pub cs_raw: u64,
        pub ss_raw: u64,
        pub cur_pd: u32,
        pub error_code: u64,
        pub fault_rip: u64,
        pub fault_rsp: u64,
    }

    impl fmt::Display for GpfDiagnosticReport {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let [actual_rsp, q0, q1, q2, q3, q4] = self.iret;
            writeln!(
                f,
                "iret.actual rsp={:#x} q0.rip={:#x} q1.cs={:#x} q2.rflags={:#x} q3.rsp={:#x} q4.ss={:#x}",
                actual_rsp, q0, q1, q2, q3, q4
            )?;
            writeln!(
                f,
                "iret.actual rsp.canonical={} rsp.align16={}",
                self.diag.rsp_canonical, self.diag.rsp_align16
            )?;
            writeln!(
                f,
                "cpu.tables gdtr.base={:#x} gdtr.limit={:#x} tr={:#x}",
                self.gdtr_base, self.gdtr_limit, self.tr_sel
            )?;
            writeln!(
                f,
                "cpu.gdt.decode cs.sel={:#x} cs.raw={:#018x} ss.sel={:#x} ss.raw={:#018x}",
                q1, self.cs_raw, q4, self.ss_raw
            )?;
            write!(
                f,
                "EXCEPTION: GP FAULT ENTER pd={} err={:#x} rip={:#x} rsp={:#x}",
                self.cur_pd, self.error_code, self.fault_rip, self.fault_rsp
            )
        }
    }

    /// One 8-qword row of a kernel `#PF` stack dump.
    #[derive(Debug, Clone, Copy)]
    pub struct KernelStackRow {
        pub addr: u64,
        pub words: [u64; 8],
    }

    impl fmt::Display for KernelStackRow {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let w = self.words;
            write!(
                f,
                "KERNEL PAGE FAULT STACK: at={:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x}",
                self.addr, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]
            )
        }
    }

    /// Pure diagnostic report for a Ring-0 `#PF` halt line and stop-screen banner.
    #[derive(Debug, Clone, Copy)]
    pub struct KernelPageFaultHalt {
        pub fault_addr: u64,
        pub fault_rip: u64,
        pub fault_rsp: u64,
        pub error_code: u64,
        pub cur_pd: u32,
    }

    impl KernelPageFaultHalt {
        pub fn stop_banner(&self) -> KernelPageFaultStop {
            KernelPageFaultStop(*self)
        }
    }

    impl fmt::Display for KernelPageFaultHalt {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "KERNEL PAGE FAULT HALT: addr={:#x} rip={:#x} rsp={:#x} err={:#x} pd={}",
                self.fault_addr, self.fault_rip, self.fault_rsp, self.error_code, self.cur_pd
            )
        }
    }

    #[derive(Debug, Clone, Copy)]
    pub struct KernelPageFaultStop(KernelPageFaultHalt);

    impl fmt::Display for KernelPageFaultStop {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "page fault in the kernel touching {:#x} at {:#x} (error {:#x})",
                self.0.fault_addr, self.0.fault_rip, self.0.error_code
            )
        }
    }

    /// Pure formatter for PS/2 IRQ1 diagnostic log lines (redacted vs proof mode).
    #[derive(Debug, Clone, Copy)]
    pub enum Ps2LogLine {
        Port60 { n: u32, scancode: u8, show_payload: bool },
        Enqueue { n: u32, scancode: u8, show_payload: bool },
        Drop { scancode: u8, show_payload: bool },
    }

    impl fmt::Display for Ps2LogLine {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match *self {
                Self::Port60 { n, scancode, show_payload: true } => {
                    write!(f, "[ps2.port60.read] n={} sc={:#x}", n, scancode)
                }
                Self::Port60 { n, show_payload: false, .. } => {
                    write!(f, "[ps2.port60.read] n={} payload=redacted", n)
                }
                Self::Enqueue { n, scancode, show_payload: true } => {
                    write!(f, "[ps2.input_ring.enqueue] n={} type=0x201 sc={:#x}", n, scancode)
                }
                Self::Enqueue { n, show_payload: false, .. } => {
                    write!(f, "[ps2.input_ring.enqueue] n={} type=0x201 payload=redacted", n)
                }
                Self::Drop { scancode, show_payload: true } => {
                    write!(f, "[ps2.input_ring.drop] reason=ring_full sc={:#x}", scancode)
                }
                Self::Drop { show_payload: false, .. } => {
                    write!(f, "[ps2.input_ring.drop] reason=ring_full payload=redacted")
                }
            }
        }
    }

    /// Pure atomic log-budget counters for the LAPIC timer interrupt path.
    pub struct TimerLogBudgets {
        fire_count: AtomicU64,
        tick_log_budget: AtomicU64,
        defer_budget: AtomicU32,
    }

    impl TimerLogBudgets {
        pub const fn new() -> Self {
            Self {
                fire_count: AtomicU64::new(0),
                tick_log_budget: AtomicU64::new(64),
                defer_budget: AtomicU32::new(8),
            }
        }

        pub fn on_fire(&self) -> Option<u64> {
            let n = self.fire_count.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 5 { Some(n) } else { None }
        }

        pub fn consume_tick_log(&self) -> bool {
            let mut cur = self.tick_log_budget.load(Ordering::Acquire);
            while let Some(next) = cur.checked_sub(1) {
                match self.tick_log_budget.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(actual) => cur = actual,
                }
            }
            false
        }

        pub fn tick_log_remaining(&self) -> bool {
            self.tick_log_budget.load(Ordering::Acquire) > 0
        }

        pub fn consume_defer_log(&self) -> bool {
            let mut cur = self.defer_budget.load(Ordering::Acquire);
            while let Some(next) = cur.checked_sub(1) {
                match self.defer_budget.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(actual) => cur = actual,
                }
            }
            false
        }

        #[inline]
        pub const fn latency_report_due(ticks: u64) -> bool {
            ticks % 2048 == 0
        }
    }

    /// Pure atomic log-budget counters for the PS/2 IRQ1 handler (first 16 events per category).
    pub struct Ps2LogBudgets {
        irq1: AtomicU32,
        port60: AtomicU32,
        enqueue: AtomicU32,
        drop: AtomicU32,
        eoi: AtomicU32,
    }

    impl Ps2LogBudgets {
        pub const LIMIT: u32 = 16;

        pub const fn new() -> Self {
            Self {
                irq1: AtomicU32::new(0),
                port60: AtomicU32::new(0),
                enqueue: AtomicU32::new(0),
                drop: AtomicU32::new(0),
                eoi: AtomicU32::new(0),
            }
        }

        fn bump(counter: &AtomicU32) -> Option<u32> {
            let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= Self::LIMIT { Some(n) } else { None }
        }

        pub fn on_irq1(&self) -> Option<u32> {
            Self::bump(&self.irq1)
        }
        pub fn on_port60(&self) -> Option<u32> {
            Self::bump(&self.port60)
        }
        pub fn on_enqueue(&self) -> Option<u32> {
            Self::bump(&self.enqueue)
        }
        pub fn on_drop(&self) -> Option<u32> {
            Self::bump(&self.drop)
        }
        pub fn on_eoi(&self) -> Option<u32> {
            Self::bump(&self.eoi)
        }
    }

    /// Lock-free vector-to-PD IRQ routing table (256 x86_64 interrupt vectors).
    pub struct IrqRouteTable {
        owners: [AtomicU32; 256],
    }

    impl IrqRouteTable {
        pub const fn new() -> Self {
            Self {
                owners: [const { AtomicU32::new(0) }; 256],
            }
        }

        pub fn register(&self, vector: u8, pd_id: u32) {
            self.owners[vector as usize].store(pd_id, Ordering::Release);
        }

        pub fn owner(&self, vector: u8) -> Option<u32> {
            match self.owners[vector as usize].load(Ordering::Acquire) {
                0 => None,
                pd => Some(pd),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::elf::*;
    use super::traps::*;
    use super::views::*;
    use crate::views_rules::{self as vr, Tables, PRESENT, USER};

    // ── Helper: build a synthetic in-memory ELF64 binary ────────────────────

    fn make_header(entry: u64, phoff: u64, phnum: u16) -> ElfHeader {
        ElfHeader {
            magic: [0x7f, b'E', b'L', b'F'],
            class: 2,
            data: 1,
            version: 1,
            osabi: 0,
            abiversion: 0,
            pad: [0; 7],
            elf_type: 3, // ET_DYN
            machine: 62, // EM_X86_64
            version2: 1,
            entry,
            phoff,
            shoff: 0,
            flags: 0,
            ehsize: core::mem::size_of::<ElfHeader>() as u16,
            phentsize: core::mem::size_of::<ProgramHeader>() as u16,
            phnum,
            shentsize: 0,
            shnum: 0,
            shstrndx: 0,
        }
    }

    fn as_bytes<T: Copy>(val: &T) -> &[u8] {
        unsafe { core::slice::from_raw_parts((val as *const T) as *const u8, core::mem::size_of::<T>()) }
    }

    // ── ELF64 Unit Tests ────────────────────────────────────────────────────

    #[test]
    fn elf_parse_header_validates_magic_and_length() {
        assert_eq!(parse_header(&[0x7f, b'E']).unwrap_err(), "ELF: truncated header");
        let mut hdr = make_header(0x1200, 64, 0);
        hdr.magic = [0x00, b'E', b'L', b'F'];
        assert_eq!(parse_header(as_bytes(&hdr)).unwrap_err(), "ELF: Invalid magic number");
        hdr.magic = [0x7f, b'E', b'L', b'F'];
        let parsed = parse_header(as_bytes(&hdr)).unwrap();
        assert_eq!(parsed.entry, 0x1200);
    }

    #[test]
    fn elf_load_bias_and_segment_plan_flags() {
        let mut img = Vec::new();
        let phoff = core::mem::size_of::<ElfHeader>() as u64;
        let hdr = make_header(0x2100, phoff, 2);
        img.extend_from_slice(as_bytes(&hdr));
        let text = ProgramHeader {
            p_type: PT_LOAD,
            p_flags: PF_R | PF_X,
            p_offset: 0x100,
            p_vaddr: 0x2000,
            p_paddr: 0x2000,
            p_filesz: 0x100,
            p_memsz: 0x100,
            p_align: 0x1000,
        };
        let data = ProgramHeader {
            p_type: PT_LOAD,
            p_flags: PF_R | PF_W,
            p_offset: 0x200,
            p_vaddr: 0x4000,
            p_paddr: 0x4000,
            p_filesz: 0x80,
            p_memsz: 0x1200,
            p_align: 0x1000,
        };
        img.extend_from_slice(as_bytes(&text));
        img.extend_from_slice(as_bytes(&data));

        let min_va = load_bias(&img, &hdr).unwrap();
        assert_eq!(min_va, 0x2000);
        assert_eq!(relocated_entry(&hdr, 0x4000_0000, min_va), 0x4000_0100);

        let mut plans = Vec::new();
        for_each_load_segment(&img, &hdr, 0x4000_0000, min_va, |p| -> Result<(), ()> {
            plans.push(p);
            Ok(())
        })
        .unwrap();
        assert_eq!(plans.len(), 2);
        assert_eq!(plans[0].segment_vaddr, 0x4000_0000);
        assert_eq!(plans[0].final_pte_flags, PTE_PRESENT | PTE_USER_ACCESSIBLE);
        assert_eq!((plans[0].r_flag(), plans[0].w_flag(), plans[0].x_flag()), ("+", "-", "+"));
        assert!(plans[0].contains_addr(0x4000_0000));
        assert_eq!(plans[1].segment_vaddr, 0x4000_2000);
        assert_eq!(plans[1].final_pte_flags, PTE_PRESENT | PTE_USER_ACCESSIBLE | PTE_WRITABLE | PTE_NO_EXECUTE);
        assert_eq!(plans[1].page_count, 2);
        assert_eq!(plans[1].zero_len(), 0x1200 - 0x80);
    }

    #[test]
    fn elf_load_bias_rejects_no_load_segments() {
        let hdr = make_header(0, 64, 0);
        assert_eq!(load_bias(as_bytes(&hdr), &hdr).unwrap_err(), "ELF: no PT_LOAD segments");
    }

    #[test]
    fn elf_wx_segment_rejected() {
        let mut img = Vec::new();
        let phoff = core::mem::size_of::<ElfHeader>() as u64;
        let hdr = make_header(0x1000, phoff, 1);
        img.extend_from_slice(as_bytes(&hdr));
        let wx = ProgramHeader {
            p_type: PT_LOAD,
            p_flags: PF_R | PF_W | PF_X,
            p_offset: 0,
            p_vaddr: 0x1000,
            p_paddr: 0x1000,
            p_filesz: 0x100,
            p_memsz: 0x100,
            p_align: 0x1000,
        };
        img.extend_from_slice(as_bytes(&wx));
        let err = check_exec_segments(&img, &hdr, 0x4000_0000, 0x1000, |_, _, _| Ok(())).unwrap_err();
        assert_eq!(err, "ELF: writable and executable segment");
    }

    #[test]
    fn elf_dynamic_rela_planning_and_relative_application() {
        let phoff = core::mem::size_of::<ElfHeader>() as u64;
        let dyn_off = 0x100usize;
        let rela_off = 0x180usize;
        let mut img = vec![0u8; 0x200];

        let hdr = make_header(0x1000, phoff, 2);
        img[..core::mem::size_of::<ElfHeader>()].copy_from_slice(as_bytes(&hdr));

        let load_ph = ProgramHeader {
            p_type: PT_LOAD,
            p_flags: PF_R | PF_X,
            p_offset: 0,
            p_vaddr: 0x1000,
            p_paddr: 0x1000,
            p_filesz: 0x200,
            p_memsz: 0x200,
            p_align: 0x1000,
        };
        let dyn_ph = ProgramHeader {
            p_type: PT_DYNAMIC,
            p_flags: PF_R,
            p_offset: dyn_off as u64,
            p_vaddr: 0x1000 + dyn_off as u64,
            p_paddr: 0x1000 + dyn_off as u64,
            p_filesz: 5 * 16,
            p_memsz: 5 * 16,
            p_align: 8,
        };
        let ph_size = core::mem::size_of::<ProgramHeader>();
        img[phoff as usize..phoff as usize + ph_size].copy_from_slice(as_bytes(&load_ph));
        img[phoff as usize + ph_size..phoff as usize + 2 * ph_size].copy_from_slice(as_bytes(&dyn_ph));

        let dyns = [
            DynamicEntry { d_tag: DT_RELA, d_val: 0x1000 + rela_off as u64 },
            DynamicEntry { d_tag: DT_RELASZ, d_val: 48 },
            DynamicEntry { d_tag: DT_RELAENT, d_val: 24 },
            DynamicEntry { d_tag: DT_RELACOUNT, d_val: 2 },
            DynamicEntry { d_tag: DT_NULL, d_val: 0 },
        ];
        for (idx, d) in dyns.iter().enumerate() {
            let o = dyn_off + idx * 16;
            img[o..o + 16].copy_from_slice(as_bytes(d));
        }
        let relas = [
            RelaEntry { r_offset: 0x1040, r_info: R_X86_64_RELATIVE, r_addend: 0x200 },
            RelaEntry { r_offset: 0x1048, r_info: 1, r_addend: 0x999 }, // non-relative ignored
        ];
        for (idx, r) in relas.iter().enumerate() {
            let o = rela_off + idx * 24;
            img[o..o + 24].copy_from_slice(as_bytes(r));
        }

        let plan = plan_dynamic_relocations(&img, &hdr);
        assert_eq!(plan, DynamicRelaPlan::Table { file_off: rela_off, count: 2, ent_size: 24 });

        let mut writes = Vec::new();
        let applied = for_each_relative_reloc(&img, rela_off, 2, 24, 0x5000_0000, 0x1000, |t, v| {
            writes.push((t, v));
        });
        assert_eq!(applied, 1);
        assert_eq!(writes, vec![(0x5000_0040, 0x5000_0200)]);
    }

    // ── Protection Views Unit Tests ─────────────────────────────────────────

    struct MemTables {
        pages: Vec<[u64; 512]>,
    }
    impl MemTables {
        fn new() -> Self {
            Self { pages: vec![[0; 512]] }
        }
        fn alloc_zero(&mut self) -> u64 {
            let addr = (self.pages.len() as u64) * 4096;
            self.pages.push([0; 512]);
            addr
        }
    }
    impl Tables for MemTables {
        fn read(&self, table: u64, index: usize) -> u64 {
            self.pages[(table / 4096) as usize][index]
        }
        fn write(&mut self, table: u64, index: usize, value: u64) {
            self.pages[(table / 4096) as usize][index] = value;
        }
        fn copy(&mut self, from: u64) -> Option<u64> {
            let src = self.pages[(from / 4096) as usize];
            let addr = (self.pages.len() as u64) * 4096;
            self.pages.push(src);
            Some(addr)
        }
    }

    #[test]
    fn views_init_kernel_half_and_root_copies() {
        let mut t = MemTables::new();
        let root = 0;
        init_kernel_half(&mut t, root, |tbl| Some(tbl.alloc_zero())).unwrap();
        for i in 256..512 {
            assert_ne!(t.read(root, i) & (PRESENT | WRITABLE), 0);
        }
        let mut roots = Vec::new();
        init_view_roots(&mut t, root, 4, |v, f| roots.push((v, f))).unwrap();
        assert_eq!(roots.len(), 3);
        assert_eq!(t.read(roots[0].1, 256), t.read(root, 256));
    }

    #[test]
    fn views_close_mirror_mapped_and_resync() {
        let mut t = MemTables::new();
        let root = 0;
        let pdpt = t.alloc_zero();
        let pd = t.alloc_zero();
        let pt = t.alloc_zero();
        t.write(root, 0, pdpt | PRESENT | USER);
        t.write(pdpt, 0, pd | PRESENT | USER);
        t.write(pd, 0, pt | PRESENT | USER);

        let priv_pd = t.copy(pd).unwrap();
        let copies = [(pd, priv_pd, 1u32, 0u64)];

        // Close span at va=0x1000
        let closed = close_canonical_span(&mut t, root, 0x1000).unwrap();
        assert_eq!(closed, (pd, 0));
        assert_eq!(t.read(pd, 0) & USER, 0);
        clear_user_in_copies(&mut t, closed.0, closed.1, &copies);
        assert_eq!(t.read(priv_pd, 0) & USER, 0);
        // Closing again is a no-op
        assert!(close_canonical_span(&mut t, root, 0x1000).is_none());

        // Mirror new entry at index 1
        t.write(pd, 1, (pt + 4096) | PRESENT);
        mirror_entry(&mut t, pd, 1, &copies);
        assert_eq!(t.read(priv_pd, 1), (pt + 4096) | PRESENT);

        // Sync mapped range covering index 2 (4 MiB..6 MiB)
        t.write(pd, 2, (pt + 8192) | PRESENT);
        sync_mapped_range(&mut t, 4 * 1024 * 1024, 2 * 1024 * 1024, &copies);
        assert_eq!(t.read(priv_pd, 2), (pt + 8192) | PRESENT);

        // Resync picks up index 3
        t.write(pd, 3, (pt + 12288) | PRESENT);
        resync_copies(&mut t, &copies);
        assert_eq!(t.read(priv_pd, 3), (pt + 12288) | PRESENT);
    }

    #[test]
    fn views_pcid_enter_and_invalidate_state_machine() {
        let state: ViewPcidState<8> = ViewPcidState::new();
        state.set_caps(true, true);

        // First enter on core 0 enables CR4.PCID and flushes view 1 (stale initially).
        let p1 = state.plan_enter(1, 0x2000, 0x1000, false, 0).unwrap();
        assert!(p1.enable_pcid_cr4);
        assert!(p1.first_entry);
        assert_eq!(p1.cr3_val, vr::cr3(0x2000, 1, true, true));
        assert_eq!(p1.switches, 1);
        assert_eq!(p1.flushed, 1);
        assert!(p1.log_switch);

        // Re-entering same view with clean CR3 is a no-op.
        assert!(state.plan_enter(1, 0x2000, vr::cr3(0x2000, 1, true, true), true, 0).is_none());

        // Precise invalidation of va=0x4000 under view 0 targets entered view 1.
        let inv = state.plan_invalidate(0x4000, true, true, 0x1000, 0);
        assert_eq!(inv, InvalidatePlan::InvlpgAndInvpcid { view_mask: 1 << 1 });

        // Full flush with INVPCID uses ALL_NONGLOBAL.
        assert_eq!(
            state.plan_invalidate(u64::MAX, true, true, 0x1000, 0),
            InvalidatePlan::InvpcidAllNonGlobal
        );
    }

    #[test]
    fn views_pcid_invalidate_without_invpcid_marks_stale() {
        let state: ViewPcidState<8> = ViewPcidState::new();
        state.set_caps(true, false);

        let _ = state.plan_enter(2, 0x3000, 0x1000, true, 1).unwrap();
        // Invalidate from view 0 marks view 2 stale.
        let inv = state.plan_invalidate(0x8000, true, true, 0x1000, 1);
        assert_eq!(inv, InvalidatePlan::InvlpgOnly);
        // Entering view 2 again must flush (no NOFLUSH bit).
        let p2 = state.plan_enter(2, 0x3000, 0x1000, true, 1).unwrap();
        assert_eq!(p2.cr3_val & vr::NOFLUSH, 0);
        assert_eq!(state.census(), (2, 2));
    }

    // ── Trap / Fault / Interrupt Bookkeeping Unit Tests ─────────────────────

    #[test]
    fn trap_fault_names_and_cpl_helpers() {
        assert_eq!(fault_name(0), "divide_error");
        assert_eq!(fault_name(6), "invalid_opcode");
        assert_eq!(fault_name(13), "general_protection");
        assert_eq!(fault_name(19), "simd_floating_point");
        assert_eq!(fault_name(99), "unknown");
        assert!(is_user_cpl(0x23));
        assert!(!is_user_cpl(0x08));
        assert!(is_kernel_cpl(0x08));
        assert_eq!(resolve_pkru(None), DENY_ALL_PKRU);
        assert_eq!(resolve_pkru(Some(0x55)), 0x55);
        assert_eq!(kstack_top_from_iret_base(0x1000), 0x1000 - 128);
        assert_eq!(tss_rsp0_from_kstack_top(0x1000 - 128), 0x1000 + 40);
    }

    #[test]
    fn trap_saved_gprs_decodes_stub_stack_layout() {
        let words: [u64; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let g = SavedGprs::from_stub_stack_words(&words);
        assert_eq!((g.rax, g.rbx, g.rcx, g.rdx), (1, 2, 3, 4));
        assert_eq!((g.rbp, g.rsi, g.rdi), (5, 6, 7));
        assert_eq!((g.r8, g.r9, g.r10, g.r11, g.r12, g.r13, g.r14, g.r15), (8, 9, 10, 11, 12, 13, 14, 15));
    }

    #[test]
    fn trap_page_fault_and_gpf_error_decoding() {
        let pf = PageFaultError::decode(0b10_0110); // PK=1, U=1, W=1, P=0
        assert!(!pf.present && pf.write && pf.user && !pf.reserved_write && !pf.instruction_fetch && pf.protection_key);
        assert!(PageFaultError::is_user_not_present_data_access(0b0_0100)); // user read not-present
        assert!(PageFaultError::is_user_not_present_data_access(0b0_0110)); // user write not-present
        assert!(!PageFaultError::is_user_not_present_data_access(0b0_0101)); // present
        assert!(!PageFaultError::is_user_not_present_data_access(0b1_0100)); // instruction fetch
        assert_eq!(PageFaultError::kernel_stack_dump_bounds(0x1043), (0x1000, 0x10ff));

        let gpf = GpfErrorCode::decode((5 << 3) | 0b101);
        assert!(gpf.external && !gpf.idt && gpf.ldt && gpf.selector_index == 5);

        let iret = IretDiagnostic::from_iret_frame(0xffff_8000_0000_1008, 0x23, 0x1b);
        assert!(iret.rsp_canonical);
        assert_eq!(iret.rsp_align16, 8);
        assert_eq!(iret.cs_gdt_index, 4);
        assert_eq!(iret.ss_gdt_index, 3);
        assert!(!IretDiagnostic::from_iret_frame(0x0001_0000_0000_0000, 0, 0).rsp_canonical);
    }

    #[test]
    fn trap_timer_ps2_and_irq_route_bookkeeping() {
        let timer = TimerLogBudgets::new();
        for expected in 1..=5 {
            assert_eq!(timer.on_fire(), Some(expected));
        }
        assert_eq!(timer.on_fire(), None);
        assert!(timer.tick_log_remaining());
        for _ in 0..64 {
            assert!(timer.consume_tick_log());
        }
        assert!(!timer.consume_tick_log());
        assert!(!timer.tick_log_remaining());
        for _ in 0..8 {
            assert!(timer.consume_defer_log());
        }
        assert!(!timer.consume_defer_log());
        assert!(TimerLogBudgets::latency_report_due(2048));
        assert!(!TimerLogBudgets::latency_report_due(2049));

        let ps2 = Ps2LogBudgets::new();
        for expected in 1..=16 {
            assert_eq!(ps2.on_irq1(), Some(expected));
        }
        assert_eq!(ps2.on_irq1(), None);
        assert_eq!(ps2.on_port60(), Some(1));
        assert_eq!(ps2.on_enqueue(), Some(1));
        assert_eq!(ps2.on_drop(), Some(1));
        assert_eq!(ps2.on_eoi(), Some(1));

        let routes = IrqRouteTable::new();
        assert_eq!(routes.owner(0x22), None);
        routes.register(0x22, 7);
        assert_eq!(routes.owner(0x22), Some(7));
    }

    #[test]
    fn elf_dynamic_rela_outside_load_segment_and_span_align() {
        let phoff = core::mem::size_of::<ElfHeader>() as u64;
        let dyn_off = 0x100usize;
        let mut img = vec![0u8; 0x180];
        let hdr = make_header(0x1000, phoff, 1);
        img[..core::mem::size_of::<ElfHeader>()].copy_from_slice(as_bytes(&hdr));
        let dyn_ph = ProgramHeader {
            p_type: PT_DYNAMIC,
            p_flags: PF_R,
            p_offset: dyn_off as u64,
            p_vaddr: 0x1100,
            p_paddr: 0x1100,
            p_filesz: 5 * 16,
            p_memsz: 5 * 16,
            p_align: 8,
        };
        let ph_size = core::mem::size_of::<ProgramHeader>();
        img[phoff as usize..phoff as usize + ph_size].copy_from_slice(as_bytes(&dyn_ph));
        let dyns = [
            DynamicEntry { d_tag: DT_RELA, d_val: 0x9000 },
            DynamicEntry { d_tag: DT_RELASZ, d_val: 24 },
            DynamicEntry { d_tag: DT_RELAENT, d_val: 24 },
            DynamicEntry { d_tag: DT_RELACOUNT, d_val: 1 },
            DynamicEntry { d_tag: DT_NULL, d_val: 0 },
        ];
        for (idx, d) in dyns.iter().enumerate() {
            let o = dyn_off + idx * 16;
            img[o..o + 16].copy_from_slice(as_bytes(d));
        }
        assert_eq!(plan_dynamic_relocations(&img, &hdr), DynamicRelaPlan::NotInLoadSegment);
        assert_eq!(align_span(0x4020_1234), 0x4020_0000);
    }

    #[test]
    fn diagnostic_formatters_match_expected_wire_output() {
        let ph = ProgramHeader {
            p_type: PT_LOAD,
            p_flags: PF_R | PF_X,
            p_offset: 0,
            p_vaddr: 0x1000,
            p_paddr: 0x1000,
            p_filesz: 0x80,
            p_memsz: 0x100,
            p_align: 0x1000,
        };
        let seg = LoadSegmentPlan::from_phdr(0, &ph, 0x4000_0000, 0x1000);
        let seg_s = format!("{}", seg);
        assert!(seg_s.contains("ELF: PT_LOAD idx=0 vstart=0x40000000 vend=0x40000100"));
        assert!(seg_s.contains("flags=R+W-X+ pages=1"));

        let gpf = GpfDiagnosticReport {
            iret: [0xffff_8000_0000_1000, 0x400000, 0x23, 0x202, 0x7fff_0000, 0x1b],
            diag: IretDiagnostic::from_iret_frame(0xffff_8000_0000_1000, 0x23, 0x1b),
            gdtr_base: 0xffff_8000_0001_0000,
            gdtr_limit: 0x3f,
            tr_sel: 0x28,
            cs_raw: 0x00af_fa00_0000_ffff,
            ss_raw: 0x00cf_f200_0000_ffff,
            cur_pd: 3,
            error_code: 0x10,
            fault_rip: 0xffff_8000_0020_0000,
            fault_rsp: 0xffff_8000_0000_1000,
        };
        let gpf_s = format!("{}", gpf);
        assert!(gpf_s.contains("iret.actual rsp.canonical=true rsp.align16=0"));
        assert!(gpf_s.contains("cpu.tables gdtr.base=0xffff800000010000 gdtr.limit=0x3f tr=0x28"));
        assert!(gpf_s.contains("EXCEPTION: GP FAULT ENTER pd=3 err=0x10"));

        let row = KernelStackRow { addr: 0x1000, words: [1, 2, 3, 4, 5, 6, 7, 8] };
        assert_eq!(format!("{}", row), "KERNEL PAGE FAULT STACK: at=0x1000 0x1 0x2 0x3 0x4 0x5 0x6 0x7 0x8");

        let halt = KernelPageFaultHalt { fault_addr: 0xdead, fault_rip: 0xbeef, fault_rsp: 0x1000, error_code: 2, cur_pd: 1 };
        assert_eq!(format!("{}", halt), "KERNEL PAGE FAULT HALT: addr=0xdead rip=0xbeef rsp=0x1000 err=0x2 pd=1");
        assert_eq!(format!("{}", halt.stop_banner()), "page fault in the kernel touching 0xdead at 0xbeef (error 0x2)");

        let blog = ViewsBootLog { count: 9, pcid: true, invpcid: false, root: 0x2000 };
        assert_eq!(format!("{}", blog), "[boot.views] views=9 pcid=1 invpcid=0 root=0x2000");

        assert_eq!(format!("{}", Ps2LogLine::Port60 { n: 1, scancode: 0x1e, show_payload: false }), "[ps2.port60.read] n=1 payload=redacted");
        assert_eq!(format!("{}", Ps2LogLine::Port60 { n: 1, scancode: 0x1e, show_payload: true }), "[ps2.port60.read] n=1 sc=0x1e");
        assert_eq!(format!("{}", Ps2LogLine::Enqueue { n: 2, scancode: 0x1e, show_payload: false }), "[ps2.input_ring.enqueue] n=2 type=0x201 payload=redacted");
        assert_eq!(format!("{}", Ps2LogLine::Drop { scancode: 0x1e, show_payload: true }), "[ps2.input_ring.drop] reason=ring_full sc=0x1e");

        let k1 = PageFaultKill::OwnerNotParkable { pd: 4 };
        assert!(!k1.notify_workers());
        assert_eq!(format!("{}", k1), "fault.kill [paging.fault.terminal] pd=4 reason=owner_not_parkable");
        let k2 = PageFaultKill::DispatchFailed { pd: 5, status: 7 };
        assert!(!k2.notify_workers());
        assert_eq!(format!("{}", k2), "fault.kill [paging.fault.terminal] pd=5 reason=dispatch_failed status=7");
        let k3 = PageFaultKill::Ineligible { pd: 6, error_code: 0x15 };
        assert!(k3.notify_workers());
        assert_eq!(format!("{}", k3), "fault.kill [paging.fault.terminal] pd=6 reason=ineligible error=0x15");
    }

    #[test]
    fn views_registry_open_close_mirror_mapped_resync() {
        let mut t = MemTables::new();
        let root = 0;
        let pdpt = t.alloc_zero();
        let pd = t.alloc_zero();
        let pt = t.alloc_zero();
        t.write(root, 0, pdpt | PRESENT | USER);
        t.write(pdpt, 0, pd | PRESENT | USER);
        t.write(pd, 0, pt | PRESENT);

        let mut reg: ViewRegistry<3> = ViewRegistry::new();
        let mut roots = [0u64; 3];
        roots[0] = root;
        reg.init(&mut t, root, |tbl| Some(tbl.alloc_zero()), |v, f| roots[v] = f).unwrap();

        // Open span 0 in view 1 (was closed in canonical)
        assert!(reg.open(&mut t, root, 1, roots[1], 0x1000).unwrap());
        // Mirror and mapped and resync run cleanly across all registered views
        t.write(pd, 1, (pt + 4096) | PRESENT);
        reg.mirror(&mut t, pd, 1);
        reg.mapped(&mut t, 0, 4 * 1024 * 1024);
        reg.resync(&mut t);
        // Close canonical span 0 when already closed returns false; open canonical then close returns true
        assert!(!reg.close(&mut t, root, 1, 0x1000));
        t.write(pd, 0, pt | PRESENT | USER);
        assert!(reg.close(&mut t, root, 1, 0x1000));

        // CPUID PCID/INVPCID decoding, ViewMaskIter, and SYSCALL_RFLAGS_MASK
        assert_eq!(decode_pcid_caps(1 << 17, 1 << 10), (true, true));
        assert_eq!(decode_pcid_caps(1 << 17, 0), (true, false));
        assert_eq!(decode_pcid_caps(0, 1 << 10), (false, false));
        let views: Vec<u64> = ViewMaskIter::new((1 << 1) | (1 << 4) | (1 << 7)).collect();
        assert_eq!(views, vec![1, 4, 7]);
        assert_eq!(SYSCALL_RFLAGS_MASK, 0x47700);
    }
}
