use x86_64::{PhysAddr, VirtAddr, structures::paging::{PageTable, OffsetPageTable, PageTableFlags, FrameAllocator, Size4KiB, PhysFrame}};
use super::allocator;
use spin::Mutex;
use lazy_static::lazy_static;

pub struct BootInfoFrameAllocator {
    memory_map: &'static limine::request::MemmapResponse,
    pub(crate) next: usize,
    /// Set once the buddy allocator owns free memory: from then on every frame comes
    /// from it, so a page table can never be a page the buddy allocator also hands out.
    pub(crate) buddy: bool,
    owned_regions: crate::boot_frame_reservations::BootFrameReservations,
}

impl BootInfoFrameAllocator {
    pub unsafe fn new(memory_map: &'static limine::request::MemmapResponse) -> Self {
        BootInfoFrameAllocator { memory_map, next: 0, buddy: false,
            owned_regions: crate::boot_frame_reservations::BootFrameReservations::new() }
    }

    /// Reject collision with the entire consumed prefix across usable memmap
    /// entries before data is zeroed; then exclude every page from future walks.
    pub fn reserve_boot_region(&mut self, physical: u64, length: u64) -> Result<(), &'static str> {
        let mut remaining = self.next as u64;
        let regions = self.memory_map.entries();
        self.owned_regions.reserve(physical, length, |range| {
            for region in regions.iter().filter(|r| r.type_ == 0) {
                let consumed = remaining.min(region.length / 4096);
                if consumed != 0 && range.overlaps(crate::boot_frame_reservations::Range {
                    start: region.base, end: region.base + consumed * 4096,
                }) { return true; }
                remaining -= consumed;
                if remaining == 0 { break; }
            }
            false
        })
    }

}

unsafe impl FrameAllocator<Size4KiB> for BootInfoFrameAllocator {
    /// O(n²) BUGFIX: usable_frames().nth(self.next) regenerates the iterator every call,
    /// causing ~2.1 billion traversals for 256 MiB heap (65536 pages) under QEMU.
    ///
    /// Fix: cursor-based allocation walks memory regions directly, O(num_regions) per call.
    /// Total: ~30 regions × 65536 calls ≈ 2M operations (vs 2.1B before).
    ///
    /// Removed usable_frames() helper — obsolete after this fix.
    fn allocate_frame(&mut self) -> Option<PhysFrame> {
        if self.buddy {
            return crate::memory::allocator::GLOBAL_ALLOCATOR.alloc(0).map(|p| PhysFrame::containing_address(PhysAddr::new(p)));
        }
        'next_candidate: loop {
        let regions = self.memory_map.entries();
        let mut frame_index = 0usize;
        for region in regions.iter().filter(|r| r.type_ == 0) {
            let frames_in_region = (region.length / 4096) as usize;
            if frame_index + frames_in_region > self.next {
                let offset = self.next.saturating_sub(frame_index) as u64;
                let phys_addr = region.base + offset * 4096;
                self.next += 1;
                if self.owned_regions.contains(phys_addr) { continue 'next_candidate; }
                // AP1 diagnostic: record boot-frame allocation for overlap detection.
                // PERF_LOG_NOISE_ABLATION_V1: first 4 lines, then power-of-two summaries
                // (67790 per-event lines dominated serial volume; diag_record + reserve
                // still run every call — logging gated only).
                let n = self.next as u64;
                if n <= 4 {
                    crate::serial_println!("[kernel.mem.boot_frame.alloc] phys={:#x} idx={}",
                        phys_addr, self.next);
                } else if n & (n - 1) == 0 {
                    crate::serial_println!("[perf.noise.summary] name=boot_frame.alloc count={} suppressed={}",
                        n, n - 4);
                }
                crate::memory::allocator::diag_record_boot_frame(phys_addr);
                // AP2 fix: reserve this frame in GLOBAL_ALLOCATOR metadata so the
                // buddy allocator cannot reissue page-table frames as data/DMA buffers.
                unsafe { crate::memory::allocator::GLOBAL_ALLOCATOR.reserve_frame(phys_addr); }
                return Some(PhysFrame::containing_address(PhysAddr::new(phys_addr)));
            }
            frame_index += frames_in_region;
        }
        return None;
        }
    }
}

pub struct GlobalVas {
    pub mapper: OffsetPageTable<'static>,
    pub frame_allocator: BootInfoFrameAllocator,
}

unsafe fn ensure_table(slot: *mut u64, parent_flags: u64, hhdm: u64, alloc: &mut BootInfoFrameAllocator, err: &'static str) -> Result<*mut u64, &'static str> {
    let mut entry = *slot;
    if entry & 1 == 0 {
        let frame = alloc.allocate_frame().ok_or("Out of memory")?.start_address().as_u64();
        core::ptr::write_bytes((frame + hhdm) as *mut u8, 0, 4096);
        entry = frame | parent_flags;
        *slot = entry;
    } else {
        if entry & (1 << 7) != 0 { return Err(err); }
        if entry & parent_flags != parent_flags {
            entry |= parent_flags;
            *slot = entry;
        }
    }
    Ok(((entry & 0x000f_ffff_ffff_f000) + hhdm) as *mut u64)
}

impl GlobalVas {
    /// Maps `[va, va + size)` with `flags` and `pkey` in one pass (2 MiB `PS` PDEs when `large`
    /// and aligned, else 2 MiB PT chunks), avoiding per-page 4-level walks and redundant PKU re-walks.
    fn map_range_batched(&mut self, va: VirtAddr, pa: Option<u64>, size: u64, flags: PageTableFlags, pkey: u8, err: &'static str, large: bool) -> Result<(), &'static str> {
        if size == 0 { return Ok(()); }
        let start = va.as_u64() & !0xFFF;
        let end = ((va.as_u64() + size - 1) & !0xFFF) + 4096;
        let hhdm = self.mapper.phys_offset().as_u64();
        let pml4 = self.mapper.level_4_table_mut() as *mut PageTable as *mut u64;
        let parent_flags = (PageTableFlags::PRESENT | PageTableFlags::WRITABLE | (flags & PageTableFlags::USER_ACCESSIBLE)).bits();
        let leaf_bits = flags.bits() | ((pkey as u64 & 0xF) << 59);
        let mut cur_va = start;
        let mut phys = pa.map(|p| p & !0xFFF);

        while cur_va < end {
            let pml4_i = ((cur_va >> 39) & 0x1FF) as usize;
            let pdpt_i = ((cur_va >> 30) & 0x1FF) as usize;
            let pd_i = ((cur_va >> 21) & 0x1FF) as usize;
            if large && (cur_va & 0x1F_FFFF) == 0 && phys.is_some_and(|p| p & 0x1F_FFFF == 0) && cur_va + (2 << 20) <= end {
                unsafe {
                    let pdpt = ensure_table(pml4.add(pml4_i), parent_flags, hhdm, &mut self.frame_allocator, err)?;
                    let pd = ensure_table(pdpt.add(pdpt_i), parent_flags, hhdm, &mut self.frame_allocator, err)?;
                    let slot = pd.add(pd_i);
                    if *slot & 1 != 0 { return Err(err); }
                    let p = phys.as_mut().unwrap();
                    *slot = *p | leaf_bits | PageTableFlags::HUGE_PAGE.bits();
                    *p += 2 << 20;
                }
                cur_va += 2 << 20;
                continue;
            }
            let next_2m = ((cur_va >> 21) + 1) << 21;
            let block_end = end.min(next_2m);
            let pt_start = ((cur_va >> 12) & 0x1FF) as usize;
            let pt_count = ((block_end - cur_va) >> 12) as usize;

            unsafe {
                let pdpt = ensure_table(pml4.add(pml4_i), parent_flags, hhdm, &mut self.frame_allocator, err)?;
                let pd = ensure_table(pdpt.add(pdpt_i), parent_flags, hhdm, &mut self.frame_allocator, err)?;
                let pt = ensure_table(pd.add(pd_i), parent_flags, hhdm, &mut self.frame_allocator, err)?;
                for i in pt_start..pt_start + pt_count {
                    let slot = pt.add(i);
                    if *slot & 1 != 0 { return Err(err); }
                    let frame = match &mut phys {
                        Some(p) => { let cur = *p; *p += 4096; cur }
                        None => self.frame_allocator.allocate_frame().ok_or("Out of memory")?.start_address().as_u64(),
                    };
                    *slot = frame | leaf_bits;
                }
            }
            cur_va = block_end;
        }

        let pages = (end - start) >> 12;
        if pages <= 8 || flags.contains(PageTableFlags::GLOBAL) {
            for page_va in (start..end).step_by(4096) {
                x86_64::instructions::tlb::flush(VirtAddr::new(page_va));
            }
        } else {
            crate::views::invalidate(u64::MAX);
        }
        crate::views::mapped(va.as_u64(), size);
        Ok(())
    }

    pub fn map_pku_range(&mut self, va: VirtAddr, size: u64, flags: PageTableFlags, pkey: u8) -> Result<(), &'static str> {
        self.map_range_batched(va, None, size, flags, pkey, "Mapping failed", false)
    }

    pub fn map_physical_range(&mut self, va: VirtAddr, pa: u64, size: u64, flags: PageTableFlags, pkey: u8) -> Result<(), &'static str> {
        self.map_range_batched(va, Some(pa), size, flags, pkey, "FB map failed", false)
    }

    pub fn map_physical_range_2m(&mut self, va: VirtAddr, pa: u64, size: u64, flags: PageTableFlags, pkey: u8) -> Result<(), &'static str> {
        self.map_range_batched(va, Some(pa), size, flags, pkey, "FB map failed", true)
    }
}

lazy_static! {
    pub static ref GLOBAL_VAS: Mutex<Option<GlobalVas>> = Mutex::new(None);
}

pub fn init(memmap: &'static limine::request::MemmapResponse, hhdm_offset: u64) {
    crate::serial_println!("allocator.init.begin");
    let level_4_table = unsafe { active_level_4_table(VirtAddr::new(hhdm_offset)) };
    let mut mapper = unsafe { OffsetPageTable::new(level_4_table, VirtAddr::new(hhdm_offset)) };
    let mut frame_allocator = unsafe { BootInfoFrameAllocator::new(memmap) };
    // The last start's stop record lives in these pages: no allocator may hand them out
    // before the crash log has read them, nor after.
    let pstore = crate::crash_log::pstore_usable(memmap).then_some(crate::boot_frame_reservations::Range {
        start: crate::crash_log::PSTORE_PHYS, end: crate::crash_log::PSTORE_PHYS + crate::crash_log::PSTORE_BYTES });
    if let Some(r) = pstore {
        frame_allocator.reserve_boot_region(r.start, r.end - r.start).expect("BOOT_PSTORE_RESERVE");
    }

    // Initialize the Rust heap (linked_list_allocator). Must happen before any Box/Vec.
    // frame_allocator.next advances past the heap pages, so GLOBAL_VAS gets a valid cursor.
    allocator::init_heap(&mut mapper, &mut frame_allocator)
        .unwrap_or_else(|_| {
            loop { core::hint::spin_loop(); }
        });

    let entries = memmap.entries();
    crate::serial_println!("allocator.memory_regions.count={}", entries.len());

    // AP1 diagnostic: log all memory map entries
    for entry in entries.iter() {
        let kind = match entry.type_ {
            0 => "usable",
            1 => "reserved",
            2 => "acpi_reclaimable",
            3 => "acpi_nvs",
            4 => "bad_memory",
            5 => "bootloader_reclaimable",
            6 => "kernel_and_modules",
            7 => "framebuffer",
            _ => "unknown",
        };
        crate::serial_println!("[kernel.mem.boot_frame.region] start={:#x} end={:#x} kind={}",
            entry.base, entry.base + entry.length, kind);
    }

    // Size metadata against highest *usable* physical address only.
    // Including non-usable high regions can over-allocate metadata and prevent allocator bootstrap.
    let mut max_usable_phys_addr = 0u64;
    for entry in entries.iter().filter(|e| e.type_ == 0) {
        let end = entry.base + entry.length;
        if end > max_usable_phys_addr {
            max_usable_phys_addr = end;
        }
    }
    let total_pages = (max_usable_phys_addr + 4095) / 4096;
    let metadata_bytes = total_pages * core::mem::size_of::<crate::memory::allocator::PageMetadata>() as u64;
    let metadata_pages = (metadata_bytes + 4095) / 4096;

    // Seed GLOBAL_ALLOCATOR (LockFreeBuddyAllocator) with remaining usable physical regions.
    // Use the actual BootInfoFrameAllocator cursor (frame_allocator.next), not a
    // HEAP_SIZE estimate, because init_heap may have allocated page-table frames via
    // mapper.map_to() that heap_pages didn't account for.  Using the accurate cursor
    // prevents GLOBAL_ALLOCATOR from receiving physical frames already handed out by
    // the boot frame allocator.
    let consumed_by_init = frame_allocator.next as u64;
    crate::serial_println!("[kernel.mem.global.skip.consumed_by_init] frames={}", consumed_by_init);
    let mut plan = crate::boot_frame_reservations::BootstrapPlanner::new(
        consumed_by_init, metadata_pages * 4096);
    let mut pending_regions = alloc::vec::Vec::new();
    for entry in entries.iter().filter(|e| e.type_ == 0) {
        let whole = crate::boot_frame_reservations::Range { start: entry.base, end: entry.base + entry.length };
        // The kept-stop pages split their region: neither the buddy nor the metadata
        // may land on them, though the boot allocator counted them as it walked.
        let pieces = match pstore {
            Some(p) if p.overlaps(whole) => [(whole.start, p.start - whole.start, false), (p.start, p.end - p.start, true), (p.end, whole.end - p.end, false)],
            _ => [(whole.start, whole.end - whole.start, false), (0, 0, false), (0, 0, false)],
        };
        for (base, length, kept) in pieces {
            if length == 0 { continue; }
            if kept { plan.skip(length); continue; }
            if let Some(free) = plan.region(base, length).expect("BOOT_MEMORY_PLAN_INVALID") {
                pending_regions.push(free);
            }
        }
    }
    let metadata = plan.metadata.expect("BOOT_ALLOCATOR_METADATA_UNAVAILABLE");
    // Physical placement may be in a later region. Protect the actual interval,
    // never an equivalent page count from the current frame-allocator cursor.
    frame_allocator.reserve_boot_region(metadata.start, metadata.end - metadata.start)
        .expect("BOOT_METADATA_OWNERSHIP_COLLISION");
    crate::serial_println!("[kernel.mem.global.metadata.carve] phys={:#x} size={} pages={} totals={}",
        metadata.start, metadata.end - metadata.start, metadata_pages, total_pages);
    unsafe {
        crate::memory::allocator::GLOBAL_ALLOCATOR.init_metadata(hhdm_offset + metadata.start, total_pages);
    }
    // Regions preceding the metadata placement also wait for initialization;
    // otherwise zeroing metadata would erase their published free-list heads.
    for free in pending_regions {
        unsafe { crate::memory::allocator::GLOBAL_ALLOCATOR.add_memory_region(free.start, free.end - free.start); }
    }
    // AP2 safety net: reserve every frame BootInfoFrameAllocator has consumed so far
    // in GLOBAL_ALLOCATOR metadata.  The buddy allocator pop functions lazily skip
    // entries with state!=0, so this prevents reissue of page-table and heap frames.
    let consumed_total = frame_allocator.next as u64;
    unsafe {
        crate::memory::allocator::GLOBAL_ALLOCATOR.reserve_page_range(0, consumed_total);
    }

    let usable_frames_total = crate::memory::allocator::debug_global_free_frames();
    crate::serial_println!("allocator.usable_frames.total={}", usable_frames_total);
    crate::serial_println!("allocator.init.done");

    frame_allocator.buddy = true;
    *GLOBAL_VAS.lock() = Some(GlobalVas { mapper, frame_allocator });
    crate::memory::kheap::prepare_growth();
}

pub unsafe fn active_level_4_table(physical_memory_offset: VirtAddr) -> &'static mut PageTable {
    use x86_64::registers::control::Cr3;
    let (level_4_table_frame, _) = Cr3::read();
    let phys = level_4_table_frame.start_address();
    let virt = physical_memory_offset + phys.as_u64();
    let page_table_ptr: *mut PageTable = virt.as_mut_ptr();
    &mut *page_table_ptr
}


pub fn read_pte_flags(va: VirtAddr) -> Result<u64, &'static str> {
    use x86_64::registers::control::Cr3;
    let hhdm = crate::HHDM_REQUEST
        .response()
        .ok_or("HHDM missing")?
        .offset;

    let (cr3_frame, _) = Cr3::read();
    let pml4 = (cr3_frame.start_address().as_u64() + hhdm) as *const u64;

    let pml4_i = ((va.as_u64() >> 39) & 0x1ff) as usize;
    let pdpt_i = ((va.as_u64() >> 30) & 0x1ff) as usize;
    let pd_i = ((va.as_u64() >> 21) & 0x1ff) as usize;
    let pt_i = ((va.as_u64() >> 12) & 0x1ff) as usize;

    unsafe {
        let pml4e = *pml4.add(pml4_i);
        if (pml4e & 1) == 0 {
            return Err("pml4e not present");
        }
        let pdpt = ((pml4e & 0x000f_ffff_ffff_f000) + hhdm) as *const u64;
        let pdpte = *pdpt.add(pdpt_i);
        if (pdpte & 1) == 0 {
            return Err("pdpte not present");
        }
        if (pdpte & (1 << 7)) != 0 {
            return Ok(pdpte);
        }
        let pd = ((pdpte & 0x000f_ffff_ffff_f000) + hhdm) as *const u64;
        let pde = *pd.add(pd_i);
        if (pde & 1) == 0 {
            return Err("pde not present");
        }
        if (pde & (1 << 7)) != 0 {
            return Ok(pde);
        }
        let pt = ((pde & 0x000f_ffff_ffff_f000) + hhdm) as *const u64;
        let pte = *pt.add(pt_i);
        if (pte & 1) == 0 {
            return Err("pte not present");
        }
        // User and write hold only where every level grants them, as the CPU sees it:
        // a closed span (`program_tenancy`) leaves its leaves set.
        Ok(pte & (pml4e & pdpte & pde | !0b110))
    }
}

