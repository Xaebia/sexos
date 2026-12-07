use x86_64::{PhysAddr, VirtAddr, structures::paging::{PageTable, OffsetPageTable, PageTableFlags, FrameAllocator, Size4KiB, PhysFrame}};
use crate::pku;
use super::allocator;
use spin::Mutex;
use lazy_static::lazy_static;
use sex_kernel_rules::smp_mem_rules::mem_manager as mem_rules;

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
        let consumed = self.next as u64;
        let regions = self.memory_map.entries();
        self.owned_regions.reserve(physical, length, |range| {
            mem_rules::consumed_prefix_overlaps(
                consumed,
                regions.iter().filter(|r| r.type_ == 0).map(|r| (r.base, r.length)),
                range.start,
                range.end,
            )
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
        let regions = self.memory_map.entries();
        let phys_addr = mem_rules::next_boot_frame(
            &mut self.next,
            regions.iter().filter(|r| r.type_ == 0).map(|r| (r.base, r.length)),
            |phys| self.owned_regions.contains(phys),
        )?;
        // AP1 diagnostic: record boot-frame allocation for overlap detection.
        // PERF_LOG_NOISE_ABLATION_V1: first 4 lines, then power-of-two summaries
        // (67790 per-event lines dominated serial volume; diag_record + reserve
        // still run every call — logging gated only).
        let n = self.next as u64;
        match mem_rules::boot_frame_log_kind(n) {
            mem_rules::BootFrameLog::FirstFour => {
                crate::serial_println!("[kernel.mem.boot_frame.alloc] phys={:#x} idx={}", phys_addr, self.next);
            }
            mem_rules::BootFrameLog::PowerOfTwoSummary => {
                crate::serial_println!("[perf.noise.summary] name=boot_frame.alloc count={} suppressed={}", n, n - 4);
            }
            mem_rules::BootFrameLog::Quiet => {}
        }
        crate::memory::allocator::diag_record_boot_frame(phys_addr);
        // AP2 fix: reserve this frame in GLOBAL_ALLOCATOR metadata so the
        // buddy allocator cannot reissue page-table frames as data/DMA buffers.
        unsafe { crate::memory::allocator::GLOBAL_ALLOCATOR.reserve_frame(phys_addr); }
        Some(PhysFrame::containing_address(PhysAddr::new(phys_addr)))
    }
}

pub struct GlobalVas {
    pub mapper: OffsetPageTable<'static>,
    pub frame_allocator: BootInfoFrameAllocator,
}

impl GlobalVas {
    fn map_range(
        &mut self,
        va: VirtAddr,
        size: u64,
        flags: PageTableFlags,
        pkey: u8,
        err: &'static str,
        mut next_frame: impl FnMut(&mut BootInfoFrameAllocator) -> Result<PhysFrame, &'static str>,
    ) -> Result<(), &'static str> {
        use x86_64::structures::paging::{Mapper, Page};
        let start_page = Page::<Size4KiB>::containing_address(va);
        let end_page = Page::<Size4KiB>::containing_address(va + size - 1u64);
        for page in Page::range_inclusive(start_page, end_page) {
            let frame = next_frame(&mut self.frame_allocator)?;
            unsafe {
                self.mapper.map_to(page, frame, flags, &mut self.frame_allocator)
                    .map_err(|_| err)?.flush();
                pku::tag_virtual_address(page.start_address().as_u64(), pkey);
            }
        }
        crate::views::mapped(va.as_u64(), size);
        Ok(())
    }

    pub fn map_pku_range(&mut self, va: VirtAddr, size: u64, flags: PageTableFlags, pkey: u8) -> Result<(), &'static str> {
        self.map_range(va, size, flags, pkey, "Mapping failed", |fa| {
            fa.allocate_frame().ok_or("Out of memory")
        })
    }

    pub fn map_physical_range(&mut self, va: VirtAddr, pa: u64, size: u64, flags: PageTableFlags, pkey: u8) -> Result<(), &'static str> {
        let mut phys = pa & !0xFFF;
        self.map_range(va, size, flags, pkey, "FB map failed", |_| {
            let frame = PhysFrame::containing_address(PhysAddr::new(phys));
            phys += 4096;
            Ok(frame)
        })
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
        let kind = mem_rules::memmap_kind_name(entry.type_);
        crate::serial_println!("[kernel.mem.boot_frame.region] start={:#x} end={:#x} kind={}",
            entry.base, entry.base + entry.length, kind);
    }

    // Size metadata against highest *usable* physical address only.
    // Including non-usable high regions can over-allocate metadata and prevent allocator bootstrap.
    let (total_pages, metadata_pages) = mem_rules::metadata_sizing(
        entries.iter().filter(|e| e.type_ == 0).map(|e| (e.base, e.length)),
        core::mem::size_of::<crate::memory::allocator::PageMetadata>() as u64,
    );

    // Seed GLOBAL_ALLOCATOR (LockFreeBuddyAllocator) with remaining usable physical regions.
    // Use the actual BootInfoFrameAllocator cursor (frame_allocator.next), not a
    // HEAP_SIZE estimate, because init_heap may have allocated page-table frames via
    // mapper.map_to() that heap_pages didn't account for.  Using the accurate cursor
    // prevents GLOBAL_ALLOCATOR from receiving physical frames already handed out by
    // the boot frame allocator.
    let consumed_by_init = frame_allocator.next as u64;
    crate::serial_println!("[kernel.mem.global.skip.consumed_by_init] frames={}", consumed_by_init);
    // The kept-stop pages split their region: neither the buddy nor the metadata
    // may land on them, though the boot allocator counted them as it walked.
    let mut pending_regions = alloc::vec::Vec::new();
    let metadata = mem_rules::plan_bootstrap_regions(
        entries.iter().filter(|e| e.type_ == 0).map(|e| (e.base, e.length)),
        consumed_by_init,
        metadata_pages * 4096,
        pstore.map(|p| (p.start, p.end)),
        |free| pending_regions.push(free),
    )
    .expect("BOOT_MEMORY_PLAN_INVALID");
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
    let hhdm = crate::HHDM_REQUEST.response().ok_or("HHDM missing")?.offset;
    let (cr3_frame, _) = Cr3::read();
    // User and write hold only where every level grants them, as the CPU sees it:
    // a closed span (`program_tenancy`) leaves its leaves set.
    mem_rules::walk_pte_flags(va.as_u64(), cr3_frame.start_address().as_u64(), |table_phys, idx| unsafe {
        *((table_phys + hhdm) as *const u64).add(idx)
    })
}

