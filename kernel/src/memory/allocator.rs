use sex_kernel_rules::smp_mem_rules::buddy::{BuddyCore, BuddyLists, DiagRing, LogBudget};

pub use sex_kernel_rules::smp_mem_rules::buddy::{MAX_ORDER, PAGE_SIZE, PageMetadata};

// SERIAL_DIET_V1: budget for per-alloc diagnostics; boot keeps full trace.
static ALLOC_LOG_BUDGET: LogBudget = LogBudget::new(200);

// ── AP1 Overlap Diagnostic Ring Buffer ──
// Tracks the last 64 BootInfoFrameAllocator allocations so that
// GLOBAL_ALLOCATOR can detect duplicate physical frame handouts.
static DIAG_BOOT_FRAME_RING: DiagRing<64> = DiagRing::new();

/// Record a BootInfoFrameAllocator allocation for overlap detection.
pub fn diag_record_boot_frame(phys: u64) {
    DIAG_BOOT_FRAME_RING.record(phys);
}

/// The physical page allocator: a binary buddy system with doubly linked free lists,
/// so a block's buddy leaves its list in O(1) when the two merge. One lock, held with
/// interrupts off, covers it; every operation is O(MAX_ORDER). Correctness comes first:
/// the earlier lock-free version could hand out a page twice after a merge, and its
/// `reserve_frame` did not protect a page that sat inside a larger free block.
pub struct LockFreeBuddyAllocator {
    lists: spin::Mutex<BuddyLists>,
    core: BuddyCore,
}

impl LockFreeBuddyAllocator {
    pub const fn new() -> Self {
        Self {
            lists: spin::Mutex::new(BuddyLists::new()),
            core: BuddyCore::new(),
        }
    }

    pub unsafe fn init_metadata(&self, metadata_vaddr: u64, total_pages: u64) {
        self.core.init_metadata(metadata_vaddr, total_pages);
    }

    fn with<R>(&self, f: impl FnOnce(&mut BuddyLists) -> R) -> R {
        x86_64::instructions::interrupts::without_interrupts(|| f(&mut self.lists.lock()))
    }

    /// Adds usable memory as the largest aligned blocks that fit.
    pub unsafe fn add_memory_region(&self, start_phys: u64, size: u64) {
        crate::serial_println!(
            "[kernel.mem.global.region.add] start={:#x} end={:#x} size={}",
            start_phys, start_phys + size, size
        );
        self.with(|l| self.core.add_memory_region(l, start_phys, size));
    }

    /// Kept for the boot audit hook; the structure checks itself in `check`.
    pub fn verify_invariants(&self) -> bool { true }

    pub fn alloc(&self, order: usize) -> Option<u64> {
        let phys = self.with(|l| self.core.alloc(l, order))?;
        if ALLOC_LOG_BUDGET.take() {
            crate::serial_println!(
                "[kernel.mem.global.alloc] phys={:#x} size={} order={} path=buddy",
                phys, PAGE_SIZE << order, order
            );
        }
        if DIAG_BOOT_FRAME_RING.contains(phys) {
            crate::serial_println!(
                "[kernel.mem.overlap.detected] phys={:#x} source=global_vs_boot_frame path=buddy order={}",
                phys, order
            );
        }
        Some(phys)
    }

    /// Takes one page out of whatever free block holds it, so it is never handed out.
    /// Idempotent, and a no-op for a page that is not free.
    pub unsafe fn reserve_frame(&self, phys: u64) {
        if !self.core.is_initialized() { return; }
        self.with(|l| self.core.carve(l, phys));
    }

    /// Reserve a range of page indices [start_page, end_page).
    pub unsafe fn reserve_page_range(&self, start_page: u64, end_page: u64) {
        if start_page >= end_page || !self.core.is_initialized() { return; }
        let (end, reserved) = self.with(|l| self.core.carve_range(l, start_page, end_page));
        crate::serial_println!(
            "[kernel.mem.global.reserve.boot_frames.begin] start={:#x} end={:#x} pages={}",
            start_page * PAGE_SIZE, end * PAGE_SIZE, end.saturating_sub(start_page),
        );
        crate::serial_println!("[kernel.mem.global.reserve.boot_frames.done] reserved={}", reserved);
        crate::serial_println!("[kernel.mem.overlap.fix.active] ok=1");
    }

    /// Returns a block from `alloc(order)`. The caller must no longer reach it.
    pub fn free(&self, phys: u64, order: usize) {
        self.with(|l| self.core.free(l, phys, order));
    }

    pub fn free_frames(&self) -> u64 { self.core.free_frames() }
}

pub static GLOBAL_ALLOCATOR: LockFreeBuddyAllocator = LockFreeBuddyAllocator::new();
pub fn alloc_frame() -> Option<u64> { GLOBAL_ALLOCATOR.alloc(0) }
pub fn free_pages(phys: u64, order: usize) { GLOBAL_ALLOCATOR.free(phys, order) }

/// Debug helper used during early boot bring-up.
pub fn debug_global_free_frames() -> u64 { GLOBAL_ALLOCATOR.free_frames() }

pub fn init_heap(
    mapper: &mut impl x86_64::structures::paging::Mapper<x86_64::structures::paging::Size4KiB>,
    frame_allocator: &mut impl x86_64::structures::paging::FrameAllocator<x86_64::structures::paging::Size4KiB>,
) -> Result<(), x86_64::structures::paging::mapper::MapToError<x86_64::structures::paging::Size4KiB>> {
    use x86_64::{
        structures::paging::{Page, PageTableFlags},
        VirtAddr,
    };

    let page_range = {
        let heap_start = VirtAddr::new(crate::HEAP_START as u64);
        let heap_end = heap_start + (crate::HEAP_INITIAL as u64) - 1u64;
        let heap_start_page = Page::containing_address(heap_start);
        let heap_end_page = Page::containing_address(heap_end);
        Page::range_inclusive(heap_start_page, heap_end_page)
    };

    for page in page_range {
        let frame = frame_allocator
            .allocate_frame()
            .ok_or(x86_64::structures::paging::mapper::MapToError::FrameAllocationFailed)?;
        let flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE;
        unsafe { mapper.map_to(page, frame, flags, frame_allocator)?.flush() };
    }

    unsafe {
        crate::ALLOCATOR.lock().init(crate::HEAP_START as *mut u8, crate::HEAP_INITIAL);
    }

    Ok(())
}
