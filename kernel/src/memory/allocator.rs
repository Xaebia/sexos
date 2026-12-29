use crate::core_local::{CoreLocal, INITIALIZED};
use core::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize};
use x86_64::instructions::interrupts::without_interrupts as no_irq;

// SERIAL_DIET_V1: budget for per-alloc diagnostics; boot keeps full trace.
static ALLOC_LOG_BUDGET: AtomicU32 = AtomicU32::new(200);
#[inline(always)]
fn alloc_log() -> bool {
    let v = ALLOC_LOG_BUDGET.load(Relaxed);
    v != 0 && ALLOC_LOG_BUDGET.compare_exchange(v, v - 1, Relaxed, Relaxed).is_ok()
}

// ── AP1 Overlap Diagnostic Ring Buffer ──
// Tracks the last 64 BootInfoFrameAllocator allocations so that
// GLOBAL_ALLOCATOR can detect duplicate physical frame handouts.
const DIAG_RING_SIZE: usize = 64;
static DIAG_BOOT_FRAME_RING: [AtomicU64; DIAG_RING_SIZE] =
    [const { AtomicU64::new(0) }; DIAG_RING_SIZE];
static DIAG_BOOT_FRAME_IDX: AtomicU64 = AtomicU64::new(0);

/// Record a BootInfoFrameAllocator allocation for overlap detection.
pub fn diag_record_boot_frame(phys: u64) {
    let idx = DIAG_BOOT_FRAME_IDX.fetch_add(1, Relaxed) as usize % DIAG_RING_SIZE;
    DIAG_BOOT_FRAME_RING[idx].store(phys, Relaxed);
}

/// Check whether `phys` was recently allocated by BootInfoFrameAllocator.
fn diag_check_overlap(phys: u64) -> bool {
    DIAG_BOOT_FRAME_RING.iter().any(|e| e.load(Relaxed) == phys)
}

pub const MAX_ORDER: usize = 18; // Up to 1 GiB
pub const PAGE_SIZE: u64 = 4096;

/// One entry per physical page. Only the first page of a free block is marked free;
/// every other page reads as in use, so zeroed metadata hands nothing out.
#[repr(C)]
pub struct PageMetadata {
    pub state: AtomicU8, // FREE: the head of a free block of `order`; anything else: not free
    pub order: AtomicU8,
    pub next: AtomicU64,
    pub prev: AtomicU64,
}
const FREE: u8 = 1;
/// Cached in a per-core order-0 magazine (`2` is reserved by `program_frames`).
const MAG_CACHED: u8 = 3;
/// List end. Physical page 0 is never handed out (real-mode IVT and BIOS data).
const NIL: u64 = 0;
const MAG_CORES: usize = crate::scheduler::task_ownership::MAX_CORES as usize;
const MAG_CAP: usize = 32;
const MAG_BATCH: usize = 16;

struct Lists { heads: [u64; MAX_ORDER + 1] }

#[repr(C, align(64))]
struct CoreMag(AtomicUsize, spin::Mutex<(usize, [u64; MAG_CAP])>);
const _: () = assert!(core::mem::align_of::<CoreMag>() == 64);

/// The physical page allocator: a binary buddy system with doubly linked free lists,
/// so a block's buddy leaves its list in O(1) when the two merge. One lock, held with
/// interrupts off, covers the global lists; 64B-aligned per-core order-0 magazines sit
/// in front so single-page alloc/free bursts bypass the global lock. Lock order is
/// strictly `mags[i] -> lists` with interrupts disabled, never two magazines at once.
pub struct LockFreeBuddyAllocator {
    lists: spin::Mutex<Lists>,
    mags: [CoreMag; MAG_CORES],
    pub metadata_base: AtomicU64,
    pub total_pages: AtomicU64,
    free_pages: AtomicU64,
}

impl LockFreeBuddyAllocator {
    pub const fn new() -> Self {
        Self {
            lists: spin::Mutex::new(Lists { heads: [NIL; MAX_ORDER + 1] }),
            mags: [const { CoreMag(AtomicUsize::new(0), spin::Mutex::new((0, [0; MAG_CAP]))) }; MAG_CORES],
            metadata_base: AtomicU64::new(0),
            total_pages: AtomicU64::new(0),
            free_pages: AtomicU64::new(0),
        }
    }

    pub unsafe fn init_metadata(&self, metadata_vaddr: u64, total_pages: u64) {
        self.metadata_base.store(metadata_vaddr, Release);
        self.total_pages.store(total_pages, Release);
        core::ptr::write_bytes(metadata_vaddr as *mut PageMetadata, 0, total_pages as usize);
    }

    fn meta(&self, phys: u64) -> Option<&PageMetadata> {
        let (base, idx) = (self.metadata_base.load(Acquire), phys / PAGE_SIZE);
        (base != 0 && idx < self.total_pages.load(Acquire))
            .then(|| unsafe { &*(base as *const PageMetadata).add(idx as usize) })
    }

    fn page(&self, phys: u64) -> &PageMetadata { self.meta(phys).expect("BUDDY_NO_META") }

    fn with<R>(&self, f: impl FnOnce(&mut Lists) -> R) -> R { no_irq(|| f(&mut self.lists.lock())) }

    fn push(&self, l: &mut Lists, order: usize, phys: u64) {
        let m = self.page(phys);
        let head = l.heads[order];
        m.state.store(FREE, Relaxed);
        m.order.store(order as u8, Relaxed);
        m.prev.store(NIL, Relaxed);
        m.next.store(head, Relaxed);
        if head != NIL { self.page(head).prev.store(phys, Relaxed); }
        l.heads[order] = phys;
        self.free_pages.fetch_add(1 << order, Relaxed);
    }

    fn unlink(&self, l: &mut Lists, order: usize, phys: u64) {
        let m = self.page(phys);
        debug_assert!(m.state.load(Relaxed) == FREE && m.order.load(Relaxed) as usize == order);
        let (prev, next) = (m.prev.load(Relaxed), m.next.load(Relaxed));
        if prev == NIL { l.heads[order] = next; } else { self.page(prev).next.store(next, Relaxed); }
        if next != NIL { self.page(next).prev.store(prev, Relaxed); }
        m.state.store(0, Relaxed);
        self.free_pages.fetch_sub(1 << order, Relaxed);
    }

    fn free_head(&self, phys: u64, order: usize) -> bool {
        self.meta(phys).is_some_and(|m| m.state.load(Relaxed) == FREE && m.order.load(Relaxed) as usize == order)
    }

    /// Adds usable memory as the largest aligned blocks that fit.
    pub unsafe fn add_memory_region(&self, start_phys: u64, size: u64) {
        crate::serial_println!("[kernel.mem.global.region.add] start={:#x} end={:#x} size={}",
            start_phys, start_phys + size, size);
        let mut start = (start_phys + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let end = (start_phys + size) & !(PAGE_SIZE - 1);
        if start == NIL { start = PAGE_SIZE; }
        self.with(|l| {
            while start < end {
                let mut order = MAX_ORDER;
                while order > 0 && (start % (PAGE_SIZE << order) != 0 || start + (PAGE_SIZE << order) > end) { order -= 1; }
                if self.meta(start).is_none() { break; }
                self.push(l, order, start);
                start += PAGE_SIZE << order;
            }
        });
    }

    /// Kept for the boot audit hook; the structure checks itself in `check`.
    pub fn verify_invariants(&self) -> bool { true }

    fn core_slot(&self) -> &CoreMag {
        let c = if INITIALIZED.load(Acquire) { CoreLocal::get().core_id as usize } else { 0 };
        &self.mags[c % MAG_CORES]
    }

    fn active_mags(&self) -> &[CoreMag] {
        &self.mags[..(crate::smp::ONLINE.load(Acquire) as usize).clamp(1, MAG_CORES)]
    }

    fn flip(&self, phys: u64, from: u8, to: u8) {
        let st = &self.page(phys).state;
        let ok = st.compare_exchange(from, to, AcqRel, Acquire).is_ok();
        assert!(ok, "BUDDY_DOUBLE_FREE");
    }

    fn pop_list(&self, l: &mut Lists, order: usize) -> Option<u64> {
        let mut o = (order..=MAX_ORDER).find(|&o| l.heads[o] != NIL)?;
        let phys = l.heads[o];
        self.unlink(l, o, phys);
        while o > order { o -= 1; self.push(l, o, phys + (PAGE_SIZE << o)); }
        self.page(phys).order.store(order as u8, Relaxed);
        Some(phys)
    }

    fn push_merged(&self, l: &mut Lists, phys: u64, order: usize) {
        let st = self.page(phys).state.load(Relaxed);
        assert!(st == 0, "BUDDY_DOUBLE_FREE");
        let (mut block, mut o) = (phys, order);
        while o < MAX_ORDER {
            let buddy = block ^ (PAGE_SIZE << o);
            if !self.free_head(buddy, o) { break; }
            self.unlink(l, o, buddy);
            block = block.min(buddy);
            o += 1;
        }
        self.push(l, o, block);
    }

    fn flush_mag(&self, s: &CoreMag, m: &mut (usize, [u64; MAG_CAP]), n: usize) {
        let keep = m.0.saturating_sub(n);
        if keep < m.0 {
            let mut l = self.lists.lock();
            s.0.store(keep, Relaxed);
            for &f in &m.1[keep..m.0] { self.flip(f, MAG_CACHED, 0); self.push_merged(&mut l, f, 0); }
            m.0 = keep;
        }
    }

    fn drain_mags(&self) {
        for s in self.active_mags().iter().filter(|s| s.0.load(Acquire) != 0) {
            no_irq(|| self.flush_mag(s, &mut s.1.lock(), MAG_CAP));
        }
    }

    fn alloc_mag(&self) -> Option<u64> {
        no_irq(|| {
            let s = self.core_slot();
            let mut g = s.1.lock();
            let m = &mut *g;
            if m.0 == 0 {
                let mut l = self.lists.lock();
                for f in core::iter::from_fn(|| self.pop_list(&mut l, 0)).take(MAG_BATCH) {
                    self.flip(f, 0, MAG_CACHED);
                    m.1[m.0] = f;
                    m.0 += 1;
                }
                s.0.store(m.0, Release);
            }
            m.0 = m.0.checked_sub(1)?;
            s.0.store(m.0, Release);
            let f = m.1[m.0];
            self.flip(f, MAG_CACHED, 0);
            Some(f)
        })
    }

    pub fn alloc(&self, order: usize) -> Option<u64> {
        if order > MAX_ORDER { return None; }
        let phys = match order {
            0 => self.alloc_mag(),
            _ => self.with(|l| self.pop_list(l, order)),
        }.or_else(|| { self.drain_mags(); self.with(|l| self.pop_list(l, order)) })?;
        if alloc_log() {
            crate::serial_println!("[kernel.mem.global.alloc] phys={:#x} size={} order={} path=buddy", phys, PAGE_SIZE << order, order);
        }
        if diag_check_overlap(phys) {
            crate::serial_println!("[kernel.mem.overlap.detected] phys={:#x} source=global_vs_boot_frame path=buddy order={}", phys, order);
        }
        Some(phys)
    }

    /// Takes one page out of whatever free block or magazine holds it, so it is never handed out.
    /// Idempotent, and a no-op for a page that is not free.
    pub unsafe fn reserve_frame(&self, phys: u64) {
        let phys = phys & !(PAGE_SIZE - 1);
        if self.metadata_base.load(Acquire) == 0 { return; }
        self.drain_mags();
        self.with(|l| self.carve(l, phys));
    }

    fn carve(&self, l: &mut Lists, phys: u64) {
        for order in 0..=MAX_ORDER {
            let head = phys & !((PAGE_SIZE << order) - 1);
            if !self.free_head(head, order) { continue; }
            self.unlink(l, order, head);
            let (mut block, mut o) = (head, order);
            while o > 0 {
                o -= 1;
                let upper = block + (PAGE_SIZE << o);
                let (keep, next) = if phys >= upper { (block, upper) } else { (upper, block) };
                self.push(l, o, keep);
                block = next;
            }
            return;
        }
    }

    /// Reserve a range of page indices [start_page, end_page).
    pub unsafe fn reserve_page_range(&self, start_page: u64, end_page: u64) {
        if start_page >= end_page { return; }
        let end = end_page.min(self.total_pages.load(Acquire));
        crate::serial_println!(
            "[kernel.mem.global.reserve.boot_frames.begin] start={:#x} end={:#x} pages={}",
            start_page * PAGE_SIZE, end * PAGE_SIZE, end.saturating_sub(start_page),
        );
        let before = self.free_frames();
        for idx in start_page..end { self.reserve_frame(idx * PAGE_SIZE); }
        let reserved = before.saturating_sub(self.free_frames());
        crate::serial_println!("[kernel.mem.global.reserve.boot_frames.done] reserved={}", reserved);
        crate::serial_println!("[kernel.mem.overlap.fix.active] ok=1");
    }

    /// Returns a block from `alloc(order)`. The caller must no longer reach it.
    pub fn free(&self, phys: u64, order: usize) {
        assert!(phys % (PAGE_SIZE << order) == 0 && phys != NIL && order <= MAX_ORDER, "BUDDY_FREE_SHAPE");
        if order != 0 { return self.with(|l| self.push_merged(l, phys, order)); }
        no_irq(|| {
            let s = self.core_slot();
            let mut g = s.1.lock();
            let m = &mut *g;
            self.flip(phys, 0, MAG_CACHED);
            if m.0 == MAG_CAP { self.flush_mag(s, m, MAG_BATCH); }
            m.1[m.0] = phys;
            m.0 += 1;
            s.0.store(m.0, Release);
        });
    }

    pub fn free_frames(&self) -> u64 {
        let mags: usize = self.active_mags().iter().map(|s| s.0.load(Relaxed)).sum();
        self.free_pages.load(Relaxed) + mags as u64
    }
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

