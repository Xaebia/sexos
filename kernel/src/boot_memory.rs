// SPDX-License-Identifier: GPL-3.0-only
//! BOOT_DAG bootstrap reservation and immutable region genesis.
//! Runtime resolution never calls these allocator/mapping mechanisms. Sext's
//! bounded paging pool and page-table infrastructure are constructed here too.

use crate::capability::{CapabilityData, ProtectionDomain};
use crate::ipc::{BootPhase, DOMAIN_REGISTRY};
use sex_kernel_rules::boot_memory_plan as plan;
use sex_pdx::memory_region::{RegionGrant, QUERY_VIEW, READ, WRITE};
use x86_64::{structures::paging::PageTableFlags, VirtAddr};

const RW: u8 = QUERY_VIEW | READ | WRITE;
const RO: u8 = QUERY_VIEW | READ;

fn require_boot() {
    assert_eq!(
        crate::ipc::BOOT_PHASE.load(core::sync::atomic::Ordering::Acquire),
        BootPhase::RegistryBuild as u8,
        "BOOT_MEMORY_AFTER_GENESIS"
    );
}

struct KernelBootMem;

impl plan::BootMemOps for KernelBootMem {
    fn has_pd(&self, pd_id: u32) -> bool { DOMAIN_REGISTRY.get(pd_id).is_some() }
    fn pkey(&self, pd_id: u32) -> Option<u8> { DOMAIN_REGISTRY.get(pd_id).map(|pd| pd.pku_key) }
    fn has_cap(&self, pd_id: u32, slot: u64) -> bool {
        DOMAIN_REGISTRY.get(pd_id).is_some_and(|pd| pd.find_capability(slot as u32).is_some())
    }
    fn try_backing(&mut self, length: u64) -> Option<u64> { try_backing(length) }
    fn alias(&mut self, pd_id: u32, physical: u64, length: u64, writable: bool, mmio: bool) -> u64 {
        alias(DOMAIN_REGISTRY.get(pd_id).expect("BOOT_MEM_PD_MISSING"), physical, length, writable, mmio)
    }
    fn empty_view(&mut self, pd_id: u32, length: u64) -> u64 {
        empty_view(DOMAIN_REGISTRY.get(pd_id).expect("BOOT_MEM_PD_MISSING"), length)
    }
    fn kernel_mmio(&mut self, physical: u64, length: u64) -> u64 { kernel_mmio(physical, length) }
    fn grant_region(&mut self, pd_id: u32, slot: u64, spec: plan::RegionGrantSpec) {
        let mut g = RegionGrant::view(spec.region_id, spec.virtual_base, spec.length, spec.rights);
        (g.dma_base, g.peer_pd) = (spec.dma_base, spec.peer_pd);
        grant(DOMAIN_REGISTRY.get(pd_id).expect("BOOT_MEM_PD_MISSING"), slot, g);
    }
    fn grant_domain(&mut self, pd_id: u32, slot: u64, target_pd: u32) {
        if let Some(pd) = DOMAIN_REGISTRY.get(pd_id) { pd.grant_capability(slot, CapabilityData::Domain(target_pd)); }
    }
    fn query_region(&self, pd_id: u32, num: u64, slot: u64, off: u64, len: u64, rights: u64) -> [u64; 5] {
        crate::syscalls::region_query(DOMAIN_REGISTRY.get(pd_id).expect("BOOT_MEM_PD_MISSING"), num, slot, off, len, rights)
    }
    fn read_leaf(&self, va: u64) -> Option<u64> { existing_leaf_address(va).map(|l| unsafe { core::ptr::read_volatile(l as *const u64) }) }
    fn read_u64(&self, va: u64) -> u64 { unsafe { core::ptr::read_volatile(va as *const u64) } }
    fn read_u32(&self, va: u64) -> u32 { unsafe { core::ptr::read_volatile(va as *const u32) } }
    fn read_u8(&self, va: u64) -> u8 { unsafe { core::ptr::read_volatile(va as *const u8) } }
    fn write_u64(&mut self, va: u64, val: u64) { unsafe { core::ptr::write_volatile(va as *mut u64, val) }; }
    fn write_u32(&mut self, va: u64, val: u32) { unsafe { core::ptr::write_volatile(va as *mut u32, val) }; }
    fn write_fill(&mut self, va: u64, val: u8, len: usize) { unsafe { core::ptr::write_bytes(va as *mut u8, val, len) }; }
    fn write_frames(&mut self, physical: u64, bytes: &[u8]) { write_frames(physical, bytes); }
}

fn hhdm(msg: &'static str) -> u64 {
    crate::HHDM_REQUEST.response().expect(msg).offset
}

fn map_vas(va: u64, phys: u64, len: u64, flags: PageTableFlags, pkey: u8, vas_msg: &'static str, map_msg: &'static str) {
    crate::memory::manager::GLOBAL_VAS.lock().as_mut().expect(vas_msg)
        .map_physical_range(VirtAddr::new(va), phys, len, flags, pkey).expect(map_msg);
}

pub(crate) fn backing(length: u64) -> u64 { try_backing(length).expect("BOOT_REGION_NO_FRAMES") }

/// `backing`, or None when no free block that large is left (memory is fragmented).
pub(crate) fn try_backing(length: u64) -> Option<u64> {
    require_boot();
    let (order, bytes) = plan::backing_order_and_bytes(length).expect("BOOT_REGION_ALIGNMENT");
    let physical = crate::memory::allocator::GLOBAL_ALLOCATOR.alloc(order)?;
    crate::memory::manager::GLOBAL_VAS.lock().as_mut().expect("BOOT_REGION_NO_VAS")
        .frame_allocator.reserve_boot_region(physical, bytes).expect("BOOT_REGION_FRAME_OWNERSHIP_COLLISION");
    let offset = hhdm("BOOT_REGION_NO_HHDM");
    // Zero the entire reservation, including buddy rounding, before publication.
    let t = crate::boot_cost::now();
    unsafe { core::ptr::write_bytes((physical + offset) as *mut u8, 0, bytes as usize) };
    crate::boot_cost::add(crate::boot_cost::Bucket::Zero, t, bytes);
    Some(physical)
}

/// Retained source authority: private BOOT frames, no user/DMA grant or runtime free.
pub fn retain_image_source(bytes: &[u8]) -> crate::app_resource_state::ImageSource {
    require_boot();
    assert!(!bytes.is_empty() && bytes.len() <= sex_pdx::program_store::IMAGE_BYTES, "BOOT_IMAGE_SOURCE_SIZE");
    let address = (backing(bytes.len().next_multiple_of(4096) as u64) + hhdm("BOOT_IMAGE_SOURCE_HHDM")) as usize;
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), address as *mut u8, bytes.len());
        crate::app_resource_state::ImageSource::boot_private(address, bytes.len())
    }
}

/// The screen BOOT found, so program pixel surfaces can cover all of it.
static SCREEN_PIXELS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static PROGRAM_IMAGE_PHYSICAL: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static PROGRAM_IMAGE_BYTES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// The one region Files reads program files into. Shell's load call decides when
/// the kernel looks at it; Files gets no say over what the kernel does with it.
pub fn init_program_image(files: u32) {
    use sex_pdx::program_store::{image_bytes, IMAGE_BYTES, IMAGE_REGION_ID, IMAGE_SLOT_FILES};
    require_boot();
    // Sized to the machine (sex_pdx::program_store::image_bytes); a load checks this length.
    let initial = image_bytes(crate::memory::allocator::debug_global_free_frames() as u64 * 4096) as u64;
    let Some((physical, length)) = plan::exec_program_image_backing(
        &mut KernelBootMem, files, initial, IMAGE_BYTES as u64, IMAGE_SLOT_FILES, IMAGE_REGION_ID,
    ) else { return };
    PROGRAM_IMAGE_BYTES.store(length, core::sync::atomic::Ordering::Release);
    PROGRAM_IMAGE_PHYSICAL.store(physical, core::sync::atomic::Ordering::Release);
    // A kernel-only window as large as the region, for the copy each load makes. Its tables
    // are made now (mapped over the region itself); a load points its leaves at single
    // frames, so the copy never needs one large free block, which fragmentation takes away.
    let window = crate::memory::va_allocator::allocate_va(length as usize).expect("BOOT_PROGRAM_COPY_NO_VA");
    let flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
    map_vas(window, physical, length, flags, 0, "BOOT_REGION_NO_VAS", "BOOT_PROGRAM_COPY_MAP");
    PROGRAM_COPY_WINDOW.store(window, core::sync::atomic::Ordering::Release);
}

static PROGRAM_COPY_WINDOW: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// One load at a time uses the window.
static PROGRAM_COPY: spin::Mutex<()> = spin::Mutex::new(());

fn find_module_span(name: &str, hhdm_msg: &'static str) -> Result<(u64, u64, usize), bool> {
    let data = crate::MODULE_REQUEST.response().and_then(|m| m.modules().iter().find(|m| m.path().ends_with(name))).ok_or(true)?.data();
    let (physical, length) = plan::module_span(data.as_ptr() as u64, data.len() as u64, hhdm(hhdm_msg)).ok_or(false)?;
    Ok((physical, length, data.len()))
}

fn map_module_ro(pd_id: u32, slot: u64, region_id: u32, name: &str, hhdm_msg: &'static str, pd_msg: &'static str) -> Option<usize> {
    let (physical, length, len) = find_module_span(name, hhdm_msg).ok()?;
    let pd = DOMAIN_REGISTRY.get(pd_id).expect(pd_msg);
    grant(pd, slot, RegionGrant::view(region_id, alias(pd, physical, length, false, false), length, RO));
    Some(len)
}

/// The boot image Limine loaded beside the kernel, if any, mapped read-only into Files
/// so `install` can write the very system that is running. It grants only reading it.
pub fn init_boot_image(files: u32) {
    use sex_pdx::fs as w;
    require_boot();
    if files == 0 { return; }
    if let Some(bytes) = map_module_ro(files, w::BOOT_IMAGE_SLOT, w::BOOT_IMAGE_REGION_ID, w::BOOT_IMAGE_MODULE, "BOOT_IMAGE_NO_HHDM", "BOOT_IMAGE_FILES") {
        crate::serial_println!("[boot.image.region] files={} bytes={}", files, bytes);
    }
}

/// Where Limine loaded the kernel from, read-only in Files (see `sex_pdx::fs::BOOT_FACTS_SLOT`).
pub fn init_boot_facts(files: u32) {
    use sex_pdx::fs as w;
    require_boot();
    if files == 0 { return; }
    let facts = crate::KERNEL_FILE_REQUEST.response().map(|r| {
        let file = r.executable_file();
        let u = file.gpt_part_uuid;
        let guid = plan::encode_gpt_guid(u.a, u.b, u.c, u.d);
        // The file record as Limine wrote it, from `media_type` on: Limine 7 has a word the
        // crate's layout lacks before the UUIDs, so Files matches GUIDs in it at any offset.
        let mut tail = [0u8; 80];
        unsafe { core::ptr::copy_nonoverlapping((file as *const limine::file::File as *const u8).add(40), tail.as_mut_ptr(), 80); }
        crate::serial_println!("[boot.facts] partition={:08x}-{:04x}-{:04x}-{:02x}{:02x} part_index={}", u.a, u.b, u.c, u.d[0], u.d[1], file.partition_index);
        (guid, tail)
    });
    plan::exec_boot_facts(&mut KernelBootMem, files, w::BOOT_FACTS_SLOT, w::BOOT_FACTS_REGION_ID, facts);
}

fn program_targets() -> impl Iterator<Item = u32> {
    sex_pdx::app_catalog::INCARNATIONS.iter().filter(|i| i.app == sex_pdx::app_catalog::App::Program).map(|r| r.target)
}

fn spindle_and_program_clients(program_base: usize) -> impl Iterator<Item = (usize, u32)> {
    sex_pdx::app_catalog::SPINDLE_TARGETS.into_iter().enumerate()
        .chain(program_targets().enumerate().map(move |(k, t)| (program_base + k, t)))
}

/// One region per possible Spindle for the open-internet stream, shared with the
/// network service alone.
pub fn init_web_regions(net: u32) {
    use sex_pdx::web as w;
    require_boot();
    let first_browser = sex_pdx::app_catalog::SPINDLE_TARGETS.len();
    // Program rows too. A run reaches the network only once Shell binds it there.
    let clients = spindle_and_program_clients(w::PROGRAM_INDEX_BASE)
        .chain(sex_pdx::browser_sources::PLANS.iter().enumerate().map(|(i, p)| (first_browser + i, p.target())));
    plan::exec_indexed_pairs(&mut KernelBootMem, net, clients, w::PROVIDER_SLOT_BASE, w::CLIENT_SLOT, w::REGION_ID_BASE, w::REGION_BYTES as u64, true);
}

/// One region per possible Spindle and program row for the file protocol, shared with Files alone.
pub fn init_fs_regions(files: u32) {
    use sex_pdx::fs as w;
    require_boot();
    // Each program row too: what it may reach there is decided by Files, per run.
    plan::exec_indexed_pairs(&mut KernelBootMem, files, spindle_and_program_clients(w::PROGRAM_INDEX_BASE), w::PROVIDER_SLOT_BASE, w::CLIENT_SLOT, w::REGION_ID_BASE, w::REGION_BYTES as u64, true);
}

/// The file Files last read, as a copy only the kernel can reach: Files keeps write
/// access to its region, and a checked file must stay the file that gets used. The copy
/// is in single frames lent for one load, seen through the kernel's copy window, and the
/// window points back at the region when it drops.
pub struct ImageCopy { frames: alloc::vec::Vec<u64>, len: usize, _held: spin::MutexGuard<'static, ()> }
impl core::ops::Deref for ImageCopy {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        let window = PROGRAM_COPY_WINDOW.load(core::sync::atomic::Ordering::Acquire);
        unsafe { core::slice::from_raw_parts(window as *const u8, self.len) }
    }
}
impl Drop for ImageCopy { fn drop(&mut self) { copy_window_restore(&self.frames); } }

fn rewrite_copy_leaf(va: u64, frame: u64) {
    let leaf = existing_leaf_address(va).expect("PROGRAM_COPY_LEAF") as *mut u64;
    unsafe { leaf.write_volatile(plan::leaf_with_frame(leaf.read_volatile(), frame)) };
}

fn flush_copy_window(window: u64, n: usize) {
    crate::smp::tlb::flush_pages(n, (0..n).map(|i| window + i as u64 * 4096));
}

/// Points the window's first `frames.len()` leaves back at the region and returns the frames.
fn copy_window_restore(frames: &[u64]) {
    let window = PROGRAM_COPY_WINDOW.load(core::sync::atomic::Ordering::Acquire);
    let physical = PROGRAM_IMAGE_PHYSICAL.load(core::sync::atomic::Ordering::Acquire);
    plan::exec_copy_window_restore(window, physical, frames, rewrite_copy_leaf, |n| flush_copy_window(window, n), crate::program_frames::give);
}

pub fn program_image(len: usize) -> Option<ImageCopy> {
    let physical = PROGRAM_IMAGE_PHYSICAL.load(core::sync::atomic::Ordering::Acquire);
    let window = PROGRAM_COPY_WINDOW.load(core::sync::atomic::Ordering::Acquire);
    if physical == 0 || window == 0 || len == 0 || len as u64 > PROGRAM_IMAGE_BYTES.load(core::sync::atomic::Ordering::Acquire) { return None; }
    let held = PROGRAM_COPY.try_lock()?;
    let (pages, _) = plan::copy_pages_and_tail(len);
    let mut frames = alloc::vec::Vec::new();
    frames.try_reserve_exact(pages).ok()?;
    let Some((_, tail)) = plan::exec_program_image_remap(window, len, crate::program_frames::take_unzeroed, |f| frames.push(f), rewrite_copy_leaf, |n| flush_copy_window(window, n))
    else { copy_window_restore(&frames); return None };
    let hhdm = crate::HHDM_REQUEST.response()?.offset;
    unsafe {
        core::ptr::copy_nonoverlapping((physical + hhdm) as *const u8, window as *mut u8, len);
        if tail != 0 { core::ptr::write_bytes((window as *mut u8).add(len), 0, tail); }
    }
    Some(ImageCopy { frames, len, _held: held })
}

/// The page table for a 2 MiB span, with all of its entries clear.
pub fn reserve_table(base: u64, pkey: u8, any_frame: u64) -> *mut u64 {
    require_boot();
    let flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
    map_vas(base, any_frame, 4096, flags, pkey, "BOOT_REGION_NO_VAS", "BOOT_RECORD_TABLE_MAP");
    let leaf = existing_leaf_address(base).expect("BOOT_RECORD_TABLE_LEAF");
    unsafe { core::ptr::write_volatile(leaf as *mut u64, 0) };
    x86_64::instructions::tlb::flush(VirtAddr::new(base));
    leaf as *mut u64
}

/// Address space for one program row's arena; no page tables yet, every page absent.
/// Tables are made on first use (`arena_leaf`) and frames are lent per run
/// (`program_frames`), so the size, set once from what this machine holds, costs
/// nothing until a program uses it: one program may use all of the machine's memory,
/// and more once Denim packs its cold pages.
pub fn reserve_arena(pkey: u8) -> (u64, usize) {
    require_boot();
    use core::sync::atomic::{AtomicUsize, Ordering};
    static PAGES: AtomicUsize = AtomicUsize::new(0);
    const SPAN: u64 = 2 * 1024 * 1024;
    let mut pages = PAGES.load(Ordering::Acquire);
    if pages == 0 {
        // Four times the memory, whole GiB: Denim lets a heap outgrow RAM.
        pages = plan::arena_pages(crate::memory::allocator::debug_global_free_frames() as u64, sex_pdx::program_store::WINDOW_BYTES as u64);
        PAGES.store(pages, Ordering::Release);
    }
    let bytes = pages as u64 * 4096;
    let base = plan::align_up_span(crate::memory::va_allocator::allocate_va((bytes + SPAN) as usize).expect("BOOT_ARENA_NO_VA"), SPAN);
    crate::serial_println!("[boot.program.arena] base={:#x} pages={} bytes={} key={}", base, pages, bytes, pkey);
    (base, pages)
}

/// The leaf for `va` in a program arena, making its page tables on the span's first use.
/// The leaf comes back clear; the caller maps it. Tables are linked directly, zeroed,
/// so no page is ever present while they are made (a temporary mapping would be
/// visible to a program on another core that shares the key). One lock orders makers,
/// so two cores cannot both create one table.
pub fn arena_leaf(va: u64, pkey: u8) -> Option<u64> {
    static MAKE: spin::Mutex<()> = spin::Mutex::new(());
    if let Some(leaf) = existing_leaf_address(va) { return Some(leaf); }
    let _held = MAKE.lock();
    let hhdm = crate::HHDM_REQUEST.response()?.offset;
    // Present, writable, user: the leaf alone decides access and carries the key.
    // A row on the shared key is kept apart by its spans' user bit, set only in its own
    // view (`program_tenancy`): a span is made closed. Tables are made in the canonical
    // root, and views copying a changed table follow it (`views::mirror`).
    // A kernel mapping made this table; user and write here only let the leaf decide.
    plan::walk_arena_tables(
        va, pkey == sex_pdx::organs::SHARED_PROGRAM_KEY, crate::views::root_table(),
        |t, i| unsafe { core::ptr::read_volatile((hhdm + t + i as u64 * 8) as *const u64) },
        |t, i, v| unsafe { core::ptr::write_volatile((hhdm + t + i as u64 * 8) as *mut u64, v) },
        || { let f = crate::memory::allocator::GLOBAL_ALLOCATOR.alloc(0)?; zero_frame(f); Some(f) },
        crate::views::mirror,
    )?;
    existing_leaf_address(va)
}

pub(crate) fn write_frames(physical: u64, bytes: &[u8]) {
    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), (physical + hhdm("FRAME_WRITE_NO_HHDM")) as *mut u8, bytes.len()) };
}

/// One physical page to another, through the kernel's direct map.
pub(crate) fn copy_frame(from: u64, to: u64) {
    let off = hhdm("FRAME_COPY_NO_HHDM");
    unsafe { core::ptr::copy_nonoverlapping((from + off) as *const u8, (to + off) as *mut u8, 4096) };
}

pub(crate) fn zero_frame(frame: u64) {
    unsafe { core::ptr::write_bytes((frame + hhdm("FRAME_ZERO_NO_HHDM")) as *mut u8, 0, 4096) };
}

/// Address space for a region of `pd`. A row that takes turns on the shared key gets
/// whole 2 MiB spans to itself, so one page-directory entry can open and close the
/// region (`program_tenancy`).
fn region_va(pd: &ProtectionDomain, length: u64) -> u64 {
    let (shared, span) = (crate::program_tenancy::shared(pd.id), crate::program_tenancy::SPAN);
    let va = crate::memory::va_allocator::allocate_va(plan::region_va_request(length, shared, span)).expect("BOOT_REGION_NO_VA");
    plan::align_region_va(va, shared, span)
}

/// A region of `pd` with its page tables made and no page present (`pixel_pages`).
fn empty_view(pd: &ProtectionDomain, length: u64) -> u64 {
    let va = region_va(pd, length);
    plan::for_each_empty_span(va, length, crate::program_tenancy::SPAN, |a| { arena_leaf(a, pd.pku_key).expect("BOOT_REGION_NO_TABLE"); });
    va
}

fn alias(pd: &ProtectionDomain, physical: u64, length: u64, writable: bool, mmio: bool) -> u64 {
    require_boot();
    let va = region_va(pd, length);
    let mut flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::NO_EXECUTE;
    if writable { flags |= PageTableFlags::WRITABLE; }
    if mmio { flags |= PageTableFlags::NO_CACHE | PageTableFlags::WRITE_THROUGH; }
    map_vas(va, physical, length, flags, pd.pku_key, "BOOT_REGION_NO_VAS", "BOOT_REGION_MAP_FAILED");
    va
}

/// A supervisor-only, uncached mapping of device registers the kernel itself programs
/// (MSI-X tables). No domain can reach it: the pages are not user-accessible.
pub fn kernel_mmio(physical: u64, length: u64) -> u64 {
    require_boot();
    let va = crate::memory::va_allocator::allocate_va(length as usize).expect("BOOT_KERNEL_MMIO_NO_VA");
    let flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE
        | PageTableFlags::NO_CACHE | PageTableFlags::WRITE_THROUGH;
    map_vas(va, physical, length, flags, 0, "BOOT_KERNEL_MMIO_NO_VAS", "BOOT_KERNEL_MMIO_MAP_FAILED");
    va
}

fn grant(pd: &ProtectionDomain, slot: u64, region: RegionGrant) {
    assert!(pd.find_capability(slot as u32).is_none(), "BOOT_REGION_SLOT_OCCUPIED");
    sex_pdx::memory_region::resolve_info(Some(&region)).expect("BOOT_REGION_INVALID_GRANT");
    pd.grant_capability(slot, CapabilityData::Region(region));
    crate::serial_println!(
        "[boot.memory.region] pd={} slot={} region={} bytes={} rights={} peer={}",
        pd.id, slot, region.region_id, region.length, region.rights, region.peer_pd.unwrap_or(0)
    );
}

fn dma_at(pd_id: u32, slot: u64, region_id: u32, length: u64) {
    plan::exec_dma(&mut KernelBootMem, pd_id, slot, region_id, length);
}

fn paired(first_id: u32, second_id: u32, slot: u64, region_id: u32, length: u64, second_writable: bool) {
    require_boot();
    plan::exec_pair(&mut KernelBootMem, plan::PairSpec::same_slot(first_id, second_id, slot, region_id, length, second_writable));
}

/// One bounded Display-write/first-Spindle-read screenshot bank; BOOT only.
pub fn init_screen_capture(display: u32) {
    use sex_pdx::screen_capture as c;
    if DOMAIN_REGISTRY.get(c::CLIENT).is_some() { paired(display, c::CLIENT, c::SLOT, c::REGION_ID, c::BYTES as u64, false); }
}

/// Pinned recorder profile only: Display writes, reserved private row reads.
pub fn init_recording_capture(display: u32) {
    use sex_pdx::desktop_recording_capture as c;
    require_boot();
    assert!(sex_pdx::desktop_recording::ENABLED, "BOOT_RECORD_PROFILE");
    paired(display, sex_pdx::desktop_recording::TARGET, c::SLOT, c::REGION_ID, c::BYTES as u64, false);
}

/// Immutable Display-only frame storage, reserved at geometry-known genesis.
/// One buddy reservation contains two page-aligned, disjoint frame spans.
/// This is PD-held memory authority; tasks within the PD share its access.
pub fn init_display_frames(display: u32, layout: sex_pdx::display_frames::Layout) {
    use sex_pdx::display_frames::{REGION_ID, SLOT};
    require_boot();
    SCREEN_PIXELS.store(plan::pack_screen_pixels(layout.width(), layout.height()), core::sync::atomic::Ordering::Relaxed);
    let pd = DOMAIN_REGISTRY.get(display).expect("BOOT_DISPLAY_FRAME_DOMAIN");
    let main = pd.main_task.load(core::sync::atomic::Ordering::Acquire);
    assert!(!main.is_null(), "BOOT_DISPLAY_FRAME_MAIN");
    assert_eq!(unsafe { (*main).context.pd_ptr }, pd as *const _, "BOOT_DISPLAY_FRAME_CONTEXT");
    let task = unsafe { (*main).id };
    assert!(task != 0, "BOOT_DISPLAY_FRAME_TASK");
    // Verify actual backing and GLOBAL_VAS leaf permissions before sealing.
    plan::exec_display_frames(&mut KernelBootMem, display, crate::ipc::MAX_DOMAINS as u32, SLOT, REGION_ID, layout.total_bytes(), |virtual_base| {
        let region = RegionGrant::view(REGION_ID, virtual_base, layout.total_bytes(), RW);
        let info = sex_pdx::memory_region::resolve_info(Some(&region)).expect("BOOT_DISPLAY_FRAME_INFO");
        let view = sex_pdx::memory_region::resolve_view(Some(&region), sex_pdx::memory_region::ViewRequest { offset: 0, length: layout.total_bytes(), rights: RW }).expect("BOOT_DISPLAY_FRAME_VIEW");
        let checked = unsafe { sex_pdx::display_frames::FrameBacking::from_resolved(layout, info, view) }.expect("BOOT_DISPLAY_FRAME_DESCRIPTOR");
        assert_eq!(checked.address(0), Some(virtual_base));
        assert_eq!(checked.address(1), virtual_base.checked_add(layout.span_bytes()));
        assert!(matches!(pd.find_capability(SLOT as u32).map(|c| c.data), Some(CapabilityData::Region(g)) if g == region), "BOOT_DISPLAY_FRAME_READBACK");
    })
    .unwrap_or_else(|e| panic!("{}", e));
    crate::serial_println!(
        "[boot.display.frames] pd={} task={} slot={} region={} width={} height={} pitch={} frame_bytes={} span_bytes={} total_bytes={} reserved_bytes={} buffers=2 pkey={} private=1 zero=1 readback=1 sealed_later=1 runtime_mint=0",
        display, task, SLOT, REGION_ID, layout.width(), layout.height(), layout.pitch(),
        layout.frame_bytes(), layout.span_bytes(), layout.total_bytes(), layout.buddy_bytes(), pd.pku_key
    );
    // A virtio-gpu scans out from its own host resource; its backing is one more
    // packed frame the device may read (workstream L, slice L2).
    if matches!(
        pd.find_capability(sex_pdx::virtio::SLOT_GPU as u32).map(|c| c.data),
        Some(CapabilityData::Pci(d)) if d.vendor_id == sex_pdx::virtio::VENDOR && d.device_id == sex_pdx::virtio::GPU
    ) {
        use sex_pdx::display_frames::{SCANOUT_REGION_ID, SCANOUT_SLOT};
        dma_at(display, SCANOUT_SLOT, SCANOUT_REGION_ID, layout.span_bytes());
        crate::serial_println!("[boot.display.scanout] pd={} slot={} region={:#x} bytes={} device=virtio-gpu runtime_mint=0", display, SCANOUT_SLOT, SCANOUT_REGION_ID, layout.span_bytes());
    }
}

/// The first UiIR stream: the producer may write its ring and only read the
/// consumer's cursor; the consumer may only read the ring and write its
/// cursor. Both are zeroed, exact-peer BOOT regions; nothing is minted later.
pub fn init_uiir(producer: u32, consumer: u32) {
    use sex_pdx::uiir::{CURSOR_BYTES, CURSOR_REGION_ID, CURSOR_SLOT, RING_BYTES, RING_REGION_ID, RING_SLOT};
    require_boot();
    if plan::exec_uiir(&mut KernelBootMem, producer, consumer, RING_SLOT, CURSOR_SLOT, RING_REGION_ID, CURSOR_REGION_ID, RING_BYTES as u64, CURSOR_BYTES as u64) {
        crate::serial_println!("[boot.uiir.stream] producer={} consumer={} ring_region={} cursor_region={} runtime_mint=0", producer, consumer, RING_REGION_ID, CURSOR_REGION_ID);
    }
}

/// One app-writable, Display-readable text region per catalog row. Nothing is
/// minted later; a reused slot would mean the catalog and this graph disagree.
pub fn init_text_regions(display: u32) {
    use sex_pdx::text_region::{display_slot, region_id, BYTES, CLIENT_SLOT};
    require_boot();
    if display == 0 { return; }
    let targets = sex_pdx::app_catalog::INCARNATIONS.iter().enumerate().map(|(i, r)| (i, r.target));
    plan::exec_text_regions(&mut KernelBootMem, display, targets, CLIENT_SLOT, display_slot, region_id, BYTES);
    crate::serial_println!("[boot.text.regions] display={} rows={} bytes={} runtime_mint=0", display, sex_pdx::app_catalog::COUNT, BYTES);
}

/// One pixel surface per program row: the program writes, Display reads.
pub fn init_pixel_regions(display: u32) {
    use sex_pdx::pixel_region::{display_slot, region_for_screen, region_id, CLIENT_SLOT};
    require_boot();
    if display == 0 { return; }
    let (w, h) = plan::unpack_screen_pixels(SCREEN_PIXELS.load(core::sync::atomic::Ordering::Relaxed));
    // Two whole-screen pages for every row, on any machine: no frame is spent until a
    // page is first touched (`pixel_pages`), and every frame goes back when the run ends.
    let length = region_for_screen(w, h);
    let rows = plan::exec_pixel_regions(
        &mut KernelBootMem, display, program_targets().enumerate(), length, CLIENT_SLOT, display_slot, region_id,
        |target, f_va, s_va, f_pk, s_pk| crate::pixel_pages::add(target, display, f_va, s_va, length, f_pk, s_pk),
    );
    crate::serial_println!("[boot.pixel.regions] display={} bytes={} whole_pages=1 rows={} lazy=1 runtime_mint=0", display, length, rows);
}

/// One sound ring per program row: the program writes sound, Bell mixes and plays it
/// and writes back how far it got.
/// USB sound cards: Bell's mix goes to SexUSB through this region (sex_pdx::usb_audio).
pub fn init_usb_audio(bell: u32, usb: u32) {
    paired(bell, usb, sex_pdx::usb_audio::SLOT, sex_pdx::usb_audio::REGION_ID, sex_pdx::usb_audio::BYTES, true);
}

pub fn init_sound_rings(bell: u32) {
    use sex_pdx::sound_ring::{bell_slot, region_id, BYTES, CLIENT_SLOT};
    require_boot();
    if bell == 0 { return; }
    let rows = program_targets().count();
    // One reservation per eight rows, as for pixel surfaces.
    plan::exec_sound_rings(&mut KernelBootMem, bell, program_targets().enumerate(), rows, CLIENT_SLOT, bell_slot, region_id, BYTES, 8);
    crate::serial_println!("[boot.sound.rings] bell={} rows={} bytes={} runtime_mint=0", bell, rows, BYTES);
}

/// Permanent BOOT budget, separate from reclaimable app-private pages. Each
/// successor gets different backing and an immutable, exact provider peer.
/// Runtime Load still uses scalar transport until snapshot publication exists.
pub fn init_documents(files: u32, clients: [u32; sex_pdx::document_buffer::CLIENT_COUNT]) {
    use sex_pdx::document_buffer::{region_id, BYTES, CLIENT_SLOT, PROVIDER_SLOTS};
    require_boot();
    if files == 0 { return; }
    // Validate all subjects/slots before the first reservation or grant.
    // Check the actual GLOBAL_VAS leaf permissions as well as authority
    // replies. No second address space or client-side writable alias exists.
    // Different full-buffer patterns survive subsequent peer publication.
    let pairs = plan::exec_documents(&mut KernelBootMem, files, clients, PROVIDER_SLOTS, CLIENT_SLOT, region_id, BYTES)
        .unwrap_or_else(|e| panic!("{}", e));
    crate::serial_println!("[boot.document.views] pairs={} bytes_each={} total_bytes={} readonly=1 distinct=1 scrubbed=1 runtime_mint=0", pairs, BYTES, pairs as u64 * BYTES);
}

pub fn init(drive: u32, display: u32, usb: u32, net: u32, files: u32) {
    require_boot();
    // Fixed BOOT_DAG budget, not runtime allocation policy. Drivers may reserve
    // byte subregions within these grants; they cannot create frame authority.
    // SexUSB: rings, contexts and report pages for up to 32 devices, plus the
    // scratchpad pages real xHCI controllers ask for; each extra xHCI (Tiger Lake laptops
    // have two) takes 1 MiB more, split off by SexUSB. One xHCI keeps the old 2 MiB.
    dma_at(usb, sex_pdx::SLOT_DMA_REGION, 1, plan::usb_dma_bytes(crate::devmgr::xhci_leases()));
    dma_at(net, sex_pdx::SLOT_DMA_REGION, sex_pdx::pci_command::DMA_REGION_ID, sex_pdx::pci_command::DMA_BYTES);
    dma_at(drive, sex_pdx::SLOT_DMA_REGION, 3, 512 * 1024);
    paired(files, drive, sex_pdx::SLOT_BLOCK_BUFFER, 4, sex_pdx::BLOCK_MAX_RUN, true);
    // USB sticks: sectors move between SexUSB and Files through this region.
    paired(files, usb, sex_pdx::usb_disk::BUFFER_SLOT, sex_pdx::usb_disk::REGION_ID, sex_pdx::usb_disk::BUFFER_BYTES, true);
    // USB network adapters: frames move between SexUSB and SexNet through this region.
    paired(net, usb, sex_pdx::usb_net::SLOT, sex_pdx::usb_net::REGION_ID, sex_pdx::usb_net::BYTES, true);
    // Files' caches and free-space maps are sized by the disk it finds.
    crate::service_memory::reserve(files);
    // The network service makes a flow (window, queue, TLS buffers) for each connection
    // programs open, so its memory grows with them.
    crate::service_memory::reserve(net);
    paired(drive, display, sex_pdx::SLOT_FRAME_REGION, 5, 3 * 1024 * 1024, false);
    if drive != 0 && files != 0 {
        negative_selftest(DOMAIN_REGISTRY.get(drive).unwrap(), DOMAIN_REGISTRY.get(files).unwrap());
    }
    if net != 0 {
        let pd = DOMAIN_REGISTRY.get(net).expect("BOOT_NIC_PD_MISSING");
        let other = (files != 0).then(|| DOMAIN_REGISTRY.get(files).unwrap());
        let denied = plan::verify_pci_command_negative(
            sex_pdx::SLOT_NIC, sex_pdx::SLOT_BLOCK, sex_pdx::pci_command::DENIED, other.is_some(),
            |s, set, clr, a, b| crate::pci_command::invoke(pd, s, set, clr, a, b),
            |s, set, clr, a, b| crate::pci_command::invoke(other.unwrap(), s, set, clr, a, b),
        ).unwrap_or_else(|e| panic!("{}", e));
        crate::serial_println!("[pci.command.negative.selftest] denied={} output_zero=1 runtime_mint=0 ok=1", denied);
    }
}

fn negative_selftest(pd: &ProtectionDomain, route_holder: &ProtectionDomain) {
    // Mandatory wrong-kind checks use sexfiles' real block route. Drive has no
    // shell route, and its PCI caps are valid views, so neither tests wrong kind.
    assert!(
        matches!(route_holder.find_capability(sex_pdx::SLOT_BLOCK as u32).map(|cap| cap.data), Some(CapabilityData::Domain(target)) if target == pd.id),
        "REGION_TEST_WRONG_KIND_ROUTE_MISSING"
    );
    // Ordinary view discloses no physical address.
    let checked = plan::verify_negative_region_queries(&KernelBootMem, pd.id, route_holder.id, sex_pdx::SLOT_DMA_REGION, sex_pdx::SLOT_BLOCK)
        .unwrap_or_else(|e| panic!("{}", e));
    crate::serial_println!("[memory.authority.negative.selftest] denied={} idempotent=1024 output_zero=1 ok=1", checked);
}

pub fn pci_bar0(pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice, slot: u64) -> RegionGrant {
    require_boot();
    let (physical, actual_length) = dev.probe_boot_bar0().expect("BOOT_MMIO_INVALID_BAR");
    // The active drivers need at most 64 KiB; a larger BAR grants only this prefix.
    pci_view(pd, slot, physical, actual_length, actual_length.min(64 * 1024))
}

/// The NIC's register view and where its registers sit inside it.
pub fn nic_lease(pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice, slot: u64) -> Option<(RegionGrant, (u32, u32))> {
    require_boot();
    if !crate::nic_boot::supported(dev.vendor_id, dev.device_id) { return None; }
    // The first memory BAR this controller keeps its registers in.
    let (bar, physical, actual_length) = crate::nic_boot::bars(dev.vendor_id, dev.device_id)
        .iter().find_map(|&bar| dev.probe_boot_bar_any(bar).map(|(p, l)| (bar, p, l)))?;
    bar_lease(pd, dev, slot, bar, physical, actual_length, crate::nic_boot::registers_end(dev.vendor_id, dev.device_id), 64 * 1024)
}

/// One BAR as a page-granular view. A BAR of a page or more is leased from its
/// start (at most 64 KiB). A smaller BAR is leased as its whole page only when no
/// other BAR anywhere decodes in that page; the window says where it sits.
fn bar_lease(
    pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice, slot: u64, bar: u8,
    physical: u64, actual_length: u64, end: u64, max: u64,
) -> Option<(RegionGrant, (u32, u32))> {
    require_boot();
    let (map_phys, map_len, window) = plan::resolve_bar_lease(
        physical, actual_length, end, max,
        |page| crate::hal::pci::page_exclusive(page, dev.bus, dev.dev, dev.func, bar),
        || { crate::serial_println!("[boot.memory.mmio.shared_page] pd={} slot={} bar={} bytes={}", pd.id, slot, bar, actual_length); },
    )?;
    Some((pci_view(pd, slot, map_phys, actual_length, map_len), window))
}

/// The command grant of one leased device. BOOT already checked `fits` (the subject
/// and how much of the view the driver needs); this checks the view is that slot's own
/// plain register view and names the bits. Wired, class and virtio leases all end here.
pub fn lease_command(
    pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice, slot: u64, view: RegionGrant,
    fits: bool, allowed: u16, what: &str, dma_region: u32,
) -> sex_pdx::pci_command::Grant {
    require_boot();
    plan::validate_lease_command_view(pd.id, slot, view.region_id, view.rights, view.dma_base.is_some(), view.peer_pd.is_some(), fits)
        .unwrap_or_else(|e| panic!("{}", e));
    assert!(sex_pdx::memory_region::resolve_info(Some(&view)).is_ok(), "BOOT_COMMAND_VIEW");
    let g = sex_pdx::pci_command::Grant {
        subject: pd.id, bus: dev.bus, device: dev.dev, function: dev.func,
        vendor_id: dev.vendor_id, device_id: dev.device_id, allowed,
    };
    assert!(sex_pdx::pci_command::authorize(Some(&g), pd.id, 0, 0).is_ok(), "BOOT_COMMAND_GRANT");
    crate::serial_println!(
        "[boot.{}.command] pd={} slot={} bus={} device={} function={} vendor={} product={} allowed={} dma_region={} runtime_mint=0",
        what, pd.id, slot, g.bus, g.device, g.function, g.vendor_id, g.device_id, g.allowed, dma_region
    );
    g
}

pub fn nic_command(pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice, slot: u64, view: RegionGrant) -> sex_pdx::pci_command::Grant {
    let fits = plan::nic_command_fits(
        slot, sex_pdx::SLOT_NIC, sex_pdx::device::EXTRA_SLOT_BASE, sex_pdx::device::EXTRA_SLOTS,
        crate::nic_boot::supported(dev.vendor_id, dev.device_id), view.length, crate::nic_boot::registers_end(dev.vendor_id, dev.device_id),
    );
    lease_command(pd, dev, slot, view, fits, sex_pdx::pci_command::NIC_BITS, "nic", sex_pdx::pci_command::DMA_REGION_ID)
}

/// The one BAR holding a supported virtio device's register blocks, if the
/// whole layout fits the leased prefix.
pub fn virtio_bar(pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice, slot: u64, bar: u8, layout: &sex_pdx::virtio::Layout) -> Option<RegionGrant> {
    require_boot();
    if !crate::virtio_boot::supported(dev.vendor_id, dev.device_id) { return None; }
    let (physical, actual_length) = dev.probe_boot_bar(bar)?;
    let length = actual_length.min(sex_pdx::virtio::VIEW_MAX);
    layout.valid(length).then(|| pci_view(pd, slot, physical, actual_length, length))
}

/// The DMA pool a virtio driver's queues and bounce buffers live in.
pub fn virtio_dma(pd_id: u32) {
    require_boot();
    dma_at(pd_id, sex_pdx::SLOT_DMA_REGION, sex_pdx::virtio::DMA_REGION_ID, sex_pdx::virtio::DMA_BYTES);
}

/// AMD FCH I2C controllers and the GPIO page as plain register views for Input
/// (`sex_pdx::touchpad::AMD_FCH_PAGES`). They are ACPI devices, not PCI functions, so no
/// BAR names them; every Zen FCH puts them at the same addresses, and the ACPI service
/// later tells Input which one a touchpad's `_CRS` uses. Pages RAM or firmware memory
/// overlaps are skipped. True if any was lent.
pub fn amd_fch(pd_id: u32) -> bool {
    require_boot();
    plan::exec_amd_fch(
        &mut KernelBootMem, pd_id, &sex_pdx::touchpad::AMD_FCH_PAGES, sex_pdx::touchpad::AMD_FCH_SLOT,
        |page| crate::hal::acpi::memory_refused(page, 4096, true),
        |page| { crate::serial_println!("[boot.amd_fch.skip] page={:#x} reason=memory", page); },
    )
}

/// The display-register prefix of a GPU's register BAR (Intel BAR0's GTTMMADR, AMD
/// BAR5), if present and at least that long.
pub fn display_register_bar(pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice, slot: u64, bar: u8, length: u64) -> Option<RegionGrant> {
    require_boot();
    let (physical, actual_length) = dev.probe_boot_bar_any(bar)?;
    (actual_length >= length).then(|| pci_view(pd, slot, physical, actual_length, length))
}

/// Scanout buffers for an Intel display lease (workstream L3): two frames and a
/// cursor image, DMA-addressable, which the IOMMU then maps for the GPU like any
/// pool. The GGTT is the GPU's own page table; BOOT fills only the entries of
/// the fixed window with these pages, so Display flips planes between buffers
/// it owns but can never point the GPU at other memory.
pub fn intel_scanout(pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice) {
    use sex_pdx::display_frames::{IntelScanout, INTEL_GGTT_WINDOW, INTEL_SCANOUT_REGION_ID, INTEL_SCANOUT_SLOT};
    require_boot();
    let skip = |why: &str| { crate::serial_println!("[boot.display.intel_scanout] pd={} granted=0 reason={}", pd.id, why); };
    let Some(fb) = crate::FB_REQUEST.response().and_then(|r| r.framebuffers().iter().next()) else { return skip("no_framebuffer") };
    let Some(layout) = IntelScanout::new(fb.width, fb.height) else { return skip("geometry") };
    let Some((bar, bar_len)) = dev.probe_boot_bar_any(0) else { return skip("bar0") };
    // GGC bits 7:6: GGTT page-table size, 2/4/8 MiB of 8-byte entries.
    // GFX_FLSH_CNTL: drop GGTT translations the GPU may have cached.
    let Ok(g) = plan::exec_intel_scanout(&mut KernelBootMem, pd.id, bar, bar_len, dev.read_u32(0x50), INTEL_GGTT_WINDOW, layout.total, INTEL_SCANOUT_SLOT, INTEL_SCANOUT_REGION_ID)
    else { return skip("ggtt_size") };
    crate::serial_println!(
        "[boot.display.intel_scanout] pd={} granted=1 slot={} region={:#x} bytes={} width={} height={} stride={} ggtt={:#x} ggtt_bytes={:#x} entries={} runtime_mint=0",
        pd.id, INTEL_SCANOUT_SLOT, INTEL_SCANOUT_REGION_ID, layout.total, fb.width, fb.height, layout.stride, INTEL_GGTT_WINDOW, g.ggtt_bytes, g.pages
    );
}

/// Scanout buffers for an AMD APU's display lease (slice A3): two frames and a
/// cursor image in the carve-out firmware gave the GPU, past GOP's framebuffer
/// and below the firmware-held top. DCN reaches the carve-out through its own
/// VM aperture, so BOOT maps Display only these pages of it; RAM the memory map
/// calls usable is refused.
pub fn amd_scanout(pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice) {
    use sex_gpu_amd::{readout::FbAperture, regs, scanout::Placement};
    use sex_pdx::display_frames::{AMD_REGISTER_BAR, AMD_SCANOUT_REGION_ID, AMD_SCANOUT_SLOT};
    require_boot();
    let skip = |why: &str| { crate::serial_println!("[boot.display.amd_scanout] pd={} granted=0 reason={}", pd.id, why); };
    let Some(asic) = sex_gpu_amd::identify(dev.vendor_id, dev.device_id).filter(|a| a.apu) else { return skip("not_known_apu") };
    let Some(fb) = crate::FB_REQUEST.response().and_then(|r| r.framebuffers().iter().next()) else { return skip("no_framebuffer") };
    let Some((bar, _)) = dev.probe_boot_bar_any(AMD_REGISTER_BAR) else { return skip("bar5") };
    let (base, top, offset) = plan::read_amd_fb_aperture(&mut KernelBootMem, bar, regs::fb_location_base(asic.layout) as u64, regs::FB_FIELD, regs::FB_UNIT_SHIFT);
    let ap = FbAperture { base, top, offset };
    let Some(p) = Placement::new(&ap, 0, fb.width, fb.height, fb.pitch) else { return skip("carve_out") };
    let memmap = crate::MEMMAP_REQUEST.response().map(|m| m.entries().iter().map(|e| (e.type_ as u64, e.base, e.length)));
    if let Err(why) = plan::exec_amd_scanout_grant(&mut KernelBootMem, pd.id, p.physical, p.total, memmap, AMD_SCANOUT_SLOT, AMD_SCANOUT_REGION_ID) {
        return skip(why);
    }
    crate::serial_println!(
        "[boot.display.amd_scanout] pd={} granted=1 slot={} region={:#x} bytes={} width={} height={} stride={} carve_base={:#x} carve_top={:#x} carve_physical={:#x} frames_at={:#x} runtime_mint=0",
        pd.id, AMD_SCANOUT_SLOT, AMD_SCANOUT_REGION_ID, p.total, fb.width, fb.height, p.stride, ap.base, ap.top, ap.offset, p.carve_offset
    );
}

/// A copy of this Radeon's video BIOS from the ACPI VFCT table (slice A4), read only:
/// its data tables say which connector hangs off which PHY, HPD pin and AUX line.
pub fn amd_vbios(pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice) {
    use sex_pdx::display_frames::{AMD_VBIOS_REGION_ID, AMD_VBIOS_SLOT};
    require_boot();
    let skip = |why: &str| { crate::serial_println!("[boot.display.amd_vbios] pd={} granted=0 reason={}", pd.id, why); };
    let Some(t) = crate::iommu::find_table(sex_gpu_amd::vbios::VFCT_SIGNATURE) else { return skip("no_vfct") };
    let Ok(r) = sex_gpu_amd::vbios::vfct_image(t, dev.bus as u32, u32::MAX, u32::MAX, dev.vendor_id, dev.device_id) else { return skip("no_image") };
    if let Err(why) = plan::exec_amd_vbios(&mut KernelBootMem, pd.id, &t[r.clone()], AMD_VBIOS_SLOT, AMD_VBIOS_REGION_ID) { return skip(why); }
    crate::serial_println!("[boot.display.amd_vbios] pd={} granted=1 slot={} region={:#x} image_bytes={} runtime_mint=0", pd.id, AMD_VBIOS_SLOT, AMD_VBIOS_REGION_ID, r.len());
}

/// The register BAR of a controller leased by class (HD Audio, AHCI), if its
/// whole register prefix fits.
pub fn class_bar(pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice, slot: u64, kind: crate::device_lease::Kind) -> Option<(RegionGrant, (u32, u32))> {
    require_boot();
    let (physical, actual_length) = dev.probe_boot_bar_any(kind.bar())?;
    bar_lease(pd, dev, slot, kind.bar(), physical, actual_length, kind.registers_end(), kind.view_max())
}

/// The DMA pool a class-leased driver's rings and buffers live in. The drive
/// service already holds its pool from `init`.
pub fn class_dma(pd_id: u32, kind: crate::device_lease::Kind) {
    require_boot();
    if matches!(kind, crate::device_lease::Kind::Ahci | crate::device_lease::Kind::SerialIo) { return; }
    let (region, bytes) = kind.dma();
    dma_at(pd_id, kind.dma_slot(), region, bytes);
    if kind == crate::device_lease::Kind::Wifi {
        firmware_pack(pd_id, sex_pdx::pci_command::SLOT_WIFI_FIRMWARE, sex_pdx::pci_command::WIFI_FIRMWARE_REGION_ID);
    }
    if kind == crate::device_lease::Kind::NvidiaGpu {
        use sex_pdx::nvidia_gpu as n;
        module_region(pd_id, n::SLOT_FIRMWARE, n::FIRMWARE_REGION_ID, n::FIRMWARE_MODULE);
    }
}

/// Intel cAVS audio (Tiger Lake, `sex_pdx::audio_dsp`): beside its HD Audio lease Bell
/// gets the DSP's BAR4, a DMA pool for the firmware copy and capture, and the SOF pack
/// read only. Any other HD Audio controller gets nothing more.
pub fn hda_dsp(pd: &ProtectionDomain, dev: &crate::hal::pci::PciDevice, bar0_bytes: u64) {
    use sex_pdx::audio_dsp as d;
    require_boot();
    let physical = match plan::exec_hda_dsp(
        &mut KernelBootMem, pd.id, d::cavs(dev.vendor_id, dev.device_id), bar0_bytes, d::HDA_BYTES,
        d::SLOT_REGISTERS, d::REGISTERS_REGION_ID, d::REGISTER_BYTES, d::SLOT_DMA, d::DMA_REGION_ID, d::DMA_BYTES,
        || dev.probe_boot_bar(d::BAR),
    ) {
        Ok(p) => p,
        Err(why) => { crate::serial_println!("[boot.hda.dsp.absent] pd={} reason={}", pd.id, why); return; }
    };
    module_region(pd.id, d::SLOT_FIRMWARE, d::FIRMWARE_REGION_ID, d::FIRMWARE_MODULE);
    crate::serial_println!("[boot.hda.dsp] pd={} bar4={:#x} bytes={} slot={} region={:#x}", pd.id, physical, d::REGISTER_BYTES, d::SLOT_REGISTERS, d::REGISTERS_REGION_ID);
}

/// The firmware pack (a boot module) as a read-only region of a driver: the Wi-Fi
/// service that holds the chip, and Cufflinks for the Bluetooth half. The kernel never
/// looks inside; the driver checks each file.
fn firmware_pack(pd_id: u32, slot: u64, region_id: u32) {
    module_region(pd_id, slot, region_id, sex_pdx::pci_command::WIFI_FIRMWARE_MODULE)
}

/// The system font pack (`sex_pdx::fonts`), one read-only copy mapped into Display, the
/// Shell, Spindle and every program row. The kernel never looks inside.
pub fn init_font_pack(display: u32, shell: u32) {
    use sex_pdx::fonts as f;
    require_boot();
    let (physical, length, len) = match find_module_span(f::MODULE, "BOOT_FONTS_NO_HHDM") {
        Ok(span) => span,
        Err(absent) => { if absent { crate::serial_println!("[boot.fonts.absent]"); } return; }
    };
    // Display, the Shell and every app row: Quil, Kaleidoscope, Spindle and programs.
    let targets = [display, shell].into_iter().chain(sex_pdx::app_catalog::INCARNATIONS.iter().map(|i| i.target));
    let n = plan::exec_font_pack(
        &mut KernelBootMem, physical, length, targets, f::SLOT, f::REGION_ID,
        |t| DOMAIN_REGISTRY.get(t).and_then(|pd| pd.find_capability(f::SLOT as u32)).is_some_and(|c| matches!(c.data, CapabilityData::Region(g) if g.region_id == f::REGION_ID)),
        |t| { crate::serial_println!("[boot.fonts.slot_taken] pd={}", t); },
        |t| { crate::serial_println!("[boot.fonts.ungranted] pd={}", t); },
    );
    crate::serial_println!("[boot.fonts] bytes={} domains={} copies=1", len, n);
}

/// A boot module as a read-only region of one driver (Wi-Fi and Bluetooth firmware,
/// NVIDIA's GSP firmware). The kernel never looks inside; the driver checks each file.
fn module_region(pd_id: u32, slot: u64, region_id: u32, name: &str) {
    require_boot();
    match map_module_ro(pd_id, slot, region_id, name, "BOOT_FIRMWARE_NO_HHDM", "BOOT_FIRMWARE_PD") {
        Some(bytes) => { crate::serial_println!("[boot.firmware.region] pd={} bytes={} module={}", pd_id, bytes, name); }
        None => { crate::serial_println!("[boot.firmware.absent] pd={} module={}", pd_id, name); }
    }
}

/// Bluetooth: Cufflinks (the host stack) and SexUSB (the controller's USB transport)
/// share the HCI rings; SexUSB may wake Cufflinks when a controller comes or goes;
/// Cufflinks reads the firmware pack and keeps its bonds with Files. Bell hands
/// Cufflinks its mix for a Bluetooth headset through `bt_audio`.
pub fn init_bluetooth(usb: u32, cufflinks: u32, files: u32, bell: u32, shell: u32) {
    use sex_pdx::{bt_audio as a, bt_hci as b, bt_ui as u};
    require_boot();
    // The desktop's Bluetooth panel: a shared region and Cufflinks's wake route to the Shell.
    let pairs = [(usb, b::SLOT, b::REGION_ID, b::BYTES), (bell, a::SLOT, a::REGION_ID, a::BYTES), (shell, u::SLOT, u::REGION_ID, u::BYTES)];
    let notifies = [(usb, b::NOTIFY_SLOT, cufflinks), (cufflinks, sex_pdx::SLOT_STORAGE, files), (cufflinks, u::NOTIFY_SLOT, shell)];
    if plan::exec_bluetooth(&mut KernelBootMem, cufflinks, pairs, notifies, || firmware_pack(cufflinks, b::FIRMWARE_SLOT, b::FIRMWARE_REGION_ID)) {
        crate::serial_println!("[boot.bt.hci] usb={} cufflinks={} files={} slot={} bytes={} runtime_mint=0", usb, cufflinks, files, b::SLOT, b::BYTES);
        crate::serial_println!("[boot.bt.audio] bell={} cufflinks={} slot={} bytes={} runtime_mint=0", bell, cufflinks, a::SLOT, a::BYTES);
        crate::serial_println!("[boot.bt.ui] shell={} cufflinks={} slot={} notify={} runtime_mint=0", shell, cufflinks, u::SLOT, u::NOTIFY_SLOT);
    }
}

/// USB UVC webcams: SexUSB and SexUVC share a 128 KiB metadata + frame ring and wake route,
/// and SexUVC publishes completed frames into a 1 MiB read-only frame bank mapped to program rows.
pub fn init_usb_uvc(usb: u32, uvc: u32) {
    use sex_pdx::usb_uvc as u;
    require_boot();
    let bank = plan::BankSpec::new(uvc, u::FRAME_WRITER_SLOT, u::FRAME_CLIENT_SLOT, u::FRAME_REGION_ID, u::FRAME_BYTES, Some(u::CLIENT_NOTIFY_SLOT));
    if plan::exec_usb_uvc(&mut KernelBootMem, usb, uvc, u::SLOT, u::REGION_ID, u::BYTES, u::NOTIFY_SLOT, bank, program_targets()) {
        crate::serial_println!("[boot.usb.uvc] usb={} sexuvc={} slot={} notify={} bytes={} frame_bytes={} runtime_mint=0", usb, uvc, u::SLOT, u::NOTIFY_SLOT, u::BYTES, u::FRAME_BYTES);
    }
}

/// Screen sharing (`sex_pdx::screen_share`): Display writes a 4 MiB bank of the shared pixels; program rows map it read-only, as the webcam's.
pub fn init_screen_share(display: u32) {
    use sex_pdx::screen_share as s;
    require_boot();
    let bank = plan::BankSpec::new(display, s::WRITER_SLOT, s::CLIENT_SLOT, s::REGION_ID, s::BYTES, None);
    match plan::exec_screen_share(&mut KernelBootMem, display, bank, program_targets()) {
        None => {}
        Some(false) => { crate::serial_println!("[boot.screen.share] bytes={} ok=0", s::BYTES); }
        Some(true) => { crate::serial_println!("[boot.screen.share] display={} slot={} client_slot={} bytes={} runtime_mint=0", display, s::WRITER_SLOT, s::CLIENT_SLOT, s::BYTES); }
    }
}

fn pci_view(pd: &ProtectionDomain, slot: u64, physical: u64, actual_length: u64, length: u64) -> RegionGrant {
    require_boot();
    let region = RegionGrant::view(plan::pci_region_id(pd.id, slot), alias(pd, physical, length, true, true), length, RW);
    sex_pdx::memory_region::resolve_info(Some(&region)).expect("BOOT_MMIO_INVALID_VIEW");
    crate::serial_println!("[boot.memory.mmio] pd={} slot={} bytes={} actual_bytes={}", pd.id, slot, length, actual_length);
    region
}

pub fn seal_all() {
    require_boot();
    for id in 1..crate::ipc::MAX_DOMAINS as u32 {
        if let Some(pd) = DOMAIN_REGISTRY.get(id) { unsafe { (*pd.cap_table).seal() }; }
    }
    crate::serial_println!("[boot.memory.authority.sealed] runtime_alloc=0 runtime_map=capability_leaf runtime_mint=0");
}

/// Prepare one bounded paging arena. The runtime commit mechanism receives
/// exact existing leaf addresses and never invokes a frame/VA/table allocator.
pub fn init_paging(pager_pd: u32, client_pds: [u32; 2]) {
    use crate::paging_state::PAGES;
    use x86_64::structures::paging::{Mapper, Page, Size4KiB};
    require_boot();
    let map_slots = [sex_pdx::paging::SLOT_PAGER_MAPPING, sex_pdx::paging::SLOT_PAGER_MAPPING_SECOND];
    // These temporary aliases precreate intermediate infrastructure only.
    // Every target leaf is absent before any domain begins execution.
    let g = plan::exec_paging_genesis(
        &mut KernelBootMem, pager_pd, client_pds, map_slots, sex_pdx::paging::SLOT_DEMAND_REGION, sex_pdx::paging::SLOT_FRAME_POOL,
        |address| {
            crate::memory::manager::GLOBAL_VAS.lock().as_mut().expect("PAGING_BOOT_VAS_MISSING")
                .mapper.unmap(Page::<Size4KiB>::containing_address(VirtAddr::new(address))).expect("PAGING_BOOT_UNMAP_FAILED").1.flush();
            let leaf = existing_leaf_address(address).expect("PAGING_BOOT_LEAF_MISSING");
            (leaf, unsafe { core::ptr::read_volatile(leaf as *const u64) })
        },
    ).unwrap_or_else(|e| panic!("{}", e));
    let pager = DOMAIN_REGISTRY.get(pager_pd).expect("PAGING_BOOT_PAGER_MISSING");
    for (index, client_pd) in client_pds.into_iter().enumerate() {
        let client = DOMAIN_REGISTRY.get(client_pd).expect("PAGING_BOOT_CLIENT_MISSING");
        crate::scheduler::register_paging_exit_watch(client_pd, pager_pd);
        pager.grant_capability(map_slots[index], CapabilityData::PagerMapping(g.mappings[index]));
        client.grant_capability(sex_pdx::paging::SLOT_DEMAND_REGION, CapabilityData::DemandRegion(g.regions[index]));
        crate::serial_println!(
            "[boot.paging.genesis] pager={} target={} pool_pages={} arena_pages={} quota={} target_pkey={} leaves_absent=8 tables_preallocated=1",
            pager_pd, client_pd, PAGES, PAGES, g.mappings[index].quota, g.pkeys[index]
        );
    }
    pager.grant_capability(sex_pdx::paging::SLOT_FRAME_POOL, CapabilityData::FramePool(g.pool));
    crate::paging::initialize(g.pool, g.mappings, pager_pd, g.pkeys, g.physical, g.leaves);
}

/// The leaf for `address`, in the canonical tables (page tables are shared by every view).
pub(crate) fn existing_leaf_address(address: u64) -> Option<u64> {
    let hhdm = crate::HHDM_REQUEST.response()?.offset;
    let mut table = crate::views::root_table();
    for shift in [39, 30, 21] {
        let entry = unsafe { core::ptr::read_volatile((hhdm + table + ((address >> shift) & 511) * 8) as *const u64) };
        table = plan::next_table_from_entry(entry)?;
    }
    Some(hhdm + table + ((address >> 12) & 511) * 8)
}
