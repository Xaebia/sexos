// SPDX-License-Identifier: GPL-3.0-only
//! BOOT_DAG bootstrap reservation and immutable region genesis.
//! Runtime resolution never calls these allocator/mapping mechanisms. Sext's
//! bounded paging pool and page-table infrastructure are constructed here too.

use crate::capability::{CapabilityData, ProtectionDomain};
use crate::hal::pci::PciDevice;
use crate::ipc::{BootPhase, DOMAIN_REGISTRY};
use crate::memory::{allocator::GLOBAL_ALLOCATOR, manager::GLOBAL_VAS, va_allocator::allocate_va};
use crate::{serial_println, syscalls::region_query};
use core::ptr::{copy_nonoverlapping, read_volatile, write_volatile};
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use sex_pdx::app_catalog::{App, INCARNATIONS};
use sex_pdx::memory_region::{RegionGrant, DMA_ADDRESS, QUERY_VIEW, READ, WRITE};
use x86_64::{structures::paging::PageTableFlags, VirtAddr};

const RW: u8 = QUERY_VIEW | READ | WRITE;
const RO: u8 = QUERY_VIEW | READ;
const DMA_RW: u8 = RW | DMA_ADDRESS;
const DENIED: [u64; 5] = [u64::MAX, 0, 0, 0, 0];
const LEAF_FRAME: u64 = 0x000f_ffff_ffff_f000;

fn require_boot() {
    assert_eq!(crate::ipc::BOOT_PHASE.load(Ordering::Acquire), BootPhase::RegistryBuild as u8, "BOOT_MEMORY_AFTER_GENESIS");
}
fn hhdm(tag: &str) -> u64 { crate::HHDM_REQUEST.response().expect(tag).offset }
fn domain(id: u32) -> Option<&'static ProtectionDomain> { (id != 0).then(|| DOMAIN_REGISTRY.get(id)).flatten() }
fn program_targets() -> impl Iterator<Item = u32> { INCARNATIONS.iter().filter(|r| r.app == App::Program).map(|r| r.target) }
fn grant_route(from: u32, slot: u64, to: u32) {
    if let Some(pd) = domain(from) { if to != 0 { pd.grant_capability(slot, CapabilityData::Domain(to)); } }
}

pub(crate) fn backing(length: u64) -> u64 { try_backing(length).expect("BOOT_REGION_NO_FRAMES") }
/// `backing`, or None when no free block that large is left (memory is fragmented).
pub(crate) fn try_backing(length: u64) -> Option<u64> {
    require_boot();
    assert!(length > 0 && length % 4096 == 0);
    let pages = (length / 4096).next_power_of_two();
    let physical = GLOBAL_ALLOCATOR.alloc(pages.trailing_zeros() as usize)?;
    GLOBAL_VAS.lock().as_mut().expect("BOOT_REGION_NO_VAS")
        .frame_allocator.reserve_boot_region(physical, pages * 4096)
        .expect("BOOT_REGION_FRAME_OWNERSHIP_COLLISION");
    let offset = hhdm("BOOT_REGION_NO_HHDM");
    // Zero the entire reservation, including buddy rounding, before publication.
    let t = crate::boot_cost::now();
    unsafe { core::ptr::write_bytes((physical + offset) as *mut u8, 0, (pages * 4096) as usize); }
    crate::boot_cost::add(crate::boot_cost::Bucket::Zero, t, pages * 4096);
    Some(physical)
}

fn boot_module(suffix: &str, hhdm_tag: &str, on_absent: impl FnOnce()) -> Option<(u64, u64, usize)> {
    let mod_data = crate::MODULE_REQUEST.response()
        .and_then(|m| m.modules().iter().find(|m| m.path().ends_with(suffix)))
        .map(|m| m.data());
    let Some(data) = mod_data else { on_absent(); return None; };
    let offset = hhdm(hhdm_tag);
    let (virt, raw_len) = (data.as_ptr() as u64, data.len());
    let length = (raw_len as u64).next_multiple_of(4096);
    (virt % 4096 == 0 && length != 0).then(|| (virt - offset, length, raw_len))
}
fn map_phys(va: u64, phys: u64, len: u64, flags: PageTableFlags, pkey: u8, vas_tag: &str, map_tag: &str) -> u64 {
    GLOBAL_VAS.lock().as_mut().expect(vas_tag)
        .map_physical_range(VirtAddr::new(va), phys, len, flags, pkey).expect(map_tag);
    va
}
fn grant_view(pd: &ProtectionDomain, slot: u64, id: u32, phys: u64, len: u64, rw: bool, peer: Option<u32>) -> u64 {
    let va = alias(pd, phys, len, rw, false);
    let mut g = RegionGrant::view(id, va, len, if rw { RW } else { RO });
    if let Some(p) = peer { g = g.peer(p); }
    grant(pd, slot, g);
    va
}
fn grant_mmio(pd: &ProtectionDomain, slot: u64, id: u32, phys: u64, len: u64) {
    let va = alias(pd, phys, len, true, true);
    grant(pd, slot, RegionGrant::view(id, va, len, RW));
}
fn grant_dma(pd: &ProtectionDomain, slot: u64, id: u32, phys: u64, len: u64) {
    let va = alias(pd, phys, len, true, false);
    grant(pd, slot, RegionGrant::view(id, va, len, DMA_RW).dma(phys));
}
fn query_info(pd: &ProtectionDomain, slot: u64) -> [u64; 5] { region_query(pd, 55, slot, 0, 0, 0) }
fn query_view(pd: &ProtectionDomain, slot: u64, off: u64, len: u64, rights: u64) -> [u64; 5] {
    region_query(pd, 54, slot, off, len, rights)
}
fn read_leaf_pte(va: u64, missing: &str) -> u64 {
    unsafe { read_volatile(existing_leaf_address(va).expect(missing) as *const u64) }
}
fn assert_bytes_eq(addr: u64, len: u64, expected: u8, tag: &str) {
    for off in 0..len { assert_eq!(unsafe { read_volatile((addr + off) as *const u8) }, expected, "{tag}"); }
}
fn primary_fb() -> Option<(u64, u64, u64)> {
    crate::FB_REQUEST.response()?.framebuffers().iter().next().map(|fb| (fb.width, fb.height, fb.pitch))
}
fn log_display_skip(kind: &str, pd: u32, why: &str) {
    serial_println!("[boot.display.{kind}] pd={pd} granted=0 reason={why}");
}

/// Retained source authority: private BOOT frames, no user/DMA grant or runtime free.
pub fn retain_image_source(bytes: &[u8]) -> crate::app_resource_state::ImageSource {
    require_boot();
    assert!(!bytes.is_empty() && bytes.len() <= sex_pdx::program_store::IMAGE_BYTES, "BOOT_IMAGE_SOURCE_SIZE");
    let address = (backing(bytes.len().next_multiple_of(4096) as u64) + hhdm("BOOT_IMAGE_SOURCE_HHDM")) as usize;
    unsafe {
        copy_nonoverlapping(bytes.as_ptr(), address as *mut u8, bytes.len());
        crate::app_resource_state::ImageSource::boot_private(address, bytes.len())
    }
}

/// The screen BOOT found, so program pixel surfaces can cover all of it.
static SCREEN_PIXELS: AtomicU64 = AtomicU64::new(0);
static PROGRAM_IMAGE_PD: AtomicU32 = AtomicU32::new(0);
static PROGRAM_IMAGE_PKEY: AtomicU8 = AtomicU8::new(0);
static PROGRAM_IMAGE_VA: AtomicU64 = AtomicU64::new(0);
static PROGRAM_IMAGE_BYTES: AtomicU64 = AtomicU64::new(0);
static PROGRAM_COPY_WINDOW: AtomicU64 = AtomicU64::new(0);
/// One load at a time uses the window.
static PROGRAM_COPY: spin::Mutex<()> = spin::Mutex::new(());

/// The one region Files reads program files into. Shell's load call decides when
/// the kernel looks at it; Files gets no say over what the kernel does with it.
/// No physical frames or page tables are allocated at BOOT: pages are committed on
/// first touch (`program_image_commit`), and the kernel copy window builds its tables
/// on demand per load.
pub fn init_program_image(files: u32) {
    use sex_pdx::program_store::{image_bytes, IMAGE_REGION_ID, IMAGE_SLOT_FILES};
    require_boot();
    if files == 0 { return; }
    let pd = DOMAIN_REGISTRY.get(files).expect("BOOT_PROGRAM_IMAGE_FILES");
    // Sized to the machine (sex_pdx::program_store::image_bytes); a load checks this length.
    let length = image_bytes(crate::memory::allocator::debug_global_free_frames() as u64 * 4096) as u64;
    let virtual_base = region_va(pd, length);
    let window = allocate_va(length as usize).expect("BOOT_PROGRAM_COPY_NO_VA");
    PROGRAM_IMAGE_PD.store(files, Ordering::Release);
    PROGRAM_IMAGE_PKEY.store(pd.pku_key, Ordering::Release);
    PROGRAM_IMAGE_VA.store(virtual_base, Ordering::Release);
    PROGRAM_IMAGE_BYTES.store(length, Ordering::Release);
    PROGRAM_COPY_WINDOW.store(window, Ordering::Release);
    grant(pd, IMAGE_SLOT_FILES, RegionGrant::view(IMAGE_REGION_ID, virtual_base, length, RW));
    serial_println!("[boot.program.image] pd={files} slot={IMAGE_SLOT_FILES} region={IMAGE_REGION_ID} bytes={length} lazy=1 runtime_mint=0");
}

/// A not-present touch of `va` by Files in its program image region: allocates one
/// zeroed frame and maps it with Files's PKU key. Nothing is minted: view, key and
/// rights were fixed at BOOT.
pub fn program_image_commit(pd: u32, va: u64) -> Option<bool> {
    if pd == 0 || pd != PROGRAM_IMAGE_PD.load(Ordering::Acquire) { return None; }
    let (base, len, va) = (PROGRAM_IMAGE_VA.load(Ordering::Acquire), PROGRAM_IMAGE_BYTES.load(Ordering::Acquire), va & !0xFFF);
    if base == 0 || va.wrapping_sub(base) >= len { return None; }
    let pkey = PROGRAM_IMAGE_PKEY.load(Ordering::Acquire);
    let leaf_ref = unsafe { &*(arena_leaf(va, pkey)? as *const AtomicU64) };
    match leaf_ref.load(Ordering::Acquire) {
        0 => {}
        v if v & 1 != 0 => return Some(true),
        _ => return None,
    }
    // Files is a system service; allow past FLOOR just like Display in pixel_pages.
    let frame = crate::program_frames::take_past_floor()?;
    let entry = (frame & LEAF_FRAME) | 7 | ((pkey as u64 & 15) << 59) | (1 << 63);
    if let Err(now) = leaf_ref.compare_exchange(0, entry, Ordering::AcqRel, Ordering::Acquire) {
        crate::program_frames::give(frame);
        return (now & 1 != 0).then_some(true);
    }
    x86_64::instructions::tlb::flush(VirtAddr::new(va));
    Some(true)
}

/// The boot image Limine loaded beside the kernel, if any, mapped read-only into Files
/// so `install` can write the very system that is running. It grants only reading it.
pub fn init_boot_image(files: u32) {
    use sex_pdx::fs as w;
    require_boot();
    if files == 0 { return; }
    let Some((phys, len, raw)) = boot_module(w::BOOT_IMAGE_MODULE, "BOOT_IMAGE_NO_HHDM", || {}) else { return };
    let pd = DOMAIN_REGISTRY.get(files).expect("BOOT_IMAGE_FILES");
    grant_view(pd, w::BOOT_IMAGE_SLOT, w::BOOT_IMAGE_REGION_ID, phys, len, false, None);
    serial_println!("[boot.image.region] files={files} bytes={raw}");
}

/// Where Limine loaded the kernel from, read-only in Files (see `sex_pdx::fs::BOOT_FACTS_SLOT`).
pub fn init_boot_facts(files: u32) {
    use sex_pdx::fs as w;
    require_boot();
    if files == 0 { return; }
    let physical = backing(4096);
    let dst = (physical + hhdm("BOOT_FACTS_NO_HHDM")) as *mut u8;
    if let Some(file) = crate::KERNEL_FILE_REQUEST.response().map(|r| r.executable_file()) {
        let u = file.gpt_part_uuid;
        let mut guid = [0u8; 16];
        guid[0..4].copy_from_slice(&u.a.to_le_bytes());
        guid[4..6].copy_from_slice(&u.b.to_le_bytes());
        guid[6..8].copy_from_slice(&u.c.to_le_bytes());
        guid[8..16].copy_from_slice(&u.d);
        unsafe {
            copy_nonoverlapping(guid.as_ptr(), dst, 16);
            // The file record as Limine wrote it, from `media_type` on: Limine 7 has a word the
            // crate's layout lacks before the UUIDs, so Files matches GUIDs in it at any offset.
            copy_nonoverlapping((file as *const limine::file::File as *const u8).add(40), dst.add(16), 80);
        }
        serial_println!("[boot.facts] partition={:08x}-{:04x}-{:04x}-{:02x}{:02x} part_index={}",
            u.a, u.b, u.c, u.d[0], u.d[1], file.partition_index);
    }
    let pd = DOMAIN_REGISTRY.get(files).expect("BOOT_FACTS_FILES");
    grant_view(pd, w::BOOT_FACTS_SLOT, w::BOOT_FACTS_REGION_ID, physical, 4096, false, None);
}

fn pair_catalog(provider: u32, slot: fn(usize) -> u64, client_slot: u64, id_base: u32, bytes: u64, mid: impl IntoIterator<Item = Option<u32>>) {
    require_boot();
    if provider == 0 { return; }
    let all = sex_pdx::app_catalog::SPINDLE_TARGETS.into_iter().map(Some).chain(mid).chain(program_targets().map(Some));
    for (i, client) in all.enumerate() {
        if let Some(c) = client { paired_at(provider, c, slot(i), client_slot, id_base + i as u32, bytes, true); }
    }
}

/// One region per possible Spindle for the open-internet stream, shared with the
/// network service alone.
pub fn init_web_regions(net: u32) {
    use sex_pdx::web as w;
    // Program rows too. A run reaches the network only once Shell binds it there.
    let mid = sex_pdx::browser_sources::PLANS.iter().map(|p| Some(p.target()));
    pair_catalog(net, w::provider_slot, w::CLIENT_SLOT, w::REGION_ID_BASE, w::REGION_BYTES as u64, mid);
}

/// One region per possible Spindle and program row for the file protocol, shared with Files alone.
// The file-region client list names the GPU service by number (fs.rs is shared with
// host tools); every client index keeps its provider slot and region id in range.
const _: () = assert!(sex_pdx::fs::SERVICE_CLIENTS[0] == sex_pdx::nvidia_gpu::GPU_PD);
// Files keeps 64 client regions (servers/sexfiles fs_service): slots 300..364, region ids below web's.
const _: () = assert!(sex_pdx::fs::PROGRAM_INDEX_BASE + sex_pdx::app_catalog::count(App::Program) <= 64);
pub fn init_fs_regions(files: u32) {
    use sex_pdx::fs as w;
    // Services (the GPU service's firmware read), only where the service was spawned.
    let mid = w::SERVICE_CLIENTS.into_iter().map(|c| DOMAIN_REGISTRY.get(c).map(|_| c));
    pair_catalog(files, w::provider_slot, w::CLIENT_SLOT, w::REGION_ID_BASE, w::REGION_BYTES as u64, mid);
}

/// The file Files last read, as a copy only the kernel can reach: Files keeps write
/// access to its region, and a checked file must stay the file that gets used. The copy
/// is in single frames lent for one load, seen through the kernel's copy window, and the
/// window points back at the region when it drops.
pub struct ImageCopy { frames: alloc::vec::Vec<u64>, len: usize, _held: spin::MutexGuard<'static, ()> }
impl core::ops::Deref for ImageCopy {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(PROGRAM_COPY_WINDOW.load(Ordering::Acquire) as *const u8, self.len) }
    }
}
impl Drop for ImageCopy { fn drop(&mut self) { copy_window_restore(&self.frames); } }

/// Clears the window's first `frames.len()` leaves and returns the frames.
fn copy_window_restore(frames: &[u64]) {
    let window = PROGRAM_COPY_WINDOW.load(Ordering::Acquire);
    for i in 0..frames.len() {
        let leaf = existing_leaf_address(window + i as u64 * 4096).expect("PROGRAM_COPY_LEAF") as *mut u64;
        unsafe { write_volatile(leaf, 0); }
    }
    crate::smp::tlb::flush_pages(frames.len(), (0..frames.len()).map(|i| window + i as u64 * 4096));
    for &frame in frames { crate::program_frames::give(frame); }
}

pub fn program_image(len: usize) -> Option<ImageCopy> {
    let (va, window) = (PROGRAM_IMAGE_VA.load(Ordering::Acquire), PROGRAM_COPY_WINDOW.load(Ordering::Acquire));
    if va == 0 || window == 0 || len == 0 || len as u64 > PROGRAM_IMAGE_BYTES.load(Ordering::Acquire) { return None; }
    let held = PROGRAM_COPY.try_lock()?;
    let pages = len.div_ceil(4096);
    let mut frames = alloc::vec::Vec::new();
    frames.try_reserve_exact(pages).ok()?;
    let offset = crate::HHDM_REQUEST.response()?.offset;
    // Kernel-only: Present, Writable, No-Execute, key 0 (no User bit).
    const WINDOW_FLAGS: u64 = 0b11 | (1 << 63);
    for i in 0..pages {
        let Some(frame) = crate::program_frames::take_unzeroed() else { copy_window_restore(&frames); return None };
        let Some(leaf) = arena_leaf(window + i as u64 * 4096, 0) else {
            crate::program_frames::give(frame);
            copy_window_restore(&frames);
            return None;
        };
        let copy_len = (len - i * 4096).min(4096);
        let src_frame = existing_leaf_address(va + i as u64 * 4096)
            .map(|l| unsafe { read_volatile(l as *const u64) })
            .filter(|&e| e & 1 != 0)
            .map(|e| e & LEAF_FRAME);
        unsafe {
            let dst = (frame + offset) as *mut u8;
            match src_frame {
                Some(src) => copy_nonoverlapping((src + offset) as *const u8, dst, copy_len),
                None => core::ptr::write_bytes(dst, 0, copy_len),
            }
            if copy_len < 4096 { core::ptr::write_bytes(dst.add(copy_len), 0, 4096 - copy_len); }
            write_volatile(leaf as *mut u64, (frame & LEAF_FRAME) | WINDOW_FLAGS);
        }
        frames.push(frame);
    }
    crate::smp::tlb::flush_pages(pages, (0..pages).map(|i| window + i as u64 * 4096));
    Some(ImageCopy { frames, len, _held: held })
}

/// Address space for one program row's arena; no page tables yet, every page absent.
/// Tables are made on first use (`arena_leaf`) and frames are lent per run
/// (`program_frames`), so the size, set once from what this machine holds, costs
/// nothing until a program uses it: one program may use all of the machine's memory,
/// and more once Denim packs its cold pages.
pub fn reserve_arena(pkey: u8) -> (u64, usize) {
    require_boot();
    static PAGES: AtomicUsize = AtomicUsize::new(0);
    const SPAN: u64 = 2 * 1024 * 1024;
    let mut pages = PAGES.load(Ordering::Acquire);
    if pages == 0 {
        let free = crate::memory::allocator::debug_global_free_frames() * 4096;
        // Four times the memory, whole GiB: Denim lets a heap outgrow RAM. Every program
        // row's arena together takes at most half the shared address range.
        use crate::memory::va_allocator::{SHARED_VA_END, SHARED_VA_START};
        let share = (SHARED_VA_END - SHARED_VA_START) / 2 / sex_pdx::app_catalog::count(App::Program) as u64 & !((1 << 30) - 1);
        let bytes = (free.max(1) * 4).div_ceil(1 << 30).saturating_mul(1 << 30).min(sex_pdx::program_store::WINDOW_BYTES as u64).min(share);
        pages = (bytes / 4096) as usize;
        PAGES.store(pages, Ordering::Release);
    }
    let bytes = pages as u64 * 4096;
    let va = allocate_va((bytes + SPAN) as usize).expect("BOOT_ARENA_NO_VA");
    let base = (va + SPAN - 1) & !(SPAN - 1);
    serial_println!("[boot.program.arena] base={base:#x} pages={pages} bytes={bytes} key={pkey}");
    (base, pages)
}

/// The leaf for `va` in a program arena, making its page tables on the span's first use.
/// The leaf comes back clear; the caller maps it. Tables are linked directly, zeroed,
/// so no page is ever present while they are made (a temporary mapping would be
/// visible to a program on another core that shares the key). One lock orders makers,
/// so two cores cannot both create one table.
pub fn arena_leaf(va: u64, pkey: u8) -> Option<u64> {
    arena_leaf_from(va, pkey, || GLOBAL_ALLOCATOR.alloc(0))
}
/// `arena_leaf` with the caller's own frames for any table it has to make, so a pool
/// that set its tables aside at boot takes nothing from the machine's free frames later.
pub fn arena_leaf_from(va: u64, pkey: u8, mut frame: impl FnMut() -> Option<u64>) -> Option<u64> {
    static MAKE: spin::Mutex<()> = spin::Mutex::new(());
    if let Some(leaf) = existing_leaf_address(va) { return Some(leaf); }
    let _held = MAKE.lock();
    let offset = crate::HHDM_REQUEST.response()?.offset;
    // Present, writable, user: the leaf alone decides access and carries the key.
    // A row on the shared key is kept apart by its spans' user bit, set only in its own
    // view (`program_tenancy`): a span is made closed. Tables are made in the canonical
    // root, and views copying a changed table follow it (`views::mirror`).
    let mut table = crate::views::root_table();
    for shift in [39, 30, 21] {
        let link = if shift == 21 && pkey == sex_pdx::organs::SHARED_PROGRAM_KEY { 0b011 } else { 0b111 };
        let idx = ((va >> shift) & 511) as usize;
        let slot = (offset + table + idx as u64 * 8) as *mut u64;
        let mut entry = unsafe { read_volatile(slot) };
        if entry & 1 == 0 {
            let frame = frame()?;
            zero_frame(frame);
            entry = frame | link;
            unsafe { write_volatile(slot, entry); }
            crate::views::mirror(table, idx);
        }
        if entry & (1 << 7) != 0 { return None; }
        if entry & link != link {
            // A kernel mapping made this table; user and write here only let the leaf decide.
            entry |= link;
            unsafe { write_volatile(slot, entry); }
            crate::views::mirror(table, idx);
        }
        table = entry & LEAF_FRAME;
    }
    existing_leaf_address(va)
}

pub(crate) fn write_frames(physical: u64, bytes: &[u8]) {
    unsafe { copy_nonoverlapping(bytes.as_ptr(), (physical + hhdm("FRAME_WRITE_NO_HHDM")) as *mut u8, bytes.len()); }
}
/// One physical page to another, through the kernel's direct map.
pub(crate) fn copy_frame(from: u64, to: u64) {
    let offset = hhdm("FRAME_COPY_NO_HHDM");
    unsafe { copy_nonoverlapping((from + offset) as *const u8, (to + offset) as *mut u8, 4096); }
}
pub(crate) fn zero_frame(frame: u64) {
    unsafe { core::ptr::write_bytes((frame + hhdm("FRAME_ZERO_NO_HHDM")) as *mut u8, 0, 4096); }
}
/// Word-wide zero check for a physical page through the kernel's direct map.
pub(crate) fn frame_is_zero(frame: u64) -> bool {
    unsafe { core::slice::from_raw_parts((frame + hhdm("FRAME_ZERO_CHECK_NO_HHDM")) as *const u64, 512) }.iter().all(|&w| w == 0)
}
fn walk_pt_table(base: u64, mut table: u64, va: u64) -> Option<u64> {
    for shift in [39, 30, 21] {
        let e = unsafe { read_volatile((base + table + ((va >> shift) & 511) * 8) as *const u64) };
        if e & 1 == 0 || e & (1 << 7) != 0 { return None; }
        table = e & LEAF_FRAME;
    }
    Some(table)
}
/// Visit every present 4 KiB leaf PTE in `[start, end)`, walking PML4→PDPT→PD once per 2 MiB PT.
pub(crate) fn for_each_leaf(start: u64, end: u64, mut f: impl FnMut(u64)) {
    let Some(base) = crate::HHDM_REQUEST.response().map(|r| r.offset) else { return };
    let root = crate::views::root_table();
    let mut va = start & !0xfff;
    while va < end {
        let next_pt = (va & !0x1f_ffff) + 0x20_0000;
        if let Some(table) = walk_pt_table(base, root, va) {
            let hi = end.min(next_pt);
            for idx in ((va >> 12) & 511)..=(((hi - 1) >> 12) & 511) { f(base + table + idx * 8); }
        }
        va = next_pt;
    }
}

/// Address space for a region of `pd`. A row that takes turns on the shared key gets
/// whole 2 MiB spans to itself, so one page-directory entry can open and close the
/// region (`program_tenancy`).
fn region_va(pd: &ProtectionDomain, length: u64) -> u64 {
    if crate::program_tenancy::shared(pd.id) {
        let span = crate::program_tenancy::SPAN;
        allocate_va((length.next_multiple_of(span) + span) as usize).expect("BOOT_REGION_NO_VA").next_multiple_of(span)
    } else {
        allocate_va(length as usize).expect("BOOT_REGION_NO_VA")
    }
}
/// A region of `pd` with its page tables made and no page present (`pixel_pages`).
fn empty_view(pd: &ProtectionDomain, length: u64) -> u64 {
    let va = region_va(pd, length);
    let span = crate::program_tenancy::SPAN;
    for at in (va & !(span - 1)..va + length).step_by(span as usize) {
        arena_leaf(at.max(va), pd.pku_key).expect("BOOT_REGION_NO_TABLE");
    }
    va
}
fn alias(pd: &ProtectionDomain, physical: u64, length: u64, writable: bool, mmio: bool) -> u64 {
    require_boot();
    let va = region_va(pd, length);
    let mut flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::NO_EXECUTE;
    if writable { flags |= PageTableFlags::WRITABLE; }
    if mmio { flags |= PageTableFlags::NO_CACHE | PageTableFlags::WRITE_THROUGH; }
    map_phys(va, physical, length, flags, pd.pku_key, "BOOT_REGION_NO_VAS", "BOOT_REGION_MAP_FAILED")
}
/// A supervisor-only, uncached mapping of device registers the kernel itself programs
/// (MSI-X tables). No domain can reach it: the pages are not user-accessible.
pub fn kernel_mmio(physical: u64, length: u64) -> u64 {
    require_boot();
    let va = allocate_va(length as usize).expect("BOOT_KERNEL_MMIO_NO_VA");
    let flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE
        | PageTableFlags::NO_CACHE | PageTableFlags::WRITE_THROUGH;
    map_phys(va, physical, length, flags, 0, "BOOT_KERNEL_MMIO_NO_VAS", "BOOT_KERNEL_MMIO_MAP_FAILED")
}

fn grant(pd: &ProtectionDomain, slot: u64, region: RegionGrant) {
    assert!(pd.find_capability(slot as u32).is_none(), "BOOT_REGION_SLOT_OCCUPIED");
    sex_pdx::memory_region::resolve_info(Some(&region)).expect("BOOT_REGION_INVALID_GRANT");
    pd.grant_capability(slot, CapabilityData::Region(region));
    crate::serial_println!("[boot.memory.region] pd={} slot={} region={} bytes={} rights={} peer={}",
        pd.id, slot, region.region_id, region.length, region.rights, region.peer_pd.unwrap_or(0));
}
fn dma(pd_id: u32, region_id: u32, length: u64) { dma_at(pd_id, sex_pdx::SLOT_DMA_REGION, region_id, length); }
fn dma_at(pd_id: u32, slot: u64, region_id: u32, length: u64) {
    if pd_id == 0 { return; }
    let pd = DOMAIN_REGISTRY.get(pd_id).expect("BOOT_DMA_PD_MISSING");
    grant_dma(pd, slot, region_id, backing(length), length);
}
fn paired(first_id: u32, second_id: u32, slot: u64, region_id: u32, length: u64, second_writable: bool) {
    paired_at(first_id, second_id, slot, slot, region_id, length, second_writable);
}
fn paired_at(first_id: u32, second_id: u32, first_slot: u64, second_slot: u64,
    region_id: u32, length: u64, second_writable: bool)
{
    require_boot();
    if first_id == 0 || second_id == 0 { return; }
    let first = DOMAIN_REGISTRY.get(first_id).expect("BOOT_SHARED_FIRST_MISSING");
    let second = DOMAIN_REGISTRY.get(second_id).expect("BOOT_SHARED_SECOND_MISSING");
    let physical = backing(length);
    let first_va = alias(first, physical, length, true, false);
    let second_va = alias(second, physical, length, second_writable, false);
    grant(first, first_slot, RegionGrant::view(region_id, first_va, length, QUERY_VIEW | READ | WRITE).peer(second.id));
    grant(second, second_slot, RegionGrant { region_id, virtual_base: second_va, length,
        rights: QUERY_VIEW | READ | if second_writable { WRITE } else { 0 },
        dma_base: None, peer_pd: Some(first.id) });
}

/// One bounded Display-write/first-Spindle-read screenshot bank; BOOT only.
pub fn init_screen_capture(display: u32) {
    use sex_pdx::screen_capture as c;
    if DOMAIN_REGISTRY.get(c::CLIENT).is_some() { paired_at(display,c::CLIENT,c::SLOT,c::SLOT,c::REGION_ID,c::BYTES as u64,false); }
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
/// This is PD-held memory authority; tasks within the PD share its access. Where the GPU
/// service runs it gets its own view of the same frames (`init_gpu_frames`).
pub fn init_display_frames(display: u32, gpu: u32, layout: sex_pdx::display_frames::Layout) {
    use sex_pdx::display_frames::{FrameBacking, REGION_ID, SLOT};
    use sex_pdx::memory_region::{resolve_info, resolve_view, ViewRequest};
    require_boot();
    SCREEN_PIXELS.store(((layout.width() as u64) << 32) | layout.height() as u64, Ordering::Relaxed);
    let pd = DOMAIN_REGISTRY.get(display).expect("BOOT_DISPLAY_FRAME_DOMAIN");
    let main = pd.main_task.load(Ordering::Acquire);
    assert!(!main.is_null(), "BOOT_DISPLAY_FRAME_MAIN");
    assert_eq!(unsafe { (*main).context.pd_ptr }, pd as *const _, "BOOT_DISPLAY_FRAME_CONTEXT");
    let task = unsafe { (*main).id };
    assert!(task != 0, "BOOT_DISPLAY_FRAME_TASK");
    assert!(pd.find_capability(SLOT as u32).is_none(), "BOOT_DISPLAY_FRAME_SLOT_OCCUPIED");
    let total = layout.total_bytes();
    let physical = backing(total);
    let virtual_base = grant_view(pd, SLOT, REGION_ID, physical, total, true, None);
    let region = RegionGrant::view(REGION_ID, virtual_base, total, RW);
    let info = resolve_info(Some(&region)).expect("BOOT_DISPLAY_FRAME_INFO");
    let req = ViewRequest { offset: 0, length: total, rights: RW };
    let view = resolve_view(Some(&region), req).expect("BOOT_DISPLAY_FRAME_VIEW");
    let checked = unsafe { FrameBacking::from_resolved(layout, info, view) }.expect("BOOT_DISPLAY_FRAME_DESCRIPTOR");
    assert_eq!(checked.address(0), Some(virtual_base));
    assert_eq!(checked.address(1), virtual_base.checked_add(layout.span_bytes()));
    match pd.find_capability(SLOT as u32).map(|c| c.data) {
        Some(CapabilityData::Region(g)) => assert_eq!(g, region, "BOOT_DISPLAY_FRAME_READBACK"),
        _ => panic!("BOOT_DISPLAY_FRAME_READBACK"),
    }
    let (rw, rid) = (RW as u64, REGION_ID as u64);
    assert_eq!(query_info(pd, SLOT), [0, total, rw, 0, rid], "BOOT_DISPLAY_FRAME_INFO_DISPATCH");
    assert_eq!(query_view(pd, SLOT, 0, total, rw), [0, virtual_base, total, 0, rid], "BOOT_DISPLAY_FRAME_VIEW_DISPATCH");
    for (slot, off, len, rights) in [((1 << 32) | SLOT, 0, total, RW), (SLOT, total, 1, RO), (SLOT, 0, total, DMA_RW)] {
        assert_eq!(query_view(pd, slot, off, len, rights as u64), DENIED, "BOOT_DISPLAY_FRAME_NEGATIVE_DISPATCH");
    }
    for other in (1..crate::ipc::MAX_DOMAINS as u32).filter(|&i| i != display).filter_map(|i| DOMAIN_REGISTRY.get(i)) {
        assert_eq!(query_view(other, SLOT, 0, total, rw), DENIED, "BOOT_DISPLAY_FRAME_FOREIGN_DISPATCH");
    }
    // Verify actual backing and GLOBAL_VAS leaf permissions before sealing.
    for offset in (0..total).step_by(4096) {
        let addr = virtual_base.checked_add(offset).expect("BOOT_DISPLAY_FRAME_ADDRESS");
        let entry = read_leaf_pte(addr, "BOOT_DISPLAY_FRAME_LEAF");
        assert!(entry & 7 == 7 && entry & (1 << 63) != 0 && ((entry >> 59) & 15) == pd.pku_key as u64, "BOOT_DISPLAY_FRAME_PERMISSIONS");
        for word in 0..512 {
            assert_eq!(unsafe { read_volatile((addr + word * 8) as *const u64) }, 0, "BOOT_DISPLAY_FRAME_NOT_ZERO");
        }
    }
    serial_println!(
        "[boot.display.frames] pd={display} task={task} slot={SLOT} region={REGION_ID} width={} height={} pitch={} frame_bytes={} span_bytes={} total_bytes={total} reserved_bytes={} buffers=2 pkey={} private=1 zero=1 readback=1 sealed_later=1 runtime_mint=0",
        layout.width(), layout.height(), layout.pitch(), layout.frame_bytes(), layout.span_bytes(), layout.buddy_bytes(), pd.pku_key
    );
    // A virtio-gpu scans out from its own host resource; its backing is one more
    // packed frame the device may read (workstream L, slice L2).
    if matches!(pd.find_capability(sex_pdx::virtio::SLOT_GPU as u32).map(|c| c.data),
        Some(CapabilityData::Pci(d)) if d.vendor_id == sex_pdx::virtio::VENDOR && d.device_id == sex_pdx::virtio::GPU)
    {
        use sex_pdx::display_frames::{SCANOUT_REGION_ID, SCANOUT_SLOT};
        dma_at(display, SCANOUT_SLOT, SCANOUT_REGION_ID, layout.span_bytes());
        serial_println!("[boot.display.scanout] pd={display} slot={SCANOUT_SLOT} region={SCANOUT_REGION_ID:#x} bytes={} device=virtio-gpu runtime_mint=0", layout.span_bytes());
    }
    init_gpu_frames(display, gpu, physical, total);
}

/// The GPU compositor's memory, only where the GPU service runs: its own view of
/// Display's frame spans (one reservation, so one physical run) and the scene region
/// Display writes and it reads. The device reaches the frames only through a loan.
fn init_gpu_frames(display: u32, gpu: u32, physical: u64, length: u64) {
    use sex_pdx::display_frames as f;
    if let Some(pd) = DOMAIN_REGISTRY.get(gpu) {
        grant_view(pd, f::GPU_SLOT, f::REGION_ID, physical, length, true, Some(display));
        paired(display, gpu, f::SCENE_SLOT, f::SCENE_REGION_ID, f::SCENE_BYTES, false);
    }
}

/// The first UiIR stream: the producer may write its ring and only read the
/// consumer's cursor; the consumer may only read the ring and write its
/// cursor. Both are zeroed, exact-peer BOOT regions; nothing is minted later.
pub fn init_uiir(producer: u32, consumer: u32) {
    use sex_pdx::uiir::{CURSOR_BYTES, CURSOR_REGION_ID, CURSOR_SLOT, RING_BYTES, RING_REGION_ID, RING_SLOT};
    require_boot();
    if producer == 0 || consumer == 0 { return; }
    paired_at(producer, consumer, RING_SLOT, RING_SLOT, RING_REGION_ID, RING_BYTES as u64, false);
    paired_at(consumer, producer, CURSOR_SLOT, CURSOR_SLOT, CURSOR_REGION_ID, CURSOR_BYTES as u64, false);
    serial_println!("[boot.uiir.stream] producer={producer} consumer={consumer} ring_region={RING_REGION_ID} cursor_region={CURSOR_REGION_ID} runtime_mint=0");
}

/// One app-writable, Display-readable text region per catalog row. Nothing is
/// minted later; a reused slot would mean the catalog and this graph disagree.
pub fn init_text_regions(display: u32) {
    use sex_pdx::text_region::{display_slot, region_id, BYTES, CLIENT_SLOT};
    require_boot();
    if display == 0 { return; }
    for (index, row) in INCARNATIONS.iter().enumerate() {
        if DOMAIN_REGISTRY.get(row.target).is_some() {
            paired_at(row.target, display, CLIENT_SLOT, display_slot(index), region_id(index), BYTES, false);
        }
    }
    serial_println!("[boot.text.regions] display={display} rows={} bytes={BYTES} runtime_mint=0", sex_pdx::app_catalog::COUNT);
}

/// One pixel surface per program row: the program writes, Display reads.
pub fn init_pixel_regions(display: u32) {
    use sex_pdx::pixel_region::{display_slot, region_for_screen, region_id, CLIENT_SLOT};
    require_boot();
    if display == 0 { return; }
    let second = DOMAIN_REGISTRY.get(display).expect("BOOT_PIXEL_DISPLAY_MISSING");
    let screen = SCREEN_PIXELS.load(Ordering::Relaxed);
    // Two whole-screen pages for every row, on any machine: no frame is spent until a
    // page is first touched (`pixel_pages`), and every frame goes back when the run ends.
    let length = region_for_screen(screen >> 32, screen & 0xFFFF_FFFF);
    let mut rows = 0;
    for (k, target) in program_targets().enumerate() {
        rows += 1;
        if target == 0 { continue; }
        let first = DOMAIN_REGISTRY.get(target).expect("BOOT_PIXEL_PROGRAM_MISSING");
        let (first_va, second_va) = (empty_view(first, length), empty_view(second, length));
        crate::pixel_pages::add(target, display, first_va, second_va, length, first.pku_key, second.pku_key);
        grant(first, CLIENT_SLOT, RegionGrant::view(region_id(k), first_va, length, RW).peer(second.id));
        grant(second, display_slot(k), RegionGrant::view(region_id(k), second_va, length, RO).peer(first.id));
    }
    serial_println!("[boot.pixel.regions] display={display} bytes={length} whole_pages=1 rows={rows} lazy=1 runtime_mint=0");
}

/// One late-input page per program row: Shell writes them all, each row reads its own.
pub fn init_late_input(shell: u32) {
    use sex_pdx::late_input::{CLIENT_SLOT, PAGE, REGION_ID, ROWS, SHELL_SLOT};
    let length = PAGE * ROWS as u64;
    let physical = backing(length);
    if let Some(writer) = DOMAIN_REGISTRY.get(shell) {
        grant_view(writer, SHELL_SLOT, REGION_ID, physical, length, true, None);
    }
    for (k, target) in sex_pdx::program_pool::TARGETS.into_iter().enumerate() {
        if let Some(row) = DOMAIN_REGISTRY.get(target) {
            let phys = physical + k as u64 * PAGE;
            grant_view(row, CLIENT_SLOT, REGION_ID, phys, PAGE, false, Some(shell));
        }
    }
}

/// USB sound cards: Bell's mix goes to SexUSB through this region (sex_pdx::usb_audio).
pub fn init_usb_audio(bell: u32, usb: u32) {
    paired(bell, usb, sex_pdx::usb_audio::SLOT, sex_pdx::usb_audio::REGION_ID, sex_pdx::usb_audio::BYTES, true);
}
/// One sound ring per program row: the program writes sound, Bell mixes and plays it
/// and writes back how far it got.
pub fn init_sound_rings(bell: u32) {
    use sex_pdx::sound_ring::{bell_slot, region_id, BYTES, CLIENT_SLOT};
    require_boot();
    if bell == 0 { return; }
    let second = DOMAIN_REGISTRY.get(bell).expect("BOOT_SOUND_BELL_MISSING");
    let rows = program_targets().count();
    // One reservation per eight rows, as for pixel surfaces.
    const GROUP: usize = 8;
    let mut base = 0u64;
    for (k, target) in program_targets().enumerate() {
        if k % GROUP == 0 { base = backing(BYTES * GROUP.min(rows - k) as u64); }
        if target == 0 { continue; }
        let phys = base + (k % GROUP) as u64 * BYTES;
        let first = DOMAIN_REGISTRY.get(target).expect("BOOT_SOUND_PROGRAM_MISSING");
        grant_view(first, CLIENT_SLOT, region_id(k), phys, BYTES, true, Some(second.id));
        grant_view(second, bell_slot(k), region_id(k), phys, BYTES, true, Some(first.id));
    }
    serial_println!("[boot.sound.rings] bell={bell} rows={rows} bytes={BYTES} runtime_mint=0");
}

/// Permanent BOOT budget, separate from reclaimable app-private pages. Each
/// successor gets different backing and an immutable, exact provider peer.
/// Runtime Load still uses scalar transport until snapshot publication exists.
pub fn init_documents(files: u32, clients: [u32; sex_pdx::document_buffer::CLIENT_COUNT]) {
    use sex_pdx::document_buffer::{BYTES, CLIENT_SLOT, region_id, PROVIDER_SLOTS};
    require_boot();
    if files == 0 { return; }
    // Validate all subjects/slots before the first reservation or grant.
    let provider = DOMAIN_REGISTRY.get(files).expect("BOOT_DOCUMENT_PROVIDER_MISSING");
    for (index, client_id) in clients.into_iter().enumerate() {
        if client_id == 0 { continue; }
        assert!(client_id != files && !clients[..index].contains(&client_id), "BOOT_DOCUMENT_PEER_ALIAS");
        let client = DOMAIN_REGISTRY.get(client_id).expect("BOOT_DOCUMENT_CLIENT_MISSING");
        assert!(provider.find_capability(PROVIDER_SLOTS[index] as u32).is_none()
            && client.find_capability(CLIENT_SLOT as u32).is_none(), "BOOT_DOCUMENT_SLOT_OCCUPIED");
    }
    for (index, client_id) in clients.into_iter().enumerate() {
        paired_at(files, client_id, PROVIDER_SLOTS[index], CLIENT_SLOT,
            region_id(index), BYTES, false);
    }
    document_selftest(files, clients);
}

fn document_selftest(files: u32, clients: [u32; sex_pdx::document_buffer::CLIENT_COUNT]) {
    use sex_pdx::document_buffer::{region_id, BYTES, CLIENT_SLOT, PROVIDER_SLOTS};
    let provider = DOMAIN_REGISTRY.get(files).expect("DOCUMENT_TEST_PROVIDER_MISSING");
    let mut views = [(0u64, 0u64); sex_pdx::document_buffer::CLIENT_COUNT];
    let mut pairs = 0;
    for (index, client_id) in clients.into_iter().enumerate() {
        if client_id == 0 { continue; }
        let client = DOMAIN_REGISTRY.get(client_id).expect("DOCUMENT_TEST_CLIENT_MISSING");
        let (slot, id) = (PROVIDER_SLOTS[index], region_id(index) as u64);
        assert_eq!(query_info(provider, slot), [0, BYTES, RW as u64, client_id as u64, id]);
        assert_eq!(query_info(client, CLIENT_SLOT), [0, BYTES, RO as u64, files as u64, id]);
        let writer = query_view(provider, slot, 0, BYTES, RW as u64);
        let reader = query_view(client, CLIENT_SLOT, 0, BYTES, RO as u64);
        for r in [writer, reader] { assert_eq!([r[0], r[2], r[3], r[4]], [0, BYTES, 0, id]); }
        assert_ne!(writer[1], reader[1], "DOCUMENT_TEST_DOMAIN_ALIAS");
        for rights in [QUERY_VIEW | WRITE, QUERY_VIEW | DMA_ADDRESS] {
            assert_eq!(query_view(client, CLIENT_SLOT, 0, BYTES, rights as u64), DENIED);
        }
        assert_eq!(query_view(provider, slot, 0, BYTES, (QUERY_VIEW | DMA_ADDRESS) as u64), DENIED);
        for wrong in PROVIDER_SLOTS.into_iter().filter(|s| *s != CLIENT_SLOT) {
            assert_eq!(query_info(client, wrong), DENIED);
        }
        assert_eq!(query_view(client, CLIENT_SLOT, BYTES - 1, 2, RO as u64), DENIED);
        // Check the actual GLOBAL_VAS leaf permissions as well as authority
        // replies. No second address space or client-side writable alias exists.
        for page in (0..BYTES).step_by(4096) {
            let entry = read_leaf_pte(reader[1] + page, "DOCUMENT_TEST_LEAF_MISSING");
            assert_eq!(entry & 7, 5, "DOCUMENT_TEST_CLIENT_LEAF_WRITABLE");
            assert_ne!(entry & (1 << 63), 0, "DOCUMENT_TEST_CLIENT_LEAF_EXECUTABLE");
            assert_eq!((entry >> 59) & 15, client.pku_key as u64, "DOCUMENT_TEST_CLIENT_LEAF_KEY");
        }
        views[index] = (writer[1], reader[1]);
        // Different full-buffer patterns survive subsequent peer publication.
        unsafe { core::ptr::write_bytes(writer[1] as *mut u8, index as u8 + 1, BYTES as usize); }
        pairs += 1;
    }
    for (index, &(writer, reader)) in views.iter().enumerate() {
        if writer == 0 { continue; }
        assert_bytes_eq(reader, BYTES, index as u8 + 1, "DOCUMENT_TEST_CROSS_INCARNATION_ALIAS");
        unsafe { core::ptr::write_bytes(writer as *mut u8, 0, BYTES as usize); }
    }
    for &(writer, reader) in &views {
        if writer != 0 { assert_bytes_eq(reader, BYTES, 0, "DOCUMENT_TEST_SCRUB"); }
    }
    serial_println!("[boot.document.views] pairs={pairs} bytes_each={BYTES} total_bytes={} readonly=1 distinct=1 scrubbed=1 runtime_mint=0", pairs * BYTES);
}

pub fn init(drive: u32, display: u32, usb: u32, net: u32, files: u32) {
    use sex_pdx::{pci_command as pc, usb_disk as ud, usb_net as un};
    require_boot();
    // Fixed BOOT_DAG budget, not runtime allocation policy. Drivers may reserve
    // byte subregions within these grants; they cannot create frame authority.
    // SexUSB: rings, contexts and report pages for up to 32 devices, plus the
    // scratchpad pages real xHCI controllers ask for; each extra xHCI (Tiger Lake laptops
    // have two) takes 1 MiB more, split off by SexUSB. One xHCI keeps the old 2 MiB.
    let extra = crate::devmgr::xhci_leases().saturating_sub(1).min(2) as u64;
    dma(usb, 1, (2 + extra) * 1024 * 1024);
    dma(net, pc::DMA_REGION_ID, pc::DMA_BYTES);
    dma(drive, 3, 512 * 1024);
    paired(files, drive, sex_pdx::SLOT_BLOCK_BUFFER, 4, sex_pdx::BLOCK_MAX_RUN, true);
    // USB sticks: sectors move between SexUSB and Files through this region.
    paired(files, usb, ud::BUFFER_SLOT, ud::REGION_ID, ud::BUFFER_BYTES, true);
    // USB network adapters: frames move between SexUSB and SexNet through this region.
    paired(net, usb, un::SLOT, un::REGION_ID, un::BYTES, true);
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
        let (fail, nic) = ([pc::DENIED, 0, 0, 0, 0], sex_pdx::SLOT_NIC);
        let cases = [
            (0, 0, 0, 0, 0), ((1 << 32) | nic, 0, 0, 0, 0), (nic, 1, 0, 0, 0),
            (nic, 1 << 32, 0, 0, 0), (nic, 2, 2, 0, 0), (nic, 0, 0, 1, 0), (nic, 0, 0, 0, 1),
        ];
        for (slot, set, clear, a, b) in cases { assert_eq!(crate::pci_command::invoke(pd, slot, set, clear, a, b), fail); }
        let mut denied = cases.len();
        if files != 0 {
            let other = DOMAIN_REGISTRY.get(files).unwrap();
            for slot in [nic, sex_pdx::SLOT_BLOCK] { assert_eq!(crate::pci_command::invoke(other, slot, 0, 0, 0, 0), fail); denied += 1; }
        }
        serial_println!("[pci.command.negative.selftest] denied={denied} output_zero=1 runtime_mint=0 ok=1");
    }
}

fn negative_selftest(pd: &ProtectionDomain, route_holder: &ProtectionDomain) {
    let slot = sex_pdx::SLOT_DMA_REGION;
    let before = query_info(pd, slot);
    assert_eq!(before[0], 0, "REGION_TEST_MISSING_DMA");
    let qv = QUERY_VIEW as u64;
    let mut checked = 0;
    for num in [54, 55] {
        for bad in [0, 1025, (1 << 32) | slot, u64::MAX] { assert_eq!(region_query(pd, num, bad, 0, 4096, qv), DENIED); checked += 1; }
    }
    // Mandatory wrong-kind checks use sexfiles' real block route. Drive has no
    // shell route, and its PCI caps are valid views, so neither tests wrong kind.
    assert!(matches!(route_holder.find_capability(sex_pdx::SLOT_BLOCK as u32).map(|c| c.data),
        Some(CapabilityData::Domain(target)) if target == pd.id), "REGION_TEST_WRONG_KIND_ROUTE_MISSING");
    for num in [54, 55] { assert_eq!(region_query(route_holder, num, sex_pdx::SLOT_BLOCK, 0, 4096, qv), DENIED); checked += 1; }
    for (off, len, rights) in [(0, 0, qv), (before[1], 1, qv), (u64::MAX, 2, qv), (0, 4096, 0x81), (0, 4096, (1 << 32) | qv)] {
        assert_eq!(query_view(pd, slot, off, len, rights), DENIED);
        checked += 1;
    }
    assert_eq!(query_info(pd, slot), before);
    let first = query_view(pd, slot, 0, 4096, qv);
    assert_eq!((first[0], first[3]), (0, 0)); // Ordinary view discloses no physical address.
    for _ in 0..1024 { assert_eq!(query_view(pd, slot, 0, 4096, qv), first); }
    serial_println!("[memory.authority.negative.selftest] denied={checked} idempotent=1024 output_zero=1 ok=1");
}

pub fn pci_bar0(pd: &ProtectionDomain, dev: &PciDevice, slot: u64) -> RegionGrant {
    require_boot();
    let (physical, actual_length) = dev.probe_boot_bar0().expect("BOOT_MMIO_INVALID_BAR");
    // The active drivers need at most 64 KiB; a larger BAR grants only this prefix.
    pci_view(pd, slot, physical, actual_length, actual_length.min(64 * 1024))
}

/// The NIC's register view and where its registers sit inside it.
pub fn nic_lease(pd:&ProtectionDomain,dev:&crate::hal::pci::PciDevice,slot:u64)->Option<(RegionGrant,(u32,u32))>{
    require_boot();
    if !crate::nic_boot::supported(dev.vendor_id,dev.device_id){return None}
    // The first memory BAR this controller keeps its registers in.
    let(bar,physical,actual_length)=crate::nic_boot::bars(dev.vendor_id,dev.device_id).iter()
        .find_map(|&bar|dev.probe_boot_bar_any(bar).map(|(p,l)|(bar,p,l)))?;
    let end=crate::nic_boot::registers_end(dev.vendor_id,dev.device_id);
    bar_lease(pd,dev,slot,bar,physical,actual_length,end,64*1024)
}

/// One BAR as a page-granular view. A BAR of a page or more is leased from its
/// start (at most 64 KiB). A smaller BAR is leased as its whole page only when no
/// other BAR anywhere decodes in that page; the window says where it sits.
fn bar_lease(pd:&ProtectionDomain,dev:&crate::hal::pci::PciDevice,slot:u64,bar:u8,physical:u64,actual_length:u64,end:u64,max:u64)
    ->Option<(RegionGrant,(u32,u32))>
{
    require_boot();
    if actual_length<end{return None}
    if actual_length>=4096 {
        let length=actual_length.min(max);
        return Some((pci_view(pd,slot,physical,actual_length,length),(0,length as u32)));
    }
    let page=physical&!0xfff;
    if !crate::hal::pci::page_exclusive(page,dev.bus,dev.dev,dev.func,bar){
        crate::serial_println!("[boot.memory.mmio.shared_page] pd={} slot={} bar={} bytes={}",pd.id,slot,bar,actual_length);
        return None;
    }
    Some((pci_view(pd,slot,page,actual_length,4096),((physical-page) as u32,actual_length as u32)))
}

/// The command grant of one leased device. BOOT already checked `fits` (the subject
/// and how much of the view the driver needs); this checks the view is that slot's own
/// plain register view and names the bits. Wired, class and virtio leases all end here.
pub fn lease_command(pd:&ProtectionDomain,dev:&crate::hal::pci::PciDevice,slot:u64,view:RegionGrant,fits:bool,allowed:u16,what:&str,dma_region:u32)
    -> sex_pdx::pci_command::Grant
{
    require_boot();
    assert!(fits,"BOOT_COMMAND_SUBJECT");
    assert_eq!(view.region_id,0x10000 + pd.id * 1024 + slot as u32,"BOOT_COMMAND_VIEW_ID");
    assert!(sex_pdx::memory_region::resolve_info(Some(&view)).is_ok()
        && view.rights == QUERY_VIEW|READ|WRITE && view.dma_base.is_none() && view.peer_pd.is_none(), "BOOT_COMMAND_VIEW");
    let g=sex_pdx::pci_command::Grant {subject:pd.id,bus:dev.bus,device:dev.dev,function:dev.func,
        vendor_id:dev.vendor_id,device_id:dev.device_id,allowed};
    assert!(sex_pdx::pci_command::authorize(Some(&g),pd.id,0,0).is_ok(),"BOOT_COMMAND_GRANT");
    crate::serial_println!("[boot.{}.command] pd={} slot={} bus={} device={} function={} vendor={} product={} allowed={} dma_region={} runtime_mint=0",
        what,pd.id,slot,g.bus,g.device,g.function,g.vendor_id,g.device_id,g.allowed,dma_region);
    g
}

pub fn nic_command(pd:&ProtectionDomain,dev:&crate::hal::pci::PciDevice,slot:u64,view:RegionGrant)
    -> sex_pdx::pci_command::Grant
{
    let extra=slot>=sex_pdx::device::EXTRA_SLOT_BASE&&slot<sex_pdx::device::EXTRA_SLOT_BASE+sex_pdx::device::EXTRA_SLOTS;
    let fits=(slot == sex_pdx::SLOT_NIC || extra) && crate::nic_boot::supported(dev.vendor_id,dev.device_id)
        && view.length >= crate::nic_boot::registers_end(dev.vendor_id,dev.device_id) && view.length <= 65536;
    lease_command(pd,dev,slot,view,fits,sex_pdx::pci_command::NIC_BITS,"nic",sex_pdx::pci_command::DMA_REGION_ID)
}

/// The one BAR holding a supported virtio device's register blocks, if the
/// whole layout fits the leased prefix.
pub fn virtio_bar(pd: &ProtectionDomain, dev: &PciDevice, slot: u64, bar: u8, layout: &sex_pdx::virtio::Layout) -> Option<RegionGrant> {
    require_boot();
    if !crate::virtio_boot::supported(dev.vendor_id, dev.device_id) { return None; }
    let (physical, actual_length) = dev.probe_boot_bar(bar)?;
    let length = actual_length.min(sex_pdx::virtio::VIEW_MAX);
    layout.valid(length).then(|| pci_view(pd, slot, physical, actual_length, length))
}
/// The DMA pool a virtio driver's queues and bounce buffers live in.
pub fn virtio_dma(pd_id: u32) {
    require_boot();
    dma(pd_id, sex_pdx::virtio::DMA_REGION_ID, sex_pdx::virtio::DMA_BYTES);
}

/// AMD FCH I2C controllers and the GPIO page as plain register views for Input
/// (`sex_pdx::touchpad::AMD_FCH_PAGES`). They are ACPI devices, not PCI functions, so no
/// BAR names them; every Zen FCH puts them at the same addresses, and the ACPI service
/// later tells Input which one a touchpad's `_CRS` uses. Pages RAM or firmware memory
/// overlaps are skipped. True if any was lent.
pub fn amd_fch(pd_id: u32) -> bool {
    require_boot();
    let Some(pd) = domain(pd_id) else { return false };
    let mut any = false;
    for (i, &page) in sex_pdx::touchpad::AMD_FCH_PAGES.iter().enumerate() {
        let slot = sex_pdx::touchpad::AMD_FCH_SLOT + i as u64;
        if crate::hal::acpi::memory_refused(page as u64, 4096, true) {
            serial_println!("[boot.amd_fch.skip] page={page:#x} reason=memory");
            continue;
        }
        grant_mmio(pd, slot, 0x10000 + pd.id * 1024 + slot as u32, page as u64, 4096);
        any = true;
    }
    any
}

/// The display-register prefix of a GPU's register BAR (Intel BAR0's GTTMMADR, AMD
/// BAR5), if present and at least that long.
pub fn display_register_bar(pd: &ProtectionDomain, dev: &PciDevice, slot: u64, bar: u8, length: u64) -> Option<RegionGrant> {
    require_boot();
    let (physical, actual_length) = dev.probe_boot_bar_any(bar)?;
    (actual_length >= length).then(|| pci_view(pd, slot, physical, actual_length, length))
}

/// Scanout buffers for an Intel display lease (workstream L3): two frames and a
/// cursor image, DMA-addressable, which the IOMMU then maps for the GPU like any
/// pool. The GGTT is the GPU's own page table; BOOT fills only the entries of
/// the fixed window with these pages, so Display flips planes between buffers
/// it owns but can never point the GPU at other memory.
pub fn intel_scanout(pd: &ProtectionDomain, dev: &PciDevice) {
    use sex_pdx::display_frames::{IntelScanout, INTEL_GGTT_WINDOW, INTEL_SCANOUT_REGION_ID, INTEL_SCANOUT_SLOT};
    require_boot();
    let skip = |why| log_display_skip("intel_scanout", pd.id, why);
    let Some((w, h, _)) = primary_fb() else { return skip("no_framebuffer") };
    let Some(layout) = IntelScanout::new(w, h) else { return skip("geometry") };
    let Some((bar, bar_len)) = dev.probe_boot_bar_any(0) else { return skip("bar0") };
    // GGC bits 7:6: GGTT page-table size, 2/4/8 MiB of 8-byte entries.
    let ggms = (dev.read_u32(0x50) >> 6) & 3;
    let ggtt_bytes = if ggms == 0 { 0 } else { ((1u64 << ggms) << 20) / 8 * 4096 };
    if bar_len < 16 << 20 || INTEL_GGTT_WINDOW + layout.total > ggtt_bytes { return skip("ggtt_size"); }
    let Some(physical) = try_backing(layout.total) else { return skip("no_frames") };
    let (first, pages) = (INTEL_GGTT_WINDOW / 4096, layout.total / 4096);
    let pte_at = bar + (8 << 20) + first * 8;
    let pte_page = pte_at & !4095;
    let ptes = kernel_mmio(pte_page, (pte_at + pages * 8 - pte_page).next_multiple_of(4096)) + (pte_at - pte_page);
    for i in 0..pages { unsafe { write_volatile((ptes + i * 8) as *mut u64, ((physical + i * 4096) & 0x7f_ffff_f000) | 1); } }
    // GFX_FLSH_CNTL: drop GGTT translations the GPU may have cached.
    let flush = kernel_mmio(bar + 0x101000, 4096) + 8;
    unsafe { write_volatile(flush as *mut u32, 1); let _ = read_volatile(flush as *const u32); }
    grant_dma(pd, INTEL_SCANOUT_SLOT, INTEL_SCANOUT_REGION_ID, physical, layout.total);
    serial_println!("[boot.display.intel_scanout] pd={} granted=1 slot={INTEL_SCANOUT_SLOT} region={INTEL_SCANOUT_REGION_ID:#x} bytes={} width={w} height={h} stride={} ggtt={INTEL_GGTT_WINDOW:#x} ggtt_bytes={ggtt_bytes:#x} entries={pages} runtime_mint=0",
        pd.id, layout.total, layout.stride);
}

/// Scanout buffers for an AMD APU's display lease (slice A3): two frames and a
/// cursor image in the carve-out firmware gave the GPU, past GOP's framebuffer
/// and below the firmware-held top. DCN reaches the carve-out through its own
/// VM aperture, so BOOT maps Display only these pages of it; RAM the memory map
/// calls usable is refused.
pub fn amd_scanout(pd: &ProtectionDomain, dev: &PciDevice) {
    use sex_gpu_amd::{readout::FbAperture, regs, scanout::Placement};
    use sex_pdx::display_frames::{AMD_REGISTER_BAR, AMD_SCANOUT_REGION_ID, AMD_SCANOUT_SLOT};
    require_boot();
    let skip = |why| log_display_skip("amd_scanout", pd.id, why);
    let Some(asic) = sex_gpu_amd::identify(dev.vendor_id, dev.device_id).filter(|a| a.apu) else { return skip("not_known_apu") };
    let Some((w, h, pitch)) = primary_fb() else { return skip("no_framebuffer") };
    let Some((bar, _)) = dev.probe_boot_bar_any(AMD_REGISTER_BAR) else { return skip("bar5") };
    let base = regs::fb_location_base(asic.layout) as u64;
    let page = kernel_mmio(bar + (base & !4095), 4096) + (base & 4095);
    let rd = |i: u64| ((unsafe { read_volatile((page + i * 4) as *const u32) } & regs::FB_FIELD) as u64) << regs::FB_UNIT_SHIFT;
    let ap = FbAperture { base: rd(0), top: rd(1), offset: rd(2) };
    let Some(p) = Placement::new(&ap, 0, w, h, pitch) else { return skip("carve_out") };
    let usable = crate::MEMMAP_REQUEST.response().map_or(true, |m| {
        m.entries().iter().any(|e| matches!(e.type_ as u64, 0 | 5 | 6) && p.physical < e.base + e.length && p.physical + p.total > e.base)
    });
    if usable { return skip("usable_ram"); }
    grant_dma(pd, AMD_SCANOUT_SLOT, AMD_SCANOUT_REGION_ID, p.physical, p.total);
    serial_println!("[boot.display.amd_scanout] pd={} granted=1 slot={AMD_SCANOUT_SLOT} region={AMD_SCANOUT_REGION_ID:#x} bytes={} width={w} height={h} stride={} carve_base={:#x} carve_top={:#x} carve_physical={:#x} frames_at={:#x} runtime_mint=0",
        pd.id, p.total, p.stride, ap.base, ap.top, ap.offset, p.carve_offset);
}

/// A copy of this Radeon's video BIOS from the ACPI VFCT table (slice A4), read only:
/// its data tables say which connector hangs off which PHY, HPD pin and AUX line.
pub fn amd_vbios(pd: &ProtectionDomain, dev: &PciDevice) {
    use sex_pdx::display_frames::{AMD_VBIOS_REGION_ID, AMD_VBIOS_SLOT};
    require_boot();
    let skip = |why| log_display_skip("amd_vbios", pd.id, why);
    let Some(t) = crate::iommu::find_table(sex_gpu_amd::vbios::VFCT_SIGNATURE) else { return skip("no_vfct") };
    let Ok(r) = sex_gpu_amd::vbios::vfct_image(t, dev.bus as u32, u32::MAX, u32::MAX, dev.vendor_id, dev.device_id) else { return skip("no_image") };
    let length = (r.len() as u64).next_multiple_of(4096);
    let Some(physical) = try_backing(length) else { return skip("no_memory") };
    let dst = (physical + hhdm("BOOT_REGION_NO_HHDM")) as *mut u8;
    unsafe { copy_nonoverlapping(t[r.clone()].as_ptr(), dst, r.len()); }
    grant_view(pd, AMD_VBIOS_SLOT, AMD_VBIOS_REGION_ID, physical, length, false, None);
    serial_println!("[boot.display.amd_vbios] pd={} granted=1 slot={AMD_VBIOS_SLOT} region={AMD_VBIOS_REGION_ID:#x} image_bytes={} runtime_mint=0", pd.id, r.len());
}

/// The register BAR of a controller leased by class (HD Audio, AHCI), if its
/// whole register prefix fits.
pub fn class_bar(pd: &ProtectionDomain, dev: &PciDevice, slot: u64, kind: crate::device_lease::Kind) -> Option<(RegionGrant, (u32, u32))> {
    require_boot();
    let (physical, actual_length) = dev.probe_boot_bar_any(kind.bar())?;
    bar_lease(pd, dev, slot, kind.bar(), physical, actual_length, kind.registers_end(), kind.view_max())
}
/// The DMA pool a class-leased driver's rings and buffers live in. The drive
/// service already holds its pool from `init`.
pub fn class_dma(pd_id: u32, kind: crate::device_lease::Kind) {
    use crate::device_lease::Kind;
    require_boot();
    if matches!(kind, Kind::Ahci | Kind::SerialIo) { return; }
    let (region, bytes) = kind.dma();
    dma_at(pd_id, kind.dma_slot(), region, bytes);
    if kind == Kind::Wifi { firmware_pack(pd_id, sex_pdx::pci_command::SLOT_WIFI_FIRMWARE, sex_pdx::pci_command::WIFI_FIRMWARE_REGION_ID); }
    if kind==crate::device_lease::Kind::NvidiaGpu {
        use sex_pdx::nvidia_gpu as n;
        module_region(pd_id, n::SLOT_FIRMWARE, n::FIRMWARE_REGION_ID, n::FIRMWARE_MODULE);
    }
}

/// Intel cAVS audio (Tiger Lake, `sex_pdx::audio_dsp`): beside its HD Audio lease Bell
/// gets the DSP's BAR4, a DMA pool for the firmware copy and capture, and the SOF pack
/// read only. Any other HD Audio controller gets nothing more.
pub fn hda_dsp(pd: &ProtectionDomain, dev: &PciDevice, bar0_bytes: u64) {
    use sex_pdx::audio_dsp as d;
    require_boot();
    let absent = |why: &str| { serial_println!("[boot.hda.dsp.absent] pd={} reason={why}", pd.id); };
    if !d::cavs(dev.vendor_id, dev.device_id) { return absent("not_cavs"); }
    if bar0_bytes < d::HDA_BYTES { return absent("bar0_short"); }
    if pd.find_capability(d::SLOT_REGISTERS as u32).is_some() { return absent("slot_held"); }
    let Some((physical, actual)) = dev.probe_boot_bar(d::BAR) else { return absent("bar4") };
    if actual < d::REGISTER_BYTES { return absent("bar4_short"); }
    grant_mmio(pd, d::SLOT_REGISTERS, d::REGISTERS_REGION_ID, physical, d::REGISTER_BYTES);
    dma_at(pd.id, d::SLOT_DMA, d::DMA_REGION_ID, d::DMA_BYTES);
    module_region(pd.id, d::SLOT_FIRMWARE, d::FIRMWARE_REGION_ID, d::FIRMWARE_MODULE);
    serial_println!("[boot.hda.dsp] pd={} bar4={physical:#x} bytes={} slot={} region={:#x}",
        pd.id, d::REGISTER_BYTES, d::SLOT_REGISTERS, d::REGISTERS_REGION_ID);
}

/// The firmware pack (a boot module) as a read-only region of a driver: the Wi-Fi
/// service that holds the chip, and Cufflinks for the Bluetooth half. The kernel never
/// looks inside; the driver checks each file.
fn firmware_pack(pd_id: u32, slot: u64, region_id: u32) {
    module_region(pd_id, slot, region_id, sex_pdx::pci_command::WIFI_FIRMWARE_MODULE);
}

/// The system font pack (`sex_pdx::fonts`), one read-only copy mapped into Display, the
/// Shell, Spindle and every program row. The kernel never looks inside.
pub fn init_font_pack(display: u32, shell: u32) {
    use sex_pdx::fonts as f;
    require_boot();
    let Some((phys, len, raw)) = boot_module(f::MODULE, "BOOT_FONTS_NO_HHDM", || { serial_println!("[boot.fonts.absent]"); }) else { return };
    // Display, the Shell and every app row: Quil, Kaleidoscope, Spindle and programs.
    let mut n = 0;
    for target in [display, shell].into_iter().chain(INCARNATIONS.iter().map(|i| i.target)) {
        let Some(pd) = domain(target) else { continue };
        if let Some(held) = pd.find_capability(f::SLOT as u32) {
            if !matches!(held.data, CapabilityData::Region(g) if g.region_id == f::REGION_ID) {
                serial_println!("[boot.fonts.slot_taken] pd={target}");
            }
            continue;
        }
        grant_view(pd, f::SLOT, f::REGION_ID, phys, len, false, None);
        if pd.find_capability(f::SLOT as u32).is_none() { serial_println!("[boot.fonts.ungranted] pd={target}"); continue; }
        n += 1;
    }
    serial_println!("[boot.fonts] bytes={raw} domains={n} copies=1");
}

/// A boot module as a read-only region of one driver (Wi-Fi and Bluetooth firmware,
/// NVIDIA's GSP firmware). The kernel never looks inside; the driver checks each file.
fn module_region(pd_id: u32, slot: u64, region_id: u32, name: &str) {
    require_boot();
    let Some((phys, len, raw)) = boot_module(name, "BOOT_FIRMWARE_NO_HHDM", || {
        serial_println!("[boot.firmware.absent] pd={pd_id} module={name}");
    }) else { return };
    let pd = DOMAIN_REGISTRY.get(pd_id).expect("BOOT_FIRMWARE_PD");
    grant_view(pd, slot, region_id, phys, len, false, None);
    serial_println!("[boot.firmware.region] pd={pd_id} bytes={raw} module={name}");
}

/// Bluetooth: Cufflinks (the host stack) and SexUSB (the controller's USB transport)
/// share the HCI rings; SexUSB may wake Cufflinks when a controller comes or goes;
/// Cufflinks reads the firmware pack and keeps its bonds with Files. Bell hands
/// Cufflinks its mix for a Bluetooth headset through `bt_audio`.
pub fn init_bluetooth(usb: u32, cufflinks: u32, files: u32, bell: u32, shell: u32) {
    use sex_pdx::{bt_audio as a, bt_hci as b, bt_ui as u};
    require_boot();
    let Some(pd) = (cufflinks != 0).then(|| DOMAIN_REGISTRY.get(cufflinks)).flatten() else { return };
    paired(usb, cufflinks, b::SLOT, b::REGION_ID, b::BYTES, true);
    grant_route(usb, b::NOTIFY_SLOT, cufflinks);
    if files != 0 { pd.grant_capability(sex_pdx::SLOT_STORAGE, CapabilityData::Domain(files)); }
    firmware_pack(cufflinks, b::FIRMWARE_SLOT, b::FIRMWARE_REGION_ID);
    serial_println!("[boot.bt.hci] usb={usb} cufflinks={cufflinks} files={files} slot={} bytes={} runtime_mint=0", b::SLOT, b::BYTES);
    paired(bell, cufflinks, a::SLOT, a::REGION_ID, a::BYTES, true);
    serial_println!("[boot.bt.audio] bell={bell} cufflinks={cufflinks} slot={} bytes={} runtime_mint=0", a::SLOT, a::BYTES);
    // The desktop's Bluetooth panel: a shared region and Cufflinks's wake route to the Shell.
    paired(shell, cufflinks, u::SLOT, u::REGION_ID, u::BYTES, true);
    if shell != 0 { pd.grant_capability(u::NOTIFY_SLOT, CapabilityData::Domain(shell)); }
    serial_println!("[boot.bt.ui] shell={shell} cufflinks={cufflinks} slot={} notify={} runtime_mint=0", u::SLOT, u::NOTIFY_SLOT);
}

fn grant_program_bank(writer: &ProtectionDomain, writer_slot: u64, client_slot: u64, notify: Option<u64>, id: u32, phys: u64, bytes: u64) {
    grant_view(writer, writer_slot, id, phys, bytes, true, None);
    for pd in program_targets().filter_map(domain) {
        grant_view(pd, client_slot, id, phys, bytes, false, Some(writer.id));
        if let Some(slot) = notify { pd.grant_capability(slot, CapabilityData::Domain(writer.id)); }
    }
}
/// USB UVC webcams: SexUSB and SexUVC share a 128 KiB metadata + frame ring and wake route,
/// and SexUVC publishes completed frames into a 1 MiB read-only frame bank mapped to program rows.
pub fn init_usb_uvc(usb: u32, uvc: u32) {
    use sex_pdx::usb_uvc as u;
    require_boot();
    let Some(uvc_pd) = (uvc != 0).then(|| DOMAIN_REGISTRY.get(uvc)).flatten() else { return };
    paired(usb, uvc, u::SLOT, u::REGION_ID, u::BYTES, true);
    grant_route(usb, u::NOTIFY_SLOT, uvc);
    let phys = backing(u::FRAME_BYTES);
    grant_program_bank(uvc_pd, u::FRAME_WRITER_SLOT, u::FRAME_CLIENT_SLOT, Some(u::CLIENT_NOTIFY_SLOT), u::FRAME_REGION_ID, phys, u::FRAME_BYTES);
    serial_println!("[boot.usb.uvc] usb={usb} sexuvc={uvc} slot={} notify={} bytes={} frame_bytes={} runtime_mint=0",
        u::SLOT, u::NOTIFY_SLOT, u::BYTES, u::FRAME_BYTES);
}
/// Screen sharing (`sex_pdx::screen_share`): Display writes a 4 MiB bank of the shared pixels; program rows map it read-only, as the webcam's.
pub fn init_screen_share(display: u32) {
    use sex_pdx::screen_share as s;
    require_boot();
    let Some(disp) = domain(display) else { return };
    let Some(phys) = try_backing(s::BYTES) else { serial_println!("[boot.screen.share] bytes={} ok=0", s::BYTES); return };
    grant_program_bank(disp, s::WRITER_SLOT, s::CLIENT_SLOT, None, s::REGION_ID, phys, s::BYTES);
    serial_println!("[boot.screen.share] display={display} slot={} client_slot={} bytes={} runtime_mint=0", s::WRITER_SLOT, s::CLIENT_SLOT, s::BYTES);
}

fn pci_view(pd:&ProtectionDomain,slot:u64,physical:u64,actual_length:u64,length:u64)->RegionGrant{
    require_boot();
    let virtual_base = alias(pd, physical, length, true, true);
    let region = RegionGrant::view(0x10000 + pd.id * 1024 + slot as u32, virtual_base, length, QUERY_VIEW | READ | WRITE);
    sex_pdx::memory_region::resolve_info(Some(&region)).expect("BOOT_MMIO_INVALID_VIEW");
    crate::serial_println!("[boot.memory.mmio] pd={} slot={} bytes={} actual_bytes={}", pd.id, slot, length, actual_length);
    region
}

pub fn seal_all() {
    require_boot();
    for id in 1..crate::ipc::MAX_DOMAINS as u32 {
        if let Some(pd) = DOMAIN_REGISTRY.get(id) { unsafe { (*pd.cap_table).seal(); } }
    }
    serial_println!("[boot.memory.authority.sealed] runtime_alloc=0 runtime_map=capability_leaf runtime_mint=0");
}

/// Prepare one bounded paging arena. The runtime commit mechanism receives
/// exact existing leaf addresses and never invokes a frame/VA/table allocator.
pub fn init_paging(pager_pd: u32, client_pds: [u32; 2]) {
    use crate::paging_state::{DemandRegionGrant, FramePoolGrant, PagerMappingGrant, CLIENTS, PAGE, PAGES};
    use sex_pdx::paging::{SLOT_DEMAND_REGION, SLOT_FRAME_POOL, SLOT_PAGER_MAPPING, SLOT_PAGER_MAPPING_SECOND};
    use x86_64::structures::paging::{Mapper, Page, Size4KiB};
    require_boot();
    assert!(pager_pd != 0 && client_pds[0] != client_pds[1], "PAGING_BOOT_DOMAINS");
    let pager = DOMAIN_REGISTRY.get(pager_pd).expect("PAGING_BOOT_PAGER_MISSING");
    let length = PAGE * PAGES as u64;
    let physical = backing(length);
    let pool = FramePoolGrant { pool_id: 1, base_va: alias(pager, physical, length, true, false), length };
    let mk_map = |range_id, target_pd, base_va| PagerMappingGrant { range_id, pool_id: 1, target_pd, base_va, length, rights: READ | WRITE, quota: 4 };
    let mut mappings = [mk_map(0, 0, 0); CLIENTS];
    let (mut pkeys, mut leaves) = ([0u8; CLIENTS], [[0u64; PAGES]; CLIENTS]);
    let grant_cap = |pd: &ProtectionDomain, slot: u64, data| {
        assert!(pd.find_capability(slot as u32).is_none(), "PAGING_BOOT_SLOT_OCCUPIED");
        pd.grant_capability(slot, data);
    };
    for (index, client_pd) in client_pds.into_iter().enumerate() {
        assert!(client_pd != 0 && client_pd != pager_pd, "PAGING_BOOT_DOMAINS");
        let client = DOMAIN_REGISTRY.get(client_pd).expect("PAGING_BOOT_CLIENT_MISSING");
        assert!(client.pku_key != pager.pku_key && !pkeys[..index].contains(&client.pku_key), "PAGING_BOOT_PKEY_ALIAS");
        pkeys[index] = client.pku_key;
        // These temporary aliases precreate intermediate infrastructure only.
        // Every target leaf is absent before any domain begins execution.
        let target_va = alias(client, physical, length, true, false);
        {
            let mut vas = GLOBAL_VAS.lock();
            let vas = vas.as_mut().expect("PAGING_BOOT_VAS_MISSING");
            for (page_index, leaf) in leaves[index].iter_mut().enumerate() {
                let address = target_va + page_index as u64 * PAGE;
                vas.mapper.unmap(Page::<Size4KiB>::containing_address(VirtAddr::new(address)))
                    .expect("PAGING_BOOT_UNMAP_FAILED").1.flush();
                *leaf = existing_leaf_address(address).expect("PAGING_BOOT_LEAF_MISSING");
                assert_eq!(unsafe { read_volatile(*leaf as *const u64) }, 0, "PAGING_BOOT_LEAF_PRESENT");
            }
        }
        let mapping = mk_map(index as u32 + 1, client_pd, target_va);
        mappings[index] = mapping;
        crate::scheduler::register_paging_exit_watch(client_pd, pager_pd);
        let region = DemandRegionGrant { range_id: mapping.range_id, base_va: target_va, length, rights: READ | WRITE };
        grant_cap(pager, [SLOT_PAGER_MAPPING, SLOT_PAGER_MAPPING_SECOND][index], CapabilityData::PagerMapping(mapping));
        grant_cap(client, SLOT_DEMAND_REGION, CapabilityData::DemandRegion(region));
        serial_println!("[boot.paging.genesis] pager={pager_pd} target={client_pd} pool_pages={PAGES} arena_pages={PAGES} quota={} target_pkey={} leaves_absent=8 tables_preallocated=1",
            mapping.quota, client.pku_key);
    }
    grant_cap(pager, SLOT_FRAME_POOL, CapabilityData::FramePool(pool));
    crate::paging::initialize(pool, mappings, pager_pd, pkeys, physical, leaves);
}

/// The leaf for `address`, in the canonical tables (page tables are shared by every view).
pub(crate) fn existing_leaf_address(address: u64) -> Option<u64> {
    let base = crate::HHDM_REQUEST.response()?.offset;
    let table = walk_pt_table(base, crate::views::root_table(), address)?;
    Some(base + table + ((address >> 12) & 511) * 8)
}
