use alloc::vec;
use crate::memory::manager::GlobalVas;
use crate::serial_println;
use sex_pdx::program_image::{self, Image, PAGE};
use x86_64::{
    structures::paging::{FrameAllocator, Mapper, Page, PageTableFlags, PhysFrame, Size4KiB},
    VirtAddr,
};

/// Bytes of address space each BOOT service image may span (`loader::elf::pd_code_base`).
const WINDOW: u64 = 0x0100_0000;

/// Loads a BOOT service image at `load_base` under `pku_key`. The file is checked and
/// filled by the one loader programs and replaced services use (`sex_pdx::program_image`):
/// no segment both writable and executable, relocations inside the image, and no
/// WRPKRU/XRSTOR/XRSTORS in the relocated code (`sex_pdx::program_code`).
/// Frames are populated and relocated via HHDM before mapping in a single pass with
/// final PKU-tagged flags, so no stage-1 RW map or per-page invlpg is needed.
pub fn load_elf_for_pd(elf: &[u8], vas: &mut GlobalVas, pku_key: u8, load_base: VirtAddr) -> Result<(VirtAddr, Image), &'static str> {
    let image = program_image::parse(elf, WINDOW).map_err(|reject| {
        serial_println!("[boot.service.rejected] reason=image check={:?}", reject);
        "ELF: image refused"
    })?;
    let hhdm = crate::HHDM_REQUEST.response().ok_or("ELF: HHDM missing")?.offset;
    let base = load_base.as_u64();
    let segments = &image.segments[..image.count];
    let mut frames: alloc::vec::Vec<Option<PhysFrame<Size4KiB>>> = vec![None; image.pages() as usize];
    for s in segments {
        let (first, last) = (s.window / PAGE, (s.window + s.memory - 1) / PAGE);
        for idx in first..=last {
            let frame = vas.frame_allocator.allocate_frame().ok_or("Out of memory")?;
            let full = idx * PAGE >= s.window && (idx + 1) * PAGE <= s.window + s.file;
            if !full {
                unsafe { core::ptr::write_bytes((frame.start_address().as_u64() + hhdm) as *mut u8, 0, PAGE as usize); }
            }
            frames[idx as usize] = Some(frame);
        }
    }
    program_image::fill(elf, &image, base, |page, inside, bytes| {
        let Some(frame) = frames.get(page as usize).and_then(|f| *f) else { return false };
        let dst = (frame.start_address().as_u64() + hhdm + inside as u64) as *mut u8;
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()); }
        true
    })
    .map_err(|_| "ELF: fill failed")?;
    for (i, s) in segments.iter().enumerate() {
        if !s.executable { continue; }
        let mut scan = sex_pdx::program_code::Scan::new();
        let (mut off, end) = (s.window, s.window + s.memory);
        while off < end {
            let (idx, inside) = ((off / PAGE) as usize, (off % PAGE) as usize);
            let len = (end - off).min(PAGE - inside as u64) as usize;
            let frame = frames[idx].ok_or("ELF: missing frame")?;
            let slice = unsafe { core::slice::from_raw_parts((frame.start_address().as_u64() + hhdm + inside as u64) as *const u8, len) };
            if let Some(offset) = scan.feed(slice, false) {
                serial_println!("[boot.service.rejected] reason=key_instruction segment={} offset={:#x}", i, offset);
                return Err("ELF: code holds a protection-key instruction");
            }
            off += len as u64;
        }
    }
    for s in segments {
        let mut final_flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        if s.writable { final_flags |= PageTableFlags::WRITABLE; }
        if !s.executable { final_flags |= PageTableFlags::NO_EXECUTE; }
        let tagged = PageTableFlags::from_bits_retain(
            crate::app_resource_state::final_elf_flags(final_flags.bits(), pku_key),
        );
        let (first, last) = (s.window / PAGE, (s.window + s.memory - 1) / PAGE);
        for idx in first..=last {
            let frame = frames[idx as usize].ok_or("ELF: missing frame")?;
            let page = Page::<Size4KiB>::containing_address(load_base + idx * PAGE);
            unsafe {
                vas.mapper.map_to(page, frame, tagged, &mut vas.frame_allocator)
                    .map_err(|_| "Mapping failed")?.ignore();
            }
        }
        crate::views::mapped((load_base + s.window).as_u64(), s.memory);
    }
    Ok((load_base + image.entry, image))
}

/// Loads a BOOT domain ELF into the Global SAS, creates its guard-page stack,
/// captures its pristine image for restart, and verifies an executable user entry.
pub fn load_elf(path: &str, pd_id: u32, domain_id: u8, pku_key: u8) -> Result<(VirtAddr, u64), &'static str> {
    let start_ticks = crate::hal::get_monotonic_counter();
    let code_base = 0x4000_0000 + ((domain_id as u64).saturating_sub(1) * WINDOW);
    let stack_top = 0x7000_0000_0000 + ((domain_id as u64).saturating_sub(1) * WINDOW) + 0x0010_0000;
    serial_println!("sasos.layout pd_id={} name={} base={:#x} entry=pending stack={:#x}", pd_id, path, code_base, stack_top);

    let module = crate::MODULE_REQUEST.response()
        .and_then(|mods| mods.modules().iter().find(|m| m.path() == path))
        .ok_or("loader: module not found in limine list")?;
    let elf_data = module.data();

    let (entry, image) = {
        let mut vas_lock = crate::memory::manager::GLOBAL_VAS.lock();
        let vas = vas_lock.as_mut().ok_or("loader: VAS not initialized")?;
        let loaded = load_elf_for_pd(elf_data, vas, pku_key, VirtAddr::new(code_base))?;
        let stack_flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;
        vas.map_pku_range(VirtAddr::new(stack_top - (64 * 1024)), 64 * 1024, stack_flags, pku_key)?;
        loaded
    };
    if !crate::app_resources::is_program_slot(pd_id) { crate::service_stack::register(pd_id, stack_top); }
    crate::app_resources::capture_boot_image(pd_id, pku_key, image.segments[..image.count].iter().map(|s| (s.window, s.memory)), code_base, stack_top)?;
    serial_println!("loader: done path={} elapsed_ticks={}", path, crate::hal::get_monotonic_counter().saturating_sub(start_ticks));
    Ok((entry, stack_top))
}

pub fn assert_user_rip_mapped_executable(pd_id: u32, entry: VirtAddr) -> Result<(), &'static str> {
    let pte = crate::memory::manager::read_pte_flags(entry)?;
    let (present, writable, user, nx) = ((pte & 1) != 0, (pte & 2) != 0, (pte & 4) != 0, (pte & (1u64 << 63)) != 0);
    serial_println!("loader: entry.assert rip={:#x} pte={:#x} present={} user={} writable={} nx={}", entry.as_u64(), pte, present, user, writable, nx);
    serial_println!("loader: entry.assert.pd_id={}", pd_id);
    if !present || !user || nx { return Err("loader: entrypoint mapping not user-executable"); }
    Ok(())
}
