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
