use crate::memory::manager::GlobalVas;
use crate::serial_println;
use sex_pdx::program_image::{self, Image};
use x86_64::{structures::paging::PageTableFlags, VirtAddr};

/// Bytes of address space each BOOT service image may span (`loader::elf::pd_code_base`).
const WINDOW: u64 = 0x0100_0000;

/// Loads a BOOT service image at `load_base` under `pku_key`. The file is checked and
/// filled by the one loader programs and replaced services use (`sex_pdx::program_image`):
/// no segment both writable and executable, relocations inside the image, and no
/// WRPKRU/XRSTOR/XRSTORS in the relocated code (`sex_pdx::program_code`).
pub fn load_elf_for_pd(elf: &[u8], vas: &mut GlobalVas, pku_key: u8, load_base: VirtAddr) -> Result<(VirtAddr, Image), &'static str> {
    let image = program_image::parse(elf, WINDOW).map_err(|reject| {
        serial_println!("[boot.service.rejected] reason=image check={:?}", reject);
        "ELF: image refused"
    })?;
    let base = load_base.as_u64();
    let segments = &image.segments[..image.count];
    // Stage 1: supervisor-writable user pages, zeroed past the file's bytes.
    let stage = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::USER_ACCESSIBLE;
    for s in segments {
        let at = load_base + s.window;
        vas.map_pku_range(at, s.memory, stage, pku_key)?;
        crate::smap::user(|| unsafe { core::ptr::write_bytes(at.as_mut_ptr::<u8>().add(s.file as usize), 0, (s.memory - s.file) as usize) });
    }
    program_image::fill(elf, &image, base, |page, inside, bytes| {
        let to = (base + page * program_image::PAGE) as *mut u8;
        crate::smap::user(|| unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), to.add(inside), bytes.len()) });
        true
    })
    .map_err(|_| "ELF: fill failed")?;
    for (i, s) in segments.iter().enumerate() {
        let at = load_base + s.window;
        if s.executable {
            let code = unsafe { core::slice::from_raw_parts(at.as_ptr::<u8>(), s.memory as usize) };
            if let Some(offset) = sex_pdx::program_code::Scan::new().feed(code, false) {
                serial_println!("[boot.service.rejected] reason=key_instruction segment={} offset={:#x}", i, offset);
                return Err("ELF: code holds a protection-key instruction");
            }
        }
        let mut final_flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        if s.writable { final_flags |= PageTableFlags::WRITABLE; }
        if !s.executable { final_flags |= PageTableFlags::NO_EXECUTE; }
        use x86_64::structures::paging::{Mapper, Page, Size4KiB};
        let pages = Page::<Size4KiB>::range_inclusive(Page::containing_address(at), Page::containing_address(at + (s.memory - 1)));
        for page in pages {
            unsafe {
                vas.mapper
                    .update_flags(page, PageTableFlags::from_bits_retain(crate::app_resource_state::final_elf_flags(final_flags.bits(), pku_key)))
                    .map_err(|_| "ELF: update_flags failed")?
                    .flush();
            }
        }
    }
    Ok((load_base + image.entry, image))
}
