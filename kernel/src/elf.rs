use crate::memory::manager::GlobalVas;
use crate::{boot_trace, serial_println};
use sex_kernel_rules::trap_elf_rules::elf as elf_rules;
pub use sex_kernel_rules::trap_elf_rules::elf::{
    DynamicEntry, ElfHeader, PF_R, PF_W, PF_X, PT_DYNAMIC, PT_LOAD, ProgramHeader, RelaEntry,
};
use x86_64::{
    VirtAddr,
    structures::paging::{Mapper, Page, PageTableFlags, Size4KiB},
};

pub fn load_elf_for_pd(
    elf_data: &[u8],
    vas: &mut GlobalVas,
    pku_key: u8,
    load_base: VirtAddr,
) -> Result<VirtAddr, &'static str> {
    // 1. Validate ELF magic
    let header = elf_rules::parse_header(elf_data)?;
    let min_vaddr = elf_rules::load_bias(elf_data, &header)?;
    boot_trace!(
        "ELF: Valid header. Entry point: {:#x} min_vaddr={:#x}",
        header.entry,
        min_vaddr
    );

    // 2. Iterate through program headers
    let map_flags = PageTableFlags::from_bits_retain(elf_rules::STAGE1_MAP_FLAGS);
    elf_rules::for_each_load_segment(elf_data, &header, load_base.as_u64(), min_vaddr, |seg| {
        let segment_vaddr = VirtAddr::new(seg.segment_vaddr);
        boot_trace!(
            "ELF: Loading segment: vaddr={:#x}, memsz={:#x} (Key: {})",
            seg.segment_vaddr,
            seg.p_memsz,
            pku_key
        );

        // Stage-1 mapping for kernel copy path: supervisor writable.
        // Keep USER at stage-1 so upper-level page-table entries are user-capable.
        // x86 requires U/S permission on every level for CPL3 fetch/access.
        // Final user-visible segment policy.
        let final_flags = PageTableFlags::from_bits_retain(seg.final_pte_flags);
        boot_trace!("{}", seg);
        boot_trace!(
            "loader.map relocated old_va={:#x} -> new_va={:#x} flags={:?}",
            seg.p_vaddr,
            seg.segment_vaddr,
            final_flags
        );

        boot_trace!("   → Mapping range...");
        vas.map_pku_range(segment_vaddr, seg.p_memsz, map_flags, pku_key)?;
        boot_trace!("   → Mapping complete. Copying data to {:#x}...", seg.segment_vaddr);

        let dest = segment_vaddr.as_mut_ptr::<u8>();
        let src = seg.src_slice(elf_data);
        let zero_len = seg.zero_len();

        // The segment's pages are user pages this loader just mapped.
        crate::smap::user(|| unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), dest, src.len());
            if zero_len > 0 {
                core::ptr::write_bytes(dest.add(src.len()), 0, zero_len);
            }
        });
        boot_trace!("   → Copy complete.");

        let start_page = Page::<Size4KiB>::containing_address(segment_vaddr);
        let end_page = Page::<Size4KiB>::containing_address(VirtAddr::new(seg.last_byte_vaddr()));
        let pku_final = PageTableFlags::from_bits_retain(
            crate::app_resource_state::final_elf_flags(seg.final_pte_flags, pku_key),
        );
        for page in Page::range_inclusive(start_page, end_page) {
            unsafe {
                vas.mapper
                    .update_flags(page, pku_final)
                    .map_err(|_| "ELF: update_flags failed")?
                    .flush();
            }
        }
        boot_trace!("   → Finalized segment flags={:?}", final_flags);

        if seg.contains_addr(0x4000_0000) {
            match crate::memory::manager::read_pte_flags(VirtAddr::new(0x4000_0000)) {
                Ok(pte) => { boot_trace!("ELF: final PTE @0x40000000 = {:#x}", pte); }
                Err(e) => { serial_println!("ELF: final PTE @0x40000000 unavailable: {}", e); }
            }
        }
        Ok(())
    })?;

    // 3. Apply R_X86_64_RELATIVE relocations from PT_DYNAMIC.
    //    PIE binaries store function pointers and data addresses in GOT/data sections
    //    that must be rebased to the runtime load_base. Without this, any call through
    //    an unrelocated GOT entry (vtable, trait method, etc.) jumps to a wrong address.
    //    The rela offset field is the virtual address (pre-relocation) of the 8-byte
    //    slot to patch; each slot receives load_base + addend.
    //    Offsets in BSS (beyond p_filesz) are zeroed during load and must be set here.
    match elf_rules::plan_dynamic_relocations(elf_data, &header) {
        elf_rules::DynamicRelaPlan::Table { file_off, count, ent_size } => {
            let applied = elf_rules::for_each_relative_reloc(
                elf_data,
                file_off,
                count,
                ent_size,
                load_base.as_u64(),
                min_vaddr,
                |target_vaddr, write_val| {
                    // Relocations patch the image's own user pages.
                    crate::smap::user(|| unsafe {
                        core::ptr::write_volatile(target_vaddr as *mut u64, write_val)
                    });
                },
            );
            boot_trace!("ELF: applied {} R_X86_64_RELATIVE relocations", applied);
        }
        elf_rules::DynamicRelaPlan::NotInLoadSegment => {
            serial_println!("ELF: R_X86_64_RELATIVE table not in LOAD segment, skipping");
        }
        elf_rules::DynamicRelaPlan::None => {}
    }

    // BOOT services keep the programs' rule (sex_pdx::program_code): no code segment that is
    // also writable, and no WRPKRU/XRSTOR/XRSTORS in code, checked on the relocated bytes.
    elf_rules::check_exec_segments(
        elf_data,
        &header,
        load_base.as_u64(),
        min_vaddr,
        |i, at, memsz| {
            let code = unsafe { core::slice::from_raw_parts(at as *const u8, memsz) };
            if let Some(offset) = sex_pdx::program_code::Scan::new().feed(code, false) {
                serial_println!(
                    "[boot.service.rejected] reason=key_instruction segment={} offset={:#x}",
                    i,
                    offset
                );
                return Err("ELF: code holds a protection-key instruction");
            }
            Ok(())
        },
    )?;

    Ok(VirtAddr::new(elf_rules::relocated_entry(
        &header,
        load_base.as_u64(),
        min_vaddr,
    )))
}
