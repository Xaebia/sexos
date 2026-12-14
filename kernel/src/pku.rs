pub const KERNEL: u8 = 0;
pub const SEXDISPLAY: u8 = 1;
pub const SEXFILES: u8 = 3;
pub const SHARED: u8 = 14;
pub const UNTRUSTED: u8 = 15;

use core::sync::atomic::{AtomicU8, Ordering};

/// Runtime gate used by naked interrupt/syscall assembly paths.
/// 1 => rdpkru/wrpkru instructions are valid on this CPU.
#[unsafe(no_mangle)]
pub static PKU_ENABLED: AtomicU8 = AtomicU8::new(0);

/// Checks if the CPU supports Memory Protection Keys (PKU).
pub fn is_pku_supported() -> bool {
    use raw_cpuid::CpuId;
    let cpuid = CpuId::new();
    if let Some(features) = cpuid.get_extended_feature_info() {
        features.has_pku()
    } else {
        false
    }
}

/// Enables Memory Protection Keys (PKU) in the CR4 register.
pub unsafe fn enable_pku() {
    use x86_64::registers::control::{Cr4, Cr4Flags};
    let mut flags = Cr4::read();
    flags.insert(Cr4Flags::PROTECTION_KEY_USER);
    Cr4::write(flags);
    crate::serial_println!("PKU: Protection Keys enabled in CR4.");
}

#[inline(always)]
pub fn set_pku_enabled(enabled: bool) {
    PKU_ENABLED.store(enabled as u8, Ordering::Release);
}

#[inline(always)]
pub unsafe fn rdpkru() -> u32 {
    if PKU_ENABLED.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let pkru: u32;
    core::arch::asm!(
        "xor ecx, ecx",
        "rdpkru",
        out("eax") pkru,
        out("edx") _,
        out("ecx") _,
        options(nomem, nostack, preserves_flags)
    );
    pkru
}

#[inline(always)]
pub unsafe fn wrpkru(mask: u32) {
    if PKU_ENABLED.load(Ordering::Acquire) == 0 {
        let _ = mask;
        return;
    }
    core::arch::asm!(
        "xor ecx, ecx",
        "xor edx, edx",
        "wrpkru",
        in("eax") mask,
        out("ecx") _,
        out("edx") _,
        options(nomem, nostack)
    );
}


#[inline(always)]
pub unsafe fn get_pkru() -> u32 {
    rdpkru()
}

/// A wrapper around the PKRU register.
pub struct Pkru(pub u32);





/// Replaces the huge-page entry at `slot` (`size` bytes, 1 GiB or 2 MiB) with a table
/// of 512 entries mapping the same frames with the same flags: 2 MiB pages, or 4 KiB
/// ones, whose PAT bit is bit 7 instead of 12. Returns the new entry.
unsafe fn split_huge(slot: *mut u64, size: u64, va: u64) -> u64 {
    let hhdm = crate::HHDM_REQUEST.response().unwrap().offset;
    let entry = *slot;
    let (child, base) = (size >> 9, entry & 0x000F_FFFF_FFFF_F000 & !(size - 1));
    let mut flags = entry & !0x000F_FFFF_FFFF_F000;
    if child == 4096 { flags &= !(1 << 7); if entry & (1 << 12) != 0 { flags |= 1 << 7; } } else { flags |= entry & (1 << 12); }
    let table = crate::memory::allocator::GLOBAL_ALLOCATOR.alloc(0).expect("PKU_SPLIT_TABLE");
    let leaves = (table + hhdm) as *mut u64;
    for i in 0..512 { *leaves.add(i) = base + i as u64 * child | flags; }
    let new = table | 0x3;
    *slot = new;
    core::arch::asm!("invlpg [{0}]", in(reg) va, options(nostack, preserves_flags));
    new
}

/// Set USER_ACCESSIBLE, WRITABLE, NO_EXECUTE, and PKEY across `[start, end)` in 2 MiB
/// page-table blocks, splitting 1 GiB / 2 MiB huge pages once per covered block.
/// Must be called from ring 0 (kernel context).
pub unsafe fn set_range_user_accessible(start: u64, end: u64, pkey: u8) {
    use x86_64::registers::control::Cr3;
    let mut va = start & !0xFFF;
    let end = end & !0xFFF;
    if va >= end { return; }
    let hhdm = crate::HHDM_REQUEST.response().unwrap().offset;
    let (pml4_phys, _) = Cr3::read();
    let pml4_virt = (pml4_phys.start_address().as_u64() + hhdm) as *mut u64;
    let key_bits = (pkey as u64 & 0xF) << 59;

    while va < end {
        let pml4_idx = ((va >> 39) & 0x1FF) as usize;
        let pdpt_idx = ((va >> 30) & 0x1FF) as usize;
        let pd_idx   = ((va >> 21) & 0x1FF) as usize;
        let next_2m  = ((va >> 21) + 1) << 21;
        let block_end = end.min(next_2m);

        let mut pml4e = *pml4_virt.add(pml4_idx);
        if (pml4e & 1) == 0 { va = block_end; continue; }
        pml4e |= 0x6;
        *pml4_virt.add(pml4_idx) = pml4e;

        let pdpt_virt = ((pml4e & 0xFFFF_FFFF_FFFF_F000) + hhdm) as *mut u64;
        let mut pdpte = *pdpt_virt.add(pdpt_idx);
        if (pdpte & 1) == 0 { va = block_end; continue; }
        // A huge page is split first, before any bit changes: the user bit and key go on
        // the range's 4 KiB pages only, never on whatever else shares the huge page (audit S17).
        if (pdpte & (1 << 7)) != 0 { pdpte = split_huge(pdpt_virt.add(pdpt_idx), 1 << 30, va); }
        pdpte |= 0x6;
        *pdpt_virt.add(pdpt_idx) = pdpte;

        let pd_virt = ((pdpte & 0xFFFF_FFFF_FFFF_F000) + hhdm) as *mut u64;
        let mut pde = *pd_virt.add(pd_idx);
        if (pde & 1) == 0 { va = block_end; continue; }
        if (pde & (1 << 7)) != 0 { pde = split_huge(pd_virt.add(pd_idx), 1 << 21, va); }
        pde |= 0x6;
        *pd_virt.add(pd_idx) = pde;

        let pt_virt = ((pde & 0xFFFF_FFFF_FFFF_F000) + hhdm) as *mut u64;
        let pt_start = ((va >> 12) & 0x1FF) as usize;
        let pt_count = ((block_end - va) >> 12) as usize;
        for pt_idx in pt_start..pt_start + pt_count {
            let pte = *pt_virt.add(pt_idx);
            if (pte & 1) == 0 { continue; }
            *pt_virt.add(pt_idx) = ((pte | 0x6 | (1 << 63)) & !(0xF << 59)) | key_bits;
        }
        va = block_end;
    }
    crate::views::invalidate(u64::MAX);
}
