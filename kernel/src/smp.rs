// SPDX-License-Identifier: GPL-3.0-only
//! Starts the other cores. Each gets its own GDT, TSS, kernel stack and CoreLocal,
//! and the boot core's control registers. All answer TLB shootdowns, so a page removed
//! on one core is gone on all of them. Core 1 is the guest core and runs program
//! records, away from the desktop. Cores 2 and up run the services that have moved, apps
//! and programs.
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use limine::mp::MpInfo;
use limine::request::MpResponse;
use sex_kernel_rules::smp_mem_rules::smp as smp_rules;

pub use sex_kernel_rules::smp_mem_rules::smp::{PREEMPT_VECTOR, WAKE_VECTOR};

pub static ONLINE: AtomicU32 = AtomicU32::new(1);
static CR3: AtomicU64 = AtomicU64::new(0);
static CR0: AtomicU64 = AtomicU64::new(0);
static CR4: AtomicU64 = AtomicU64::new(0);
static EFER: AtomicU64 = AtomicU64::new(0);
static XCR0: AtomicU64 = AtomicU64::new(0);
static NEXT_CORE: AtomicU32 = AtomicU32::new(1);
static GUEST: AtomicU32 = AtomicU32::new(0);
/// Where records run: core 1, or core 0 on a machine with only one.
pub fn guest_core() -> u32 { GUEST.load(Ordering::Acquire) }
/// Services that run away from core 0, as domain ids. Shell and Display stay: the
/// kernel's lifecycle paths and the desktop's hot path still assume core 0. Network,
/// Files, Storage and the disk driver moved first; the hardware drivers that probe at
/// boot (USB with its port resets, Bell with its codecs, ACPI with its AML, Cufflinks)
/// follow, so on 3 or more cores they bring their devices up while core 0 paints the
/// desktop instead of taking turns with it.
const MOVED: [u64; 8] = [
    13, 11, 8, 2,
    5, 10, sex_pdx::power::ACPI_SERVICE_PD as u64, sex_pdx::bt_hci::CUFFLINKS_PD as u64,
];
/// The core a domain's task belongs to.
pub fn home_core(pd: u64) -> u32 { program_core(logical_home(pd)) }
/// Program cores in preference order: `PROGRAM_ORDER[i]` is the physical core behind
/// logical core `2 + i`, highest boost first (AMD preferred cores, Turbo Boost Max),
/// so a lone busy program lands on the fastest core. Identity until ranked.
static PROGRAM_ORDER: [AtomicU32; smp_rules::MAX_CORES] = [const { AtomicU32::new(0) }; smp_rules::MAX_CORES];
/// The physical core behind a logical one (0 and 1 are themselves).
pub fn program_core(logical: u32) -> u32 {
    smp_rules::resolve_program_core(logical, &PROGRAM_ORDER)
}
fn rank_program_cores(online: u32) {
    if let Some((n, first, worst, best)) = smp_rules::rank_program_cores(online, crate::hal::acpi::highest_perf, &PROGRAM_ORDER) {
        crate::serial_println!(
            "[smp.preferred] program_cores={} first={} highest_perf={}..{} ranked={}",
            n, first, worst, best, (best != worst) as u8
        );
    }
}
/// The logical core a domain's task belongs to, before preference order.
pub fn logical_home(pd: u64) -> u32 {
    // Apps of every incarnation and programs leave the desktop's core and spread by domain.
    smp_rules::resolve_logical_home(
        pd,
        crate::program_records::is_record(pd),
        guest_core(),
        COVERED_SPARE.load(Ordering::Acquire),
        sex_pdx::app_catalog::app_of(pd as u32).is_some(),
        &MOVED,
    )
}
static LAPIC_OF: [AtomicU32; smp_rules::MAX_CORES] = [const { AtomicU32::new(0) }; smp_rules::MAX_CORES];
pub fn local_apic_of(core: u32) -> Option<u32> {
    smp_rules::lapic_id_for_core(core, &LAPIC_OF)
}
static COVERED_SPARE: AtomicU32 = AtomicU32::new(0);
/// Cores programs and their workers run on (2 and up); 0 on machines with two or fewer.
pub fn program_cores() -> u32 { COVERED_SPARE.load(Ordering::Acquire) }

pub fn boot_aps(smp: &MpResponse) {
    use x86_64::registers::control::{Cr0, Cr3, Cr4};
    use x86_64::registers::model_specific::Efer;
    CR3.store(Cr3::read().0.start_address().as_u64(), Ordering::Release);
    CR0.store(Cr0::read().bits(), Ordering::Release);
    CR4.store(Cr4::read().bits(), Ordering::Release);
    EFER.store(Efer::read().bits(), Ordering::Release);
    if Cr4::read().contains(x86_64::registers::control::Cr4Flags::OSXSAVE) {
        XCR0.store(x86_64::registers::xcontrol::XCr0::read().bits(), Ordering::Release);
    }
    let bsp_id = smp.bsp_lapic_id;
    LAPIC_OF[0].store(bsp_id + 1, Ordering::Release);
    let mut expected = 1u32;
    for cpu in smp.cpus() {
        if cpu.lapic_id == bsp_id { continue; }
        // One at a time: a core's setup takes the heap and address space locks.
        cpu.bootstrap(limine_ap_entry, 0);
        expected += 1;
        let mut spins = 0u64;
        while ONLINE.load(Ordering::Acquire) < expected {
            core::hint::spin_loop();
            spins += 1;
            assert!(spins < 40_000_000_000, "SMP_CORE_NEVER_ONLINE");
        }
    }
    if ONLINE.load(Ordering::Acquire) > 1 { GUEST.store(1, Ordering::Release); }
    rank_program_cores(ONLINE.load(Ordering::Acquire));
    COVERED_SPARE.store(ONLINE.load(Ordering::Acquire).saturating_sub(2), Ordering::Release);
    tlb::set_covered(ONLINE.load(Ordering::Acquire));
    crate::serial_println!("[smp.online] cores={} present={}", ONLINE.load(Ordering::Acquire), smp.cpus().len());
}

extern "C" fn limine_ap_entry(info: &MpInfo) -> ! {
    use x86_64::registers::control::{Cr0, Cr0Flags, Cr3, Cr4, Cr4Flags};
    use x86_64::registers::model_specific::{Efer, EferFlags};
    use x86_64::registers::xcontrol::{XCr0, XCr0Flags};
    x86_64::instructions::interrupts::disable();
    unsafe {
        Efer::write(EferFlags::from_bits_truncate(EFER.load(Ordering::Acquire)));
        Cr0::write(Cr0Flags::from_bits_truncate(CR0.load(Ordering::Acquire)));
        Cr4::write(Cr4Flags::from_bits_truncate(CR4.load(Ordering::Acquire)));
        let xcr0 = XCR0.load(Ordering::Acquire);
        if xcr0 != 0 { XCr0::write(XCr0Flags::from_bits_truncate(xcr0)); }
        // One address space: the bootloader hands every core the same root.
        assert_eq!(Cr3::read().0.start_address().as_u64(), CR3.load(Ordering::Acquire), "SMP_SECOND_TRANSLATION_ROOT");
        let tss = crate::gdt::init_core();
        crate::interrupts::init_idt();
        let core = NEXT_CORE.fetch_add(1, Ordering::Relaxed);
        crate::core_local::CoreLocal::init_with_tss(core, tss);
        LAPIC_OF[core as usize].store(info.lapic_id + 1, Ordering::Release);
        crate::serial_println!("[smp.core.online] core={} lapic={}", core, info.lapic_id);
    }
    crate::apic::enable_local();
    crate::apic::start_local_timer();
    crate::hal::acpi::cpu_init_local();
    ONLINE.fetch_add(1, Ordering::Release);
    unsafe {
        // The timer wakes this core until BOOT is done; its handler defers until then.
        while (crate::ipc::BOOT_CONTROLLER.phase() as u8) < (crate::ipc::BootPhase::SchedulerRunning as u8)
            || !crate::core_local::INITIALIZED.load(Ordering::Acquire) {
            x86_64::instructions::interrupts::enable_and_hlt();
            x86_64::instructions::interrupts::disable();
        }
    }
    crate::scheduler::idle_core()
}

/// True when every core that has ever started answers shootdowns. Code that retires
/// pages checks this and refuses otherwise, rather than leave a stale translation.
pub fn shootdown_covers_all() -> bool {
    smp_rules::shootdown_covers_all(
        crate::core_local::INITIALIZED_CORES.load(Ordering::Acquire),
        tlb::covered(),
    )
}

pub mod tlb {
    use core::sync::atomic::Ordering;
    use sex_kernel_rules::smp_mem_rules::smp as smp_rules;

    pub const VECTOR: u8 = smp_rules::TLB_VECTOR;
    /// Past this many pages one request for everything is cheaper than one per page.
    pub const BATCH: usize = smp_rules::TLB_BATCH;
    static STATE: smp_rules::TlbShootdownState = smp_rules::TlbShootdownState::new();

    pub(super) fn set_covered(n: u32) { STATE.covered.store(n, Ordering::Release); }
    pub(super) fn covered() -> u32 { STATE.covered.load(Ordering::Acquire) }

    // User pages are never global, so reloading CR3 drops all of them; with PCIDs,
    // `views` also flushes this core's other views when it next enters them.
    fn invalidate(va: u64) { crate::views::invalidate(va) }
    fn local_id() -> usize { crate::apic::local_id() as usize }
    fn send_ipi() { crate::apic::send_to_others(VECTOR) }
    fn without_interrupts(f: &mut dyn FnMut()) { x86_64::instructions::interrupts::without_interrupts(f); }

    /// Answer a request not yet answered here. Touches no per-core GS data, since an
    /// interrupt from user mode arrives with the user's GS still loaded.
    pub fn service() { STATE.service(local_id(), invalidate); }

    /// Remove `va`'s translation on every core. Returns after all have done so. Waits
    /// with interrupts off, so while waiting it answers requests from other cores.
    pub fn flush(va: u64) {
        STATE.request(va & !0xFFF, local_id, invalidate, send_ipi, without_interrupts);
    }

    /// Removes every page's translation on every core with one request when there are
    /// many, so ending a big program costs one round of interrupts, not one per page.
    /// Callers clear all the leaves first; frames are reusable once this returns.
    pub fn flush_pages(count: usize, pages: impl Iterator<Item = u64>) {
        STATE.flush_pages(count, pages, local_id, invalidate, send_ipi, without_interrupts);
    }

    /// Only this core's translations, for pages only this core can have used.
    pub fn flush_pages_local(count: usize, pages: impl Iterator<Item = u64>) {
        smp_rules::TlbShootdownState::flush_pages_local(count, pages, invalidate);
    }

    pub fn sent() -> u64 { STATE.sent() }
}
