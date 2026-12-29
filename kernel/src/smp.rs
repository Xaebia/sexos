// SPDX-License-Identifier: GPL-3.0-only
//! Starts the other cores. Each gets its own GDT, TSS, kernel stack and CoreLocal,
//! and the boot core's control registers. All answer TLB shootdowns, so a page removed
//! on one core is gone on all of them. Core 1 is the guest core and runs program
//! records, away from the desktop. Cores 2 and up run the services that have moved, apps
//! and programs.
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use limine::mp::MpInfo;
use limine::request::MpResponse;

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
pub const WAKE_VECTOR: u8 = 0xF1;
/// Asks a core to let a just-woken interactive task run now (scheduler latency classes).
pub const PREEMPT_VECTOR: u8 = 0xF2;
/// Parks APs before system suspend (s2idle / S3) until BSP wakes them.
pub const PARK_VECTOR: u8 = 0xF3;

static AP_PARK_REQUEST: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
static AP_PARKED_CORES: AtomicU32 = AtomicU32::new(0);
static AP_CORE_LOCAL: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
static AP_GDT_BASE: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
static AP_GDT_LIMIT: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];
static AP_S3_ACK: AtomicU32 = AtomicU32::new(0);
static AP_SAVED_PAT: AtomicU64 = AtomicU64::new(0);
static AP_SAVED_APIC_X2: AtomicU64 = AtomicU64::new(0);
static AP_SAVED_STAR: AtomicU64 = AtomicU64::new(0);
static AP_SAVED_LSTAR: AtomicU64 = AtomicU64::new(0);
static AP_SAVED_SFMASK: AtomicU64 = AtomicU64::new(0);
/// Services that run away from core 0, as domain ids. Shell and Display stay: the
/// kernel's lifecycle paths and the desktop's hot path still assume core 0. Network,
/// Files, Storage and the disk driver moved first; the hardware drivers that probe at
/// boot (USB with its port resets, Bell with its codecs, ACPI with its AML, Cufflinks)
/// follow, so on 3 or more cores they bring their devices up while core 0 paints the
/// desktop instead of taking turns with it. The RTX's service is called several times
/// a frame by every 3D program, which must not wait for Display's drawing.
const MOVED: [u64; 9] = [
    13, 11, 8, 2,
    5, 10, sex_pdx::power::ACPI_SERVICE_PD as u64, sex_pdx::bt_hci::CUFFLINKS_PD as u64,
    sex_pdx::nvidia_gpu::GPU_PD as u64,
];
/// The core a domain's task belongs to.
pub fn home_core(pd: u64) -> u32 { program_core(logical_home(pd)) }
/// Program cores in preference order: `PROGRAM_ORDER[i]` is the physical core behind
/// logical core `2 + i`, highest boost first (AMD preferred cores, Turbo Boost Max),
/// so a lone busy program lands on the fastest core. Identity until ranked.
static PROGRAM_ORDER: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];
/// The physical core behind a logical one (0 and 1 are themselves).
pub fn program_core(logical: u32) -> u32 {
    match logical.checked_sub(2).and_then(|i| PROGRAM_ORDER.get(i as usize)) {
        Some(c) => match c.load(Ordering::Acquire) { 0 => logical, c => c },
        None => logical,
    }
}
fn rank_program_cores(online: u32) {
    let mut order = [0u32; 256];
    let n = online.saturating_sub(2).min(256) as usize;
    for (i, slot) in order[..n].iter_mut().enumerate() { *slot = 2 + i as u32; }
    // Stable: equal cores keep their order, so machines without ranking are unchanged.
    order[..n].sort_by_key(|&c| core::cmp::Reverse(crate::hal::acpi::highest_perf(c)));
    for (i, &c) in order[..n].iter().enumerate() { PROGRAM_ORDER[i].store(c, Ordering::Release); }
    if n > 0 {
        let (best, worst) = (crate::hal::acpi::highest_perf(order[0]), crate::hal::acpi::highest_perf(order[n - 1]));
        crate::serial_println!("[smp.preferred] program_cores={} first={} highest_perf={}..{} ranked={}", n, order[0], worst, best, (best != worst) as u8);
    }
}
/// The logical core a domain's task belongs to, before preference order.
pub fn logical_home(pd: u64) -> u32 {
    if crate::program_records::is_record(pd) { return guest_core(); }
    let spare = COVERED_SPARE.load(Ordering::Acquire);
    if spare == 0 { return 0; }
    // Apps of every incarnation follow, spread by domain.
    if sex_pdx::app_catalog::app_of(pd as u32).is_some_and(|app| app != sex_pdx::app_catalog::App::Program) { return 2 + pd as u32 % spare; }
    // Programs leave the desktop's core too; rows sharing a key each run in their own
    // view (`views`), so they spread like any other.
    if sex_pdx::app_catalog::app_of(pd as u32) == Some(sex_pdx::app_catalog::App::Program) { return 2 + pd as u32 % spare; }
    match MOVED.iter().position(|m| *m == pd) { Some(index) => 2 + index as u32 % spare, None => 0 }
}
static LAPIC_OF: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];
pub fn local_apic_of(core: u32) -> Option<u32> {
    LAPIC_OF.get(core as usize)?.load(Ordering::Acquire).checked_sub(1)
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
    if bsp_id >= 256 || smp.cpus().iter().any(|c| c.lapic_id >= 256) {
        tlb::HIGH_LAPIC.store(true, Ordering::Release);
    }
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
    tlb::COVERED.store(ONLINE.load(Ordering::Acquire), Ordering::Release);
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
        let (tss, gdt_base, gdt_limit) = crate::gdt::init_core();
        crate::interrupts::init_idt();
        let core = NEXT_CORE.fetch_add(1, Ordering::Relaxed);
        crate::core_local::CoreLocal::init_with_tss(core, tss);
        AP_CORE_LOCAL[core as usize].store(x86_64::registers::model_specific::GsBase::read().as_u64(), Ordering::Release);
        AP_GDT_BASE[core as usize].store(gdt_base, Ordering::Release);
        AP_GDT_LIMIT[core as usize].store(gdt_limit as u32, Ordering::Release);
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
    tlb::forget_all();
    crate::scheduler::idle_core()
}

/// True when every core that has ever started answers shootdowns. Code that retires
/// pages checks this and refuses otherwise, rather than leave a stale translation.
pub fn shootdown_covers_all() -> bool {
    crate::core_local::INITIALIZED_CORES.load(Ordering::Acquire) == tlb::COVERED.load(Ordering::Acquire).max(1)
}

pub mod tlb {
    use core::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
    pub const VECTOR: u8 = 0xF0;
    pub static COVERED: AtomicU32 = AtomicU32::new(0);
    pub static HIGH_LAPIC: AtomicBool = AtomicBool::new(false);
    static LOCK: AtomicBool = AtomicBool::new(false);
    static PAGE: AtomicU64 = AtomicU64::new(0);
    static GENERATION: AtomicU64 = AtomicU64::new(0);
    static OWED: AtomicU32 = AtomicU32::new(0);
    static SERVED: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
    static SERVED_HIGH: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
    static TARGET_MASK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static TARGET_ALL: AtomicBool = AtomicBool::new(false);
    static TARGET_PCID: AtomicU16 = AtomicU16::new(0);
    static SENT: AtomicU64 = AtomicU64::new(0);

    /// A request for every translation, not one page: `PAGE` holds this instead of an address.
    const EVERYTHING: u64 = u64::MAX;
    /// Past this many pages one request for everything is cheaper than one per page.
    pub const BATCH: usize = 8;
    // User pages are never global, so reloading CR3 drops all of them; with PCIDs,
    // `views` also flushes this core's other views when it next enters them.
    fn invalidate(va: u64) { crate::views::invalidate(va) }

    fn served_slot(id: u32) -> Option<&'static AtomicU64> {
        if (id as usize) < 256 { return Some(&SERVED[id as usize]); }
        let n = super::ONLINE.load(Ordering::Acquire).min(256);
        let c = (0..n).find(|&c| super::local_apic_of(c) == Some(id))?;
        Some(&SERVED_HIGH[c as usize])
    }

    /// Answer a request not yet answered here. Touches no per-core GS data, since an
    /// interrupt from user mode arrives with the user's GS still loaded.
    pub fn service() {
        let generation = GENERATION.load(Ordering::Acquire);
        if generation == 0 { return; }
        let id = crate::apic::local_id();
        let Some(slot) = served_slot(id) else { return; };
        if slot.load(Ordering::Relaxed) >= generation { return; }
        let targeted = TARGET_ALL.load(Ordering::Acquire)
            || ((id as usize) < 256 && (TARGET_MASK[(id / 64) as usize].load(Ordering::Acquire) & (1u64 << (id & 63))) != 0);
        if GENERATION.load(Ordering::Acquire) != generation { return; }
        slot.store(generation, Ordering::Relaxed);
        if !targeted { return; }
        let pcid = TARGET_PCID.load(Ordering::Acquire);
        if pcid != 0 { crate::views::invalidate_pcid(pcid); } else { invalidate(PAGE.load(Ordering::Acquire)); }
        OWED.fetch_sub(1, Ordering::AcqRel);
    }

    /// Remove `va`'s translation on every core. Returns after all have done so. Waits
    /// with interrupts off, so while waiting it answers requests from other cores.
    pub fn flush(va: u64) { request(va & !0xFFF) }

    /// Removes every page's translation on every core with one request when there are
    /// many, so ending a big program costs one round of interrupts, not one per page.
    /// Callers clear all the leaves first; frames are reusable once this returns.
    pub fn flush_pages(count: usize, pages: impl Iterator<Item = u64>) {
        if count > BATCH { request(EVERYTHING); } else { for va in pages { request(va & !0xFFF); } }
    }

    /// Flushes `view_pcid` locally and shoots down only remote APIC IDs set in `target_mask`.
    pub fn flush_view_on_mask(view_pcid: u16, mut target_mask: [u64; 4]) {
        let running = crate::ipc::BootPhase::SchedulerRunning as u8;
        if crate::ipc::BOOT_PHASE.load(Ordering::Acquire) < running { crate::views::invalidate_pcid(view_pcid); return; }
        if HIGH_LAPIC.load(Ordering::Acquire) { request(EVERYTHING); return; }
        let me = crate::apic::local_id();
        if (me as usize) < 256 { target_mask[(me / 64) as usize] &= !(1u64 << (me & 63)); }
        let targets: u32 = target_mask.iter().map(|w| w.count_ones()).sum();
        if targets == 0 { crate::views::invalidate_pcid(view_pcid); return; }
        if view_pcid == 0 { invalidate(EVERYTHING); }
        send_shootdown(me, false, target_mask, view_pcid, EVERYTHING, targets);
    }

    /// A core that waited through BOOT forgets every translation, global ones included.
    pub fn forget_all() {
        use x86_64::registers::control::{Cr4, Cr4Flags};
        let cr4 = Cr4::read();
        unsafe { Cr4::write(cr4 - Cr4Flags::PAGE_GLOBAL); Cr4::write(cr4); }
    }
    fn request(va: u64) {
        invalidate(va);
        // Until BOOT hands over, the other cores wait in `limine_ap_entry` and have used
        // no translation BOOT changes; each forgets all it holds when it leaves that wait.
        let running = crate::ipc::BootPhase::SchedulerRunning as u8;
        if crate::ipc::BOOT_PHASE.load(Ordering::Acquire) < running { return; }
        let others = COVERED.load(Ordering::Acquire).saturating_sub(1);
        if others == 0 { return; }
        send_shootdown(crate::apic::local_id(), true, [0; 4], 0, va, others);
    }
    fn send_shootdown(me: u32, all: bool, mask: [u64; 4], pcid: u16, va: u64, owed: u32) {
        x86_64::instructions::interrupts::without_interrupts(|| {
            while LOCK.swap(true, Ordering::Acquire) { service(); core::hint::spin_loop(); }
            PAGE.store(va, Ordering::Release);
            TARGET_ALL.store(all, Ordering::Release);
            TARGET_PCID.store(pcid, Ordering::Release);
            for (w, &bits) in TARGET_MASK.iter().zip(&mask) { w.store(bits, Ordering::Release); }
            OWED.store(owed, Ordering::Release);
            let generation = GENERATION.fetch_add(1, Ordering::AcqRel) + 1;
            if let Some(slot) = served_slot(me) { slot.store(generation, Ordering::Relaxed); }
            if all {
                crate::apic::send_to_others(VECTOR);
            } else {
                for (w, &bits) in mask.iter().enumerate() {
                    let mut m = bits;
                    while m != 0 { let b = m.trailing_zeros(); m &= m - 1; crate::apic::send_to_lapic((w as u32) * 64 + b, VECTOR); }
                }
            }
            SENT.fetch_add(1, Ordering::Relaxed);
            if pcid != 0 { crate::views::invalidate_pcid(pcid); }
            while OWED.load(Ordering::Acquire) != 0 { core::hint::spin_loop(); }
            TARGET_ALL.store(false, Ordering::Release);
            TARGET_PCID.store(0, Ordering::Release);
            for w in &TARGET_MASK { w.store(0, Ordering::Release); }
            LOCK.store(false, Ordering::Release);
        });
    }
    pub fn sent() -> u64 { SENT.load(Ordering::Relaxed) }
}

/// Parks all online APs into a quiescent halted loop with their local timers stopped.
pub fn park_aps() -> u32 {
    let others = ONLINE.load(Ordering::Acquire).saturating_sub(1);
    if others == 0 { return 0; }
    AP_PARKED_CORES.store(0, Ordering::Release);
    AP_PARK_REQUEST.store(true, Ordering::Release);
    crate::apic::send_to_others(PARK_VECTOR);
    let deadline = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(500_000_000);
    while AP_PARKED_CORES.load(Ordering::Acquire) < others {
        if unsafe { core::arch::x86_64::_rdtsc() } >= deadline { break; }
        core::hint::spin_loop();
    }
    AP_PARKED_CORES.load(Ordering::Acquire)
}

/// Wakes parked APs after s2idle and waits for them to resume their local timers.
pub fn unpark_aps() {
    if !AP_PARK_REQUEST.swap(false, Ordering::AcqRel) { return; }
    if ONLINE.load(Ordering::Acquire) <= 1 { return; }
    crate::apic::send_to_others(WAKE_VECTOR);
    let deadline = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(500_000_000);
    while AP_PARKED_CORES.load(Ordering::Acquire) > 0 {
        if unsafe { core::arch::x86_64::_rdtsc() } >= deadline { break; }
        core::hint::spin_loop();
    }
}

/// Called from `PARK_VECTOR` interrupt handler on APs.
pub fn ap_park_loop() {
    if !AP_PARK_REQUEST.load(Ordering::Acquire) { return; }
    crate::apic::stop_local_timer();
    AP_PARKED_CORES.fetch_add(1, Ordering::AcqRel);
    while AP_PARK_REQUEST.load(Ordering::Acquire) {
        x86_64::instructions::interrupts::enable_and_hlt();
        x86_64::instructions::interrupts::disable();
    }
    crate::hal::acpi::cpu_init_local();
    crate::apic::resume_local_timer();
    AP_PARKED_CORES.fetch_sub(1, Ordering::AcqRel);
}

/// Restores saved control registers on BSP/AP after S3 resume.
pub fn saved_cr_regs() -> (u64, u64, u64, u64, u64) {
    (
        CR0.load(Ordering::Acquire),
        CR3.load(Ordering::Acquire),
        CR4.load(Ordering::Acquire),
        EFER.load(Ordering::Acquire),
        XCR0.load(Ordering::Acquire),
    )
}

/// Checks whether AP park is active before entering the scheduler idle loop.
pub fn ap_park_or_resume() -> ! {
    if AP_PARK_REQUEST.load(Ordering::Acquire) {
        ap_park_loop();
    }
    crate::scheduler::idle_core()
}

/// Dedicated per-AP ACPI S3 resume entry: runs on the AP's own saved `idle_stack`,
/// restores `CoreLocal`, per-AP GDT/TSS, IDT, `IA32_PAT`, `IA32_APIC_BASE`, and rejoins.
extern "C" fn ap_s3_entry(core: u64) -> ! {
    use x86_64::registers::control::{Cr0, Cr0Flags, Cr4, Cr4Flags};
    use x86_64::registers::model_specific::{Efer, EferFlags, Msr};
    use x86_64::registers::xcontrol::{XCr0, XCr0Flags};
    x86_64::instructions::interrupts::disable();
    let idx = core as usize;
    let cl_ptr = AP_CORE_LOCAL.get(idx).map_or(0, |a| a.load(Ordering::Acquire));
    let gdt_base = AP_GDT_BASE.get(idx).map_or(0, |a| a.load(Ordering::Acquire));
    let gdt_limit = AP_GDT_LIMIT.get(idx).map_or(0, |a| a.load(Ordering::Acquire) as u16);
    unsafe {
        let (cr0, _, cr4, efer, xcr0) = saved_cr_regs();
        if efer != 0 { Efer::write(EferFlags::from_bits_truncate(efer)); }
        if cr0 != 0 { Cr0::write(Cr0Flags::from_bits_truncate(cr0)); }
        if cr4 != 0 { Cr4::write(Cr4Flags::from_bits_truncate(cr4)); }
        if xcr0 != 0 { XCr0::write(XCr0Flags::from_bits_truncate(xcr0)); }
        let pat = AP_SAVED_PAT.load(Ordering::Acquire);
        if pat != 0 { Msr::new(0x277).write(pat); }
        Msr::new(0xC000_0081).write(AP_SAVED_STAR.load(Ordering::Acquire));
        Msr::new(0xC000_0082).write(AP_SAVED_LSTAR.load(Ordering::Acquire));
        Msr::new(0xC000_0084).write(AP_SAVED_SFMASK.load(Ordering::Acquire));
        Msr::new(0xC000_0100).write(0);
        if cl_ptr != 0 {
            Msr::new(0xC000_0101).write(cl_ptr);
            Msr::new(0xC000_0102).write(cl_ptr);
        }
        if gdt_base != 0 { crate::gdt::reload_ap(gdt_base, gdt_limit); }
        crate::interrupts::init_idt();
        let apic_base = (Msr::new(0x1B).read() & !(1u64 << 10)) | (1u64 << 11) | (AP_SAVED_APIC_X2.load(Ordering::Acquire) & (1u64 << 10));
        Msr::new(0x1B).write(apic_base);
    }
    crate::apic::enable_local();
    crate::apic::start_local_timer();
    crate::hal::acpi::cpu_init_local();
    crate::views::s3_reset_core();
    AP_S3_ACK.store(core as u32, Ordering::Release);
    ap_park_or_resume()
}

/// Resets park bookkeeping after S3 and re-INITs each AP sequentially onto its own
/// saved stack, `CoreLocal`, GDT/TSS, and IDT via the dedicated AP mode in the trampoline.
pub fn s3_reset_aps(wake_phys: u64, wake_va: u64) {
    use x86_64::registers::model_specific::Msr;
    AP_PARK_REQUEST.store(false, Ordering::Release);
    AP_PARKED_CORES.store(0, Ordering::Release);
    let online = ONLINE.load(Ordering::Acquire);
    if online <= 1 || wake_phys == 0 || wake_va == 0 || (wake_phys & 0xFFF) != 0 { return; }
    let lapic = crate::apic::LAPIC_ADDR.load(Ordering::Acquire) as *mut u32;
    if lapic.is_null() { return; }
    unsafe {
        AP_SAVED_PAT.store(Msr::new(0x277).read(), Ordering::Release);
        AP_SAVED_APIC_X2.store(Msr::new(0x1B).read() & (1u64 << 10), Ordering::Release);
        AP_SAVED_STAR.store(Msr::new(0xC000_0081).read(), Ordering::Release);
        AP_SAVED_LSTAR.store(Msr::new(0xC000_0082).read(), Ordering::Release);
        AP_SAVED_SFMASK.store(Msr::new(0xC000_0084).read(), Ordering::Release);
    }
    let sipi_vec = (wake_phys >> 12) as u32;
    for core in 1..online {
        let Some(apic_id) = local_apic_of(core) else { continue };
        let cl_ptr = AP_CORE_LOCAL.get(core as usize).map_or(0, |a| a.load(Ordering::Acquire));
        if cl_ptr == 0 { continue; }
        let ap_stack = unsafe { (*(cl_ptr as *const crate::core_local::CoreLocal)).idle_stack };
        if ap_stack == 0 { continue; }
        unsafe {
            core::ptr::write_volatile((wake_va + 0x100) as *mut u64, core as u64);
            core::ptr::write_volatile((wake_va + 0x150) as *mut u64, ap_stack);
            core::ptr::write_volatile((wake_va + 0x158) as *mut u64, ap_s3_entry as *const () as u64);
            core::sync::atomic::fence(Ordering::SeqCst);
            AP_S3_ACK.store(0, Ordering::Release);
            while lapic.offset(0x300 / 4).read_volatile() & (1 << 12) != 0 { core::hint::spin_loop(); }
            lapic.offset(0x310 / 4).write_volatile(apic_id << 24);
            lapic.offset(0x300 / 4).write_volatile(0x0000_4500); // INIT assert
            crate::hal::acpi::stall_us(10_000);
            for _ in 0..2 {
                while lapic.offset(0x300 / 4).read_volatile() & (1 << 12) != 0 { core::hint::spin_loop(); }
                lapic.offset(0x310 / 4).write_volatile(apic_id << 24);
                lapic.offset(0x300 / 4).write_volatile(0x0000_4600 | sipi_vec); // SIPI
                crate::hal::acpi::stall_us(200);
            }
        }
        let deadline = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(500_000_000);
        while AP_S3_ACK.load(Ordering::Acquire) != core {
            if unsafe { core::arch::x86_64::_rdtsc() } >= deadline { break; }
            core::hint::spin_loop();
        }
    }
    unsafe { core::ptr::write_volatile((wake_va + 0x100) as *mut u64, 0); }
}
