use acpi::AcpiTables;
use acpi::platform::interrupt::InterruptModel;
use x86_64::VirtAddr;
use crate::serial_println;
use alloc::vec::Vec;
use spin::Mutex;
use lazy_static::lazy_static;

pub struct ProcessorInfo {
    pub id: u32,
    pub local_apic_id: u8,
    pub is_bsp: bool,
}

pub struct IoApicInfo {
    pub id: u8,
    pub address: u32,
    pub global_system_interrupt_base: u32,
}

pub struct SexPciRegion {
    pub segment: u16,
    pub bus_start: u8,
    pub bus_end: u8,
    pub phys_addr: usize,
}

/// Stored MADT Interrupt Source Override entry for IOAPIC polarity/trigger correction.
#[derive(Clone, Copy)]
pub struct IsoOverride {
    pub isa_source: u8,
    pub gsi: u32,
    pub active_low: bool,
    pub level_triggered: bool,
}

lazy_static! {
    pub static ref PROCESSORS: Mutex<Vec<ProcessorInfo>> = Mutex::new(Vec::new());
    pub static ref IO_APICS: Mutex<Vec<IoApicInfo>> = Mutex::new(Vec::new());
    pub static ref PCI_REGIONS: Mutex<Vec<SexPciRegion>> = Mutex::new(Vec::new());
    /// MADT Interrupt Source Overrides — indexed by GSI (sparse, up to 256 entries).
    pub static ref ISO_OVERRIDES: Mutex<[Option<IsoOverride>; 256]> = Mutex::new([None; 256]);
}

pub static LAPIC_ADDR: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

pub fn init_apic(rsdp_addr: u64, physical_memory_offset: VirtAddr) {
    unsafe {
        use x86_64::instructions::port::Port;
        let mut pic1_data: Port<u8> = Port::new(0x21);
        let mut pic2_data: Port<u8> = Port::new(0xA1);
        pic1_data.write(0xFF);
        pic2_data.write(0xFF);
    }

    crate::hal::acpi::set_hhdm(physical_memory_offset.as_u64());
    let tables = unsafe { AcpiTables::from_rsdp(crate::hal::acpi::Hw, rsdp_addr as usize).expect("ACPI: Failed to parse tables") };

    let platform = acpi::platform::AcpiPlatform::new(tables, crate::hal::acpi::Hw).expect("ACPI: Failed to get platform info");

    // Discover PCI Configuration Regions (MCFG)
    if let Some(mcfg) = platform.tables.find_table::<acpi::sdt::mcfg::Mcfg>() {
        let mut regions = PCI_REGIONS.lock();
        for region in mcfg.entries() {
            serial_println!("APIC: Found PCI Region (Segment {}, Bus {}-{}, Phys {:#x})",
                {region.pci_segment_group}, {region.bus_number_start}, {region.bus_number_end}, {region.base_address});
            regions.push(SexPciRegion {
                segment: region.pci_segment_group,
                bus_start: region.bus_number_start,
                bus_end: region.bus_number_end,
                phys_addr: region.base_address as usize,
            });
        }
    } else {
        serial_println!("APIC: Warning: MCFG table not found or failed to parse. PCIe may not work.");
    }

    if let InterruptModel::Apic(apic_info) = platform.interrupt_model {
        let lapic_virt = physical_memory_offset + apic_info.local_apic_address;
        LAPIC_ADDR.store(lapic_virt.as_u64(), core::sync::atomic::Ordering::Release);
        serial_println!("APIC: Found LAPIC at {:#x}", apic_info.local_apic_address);
        
        unsafe {
            init_local_apic(lapic_virt);
        }

        let mut io_apics = IO_APICS.lock();
        for io_apic in apic_info.io_apics.iter() {
            serial_println!("APIC: Found I/O APIC {} at {:#x}", io_apic.id, io_apic.address);
            io_apics.push(IoApicInfo {
                id: io_apic.id,
                address: io_apic.address,
                global_system_interrupt_base: io_apic.global_system_interrupt_base,
            });
        }

        // Store MADT Interrupt Source Overrides for correct polarity/trigger.
        {
            let mut iso_map = ISO_OVERRIDES.lock();
            for iso in apic_info.interrupt_source_overrides.iter() {
                let gsi = iso.global_system_interrupt;
                if (gsi as usize) < 256 {
                    let active_low = matches!(iso.polarity,
                        acpi::platform::interrupt::Polarity::ActiveLow);
                    let level = matches!(iso.trigger_mode,
                        acpi::platform::interrupt::TriggerMode::Level);
                    iso_map[gsi as usize] = Some(IsoOverride {
                        isa_source: iso.isa_source,
                        gsi,
                        active_low,
                        level_triggered: level,
                    });
                    serial_println!("APIC: ISO GSI {} <- ISA {} (active_low={}, level={})",
                        gsi, iso.isa_source, active_low, level);
                }
            }
        }

        let mut processors = PROCESSORS.lock();
        if let Some(proc_info) = platform.processor_info {
            for proc in proc_info.application_processors.iter() {
                processors.push(ProcessorInfo {
                    id: proc.processor_uid,
                    local_apic_id: proc.local_apic_id as u8,
                    is_bsp: false,
                });
            }
            processors.push(ProcessorInfo {
                id: proc_info.boot_processor.processor_uid,
                local_apic_id: proc_info.boot_processor.local_apic_id as u8,
                is_bsp: true,
            });
        }
    }
}

unsafe fn init_local_apic(lapic_virt: VirtAddr) {
    let lapic_ptr = lapic_virt.as_u64() as *mut u32;
    let svr_reg = lapic_ptr.offset(0x0F0 / 4);
    svr_reg.write_volatile(svr_reg.read_volatile() | 0x100 | 0xFF);
}

/// Maps an IRQ to a vector on a specific I/O APIC.
pub unsafe fn map_irq(irq: u8, vector: u8, dest_lapic_id: u8, physical_memory_offset: VirtAddr) {
    let io_apics = IO_APICS.lock();
    
    // Find the correct I/O APIC based on the Global System Interrupt (GSI) base
    // An ISA IRQ (0-15) sits on the GSI a MADT source override names, else on its own number.
    let gsi = if irq < 16 {
        ISO_OVERRIDES.lock().iter().flatten().find(|o| o.isa_source == irq).map_or(irq as u32, |o| o.gsi)
    } else { irq as u32 };
    let io_apic = io_apics.iter()
        .find(|io| gsi >= io.global_system_interrupt_base && gsi < io.global_system_interrupt_base + 24)
        .or_else(|| io_apics.first()) // Fallback to first
        .expect("APIC: No suitable I/O APIC found");

    let io_apic_virt = physical_memory_offset + io_apic.address as u64;
    let io_apic_ptr = io_apic_virt.as_u64() as *mut u32;

    let reg_sel = io_apic_ptr;
    let reg_win = io_apic_ptr.offset(0x10 / 4);

    // Redirection table entry for this IRQ (starts at 0x10, 2 registers per IRQ)
    let relative_irq = gsi - io_apic.global_system_interrupt_base;
    let low_index = 0x10 + relative_irq * 2;
    let high_index = low_index + 1;

    // Construct low 32-bit RTE: apply ISO override for polarity (bit 13) and trigger (bit 15).
    let mut low_val = vector as u32;
    {
        let iso_map = ISO_OVERRIDES.lock();
        if (gsi as usize) < 256 {
            if let Some(ref iso) = iso_map[gsi as usize] {
                if iso.active_low {
                    low_val |= 1 << 13; // INT_POL = active-low
                }
                if iso.level_triggered {
                    low_val |= 1 << 15; // TRIGGER_MODE = level
                }
            }
        }
    }

    // Write low part: vector, delivery mode (000 = fixed), dest mode (0 = physical)
    reg_sel.write_volatile(low_index);
    reg_win.write_volatile(low_val);

    // Write high part: destination (LAPIC ID)
    reg_sel.write_volatile(high_index);
    reg_win.write_volatile((dest_lapic_id as u32) << 24);
    
    serial_println!("APIC: Mapped GSI {} (IOAPIC {}) to Vector {} (Dest LAPIC {}, low={:#x})",
        gsi, io_apic.id, vector, dest_lapic_id, low_val);
}



/// Initializes the LAPIC timer for pre-emptive scheduling (Vector 0x20): one tick a
/// millisecond, at whatever rate this machine's timer counts.
///
/// The rate comes from, in order:
/// 1. the core crystal clock CPUID reports (leaf 0x15/0x16) on Intel bare metal, which
///    is what feeds the local APIC timer: exact, and needs no other timer;
/// 2. the PIT (channel 2, 1.193182 MHz) over 10 ms: QEMU/KVM and most older PCs;
/// 3. the TSC over 10 ms, at the rate CPUID reports, when the PIT does not count.
///
/// Newer Intel laptops (Tiger Lake on: the x17 R1) gate the PIT's clock off, so the
/// PIT never counts. Without 1 and 3 the timer then fell back to a fixed 1,000,000
/// counts, which at a 38.4 MHz crystal /16 is a tick of ~417 ms instead of 1 ms:
/// every sleep, timeout and time slice ran ~400 times slow (x17, 2026-11-24).
pub fn init_timer() {
    let lapic_vaddr = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire);
    if lapic_vaddr == 0 {
        serial_println!("timer.init.done lapic=missing");
        return;
    }
    let lapic_ptr = lapic_vaddr as *mut u32;
    const CALIB_MS: u64 = 10;
    // Divide by 16 (bus clock / 16)
    unsafe { lapic_ptr.offset(0x3E0 / 4).write_volatile(0x3); }

    let clocks = cpu_clocks();
    let l1 = core::arch::x86_64::__cpuid(1);
    let max_l = core::arch::x86_64::__cpuid(0).eax;
    let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
    let tsc_deadline_cap = l1.ecx & (1 << 24) != 0;
    let x2apic_active = (unsafe { x86_64::registers::model_specific::Msr::new(0x1B).read() } & (1 << 10)) != 0;
    let invariant_tsc = max_ext >= 0x8000_0007 && (core::arch::x86_64::__cpuid(0x8000_0007).edx & (1 << 8)) != 0;
    let arat = max_l >= 6 && (core::arch::x86_64::__cpuid(6).eax & (1 << 2)) != 0;
    let mut tsc_hz = clocks.tsc_hz.unwrap_or(0);
    if tsc_hz < 100_000_000 && tsc_deadline_cap && invariant_tsc && arat {
        let t0 = unsafe { core::arch::x86_64::_rdtsc() };
        if pit_wait(CALIB_MS) {
            let dt = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0);
            tsc_hz = dt.saturating_mul(1000 / CALIB_MS);
        }
    }
    let use_tsc_deadline = tsc_deadline_cap && invariant_tsc && arat && tsc_hz >= 100_000_000;
    serial_println!(
        "[timer.mode] tsc_deadline={} x2apic={} invariant_tsc={} arat={} tsc_hz={}",
        use_tsc_deadline as u8, x2apic_active as u8, invariant_tsc as u8, arat as u8, tsc_hz
    );
    if use_tsc_deadline {
        let per_ms_tsc = (tsc_hz / 1000).max(1);
        TSC_PER_MS.store(per_ms_tsc, core::sync::atomic::Ordering::Release);
        TSC_BOOT.store(unsafe { core::arch::x86_64::_rdtsc() }, core::sync::atomic::Ordering::Release);
        TSC_DEADLINE_MODE.store(true, core::sync::atomic::Ordering::Release);
        unsafe {
            lapic_ptr.offset(0x320 / 4).write_volatile(0x40000 | 0x20);
            core::arch::x86_64::_mm_mfence();
        }
        arm_oneshot_ms(1);
        serial_println!("timer.init.done lapic={:#x} vector=0x20 mode=tsc_deadline tsc_per_ms={}", lapic_vaddr, per_ms_tsc);
        return;
    }

    let (per_ms, source) = if let Some(hz) = clocks.crystal_hz.filter(|_| !clocks.hypervisor) {
        ((hz / 16 / 1000) as u32, "crystal")
    } else if let Some(n) = unsafe { lapic_counts_over(lapic_ptr, || pit_wait(CALIB_MS)) } {
        (n / CALIB_MS as u32, "pit")
    } else if let Some(tsc) = clocks.tsc_hz {
        let n = unsafe { lapic_counts_over(lapic_ptr, || tsc_wait(tsc, CALIB_MS)) };
        (n.map_or(0, |n| n / CALIB_MS as u32), "tsc")
    } else { (0, "none") };
    serial_println!("[timer.source] source={} per_ms={} crystal_hz={} tsc_hz={} hypervisor={}",
        source, per_ms, clocks.crystal_hz.unwrap_or(0), clocks.tsc_hz.unwrap_or(0), clocks.hypervisor as u8);

    unsafe {
        if per_ms == 0 || per_ms > 10_000_000 {
            serial_println!("APIC: LAPIC timer calibration failed (source={}); using fallback=1000000", source);
            lapic_ptr.offset(0x320 / 4).write_volatile(0x20000 | 0x20);
            lapic_ptr.offset(0x380 / 4).write_volatile(1_000_000);
        } else {
            serial_println!("APIC: LAPIC timer calibrated: {} ticks/ms (source={})", per_ms, source);
            lapic_ptr.offset(0x320 / 4).write_volatile(0x20000 | 0x20);
            lapic_ptr.offset(0x380 / 4).write_volatile(per_ms);
            TIMER_COUNT.store(per_ms, core::sync::atomic::Ordering::Release);
        }

        serial_println!("APIC: LAPIC Timer initialized at Vector 0x20.");
        // Runtime reachability proof v1: dump LAPIC timer registers to verify delivery path.
        let lvt_val = lapic_ptr.offset(0x320 / 4).read_volatile();
        let cur_cnt = lapic_ptr.offset(0x390 / 4).read_volatile();
        serial_println!("timer.init.done lapic={:#x} vector=0x20 ticks={} lvt={:#x} cur_count={}",
            lapic_vaddr, per_ms, lvt_val, cur_cnt);
    }
}

/// What CPUID says about this machine's clocks.
#[derive(Clone, Copy)]
pub struct CpuClocks { pub crystal_hz: Option<u64>, pub tsc_hz: Option<u64>, pub hypervisor: bool }

/// The core crystal clock and TSC rate, from CPUID leaves 0x15 (TSC/crystal ratio and
/// crystal Hz) and 0x16 (base MHz), as Linux's `native_calibrate_tsc` reads them.
/// Intel only: AMD reports neither, and keeps a counting PIT.
pub fn cpu_clocks() -> CpuClocks {
    use core::arch::x86_64::__cpuid;
    let v = __cpuid(0);
    let intel = (v.ebx, v.edx, v.ecx) == (0x756e_6547, 0x4965_6e69, 0x6c65_746e); // "GenuineIntel"
    let hypervisor = __cpuid(1).ecx & (1 << 31) != 0;
    if !intel || v.eax < 0x15 { return CpuClocks { crystal_hz: None, tsc_hz: None, hypervisor }; }
    let l15 = __cpuid(0x15);
    let (den, num) = (l15.eax as u64, l15.ebx as u64);
    let base_hz = if v.eax >= 0x16 { (__cpuid(0x16).eax & 0xFFFF) as u64 * 1_000_000 } else { 0 };
    let family_model = __cpuid(1).eax;
    let model = ((family_model >> 4) & 0xF) | ((family_model >> 12) & 0xF0);
    let family = (family_model >> 8) & 0xF;
    let crystal_hz = if l15.ecx != 0 { Some(l15.ecx as u64) }
        // Leaf 0x15 without the crystal: derive it from the base clock (Linux does too).
        else if den != 0 && num != 0 && base_hz != 0 { Some(base_hz * den / num) }
        // Skylake and Kaby Lake client parts report a ratio but no crystal: 24 MHz.
        else if family == 6 && matches!(model, 0x4E | 0x5E | 0x8E | 0x9E) { Some(24_000_000) }
        else { None };
    let tsc_hz = match crystal_hz { Some(c) if den != 0 && num != 0 => Some(c * num / den), _ => (base_hz != 0).then_some(base_hz) };
    CpuClocks { crystal_hz, tsc_hz, hypervisor }
}

/// LAPIC timer counts (divide 16) while `wait` runs, which says whether it measured
/// its time; None when it could not.
unsafe fn lapic_counts_over(lapic_ptr: *mut u32, wait: impl FnOnce() -> bool) -> Option<u32> {
    use x86_64::instructions::interrupts;
    interrupts::disable();
    // Masked one-shot from the top: counts down without raising an interrupt.
    lapic_ptr.offset(0x320 / 4).write_volatile(0x10000 | 0x20);
    lapic_ptr.offset(0x380 / 4).write_volatile(0xFFFF_FFFF);
    let ok = wait();
    let remaining = lapic_ptr.offset(0x390 / 4).read_volatile();
    interrupts::enable();
    (ok && remaining < 0xFFFF_FFFE).then(|| 0xFFFF_FFFFu32.wrapping_sub(remaining).wrapping_add(1))
}

/// `ms` milliseconds by PIT channel 2 (one-shot); false if its output never went high.
pub(crate) fn pit_wait(ms: u64) -> bool {
    use x86_64::instructions::port::Port;
    const PIT_FREQ: u64 = 1_193_182;
    let count = ((PIT_FREQ * ms) / 1000).min(65535) as u16;
    let mut pit_cmd: Port<u8> = Port::new(0x43);
    let mut pit_ch2: Port<u8> = Port::new(0x42);
    let mut spk: Port<u8> = Port::new(0x61);
    unsafe {
        // Gate on, speaker off.
        let g = spk.read();
        spk.write((g & !0x02) | 0x01);
        pit_cmd.write(0xB0u8);
        pit_ch2.write((count & 0xFF) as u8);
        pit_ch2.write((count >> 8) as u8);
        // Bounded by the TSC as well as by reads: a port read on a laptop's eSPI bus
        // can take microseconds, and a gated PIT never answers.
        let start = core::arch::x86_64::_rdtsc();
        for _ in 0..1_000_000 {
            if spk.read() & 0x20 != 0 { return true; }
            if core::arch::x86_64::_rdtsc().wrapping_sub(start) > 2_000_000_000 { break; }
            core::hint::spin_loop();
        }
    }
    false
}

/// `ms` milliseconds by the TSC at `hz`.
fn tsc_wait(hz: u64, ms: u64) -> bool {
    let start = unsafe { core::arch::x86_64::_rdtsc() };
    let until = hz / 1000 * ms;
    while unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(start) < until { core::hint::spin_loop(); }
    true
}

/// The periodic timer's period, microseconds (one tick).
pub const TICK_US: u32 = 1000;
static TSC_DEADLINE_MODE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
static TSC_BOOT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static TSC_PER_MS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
static NEXT_DEADLINE_TSC: [core::sync::atomic::AtomicU64; 64] = [const { core::sync::atomic::AtomicU64::new(0) }; 64];
// Per-core array (mirrors NEXT_DEADLINE_TSC) so timer IRQs never bounce a shared cache line.
static TIMER_IRQS: [core::sync::atomic::AtomicU64; 64] = [const { core::sync::atomic::AtomicU64::new(0) }; 64];

pub fn record_timer_irq() {
    let core = if crate::core_local::INITIALIZED.load(core::sync::atomic::Ordering::Acquire) {
        (crate::core_local::CoreLocal::get().core_id as usize).min(63)
    } else { 0 };
    TIMER_IRQS[core].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
}
pub fn timer_irqs() -> u64 {
    TIMER_IRQS.iter().map(|c| c.load(core::sync::atomic::Ordering::Relaxed)).sum()
}

/// Protects timed-wait latency on APs when core 0 enters coalesced 250 ms idle:
/// because self-wait expiry runs on core 0's timer tick, an AP arming a
/// short wait (`2..16 ms`) via syscall 70 would otherwise sleep up to 250 ms.
/// Sends `WAKE_VECTOR` only when `NEXT_DEADLINE_TSC[0] > want`, so steady-state periodic
/// waiters (16/64 ms) send 0 extra IPIs and worst-case idle transitions are <= 4 IPI/s.
pub fn wake_timekeeper_within(ticks: u64) {
    if !is_tsc_deadline() { return; }
    let core = if crate::core_local::INITIALIZED.load(core::sync::atomic::Ordering::Acquire) {
        crate::core_local::CoreLocal::get().core_id
    } else { 0 };
    if core == 0 { return; }
    let per_ms = TSC_PER_MS.load(core::sync::atomic::Ordering::Relaxed).max(1);
    let want = unsafe { core::arch::x86_64::_rdtsc() }.saturating_add(ticks.max(1).saturating_mul(per_ms));
    let dl = NEXT_DEADLINE_TSC[0].load(core::sync::atomic::Ordering::SeqCst);
    if dl > want { send_to_core(0, crate::smp::WAKE_VECTOR); }
}

pub fn is_tsc_deadline() -> bool { TSC_DEADLINE_MODE.load(core::sync::atomic::Ordering::Acquire) }

/// Catches up `TICKS` monotonically from the invariant TSC when in TSC-deadline mode.
pub fn sync_ticks() -> u64 {
    if !is_tsc_deadline() { return crate::interrupts::TICKS.load(core::sync::atomic::Ordering::Relaxed); }
    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let ticks = now_tsc.saturating_sub(TSC_BOOT.load(core::sync::atomic::Ordering::Relaxed))
        / TSC_PER_MS.load(core::sync::atomic::Ordering::Relaxed).max(1);
    crate::interrupts::TICKS.fetch_max(ticks, core::sync::atomic::Ordering::AcqRel).max(ticks)
}

/// Arms this core's one-shot IA32_TSC_DEADLINE (MSR 0x6E0) for `ms` milliseconds from now.
pub fn arm_oneshot_ms(ms: u64) {
    if !is_tsc_deadline() { return; }
    let per_ms = TSC_PER_MS.load(core::sync::atomic::Ordering::Relaxed).max(1);
    let target = unsafe { core::arch::x86_64::_rdtsc() }.saturating_add(ms.max(1).saturating_mul(per_ms));
    let core = if crate::core_local::INITIALIZED.load(core::sync::atomic::Ordering::Acquire) {
        (crate::core_local::CoreLocal::get().core_id as usize).min(63)
    } else { 0 };
    NEXT_DEADLINE_TSC[core].store(target, core::sync::atomic::Ordering::SeqCst);
    unsafe { x86_64::registers::model_specific::Msr::new(0x6E0).write(target); }
}

pub fn tsc_to_us(delta: u64) -> u32 {
    let per_ms = TSC_PER_MS.load(core::sync::atomic::Ordering::Relaxed).max(1);
    (delta.saturating_mul(1000) / per_ms).min(u32::MAX as u64) as u32
}

/// Microseconds until this core's next timer tick.
pub fn until_tick_us() -> u32 {
    if is_tsc_deadline() {
        let core = if crate::core_local::INITIALIZED.load(core::sync::atomic::Ordering::Acquire) {
            (crate::core_local::CoreLocal::get().core_id as usize).min(63)
        } else { 0 };
        let target = NEXT_DEADLINE_TSC[core].load(core::sync::atomic::Ordering::Relaxed);
        let now = unsafe { core::arch::x86_64::_rdtsc() };
        return tsc_to_us(target.saturating_sub(now));
    }
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *const u32;
    if lapic.is_null() { return 0; }
    let per = TIMER_COUNT.load(core::sync::atomic::Ordering::Relaxed).max(1) as u64;
    let left = unsafe { lapic.offset(0x390 / 4).read_volatile() } as u64;
    (left * TICK_US as u64 / per).min(TICK_US as u64) as u32
}

/// Turn on this core's local APIC, for a core started after the boot core set it up.
static TIMER_COUNT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(1_000_000);
/// This core's timer, at the rate core 0 measured.
pub fn start_local_timer() {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    if lapic.is_null() { return; }
    if is_tsc_deadline() {
        unsafe {
            lapic.offset(0x320 / 4).write_volatile(0x40000 | 0x20);
            core::arch::x86_64::_mm_mfence();
        }
        arm_oneshot_ms(1);
        return;
    }
    unsafe {
        lapic.offset(0x3E0 / 4).write_volatile(0x3);
        lapic.offset(0x320 / 4).write_volatile(0x20000 | 0x20);
        lapic.offset(0x380 / 4).write_volatile(TIMER_COUNT.load(core::sync::atomic::Ordering::Acquire));
    }
}
/// Masks and disarms this core's LAPIC timer before entering sleep or parking.
pub fn stop_local_timer() {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    if lapic.is_null() { return; }
    unsafe {
        lapic.offset(0x320 / 4).write_volatile(0x10000 | 0x20);
        if is_tsc_deadline() {
            x86_64::registers::model_specific::Msr::new(0x6E0).write(0);
        } else {
            lapic.offset(0x380 / 4).write_volatile(0);
        }
    }
}
pub fn resume_local_timer() { start_local_timer(); }
pub fn enable_local() {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    assert!(!lapic.is_null(), "SMP_NO_LAPIC");
    unsafe {
        lapic.offset(0x080 / 4).write_volatile(0);
        let svr = lapic.offset(0x0F0 / 4);
        svr.write_volatile(svr.read_volatile() | 0x1FF);
    }
}
pub fn local_id() -> u32 {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *const u32;
    unsafe { lapic.offset(0x020 / 4).read_volatile() >> 24 }
}
/// Fixed delivery to every core but this one.
pub fn send_to_others(vector: u8) {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    unsafe {
        while lapic.offset(0x300 / 4).read_volatile() & (1 << 12) != 0 { core::hint::spin_loop(); }
        lapic.offset(0x300 / 4).write_volatile((0b11 << 18) | (1 << 14) | vector as u32);
    }
}
/// An NMI to every core but this one: the machine is stopping, and they halt in the NMI
/// handler. Masked interrupts do not hold an NMI back.
pub fn stop_others() {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    if lapic.is_null() { return; }
    unsafe {
        for _ in 0..1_000_000 { if lapic.offset(0x300 / 4).read_volatile() & (1 << 12) == 0 { break; } core::hint::spin_loop(); }
        lapic.offset(0x300 / 4).write_volatile((0b11 << 18) | (1 << 14) | (0b100 << 8));
    }
}
/// Fixed delivery to one core. Core ids follow start order, so the table maps them.
pub fn send_to_core(core: u32, vector: u8) {
    let Some(id) = crate::smp::local_apic_of(core) else { return };
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    x86_64::instructions::interrupts::without_interrupts(|| unsafe {
        while lapic.offset(0x300 / 4).read_volatile() & (1 << 12) != 0 { core::hint::spin_loop(); }
        lapic.offset(0x310 / 4).write_volatile(id << 24);
        lapic.offset(0x300 / 4).write_volatile((1 << 14) | vector as u32);
    });
}

/// Saves or restores up to 24 RTEs per IOAPIC across ACPI S3.
pub unsafe fn ioapic_snapshot(hhdm: u64, save: bool, buf: &mut [[u64; 24]; 4]) {
    let io_apics = IO_APICS.lock();
    for (idx, io) in io_apics.iter().take(4).enumerate() {
        let ptr = (hhdm + io.address as u64) as *mut u32;
        ptr.write_volatile(1);
        let entries = ((ptr.offset(4).read_volatile() >> 16) & 0xFF).min(23) + 1;
        for i in 0..entries {
            let (lo, hi) = (0x10 + i * 2, 0x11 + i * 2);
            if save {
                ptr.write_volatile(lo);
                let l = ptr.offset(4).read_volatile() as u64;
                ptr.write_volatile(hi);
                let h = ptr.offset(4).read_volatile() as u64;
                buf[idx][i as usize] = l | (h << 32);
            } else {
                let v = buf[idx][i as usize];
                ptr.write_volatile(hi);
                ptr.offset(4).write_volatile((v >> 32) as u32);
                ptr.write_volatile(lo);
                ptr.offset(4).write_volatile(v as u32);
            }
        }
    }
}

/// Masks or restores a single ISA IRQ on the IOAPIC (e.g. PS/2 IRQ 1 or RTC IRQ 8 for wake).
pub unsafe fn set_isa_irq_wake(irq: u8, vector: u8, unmask: bool, hhdm: u64) {
    if unmask { map_irq(irq, vector, local_id() as u8, VirtAddr::new(hhdm)); }
}
