use acpi::{AcpiTables, PhysicalMapping, Handler};
use acpi::platform::interrupt::InterruptModel;
use core::ptr::NonNull;
use x86_64::VirtAddr;
use crate::serial_println;
use alloc::vec::Vec;
use spin::Mutex;
use lazy_static::lazy_static;
use sex_kernel_rules::smp_mem_rules::apic as apic_rules;

pub use sex_kernel_rules::smp_mem_rules::apic::{
    CpuClocks, IoApicInfo, IsoOverride, ProcessorInfo, SexPciRegion, TICK_US,
};

#[derive(Clone, Copy)]
pub struct SexAcpiHandler {
    pub physical_memory_offset: VirtAddr,
}

impl Handler for SexAcpiHandler {
    unsafe fn map_physical_region<T>(&self, physical_address: usize, size: usize) -> PhysicalMapping<Self, T> {
        let virt_addr = self.physical_memory_offset + physical_address as u64;
        PhysicalMapping {
            physical_start: physical_address,
            virtual_start: NonNull::new(virt_addr.as_mut_ptr()).unwrap(),
            region_length: size,
            mapped_length: size,
            handler: self.clone(),
        }
    }

    fn unmap_physical_region<T>(_mapping: &PhysicalMapping<Self, T>) {
        // No-op
    }

    fn read_u8(&self, _: usize) -> u8 { 0 }
    fn read_u16(&self, _: usize) -> u16 { 0 }
    fn read_u32(&self, _: usize) -> u32 { 0 }
    fn read_u64(&self, _: usize) -> u64 { 0 }
    fn write_u8(&self, _: usize, _: u8) { /* no-op */ }
    fn write_u16(&self, _: usize, _: u16) { /* no-op */ }
    fn write_u32(&self, _: usize, _: u32) { /* no-op */ }
    fn write_u64(&self, _: usize, _: u64) { /* no-op */ }
    fn read_io_u8(&self, _: u16) -> u8 { 0xFF }
    fn read_io_u16(&self, _: u16) -> u16 { 0xFFFF }
    fn read_io_u32(&self, _: u16) -> u32 { 0xFFFF_FFFF }
    fn write_io_u8(&self, _: u16, _: u8) { /* no-op */ }
    fn write_io_u16(&self, _: u16, _: u16) { /* no-op */ }
    fn write_io_u32(&self, _: u16, _: u32) { /* no-op */ }
    fn read_pci_u8(&self, _: acpi::PciAddress, _: u16) -> u8 { 0xFF }
    fn read_pci_u16(&self, _: acpi::PciAddress, _: u16) -> u16 { 0xFFFF }
    fn read_pci_u32(&self, _: acpi::PciAddress, _: u16) -> u32 { 0xFFFF_FFFF }
    fn write_pci_u8(&self, _: acpi::PciAddress, _: u16, _: u8) { /* no-op */ }
    fn write_pci_u16(&self, _: acpi::PciAddress, _: u16, _: u16) { /* no-op */ }
    fn write_pci_u32(&self, _: acpi::PciAddress, _: u16, _: u32) { /* no-op */ }
    fn nanos_since_boot(&self) -> u64 { 0 }
    fn stall(&self, _: u64) { /* no-op */ }
    fn sleep(&self, _: u64) { /* no-op */ }
    fn create_mutex(&self) -> acpi::Handle { acpi::Handle(0) }
    fn acquire(&self, _: acpi::Handle, _: u16) -> Result<(), acpi::aml::AmlError> { Ok(()) }
    fn release(&self, _: acpi::Handle) { /* no-op */ }
}

/// Stored MADT Interrupt Source Override entry for IOAPIC polarity/trigger correction
/// (defined in `sex_kernel_rules::smp_mem_rules::apic`).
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

    let handler = SexAcpiHandler { physical_memory_offset };
    let tables = unsafe { AcpiTables::from_rsdp(handler, rsdp_addr as usize).expect("ACPI: Failed to parse tables") };

    let platform = acpi::platform::AcpiPlatform::new(tables, handler).expect("ACPI: Failed to get platform info");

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
                let active_low = matches!(iso.polarity, acpi::platform::interrupt::Polarity::ActiveLow);
                let level = matches!(iso.trigger_mode, acpi::platform::interrupt::TriggerMode::Level);
                if apic_rules::record_iso_override(&mut iso_map, iso.isa_source, gsi, active_low, level) {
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
    // Find the correct I/O APIC based on the Global System Interrupt (GSI) base.
    // An ISA IRQ (0-15) sits on the GSI a MADT source override names, else on its own number.
    // Construct low 32-bit RTE: apply ISO override for polarity (bit 13) and trigger (bit 15).
    let route = {
        let iso_map = ISO_OVERRIDES.lock();
        apic_rules::plan_ioapic_route(irq, vector, dest_lapic_id, &io_apics, &iso_map)
            .expect("APIC: No suitable I/O APIC found")
    };

    let io_apic_virt = physical_memory_offset + route.io_apic_address as u64;
    let io_apic_ptr = io_apic_virt.as_u64() as *mut u32;
    let reg_sel = io_apic_ptr;
    let reg_win = io_apic_ptr.offset(0x10 / 4);

    // Write low part: vector, delivery mode (000 = fixed), dest mode (0 = physical)
    reg_sel.write_volatile(route.low_index);
    reg_win.write_volatile(route.low_val);

    // Write high part: destination (LAPIC ID)
    reg_sel.write_volatile(route.high_index);
    reg_win.write_volatile(route.high_val);

    serial_println!(
        "APIC: Mapped GSI {} (IOAPIC {}) to Vector {} (Dest LAPIC {}, low={:#x})",
        route.gsi, route.io_apic_id, vector, dest_lapic_id, route.low_val
    );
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
    // Divide by 16 (bus clock / 16)
    unsafe { lapic_write(lapic_ptr, apic_rules::LAPIC_TIMER_DIV_OFFSET, apic_rules::LAPIC_DIVIDE_BY_16); }

    let clocks = cpu_clocks();
    let (per_ms, source, validated) = apic_rules::calibrate_timer_ticks(
        clocks,
        |ms| unsafe { lapic_counts_over(lapic_ptr, || pit_wait(ms)) },
        |tsc, ms| unsafe { lapic_counts_over(lapic_ptr, || tsc_wait(tsc, ms)) },
    );
    serial_println!("[timer.source] source={} per_ms={} crystal_hz={} tsc_hz={} hypervisor={}",
        source, per_ms, clocks.crystal_hz.unwrap_or(0), clocks.tsc_hz.unwrap_or(0), clocks.hypervisor as u8);

    unsafe {
        let ticks = match validated {
            Err(fallback) => {
                serial_println!("APIC: LAPIC timer calibration failed (source={}); using fallback=1000000", source);
                fallback
            }
            Ok(valid) => {
                serial_println!("APIC: LAPIC timer calibrated: {} ticks/ms (source={})", valid, source);
                TIMER_COUNT.store(valid, core::sync::atomic::Ordering::Release);
                valid
            }
        };
        lapic_write(lapic_ptr, apic_rules::LAPIC_LVT_TIMER_OFFSET, apic_rules::LAPIC_TIMER_PERIODIC_VEC20);
        lapic_write(lapic_ptr, apic_rules::LAPIC_TIMER_INIT_OFFSET, ticks);

        serial_println!("APIC: LAPIC Timer initialized at Vector 0x20.");
        // Runtime reachability proof v1: dump LAPIC timer registers to verify delivery path.
        let lvt_val = lapic_read(lapic_ptr, apic_rules::LAPIC_LVT_TIMER_OFFSET);
        let cur_cnt = lapic_read(lapic_ptr, apic_rules::LAPIC_TIMER_CUR_OFFSET);
        serial_println!("timer.init.done lapic={:#x} vector=0x20 ticks={} lvt={:#x} cur_count={}",
            lapic_vaddr, per_ms, lvt_val, cur_cnt);
    }
}

#[inline(always)]
unsafe fn lapic_read(lapic: *const u32, off: isize) -> u32 {
    lapic.offset(off).read_volatile()
}

#[inline(always)]
unsafe fn lapic_write(lapic: *mut u32, off: isize, val: u32) {
    lapic.offset(off).write_volatile(val);
}

#[inline(always)]
unsafe fn wait_icr_idle(lapic: *const u32, max_spins: Option<u32>) {
    let mut spins = 0u32;
    while lapic_read(lapic, apic_rules::LAPIC_ICR_LOW_OFFSET) & apic_rules::LAPIC_ICR_DELIVERY_PENDING != 0 {
        if let Some(limit) = max_spins {
            spins += 1;
            if spins >= limit { break; }
        }
        core::hint::spin_loop();
    }
}

/// The core crystal clock and TSC rate, from CPUID leaves 0x15 (TSC/crystal ratio and
/// crystal Hz) and 0x16 (base MHz), as Linux's `native_calibrate_tsc` reads them.
/// Intel only: AMD reports neither, and keeps a counting PIT.
pub fn cpu_clocks() -> CpuClocks {
    use core::arch::x86_64::__cpuid;
    let v = __cpuid(0);
    let l1 = __cpuid(1);
    let hypervisor = l1.ecx & (1 << 31) != 0;
    if !apic_rules::is_genuine_intel(v.ebx, v.edx, v.ecx) || v.eax < 0x15 {
        return CpuClocks { crystal_hz: None, tsc_hz: None, hypervisor };
    }
    let l15 = __cpuid(0x15);
    let l16_eax = (v.eax >= 0x16).then(|| __cpuid(0x16).eax);
    apic_rules::decode_intel_clocks(l1.eax, hypervisor, l15.eax, l15.ebx, l15.ecx, l16_eax)
}

/// LAPIC timer counts (divide 16) while `wait` runs, which says whether it measured
/// its time; None when it could not.
unsafe fn lapic_counts_over(lapic_ptr: *mut u32, wait: impl FnOnce() -> bool) -> Option<u32> {
    use x86_64::instructions::interrupts;
    interrupts::disable();
    // Masked one-shot from the top: counts down without raising an interrupt.
    lapic_ptr.offset(apic_rules::LAPIC_LVT_TIMER_OFFSET).write_volatile(apic_rules::LAPIC_TIMER_MASKED_ONESHOT_VEC20);
    lapic_ptr.offset(apic_rules::LAPIC_TIMER_INIT_OFFSET).write_volatile(0xFFFF_FFFF);
    let ok = wait();
    let remaining = lapic_ptr.offset(apic_rules::LAPIC_TIMER_CUR_OFFSET).read_volatile();
    interrupts::enable();
    apic_rules::lapic_elapsed_counts(ok, remaining)
}

/// `ms` milliseconds by PIT channel 2 (one-shot); false if its output never went high.
fn pit_wait(ms: u64) -> bool {
    use x86_64::instructions::port::Port;
    let count = apic_rules::pit_channel2_count(ms);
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
    let until = apic_rules::tsc_wait_ticks(hz, ms);
    while unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(start) < until { core::hint::spin_loop(); }
    true
}

/// Microseconds until this core's next timer tick, from the timer's current count.
pub fn until_tick_us() -> u32 {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *const u32;
    if lapic.is_null() { return 0; }
    let per = TIMER_COUNT.load(core::sync::atomic::Ordering::Relaxed);
    let left = unsafe { lapic.offset(apic_rules::LAPIC_TIMER_CUR_OFFSET).read_volatile() };
    apic_rules::until_tick_us(left, per)
}

/// Turn on this core's local APIC, for a core started after the boot core set it up.
static TIMER_COUNT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(apic_rules::FALLBACK_TICKS_PER_MS);
/// This core's timer, at the rate core 0 measured.
pub fn start_local_timer() {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    unsafe {
        lapic.offset(apic_rules::LAPIC_TIMER_DIV_OFFSET).write_volatile(apic_rules::LAPIC_DIVIDE_BY_16);
        lapic.offset(apic_rules::LAPIC_LVT_TIMER_OFFSET).write_volatile(apic_rules::LAPIC_TIMER_PERIODIC_VEC20);
        lapic.offset(apic_rules::LAPIC_TIMER_INIT_OFFSET).write_volatile(TIMER_COUNT.load(core::sync::atomic::Ordering::Acquire));
    }
}
pub fn enable_local() {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    assert!(!lapic.is_null(), "SMP_NO_LAPIC");
    unsafe {
        lapic.offset(apic_rules::LAPIC_TPR_OFFSET).write_volatile(0);
        let svr = lapic.offset(apic_rules::LAPIC_SVR_OFFSET);
        svr.write_volatile(svr.read_volatile() | 0x1FF);
    }
}
pub fn local_id() -> u32 {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *const u32;
    unsafe { lapic.offset(apic_rules::LAPIC_ID_OFFSET).read_volatile() >> 24 }
}
/// Fixed delivery to every core but this one.
pub fn send_to_others(vector: u8) {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    unsafe {
        wait_icr_idle(lapic, None);
        lapic_write(lapic, apic_rules::LAPIC_ICR_LOW_OFFSET, apic_rules::icr_fixed_others(vector));
    }
}
/// An NMI to every core but this one: the machine is stopping, and they halt in the NMI
/// handler. Masked interrupts do not hold an NMI back.
pub fn stop_others() {
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    if lapic.is_null() { return; }
    unsafe {
        wait_icr_idle(lapic, Some(1_000_000));
        lapic_write(lapic, apic_rules::LAPIC_ICR_LOW_OFFSET, apic_rules::icr_nmi_others());
    }
}
/// Fixed delivery to one core. Core ids follow start order, so the table maps them.
pub fn send_to_core(core: u32, vector: u8) {
    let Some(id) = crate::smp::local_apic_of(core) else { return };
    let lapic = LAPIC_ADDR.load(core::sync::atomic::Ordering::Acquire) as *mut u32;
    x86_64::instructions::interrupts::without_interrupts(|| unsafe {
        wait_icr_idle(lapic, None);
        lapic_write(lapic, apic_rules::LAPIC_ICR_HIGH_OFFSET, apic_rules::icr_dest_high(id));
        lapic_write(lapic, apic_rules::LAPIC_ICR_LOW_OFFSET, apic_rules::icr_fixed_dest(vector));
    });
}
