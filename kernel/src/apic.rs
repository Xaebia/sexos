use crate::{serial_println, tsc_deadline as td};
use acpi::platform::{interrupt::*, AcpiPlatform};
use acpi::{sdt::mcfg::Mcfg, AcpiTables};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering as O};
use spin::Mutex;
use x86_64::instructions::port::Port;
use x86_64::VirtAddr;

pub struct IoApicInfo { pub id: u8, pub address: u32, pub global_system_interrupt_base: u32 }
pub struct SexPciRegion { pub segment: u16, pub bus_start: u8, pub bus_end: u8, pub phys_addr: usize }

/// Stored MADT Interrupt Source Override entry for IOAPIC polarity/trigger correction.
#[derive(Clone, Copy)]
pub struct IsoOverride { pub isa_source: u8, pub gsi: u32, pub active_low: bool, pub level_triggered: bool }

pub static IO_APICS: Mutex<Vec<IoApicInfo>> = Mutex::new(Vec::new());
pub static PCI_REGIONS: Mutex<Vec<SexPciRegion>> = Mutex::new(Vec::new());
pub static ISO_OVERRIDES: Mutex<[Option<IsoOverride>; 256]> = Mutex::new([None; 256]);
pub static LAPIC_ADDR: AtomicU64 = AtomicU64::new(0);
pub const LVT_MODE_TSC_DEADLINE: u32 = td::LVT_MODE_TSC_DEADLINE;

fn lapic() -> *mut u32 { LAPIC_ADDR.load(O::Acquire) as *mut u32 }
unsafe fn rd(p: *const u32, off: isize) -> u32 { p.offset(off / 4).read_volatile() }
unsafe fn wr(p: *mut u32, off: isize, v: u32) { p.offset(off / 4).write_volatile(v); }

pub fn init_apic(rsdp_addr: u64, physical_memory_offset: VirtAddr) {
    unsafe { Port::<u8>::new(0x21).write(0xFF); Port::<u8>::new(0xA1).write(0xFF); }
    crate::hal::acpi::set_hhdm(physical_memory_offset.as_u64());
    let hw = crate::hal::acpi::Hw;
    let tables = unsafe { AcpiTables::from_rsdp(hw, rsdp_addr as usize).expect("ACPI: Failed to parse tables") };
    let platform = AcpiPlatform::new(tables, hw).expect("ACPI: Failed to get platform info");

    if let Some(mcfg) = platform.tables.find_table::<Mcfg>() {
        let mut regs = PCI_REGIONS.lock();
        for r in mcfg.entries() {
            let (s, bs) = (r.pci_segment_group, r.bus_number_start);
            let (be, ba) = (r.bus_number_end, r.base_address);
            serial_println!("APIC: Found PCI Region (Segment {s}, Bus {bs}-{be}, Phys {ba:#x})");
            regs.push(SexPciRegion { segment: s, bus_start: bs, bus_end: be, phys_addr: ba as usize });
        }
    } else {
        serial_println!("APIC: Warning: MCFG table not found or failed to parse. PCIe may not work.");
    }

    let InterruptModel::Apic(info) = platform.interrupt_model else { return };
    let v = (physical_memory_offset + info.local_apic_address).as_u64();
    LAPIC_ADDR.store(v, O::Release);
    serial_println!("APIC: Found LAPIC at {:#x}", info.local_apic_address);
    unsafe { wr(v as *mut u32, 0x0F0, rd(v as *const u32, 0x0F0) | 0x1FF); }

    let mut io_apics = IO_APICS.lock();
    for io in info.io_apics.iter() {
        serial_println!("APIC: Found I/O APIC {} at {:#x}", io.id, io.address);
        let (id, address, base) = (io.id, io.address, io.global_system_interrupt_base);
        io_apics.push(IoApicInfo { id, address, global_system_interrupt_base: base });
    }

    let mut iso_map = ISO_OVERRIDES.lock();
    for i in info.interrupt_source_overrides.iter() {
        let gsi = i.global_system_interrupt;
        if (gsi as usize) < 256 {
            let (src, al) = (i.isa_source, matches!(i.polarity, Polarity::ActiveLow));
            let lv = matches!(i.trigger_mode, TriggerMode::Level);
            iso_map[gsi as usize] = Some(IsoOverride { isa_source: src, gsi, active_low: al, level_triggered: lv });
            serial_println!("APIC: ISO GSI {gsi} <- ISA {src} (active_low={al}, level={lv})");
        }
    }
}

/// Maps an IRQ to a vector on a specific I/O APIC.
pub unsafe fn map_irq(irq: u8, vector: u8, dest_lapic_id: u8, physical_memory_offset: VirtAddr) {
    let (io_apics, iso_map) = (IO_APICS.lock(), ISO_OVERRIDES.lock());
    let gsi = (irq < 16).then(|| iso_map.iter().flatten().find(|o| o.isa_source == irq))
        .flatten().map_or(irq as u32, |o| o.gsi);
    let io = io_apics.iter().find(|io| { let b = io.global_system_interrupt_base; gsi >= b && gsi < b + 24 })
        .or_else(|| io_apics.first()).expect("APIC: No suitable I/O APIC found");

    let sel = (physical_memory_offset + io.address as u64).as_u64() as *mut u32;
    let idx = 0x10 + (gsi - io.global_system_interrupt_base) * 2;
    let bits = iso_map.get(gsi as usize).and_then(|o| *o).map_or(0, |o| ((o.active_low as u32) << 13) | ((o.level_triggered as u32) << 15));
    let low = vector as u32 | bits;
    for (reg, val) in [(idx, low), (idx + 1, (dest_lapic_id as u32) << 24)] {
        sel.write_volatile(reg);
        sel.offset(4).write_volatile(val);
    }
    serial_println!("APIC: Mapped GSI {gsi} (IOAPIC {}) to Vector {vector} (Dest LAPIC {dest_lapic_id}, low={low:#x})", io.id);
}

/// Switches this core's Local APIC timer LVT (`0x320`) into TSC-Deadline mode (`0b10 << 17`)
/// for `vector`, ordered with `MFENCE` before any `WRMSR(0x6E0)` per Intel SDM Vol. 3A.
/// Checks local `CPUID 0x01.ECX[24]` on each core to avoid `#GP` on mismatched APs.
pub fn enable_tsc_deadline_mode(vector: u8) -> bool {
    let p = lapic();
    let ok = !p.is_null() && td::available() && core::arch::x86_64::__cpuid(1).ecx & (1 << 24) != 0;
    if ok { unsafe { wr(p, 0x320, LVT_MODE_TSC_DEADLINE | vector as u32); core::arch::x86_64::_mm_mfence(); } }
    ok
}

/// Initializes the LAPIC timer (Vector 0x20): uses `IA32_TSC_DEADLINE` when supported
/// (`CPUID 0x01.ECX[24]` + Invariant TSC + known `tsc_hz`), with 1 ms periodic fallback.
pub fn init_timer() {
    let p = lapic();
    if p.is_null() { serial_println!("timer.init.done lapic=missing"); return; }
    unsafe { wr(p, 0x3E0, 0x3); }

    let c = cpu_clocks();
    td::init_caps(c.tsc_deadline, c.invariant_tsc, td::rdtsc_ordered(), c.tsc_hz.unwrap_or(0));
    let (per_ms, src) = if let Some(hz) = c.crystal_hz.filter(|_| !c.hypervisor) {
        ((hz / 16_000) as u32, "crystal")
    } else if let Some(n) = unsafe { lapic_counts_over(p, || pit_wait(10)) } {
        (n / 10, "pit")
    } else if let Some(tsc) = c.tsc_hz {
        (unsafe { lapic_counts_over(p, || tsc_wait(tsc, 10)) }.map_or(0, |n| n / 10), "tsc")
    } else { (0, "none") };
    serial_println!("[timer.source] source={src} per_ms={per_ms} crystal_hz={} tsc_hz={} hypervisor={} tsc_deadline={} invariant_tsc={}",
        c.crystal_hz.unwrap_or(0), c.tsc_hz.unwrap_or(0), c.hypervisor as u8, c.tsc_deadline as u8, c.invariant_tsc as u8);

    let count = if (1..=10_000_000).contains(&per_ms) {
        serial_println!("APIC: LAPIC timer calibrated: {per_ms} ticks/ms (source={src})");
        TIMER_COUNT.store(per_ms, O::Release);
        per_ms
    } else {
        serial_println!("APIC: LAPIC timer calibration failed (source={src}); using fallback=1000000");
        1_000_000
    };
    if enable_tsc_deadline_mode(0x20) { td::arm_next_tick(); }
    else { unsafe { wr(p, 0x320, 0x20020); wr(p, 0x380, count); } }
    serial_println!("APIC: LAPIC Timer initialized at Vector 0x20.");
    serial_println!("timer.init.done lapic={:#x} vector=0x20 ticks={per_ms} lvt={:#x} cur_count={}",
        p as u64, unsafe { rd(p, 0x320) }, unsafe { rd(p, 0x390) });
}

#[derive(Clone, Copy)]
pub struct CpuClocks {
    pub crystal_hz: Option<u64>,
    pub tsc_hz: Option<u64>,
    pub hypervisor: bool,
    pub tsc_deadline: bool,
    pub invariant_tsc: bool,
}

/// Reads crystal/TSC rates (leaves 0x15/0x16), `CPUID 0x01.ECX[24]` (TSC_DEADLINE), and
/// `CPUID 0x80000007.EDX[8]` (Invariant TSC).
pub fn cpu_clocks() -> CpuClocks {
    use core::arch::x86_64::__cpuid;
    let (v, l1) = (__cpuid(0), __cpuid(1));
    let inv = __cpuid(0x8000_0000).eax >= 0x8000_0007 && (__cpuid(0x8000_0007).edx & (1 << 8) != 0);
    let mut out = CpuClocks {
        crystal_hz: None, tsc_hz: None, hypervisor: l1.ecx & (1 << 31) != 0,
        tsc_deadline: l1.ecx & (1 << 24) != 0, invariant_tsc: inv,
    };
    if (v.ebx, v.edx, v.ecx) != (0x756e_6547, 0x4965_6e69, 0x6c65_746e) || v.eax < 0x15 { return out; }
    let l15 = __cpuid(0x15);
    let (den, num) = (l15.eax as u64, l15.ebx as u64);
    let base = (v.eax >= 0x16).then(|| (__cpuid(0x16).eax & 0xFFFF) as u64 * 1_000_000).unwrap_or(0);
    let mdl = ((l1.eax >> 4) & 0xF) | ((l1.eax >> 12) & 0xF0);
    out.crystal_hz = match l15.ecx {
        c if c != 0 => Some(c as u64),
        _ if den != 0 && num != 0 && base != 0 => Some(base * den / num),
        _ if (l1.eax >> 8) & 0xF == 6 && matches!(mdl, 0x4E | 0x5E | 0x8E | 0x9E) => Some(24_000_000),
        _ => None,
    };
    out.tsc_hz = out.crystal_hz.filter(|_| den != 0 && num != 0).map(|c| c * num / den).or((base != 0).then_some(base));
    out
}

unsafe fn lapic_counts_over(p: *mut u32, wait: impl FnOnce() -> bool) -> Option<u32> {
    x86_64::instructions::interrupts::disable();
    wr(p, 0x320, 0x10020);
    wr(p, 0x380, u32::MAX);
    let (ok, rem) = (wait(), rd(p, 0x390));
    x86_64::instructions::interrupts::enable();
    (ok && rem < u32::MAX - 1).then(|| u32::MAX.wrapping_sub(rem).wrapping_add(1))
}

pub(crate) fn pit_wait(ms: u64) -> bool {
    let count = ((1_193_182 * ms) / 1000).min(65535) as u16;
    let mut spk = Port::<u8>::new(0x61);
    unsafe {
        let g = spk.read();
        spk.write((g & !0x02) | 0x01);
        Port::<u8>::new(0x43).write(0xB0);
        for b in count.to_le_bytes() { Port::new(0x42).write(b); }
        let start = core::arch::x86_64::_rdtsc();
        for _ in 0..1_000_000 {
            if spk.read() & 0x20 != 0 { return true; }
            if core::arch::x86_64::_rdtsc().wrapping_sub(start) > 2_000_000_000 { break; }
            core::hint::spin_loop();
        }
    }
    false
}

fn tsc_wait(hz: u64, ms: u64) -> bool {
    let (start, until) = (unsafe { core::arch::x86_64::_rdtsc() }, hz / 1000 * ms);
    while unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(start) < until { core::hint::spin_loop(); }
    true
}

pub const TICK_US: u32 = 1000;

/// Microseconds until this core's next timer event (TSC-Deadline or periodic countdown).
pub fn until_tick_us() -> u32 {
    if td::available() { return td::until_deadline_us(td::rdtsc_ordered()); }
    let p = lapic();
    if p.is_null() { return 0; }
    let per = TIMER_COUNT.load(O::Relaxed).max(1) as u64;
    ((unsafe { rd(p, 0x390) } as u64 * TICK_US as u64) / per).min(TICK_US as u64) as u32
}

static TIMER_COUNT: AtomicU32 = AtomicU32::new(1_000_000);

/// Starts this AP's local timer in TSC-Deadline mode when BSP enabled it, else periodic.
pub fn start_local_timer() {
    if enable_tsc_deadline_mode(0x20) { td::arm_next_tick(); return; }
    let p = lapic();
    unsafe { wr(p, 0x3E0, 0x3); wr(p, 0x320, 0x20020); wr(p, 0x380, TIMER_COUNT.load(O::Acquire)); }
}

/// Masks and disarms this core's LAPIC timer before it parks or sleeps.
pub fn stop_local_timer() {
    let p = lapic();
    if p.is_null() { return; }
    unsafe { wr(p, 0x320, 0x10020); }
    if td::available() { td::disarm(); } else { unsafe { wr(p, 0x380, 0); } }
}
pub fn resume_local_timer() { start_local_timer(); }

// Tickless idle and power code (mw5) asks for the clock through these; they sit on `tsc_deadline`.
pub fn is_tsc_deadline() -> bool { td::available() }
/// `TICKS`, caught up from the TSC when the deadline timer is on.
pub fn sync_ticks() -> u64 {
    if !td::available() { return crate::interrupts::TICKS.load(O::Relaxed); }
    let t = td::ticks_now(td::rdtsc_ordered());
    crate::interrupts::TICKS.fetch_max(t, O::AcqRel).max(t)
}
fn tsc_hz() -> u64 { td::STATE.ro.0[3].load(O::Acquire) }
/// Arms this core's deadline `ms` milliseconds from now (deadline mode only).
pub fn arm_oneshot_ms(ms: u64) {
    if !td::available() { return; }
    let cycles = ms.max(1).saturating_mul(tsc_hz() / 1_000);
    td::arm_before_idle(td::rdtsc_ordered().saturating_add(cycles));
}
pub fn tsc_to_us(delta: u64) -> u32 { td::cycles_to_unit(delta, tsc_hz(), 1_000_000).min(u32::MAX as u64) as u32 }

pub fn enable_local() {
    let p = lapic();
    assert!(!p.is_null(), "SMP_NO_LAPIC");
    unsafe { wr(p, 0x080, 0); wr(p, 0x0F0, rd(p, 0x0F0) | 0x1FF); }
}

pub fn local_id() -> u32 { unsafe { rd(lapic(), 0x020) >> 24 } }

unsafe fn send_icr(max: u32, hi: Option<u32>, lo: u32) {
    let p = lapic();
    if p.is_null() { return; }
    for _ in 0..max { if rd(p, 0x300) & (1 << 12) == 0 { break; } core::hint::spin_loop(); }
    if let Some(h) = hi { wr(p, 0x310, h); }
    wr(p, 0x300, lo);
}

pub fn send_to_others(vector: u8) { unsafe { send_icr(u32::MAX, None, (0b11 << 18) | (1 << 14) | vector as u32); } }
pub fn stop_others() { unsafe { send_icr(1_000_000, None, (0b11 << 18) | (1 << 14) | (0b100 << 8)); } }

fn x2apic_enabled() -> bool {
    unsafe { x86_64::registers::model_specific::Msr::new(0x1B).read() & (1 << 10) != 0 }
}

pub fn send_to_lapic(lapic_id: u32, vector: u8) {
    let lo = (1 << 14) | vector as u32;
    x86_64::instructions::interrupts::without_interrupts(|| unsafe {
        if x2apic_enabled() {
            core::arch::x86_64::_mm_mfence();
            core::arch::x86_64::_mm_lfence();
            x86_64::registers::model_specific::Msr::new(0x830).write(((lapic_id as u64) << 32) | lo as u64);
        } else if lapic_id < 256 {
            send_icr(u32::MAX, Some(lapic_id << 24), lo);
        }
    });
}

pub fn send_to_core(core: u32, vector: u8) {
    if let Some(id) = crate::smp::local_apic_of(core) { send_to_lapic(id, vector); }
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
