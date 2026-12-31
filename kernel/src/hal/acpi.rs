// SPDX-License-Identifier: GPL-3.0-only
//! ACPI power: shut down (S5), restart, the power button, power sensors and CPU idle and
//! performance states.
//!
//! Fixed hardware comes straight from the FADT and is driven by small, bounds-checked code
//! here, so shutting down and restarting never depend on AML. The kernel never runs AML:
//! the ACPI service (`servers/sexacpi`, ring 3) runs the interpreter for what only AML can
//! tell (`\_S5` when it differs from the table bytes, `\_PTS`, batteries, lids, thermal
//! zones, `_CST`, I2C HID devices). It reads the tables and reaches the hardware the
//! firmware names through the firmware window below, which refuses RAM, the kernel's own
//! ports and PCI BARs, and it reports back what it found. If it crashes or hangs, only it
//! stops; shutting down, restarting and the power button keep working.
//!
//! The authority to shut down is a `Power` capability (`sex_pdx::power`); see `invoke`.

use crate::serial_println;
use acpi::address::{AddressSpace, GenericAddress};
use acpi::sdt::fadt::Fadt;
use acpi::{AcpiTables, Handle, PciAddress, PhysicalMapping};
use alloc::vec::Vec;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use sex_pdx::power as w;
use x86_64::instructions::port::Port;

/// The IDT vector the SCI is routed to.
pub const SCI_VECTOR: u8 = 0x29;

static HHDM: AtomicU64 = AtomicU64::new(0);
pub(crate) fn set_hhdm(hhdm: u64) { HHDM.store(hhdm, Ordering::Release); }

const fn reply(s: u64, v: u64) -> [u64; 5] { [s, v, 0, 0, 0] }
const fn status(s: u64) -> [u64; 5] { reply(s, 0) }
fn pack_slp_typ(v: u64) -> u32 { (v & 7) as u32 | (((v >> 8) & 7) as u32) << 8 }
fn s3_ready() -> bool {
    S3_TYP.load(Ordering::Acquire) != u32::MAX
        && FACS_PHYS.load(Ordering::Acquire) != 0
        && S3_WAKE_PHYS.load(Ordering::Acquire) != 0
}

// ── Hardware access for the tables ──────────────────────────────────────────

#[derive(Clone, Copy)]
pub struct Hw;

fn phys<T>(address: usize) -> *mut T { (HHDM.load(Ordering::Relaxed) + address as u64) as *mut T }

fn pci_ecam(address: PciAddress, offset: u16) -> Option<usize> {
    let regions = crate::apic::PCI_REGIONS.try_lock()?;
    let r = regions.iter().find(|r| r.segment == address.segment() && (r.bus_start..=r.bus_end).contains(&address.bus()))?;
    Some(r.phys_addr + (((address.bus() - r.bus_start) as usize) << 20 | (address.device() as usize) << 15 | (address.function() as usize) << 12) + offset as usize)
}
fn pci_mask(bytes: u8) -> u32 {
    match bytes { 0 => 0, 1 => 0xFF, 2 => 0xFFFF, _ => u32::MAX }
}
fn pci_op(a: PciAddress, offset: u16, bytes: u8, write: Option<u32>) -> u32 {
    if bytes == 0 { return 0; }
    if let Some(at) = pci_ecam(a, offset) {
        return unsafe {
            match write {
                Some(v) => { mmio_write(at, bytes, v as u64); 0 }
                None => mmio_read(at, bytes) as u32,
            }
        };
    }
    if a.segment() != 0 || offset >= 256 { return if write.is_some() { 0 } else { u32::MAX }; }
    let (b, d, f, at) = (a.bus(), a.device(), a.function(), (offset & 0xFC) as u8);
    let (shift, mask) = ((offset & 3) * 8, pci_mask(bytes));
    unsafe {
        let old = if write.is_some() && bytes == 4 { 0 } else { crate::hal::pci::pci_config_read(b, d, f, at) };
        match write {
            Some(v) => { crate::hal::pci::pci_config_write(b, d, f, at, (old & !(mask << shift)) | ((v & mask) << shift)); 0 }
            None => (old >> shift) & mask,
        }
    }
}
/// Waits by the TSC where CPUID gives its rate. Otherwise one write to the POST port per
/// microsecond: an ISA bus cycle on old boards, but slower on the x17, where a lease with
/// one 10 ms PCI power stall took 68 ms of boot (v540 lease marks).
pub(crate) fn stall_us(us: u64) {
    let Some(hz) = crate::apic::cpu_clocks().tsc_hz else {
        return for _ in 0..us { unsafe { Port::<u8>::new(0x80).write(0) } };
    };
    let (start, ticks) = (crate::boot_cost::now(), hz / 1_000_000 * us);
    while crate::boot_cost::now().wrapping_sub(start) < ticks { core::hint::spin_loop() }
}

macro_rules! hw_rw {
    ($($r:ident $w:ident $a:ty, $t:ty, $n:expr => $rf:ident $wf:ident;)*) => {$(
        fn $r(&self, a: $a) -> $t { unsafe { $rf(a, $n) as $t } }
        fn $w(&self, a: $a, v: $t) { unsafe { $wf(a, $n, v as u64) } }
    )*};
    (pci $($r:ident $w:ident $t:ty, $n:expr;)*) => {$(
        fn $r(&self, a: PciAddress, o: u16) -> $t { pci_op(a, o, $n, None) as $t }
        fn $w(&self, a: PciAddress, o: u16, v: $t) { pci_op(a, o, $n, Some(v as u32)); }
    )*};
}

impl acpi::Handler for Hw {
    unsafe fn map_physical_region<T>(&self, physical_address: usize, size: usize) -> PhysicalMapping<Self, T> {
        PhysicalMapping {
            physical_start: physical_address,
            virtual_start: NonNull::new(phys::<T>(physical_address)).unwrap(),
            region_length: size,
            mapped_length: size,
            handler: *self,
        }
    }
    fn unmap_physical_region<T>(_region: &PhysicalMapping<Self, T>) {}
    hw_rw!(
        read_u8 write_u8 usize, u8, 1 => mmio_read mmio_write;
        read_u16 write_u16 usize, u16, 2 => mmio_read mmio_write;
        read_u32 write_u32 usize, u32, 4 => mmio_read mmio_write;
        read_u64 write_u64 usize, u64, 8 => mmio_read mmio_write;
        read_io_u8 write_io_u8 u16, u8, 1 => io_read io_write;
        read_io_u16 write_io_u16 u16, u16, 2 => io_read io_write;
        read_io_u32 write_io_u32 u16, u32, 4 => io_read io_write;
    );
    hw_rw!(pci
        read_pci_u8 write_pci_u8 u8, 1;
        read_pci_u16 write_pci_u16 u16, 2;
        read_pci_u32 write_pci_u32 u32, 4;
    );
    fn nanos_since_boot(&self) -> u64 { crate::interrupts::TICKS.load(Ordering::Relaxed).saturating_mul(1_000_000) }
    fn stall(&self, us: u64) { stall_us(us.min(100_000)) }
    fn sleep(&self, ms: u64) { stall_us(ms.min(2_000) * 1000) }
    // Table parsing only. acpi 6.1.1 needs its "aml" feature to build with "alloc", so these
    // exist, but the kernel never constructs an interpreter: sexacpi runs AML in ring 3.
    fn create_mutex(&self) -> Handle { Handle(0) }
    fn acquire(&self, _: Handle, _: u16) -> Result<(), acpi::aml::AmlError> { Ok(()) }
    fn release(&self, _: Handle) {}
}

// ── Generic address registers ───────────────────────────────────────────────

unsafe fn io_read(port: u16, bytes: u8) -> u64 {
    unsafe { match bytes { 1 => Port::<u8>::new(port).read() as u64, 2 => Port::<u16>::new(port).read() as u64, _ => Port::<u32>::new(port).read() as u64 } }
}
unsafe fn io_write(port: u16, bytes: u8, v: u64) {
    unsafe { match bytes { 1 => Port::<u8>::new(port).write(v as u8), 2 => Port::<u16>::new(port).write(v as u16), _ => Port::<u32>::new(port).write(v as u32) } }
}
unsafe fn mmio_read(a: usize, bytes: u8) -> u64 {
    unsafe { match bytes { 1 => phys::<u8>(a).read_volatile() as u64, 2 => phys::<u16>(a).read_volatile() as u64, 4 => phys::<u32>(a).read_volatile() as u64, _ => phys::<u64>(a).read_volatile() } }
}
unsafe fn mmio_write(a: usize, bytes: u8, v: u64) {
    unsafe { match bytes { 1 => phys::<u8>(a).write_volatile(v as u8), 2 => phys::<u16>(a).write_volatile(v as u16), 4 => phys::<u32>(a).write_volatile(v as u32), _ => phys::<u64>(a).write_volatile(v) } }
}

fn gas_bytes(g: &GenericAddress) -> u8 {
    match g.access_size {
        1..=4 => 1 << (g.access_size - 1),
        _ => match g.bit_width { 0..=8 => 1, 9..=16 => 2, 17..=32 => 4, _ => 8 },
    }
}
fn gas_pci(g: &GenericAddress) -> PciAddress {
    PciAddress::new(0, 0, (g.address >> 32) as u8, (g.address >> 16) as u8)
}
fn gas_op(g: &GenericAddress, write: Option<u64>) -> Option<u64> {
    if g.address == 0 { return None; }
    let b = gas_bytes(g);
    Some(unsafe {
        match (g.address_space, write) {
            (AddressSpace::SystemIo, None) => io_read(g.address as u16, b),
            (AddressSpace::SystemIo, Some(v)) => { io_write(g.address as u16, b, v); 0 }
            (AddressSpace::SystemMemory, None) => mmio_read(g.address as usize, b),
            (AddressSpace::SystemMemory, Some(v)) => { mmio_write(g.address as usize, b, v); 0 }
            (AddressSpace::PciConfigSpace, _) => pci_op(gas_pci(g), g.address as u16, b.min(4), write.map(|v| v as u32)) as u64,
            _ => return None,
        }
    })
}
fn gas_read(g: &GenericAddress) -> Option<u64> { gas_op(g, None) }
fn gas_write(g: &GenericAddress, v: u64) -> bool { gas_op(g, Some(v)).is_some() }
/// A sub-register of a block: `bytes` wide at `offset`.
fn gas_part(g: &GenericAddress, offset: u64, bytes: u8) -> GenericAddress {
    GenericAddress { address_space: g.address_space, bit_width: bytes * 8, bit_offset: 0, access_size: bytes.min(3), address: g.address + offset }
}
fn gas_label(g: Option<&GenericAddress>) -> (&'static str, u64) {
    let Some(g) = g else { return ("none", 0) };
    let k = match g.address_space { AddressSpace::SystemIo => "io", AddressSpace::SystemMemory => "mmio", AddressSpace::PciConfigSpace => "pci", _ => "other" };
    (k, g.address)
}

// ── What the tables say ────────────────────────────────────────────────────

struct Fixed {
    pm1a_evt: Option<GenericAddress>,
    pm1b_evt: Option<GenericAddress>,
    /// Bytes in each half (status, enable) of a PM1 event block.
    pm1_half: u8,
    pm1a_cnt: Option<GenericAddress>,
    pm1b_cnt: Option<GenericAddress>,
    sleep_cnt: Option<GenericAddress>,
    reset: Option<(GenericAddress, u8)>,
    sci: u16,
    hw_reduced: bool,
    power_button_fixed: bool,
}
static FIXED: spin::Once<Fixed> = spin::Once::new();
/// SLP_TYPa / SLP_TYPb for S5 and S3: from the DSDT bytes, or as the ACPI service read `\_S5`/`\_S3`.
static S5: AtomicU32 = AtomicU32::new(u32::MAX);
static S3_TYP: AtomicU32 = AtomicU32::new(u32::MAX);
static FACS_PHYS: AtomicU64 = AtomicU64::new(0);
static S3_WAKE_PHYS: AtomicU64 = AtomicU64::new(0);
/// What may end `sleep_commit`'s wait; 0 while it isn't waiting.
static WAKE_MASK: AtomicU8 = AtomicU8::new(0);
static DOCKED_DISPLAY: AtomicBool = AtomicBool::new(false);
static WAKE_COUNT: AtomicU8 = AtomicU8::new(0);
static RTC_MAPPED: AtomicBool = AtomicBool::new(false);
#[repr(align(64))]
struct WakeLine(AtomicU64);
static WAKE_LINE: WakeLine = WakeLine(AtomicU64::new(0));
static LAST_INPUT_TICK: AtomicU64 = AtomicU64::new(0);

/// Reserves one 4 KiB low physical page (`< 1 MiB`) for the ACPI S3 waking vector.
pub fn s3_wake_usable(memmap: &limine::request::MemmapResponse) -> Option<u64> {
    for e in memmap.entries().iter().filter(|e| e.type_ == 0) {
        let start = e.base.max(0x8000);
        let aligned = (start + 4095) & !4095;
        let end = (e.base + e.length).min(0x9F000);
        if aligned + 4096 <= end {
            S3_WAKE_PHYS.store(aligned, Ordering::Release);
            return Some(aligned);
        }
    }
    None
}

pub fn note_input_activity() { LAST_INPUT_TICK.store(crate::apic::sync_ticks(), Ordering::Relaxed); }

pub fn note_wake(bit: u8) {
    if SLEEPING.load(Ordering::Acquire) && (WAKE_MASK.load(Ordering::Acquire) & bit) != 0 {
        WAKE_LINE.0.fetch_or(bit as u64, Ordering::AcqRel);
    }
}

/// How the last start ended, kept in the RTC across resets and the power button
/// (`clock_source::mark`); the next start logs it as `[power.last_end]`.
mod end { pub const KERNEL: u8 = 0x10; pub const FILES: u8 = 0x20; pub const BEGIN: u8 = 0x30; pub const FLUSHED: u8 = 0x31;
    pub const RESTART: u8 = 0x40; pub const FADT: u8 = 0x41; pub const CF9: u8 = 0x42; pub const KBC: u8 = 0x43; pub const TRIPLE: u8 = 0x44; pub const FULL: u8 = 0x45;
    pub const OFF: u8 = 0x50; pub const CUT: u8 = 0x51; }
/// Flags: 1 = a driver held a switched-power device (the RTX) at the mark, 2 = unknown.
fn end_mark(stage: u8) {
    let flags = if stage >= end::BEGIN { crate::lease_handover::any_held_now().map_or(2, |h| h as u8) } else { 0 };
    crate::clock_source::mark(stage, flags);
}
fn log_last_end() {
    let b = crate::clock_source::alarm_bytes();
    serial_println!("[power.cmos_alarm] sec={:#04x} min={:#04x} hour={:#04x} reg_b={:#04x}", b[0], b[1], b[2], b[3]);
    let Some((stage, flags)) = crate::clock_source::last_mark() else { serial_println!("[power.last_end] stage=none"); return };
    let what = match stage {
        end::KERNEL => "kernel_only: the last start never reached Files (hung in early boot)",
        end::FILES => "running: the last start ended without a SexOS restart or off (power button, hang, power loss)",
        end::BEGIN | end::FLUSHED | end::RESTART => "in_restart: stopped inside SexOS before the reset was written",
        end::FADT | end::CF9 | end::KBC => "reset_written: the CPU stopped after the reset; a hang after this is firmware or loader",
        end::FULL => "full_reset_written: 0xCF9 0x0E (power-cycling reset) was written; a hang after this is firmware or loader",
        end::TRIPLE => "reset_failed: every reset method returned",
        end::OFF => "off", end::CUT => "cut", _ => "unknown",
    };
    serial_println!("[power.last_end] stage={:#x} gpu_held={} what={}", stage, match flags { 0 => "0", 1 => "1", _ => "unknown" }, what);
}
static INFO: spin::Mutex<w::Info> = spin::Mutex::new(w::Info { flags: 0, idle_state: 1, idle_latency_us: 1, batteries: 0, lids: 0, thermal_zones: 0, i2c_hid: 0 });

const PM1_PWRBTN: u64 = 1 << 8;
const PM1_RTC: u64 = 1 << 10;
const PM1_PCIEXP_WAKE: u64 = 1 << 14;
const PM1_WAK: u64 = 1 << 15;
const PM1_SCI_EN: u64 = 1;
const PM1_SLP_EN: u64 = 1 << 13;

/// PM1 wake enables for a sleep: the power button and RTC alarm as `mask` allows, PCIe
/// PME unless `mask` takes it. GPEs stay the ACPI service's (any SCI while asleep wakes).
fn arm_sleep_wake_sources(f: &Fixed, mask: u8) {
    pm1_status_clear(f, PM1_PWRBTN | PM1_RTC | PM1_PCIEXP_WAKE | PM1_WAK);
    for g in [f.pm1a_evt, f.pm1b_evt].iter().flatten() {
        let en = gas_part(g, f.pm1_half as u64, f.pm1_half);
        let mut v = gas_read(&en).unwrap_or(0) & !(PM1_PWRBTN | PM1_RTC | PM1_PCIEXP_WAKE);
        if (mask & w::WAKE_PWRBTN as u8) != 0 && f.power_button_fixed { v |= PM1_PWRBTN; }
        if (mask & w::WAKE_RTC as u8) != 0 { v |= PM1_RTC; }
        // PCIEXP_WAKE_DIS (bit 14 of PM1_EN) is a disable bit: set it when PME may not wake.
        if (mask & w::WAKE_PME as u8) == 0 { v |= PM1_PCIEXP_WAKE; }
        gas_write(&en, v);
    }
}

fn disarm_sleep_wake_sources(f: &Fixed) {
    for g in [f.pm1a_evt, f.pm1b_evt].iter().flatten() {
        let en = gas_part(g, f.pm1_half as u64, f.pm1_half);
        let v = (gas_read(&en).unwrap_or(0) & !PM1_RTC) | if f.power_button_fixed { PM1_PWRBTN } else { 0 };
        gas_write(&en, v);
    }
}

fn rtc_rd(reg: u8) -> u8 { unsafe { Port::<u8>::new(0x70).write(reg); Port::<u8>::new(0x71).read() } }
fn rtc_wr(reg: u8, val: u8) { unsafe { Port::<u8>::new(0x70).write(reg); Port::<u8>::new(0x71).write(val); } }
fn from_bcd(v: u8, bin: bool) -> u8 { if bin { v } else { (v >> 4) * 10 + (v & 0xF) } }
fn to_bcd(v: u8, bin: bool) -> u8 { if bin { v } else { ((v / 10) << 4) | (v % 10) } }

fn cmos_rtc_arm(secs: u8) {
    if !RTC_MAPPED.swap(true, Ordering::AcqRel) {
        unsafe { crate::apic::map_irq(8, 0x28, 0, x86_64::VirtAddr::new(HHDM.load(Ordering::Relaxed))); }
    }
    x86_64::instructions::interrupts::without_interrupts(|| {
        for _ in 0..10_000 { if rtc_rd(0x0A) & 0x80 == 0 { break; } stall_us(10); }
        let reg_b = rtc_rd(0x0B);
        let bin = (reg_b & 0x04) != 0;
        let h24 = (reg_b & 0x02) != 0;
        let s = from_bcd(rtc_rd(0x00), bin);
        let m = from_bcd(rtc_rd(0x02), bin);
        let raw_h = rtc_rd(0x04);
        let h = if h24 { from_bcd(raw_h, bin) } else {
            let pm = (raw_h & 0x80) != 0;
            let base = from_bcd(raw_h & 0x7F, bin) % 12;
            if pm { base + 12 } else { base }
        };
        let total = (h as u32) * 3600 + (m as u32) * 60 + (s as u32) + (secs.clamp(1, 30) as u32);
        let nh = ((total / 3600) % 24) as u8;
        let nm = ((total / 60) % 60) as u8;
        let ns = (total % 60) as u8;
        rtc_wr(0x01, to_bcd(ns, bin));
        rtc_wr(0x03, to_bcd(nm, bin));
        let ah = if h24 { to_bcd(nh, bin) } else {
            let pm = nh >= 12;
            let h12 = match nh % 12 { 0 => 12, x => x };
            to_bcd(h12, bin) | if pm { 0x80 } else { 0 }
        };
        rtc_wr(0x05, ah);
        let _ = rtc_rd(0x0C);
        rtc_wr(0x0B, reg_b | 0x20);
    });
}

fn cmos_rtc_disarm() {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let reg_b = rtc_rd(0x0B);
        rtc_wr(0x0B, reg_b & !0x20);
        let _ = rtc_rd(0x0C);
    });
}

fn pm1_status_read(f: &Fixed) -> u64 {
    let mut v = 0;
    for g in [f.pm1a_evt, f.pm1b_evt].iter().flatten() { v |= gas_read(&gas_part(g, 0, f.pm1_half)).unwrap_or(0); }
    v
}
fn pm1_status_clear(f: &Fixed, bits: u64) {
    for g in [f.pm1a_evt, f.pm1b_evt].iter().flatten() { gas_write(&gas_part(g, 0, f.pm1_half), bits); }
}
fn pm1_enable(f: &Fixed, bits: u64) {
    for g in [f.pm1a_evt, f.pm1b_evt].iter().flatten() {
        let en = gas_part(g, f.pm1_half as u64, f.pm1_half);
        let old = gas_read(&en).unwrap_or(0);
        gas_write(&en, old | bits);
    }
}

// ── The firmware window (the ACPI service) ─────────────────────────────────

/// The domain holding the `FIRMWARE` right; told `OP_PREPARE` so it can run `\_PTS`.
static FIRMWARE_PD: AtomicU32 = AtomicU32::new(0);
pub fn set_firmware(pd: u32) { FIRMWARE_PD.store(pd, Ordering::Release); }
/// FADT, DSDT, then each SSDT: (physical address, length, signature).
static TABLES: spin::Once<Vec<(u64, u32, u32)>> = spin::Once::new();
/// Words 1..=3 of the last `Sensors` the service reported.
static SENSOR_WORDS: spin::Mutex<Option<[u64; 3]>> = spin::Mutex::new(None);

/// Limine memory map types the window never touches: usable RAM, bootloader-reclaimable,
/// kernel and modules, framebuffer. ACPI-reclaimable (the tables) is read only.
pub(crate) fn memory_refused(address: u64, length: u64, write: bool) -> bool {
    let Some(map) = crate::MEMMAP_REQUEST.response() else { return true };
    let end = match address.checked_add(length) { Some(e) => e, None => return true };
    map.entries().iter().any(|e| {
        let t = e.type_ as u64;
        let refused = matches!(t, 0 | 5 | 6 | 7) || (write && t == 2);
        refused && address < e.base + e.length && end > e.base
    })
}
/// Whether the HHDM maps `address` (4 KiB, 2 MiB or 1 GiB leaf).
/// Whether HHDM + `address` is mapped *to physical `address`*. The HHDM is a fixed offset,
/// so any other result means `address` aliases a non-HHDM kernel mapping (code, heap,
/// stacks) and must be refused.
fn mapped(address: u64) -> bool {
    use x86_64::registers::control::Cr3;
    if address >= 1 << 52 { return false; }
    let hhdm = HHDM.load(Ordering::Relaxed);
    let Some(va) = hhdm.checked_add(address) else { return false };
    let mut table = Cr3::read().0.start_address().as_u64();
    for shift in [39u64, 30, 21, 12] {
        let entry = unsafe { core::ptr::read_volatile((hhdm + table + ((va >> shift) & 511) * 8) as *const u64) };
        if entry & 1 == 0 { return false; }
        if shift == 12 || (shift != 39 && entry & (1 << 7) != 0) {
            let size = 1u64 << shift;
            let frame = entry & 0x000f_ffff_ffff_f000 & !(size - 1);
            return frame + (va & (size - 1)) == address;
        }
        table = entry & 0x000f_ffff_ffff_f000;
    }
    false
}
fn width_ok(width: u64) -> Option<u8> { matches!(width, 1 | 2 | 4 | 8).then_some(width as u8) }

/// A copy of the SMBIOS structure table, served as the last `FW_TABLE` entry ("SMBI").
static SMBIOS_COPY: spin::Once<Vec<u8>> = spin::Once::new();

/// `length` bytes of firmware memory (never usable RAM), through the HHDM when it maps them,
/// else through a fresh read-only mapping: firmware puts SMBIOS in reserved memory, which
/// the HHDM may leave out.
fn firmware_bytes(address: u64, length: usize) -> Option<Vec<u8>> {
    if length == 0 || memory_refused(address, length as u64, false) { return None; }
    let src = if mapped(address) && mapped(address + length as u64 - 1) {
        HHDM.load(Ordering::Relaxed) + address
    } else {
        use x86_64::structures::paging::PageTableFlags as F;
        let base = address & !0xFFF;
        let bytes = ((address + length as u64 + 0xFFF) & !0xFFF) - base;
        let va = crate::memory::va_allocator::allocate_va(bytes as usize)?;
        let ok = crate::memory::manager::GLOBAL_VAS.lock().as_mut()
            .is_some_and(|v| v.map_physical_range(x86_64::VirtAddr::new(va), base, bytes, F::PRESENT | F::NO_EXECUTE, 0).is_ok());
        if !ok { return None; }
        va + (address - base)
    };
    Some((0..length).map(|i| unsafe { core::ptr::read_volatile((src + i as u64) as *const u8) }).collect())
}

/// Copies the SMBIOS structure table found from Limine's entry point.
fn smbios_copy() -> Option<u32> {
    let r = crate::SMBIOS_REQUEST.response()?;
    let hhdm = HHDM.load(Ordering::Relaxed);
    let le32 = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
    let ep = |p: u64, n: usize, tag: &[u8]| (p != 0).then(|| firmware_bytes(p.checked_sub(hhdm).unwrap_or(p), n)).flatten().filter(|b| b.starts_with(tag));
    let (address, length, major, minor) = if let Some(b) = ep(r.entry_64 as u64, 24, b"_SM3_") {
        (u64::from_le_bytes(b[16..24].try_into().unwrap()), le32(&b[12..16]), b[7], b[8])
    } else if let Some(b) = ep(r.entry_32 as u64, 31, b"_SM_") {
        (le32(&b[24..28]) as u64, u16::from_le_bytes([b[22], b[23]]) as u32, b[6], b[7])
    } else {
        return None;
    };
    let copy = firmware_bytes(address, length.min(64 * 1024) as usize);
    serial_println!("[acpi.smbios] version={}.{} table={:#x} length={} readable={}", major, minor, address, length, copy.is_some() as u8);
    let copy = copy?;
    let n = copy.len() as u32;
    SMBIOS_COPY.call_once(|| copy);
    Some(n)
}

fn fw_table(index: u64, offset: u64) -> [u64; 5] {
    let Some(&(address, length, signature)) = TABLES.get().and_then(|t| t.get(index as usize)) else { return status(w::INVALID) };
    let copy = (signature == u32::from_le_bytes(*b"SMBI")).then(|| SMBIOS_COPY.get()).flatten();
    let mut buf = [0u8; 24];
    for (k, b) in buf.iter_mut().enumerate() {
        let at = offset + k as u64;
        if at < length as u64 {
            *b = match copy { Some(c) => c[at as usize], None => unsafe { phys::<u8>((address + at) as usize).read_volatile() } };
        }
    }
    let word = |i: usize| u64::from_le_bytes(buf[i * 8..i * 8 + 8].try_into().unwrap());
    [w::OK, length as u64 | (signature as u64) << 32, word(0), word(1), word(2)]
}
fn fw_io(arg: u64, value: u64) -> [u64; 5] {
    let (port, write) = (arg as u16, (arg >> 24) & 1 != 0);
    let Some(width) = width_ok((arg >> 16) & 0xFF).filter(|w| *w <= 4) else { return status(w::INVALID) };
    if w::port_reserved(port, width) { return status(w::DENIED); }
    let v = unsafe { if write { io_write(port, width, value); 0 } else { io_read(port, width) } };
    reply(w::OK, v)
}
fn fw_mem(address: u64, mode: u64, value: u64) -> [u64; 5] {
    let write = (mode >> 8) & 1 != 0;
    let Some(width) = width_ok(mode & 0xFF) else { return status(w::INVALID) };
    if address % width as u64 != 0 { return status(w::INVALID); }
    if memory_refused(address, width as u64, write) || !mapped(address) || !mapped(address + width as u64 - 1) { return status(w::DENIED); }
    let v = unsafe { if write { mmio_write(address as usize, width, value); 0 } else { mmio_read(address as usize, width) } };
    reply(w::OK, v)
}
fn fw_pci(arg: u64, mode: u64, value: u64) -> [u64; 5] {
    let write = (mode >> 8) & 1 != 0;
    let Some(width) = width_ok(mode & 0xFF).filter(|w| *w <= 4) else { return status(w::INVALID) };
    let offset = (arg & 0xFFF) as u16;
    if offset as u32 + width as u32 > 4096 || offset % width as u16 != 0 { return status(w::INVALID); }
    // BARs, bridge buses and windows: only below a hot-plug port, where the ACPI service
    // numbers and places what arrives (`crate::hotplug`).
    if write && w::pci_write_reserved(offset, width) && !(arg >> 32 == 0 && crate::hotplug::below((arg >> 24) as u8)) { return status(w::DENIED); }
    let a = PciAddress::new((arg >> 32) as u16, (arg >> 24) as u8, ((arg >> 19) & 31) as u8, ((arg >> 16) & 7) as u8);
    reply(w::OK, pci_op(a, offset, width, write.then_some(value as u32)) as u64)
}
/// The service's inventory: counts for `INFO`, `\_S5` as AML reads it.
fn fw_inventory(counts: u64, s5: u64, failed: u64) -> [u64; 5] {
    let mut info = INFO.lock();
    if failed != 0 {
        info.flags = (info.flags & !w::AML) | w::AML_QUARANTINED;
        serial_println!("[acpi.firmware.inventory] aml=0 quarantined=1");
        return status(w::OK);
    }
    info.batteries = counts as u8; info.lids = (counts >> 8) as u8;
    info.thermal_zones = (counts >> 16) as u8; info.i2c_hid = (counts >> 24) as u8;
    if (counts >> 32) & 1 != 0 { info.flags |= w::AML; }
    if s5 != u64::MAX { S5.store(pack_slp_typ(s5), Ordering::Release); }
    let can_off = S5.load(Ordering::Acquire) != u32::MAX && FIXED.get().map_or(false, |f| f.pm1a_cnt.is_some() || f.sleep_cnt.is_some());
    if can_off { info.flags |= w::CAN_OFF; }
    serial_println!("[acpi.firmware.inventory] aml={} batteries={} lids={} thermal={} i2c_hid={} s5={:#x}",
        (info.flags & w::AML != 0) as u8, info.batteries, info.lids, info.thermal_zones, info.i2c_hid, S5.load(Ordering::Acquire));
    status(w::OK)
}
/// One `_CST` state the service found that MWAIT enters. The kernel takes it only where
/// MONITOR/MWAIT exist and the local APIC timer keeps running in deep states (ARAT),
/// and only C2 and deeper; which one each idle period uses is `sex_idle::choose`.
fn fw_idle(arg: u64) -> [u64; 5] {
    let (kind, latency, hint) = (arg as u8, (arg >> 8) as u16, (arg >> 32) as u32);
    let monitor = cpuid(1, 0).ecx & (1 << 3) != 0;
    let arat = max_leaf() >= 6 && cpuid(6, 0).eax & (1 << 2) != 0;
    if !(monitor && arat) { return status(w::INVALID); }
    let mut table = IDLE_STATES.lock();
    let mut t = *table;
    if !t.add(sex_idle::State { kind, hint, latency_us: latency as u32 }) { return status(w::INVALID); }
    *table = t;
    for (i, s) in t.states().iter().enumerate() { IDLE_PACKED[i].store(s.hint as u64 | (s.latency_us as u64) << 8 | (s.kind as u64) << 40, Ordering::Release); }
    IDLE_COUNT.store(t.len(), Ordering::Release);
    let mut info = INFO.lock();
    if kind >= info.idle_state { info.idle_state = kind; info.idle_latency_us = latency; }
    info.flags |= w::MWAIT_IDLE;
    serial_println!("[acpi.firmware.idle] c={} latency_us={} hint={:#x} states={}", kind, latency, hint, t.len());
    status(w::OK)
}

fn this_core() -> u32 {
    if crate::core_local::INITIALIZED.load(Ordering::Acquire) { crate::core_local::CoreLocal::get().core_id } else { 0 }
}

// ── CPU performance and idle ───────────────────────────────────────────────

const RESIDENCY_SAMPLE_MS: u64 = 500;
/// MWAIT states by exit latency (`sex_idle::Table`), written once at boot by `fw_idle`;
/// packed for the lock-free idle path (`hint | latency_us << 8 | kind << 40`).
static IDLE_STATES: spin::Mutex<sex_idle::Table> = spin::Mutex::new(sex_idle::Table::new());
static IDLE_PACKED: [AtomicU64; sex_idle::MAX] = [const { AtomicU64::new(0) }; sex_idle::MAX];
static IDLE_COUNT: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
/// Longest exit latency each profile accepts (performance, balanced, saver), microseconds.
const PROFILE_IDLE_LIMIT_US: [u32; 3] = [100, 1500, u32::MAX];
#[repr(align(64))]
struct Line([AtomicU64; 8]);
static MONITOR_LINES: [Line; 64] = [const { Line([const { AtomicU64::new(0) }; 8]) }; 64];

/// Cache-line-isolated per-core idle state (64 B aligned; `MONITOR_LINES` stays separate).
#[repr(align(64))]
struct CoreIdle {
    profile_epoch: AtomicU32,
    phys_core: AtomicU32,
    last_residency_ms: AtomicU64,
    residency: [AtomicU64; 3],
    usage: [AtomicU64; sex_idle::MAX + 1],
    history: spin::Mutex<sex_idle::History>,
}
impl CoreIdle {
    fn sample_residency(&self, now_ms: u64) {
        if now_ms.saturating_sub(self.last_residency_ms.load(Ordering::Relaxed)) < RESIDENCY_SAMPLE_MS { return; }
        self.last_residency_ms.store(now_ms, Ordering::Relaxed);
        for (s, m) in self.residency.iter().zip([0x3FCu32, 0x3FD, 0x3FE]) { s.store(unsafe { rdmsr(m) }, Ordering::Relaxed); }
    }
}
static CORE_IDLE: [CoreIdle; 64] = [const { CoreIdle {
    profile_epoch: AtomicU32::new(0), phys_core: AtomicU32::new(u32::MAX), last_residency_ms: AtomicU64::new(0),
    residency: [const { AtomicU64::new(0) }; 3], usage: [const { AtomicU64::new(0) }; sex_idle::MAX + 1],
    history: spin::Mutex::new(sex_idle::History::new()),
} }; 64];

fn cpuid(leaf: u32, sub: u32) -> core::arch::x86_64::CpuidResult { unsafe { core::arch::x86_64::__cpuid_count(leaf, sub) } }
fn max_leaf() -> u32 { cpuid(0, 0).eax }
unsafe fn rdmsr(msr: u32) -> u64 { unsafe { x86_64::registers::model_specific::Msr::new(msr).read() } }
unsafe fn wrmsr(msr: u32, v: u64) { unsafe { x86_64::registers::model_specific::Msr::new(msr).write(v) } }

/// Each core's highest performance level (HWP or CPPC capabilities), 0 if unknown.
/// Cores that boost higher (AMD preferred cores, Intel Turbo Boost Max) rank first.
static HIGHEST_PERF: [AtomicU8; 256] = [const { AtomicU8::new(0) }; 256];
pub fn highest_perf(core: u32) -> u8 { HIGHEST_PERF.get(core as usize).map_or(0, |p| p.load(Ordering::Acquire)) }
fn note_highest(core: usize, highest: u64) {
    if let Some(p) = HIGHEST_PERF.get(core) { p.store(highest as u8, Ordering::Release); }
}
fn record_phys_core(core: usize) {
    if core >= 64 { return; }
    let phys = if max_leaf() >= 0xB { let l = cpuid(0xB, 0); if l.ebx != 0 { l.edx >> (l.eax & 0x1F) } else { core as u32 } } else { core as u32 };
    CORE_IDLE[core].phys_core.store(phys, Ordering::Release);
}

/// Hands frequency choice to the CPU: Intel HWP or AMD CPPC, balanced bias. Per core.
pub fn cpu_init_local() -> u64 {
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    record_phys_core(core);
    let mut flags = 0;
    if max_leaf() >= 6 {
        let eax = cpuid(6, 0).eax;
        if eax & (1 << 7) != 0 {
            unsafe {
                wrmsr(0x770, 1); // IA32_PM_ENABLE
                let caps = rdmsr(0x771);
                let (highest, lowest) = (caps & 0xFF, (caps >> 24) & 0xFF);
                note_highest(core, highest);
                let has_epp = eax & (1 << 10) != 0;
                if core == 0 { HWP_CAPS.store(lowest | (highest << 8) | ((has_epp as u64) << 16), Ordering::Release); }
                let epp = if has_epp { current_epp() << 24 } else { 0 };
                wrmsr(0x774, lowest | highest << 8 | epp); // IA32_HWP_REQUEST, desired = auto
                if has_epp { EPP_MSR.store(0x774, Ordering::Relaxed); }
            }
            flags |= w::HWP;
        }
    }
    if flags == 0 && cpuid(0x8000_0000, 0).eax >= 0x8000_0008 && cpuid(0x8000_0008, 0).ebx & (1 << 27) != 0 {
        unsafe {
            wrmsr(0xC001_02B1, 1); // CPPC_ENABLE
            let caps = rdmsr(0xC001_02B0);
            let (highest, lowest) = ((caps >> 24) & 0xFF, caps & 0xFF);
            note_highest(core, highest);
            wrmsr(0xC001_02B3, highest | lowest << 8 | current_epp() << 24);
            EPP_MSR.store(0xC001_02B3, Ordering::Relaxed);
        }
        flags |= w::CPPC;
    }
    if is_intel_tigerlake() {
        let v = unsafe { rdmsr(0xE2) };
        let (limit, locked, demote) = (v & 0xF, (v >> 15) & 1, (v >> 25) & 0xF);
        let after = if locked == 0 && limit < 0x8 {
            unsafe { wrmsr(0xE2, (v & !0xFu64) | 0x8); rdmsr(0xE2) }
        } else { v };
        if core == 0 {
            serial_println!("[acpi.pkg_cst] raw={:#x} limit={} locked={} demote={:#x} after={:#x}", v, limit, locked, demote, after);
        }
    }
    flags
}

// ── Power profile ──────────────────────────────────────────────────────────

/// Energy-performance preference per profile (performance, balanced, saver), as
/// `sex_laptop::profile` and Linux's intel_pstate name them.
const PROFILE_EPP: [u8; 3] = [0x00, 0x80, 0xC0];
static PROFILE: AtomicU8 = AtomicU8::new(w::PROFILE_BALANCED);
/// The MSR holding the preference (HWP_REQUEST or CPPC_REQUEST), 0 if none.
static EPP_MSR: AtomicU32 = AtomicU32::new(0);
static HWP_CAPS: AtomicU64 = AtomicU64::new(0);
static BOOT_PKG_POWER_LIMIT: AtomicU64 = AtomicU64::new(0);
static PL1_CLAMPED: AtomicBool = AtomicBool::new(false);
static PROFILE_EPOCH: AtomicU32 = AtomicU32::new(0);
const PL_MASK: u64 = 0x7FFF | (0x7FFF << 32);

fn current_epp() -> u64 {
    if SLEEPING.load(Ordering::Relaxed) { 0xFF } else { PROFILE_EPP[PROFILE.load(Ordering::Relaxed) as usize % 3] as u64 }
}

/// Packs PL1/PL2 watts into Intel MSR 0x610 (`MSR_PKG_POWER_LIMIT`).
/// When `clamp` is true, never raises a non-zero firmware limit and enables clamping bits (16, 48).
fn pack_pkg_power_limit(base: u64, unit: u64, pl1_w: u64, pl2_w: u64, clamp: bool) -> u64 {
    let (shift, flags) = (unit & 0xF, (1u64 << 15) | ((clamp as u64) << 16));
    let half = |watts: u64, cur: u64| {
        let lim = (watts << shift).min(0x7FFF);
        (if clamp && cur != 0 { cur.min(lim) } else { lim }) | flags
    };
    (base & !PL_MASK) | half(pl1_w, base & 0x7FFF) | (half(pl2_w, (base >> 32) & 0x7FFF) << 32)
}

/// Clamps or restores Intel PL1/PL2 (MSR 0x610) when unlocked, plus HWP min/max/desired.
fn apply_pl1_clamp(saver: bool) {
    if this_core() != 0 || !is_intel_cpu() { return; }
    let Some(unit) = crate::interrupts::rdmsr_safe(0x606) else { return };
    let Some(cur) = crate::interrupts::rdmsr_safe(0x610) else { return };
    let mut boot = BOOT_PKG_POWER_LIMIT.load(Ordering::Acquire);
    if boot == 0 {
        BOOT_PKG_POWER_LIMIT.store(cur, Ordering::Release);
        boot = cur;
    }
    if boot & (1 << 63) != 0 { return; } // locked by firmware
    if saver {
        let next = pack_pkg_power_limit(boot, unit, 15, 25, true);
        if crate::interrupts::wrmsr_safe(0x610, next) { PL1_CLAMPED.store(true, Ordering::Release); }
    } else if PL1_CLAMPED.swap(false, Ordering::AcqRel) {
        let _ = crate::interrupts::wrmsr_safe(0x610, boot);
    }
}

/// Writes the current profile's preference (and HWP min/max/desired + PL1 clamp) on this core.
fn profile_apply_local() {
    let epoch = PROFILE_EPOCH.load(Ordering::Acquire);
    let slot = &CORE_IDLE[(this_core() as usize) % 64].profile_epoch;
    if slot.load(Ordering::Relaxed) == epoch { return; }
    let prof = PROFILE.load(Ordering::Relaxed) as usize % 3;
    let saver = SLEEPING.load(Ordering::Relaxed) || prof == w::PROFILE_SAVER as usize;
    apply_pl1_clamp(saver);
    let msr = EPP_MSR.load(Ordering::Relaxed);
    if msr != 0 {
        unsafe {
            let mut v = (rdmsr(msr) & !(0xFF << 24)) | (current_epp() << 24);
            if msr == 0x774 {
                let caps = HWP_CAPS.load(Ordering::Acquire);
                let (low, high) = (caps & 0xFF, (caps >> 8) & 0xFF);
                if high > low {
                    let max_perf = if saver { low + ((high - low) * 65) / 100 } else { high };
                    v = (v & !0xFFFF) | low | (max_perf << 8); // desired=0 (auto)
                }
            }
            wrmsr(msr, v);
        }
    }
    slot.store(epoch, Ordering::Release);
}
fn bump_profile() {
    PROFILE_EPOCH.fetch_add(1, Ordering::AcqRel);
    profile_apply_local();
}
fn set_profile(p: u8) -> [u64; 5] {
    if p > w::PROFILE_SAVER { return status(w::INVALID); }
    PROFILE.store(p, Ordering::Release);
    bump_profile();
    let msr = EPP_MSR.load(Ordering::Relaxed);
    serial_println!("[acpi.profile] profile={} epp={:#04x} msr={:#x} applied={}", ["performance", "balanced", "saver"][p as usize], PROFILE_EPP[p as usize], msr, (msr != 0) as u8);
    reply(w::OK, (msr != 0) as u64)
}

/// The scheduler's idle: MWAIT into the C-state `sex_idle` picks for the time to the next
/// tick and this core's recent idle lengths, or HLT (C1). Interrupts wake it.
pub fn idle() {
    profile_apply_local();
    let core = (this_core() as usize) % 64;
    let state = &CORE_IDLE[core];
    let n = IDLE_COUNT.load(Ordering::Acquire);
    let mut t = sex_idle::Table::new();
    for p in IDLE_PACKED.iter().take(n) {
        let v = p.load(Ordering::Relaxed);
        t.add(sex_idle::State { hint: v as u32 & 0xFF, latency_us: (v >> 8) as u32, kind: (v >> 40) as u8 });
    }
    let tickless = crate::apic::is_tsc_deadline();
    let (now, tsc0) = if tickless {
        let now = crate::apic::sync_ticks();
        let earliest = crate::scheduler::earliest_self_wait_deadline();
        let local_deferred = if core == 0 {
            crate::program_workers::earliest_deadline()
        } else if core as u32 == crate::smp::guest_core() {
            crate::program_records::earliest_deadline()
        } else {
            u64::MAX
        };
        let sleep_ms = crate::scheduler::self_wait::tickless_sleep_ms(now, earliest, local_deferred, if core == 0 { 50 } else { 100 });
        crate::apic::arm_oneshot_ms(sleep_ms);
        (now, unsafe { core::arch::x86_64::_rdtsc() })
    } else {
        (0, 0)
    };
    let before = crate::apic::until_tick_us();
    let limit = PROFILE_IDLE_LIMIT_US[PROFILE.load(Ordering::Relaxed) as usize % 3];
    let pick = (!t.is_empty()).then(|| sex_idle::choose(&t, &state.history.lock(), before, limit)).flatten();
    let u = &state.usage[pick.map_or(0, |i| i + 1)];
    u.store(u.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
    // Phase 3 hook point: `tsc_deadline::arm_before_idle(...)` plugs in cleanly before entry.
    match pick {
        None => x86_64::instructions::interrupts::enable_and_hlt(),
        Some(i) => {
            let line = &MONITOR_LINES[core].0[0] as *const AtomicU64;
            unsafe {
                core::arch::asm!("monitor", in("rax") line, in("ecx") 0, in("edx") 0, options(nostack));
                core::arch::asm!("sti", "mwait", in("eax") t.states()[i].hint, in("ecx") 1, options(nostack));
            }
        }
    }
    let slept = if tickless {
        crate::tsc_deadline::arm_next_tick();
        crate::apic::tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.saturating_sub(tsc0))
    } else {
        // The timer is periodic: a later reading above the earlier one means the tick came.
        let after = crate::apic::until_tick_us();
        if after > before { before + crate::apic::TICK_US.saturating_sub(after) } else { before - after }
    };
    state.history.lock().record(slept);
    if state.phys_core.load(Ordering::Relaxed) == u32::MAX { record_phys_core(core); }
    if is_intel_tigerlake() {
        state.sample_residency(if tickless { now.saturating_add((slept / 1000) as u64) } else { crate::interrupts::TICKS.load(Ordering::Relaxed) });
    }
}

/// Idle entries per state over all cores since boot: `[hlt, table order...]`, and how many states.
pub fn idle_usage() -> ([u64; sex_idle::MAX + 1], usize) {
    let mut sum = [0u64; sex_idle::MAX + 1];
    for c in CORE_IDLE.iter() { for (s, u) in sum.iter_mut().zip(&c.usage) { *s += u.load(Ordering::Relaxed); } }
    (sum, IDLE_COUNT.load(Ordering::Acquire))
}

static IS_TGL: AtomicU8 = AtomicU8::new(0);
static PREV_RESIDENCY: spin::Mutex<Option<(u64, [u64; 8])>> = spin::Mutex::new(None);
static PREV_CORE_C7: spin::Mutex<Option<[u64; 64]>> = spin::Mutex::new(None);
static LAST_RESIDENCY_TICK: AtomicU64 = AtomicU64::new(0);
static PREV_RAPL: spin::Mutex<Option<(u64, [u64; 4])>> = spin::Mutex::new(None);
static LAST_RAPL_SAMPLE: spin::Mutex<[u64; 5]> = spin::Mutex::new([w::OK, 0, 0, 0, 0]);
fn cpu_vendor(v: &[u8; 12]) -> bool {
    let l0 = cpuid(0, 0);
    [l0.ebx, l0.edx, l0.ecx] == [
        u32::from_le_bytes([v[0], v[1], v[2], v[3]]),
        u32::from_le_bytes([v[4], v[5], v[6], v[7]]),
        u32::from_le_bytes([v[8], v[9], v[10], v[11]]),
    ]
}
fn is_intel_cpu() -> bool { cpu_vendor(b"GenuineIntel") }
fn is_amd_cpu() -> bool { cpu_vendor(b"AuthenticAMD") }

fn rapl_idle_only() -> [u64; 5] {
    let idle_secs = crate::apic::sync_ticks().saturating_sub(LAST_INPUT_TICK.load(Ordering::Relaxed)) / 1000;
    let clamped = if PL1_CLAMPED.load(Ordering::Relaxed) { w::RAPL_PL1_CLAMPED } else { 0 };
    [w::OK, 0, 0, 0, clamped | ((idle_secs.min(0xFFFF_FFFF)) << 16)]
}
/// Reads Intel RAPL (`0x606, 0x611, 0x639, 0x641, 0x619`) or AMD RAPL (`0xC001_0299..029B`).
pub fn rapl_read(log_line: bool) -> [u64; 5] {
    let now = crate::apic::sync_ticks();
    let mut flags = rapl_idle_only()[4];
    let (mut uj, mut mw, mut pkg_raw_esu) = ([0u64; 4], [0u64; 4], 0u64);
    let msrs = if cpuid(1, 0).ecx & (1 << 31) != 0 { None }
        else if is_intel_cpu() { Some((0x606, 0x611, [0x639, 0x641, 0x619], w::RAPL_INTEL)) }
        else if is_amd_cpu() { Some((0xC001_0299, 0xC001_029B, [0xC001_029A, 0, 0], w::RAPL_AMD)) }
        else { None };
    if let Some((m_u, m_pkg, doms, vflag)) = msrs {
        if let (Some(u), Some(pkg)) = (crate::interrupts::rdmsr_safe(m_u), crate::interrupts::rdmsr_safe(m_pkg)) {
            let esu = ((u >> 8) & 0x1F) as u32;
            let to_uj = |raw: u64| ((raw & 0xFFFF_FFFF) * 1_000_000) >> esu;
            uj[0] = to_uj(pkg);
            pkg_raw_esu = (pkg & 0xFFFF_FFFF) | ((esu as u64) << 32);
            flags |= vflag;
            for (i, (msr, bit)) in doms.into_iter().zip([w::RAPL_PP0, w::RAPL_PP1, w::RAPL_DRAM]).enumerate() {
                if let Some(v) = (msr != 0).then(|| crate::interrupts::rdmsr_safe(msr)).flatten() {
                    uj[i + 1] = to_uj(v);
                    flags |= bit;
                }
            }
        }
    }
    let mut prev = PREV_RAPL.lock();
    if flags & (w::RAPL_INTEL | w::RAPL_AMD) != 0 {
        if let Some((pt, p)) = *prev {
            let dt = now.saturating_sub(pt);
            if dt < 50 {
                let last = *LAST_RAPL_SAMPLE.lock();
                return [w::OK, last[1], last[2], pkg_raw_esu, flags];
            }
            mw = core::array::from_fn(|i| uj[i].saturating_sub(p[i]) / dt);
        }
        *prev = Some((now, uj));
        if log_line {
            let vendor = if flags & w::RAPL_INTEL != 0 { "intel" } else { "amd" };
            serial_println!(
                "[acpi.rapl] vendor={} pkg_mw={} pp0_mw={} pp1_mw={} dram_mw={} pl1_clamped={}",
                vendor, mw[0], mw[1], mw[2], mw[3], (flags & w::RAPL_PL1_CLAMPED != 0) as u8
            );
        }
    }
    let pack = |a: u64, b: u64| (a & 0xFFFF_FFFF) | ((b & 0xFFFF_FFFF) << 32);
    let out = [w::OK, pack(mw[0], mw[1]), pack(mw[2], mw[3]), pkg_raw_esu, flags];
    *LAST_RAPL_SAMPLE.lock() = out;
    out
}

fn is_intel_tigerlake() -> bool {
    match IS_TGL.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    let intel = is_intel_cpu();
    let sig = cpuid(1, 0).eax;
    let fam = (sig >> 8) & 0xF;
    let model = if fam == 6 || fam == 0xF { (((sig >> 16) & 0xF) << 4) | ((sig >> 4) & 0xF) } else { (sig >> 4) & 0xF };
    let ok = intel && fam == 6 && matches!(model, 0x8C | 0x8D);
    IS_TGL.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}
/// Logs per-core (0x3FC/0x3FD/0x3FE) and package (PC2..PC10) residency MSRs plus deltas.
fn log_idle_residency() {
    let n = IDLE_COUNT.load(Ordering::Acquire);
    let now = crate::apic::sync_ticks();
    let prev = LAST_RESIDENCY_TICK.load(Ordering::Relaxed);
    if now.saturating_sub(prev) < RESIDENCY_SAMPLE_MS || LAST_RESIDENCY_TICK.compare_exchange(prev, now, Ordering::AcqRel, Ordering::Relaxed).is_err() { return; }
    let _ = rapl_read(true);
    let (usage, _) = idle_usage();
    if is_intel_tigerlake() {
        let online = crate::smp::ONLINE.load(Ordering::Acquire).min(64) as usize;
        let (mut phys_ids, mut phys_val, mut n_phys, mut cur_c7) = ([u32::MAX; 64], [[0u64; 3]; 64], 0usize, [0u64; 64]);
        for c in 0..online {
            let r = CORE_IDLE[c].residency.each_ref().map(|a| a.load(Ordering::Relaxed));
            cur_c7[c] = r[2];
            if (r[0] | r[1] | r[2]) == 0 { continue; }
            let p = match CORE_IDLE[c].phys_core.load(Ordering::Acquire) { u32::MAX => c as u32, v => v };
            if let Some(i) = phys_ids[..n_phys].iter().position(|&id| id == p) {
                for k in 0..3 { phys_val[i][k] = phys_val[i][k].max(r[k]); }
            } else {
                phys_ids[n_phys] = p; phys_val[n_phys] = r; n_phys += 1;
            }
        }
        let [c3, c6, c7] = phys_val[..n_phys].iter().fold([0u64; 3], |a, v| [0, 1, 2].map(|k| a[k].saturating_add(v[k])));
        let [p2, p3, p6, p8, p10] = [0x60D, 0x3F8, 0x3F9, 0x630, 0x632].map(|m| unsafe { rdmsr(m) });
        let cur = [c3, c6, c7, p2, p3, p6, p8, p10];
        serial_println!("[acpi.idle.residency] cores={} core_c3={} core_c6={} core_c7={} pkg_c2={} pkg_c3={} pkg_c6={} pkg_c8={} pkg_c10={} states={} entries={:?}",
            n_phys, c3, c6, c7, p2, p3, p6, p8, p10, n, &usage[..=n]);
        if let Some((pt, pv)) = PREV_RESIDENCY.lock().replace((now, cur)) {
            let d = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| cur[i].saturating_sub(pv[i]));
            serial_println!("[acpi.idle.residency.delta] dt_ms={} d_core_c3={} d_core_c6={} d_core_c7={} d_pkg_c2={} d_pkg_c3={} d_pkg_c6={} d_pkg_c8={} d_pkg_c10={}",
                now.saturating_sub(pt), d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]);
        }
        // Why the CPU is not faster: heat (bit 0), PROCHOT (2) and power limit (10) in the
        // package's IA32_PACKAGE_THERM_STATUS, this core's in IA32_THERM_STATUS (12 = current);
        // the bit above each is its sticky log. PL1 and PL2 in W, energy in units of 2^-unit J.
        let [core, pkg, unit, limit, joule] = [0x19C, 0x1B1, 0x606, 0x610, 0x611].map(|m| unsafe { rdmsr(m) });
        let watts = |v: u64| (v & 0x7FFF) >> (unit & 0xF);
        serial_println!("[acpi.cpu.limits] ms={} core_status={:#x} pkg_status={:#x} pl1_w={} pl1_on={} pl2_w={} pl2_on={} energy={} energy_unit={}",
            now, core, pkg, watts(limit), limit >> 15 & 1, watts(limit >> 32), limit >> 47 & 1, joule as u32, unit >> 8 & 0x1F);
        if let Some(pc7) = PREV_CORE_C7.lock().replace(cur_c7) {
            let d = |c: usize| cur_c7[c].saturating_sub(pc7[c]);
            serial_println!("[acpi.idle.residency.c7_0] c0={} c1={} c2={} c3={} c4={} c5={} c6={} c7={}",
                d(0), d(1), d(2), d(3), d(4), d(5), d(6), d(7));
            if online > 8 {
                serial_println!("[acpi.idle.residency.c7_1] c8={} c9={} c10={} c11={} c12={} c13={} c14={} c15={}",
                    d(8), d(9), d(10), d(11), d(12), d(13), d(14), d(15));
            }
        }
    } else if n > 0 {
        serial_println!("[acpi.idle.residency] states={} entries={:?}", n, &usage[..=n]);
    }
}

// ── Bring-up ──────────────────────────────────────────────────────────────

pub fn init(rsdp: u64, hhdm: u64) {
    HHDM.store(hhdm, Ordering::Release);
    log_last_end();
    end_mark(end::KERNEL);
    let tables = match unsafe { AcpiTables::from_rsdp(Hw, rsdp as usize) } {
        Ok(t) => t,
        Err(e) => { serial_println!("[acpi.power] tables=0 error={:?}", e); return; }
    };
    let Some(fadt) = tables.find_table::<Fadt>() else { serial_println!("[acpi.power] fadt=0"); return };
    let fadt_span = (fadt.physical_start as u64, fadt.region_length as u32);
    let flags = { fadt.flags };
    let nz = |g: Option<GenericAddress>| g.filter(|g| g.address != 0);
    let reset = (flags.supports_system_reset_via_fadt() || fadt.header.revision >= 2)
        .then(|| nz(fadt.reset_register().ok()).map(|g| (g, fadt.reset_value)))
        .flatten();
    let gpe = [(fadt.gpe0_block().ok().flatten(), fadt.gpe0_block_length), (fadt.gpe1_block().ok().flatten(), fadt.gpe1_block_length)];
    let fixed = Fixed {
        pm1a_evt: nz(fadt.pm1a_event_block().ok()),
        pm1b_evt: nz(fadt.pm1b_event_block().ok().flatten()),
        pm1_half: (fadt.pm1_event_length / 2).max(1),
        pm1a_cnt: nz(fadt.pm1a_control_block().ok()),
        pm1b_cnt: nz(fadt.pm1b_control_block().ok().flatten()),
        sleep_cnt: nz(fadt.sleep_control_register().ok().flatten()),
        reset,
        sci: fadt.sci_interrupt,
        hw_reduced: flags.system_is_hw_reduced_acpi(),
        power_button_fixed: !flags.power_button_is_control_method(),
    };
    let (smi, enable) = (fadt.smi_cmd_port, fadt.acpi_enable);
    let boot_arch = { fadt.iapc_boot_arch };
    crate::pci_power::ASPM_FORBIDDEN.store(boot_arch.dont_enable_pcie_aspm(), Ordering::Release);

    // \_S5 and \_S3 from the DSDT bytes: shut down and S3 work even if AML cannot run.
    if let Ok(dsdt) = tables.dsdt() {
        let header = core::mem::size_of::<acpi::sdt::SdtHeader>();
        if dsdt.length as usize > header {
            let bytes = unsafe { core::slice::from_raw_parts(phys::<u8>(dsdt.phys_address + header), dsdt.length as usize - header) };
            if let Some((a, b)) = w::s5_from_dsdt(bytes) { S5.store(a as u32 | (b as u32) << 8, Ordering::Release); }
            if let Some((a, b)) = w::s3_from_dsdt(bytes) { S3_TYP.store(a as u32 | (b as u32) << 8, Ordering::Release); }
        }
    }
    if let Ok(facs) = fadt.facs_address() { FACS_PHYS.store(facs as u64, Ordering::Release); }
    drop(fadt);

    let read_sci_en = || fixed.pm1a_cnt.as_ref().and_then(gas_read).map_or(0, |v| v & PM1_SCI_EN);
    // ACPI mode: firmware hands the fixed events to us and raises the SCI for them.
    if !fixed.hw_reduced {
        if read_sci_en() == 0 && smi != 0 && enable != 0 {
            unsafe { Port::<u8>::new(smi as u16).write(enable) };
            for _ in 0..3000 {
                if read_sci_en() != 0 { break; }
                stall_us(100);
            }
        }
        // No general purpose events until there is code for them: an armed GPE with
        // no handler would hold the level-triggered SCI asserted.
        for (block, len) in gpe {
            let (Some(g), half) = (block, len / 2) else { continue };
            if g.address_space != AddressSpace::SystemIo { continue; }
            for i in 0..half as u64 {
                gas_write(&gas_part(&g, half as u64 + i, 1), 0);
                gas_write(&gas_part(&g, i, 1), 0xFF);
            }
        }
        pm1_status_clear(&fixed, 0xFFFF);
        if fixed.power_button_fixed { pm1_enable(&fixed, PM1_PWRBTN); }
        // The SCI is level triggered, active low, unless the MADT says otherwise.
        if (fixed.sci as usize) < 256 {
            let mut iso = crate::apic::ISO_OVERRIDES.lock();
            if iso[fixed.sci as usize].is_none() {
                iso[fixed.sci as usize] = Some(crate::apic::IsoOverride { isa_source: fixed.sci as u8, gsi: fixed.sci as u32, active_low: true, level_triggered: true });
            }
        }
        unsafe { crate::apic::map_irq(fixed.sci as u8, SCI_VECTOR, 0, x86_64::VirtAddr::new(hhdm)); }
    }
    let sci_en = read_sci_en();
    let (rk, ra) = gas_label(fixed.reset.as_ref().map(|r| &r.0));
    let (ck, ca) = gas_label(fixed.pm1a_cnt.as_ref());
    FIXED.call_once(|| fixed);

    // The AML tables, for the ACPI service: FADT, DSDT, then the SSDTs.
    let mut list = Vec::new();
    let entry = |addr, len, sig: &[u8; 4]| (addr, len, u32::from_le_bytes(*sig));
    list.push(entry(fadt_span.0, fadt_span.1, b"FACP"));
    if let Ok(dsdt) = tables.dsdt() { list.push(entry(dsdt.phys_address as u64, dsdt.length, b"DSDT")); }
    for ssdt in tables.ssdts().take(64) { list.push(entry(ssdt.phys_address as u64, ssdt.length, b"SSDT")); }
    let table_count = list.len();
    // The SMBIOS structure table goes last, signed "SMBI" (the service skips what it does
    // not know). Read only: it is served through the same byte window as the AML.
    if let Some(n) = smbios_copy() { list.push(entry(0, n, b"SMBI")); }
    TABLES.call_once(|| list);
    let cpu_flags = cpu_init_local();
    let s5 = S5.load(Ordering::Acquire);
    let f = FIXED.get().unwrap();
    let mut info = INFO.lock();
    info.flags |= cpu_flags | w::CAN_RESTART;
    if s5 != u32::MAX && (f.pm1a_cnt.is_some() || f.sleep_cnt.is_some()) { info.flags |= w::CAN_OFF; }
    if f.power_button_fixed && !f.hw_reduced { info.flags |= w::POWER_BUTTON; }
    if f.hw_reduced { info.flags |= w::HW_REDUCED; }
    serial_println!("[acpi.power] s5={} slp_typ_a={} slp_typ_b={} pm1_cnt={}:{:#x} reset={}:{:#x} sci={} sci_en={} power_button={} hw_reduced={} aml_tables={} aml_in_kernel=0 hwp={} cppc={}",
        (info.flags & w::CAN_OFF != 0) as u8, s5 & 0xFF, (s5 >> 8) & 0xFF, ck, ca, rk, ra, f.sci, sci_en,
        (info.flags & w::POWER_BUTTON != 0) as u8, f.hw_reduced as u8, table_count,
        (cpu_flags & w::HWP != 0) as u8, (cpu_flags & w::CPPC != 0) as u8);
}

// ── Shutting down and restarting ───────────────────────────────────────────

/// 0 idle, 3 setting up a request, 1 waiting for Files, 2 going down.
static STATE: AtomicU8 = AtomicU8::new(0);
static KIND: AtomicU64 = AtomicU64::new(0);
static DEADLINE: AtomicU64 = AtomicU64::new(0);
static FLUSHED: AtomicU8 = AtomicU8::new(0);
/// The domain told before power changes (Files), set by BOOT with its grant.
static FLUSHER: AtomicU32 = AtomicU32::new(0);

pub fn set_flusher(pd: u32) { FLUSHER.store(pd, Ordering::Release); end_mark(end::FILES); }

/// Starts a shut down or restart. Files is told first; `poll` finishes it.
pub fn begin(kind: u64, why: &str) -> bool {
    // Claim first, publish "waiting" only once kind and deadline are set: another
    // core's `poll` must never see a zero deadline or a stale kind.
    if STATE.compare_exchange(0, 3, Ordering::AcqRel, Ordering::Acquire).is_err() { return false; }
    KIND.store(kind, Ordering::Release);
    let now = crate::interrupts::TICKS.load(Ordering::Relaxed);
    DEADLINE.store(now + w::FLUSH_TICKS, Ordering::Release);
    STATE.store(1, Ordering::Release);
    let what = if kind == w::RESTART { "restart" } else { "off" };
    let files = FLUSHER.load(Ordering::Acquire);
    let tell = |id: u32| id != 0 && crate::ipc::DOMAIN_REGISTRY.get(id).is_some_and(|pd| crate::ipc::notify(pd, w::OP_PREPARE, [kind, 0, 0]));
    let told = tell(files);
    let firmware = FIRMWARE_PD.load(Ordering::Acquire);
    let pts = tell(firmware);
    FW_WAIT.store(if pts { now + w::FIRMWARE_TICKS } else { 0 }, Ordering::Release);
    serial_println!("[acpi.power.begin] kind={} by={} files={} told={} firmware_told={}", what, why, files, told as u8, pts as u8);
    end_mark(end::BEGIN);
    if !told { FLUSHED.store(2, Ordering::Release); }
    true
}

/// Timer and syscall paths: finish once Files has answered or its time is up.
/// `TRIAL_WATCH`: the tick at which an updated system that never said healthy is restarted.
static TRIAL_DEADLINE: AtomicU64 = AtomicU64::new(0);
/// The tick until which the power change waits for the ACPI service's `READY`; 0: not waiting.
static FW_WAIT: AtomicU64 = AtomicU64::new(0);
pub fn poll() {
    let trial = TRIAL_DEADLINE.load(Ordering::Acquire);
    if trial != 0 && crate::interrupts::TICKS.load(Ordering::Relaxed) >= trial && TRIAL_DEADLINE.swap(0, Ordering::AcqRel) != 0 {
        serial_println!("[acpi.trial_watch] expired=1 restart={}", begin(w::RESTART, "trial_watch") as u8);
    }
    if STATE.load(Ordering::Acquire) != 1 { return; }
    let now = crate::interrupts::TICKS.load(Ordering::Relaxed);
    let late = now >= DEADLINE.load(Ordering::Acquire);
    if FLUSHED.load(Ordering::Acquire) == 0 && !late { return; }
    let fw = FW_WAIT.load(Ordering::Acquire);
    if fw != 0 && now < fw { return; }
    if STATE.compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire).is_err() { return; }
    let flushed = FLUSHED.load(Ordering::Acquire);
    serial_println!("[acpi.power.flush] files={} late={} firmware={}", match flushed { 1 => "flushed", 2 => "absent", 3 => "failed", _ => "no_answer" }, late as u8, if fw == 0 { "ready" } else { "late" });
    end_mark(end::FLUSHED);
    if KIND.load(Ordering::Acquire) == w::RESTART { restart() } else { power_off() }
}

/// The power button, RTC, PCIe PME, and armed lid/EC GPE (SCI). Runs in the interrupt handler, before EOI.
pub fn sci() {
    let Some(f) = FIXED.get() else { return };
    let status = pm1_status_read(f);
    if status & PM1_PWRBTN != 0 {
        pm1_status_clear(f, PM1_PWRBTN);
        // Under CTL_SLEEP nobody waits in `sleep_commit`: the press wakes the desktop below.
        if WAKE_MASK.load(Ordering::Acquire) != 0 { return note_wake(w::WAKE_PWRBTN as u8); }
        // The desktop shows its power dialog; a press it never took shuts down anyway.
        let to_desktop = BUTTON_CLAIMED.load(Ordering::Acquire) && !BUTTON_PRESSED.swap(true, Ordering::AcqRel);
        serial_println!("[acpi.power_button] pressed=1 to_desktop={}", to_desktop as u8);
        if to_desktop { wake_desktop(); } else { begin(w::OFF, "power_button"); }
    }
    if status & PM1_RTC != 0 {
        pm1_status_clear(f, PM1_RTC);
        note_wake(w::WAKE_RTC as u8);
    }
    if status & PM1_PCIEXP_WAKE != 0 {
        pm1_status_clear(f, PM1_PCIEXP_WAKE);
        note_wake(w::WAKE_PME as u8);
    }
    if status & PM1_WAK != 0 {
        pm1_status_clear(f, PM1_WAK);
        note_wake(w::WAKE_LID as u8);
    }
    if SLEEPING.load(Ordering::Acquire) { note_wake(w::WAKE_LID as u8); }
}

fn stop_everything() {
    x86_64::instructions::interrupts::disable();
}

fn write_sleep_state(f: &Fixed, typ: u32, wait_us: u64) {
    let (a, b) = ((typ & 7) as u64, ((typ >> 8) & 7) as u64);
    pm1_status_clear(f, PM1_WAK);
    if let Some(g) = &f.sleep_cnt {
        gas_write(g, (a << 2) | (1 << 5));
    } else {
        for en in [0, PM1_SLP_EN] {
            for (g, t) in [(f.pm1a_cnt, a), (f.pm1b_cnt, b)] {
                let Some(g) = g else { continue };
                let v = gas_read(&g).unwrap_or(0) & !(7 << 10 | PM1_SLP_EN);
                gas_write(&g, v | t << 10 | en);
            }
        }
    }
    stall_us(wait_us);
}

fn cf9_reset(val: u8) {
    unsafe {
        Port::<u8>::new(0xCF9).write(0x02);
        stall_us(10);
        Port::<u8>::new(0xCF9).write(val);
    }
    stall_us(50_000);
}

pub fn power_off() -> ! {
    let f = FIXED.get();
    let s5 = S5.load(Ordering::Acquire);
    // \_PTS ran in the ACPI service when it was told OP_PREPARE.
    serial_println!("[acpi.power.off] s5={:#x} entering=1", s5);
    stop_everything();
    end_mark(end::OFF);
    if let Some(f) = f.filter(|_| s5 != u32::MAX) { write_sleep_state(f, s5, 200_000); }
    serial_println!("[acpi.power.off] failed=1 halted=1 reason={}", if s5 == u32::MAX { "no_s5" } else { "still_running" });
    loop { x86_64::instructions::hlt(); }
}

/// `CUT`: a cold reset at once, nothing flushed or stopped (the x17 power-cut loop).
pub fn cut(by: u32) -> ! {
    serial_println!("[acpi.power.cut] by={} method=port_cf9_full", by);
    end_mark(end::CUT);
    cf9_reset(0x0E);
    restart()
}

const FULL_RESET_FIRST: bool = true;
pub fn restart() -> ! {
    serial_println!("[acpi.power.restart] entering=1");
    stop_everything();
    end_mark(end::RESTART);
    // x17 experiment (12-26): its FADT reset register is 0xB2, the SMI port, so the
    // firmware's SMM does the reset and twice left the machine in Dell SupportAssist.
    // A full reset (power-cycles the platform, as `cut` does) goes first; the warm
    // methods stay as fallbacks.
    if FULL_RESET_FIRST {
        serial_println!("[acpi.power.restart] method=port_cf9_full");
        end_mark(end::FULL);
        cf9_reset(0x0E);
    }
    if let Some((g, value)) = FIXED.get().and_then(|f| f.reset) {
        serial_println!("[acpi.power.restart] method=fadt_reset_register");
        end_mark(end::FADT);
        gas_write(&g, value as u64);
        stall_us(50_000);
    }
    serial_println!("[acpi.power.restart] method=port_cf9");
    end_mark(end::CF9);
    cf9_reset(0x06);
    unsafe {
        serial_println!("[acpi.power.restart] method=keyboard_controller");
        end_mark(end::KBC);
        for _ in 0..10_000 { if Port::<u8>::new(0x64).read() & 2 == 0 { break; } stall_us(10); }
        Port::<u8>::new(0x64).write(0xFE);
        stall_us(50_000);
        serial_println!("[acpi.power.restart] method=triple_fault");
        end_mark(end::TRIPLE);
        let empty = x86_64::structures::DescriptorTablePointer { limit: 0, base: x86_64::VirtAddr::new(0) };
        x86_64::instructions::tables::lidt(&empty);
        core::arch::asm!("int3");
    }
    loop { x86_64::instructions::hlt(); }
}

// ── Sensors ────────────────────────────────────────────────────────────────

fn read_sensors(take_button: bool) -> [u64; 5] {
    cap_hold();
    let mut r = match *SENSOR_WORDS.lock() {
        Some(words) => [w::OK, words[0], words[1], words[2], 0],
        None => w::Sensors::default().encode(),
    };
    let s3_ready = (S3_TYP.load(Ordering::Acquire) != u32::MAX && FACS_PHYS.load(Ordering::Acquire) != 0 && S3_WAKE_PHYS.load(Ordering::Acquire) != 0) as u64;
    let inh = (SLEEP_INHIBITORS.load(Ordering::Acquire) as u64) & 3;
    r[2] = (r[2] & !(7 << 20 | 3 << 24 | 1 << 34 | (0xFF << 35) | 1 << 43 | (3 << 44)))
        | ((PROFILE.load(Ordering::Relaxed) as u64 + 1) << 20)
        | ((SLEEPING.load(Ordering::Relaxed) as u64) << 25)
        | ((DOCKED_DISPLAY.load(Ordering::Acquire) as u64) << 34)
        | ((WAKE_COUNT.load(Ordering::Acquire) as u64) << 35)
        | (s3_ready << 43)
        | (inh << 44);
    let pressed = if take_button { BUTTON_PRESSED.swap(false, Ordering::AcqRel) } else { BUTTON_PRESSED.load(Ordering::Acquire) };
    if pressed { r[2] |= 1 << 24; }
    r
}

// ── Control: requests from the desktop ─────────────────────────────────────

/// The desktop holds the power button (`CTL_CLAIM_BUTTON`).
static BUTTON_CLAIMED: AtomicBool = AtomicBool::new(false);
static BUTTON_PRESSED: AtomicBool = AtomicBool::new(false);
/// Suspend to idle (`CTL_SLEEP`): the desktop is dark and waits for the lid or the button.
static SLEEPING: AtomicBool = AtomicBool::new(false);
/// Whether the desktop sleeps: the scheduler then holds programs back (`scheduler::thaw`).
pub fn sleeping() -> bool { SLEEPING.load(Ordering::Relaxed) }
static SLEEP_INHIBITORS: AtomicU8 = AtomicU8::new(0);
/// Brightness requests waiting for the ACPI service (it runs the firmware's `_BCM`).
static CONTROL_QUEUE: spin::Mutex<([u64; 8], usize)> = spin::Mutex::new(([0; 8], 0));

/// The desktop that holds the button; it is woken with `OP_EVENT`.
static DESKTOP_PD: AtomicU32 = AtomicU32::new(0);
/// Lid bits of the last sensor report, to tell the desktop when they change.
static LAST_LID: AtomicU8 = AtomicU8::new(0);
static LAST_MIC_MUTE: AtomicU8 = AtomicU8::new(0);
fn wake_desktop() {
    let pd = DESKTOP_PD.load(Ordering::Acquire);
    if pd == 0 { return; }
    if let Some(d) = crate::ipc::DOMAIN_REGISTRY.get(pd) { crate::ipc::notify(d, w::OP_EVENT, [0; 3]); }
}
fn abort_sleep(veto_pd: u32) -> [u64; 5] {
    SLEEPING.store(false, Ordering::Release);
    bump_profile();
    reply(w::BUSY, veto_pd as u64)
}
fn control(caller: u32, word: u64) -> [u64; 5] {
    let value = (word >> 8) as u8;
    match word & 0xFF {
        w::CTL_PROFILE => {
            let r = set_profile(value);
            // Vendor thermal profiles (Alienware fans) follow in the ACPI service.
            if r[0] == w::OK { let _ = queue_control(word); }
            r
        }
        w::CTL_CLAIM_BUTTON => { DESKTOP_PD.store(caller, Ordering::Release); BUTTON_CLAIMED.store(true, Ordering::Release); status(w::OK) }
        w::CTL_SLEEP if value > 1 => status(w::INVALID),
        w::CTL_SLEEP => {
            if SLEEPING.swap(value == 1, Ordering::AcqRel) == (value == 1) { return status(w::OK); }
            bump_profile();
            if value == 1 {
                if let Err(veto_pd) = crate::pci_power::tell_drivers(true, w::DEFAULT_SLEEP_TIERS) { return abort_sleep(veto_pd); }
            }
            let queued = queue_control(word)[0] == w::OK;
            serial_println!("[acpi.sleep] enter={} firmware_told={}", value, queued as u8);
            let (usage, n) = idle_usage();
            serial_println!("[acpi.idle.usage] states={} entries={:?}", n, &usage[..=n]);
            // Programs wait while the desktop sleeps (`scheduler::freeze`).
            if value == 1 { crate::scheduler::freeze(); }
            if value == 1 && !queued { return sleep_commit(w::SLEEP_TARGET_S0IX, w::WAKE_ALL, w::DEFAULT_SLEEP_TIERS); }
            if value == 0 {
                let _ = crate::pci_power::tell_drivers(false, w::DEFAULT_SLEEP_TIERS);
                serial_println!("[sched.sleep.thaw] programs={}", crate::scheduler::thaw());
            }
            status(w::OK)
        }
        w::CTL_DOCKED_DISPLAY if value > 1 => status(w::INVALID),
        w::CTL_DOCKED_DISPLAY => {
            if DOCKED_DISPLAY.swap(value != 0, Ordering::AcqRel) != (value != 0) {
                let _ = queue_control(word);
                wake_desktop();
            }
            status(w::OK)
        }
        w::CTL_SLEEP_SOAK => {
            let secs = (value & 0x7F).clamp(1, 30);
            let want_s3 = (value & 0x80) != 0;
            if want_s3 && !s3_ready() { return status(w::UNAVAILABLE); }
            let tgt = if want_s3 { w::SLEEP_TARGET_S3 } else { w::SLEEP_TARGET_S0IX };
            let prev_wakes = WAKE_COUNT.load(Ordering::Acquire) as u64;
            if queue_control(word)[0] == w::OK {
                [w::OK, prev_wakes, 0, 0, 0]
            } else {
                let r = sleep_commit(w::pack_sleep_commit_arg(tgt, None, secs), w::WAKE_ALL, w::DEFAULT_SLEEP_TIERS);
                if r[0] == w::OK { [w::OK, prev_wakes, r[1], r[2], 0] } else { r }
            }
        }
        w::CTL_SLEEP_POLICY => queue_control(word),
        w::CTL_SLEEP_INHIBIT if value > 3 => status(w::INVALID),
        w::CTL_SLEEP_INHIBIT => {
            if SLEEP_INHIBITORS.load(Ordering::Acquire) != value {
                if FIRMWARE_PD.load(Ordering::Acquire) != 0 && queue_control(word)[0] == w::BUSY {
                    return [w::BUSY, 0, 0, 0, 0];
                }
                SLEEP_INHIBITORS.store(value, Ordering::Release);
            }
            status(w::OK)
        }
        w::CTL_CHARGE if !w::charge_value_ok(value) => status(w::INVALID),
        w::CTL_THERMAL_PROFILE if value > w::THERMAL_GMODE => status(w::INVALID),
        w::CTL_FANS if value > w::FANS_COOL70 => status(w::INVALID),
        w::CTL_CPU_CAP => cpu_cap(value),
        w::CTL_BRIGHTNESS_STEP | w::CTL_BRIGHTNESS_SET | w::CTL_CHARGE | w::CTL_THERMAL_PROFILE..=w::CTL_FANS => queue_control(word),
        _ => status(w::INVALID),
    }
}
/// `CTL_CPU_CAP`: the package's long and short power limits (MSR 0x610 PL1, PL2) set to
/// `watts`, or the firmware's own values again for 0. Intel only; refused when the firmware
/// locked the register. Lowering is all it can do: the firmware's MMIO limit still applies.
static CAP_FIRMWARE: AtomicU64 = AtomicU64::new(0);
/// The value we wrote (0 = no cap) and how often the firmware wrote over it.
static CAP_WANT: AtomicU64 = AtomicU64::new(0);
static CAP_REWRITES: AtomicU64 = AtomicU64::new(0);
/// The x17's firmware puts 165 W back within seconds (v649, likely during its own SMM work):
/// on every sensor read (Display asks every 2 s) a cap that was undone is written again.
fn cap_hold() {
    let want = CAP_WANT.load(Ordering::Acquire);
    if want == 0 { return; }
    let now = unsafe { rdmsr(0x610) };
    if now & PL_MASK == want & PL_MASK { return; }
    unsafe { wrmsr(0x610, want) };
    let n = CAP_REWRITES.fetch_add(1, Ordering::AcqRel);
    if n < 4 || n % 64 == 0 { serial_println!("[acpi.cpu.cap.restore] count={} found={:#x} wrote={:#x}", n + 1, now, want); }
}
fn cpu_cap(watts: u8) -> [u64; 5] {
    if !is_intel_cpu() { return status(w::INVALID); }
    let now = unsafe { rdmsr(0x610) };
    if now >> 63 != 0 { return reply(w::DENIED, now); }
    let _ = CAP_FIRMWARE.compare_exchange(0, now, Ordering::AcqRel, Ordering::Acquire);
    let fw = CAP_FIRMWARE.load(Ordering::Acquire);
    let unit = unsafe { rdmsr(0x606) } & 0xF; // 1/2^unit W
    let v = if watts == 0 { fw } else { pack_pkg_power_limit(fw, unit, watts as u64, watts as u64, false) };
    unsafe { wrmsr(0x610, v) };
    CAP_WANT.store(if watts == 0 { 0 } else { v }, Ordering::Release);
    let after = unsafe { rdmsr(0x610) };
    serial_println!("[acpi.cpu.cap] watts={} before={:#x} after={:#x} firmware={:#x} unit={}", watts, now, after, fw, unit);
    reply(w::OK, after)
}
/// Hands a desktop request to the ACPI service (it drains them with `FW_CONTROL`).
fn queue_control(word: u64) -> [u64; 5] {
    if FIRMWARE_PD.load(Ordering::Acquire) == 0 { return status(w::UNAVAILABLE); }
    let mut q = CONTROL_QUEUE.lock();
    if q.1 >= q.0.len() { return status(w::BUSY); }
    let n = q.1;
    q.0[n] = word & 0xFFFF;
    q.1 += 1;
    status(w::OK)
}
fn fw_control() -> [u64; 5] {
    let mut q = CONTROL_QUEUE.lock();
    if q.1 == 0 { return status(w::UNAVAILABLE); }
    let word = q.0[0];
    q.0.copy_within(1.., 0);
    q.1 -= 1;
    reply(w::OK, word)
}
/// What the ACPI service reported that the kernel acts on: a critical battery or thermal
/// zone shuts the machine down cleanly (Files flushes first).
fn sensors_reported(words: [u64; 3]) {
    let s = w::Sensors::decode([w::OK, words[0], words[1], words[2], 0]).unwrap_or_default();
    let (lid, mm) = (((words[1] >> 2) & 3) as u8, (words[1] >> 26) as u8);
    if LAST_LID.swap(lid, Ordering::AcqRel) != lid || LAST_MIC_MUTE.swap(mm, Ordering::AcqRel) != mm { wake_desktop(); }
    let why = if s.thermal_critical { "thermal_critical" } else if s.battery_critical { "battery_critical" } else { return };
    if STATE.load(Ordering::Acquire) != 0 { return; }
    serial_println!("[acpi.power.critical] reason={} percent={} temperature_dk={} trip_dk={}", why,
        s.battery_percent.map_or(-1, |p| p as i32), s.hottest_decikelvin.map_or(0, |t| t), s.critical_decikelvin.map_or(0, |t| t as u32));
    begin(w::OFF, why);
}

// ── The Power capability (syscall 84) ──────────────────────────────────────

pub fn invoke(pd: &crate::capability::ProtectionDomain, slot: u64, op: u64, arg: u64, arg2: u64, arg3: u64) -> [u64; 5] {
    let denied = status(w::DENIED);
    let Some(slot) = crate::capability_slot::decode_capability_slot(slot) else { return denied };
    let Some(crate::capability::CapabilityData::Power(grant)) = pd.find_capability(slot).map(|c| c.data) else { return denied };
    if grant.holder_pd != pd.id { return denied; }
    let has = |right: u8| grant.rights & right != 0;
    match op {
        w::INFO => { log_idle_residency(); INFO.lock().encode() }
        w::RESTART if has(w::RESTART_ONLY) && !has(w::REQUEST) => status(if begin(op, "spindle") { w::OK } else { w::BUSY }),
        w::CUT if (has(w::RESTART_ONLY) || has(w::REQUEST)) && arg == w::CUT_CONFIRM => cut(pd.id),
        w::OFF | w::RESTART if has(w::REQUEST) => {
            if op == w::OFF && INFO.lock().flags & w::CAN_OFF == 0 { return status(w::UNAVAILABLE); }
            status(if begin(op, "shell") { w::OK } else { w::BUSY })
        }
        w::TRIAL_WATCH if has(w::FLUSH) => {
            let deadline = if arg == 0 { 0 } else { crate::interrupts::TICKS.load(Ordering::Relaxed) + arg.min(3600) * 1000 };
            TRIAL_DEADLINE.store(deadline, Ordering::Release);
            status(w::OK)
        }
        w::READY if has(w::FIRMWARE) && pd.id == FIRMWARE_PD.load(Ordering::Acquire) => {
            if STATE.load(Ordering::Acquire) != 1 { return status(w::INVALID); }
            FW_WAIT.store(0, Ordering::Release);
            poll();
            status(w::OK)
        }
        w::READY if has(w::FLUSH) => {
            if pd.id != FLUSHER.load(Ordering::Acquire) || STATE.load(Ordering::Acquire) != 1 { return status(w::INVALID); }
            FLUSHED.store(if arg != 0 { 1 } else { 3 }, Ordering::Release);
            poll();
            status(w::OK)
        }
        w::SENSORS if has(w::SENSE) || has(w::REQUEST) => read_sensors(has(w::REQUEST)),
        w::RAPL => match w::rapl_access(grant.rights) { w::RaplAccess::Full => rapl_read(false), w::RaplAccess::IdleOnly => rapl_idle_only(), w::RaplAccess::Denied => denied },
        w::CONTROL => {
            let allowed = match arg & 0xFF {
                w::CTL_SLEEP => w::can_sleep_control(grant.rights),
                w::CTL_SLEEP_POLICY => w::can_sleep_policy(grant.rights),
                w::CTL_SLEEP_INHIBIT => w::can_inhibit_sleep(grant.rights),
                w::CTL_SLEEP_SOAK => w::can_soak_sleep(grant.rights),
                w::CTL_DOCKED_DISPLAY => w::can_report_docked_display(pd.id, grant.rights),
                w::CTL_PROFILE | w::CTL_THERMAL_PROFILE..=w::CTL_CPU_CAP => has(w::REQUEST) || has(w::PROFILE),
                _ => has(w::REQUEST),
            };
            if allowed { control(pd.id, arg) } else { denied }
        }
        w::FW_SLEEP_COMMIT if has(w::FIRMWARE) => sleep_commit(arg, arg2, arg3),
        w::FW_S3_TYP if has(w::FIRMWARE) => {
            if arg != u64::MAX { S3_TYP.store(pack_slp_typ(arg), Ordering::Release); }
            reply(w::OK, s3_ready() as u64)
        }
        w::FW_CONTROL if has(w::FIRMWARE) => fw_control(),
        w::FW_TABLE if has(w::FIRMWARE) => fw_table(arg, arg2),
        w::FW_IO if has(w::FIRMWARE) => fw_io(arg, arg2),
        w::FW_MEM if has(w::FIRMWARE) => fw_mem(arg, arg2, arg3),
        w::FW_PCI if has(w::FIRMWARE) => fw_pci(arg, arg2, arg3),
        w::FW_INVENTORY if has(w::FIRMWARE) => fw_inventory(arg, arg2, arg3),
        w::FW_IDLE if has(w::FIRMWARE) => fw_idle(arg),
        w::FW_DGPU if has(w::FIRMWARE) => super::dgpu::firmware_op(arg, arg2, arg3),
        w::FW_HOTPLUG if has(w::FIRMWARE) => crate::hotplug::port(arg).map_or(status(w::INVALID), |p| reply(w::OK, p as u64)),
        w::FW_SENSORS if has(w::FIRMWARE) => {
            if SENSOR_WORDS.lock().replace([arg, arg2, arg3]).is_none() {
                serial_println!("[acpi.firmware.sensors] first=1 words={:#x},{:#x},{:#x}", arg, arg2, arg3);
            }
            sensors_reported([arg, arg2, arg3]);
            status(w::OK)
        }
        w::OFF..=w::TRIAL_WATCH | w::CUT | w::FW_TABLE..=w::FW_S3_TYP => denied,
        _ => status(w::INVALID),
    }
}

/// Quiescent s2idle MWAIT loop and ACPI S3 waking vector entry/resume.
fn sleep_commit(arg: u64, wake_mask: u64, tier_order: u64) -> [u64; 5] {
    let (target, _lid_gpe, rtc_secs) = w::unpack_sleep_commit_arg(arg);
    if !SLEEPING.swap(true, Ordering::AcqRel) {
        bump_profile();
        if let Err(veto_pd) = crate::pci_power::tell_drivers(true, tier_order) { return abort_sleep(veto_pd); }
    }
    if let Some(veto_pd) = crate::pci_power::check_sleep_veto() {
        let _ = crate::pci_power::rollback_quiesced();
        return abort_sleep(veto_pd);
    }
    let start = crate::apic::sync_ticks();
    let eff_mask = (wake_mask as u8) & (w::WAKE_ALL as u8);
    WAKE_MASK.store(eff_mask, Ordering::Release);
    WAKE_LINE.0.store(0, Ordering::Release);
    if let Some(f) = FIXED.get() { arm_sleep_wake_sources(f, eff_mask); }
    if rtc_secs > 0 { cmos_rtc_arm(rtc_secs); }
    let _parked = crate::smp::park_aps();
    crate::apic::stop_local_timer();
    let resumed_via_s3 = target == w::SLEEP_TARGET_S3 && s3_ready() && s3_enter_and_resume();
    let wake_src = if resumed_via_s3 {
        crate::tsc_deadline::reanchor_after_s3(crate::tsc_deadline::rdtsc_ordered(), start);
        crate::pci_power::on_s3_resume();
        let wp = S3_WAKE_PHYS.load(Ordering::Acquire);
        crate::smp::s3_reset_aps(wp, HHDM.load(Ordering::Relaxed) + wp);
        let mut src = 0u64;
        if let Some(f) = FIXED.get() {
            let st = pm1_status_read(f);
            if st & PM1_PWRBTN != 0 { src |= w::WAKE_PWRBTN; }
            if st & PM1_RTC != 0 { src |= w::WAKE_RTC; }
            if st & PM1_PCIEXP_WAKE != 0 { src |= w::WAKE_PME; }
            if st & PM1_WAK != 0 && src == 0 { src |= w::WAKE_LID; }
            pm1_status_clear(f, PM1_PWRBTN | PM1_RTC | PM1_PCIEXP_WAKE | PM1_WAK);
        }
        if src == 0 { w::WAKE_PWRBTN } else { src }
    } else {
        s2idle_mwait_loop()
    };
    if rtc_secs > 0 { cmos_rtc_disarm(); }
    if let Some(f) = FIXED.get() { disarm_sleep_wake_sources(f); }
    cpu_init_local();
    crate::apic::resume_local_timer();
    if !resumed_via_s3 { crate::smp::unpark_aps(); }
    crate::keyboard::resume();
    WAKE_MASK.store(0, Ordering::Release);
    SLEEPING.store(false, Ordering::Release);
    WAKE_COUNT.fetch_add(1, Ordering::AcqRel);
    bump_profile();
    let _ = crate::pci_power::tell_drivers(false, tier_order);
    note_input_activity();
    wake_desktop();
    let elapsed = crate::apic::sync_ticks().saturating_sub(start);
    serial_println!("[acpi.sleep.wake] target={} wake_src={:#x} elapsed_ms={}", if resumed_via_s3 { "s3" } else { "s0ix" }, wake_src, elapsed);
    [w::OK, wake_src, elapsed, 0, 0]
}

fn s2idle_mwait_loop() -> u64 {
    let n = IDLE_COUNT.load(Ordering::Acquire);
    let hint = (n > 0).then(|| IDLE_PACKED[n - 1].load(Ordering::Relaxed) as u32 & 0xFF);
    let line = &WAKE_LINE.0 as *const AtomicU64;
    x86_64::instructions::interrupts::disable();
    while WAKE_LINE.0.load(Ordering::Acquire) == 0 && SLEEPING.load(Ordering::Acquire) {
        if let Some(h) = hint {
            unsafe { core::arch::asm!("monitor", in("rax") line, in("ecx") 0, in("edx") 0, options(nostack)); }
            if WAKE_LINE.0.load(Ordering::Acquire) != 0 || !SLEEPING.load(Ordering::Acquire) { break; }
            unsafe { core::arch::asm!("sti", "mwait", in("eax") h, in("ecx") 1, options(nostack)); }
        } else {
            x86_64::instructions::interrupts::enable_and_hlt();
        }
        x86_64::instructions::interrupts::disable();
    }
    x86_64::instructions::interrupts::enable();
    WAKE_LINE.0.load(Ordering::Acquire)
}

extern "C" fn s3_write_hw() {
    if let Some(f) = FIXED.get() { write_sleep_state(f, S3_TYP.load(Ordering::Acquire), 100_000); }
}

const S3_MSRS: [u32; 8] = [0x277, 0xC000_0081, 0xC000_0082, 0xC000_0084, 0xC000_0100, 0xC000_0101, 0xC000_0102, 0x1B];

fn s3_enter_and_resume() -> bool {
    let Some(_f) = FIXED.get() else { return false };
    let (wake_phys, facs_phys) = (S3_WAKE_PHYS.load(Ordering::Acquire), FACS_PHYS.load(Ordering::Acquire));
    if wake_phys == 0 || facs_phys == 0 || S3_TYP.load(Ordering::Acquire) == u32::MAX { return false; }

    let hhdm = HHDM.load(Ordering::Relaxed);
    let mut ioapic_buf = [[0u64; 24]; 4];
    unsafe { crate::apic::ioapic_snapshot(hhdm, true, &mut ioapic_buf); }

    let (saved_frame, saved_cr3_flags) = x86_64::registers::control::Cr3::read_raw();
    let saved_cr3 = saved_frame.start_address().as_u64() | (saved_cr3_flags as u64 & 0xFFF);
    let saved_cr4 = x86_64::registers::control::Cr4::read();
    let root_cr3 = crate::views::root_table();
    let trans_cr3 = if root_cr3 < (1u64 << 32) { root_cr3 } else { crate::smp::saved_cr_regs().1 };
    if trans_cr3 == 0 || trans_cr3 >= (1u64 << 32) { return false; }
    let saved_msrs = S3_MSRS.map(|m| unsafe { rdmsr(m) });

    let wake_va = hhdm + wake_phys;
    let src = s3_trampoline_16 as *const u8;
    let len = (s3_trampoline_end as usize).saturating_sub(src as usize);
    if len > 0x100 { return false; }
    unsafe {
        core::ptr::write_bytes(wake_va as *mut u8, 0, 4096);
        core::ptr::copy_nonoverlapping(src, wake_va as *mut u8, len);
        core::ptr::write_unaligned((wake_va + 0x110) as *mut u16, 31);
        core::ptr::write_unaligned((wake_va + 0x112) as *mut u32, (wake_phys + 0x120) as u32);
        let gdt: [u64; 4] = [0, 0x00CF_9A00_0000_FFFF, 0x00CF_9200_0000_FFFF, 0x00AF_9A00_0000_FFFF];
        core::ptr::copy_nonoverlapping(gdt.as_ptr(), (wake_va + 0x120) as *mut u64, 4);
        core::ptr::write_volatile((wake_va + 0x100) as *mut u64, 0);
        core::ptr::write_volatile((wake_va + 0x108) as *mut u32, trans_cr3 as u32);
        core::ptr::write_volatile((wake_va + 0x160) as *mut u64, root_cr3);
        let facs = (hhdm + facs_phys) as *mut acpi::sdt::facs::Facs;
        (*facs).firmware_waking_vector = wake_phys as u32;
        (*facs).x_firmware_waking_vector = 0;
    }

    x86_64::instructions::interrupts::disable();
    let resumed = unsafe { s3_save_ctx_and_sleep(wake_va, s3_write_hw) };
    if resumed == 0 {
        x86_64::instructions::interrupts::enable();
        return false;
    }

    // Returned from S3 waking vector: restore BSP CPU/MSRs/GsBase/GDT/IDT/LAPIC/IOAPIC.
    unsafe {
        let (cr0, _, _, efer, xcr0) = crate::smp::saved_cr_regs();
        use x86_64::registers::{control::{Cr0, Cr0Flags, Cr4}, model_specific::{Efer, EferFlags}, xcontrol::{XCr0, XCr0Flags}};
        if efer != 0 { Efer::write(EferFlags::from_bits_truncate(efer)); }
        if cr0 != 0 { Cr0::write(Cr0Flags::from_bits_truncate(cr0)); }
        Cr4::write(saved_cr4);
        if xcr0 != 0 { XCr0::write(XCr0Flags::from_bits_truncate(xcr0)); }
        for (&m, &v) in S3_MSRS[..7].iter().zip(&saved_msrs[..7]) { wrmsr(m, v); }
        core::arch::asm!("mov cr3, {}", in(reg) saved_cr3, options(nostack, preserves_flags));
        crate::gdt::reload_bsp();
        crate::interrupts::init_idt();
        Port::<u8>::new(0x21).write(0xFF);
        Port::<u8>::new(0xA1).write(0xFF);
        wrmsr(S3_MSRS[7], saved_msrs[7]);
        crate::apic::enable_local();
        crate::apic::ioapic_snapshot(hhdm, false, &mut ioapic_buf);
        if let Some(f) = FIXED.get() { pm1_status_clear(f, PM1_WAK); }
    }
    x86_64::instructions::interrupts::enable();
    true
}

core::arch::global_asm!(
    ".global s3_trampoline_16, s3_trampoline_end, s3_save_ctx_and_sleep",
    ".code16",
    "s3_trampoline_16:",
    "cli",
    "cld",
    "mov ax, cs",
    "mov ds, ax",
    "mov ss, ax",
    "mov sp, 0x0f00",
    "movzx ebx, ax",
    "shl ebx, 4",
    "data32 lgdt [0x0110]",
    "mov eax, cr0",
    "or eax, 1",
    "mov cr0, eax",
    "mov eax, ebx",
    ".att_syntax prefix",
    "addl $2f - s3_trampoline_16, %eax",
    ".intel_syntax noprefix",
    ".att_syntax prefix",
    "pushl $0x08",
    ".intel_syntax noprefix",
    "push eax",
    "data32 retf",
    ".code32",
    "2:",
    "mov eax, 0x10",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    "mov eax, cr4",
    "or eax, 0x20",
    "mov cr4, eax",
    "mov eax, [ebx + 0x108]",
    "mov cr3, eax",
    "mov ecx, 0xC0000080",
    "rdmsr",
    "or eax, 0x900",
    "wrmsr",
    "mov eax, cr0",
    "or eax, 0x80000001",
    "mov cr0, eax",
    "mov eax, ebx",
    // add eax, imm32 (05 id) and push imm8 (6a ib), written as bytes: LLVM's assembler
    // takes the label difference as a memory operand and emits these 16-bit after .code32.
    ".byte 0x05",
    ".long 3f - s3_trampoline_16",
    ".byte 0x6a, 0x18",
    "push eax",
    "retf",
    ".code64",
    "3:",
    "mov ebx, ebx",
    "mov rax, [rbx + 0x160]",
    "mov cr3, rax",
    "mov rdi, [rbx + 0x100]",
    "test rdi, rdi",
    "jnz 6f",
    "mov rsp, [rbx + 0x140]",
    "mov rax, [rbx + 0x148]",
    "jmp rax",
    "6:",
    "mov rsp, [rbx + 0x150]",
    "mov rax, [rbx + 0x158]",
    "jmp rax",
    "s3_trampoline_end:",
    "s3_save_ctx_and_sleep:",
    "pushfq",
    "push rbx",
    "push rbp",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "mov [rdi + 0x140], rsp",
    "lea rax, [rip + 4f]",
    "mov [rdi + 0x148], rax",
    "wbinvd",
    "call rsi",
    "xor eax, eax",
    "jmp 5f",
    "4:",
    "mov eax, 1",
    "5:",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "popfq",
    "ret",
);

extern "C" {
    fn s3_trampoline_16();
    fn s3_trampoline_end();
    fn s3_save_ctx_and_sleep(wake_va: u64, write_fn: extern "C" fn()) -> u64;
}
