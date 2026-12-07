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
use acpi::sdt::fadt::Fadt;
use acpi::{AcpiTables, Handle, PciAddress, PhysicalMapping};
use alloc::vec::Vec;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use sex_kernel_rules::acpi_tables::{
    self as rules, AcpiIo, ButtonAndSensorState, ControlQueue, CorePerfTable, FixedPowerRegs,
    IdleUsageTable, PowerShutdownState, ProfileState, S5_UNKNOWN,
};
use sex_pdx::power as w;
use x86_64::instructions::port::Port;

/// The IDT vector the SCI is routed to.
pub const SCI_VECTOR: u8 = 0x29;

static HHDM: AtomicU64 = AtomicU64::new(0);

// ── Hardware access for the tables ──────────────────────────────────────────

#[derive(Clone, Copy)]
pub struct Hw;

fn phys<T>(address: usize) -> *mut T { (HHDM.load(Ordering::Relaxed) + address as u64) as *mut T }

fn pci_ecam(address: PciAddress, offset: u16) -> Option<usize> {
    let regions = crate::apic::PCI_REGIONS.try_lock()?;
    let r = regions.iter().find(|r| r.segment == address.segment() && (r.bus_start..=r.bus_end).contains(&address.bus()))?;
    Some(rules::pci_ecam_offset(r.phys_addr, r.bus_start, address.bus(), address.device(), address.function(), offset))
}
fn pci_read(address: PciAddress, offset: u16, bytes: u8) -> u32 {
    if let Some(at) = pci_ecam(address, offset) { return Hw.read_mem(at as u64, bytes) as u32; }
    if !rules::pci_legacy_supported(address.segment(), offset) { return u32::MAX; }
    // Legacy config ports only through the HAL's locked accessor.
    let word = unsafe { crate::hal::pci::pci_config_read(address.bus(), address.device(), address.function(), (offset & 0xFC) as u8) };
    rules::pci_legacy_extract(word, offset, bytes)
}
fn pci_write(address: PciAddress, offset: u16, bytes: u8, value: u32) {
    if let Some(at) = pci_ecam(address, offset) { Hw.write_mem(at as u64, bytes, value as u64); return; }
    if !rules::pci_legacy_supported(address.segment(), offset) { return; }
    let (b, d, f, at) = (address.bus(), address.device(), address.function(), (offset & 0xFC) as u8);
    unsafe {
        let old = if bytes == 4 { 0 } else { crate::hal::pci::pci_config_read(b, d, f, at) };
        crate::hal::pci::pci_config_write(b, d, f, at, rules::pci_legacy_merge(old, offset, bytes, value));
    }
}
/// About a microsecond: a write to the POST port is an ISA bus cycle.
pub(crate) fn stall_us(us: u64) { for _ in 0..us { unsafe { Port::<u8>::new(0x80).write(0) } } }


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
    fn read_u8(&self, a: usize) -> u8 { unsafe { phys::<u8>(a).read_volatile() } }
    fn read_u16(&self, a: usize) -> u16 { unsafe { phys::<u16>(a).read_volatile() } }
    fn read_u32(&self, a: usize) -> u32 { unsafe { phys::<u32>(a).read_volatile() } }
    fn read_u64(&self, a: usize) -> u64 { unsafe { phys::<u64>(a).read_volatile() } }
    fn write_u8(&self, a: usize, v: u8) { unsafe { phys::<u8>(a).write_volatile(v) } }
    fn write_u16(&self, a: usize, v: u16) { unsafe { phys::<u16>(a).write_volatile(v) } }
    fn write_u32(&self, a: usize, v: u32) { unsafe { phys::<u32>(a).write_volatile(v) } }
    fn write_u64(&self, a: usize, v: u64) { unsafe { phys::<u64>(a).write_volatile(v) } }
    fn read_io_u8(&self, p: u16) -> u8 { unsafe { Port::new(p).read() } }
    fn read_io_u16(&self, p: u16) -> u16 { unsafe { Port::new(p).read() } }
    fn read_io_u32(&self, p: u16) -> u32 { unsafe { Port::new(p).read() } }
    fn write_io_u8(&self, p: u16, v: u8) { unsafe { Port::new(p).write(v) } }
    fn write_io_u16(&self, p: u16, v: u16) { unsafe { Port::new(p).write(v) } }
    fn write_io_u32(&self, p: u16, v: u32) { unsafe { Port::new(p).write(v) } }
    fn read_pci_u8(&self, a: PciAddress, o: u16) -> u8 { pci_read(a, o, 1) as u8 }
    fn read_pci_u16(&self, a: PciAddress, o: u16) -> u16 { pci_read(a, o, 2) as u16 }
    fn read_pci_u32(&self, a: PciAddress, o: u16) -> u32 { pci_read(a, o, 4) }
    fn write_pci_u8(&self, a: PciAddress, o: u16, v: u8) { pci_write(a, o, 1, v as u32) }
    fn write_pci_u16(&self, a: PciAddress, o: u16, v: u16) { pci_write(a, o, 2, v as u32) }
    fn write_pci_u32(&self, a: PciAddress, o: u16, v: u32) { pci_write(a, o, 4, v) }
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

impl AcpiIo for Hw {
    fn read_io(&self, port: u16, width: u8) -> u64 {
        unsafe { match width { 1 => Port::<u8>::new(port).read() as u64, 2 => Port::<u16>::new(port).read() as u64, _ => Port::<u32>::new(port).read() as u64 } }
    }
    fn write_io(&self, port: u16, width: u8, value: u64) {
        unsafe { match width { 1 => Port::<u8>::new(port).write(value as u8), 2 => Port::<u16>::new(port).write(value as u16), _ => Port::<u32>::new(port).write(value as u32) } }
    }
    fn read_mem(&self, address: u64, width: u8) -> u64 {
        let a = address as usize;
        unsafe { match width { 1 => phys::<u8>(a).read_volatile() as u64, 2 => phys::<u16>(a).read_volatile() as u64, 4 => phys::<u32>(a).read_volatile() as u64, _ => phys::<u64>(a).read_volatile() } }
    }
    fn write_mem(&self, address: u64, width: u8, value: u64) {
        let a = address as usize;
        unsafe { match width { 1 => phys::<u8>(a).write_volatile(value as u8), 2 => phys::<u16>(a).write_volatile(value as u16), 4 => phys::<u32>(a).write_volatile(value as u32), _ => phys::<u64>(a).write_volatile(value) } }
    }
    fn read_pci(&self, seg: u16, bus: u8, dev: u8, func: u8, offset: u16, width: u8) -> u32 {
        pci_read(PciAddress::new(seg, bus, dev, func), offset, width)
    }
    fn write_pci(&self, seg: u16, bus: u8, dev: u8, func: u8, offset: u16, width: u8, value: u32) {
        pci_write(PciAddress::new(seg, bus, dev, func), offset, width, value);
    }
    fn stall_us(&self, us: u64) { stall_us(us); }
}

// ── What the tables say ────────────────────────────────────────────────────

static FIXED: spin::Once<FixedPowerRegs> = spin::Once::new();
/// SLP_TYPa / SLP_TYPb for S5: from the DSDT bytes, or as the ACPI service read `\_S5`.
static S5: AtomicU32 = AtomicU32::new(S5_UNKNOWN);
static INFO: spin::Mutex<w::Info> = spin::Mutex::new(w::Info { flags: 0, idle_state: 1, idle_latency_us: 1, batteries: 0, lids: 0, thermal_zones: 0, i2c_hid: 0 });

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
    let Some(end) = address.checked_add(length) else { return true };
    map.entries().iter().any(|e| rules::memmap_entry_refused(e.type_ as u64, e.base, e.length, address, end, write))
}
/// Whether the HHDM maps `address` (4 KiB, 2 MiB or 1 GiB leaf).
/// Whether HHDM + `address` is mapped *to physical `address`*. The HHDM is a fixed offset,
/// so any other result means `address` aliases a non-HHDM kernel mapping (code, heap,
/// stacks) and must be refused.
fn mapped(address: u64) -> bool {
    use x86_64::registers::control::Cr3;
    if address >= rules::MAX_PHYS_ADDR { return false; }
    let hhdm = HHDM.load(Ordering::Relaxed);
    let Some(va) = hhdm.checked_add(address) else { return false };
    let mut table = Cr3::read().0.start_address().as_u64();
    for shift in rules::HHDM_WALK_SHIFTS {
        let entry = unsafe { core::ptr::read_volatile((hhdm + table + ((va >> shift) & 511) * 8) as *const u64) };
        if let Some(ok) = rules::hhdm_identity_walk_step(entry, va, address, shift) { return ok; }
        table = entry & rules::PAGE_FRAME_MASK;
    }
    false
}

/// A copy of the SMBIOS structure table, served as the last `FW_TABLE` entry ("SMBI").
static SMBIOS_COPY: spin::Once<Vec<u8>> = spin::Once::new();

/// `length` bytes of firmware memory (never usable RAM), through the HHDM when it maps them,
/// else through a fresh read-only mapping: firmware puts SMBIOS in reserved memory, which
/// the HHDM may leave out.
fn firmware_bytes(address: u64, length: usize) -> Option<Vec<u8>> {
    if length == 0 || memory_refused(address, length as u64, false) { return None; }
    if mapped(address) && mapped(address + length as u64 - 1) {
        return Some((0..length).map(|i| unsafe { phys::<u8>(address as usize + i).read_volatile() }).collect());
    }
    use x86_64::structures::paging::PageTableFlags as F;
    let (base, bytes, off) = rules::page_align_span(address, length as u64)?;
    let va = crate::memory::va_allocator::allocate_va(bytes as usize)?;
    let ok = crate::memory::manager::GLOBAL_VAS.lock().as_mut()
        .map(|vas| vas.map_physical_range(x86_64::VirtAddr::new(va), base, bytes, F::PRESENT | F::NO_EXECUTE, 0).is_ok()).unwrap_or(false);
    if !ok { return None; }
    let at = va + off;
    Some((0..length).map(|i| unsafe { core::ptr::read_volatile((at + i as u64) as *const u8) }).collect())
}

/// Copies the SMBIOS structure table found from Limine's entry point.
fn smbios_copy() -> Option<u32> {
    let r = crate::SMBIOS_REQUEST.response()?;
    let hhdm = HHDM.load(Ordering::Relaxed);
    let (e64, e32) = (r.entry_64 as u64, r.entry_32 as u64);
    let entry = (e64 != 0).then(|| firmware_bytes(rules::strip_hhdm(e64, hhdm), rules::SMBIOS3_ENTRY_LEN).and_then(|b| rules::parse_smbios3_entry(&b))).flatten()
        .or_else(|| (e32 != 0).then(|| firmware_bytes(rules::strip_hhdm(e32, hhdm), rules::SMBIOS2_ENTRY_LEN).and_then(|b| rules::parse_smbios2_entry(&b))).flatten())?;
    let copy = firmware_bytes(entry.address, rules::smbios_clamped_len(entry.length));
    serial_println!("[acpi.smbios] version={}.{} table={:#x} length={} readable={}", entry.major, entry.minor, entry.address, entry.length, copy.is_some() as u8);
    let copy = copy?;
    let n = copy.len() as u32;
    SMBIOS_COPY.call_once(|| copy);
    Some(n)
}

fn fw_table(index: u64, offset: u64) -> [u64; 5] {
    let Some(&(address, length, signature)) = TABLES.get().and_then(|t| t.get(index as usize)) else { return [w::INVALID, 0, 0, 0, 0] };
    let copy = (signature == rules::SIG_SMBI).then(|| SMBIOS_COPY.get()).flatten();
    let [meta, w0, w1, w2] = rules::pack_table_chunk(length, signature, offset, |at| {
        match copy { Some(c) => c[at as usize], None => unsafe { phys::<u8>((address + at) as usize).read_volatile() } }
    });
    [w::OK, meta, w0, w1, w2]
}
fn fw_io(arg: u64, value: u64) -> [u64; 5] {
    let Some(req) = rules::decode_fw_io(arg) else { return [w::INVALID, 0, 0, 0, 0] };
    if w::port_reserved(req.port, req.width) { return [w::DENIED, 0, 0, 0, 0]; }
    [w::OK, rules::exec_fw_io(&Hw, req, value), 0, 0, 0]
}
fn fw_mem(address: u64, mode: u64, value: u64) -> [u64; 5] {
    let Some(req) = rules::decode_fw_mem(address, mode) else { return [w::INVALID, 0, 0, 0, 0] };
    if memory_refused(req.address, req.width as u64, req.write) || !mapped(req.address) || !mapped(req.address + req.width as u64 - 1) { return [w::DENIED, 0, 0, 0, 0]; }
    [w::OK, rules::exec_fw_mem(&Hw, req, value), 0, 0, 0]
}
fn fw_pci(arg: u64, mode: u64, value: u64) -> [u64; 5] {
    let Some(req) = rules::decode_fw_pci(arg, mode) else { return [w::INVALID, 0, 0, 0, 0] };
    // BARs, bridge buses and windows: only below a hot-plug port, where the ACPI service
    // numbers and places what arrives (`crate::hotplug`).
    if req.write && w::pci_write_reserved(req.offset, req.width) && !(req.segment == 0 && crate::hotplug::below(req.bus)) { return [w::DENIED, 0, 0, 0, 0]; }
    [w::OK, rules::exec_fw_pci(&Hw, req, value), 0, 0, 0]
}
/// The service's inventory: counts for `INFO`, `\_S5` as AML reads it.
fn fw_inventory(counts: u64, s5: u64, failed: u64) -> [u64; 5] {
    let mut info = INFO.lock();
    if failed != 0 {
        info.flags = (info.flags & !w::AML) | w::AML_QUARANTINED;
        serial_println!("[acpi.firmware.inventory] aml=0 quarantined=1");
        return [w::OK, 0, 0, 0, 0];
    }
    let inv = rules::decode_fw_inventory(counts, s5);
    info.batteries = inv.batteries; info.lids = inv.lids;
    info.thermal_zones = inv.thermal_zones; info.i2c_hid = inv.i2c_hid;
    if inv.aml_present { info.flags |= w::AML; }
    if let Some(packed) = inv.s5_packed { S5.store(packed, Ordering::Release); }
    let s5_cur = S5.load(Ordering::Acquire);
    if FIXED.get().is_some_and(|f| f.can_power_off(s5_cur)) { info.flags |= w::CAN_OFF; }
    serial_println!("[acpi.firmware.inventory] aml={} batteries={} lids={} thermal={} i2c_hid={} s5={:#x}",
        (info.flags & w::AML != 0) as u8, info.batteries, info.lids, info.thermal_zones, info.i2c_hid, s5_cur);
    [w::OK, 0, 0, 0, 0]
}
/// One `_CST` state the service found that MWAIT enters. The kernel takes it only where
/// MONITOR/MWAIT exist and the local APIC timer keeps running in deep states (ARAT),
/// and only C2 and deeper; which one each idle period uses is `sex_idle::choose`.
fn fw_idle(arg: u64) -> [u64; 5] {
    let monitor = cpuid(1, 0).ecx & (1 << 3) != 0;
    let arat = max_leaf() >= 6 && cpuid(6, 0).eax & (1 << 2) != 0;
    let Some(st) = rules::decode_fw_idle(arg, monitor, arat) else { return [w::INVALID, 0, 0, 0, 0] };
    let mut table = IDLE_STATES.lock();
    let mut t = *table;
    if !t.add(sex_idle::State { kind: st.kind, hint: st.hint, latency_us: st.latency_us as u32 }) { return [w::INVALID, 0, 0, 0, 0]; }
    *table = t;
    for (i, s) in t.states().iter().enumerate() { IDLE_PACKED[i].store(rules::pack_idle_state(s.hint, s.latency_us, s.kind), Ordering::Release); }
    IDLE_COUNT.store(t.len(), Ordering::Release);
    let mut info = INFO.lock();
    if st.kind >= info.idle_state { info.idle_state = st.kind; info.idle_latency_us = st.latency_us; }
    info.flags |= w::MWAIT_IDLE;
    serial_println!("[acpi.firmware.idle] c={} latency_us={} hint={:#x} states={}", st.kind, st.latency_us, st.hint, t.len());
    [w::OK, 0, 0, 0, 0]
}

fn this_core() -> u32 {
    if crate::core_local::INITIALIZED.load(Ordering::Acquire) { crate::core_local::CoreLocal::get().core_id } else { 0 }
}

// ── CPU performance and idle ───────────────────────────────────────────────

/// MWAIT states by exit latency (`sex_idle::Table`), written once at boot by `fw_idle`;
/// packed for the idle path, which reads them without a lock.
static IDLE_STATES: spin::Mutex<sex_idle::Table> = spin::Mutex::new(sex_idle::Table::new());
static IDLE_PACKED: [AtomicU64; sex_idle::MAX] = [const { AtomicU64::new(0) }; sex_idle::MAX];
static IDLE_COUNT: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
/// Per core: recent idle lengths, and entries per state (0 = HLT, then the table's order).
static IDLE_HISTORY: [spin::Mutex<sex_idle::History>; 64] = [const { spin::Mutex::new(sex_idle::History::new()) }; 64];
static IDLE_USAGE: IdleUsageTable<64, { sex_idle::MAX + 1 }> = IdleUsageTable::new();
#[repr(align(64))]
struct Line([AtomicU64; 8]);
static MONITOR_LINES: [Line; 64] = [const { Line([const { AtomicU64::new(0) }; 8]) }; 64];

fn cpuid(leaf: u32, sub: u32) -> core::arch::x86_64::CpuidResult { unsafe { core::arch::x86_64::__cpuid_count(leaf, sub) } }
fn max_leaf() -> u32 { cpuid(0, 0).eax }
fn max_ext_leaf() -> u32 { cpuid(0x8000_0000, 0).eax }

/// Each core's highest performance level (HWP or CPPC capabilities), 0 if unknown.
/// Cores that boost higher (AMD preferred cores, Intel Turbo Boost Max) rank first.
static HIGHEST_PERF: CorePerfTable = CorePerfTable::new();
pub fn highest_perf(core: u32) -> u8 { HIGHEST_PERF.get(core) }
fn note_highest(highest: u8) { HIGHEST_PERF.set(crate::core_local::CoreLocal::get().core_id, highest); }

/// Hands frequency choice to the CPU: Intel HWP or AMD CPPC, balanced bias. Per core.
pub fn cpu_init_local() -> u64 {
    use x86_64::registers::model_specific::Msr;
    let mut flags = 0;
    let profile = PROFILE_STATE.profile();
    if max_leaf() >= 6 {
        let eax = cpuid(6, 0).eax;
        if eax & (1 << 7) != 0 {
            unsafe {
                Msr::new(0x770).write(1); // IA32_PM_ENABLE
                let cfg = rules::build_hwp_config(eax, Msr::new(0x771).read(), profile);
                note_highest(cfg.highest);
                Msr::new(0x774).write(cfg.request_msr); // IA32_HWP_REQUEST, desired = auto
                if cfg.has_epp { PROFILE_STATE.set_epp_msr(0x774); }
            }
            flags |= w::HWP;
        }
    }
    if flags == 0 && max_ext_leaf() >= 0x8000_0008 && cpuid(0x8000_0008, 0).ebx & (1 << 27) != 0 {
        unsafe {
            Msr::new(0xC001_02B1).write(1); // CPPC_ENABLE
            // Asleep, every core prefers energy whatever the profile.
            let cfg = rules::build_cppc_config(Msr::new(0xC001_02B0).read(), profile, PROFILE_STATE.sleeping());
            note_highest(cfg.highest);
            Msr::new(0xC001_02B3).write(cfg.request_msr); // max, min, desired auto, EPP
            PROFILE_STATE.set_epp_msr(0xC001_02B3);
        }
        flags |= w::CPPC;
    }
    flags
}

// ── Power profile ──────────────────────────────────────────────────────────

/// Active power profile, EPP MSR (HWP_REQUEST or CPPC_REQUEST), per-core epoch, and sleep state.
static PROFILE_STATE: ProfileState = ProfileState::new(w::PROFILE_BALANCED);
/// Writes the current profile's preference on this core, once per change.
fn profile_apply_local() {
    let Some((msr, profile)) = PROFILE_STATE.take_local_apply(this_core() as usize) else { return };
    unsafe {
        let mut m = x86_64::registers::model_specific::Msr::new(msr);
        m.write(rules::update_epp_msr_value(m.read(), profile));
    }
}
fn set_profile(p: u8) -> [u64; 5] {
    let Some(msr) = PROFILE_STATE.set_profile(p, w::PROFILE_SAVER) else { return [w::INVALID, 0, 0, 0, 0] };
    profile_apply_local();
    serial_println!("[acpi.profile] profile={} epp={:#04x} msr={:#x} applied={}", rules::profile_name(p), rules::profile_epp(p), msr, (msr != 0) as u8);
    [w::OK, (msr != 0) as u64, 0, 0, 0]
}

/// The scheduler's idle: MWAIT into the C-state `sex_idle` picks for the time to the next
/// tick and this core's recent idle lengths, or HLT (C1). Interrupts wake it.
pub fn idle() {
    profile_apply_local();
    let core = (this_core() as usize) % 64;
    let n = IDLE_COUNT.load(Ordering::Acquire);
    let mut t = sex_idle::Table::new();
    for p in IDLE_PACKED.iter().take(n) {
        let (hint, latency_us, kind) = rules::unpack_idle_state(p.load(Ordering::Relaxed));
        t.add(sex_idle::State { hint, latency_us, kind });
    }
    let before = crate::apic::until_tick_us();
    let limit = rules::profile_idle_limit_us(PROFILE_STATE.profile());
    let pick = if t.is_empty() { None } else { sex_idle::choose(&t, &IDLE_HISTORY[core].lock(), before, limit) };
    IDLE_USAGE.record(core, pick);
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
    // The timer is periodic: a later reading above the earlier one means the tick came.
    let slept = rules::elapsed_periodic_us(before, crate::apic::until_tick_us(), crate::apic::TICK_US);
    IDLE_HISTORY[core].lock().record(slept);
}

/// Idle entries per state over all cores since boot: `[hlt, table order...]`, and how many states.
pub fn idle_usage() -> ([u64; sex_idle::MAX + 1], usize) {
    (IDLE_USAGE.sum(), IDLE_COUNT.load(Ordering::Acquire))
}

// ── Bring-up ──────────────────────────────────────────────────────────────

pub fn init(rsdp: u64, hhdm: u64) {
    HHDM.store(hhdm, Ordering::Release);
    let tables = match unsafe { AcpiTables::from_rsdp(Hw, rsdp as usize) } {
        Ok(t) => t,
        Err(e) => { serial_println!("[acpi.power] tables=0 error={:?}", e); return; }
    };
    let Some(fadt_map) = tables.find_table::<Fadt>() else { serial_println!("[acpi.power] fadt=0"); return };
    let fadt_bytes = unsafe { core::slice::from_raw_parts(phys::<u8>(fadt_map.physical_start), fadt_map.region_length) };
    let Some(parsed) = rules::parse_fadt(fadt_bytes) else { serial_println!("[acpi.power] fadt=0"); return };
    let (fadt_phys, fadt_len) = (fadt_map.physical_start as u64, fadt_map.region_length as u32);
    drop(fadt_map);
    let fixed = parsed.fixed;
    crate::pci_power::ASPM_FORBIDDEN.store(parsed.aspm_forbidden, Ordering::Release);

    // \_S5 from the DSDT bytes: shut down works even if AML cannot run.
    if let Ok(dsdt) = tables.dsdt() {
        let header = core::mem::size_of::<acpi::sdt::SdtHeader>();
        if let Some(len) = rules::sdt_payload_len(dsdt.length, header) {
            let bytes = unsafe { core::slice::from_raw_parts(phys::<u8>(dsdt.phys_address + header), len) };
            if let Some((a, b)) = w::s5_from_dsdt(bytes) { S5.store(rules::pack_s5(a, b), Ordering::Release); }
        }
    }

    // ACPI mode: firmware hands the fixed events to us and raises the SCI for them.
    // No general purpose events until there is code for them: an armed GPE with
    // no handler would hold the level-triggered SCI asserted.
    fixed.enable_acpi_mode(&Hw, parsed.smi_cmd_port, parsed.acpi_enable);
    if !fixed.hw_reduced {
        // The SCI is level triggered, active low, unless the MADT says otherwise.
        if (fixed.sci as usize) < 256 {
            let mut iso = crate::apic::ISO_OVERRIDES.lock();
            if iso[fixed.sci as usize].is_none() {
                iso[fixed.sci as usize] = Some(crate::apic::IsoOverride { isa_source: fixed.sci as u8, gsi: fixed.sci as u32, active_low: true, level_triggered: true });
            }
        }
        unsafe { crate::apic::map_irq(fixed.sci as u8, SCI_VECTOR, 0, x86_64::VirtAddr::new(hhdm)); }
    }
    let sci_en = fixed.sci_enabled(&Hw);
    let ((rk, ra), (ck, ca)) = (fixed.reset_label(), fixed.pm1a_cnt_label());
    FIXED.call_once(|| fixed);

    // The AML tables, for the ACPI service: FADT, DSDT, then the SSDTs.
    let mut list = Vec::new();
    list.push((fadt_phys, fadt_len, rules::SIG_FACP));
    if let Ok(dsdt) = tables.dsdt() { list.push((dsdt.phys_address as u64, dsdt.length, rules::SIG_DSDT)); }
    for ssdt in tables.ssdts().take(64) { list.push((ssdt.phys_address as u64, ssdt.length, rules::SIG_SSDT)); }
    let table_count = list.len();
    // The SMBIOS structure table goes last, signed "SMBI" (the service skips what it does
    // not know). Read only: it is served through the same byte window as the AML.
    if let Some(n) = smbios_copy() { list.push((0, n, rules::SIG_SMBI)); }
    TABLES.call_once(|| list);
    let cpu_flags = cpu_init_local();
    let s5 = S5.load(Ordering::Acquire);
    let f = FIXED.get().unwrap();
    let mut info = INFO.lock();
    info.flags |= cpu_flags
        | if f.can_power_off(s5) { w::CAN_OFF } else { 0 }
        | w::CAN_RESTART
        | if f.supports_power_button() { w::POWER_BUTTON } else { 0 }
        | if f.hw_reduced { w::HW_REDUCED } else { 0 };
    serial_println!("[acpi.power] s5={} slp_typ_a={} slp_typ_b={} pm1_cnt={}:{:#x} reset={}:{:#x} sci={} sci_en={} power_button={} hw_reduced={} aml_tables={} aml_in_kernel=0 hwp={} cppc={}",
        (info.flags & w::CAN_OFF != 0) as u8, s5 & 0xFF, (s5 >> 8) & 0xFF, ck, ca, rk, ra, f.sci, sci_en,
        (info.flags & w::POWER_BUTTON != 0) as u8, f.hw_reduced as u8, table_count,
        (cpu_flags & w::HWP != 0) as u8, (cpu_flags & w::CPPC != 0) as u8);
}

// ── Shutting down and restarting ───────────────────────────────────────────

/// 0 idle, 3 setting up a request, 1 waiting for Files, 2 going down.
static SHUTDOWN: PowerShutdownState = PowerShutdownState::new();
/// The domain told before power changes (Files), set by BOOT with its grant.
static FLUSHER: AtomicU32 = AtomicU32::new(0);

pub fn set_flusher(pd: u32) { FLUSHER.store(pd, Ordering::Release); }

/// Starts a shut down or restart. Files is told first; `poll` finishes it.
pub fn begin(kind: u64, why: &str) -> bool {
    // Claim first, publish "waiting" only once kind and deadline are set: another
    // core's `poll` must never see a zero deadline or a stale kind.
    if !SHUTDOWN.begin(kind, crate::interrupts::TICKS.load(Ordering::Relaxed), w::FLUSH_TICKS) { return false; }
    let what = if kind == w::RESTART { "restart" } else { "off" };
    let files = FLUSHER.load(Ordering::Acquire);
    let tell = |id: u32| id != 0 && crate::ipc::DOMAIN_REGISTRY.get(id).is_some_and(|pd| crate::ipc::notify(pd, w::OP_PREPARE, [kind, 0, 0]));
    let told = tell(files);
    let firmware = FIRMWARE_PD.load(Ordering::Acquire);
    let pts = tell(firmware);
    serial_println!("[acpi.power.begin] kind={} by={} files={} told={} firmware_told={}", what, why, files, told as u8, pts as u8);
    if !told { SHUTDOWN.mark_flusher_absent(); }
    true
}

/// Timer and syscall paths: finish once Files has answered or its time is up.
pub fn poll() {
    let Some(trig) = SHUTDOWN.poll(crate::interrupts::TICKS.load(Ordering::Relaxed)) else { return };
    serial_println!("[acpi.power.flush] files={} late={}", trig.flushed_label, trig.late as u8);
    if trig.kind == w::RESTART { restart() } else { power_off() }
}

/// The power button (SCI). Runs in the interrupt handler, before EOI.
pub fn sci() {
    let Some(f) = FIXED.get() else { return };
    if f.handle_sci(&Hw) {
        // The desktop shows its power dialog; a press it never took shuts down anyway.
        let to_desktop = BUTTON_SENSORS.on_power_button();
        serial_println!("[acpi.power_button] pressed=1 to_desktop={}", to_desktop as u8);
        if to_desktop { wake_desktop(); } else { begin(w::OFF, "power_button"); }
    }
}

fn stop_everything() {
    x86_64::instructions::interrupts::disable();
}

pub fn power_off() -> ! {
    let s5 = S5.load(Ordering::Acquire);
    // \_PTS ran in the ACPI service when it was told OP_PREPARE.
    serial_println!("[acpi.power.off] s5={:#x} entering=1", s5);
    stop_everything();
    if let Some(f) = FIXED.get() { f.enter_s5(&Hw, s5); }
    serial_println!("[acpi.power.off] failed=1 halted=1 reason={}", if s5 == S5_UNKNOWN { "no_s5" } else { "still_running" });
    loop { x86_64::instructions::hlt(); }
}

pub fn restart() -> ! {
    serial_println!("[acpi.power.restart] entering=1");
    stop_everything();
    if let Some((g, value)) = FIXED.get().and_then(|f| f.reset) {
        serial_println!("[acpi.power.restart] method=fadt_reset_register");
        g.write(&Hw, value as u64);
        stall_us(50_000);
    }
    unsafe {
        serial_println!("[acpi.power.restart] method=port_cf9");
        Port::<u8>::new(0xCF9).write(0x02);
        stall_us(10);
        Port::<u8>::new(0xCF9).write(0x06);
        stall_us(50_000);
        serial_println!("[acpi.power.restart] method=keyboard_controller");
        for _ in 0..10_000 { if Port::<u8>::new(0x64).read() & 2 == 0 { break; } stall_us(10); }
        Port::<u8>::new(0x64).write(0xFE);
        stall_us(50_000);
        serial_println!("[acpi.power.restart] method=triple_fault");
        let empty = x86_64::structures::DescriptorTablePointer { limit: 0, base: x86_64::VirtAddr::new(0) };
        x86_64::instructions::tables::lidt(&empty);
        core::arch::asm!("int3");
    }
    loop { x86_64::instructions::hlt(); }
}

// ── Sensors ────────────────────────────────────────────────────────────────

fn read_sensors(take_button: bool) -> [u64; 5] {
    let mut r = match *SENSOR_WORDS.lock() {
        Some(words) => [w::OK, words[0], words[1], words[2], 0],
        None => w::Sensors::default().encode(),
    };
    let pressed = BUTTON_SENSORS.take_or_peek_button(take_button);
    r[2] = rules::patch_sensor_status_word(r[2], PROFILE_STATE.profile(), PROFILE_STATE.sleeping(), pressed);
    r
}

// ── Control: requests from the desktop ─────────────────────────────────────

/// Power button ownership (`CTL_CLAIM_BUTTON`) and lid/mic-mute change tracking.
static BUTTON_SENSORS: ButtonAndSensorState = ButtonAndSensorState::new();
/// Brightness requests waiting for the ACPI service (it runs the firmware's `_BCM`).
static CONTROL_QUEUE: spin::Mutex<ControlQueue> = spin::Mutex::new(ControlQueue::new());

/// The desktop that holds the button; it is woken with `OP_EVENT`.
static DESKTOP_PD: AtomicU32 = AtomicU32::new(0);
fn wake_desktop() {
    let pd = DESKTOP_PD.load(Ordering::Acquire);
    if pd == 0 { return; }
    if let Some(d) = crate::ipc::DOMAIN_REGISTRY.get(pd) { crate::ipc::notify(d, w::OP_EVENT, [0; 3]); }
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
        w::CTL_CLAIM_BUTTON => { DESKTOP_PD.store(caller, Ordering::Release); BUTTON_SENSORS.claim_button(); [w::OK, 0, 0, 0, 0] }
        w::CTL_SLEEP if value > 1 => [w::INVALID, 0, 0, 0, 0],
        w::CTL_SLEEP => {
            // Suspend to idle (`CTL_SLEEP`): the desktop is dark and waits for the lid or the button.
            if !PROFILE_STATE.set_sleeping(value == 1) { return [w::OK, 0, 0, 0, 0]; }
            profile_apply_local();
            // Devices go down before the firmware's sleep entry and come back after its exit.
            if value == 1 { crate::pci_power::tell_drivers(true); }
            // Without the ACPI service the desktop still sleeps (dark, energy preferred).
            let queued = queue_control(word)[0] == w::OK;
            serial_println!("[acpi.sleep] enter={} firmware_told={}", value, queued as u8);
            // Idle entries per state since boot ([hlt, then MWAIT states by latency]).
            let (usage, n) = idle_usage();
            serial_println!("[acpi.idle.usage] states={} entries={:?}", n, &usage[..=n]);
            if value == 0 { crate::pci_power::tell_drivers(false); }
            [w::OK, 0, 0, 0, 0]
        }
        w::CTL_CHARGE if !w::charge_value_ok(value) => [w::INVALID, 0, 0, 0, 0],
        w::CTL_THERMAL_PROFILE if value > w::THERMAL_GMODE => [w::INVALID, 0, 0, 0, 0],
        w::CTL_BRIGHTNESS_STEP | w::CTL_BRIGHTNESS_SET | w::CTL_CHARGE | w::CTL_THERMAL_PROFILE..=w::CTL_DGPU_USE => queue_control(word),
        _ => [w::INVALID, 0, 0, 0, 0],
    }
}
/// Hands a desktop request to the ACPI service (it drains them with `FW_CONTROL`).
fn queue_control(word: u64) -> [u64; 5] {
    if FIRMWARE_PD.load(Ordering::Acquire) == 0 { return [w::UNAVAILABLE, 0, 0, 0, 0]; }
    if CONTROL_QUEUE.lock().push(word) { [w::OK, 0, 0, 0, 0] } else { [w::BUSY, 0, 0, 0, 0] }
}
fn fw_control() -> [u64; 5] {
    CONTROL_QUEUE.lock().pop().map_or([w::UNAVAILABLE, 0, 0, 0, 0], |word| [w::OK, word, 0, 0, 0])
}
/// What the ACPI service reported that the kernel acts on: a critical battery or thermal
/// zone shuts the machine down cleanly (Files flushes first).
fn sensors_reported(words: [u64; 3]) {
    let s = w::Sensors::decode([w::OK, words[0], words[1], words[2], 0]).unwrap_or_default();
    if BUTTON_SENSORS.sensor_events_changed(words[1]) { wake_desktop(); }
    let Some(why) = rules::critical_shutdown_reason(s.thermal_critical, s.battery_critical) else { return };
    if !SHUTDOWN.is_idle() { return; }
    serial_println!("[acpi.power.critical] reason={} percent={} temperature_dk={} trip_dk={}", why,
        s.battery_percent.map_or(-1, |p| p as i32), s.hottest_decikelvin.map_or(0, |t| t), s.critical_decikelvin.map_or(0, |t| t as u32));
    begin(w::OFF, why);
}

// ── The Power capability (syscall 84) ──────────────────────────────────────

pub fn invoke(pd: &crate::capability::ProtectionDomain, slot: u64, op: u64, arg: u64, arg2: u64, arg3: u64) -> [u64; 5] {
    let denied = [w::DENIED, 0, 0, 0, 0];
    let Some(slot) = crate::capability_slot::decode_capability_slot(slot) else { return denied };
    let Some(crate::capability::CapabilityData::Power(grant)) = pd.find_capability(slot).map(|c| c.data) else { return denied };
    if grant.holder_pd != pd.id { return denied; }
    let has = |right: u8| grant.rights & right != 0;
    match op {
        w::INFO => INFO.lock().encode(),
        w::RESTART if has(w::RESTART_ONLY) && !has(w::REQUEST) => if begin(op, "spindle") { [w::OK, 0, 0, 0, 0] } else { [w::BUSY, 0, 0, 0, 0] },
        w::OFF | w::RESTART if has(w::REQUEST) => {
            let info = INFO.lock().flags;
            if op == w::OFF && info & w::CAN_OFF == 0 { return [w::UNAVAILABLE, 0, 0, 0, 0]; }
            if begin(op, "shell") { [w::OK, 0, 0, 0, 0] } else { [w::BUSY, 0, 0, 0, 0] }
        }
        w::READY if has(w::FLUSH) => {
            if pd.id != FLUSHER.load(Ordering::Acquire) || !SHUTDOWN.mark_ready(arg != 0) { return [w::INVALID, 0, 0, 0, 0]; }
            poll();
            [w::OK, 0, 0, 0, 0]
        }
        w::SENSORS if has(w::SENSE) || has(w::REQUEST) => read_sensors(has(w::REQUEST)),
        w::CONTROL if has(w::REQUEST) || (has(w::PROFILE) && matches!(arg & 0xFF, w::CTL_PROFILE | w::CTL_THERMAL_PROFILE..=w::CTL_DGPU_USE)) => control(pd.id, arg),
        w::FW_CONTROL if has(w::FIRMWARE) => fw_control(),
        w::FW_TABLE if has(w::FIRMWARE) => fw_table(arg, arg2),
        w::FW_IO if has(w::FIRMWARE) => fw_io(arg, arg2),
        w::FW_MEM if has(w::FIRMWARE) => fw_mem(arg, arg2, arg3),
        w::FW_PCI if has(w::FIRMWARE) => fw_pci(arg, arg2, arg3),
        w::FW_INVENTORY if has(w::FIRMWARE) => fw_inventory(arg, arg2, arg3),
        w::FW_IDLE if has(w::FIRMWARE) => fw_idle(arg),
        w::FW_DGPU if has(w::FIRMWARE) => super::dgpu::firmware_op(arg, arg2, arg3),
        w::FW_HOTPLUG if has(w::FIRMWARE) => crate::hotplug::port(arg).map_or([w::INVALID, 0, 0, 0, 0], |p| [w::OK, p as u64, 0, 0, 0]),
        w::FW_SENSORS if has(w::FIRMWARE) => {
            let first = SENSOR_WORDS.lock().replace([arg, arg2, arg3]).is_none();
            if first { serial_println!("[acpi.firmware.sensors] first=1 words={:#x},{:#x},{:#x}", arg, arg2, arg3); }
            sensors_reported([arg, arg2, arg3]);
            [w::OK, 0, 0, 0, 0]
        }
        w::OFF | w::RESTART | w::READY | w::SENSORS | w::CONTROL => denied,
        w::FW_TABLE | w::FW_IO | w::FW_MEM | w::FW_PCI | w::FW_INVENTORY | w::FW_IDLE | w::FW_SENSORS | w::FW_DGPU | w::FW_CONTROL | w::FW_HOTPLUG => denied,
        _ => [w::INVALID, 0, 0, 0, 0],
    }
}
