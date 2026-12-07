// SPDX-License-Identifier: GPL-3.0-only
//! DMA isolation through the IOMMU (Intel VT-d and AMD-Vi).
//!
//! Each driver service that holds a device lease gets a DMA domain of its own.
//! Its devices reach exactly: the service's BOOT DMA pool (at its physical
//! address, so drivers keep programming the addresses they always did), the
//! firmware-reserved memory (RMRR) of those devices, and whatever the service
//! lends later through syscall 90. Every other device on a translated unit,
//! leased or not, cannot reach memory at all. Stray DMA becomes a logged
//! fault instead of a write into someone else's memory.
//!
//! BOOT builds every table and the lending window's page tables before the
//! capability graph is sealed; at runtime lending only fills prepared leaves.
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use sex_iommu::amdvi;
use sex_iommu::dmar::Dmar;
use sex_iommu::ivrs::Ivrs;
use sex_iommu::table::{Format, Frames, Table, READ, WRITE};
use sex_iommu::vtd::{self, Cap, Ecap};
use sex_iommu::window::{self, Window};
use sex_iommu::{Bdf, Fault, PAGE};
use sex_kernel_rules::iommu_rules::{
    self as rules, DeviceEntry, DeviceTable, FrameBump, LoanBook, LoanRecord, OfferTable,
    ReservedRange, UnitHw, UnitIo, UnitState, Vendor,
};
use sex_pdx::dma_lend as abi;
use spin::Mutex;

use crate::capability::CapabilityData;
use crate::{boot_cmdline, boot_option, serial_println};

/// Physical RSDP, recorded by early boot.
pub static RSDP: AtomicU64 = AtomicU64::new(0);
static TICKS: AtomicU32 = AtomicU32::new(0);
static FAULTS_LOGGED: AtomicU32 = AtomicU32::new(0);
/// 32768 pages: the 128 MiB lending window of each domain.
const WINDOW_WORDS: usize = (abi::WINDOW_BYTES / PAGE / 64) as usize;

fn vendor_format(vendor: Vendor) -> Format {
    match vendor {
        Vendor::Intel => Format::Vtd,
        Vendor::Amd => Format::AmdVi,
    }
}

struct UnitMmio {
    va: u64,
    hhdm: u64,
}

impl UnitIo for UnitMmio {
    fn r32(&self, off: usize) -> u32 { unsafe { core::ptr::read_volatile((self.va + off as u64) as *const u32) } }
    fn w32(&self, off: usize, v: u32) { unsafe { core::ptr::write_volatile((self.va + off as u64) as *mut u32, v) } }
    fn r64(&self, off: usize) -> u64 { unsafe { core::ptr::read_volatile((self.va + off as u64) as *const u64) } }
    fn w64(&self, off: usize, v: u64) { unsafe { core::ptr::write_volatile((self.va + off as u64) as *mut u64, v) } }
    fn mem_r64(&self, pa: u64) -> u64 { unsafe { core::ptr::read_volatile((self.hhdm + pa) as *const u64) } }
    fn mem_w64(&self, pa: u64, v: u64) { unsafe { core::ptr::write_volatile((self.hhdm + pa) as *mut u64, v) } }
    fn fence(&self) { core::sync::atomic::fence(Ordering::SeqCst); }
}

struct Unit {
    phys: u64,
    io: UnitMmio,
    state: UnitState,
}

struct Domain {
    pd: u32,
    did: u16,
    table: Table,
    window: Window<WINDOW_WORDS>,
    loans: LoanBook,
    faults: u64,
    /// Every unit translating this service's devices is on. Only then do
    /// device addresses from loans mean anything; otherwise LEND is refused.
    active: bool,
    /// Pages whose IOTLB flush did not complete: never handed out again.
    stuck: u64,
}

struct State {
    vendor: Vendor,
    units: Vec<Unit>,
    domains: Vec<Domain>,
    devices: DeviceTable,
    levels: u8,
    frames: KernelFrames,
    /// Next free domain id (services, firmware-reserved devices, self-test).
    next_did: u16,
    /// The page a client loan points at once its program ended (`end_client`).
    sink: u64,
    /// (program, address, bytes) a program offered for one direct read (OP_OFFER).
    offers: OfferTable,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Table frames come from one BOOT reservation, sized for the domains found.
struct KernelFrames { hhdm: u64, coherent: bool, bump: FrameBump }

impl Frames for KernelFrames {
    fn alloc(&mut self) -> Option<u64> {
        // Tables are BOOT memory; the runtime path only fills prepared leaves.
        if crate::ipc::BOOT_PHASE.load(Ordering::Acquire) != crate::ipc::BootPhase::RegistryBuild as u8 {
            return None;
        }
        self.bump.alloc(PAGE)
    }
    fn read(&self, table: u64, index: usize) -> u64 {
        unsafe { core::ptr::read_volatile((self.hhdm + FrameBump::entry_pa(table, index)) as *const u64) }
    }
    fn write(&mut self, table: u64, index: usize, value: u64) {
        let p = (self.hhdm + FrameBump::entry_pa(table, index)) as *mut u64;
        unsafe { core::ptr::write_volatile(p, value); }
        if !self.coherent { flush(p as *const u8); }
    }
}

impl rules::TableFrames for KernelFrames {
    fn alloc_frame(&mut self) -> Option<u64> { self.alloc() }
    fn write_entry(&mut self, table: u64, index: usize, value: u64) { self.write(table, index, value); }
}

fn flush(p: *const u8) {
    unsafe { core::arch::x86_64::_mm_clflush(p); core::arch::x86_64::_mm_mfence(); }
}

impl Unit {
    /// Point `bdf` at a domain's page table, or at nothing. Takes effect at
    /// once on a running unit; at BOOT the enable step flushes everything.
    fn attach(&mut self, frames: &mut KernelFrames, bdf: Bdf, entry: Option<(u64, u16)>, levels: u8) -> bool {
        self.state.attach(&self.io, frames, bdf.sid(), entry, levels)
    }

    /// Forget cached translations of one domain; false if the unit did not confirm.
    fn invalidate_domain(&mut self, did: u16) -> bool {
        self.state.invalidate_domain(&self.io, did)
    }

    /// Does a new mapping need a flush (the unit may cache "not present")?
    fn flush_after_map(&self) -> bool {
        self.state.flush_after_map()
    }

    /// Program the root of translation and turn translation on.
    fn enable(&mut self, max_bus: u8, dids: u16) -> (bool, usize) {
        self.state.enable(&self.io, max_bus, dids)
    }

    fn take_faults(&mut self, out: &mut Vec<Fault>) {
        let is_vtd = matches!(self.state.hw, UnitHw::Vtd { .. });
        self.state.take_raw_faults(&self.io, &mut |lo, hi| {
            let fault = if is_vtd { vtd::decode_fault(lo, hi) } else { amdvi::decode_event(lo, hi) };
            if let Some(f) = fault { out.push(f); }
        });
    }
}

pub(crate) fn find_table(signature: &[u8; 4]) -> Option<&'static [u8]> {
    let rsdp = RSDP.load(Ordering::Acquire);
    if rsdp == 0 { return None; }
    let hhdm = crate::HHDM_REQUEST.response()?.offset;
    let read = |pa: u64, len: usize| unsafe { core::slice::from_raw_parts((hhdm + pa) as *const u8, len) };
    let (sdt, wide) = rules::rsdp_sdt_address(read(rsdp, 36))?;
    let len = rules::sdt_length(read(sdt, 8))?;
    let entries = read(sdt, len.max(36));
    let step = if wide { 8 } else { 4 };
    for e in entries[36..].chunks_exact(step) {
        let pa = rules::sdt_entry_address(e, wide)?;
        if let Some(n) = rules::table_matches_signature(read(pa, 8), signature) {
            let table = read(pa, n);
            return sex_iommu::checksum_ok(table).then_some(table);
        }
    }
    None
}

fn map_registers(phys: u64, bytes: u64) -> u64 {
    use x86_64::structures::paging::PageTableFlags as F;
    let va = crate::memory::va_allocator::allocate_va(bytes as usize).expect("IOMMU_REGISTER_VA");
    crate::memory::manager::GLOBAL_VAS.lock().as_mut().expect("IOMMU_REGISTER_VAS")
        .map_physical_range(x86_64::VirtAddr::new(va), phys, bytes,
            F::PRESENT | F::WRITABLE | F::NO_CACHE | F::WRITE_THROUGH | F::NO_EXECUTE, 0)
        .expect("IOMMU_REGISTER_MAP");
    va
}

/// A bridge's (secondary, subordinate) bus numbers.
fn secondary_bus(b: Bdf) -> Option<(u8, u8)> {
    let header = unsafe { crate::hal::pci::pci_config_read(b.bus, b.dev, b.func, 0x0c) };
    let buses = unsafe { crate::hal::pci::pci_config_read(b.bus, b.dev, b.func, 0x18) };
    rules::decode_bridge_buses(header, buses)
}

fn fmt(b: Bdf) -> (u8, u8, u8) { (b.bus, b.dev, b.func) }

/// Who leases what: every device lease with registers, and every BOOT DMA pool.
fn leases() -> (Vec<(Bdf, u32)>, Vec<(u32, u64, u64)>) {
    let (mut devices, mut pools) = (Vec::new(), Vec::new());
    for id in 1..crate::ipc::MAX_DOMAINS as u32 {
        let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(id) else { continue };
        for slot in 1..=1024u32 {
            match pd.find_capability(slot).map(|c| c.data) {
                Some(CapabilityData::Pci(d)) if d.bar0_view.is_some() =>
                    devices.push((Bdf::new(d.bus, d.dev, d.func), id)),
                Some(CapabilityData::Region(g)) => if let Some(base) = g.dma_base {
                    pools.push((id, base, g.length));
                },
                _ => {}
            }
        }
    }
    (devices, pools)
}

/// What the firmware tables say: units, which unit translates a device, reserved memory.
enum Firmware { Intel(Dmar<'static>), Amd(Ivrs<'static>) }

impl Firmware {
    fn find() -> Result<Self, &'static str> {
        if let Some(t) = find_table(sex_iommu::dmar::SIGNATURE) {
            return Dmar::parse(t).map(Firmware::Intel).map_err(|_| "dmar_malformed");
        }
        match find_table(sex_iommu::ivrs::SIGNATURE) {
            Some(t) => Ivrs::parse(t).map(Firmware::Amd).map_err(|_| "ivrs_malformed"),
            None => Err("no_dmar_or_ivrs"),
        }
    }

    /// Register base of the unit translating `bdf`.
    fn unit_base(&self, bdf: Bdf) -> Option<u64> {
        match self {
            Firmware::Intel(d) => d.unit_for(0, bdf, &secondary_bus).map(|u| u.register_base),
            Firmware::Amd(i) => i.unit_for(bdf.sid()).map(|u| u.register_base),
        }
    }

    /// The requester id a device's DMA arrives with, if firmware says it differs.
    fn alias(&self, bdf: Bdf) -> Option<Bdf> {
        match self {
            Firmware::Intel(_) => None,
            Firmware::Amd(i) => i.unit_for(bdf.sid())?.alias(bdf.sid()).map(Bdf::from_sid).filter(|a| *a != bdf),
        }
    }

    fn reserved(&self) -> Vec<ReservedRange> {
        let mut out = Vec::new();
        match self {
            Firmware::Intel(d) => for r in d.reserved() {
                let Some((start, end)) = r.span() else { continue };
                for t in r.scopes().filter_map(|s| s.resolve(&secondary_bus)) {
                    out.push(ReservedRange { start, end, first_sid: t.sid(), last_sid: t.sid(), rights: READ | WRITE });
                }
            },
            Firmware::Amd(i) => for r in i.reserved() {
                let rights = if r.read { READ } else { 0 } | if r.write { WRITE } else { 0 };
                if rights != 0 { out.push(ReservedRange { start: r.start, end: r.end, first_sid: r.first, last_sid: r.last, rights }); }
            },
        }
        out
    }
}

fn unit_index(units: &[Unit], firmware: &Firmware, bdf: Bdf) -> Option<usize> {
    let base = firmware.unit_base(bdf)?;
    units.iter().position(|u| u.phys == base)
}

/// Read and map every unit the firmware lists; None (after logging) when none is usable.
fn find_units(firmware: &Firmware, hhdm: u64) -> Option<(Vec<Unit>, rules::UnitParams)> {
    let mut units = Vec::new();
    match firmware {
        Firmware::Intel(dmar) => {
            let (mut sagaws, mut domains, mut coherents) = (Vec::new(), Vec::new(), Vec::new());
            for d in dmar.units() {
                if d.segment != 0 { serial_println!("[iommu.unit.skip] base={:#x} segment={} reason=segment", d.register_base, d.segment); continue; }
                let va = map_registers(d.register_base, d.register_bytes.max(PAGE));
                let io = UnitMmio { va, hhdm };
                let (cap, ecap) = (Cap(io.r64(vtd::CAP)), Ecap(io.r64(vtd::ECAP)));
                sagaws.push(cap.sagaw());
                domains.push(cap.domains());
                coherents.push(ecap.coherent());
                serial_println!("[iommu.unit] index={} vendor=intel base={:#x} version={:#x} include_all={} sagaw={:#x} mgaw={} domains={} coherent={} pass_through={} queued_invalidation={} interrupt_remap={} caching_mode={} firmware_te={}",
                    units.len(), d.register_base, io.r32(vtd::VER), d.include_all as u8, cap.sagaw(), cap.mgaw(), cap.domains(),
                    ecap.coherent() as u8, ecap.pass_through() as u8, ecap.queued_invalidation() as u8,
                    ecap.interrupt_remapping() as u8, cap.caching_mode() as u8, (io.r32(vtd::GSTS) & vtd::TE != 0) as u8);
                units.push(Unit { phys: d.register_base, io, state: UnitState::vtd(cap.0, ecap.0) });
            }
            let Some(params) = rules::select_vtd_params(&sagaws, &domains, &coherents) else {
                serial_println!("[iommu.absent] vendor=intel reason=no_usable_unit units={} translation=off dma=boot_pools", units.len());
                return None;
            };
            Some((units, params))
        }
        Firmware::Amd(ivrs) => {
            for d in ivrs.units() {
                if d.segment != 0 { serial_println!("[iommu.unit.skip] base={:#x} segment={} reason=segment", d.register_base, d.segment); continue; }
                let va = map_registers(d.register_base, 0x4000);
                let io = UnitMmio { va, hhdm };
                let features = io.r64(amdvi::EXTENDED_FEATURES);
                serial_println!("[iommu.unit] index={} vendor=amd base={:#x} ivhd={:#x} device={:04x} features={:#x} invalidate_all={} va_bits={} firmware_on={}",
                    units.len(), d.register_base, d.kind, d.device_id, features, (features & amdvi::FEATURE_INVALIDATE_ALL != 0) as u8,
                    ivrs.virtual_address_bits(), (io.r64(amdvi::CONTROL) & amdvi::CONTROL_IOMMU) as u8);
                units.push(Unit { phys: d.register_base, io, state: UnitState::amd(features) });
            }
            // Host page tables: 4 levels (48-bit device addresses) unless the table says fewer bits.
            let Some(params) = rules::select_amd_params(ivrs.virtual_address_bits(), units.len()) else {
                serial_println!("[iommu.absent] vendor=amd reason=no_usable_unit translation=off dma=boot_pools");
                return None;
            };
            Some((units, params))
        }
    }
}

/// BOOT, after every lease and DMA pool exists and before the seal.
pub fn init_boot() {
    // A way out on a machine whose firmware tables or IOMMU misbehave: the
    // "without DMA protection" boot entry. Drivers then keep their pools.
    let cmdline = boot_cmdline();
    if !cmdline.is_empty() { serial_println!("[iommu.boot_options] cmdline=\"{}\"", cmdline); }
    if boot_option("iommu=off") {
        serial_println!("[iommu.absent] reason=boot_option_iommu_off translation=off dma=boot_pools");
        return;
    }
    if crate::safe_start() {
        serial_println!("[iommu.absent] reason=safe_start translation=off dma=boot_pools");
        return;
    }
    let firmware = match Firmware::find() {
        Ok(f) => f,
        Err(reason) => { serial_println!("[iommu.absent] reason={} translation=off dma=boot_pools", reason); return; }
    };
    let vendor = match firmware { Firmware::Intel(_) => Vendor::Intel, Firmware::Amd(_) => Vendor::Amd };
    let hhdm = crate::HHDM_REQUEST.response().expect("IOMMU_HHDM").offset;
    let Some((mut units, params)) = find_units(&firmware, hhdm) else { return };
    let (levels, max_did, coherent) = (params.levels, params.max_did, params.coherent);
    let format = vendor_format(vendor);
    let (leased, pools) = leases();
    let leased_sids: Vec<(u16, u32)> = leased.iter().map(|&(b, pd)| (b.sid(), pd)).collect();
    let reserved = firmware.reserved();
    let pci = crate::hal::pci::enumerate_bus();
    let present_sids: Vec<u16> = pci.iter().map(|d| Bdf::new(d.bus, d.dev, d.func).sid()).collect();
    let max_bus = pci.iter().map(|d| d.bus).max().unwrap_or(0);
    let vmd_sids: Vec<u16> = pci.iter()
        .filter(|d| sex_hwdb::is_vmd(crate::devmgr::id(d)))
        .map(|d| Bdf::new(d.bus, d.dev, d.func).sid()).collect();
    // Upper bound on 4 KiB page-table frames for units, leased services, firmware RMRRs, and self-test.
    let count = rules::estimate_boot_table_frames(units.len(), &leased_sids, &pools, &reserved, &present_sids, abi::WINDOW_BYTES);
    let base = crate::boot_memory::backing(count * PAGE);
    let mut frames = KernelFrames { hhdm, coherent, bump: FrameBump::new(base, count) };
    if vendor == Vendor::Amd {
        // One device table for the segment, every entry blocked until a lease says otherwise.
        let devices = crate::boot_memory::backing(amdvi::DEVICE_TABLE_BYTES);
        let blocked = frames.alloc().expect("IOMMU_BLOCKED_TABLE");
        let entry = amdvi::dte(Some(blocked), levels, 0);
        for sid in 0..rules::amd_dte_count(amdvi::DEVICE_TABLE_BYTES) {
            let dte = (hhdm + devices + rules::amd_dte_offset(sid as u16)) as *mut u64;
            for (w, v) in entry.iter().enumerate() { unsafe { core::ptr::write_volatile(dte.add(w), *v); } }
        }
        for u in units.iter_mut() {
            let commands = crate::boot_memory::backing(2 * PAGE);
            let events = crate::boot_memory::backing(PAGE);
            if let UnitHw::Amd { devices: d, blocked: b, commands: c, events: e, .. } = &mut u.state.hw { (*d, *b, *c, *e) = (devices, blocked, commands, events); }
        }
    } else {
        for u in units.iter_mut() {
            let table = frames.alloc().expect("IOMMU_ROOT");
            if let UnitHw::Vtd { root, .. } = &mut u.state.hw { *root = table; }
        }
    }
    let mut state = State {
        vendor, units, domains: Vec::new(), devices: DeviceTable::new(),
        levels, frames, next_did: 1, sink: 0, offers: OfferTable::new(),
    };

    // One domain per service with at least one translated device.
    // A drive behind Intel VMD ("RAID On") is not on the real bus: its DMA
    // arrives with the VMD endpoint's requester id, so that id joins the domain.
    let plan = rules::plan_boot(
        &leased_sids,
        &pools,
        &reserved,
        &present_sids,
        &vmd_sids,
        max_did,
        |sid| unit_index(&state.units, &firmware, Bdf::from_sid(sid)),
        |sid| firmware.alias(Bdf::from_sid(sid)).map(|a| a.sid()),
    );
    state.next_did = plan.next_did;
    for ev in &plan.events {
        match *ev {
            rules::BootPlanEvent::NoUnit { sid, pd } => {
                let (b, d, f) = fmt(Bdf::from_sid(sid));
                serial_println!("[iommu.device] {:02x}:{:02x}.{} pd={} unit=none translation=off", b, d, f, pd);
            }
            rules::BootPlanEvent::DomainSkipped { pd } => {
                serial_println!("[iommu.domain.skip] pd={} reason=domain_ids", pd);
            }
            rules::BootPlanEvent::SharedRequester { sid, pd, kept_pd } => {
                let (b, d, f) = fmt(Bdf::from_sid(sid));
                serial_println!("[iommu.device.shared] {:02x}:{:02x}.{} pd={} kept_pd={} reason=one_requester_id_one_domain", b, d, f, pd, kept_pd);
            }
            rules::BootPlanEvent::FirmwareDomainSkipped => {
                serial_println!("[iommu.domain.skip] firmware_device reason=domain_ids");
            }
        }
    }
    for dom in &plan.domains {
        let table = Table::new(&mut state.frames, levels, format).expect("IOMMU_DOMAIN_TABLE");
        let mut busy: Vec<(u64, u64)> = Vec::new();
        for &(base, length) in &dom.pools {
            table.map_range(&mut state.frames, base, base, length, READ | WRITE).expect("IOMMU_POOL_MAP");
            busy.push((base, base + length));
            serial_println!("[iommu.domain.pool] pd={} did={} base={:#x} bytes={} identity=1", dom.pd, dom.did, base, length);
        }
        for &(start, length, rights) in &dom.reserved {
            if table.map_range(&mut state.frames, start, start, length, rights).is_ok() {
                busy.push((start, start + length));
                serial_println!("[iommu.domain.reserved] pd={} did={} base={:#x} bytes={}", dom.pd, dom.did, start, length);
            }
        }
        let limit = table.limit();
        let base = window::place(&busy, abi::WINDOW_BYTES, 1 << 30, 1 << 30, limit.min(1 << 32))
            .or_else(|| window::place(&busy, abi::WINDOW_BYTES, 1 << 30, 1 << 32, limit))
            .expect("IOMMU_WINDOW_PLACE");
        table.prepare(&mut state.frames, base, abi::WINDOW_BYTES).expect("IOMMU_WINDOW_TABLES");
        serial_println!("[iommu.domain] pd={} did={} levels={} lend_window={:#x} lend_bytes={}", dom.pd, dom.did, levels, base, abi::WINDOW_BYTES);
        state.domains.push(Domain { pd: dom.pd, did: dom.did, table, window: Window::new(base), loans: LoanBook::new(), faults: 0, active: false, stuck: 0 });
    }
    for att in &plan.attachments {
        let root = state.domains.iter().find(|x| x.pd == att.pd).expect("IOMMU_PLANNED_DOMAIN").table.root;
        let source = Bdf::from_sid(att.sid);
        assert!(state.units[att.unit].attach(&mut state.frames, source, Some((root, att.did)), levels), "IOMMU_CONTEXT");
        state.devices.push(DeviceEntry { sid: att.sid, pd: att.pd, unit: att.unit });
        let (b, d, f) = fmt(source);
        serial_println!("[iommu.device] {:02x}:{:02x}.{} pd={} did={} unit={} translation=domain{}", b, d, f, att.pd, att.did, att.unit, att.kind.log_suffix());
    }

    // Reserved memory of devices nobody leased stays reachable by them alone:
    // each such device gets its own domain holding only its own reserved memory.
    for fw in &plan.firmware_domains {
        let target = Bdf::from_sid(fw.sid);
        let table = Table::new(&mut state.frames, levels, format).expect("IOMMU_FIRMWARE_TABLE");
        for &(start, length, rights) in &fw.ranges {
            let _ = table.map_range(&mut state.frames, start, start, length, rights);
            state.units[fw.unit].attach(&mut state.frames, target, Some((table.root, fw.did)), levels);
            state.devices.push_if_absent(DeviceEntry { sid: fw.sid, pd: 0, unit: fw.unit });
            let (b, d, fu) = fmt(target);
            serial_println!("[iommu.device] {:02x}:{:02x}.{} pd=0 did={} translation=firmware_reserved base={:#x} bytes={}", b, d, fu, fw.did, start, length);
        }
    }

    // Turn on the units that translate something; leave the rest as firmware set them.
    let mut enabled = 0;
    let dids = state.next_did;
    for i in 0..state.units.len() {
        let u = &mut state.units[i];
        if !state.devices.unit_has_devices(i) {
            serial_println!("[iommu.unit.idle] index={} base={:#x} translation=off reason=no_leased_devices", i, u.phys);
            continue;
        }
        let (ok, stale) = u.enable(max_bus, dids);
        if ok { enabled += 1; }
        serial_println!("[iommu.unit.enable] index={} base={:#x} translation={} stale_faults={}", i, u.phys, if ok { "on" } else { "failed" }, stale);
    }
    for dom in state.domains.iter_mut() {
        let pd = dom.pd;
        dom.active = state.devices.domain_units_all_enabled(pd, |u| state.units[u].state.enabled);
        if !dom.active { serial_println!("[iommu.domain.inactive] pd={} did={} lending=refused reason=unit_not_enabled", pd, dom.did); }
    }
    serial_println!("[iommu.enabled] vendor={} units={} enabled={} domains={} devices={} levels={} coherent={} table_frames={}/{} unleased=blocked lend_syscall={}",
        vendor.name(), state.units.len(), enabled, state.domains.len(), state.devices.len(), state.levels, state.frames.coherent as u8,
        state.frames.bump.next, state.frames.bump.count, abi::SYS_DMA);
    *STATE.lock() = Some(state);
    if enabled > 0 { crate::iommu_selftest::run(); }
}

/// From the timer with IF masked: log and attribute faults, rate-limited.
pub fn poll() {
    if !rules::should_poll(TICKS.fetch_add(1, Ordering::Relaxed)) { return; }
    let Some(mut guard) = STATE.try_lock() else { return };
    let Some(state) = guard.as_mut() else { return };
    drain_faults(state);
}

fn drain_faults(state: &mut State) -> usize {
    let mut faults = Vec::new();
    for u in state.units.iter_mut().filter(|u| u.state.enabled) { u.take_faults(&mut faults); }
    for f in &faults {
        let owner = state.devices.owner_of(f.source.sid());
        if let Some(dom) = state.domains.iter_mut().find(|d| d.pd == owner && owner != 0) { dom.faults += 1; }
        if rules::should_log_fault(FAULTS_LOGGED.fetch_add(1, Ordering::Relaxed)) {
            let (b, d, fu) = fmt(f.source);
            serial_println!("[iommu.fault] device={:02x}:{:02x}.{} owner_pd={} address={:#x} access={} reason={:#x} {} blocked=1",
                b, d, fu, owner, f.address, if f.write { "write" } else { "read" }, f.reason, f.reason_text());
        }
    }
    faults.len()
}

/// Syscall 90: lend memory a service holds to its own devices, or end a loan.
pub fn call(pd: &crate::capability::ProtectionDomain, op: u64, a: u64, b: u64, c: u64, d: u64) -> [u64; 5] {
    let deny = rules::reply_err(abi::DENIED);
    if op == abi::OP_OFFER { return offer(pd, a, b, c | d); }
    if op == abi::OP_LEND_CLIENT { return lend_client(pd, a, b as u32, c, d); }
    let mut guard = STATE.lock();
    let state = guard.as_mut();
    let domain = state.as_ref().and_then(|s| s.domains.iter().position(|x| x.pd == pd.id));
    match op {
        abi::OP_INFO => {
            if a | b | c | d != 0 { return deny; }
            match (state, domain) {
                (Some(s), Some(i)) if s.domains[i].active => {
                    let x = &s.domains[i];
                    [0, 1, x.did as u64, x.faults, x.window.pages_used()]
                }
                _ => [0, 0, 0, 0, 0],
            }
        }
        abi::OP_LEND => {
            let (Some(s), Some(i)) = (state, domain) else { return rules::reply_err(abi::NO_IOMMU) };
            if !s.domains[i].active { return rules::reply_err(abi::NO_IOMMU); }
            lend(s, i, pd, a, b, c, d)
        }
        abi::OP_RETURN_CLIENT => {
            let (Some(s), Some(driver)) = (state, driver_of(pd, a)) else { return deny };
            let Some(i) = s.domains.iter().position(|x| x.pd == driver) else { return deny };
            if b == 0 || c | d != 0 || !s.domains[i].loans.has_lender_loan(b, pd.id) { return deny; }
            rules::reply_end_loan(end_loan(s, i, b), abi::UNCERTAIN, abi::DENIED)
        }
        abi::OP_RETURN => {
            let (Some(s), Some(i)) = (state, domain) else { return rules::reply_err(abi::NO_IOMMU) };
            if b | c | d != 0 { return deny; }
            rules::reply_end_loan(end_loan(s, i, a), abi::UNCERTAIN, abi::DENIED)
        }
        _ => deny,
    }
}

fn lend(s: &mut State, i: usize, pd: &crate::capability::ProtectionDomain, slot: u64, offset: u64, length: u64, access: u64) -> [u64; 5] {
    use sex_pdx::memory_region as m;
    let deny = rules::reply_err(abi::DENIED);
    let Some(pages) = rules::validate_lend_args(offset, length, access, PAGE, abi::WINDOW_BYTES, abi::DEVICE_READ, abi::DEVICE_WRITE) else { return deny };
    let Some(slot) = crate::capability_slot::decode_capability_slot(slot) else { return deny };
    let Some(CapabilityData::Region(grant)) = pd.find_capability(slot).map(|c| c.data) else { return deny };
    // The device gets no more than the service: reading needs READ, writing WRITE.
    let need_write = access & abi::DEVICE_WRITE != 0;
    let rights = m::QUERY_VIEW | m::READ | if need_write { m::WRITE } else { 0 };
    let Ok(view) = m::resolve_view(Some(&grant), m::ViewRequest { offset, length, rights }) else { return deny };
    if s.domains[i].loans.len() >= abi::MAX_LOANS { return rules::reply_err(abi::EXHAUSTED); }
    // Every page must be mapped for this service now; collect the frames first.
    let mut frames = Vec::with_capacity(pages as usize);
    for n in 0..pages {
        let Some(leaf) = crate::boot_memory::existing_leaf_address(view.virtual_address + n * PAGE) else { return deny };
        let pte = unsafe { core::ptr::read_volatile(leaf as *const u64) };
        let Some(frame) = rules::validate_lend_pte(pte, pd.pku_key, need_write) else { return deny };
        frames.push(frame);
    }
    let dom = &mut s.domains[i];
    let Some(address) = dom.window.take(pages) else { return rules::reply_err(abi::EXHAUSTED) };
    let r = rules::lend_access_to_table_rights(access, abi::DEVICE_READ, abi::DEVICE_WRITE, READ, WRITE);
    if rules::map_frames_atomic(
        &mut s.frames,
        address,
        &frames,
        PAGE,
        |f, iova, frame| dom.table.map(f, iova, frame, r, false),
        |f, iova| { dom.table.unmap(f, iova); },
    ).is_err() {
        dom.window.give(address, pages);
        return deny;
    }
    dom.loans.push(LoanRecord { address, pages, lender: 0, client: 0, frames: Vec::new() });
    // Units that cache not-present entries must forget them.
    let did = dom.did;
    for u in s.units.iter_mut().filter(|u| u.state.enabled && u.flush_after_map()) { u.invalidate_domain(did); }
    [0, address, pages, 0, 0]
}

/// Ok(pages) once no unit can still use the loan; Err(pages) when an IOTLB
/// flush did not complete: the device may still hold the old translation, so
/// its device addresses are never reused and the caller must not trust the memory.
fn end_loan(s: &mut State, i: usize, address: u64) -> Option<Result<u64, u64>> {
    let dom = &mut s.domains[i];
    let loan = dom.loans.take(address)?;
    for n in 0..loan.pages { dom.table.unmap(&mut s.frames, loan.address + n * PAGE); }
    let did = dom.did;
    let mut flushed = true;
    for u in s.units.iter_mut().filter(|u| u.state.enabled) { flushed &= u.invalidate_domain(did); }
    if !flushed {
        s.domains[i].stuck += loan.pages;
        serial_println!("[iommu.loan.uncertain] pd={} did={} device_address={:#x} pages={} reason=iotlb_flush_timeout window_kept=1",
            s.domains[i].pd, did, loan.address, loan.pages);
        return Some(Err(loan.pages));
    }
    s.domains[i].window.give(loan.address, loan.pages);
    Some(Ok(loan.pages))
}

/// OP_OFFER: any program, for its own memory: `bytes` at `va` the next direct read may
/// fill (replacing an earlier offer; 0 bytes withdraws it). Files can lend a program's
/// pages to a driver only within such an offer, once.
fn offer(pd: &crate::capability::ProtectionDomain, va: u64, bytes: u64, rest: u64) -> [u64; 5] {
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return rules::reply_err(abi::NO_IOMMU) };
    if !s.offers.replace(pd.id, va, bytes, rest, PAGE, abi::WINDOW_BYTES) {
        return rules::reply_err(abi::DENIED);
    }
    [0, 0, 0, 0, 0]
}

/// The driver behind region `slot` of the caller (Files' block buffer: SexDrive).
fn driver_of(pd: &crate::capability::ProtectionDomain, slot: u64) -> Option<u32> {
    let slot = crate::capability_slot::decode_capability_slot(slot)?;
    match pd.find_capability(slot)?.data { CapabilityData::Region(grant) => grant.peer_pd, _ => None }
}

/// OP_LEND_CLIENT: the caller (Files) lends `bytes` of `client`'s heap at `va` to the
/// devices of the driver it shares region `slot` with, so a read lands straight in the
/// program's memory. Only memory the client offered for it (OP_OFFER, used up here),
/// only pages `grow` gave the client, device-write only.
fn lend_client(pd: &crate::capability::ProtectionDomain, slot: u64, client: u32, va: u64, bytes: u64) -> [u64; 5] {
    let deny = rules::reply_err(abi::DENIED);
    let Some(pages) = rules::validate_lend_client_args(client, pd.id, va, bytes, PAGE, abi::WINDOW_BYTES) else { return deny };
    let Some(driver) = driver_of(pd, slot) else { return deny };
    {
        let mut guard = STATE.lock();
        let Some(s) = guard.as_mut() else { return rules::reply_err(abi::NO_IOMMU) };
        if !s.offers.consume(client, va, bytes) { return deny; }
    }
    let Some(owner) = crate::ipc::DOMAIN_REGISTRY.get(client) else { return deny };
    let mut frames = Vec::new();
    if frames.try_reserve(pages as usize).is_err() { return rules::reply_err(abi::EXHAUSTED); }
    // The program table stays held until the loan is recorded (`client_lent`, `end_client`).
    let lent = crate::app_resources::heap_frames(owner, va, pages as usize, true, &mut frames, |frames| {
        let mut guard = STATE.lock();
        let s = guard.as_mut().ok_or(abi::NO_IOMMU)?;
        let i = s.domains.iter().position(|x| x.pd == driver && x.active).ok_or(abi::NO_IOMMU)?;
        if s.domains[i].loans.len() >= abi::MAX_LOANS { return Err(abi::EXHAUSTED); }
        let dom = &mut s.domains[i];
        let address = dom.window.take(pages).ok_or(abi::EXHAUSTED)?;
        if rules::map_frames_atomic(
            &mut s.frames,
            address,
            frames,
            PAGE,
            |f, iova, frame| dom.table.map(f, iova, frame, WRITE, false),
            |f, iova| { dom.table.unmap(f, iova); },
        ).is_err() {
            dom.window.give(address, pages);
            return Err(abi::DENIED);
        }
        dom.loans.push(LoanRecord { address, pages, lender: pd.id, client, frames: frames.to_vec() });
        let did = dom.did;
        for u in s.units.iter_mut().filter(|u| u.state.enabled && u.flush_after_map()) { u.invalidate_domain(did); }
        Ok(address)
    });
    rules::reply_lend_client(lent, pages, abi::NO_IOMMU, abi::EXHAUSTED, abi::DENIED)
}

/// A frame of `pd`'s is lent to a device for a read (its pages must stay where they are).
pub fn client_lent(pd: u32, frame: u64) -> bool {
    let guard = STATE.lock();
    guard.as_ref().is_some_and(|s| s.domains.iter().any(|d| d.loans.client_frame_lent(pd, frame)))
}

/// `pd`'s run ended: a read into its memory may still be in flight, so the device
/// addresses it was lent now reach one spare page instead, until the lender returns
/// the loan; and loans `pd` made as a lender end.
pub fn end_client(pd: u32) {
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return };
    s.offers.clear_pd(pd);
    for i in 0..s.domains.len() {
        while let Some(address) = s.domains[i].loans.next_lender_loan(pd) {
            let _ = end_loan(s, i, address);
        }
        let mut moved = false;
        for n in s.domains[i].loans.client_loan_indices(pd) {
            if s.sink == 0 { let Some(f) = s.frames.alloc() else { continue }; s.sink = f; }
            let Some(loan) = s.domains[i].loans.get(n) else { continue };
            let (address, pages, sink) = (loan.address, loan.pages, s.sink);
            let dom = &mut s.domains[i];
            for k in 0..pages {
                dom.table.unmap(&mut s.frames, address + k * PAGE);
                let _ = dom.table.map(&mut s.frames, address + k * PAGE, sink, WRITE, false);
            }
            dom.loans.detach_client(n);
            moved = true;
        }
        let did = s.domains[i].did;
        if moved { for u in s.units.iter_mut().filter(|u| u.state.enabled) { u.invalidate_domain(did); } }
    }
}

/// A parked lease's function reaches no memory: its requester id points at nothing
/// until the lease is claimed again, when it points at its owner's domain as BOOT set it.
pub fn requester(pd: u32, at: (u8, u8, u8), attached: bool) -> bool {
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return true };
    let bdf = Bdf::new(at.0, at.1, at.2);
    let dom_entry = s.domains.iter().find(|d| d.pd == pd).map(|d| (d.table.root, d.did));
    match rules::plan_requester(&s.devices, bdf.sid(), pd, attached, dom_entry) {
        rules::RequesterAction::NotManaged => true,
        rules::RequesterAction::MissingDomain => false,
        rules::RequesterAction::Update { unit, entry } => {
            let levels = s.levels;
            s.units[unit].attach(&mut s.frames, bdf, entry, levels)
        }
    }
}

/// A restarted service's old loans end with its old run (after its devices are quiesced).
pub fn revoke(pd_id: u32) {
    // Loans it made for its clients (Files restarting) end too.
    end_client(pd_id);
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return };
    let Some(i) = s.domains.iter().position(|d| d.pd == pd_id) else { return };
    let mut ended = 0;
    while let Some(address) = s.domains[i].loans.first_address() {
        ended += match end_loan(s, i, address) { Some(Ok(p)) | Some(Err(p)) => p, None => 0 };
    }
    serial_println!("[iommu.loans.revoked] pd={} pages={}", pd_id, ended);
}

/// For the self-test: run `f` with the unit translating `bdf`, its frames and a fresh domain id.
pub(crate) fn with_unit<R>(bdf: Bdf, f: impl FnOnce(&mut TestAccess) -> R) -> Option<R> {
    let mut guard = STATE.lock();
    let s = guard.as_mut()?;
    let firmware = Firmware::find().ok()?;
    let unit = unit_index(&s.units, &firmware, bdf).filter(|&u| s.units[u].state.enabled)?;
    let did = s.next_did;
    let mut access = TestAccess { state: s, unit, did };
    Some(f(&mut access))
}

pub(crate) struct TestAccess<'a> { state: &'a mut State, unit: usize, did: u16 }

impl TestAccess<'_> {
    pub fn table(&mut self) -> Option<Table> { Table::new(&mut self.state.frames, self.state.levels, vendor_format(self.state.vendor)) }
    pub fn map(&mut self, t: &Table, iova: u64, frame: u64, rights: u8) -> bool { t.map(&mut self.state.frames, iova, frame, rights, true).is_ok() }
    pub fn attach(&mut self, bdf: Bdf, t: Option<&Table>) -> bool {
        let levels = self.state.levels;
        let entry = t.map(|t| (t.root, self.did));
        let u = &mut self.state.units[self.unit];
        u.attach(&mut self.state.frames, bdf, entry, levels) && (entry.is_none() || u.invalidate_domain(self.did))
    }
    /// Does this unit log every blocked DMA? QEMU's AMD-Vi model blocks
    /// without logging (empty entries, read-only pages), so there only the
    /// data proves isolation; real AMD hardware logs IO_PAGE_FAULT events.
    pub fn logs_every_fault(&self) -> bool { self.state.vendor.logs_every_fault() }
    pub fn faults_from(&mut self, bdf: Bdf) -> Vec<Fault> {
        let mut all = Vec::new();
        self.state.units[self.unit].take_faults(&mut all);
        for f in &all {
            let (b, d, fu) = fmt(f.source);
            serial_println!("[iommu.fault] device={:02x}:{:02x}.{} owner_pd=selftest address={:#x} access={} reason={:#x} {} blocked=1",
                b, d, fu, f.address, if f.write { "write" } else { "read" }, f.reason, f.reason_text());
        }
        all.into_iter().filter(|f| f.source == bdf).collect()
    }
}
