// SPDX-License-Identifier: GPL-3.0-only
//! PCIe power mechanism: BOOT turns on link power states (ASPM, L1 substates, LTR,
//! clock PM), drivers move the devices BOOT leased them between D0 and D3hot, and
//! drivers hear when the machine goes to sleep. The policy (which states, latency
//! checks, quirks, what a D-state change must save) is `sex_pcipm`, tested on the
//! host; this file is config access and records.
//!
//! Config space: through each function's ECAM page (mapped at BOOT, needed for the
//! L1 substates and LTR capabilities above 0x100), else the legacy ports.
use crate::hal::pci::{pci_config_read, pci_config_write, PciDevice};
use crate::serial_println;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use sex_pcipm::{aspm, pm, revive, Bdf, Config};

const MAX_PAGES: usize = 128;
const MAX_SAVED: usize = 16;
/// MSI-X table entries kept across a reset (16 bytes each).
const MSIX_KEPT: usize = 16;

static PAGES: spin::Mutex<[(u32, u64); MAX_PAGES]> = spin::Mutex::new([(0, 0); MAX_PAGES]);
static SAVED: spin::Mutex<[Option<(Bdf, pm::Saved, [u32; MSIX_KEPT * 4], u64)>; MAX_SAVED]> = spin::Mutex::new([None; MAX_SAVED]);
static S3_EPOCH: AtomicU64 = AtomicU64::new(0);
/// The FADT says the OS must not enable ASPM (`IAPC_BOOT_ARCH` bit 4).
pub static ASPM_FORBIDDEN: AtomicBool = AtomicBool::new(false);

/// Increments the S3 power-loss epoch so the next D0 transition on any saved
/// device unconditionally restores PCI config + MSI-X even if No_Soft_Reset=1.
pub fn on_s3_resume() { S3_EPOCH.fetch_add(1, Ordering::AcqRel); }

fn key(f: Bdf) -> u32 { 1 << 16 | (f.bus as u32) << 8 | (f.dev as u32) << 3 | f.func as u32 }

pub(crate) struct Hw;
impl Hw {
    fn page(f: Bdf) -> Option<u64> { PAGES.lock().iter().find(|p| p.0 == key(f)).map(|p| p.1) }
}
impl Config for Hw {
    fn read(&mut self, f: Bdf, at: u16) -> u32 {
        match Self::page(f) {
            Some(va) => unsafe { ((va + (at as u64 & 0xFFC)) as *const u32).read_volatile() },
            None if at < 256 => unsafe { pci_config_read(f.bus, f.dev, f.func, at as u8 & 0xFC) },
            None => u32::MAX,
        }
    }
    fn write(&mut self, f: Bdf, at: u16, value: u32) {
        match Self::page(f) {
            Some(va) => unsafe { ((va + (at as u64 & 0xFFC)) as *mut u32).write_volatile(value) },
            None if at < 256 => unsafe { pci_config_write(f.bus, f.dev, f.func, at as u8 & 0xFC, value) },
            None => {}
        }
    }
    fn delay_us(&mut self, us: u32) { crate::hal::acpi::stall_us(us as u64) }
}

/// BOOT: map each function's ECAM page (segment 0, from MCFG).
fn map_ecam(devices: &[PciDevice]) -> usize {
    let regions = crate::apic::PCI_REGIONS.lock();
    let mut pages = PAGES.lock();
    let mut n = 0;
    for d in devices.iter().filter(|d| d.ecam == 0) {
        let Some(r) = regions.iter().find(|r| r.segment == 0 && (r.bus_start..=r.bus_end).contains(&d.bus)) else { continue };
        if n == MAX_PAGES { break; }
        let pa = r.phys_addr as u64 + (((d.bus - r.bus_start) as u64) << 20 | (d.dev as u64) << 15 | (d.func as u64) << 12);
        let va = crate::boot_memory::kernel_mmio(pa, 4096);
        // A window that does not answer for this function is not used.
        let id = unsafe { (va as *const u32).read_volatile() };
        if id & 0xFFFF != d.vendor_id as u32 { continue; }
        pages[n] = (key(Bdf::new(d.bus, d.dev, d.func)), va);
        n += 1;
    }
    n
}

/// Devices whose link [`revive_links`] brought up.
static REVIVED: spin::Mutex<alloc::vec::Vec<Bdf>> = spin::Mutex::new(alloc::vec::Vec::new());
pub fn revived(d: &PciDevice) -> bool { d.ecam == 0 && REVIVED.lock().contains(&Bdf::new(d.bus, d.dev, d.func)) }

static STARTED: spin::Mutex<alloc::vec::Vec<revive::Started>> = spin::Mutex::new(alloc::vec::Vec::new());
/// BOOT, first of all: root ports whose link never came up train again
/// (`sex_pcipm::revive`) while BOOT does other work.
pub fn start_links() { STARTED.lock().extend((0..=255u8).filter_map(|i| revive::start(&mut Hw, Bdf::new(0, i >> 3, i & 7)))); }
/// BOOT, before the first bus walk: waits for those links. Firmware gave such a device no
/// addresses, so it gets them here.
pub fn revive_links() {
    let t = crate::boot_cost::now();
    let claimed = |base: u64, size: u64| crate::MEMMAP_REQUEST.response().is_none_or(|m| m.entries().iter().any(|e| base < e.base + e.length && e.base < base + size));
    for started in STARTED.lock().drain(..) {
        let port = started.port;
        let Some(r) = revive::finish(&mut Hw, started) else { continue };
        let window = revive::free_window(&mut Hw, 0, 1 << 20, claimed);
        let id = Hw.read(r.child, 0);
        let placed = revive::place(&mut Hw, port, r.child, window);
        serial_println!("[pci.link.revived] port={} device={} id={:08x} gen={} width={} failed_gen={} window={:#x} placed={}",
            port, r.child, id, r.gen, r.width, r.failed_gen, window.map_or(0, |w| w.base), placed as u8);
        REVIVED.lock().push(r.child);
    }
    crate::boot_cost::add(crate::boot_cost::Bucket::Revive, t, REVIVED.lock().len() as u64);
}

/// BOOT, before any lease: link power states for every PCIe link in segment 0
/// (devices behind VMD are on VMD's own links and are left as firmware set them; a revived
/// link is weak enough to stay awake).
pub fn boot(devices: &[PciDevice]) {
    let ecam = map_ecam(devices);
    let functions: alloc::vec::Vec<Bdf> = devices.iter().filter(|d| d.ecam == 0 && !revived(d)).map(|d| Bdf::new(d.bus, d.dev, d.func)).collect();
    let forbidden = ASPM_FORBIDDEN.load(Ordering::Acquire);
    let r = aspm::configure(&mut Hw, &functions, aspm::Policy::POWERSAVE, forbidden);
    let mut changed = 0;
    for l in r.iter() {
        let (mut a, mut b, mut c) = ([0u8; 48], [0u8; 48], [0u8; 48]);
        if l.after != l.before { changed += 1; }
        let child = l.children().first().copied().unwrap_or(l.port);
        // What the hardware kept (ASPM control bits, port then device).
        let readback = |f: Bdf| sex_pcipm::pcie(&mut Hw, f).map_or(0xFF, |(at, _)| Hw.read(f, at + sex_pcipm::reg::EXP_LNKCTL) & 3);
        // Trained speed (GT/s generation) and width against what the device can do: a
        // link that trained low caps every transfer, whatever the driver does.
        let (cap, sta) = sex_pcipm::pcie(&mut Hw, child).map_or((0, 0), |(at, _)| (Hw.read(child, at + sex_pcipm::reg::EXP_LNKCAP), Hw.read(child, at + sex_pcipm::reg::EXP_LNKCTL) >> 16));
        // ASPM each end offers in its LnkCap (bits 11:10, 1 = L0s, 2 = L1): which end holds a link out of L1.
        let offer = |f: Bdf| sex_pcipm::pcie(&mut Hw, f).map_or(0xFF, |(at, _)| (Hw.read(f, at + sex_pcipm::reg::EXP_LNKCAP) >> 10) & 3);
        serial_println!("[pci.aspm] link={}->{} id={:04x}:{:04x} support={} before={} after={} l12_threshold_us={} skip={} lnkctl={}/{} lnkcap={}/{} gen={}/{} width={}/{}",
            l.port, child, l.vendor(), l.device(), aspm::describe(l.support, &mut a),
            aspm::describe(l.before, &mut b), aspm::describe(l.after, &mut c), l.threshold_us, l.skip.map_or("none", |s| s.name()),
            readback(l.port), readback(child), offer(l.port), offer(child), sta & 0xF, cap & 0xF, (sta >> 4) & 0x3F, (cap >> 4) & 0x3F);
    }
    serial_println!("[pci.aspm.summary] links={} changed={} ltr_enabled={} ltr_already={} ecam_pages={} fadt_no_aspm={} dropped={}",
        r.count, changed, r.ltr_enabled, r.ltr_already, ecam, forbidden as u8, r.dropped);
}

/// A driver's D0 / D3hot request for a device BOOT leased it (syscall 86 `OP_POWER`).
/// `table`/`vectors`: its MSI-X table, kept across a reset. Returns the state it was
/// in, or an error from `sex_pdx::device`.
pub fn set_power(lease: &sex_pdx::device::Lease, table: u64, to_arg: u64) -> u64 {
    use sex_pdx::device as d;
    let pme_wake = (to_arg & d::PME_WAKE) != 0;
    let to = to_arg & 0xFF;
    let f = Bdf::new(lease.bus, lease.dev, lease.func);
    let mut hw = Hw;
    // The record must still name the function there (VMD devices sit in another domain).
    if hw.read(f, 0) != lease.vendor as u32 | (lease.device as u32) << 16 { return d::ERR_POWER; }
    let s3_epoch = S3_EPOCH.load(Ordering::Acquire);
    let mut saved_table = SAVED.lock();
    let slot = saved_table.iter().position(|s| s.is_some_and(|s| s.0 == f));
    let mut saved = slot.and_then(|i| saved_table[i].map(|s| s.1));
    let mut msix = slot.and_then(|i| saved_table[i].map(|s| s.2)).unwrap_or([0; MSIX_KEPT * 4]);
    let entry_epoch = slot.and_then(|i| saved_table[i].map(|s| s.3)).unwrap_or(s3_epoch);
    let kept = if lease.mode == d::Mode::MsiX { (lease.vectors as usize).min(MSIX_KEPT) } else { 0 };
    // Only a device still in D0 has a readable table; a repeated D3hot request keeps
    // the snapshot taken on the way down.
    if to == pm::D3HOT as u64 && table != 0 && pm::state(&mut hw, f) == Some(pm::D0) {
        for (i, w) in msix.iter_mut().enumerate().take(kept * 4) { *w = unsafe { ((table + i as u64 * 4) as *const u32).read_volatile() }; }
    }
    // Thunderbolt NHI: GO2SX before it powers down, so a plug can wake the PC,
    // then clear FORCE_POWER so the TCSS/USB4 power domain can enter low power.
    let thunderbolt = lease.class == sex_pcipm::nhi::CLASS;
    if thunderbolt && to == pm::D3HOT as u64 && pm::state(&mut hw, f) == Some(pm::D0) {
        let ms = sex_pcipm::nhi::go2sx(&mut hw, f);
        serial_println!("[pci.power.tb.go2sx] {} done={} ms={}", f, ms.is_some() as u8, ms.unwrap_or(sex_pcipm::nhi::MAILBOX_MS));
        sex_pcipm::nhi::drop_force_power(&mut hw, f);
        serial_println!("[pci.power.nhi] force_power=0 {}", f);
    }
    let result = if to == pm::D0 as u64 && entry_epoch != s3_epoch {
        if let Some(s) = saved.as_ref() { pm::restore_after_reset(&mut hw, f, s) }
        else { pm::set_state(&mut hw, f, pm::D0, &mut saved) }
    } else if pme_wake && (to == pm::D3HOT as u64 || to == pm::D0 as u64) {
        pm::runtime_d3hot(&mut hw, f, to == pm::D3HOT as u64, true, &mut saved)
    } else {
        pm::set_state(&mut hw, f, to as u8, &mut saved)
    };
    match result {
        Ok(t) => {
            if t.restored && table != 0 {
                for (i, w) in msix.iter_mut().enumerate().take(kept * 4) { unsafe { ((table + i as u64 * 4) as *mut u32).write_volatile(*w) } }
            }
            if let Some(s) = saved {
                let at = slot.or_else(|| saved_table.iter().position(|s| s.is_none()));
                if let Some(at) = at { saved_table[at] = Some((f, s, msix, s3_epoch)); }
            }
            serial_println!("[pci.power] {} id={:04x}:{:04x} from=d{} to=d{} no_soft_reset={} restored={} msix_kept={}",
                f, lease.vendor, lease.device, t.from, t.to, t.no_soft_reset as u8, t.restored as u8, kept);
            // Back in D0, its firmware boots again under force power.
            if thunderbolt && t.to == pm::D0 {
                let ms = sex_pcipm::nhi::power_up(&mut hw, f);
                serial_println!("[pci.power.tb.fw_ready] {} ready={} ms={}", f, ms.is_some() as u8, ms.unwrap_or(sex_pcipm::nhi::FW_READY_MS));
            }
            t.from as u64
        }
        Err(e) => {
            serial_println!("[pci.power.error] {} to=d{} error={:?}", f, to, e);
            d::ERR_POWER
        }
    }
}

static SLEEP_ACK_STATE: [AtomicU8; crate::ipc::MAX_DOMAINS] = [const { AtomicU8::new(0) }; crate::ipc::MAX_DOMAINS];
static SLEEP_VETO_PD: AtomicU32 = AtomicU32::new(0);
static SLEEP_QUIESCED: spin::Mutex<([u32; 16], usize)> = spin::Mutex::new(([0; 16], 0));

/// Records a driver's ACK (`status == 0`) or veto (`status != 0`) for `OP_DEVICE_SLEEP`.
pub fn sleep_ack(pd: u32, asleep: bool, status: u64) -> u64 {
    if (pd as usize) >= SLEEP_ACK_STATE.len() { return sex_pdx::ERR_CAP_INVALID; }
    let code = if status != 0 {
        let _ = SLEEP_VETO_PD.compare_exchange(0, pd, Ordering::AcqRel, Ordering::Relaxed);
        2
    } else if asleep { 1 } else { 3 };
    SLEEP_ACK_STATE[pd as usize].store(code, Ordering::Release);
    0
}

pub fn check_sleep_veto() -> Option<u32> {
    let pd = SLEEP_VETO_PD.load(Ordering::Acquire);
    (pd != 0).then_some(pd)
}

/// Rolls back only already-quiesced drivers in exact reverse topological order.
pub fn rollback_quiesced() -> usize {
    let resumed = resume_quiesced();
    serial_println!("[pci.power.sleep.rollback] resumed={}", resumed);
    resumed
}

/// Wakes the drivers told to sleep, in reverse order (a veto's rollback, or the wake).
fn resume_quiesced() -> usize {
    let mut q = SLEEP_QUIESCED.lock();
    let count = q.1;
    let mut resumed = 0;
    for i in (0..count).rev() {
        let pd = q.0[i];
        if let Some(domain) = crate::ipc::DOMAIN_REGISTRY.get(pd) {
            if crate::ipc::notify(domain, sex_pdx::power::OP_DEVICE_SLEEP, [0, 0, 0]) { resumed += 1; }
        }
    }
    q.1 = 0;
    resumed
}

/// Suspend began (`asleep = true`, in ring-3 `tier_order`) or ended (`false`: reverse).
/// Tracks per-driver ACK/veto and rolls back on veto.
pub fn tell_drivers(asleep: bool, tier_order: u64) -> Result<usize, u32> {
    if !asleep {
        let resumed = resume_quiesced();
        if resumed > 0 {
            serial_println!("[pci.power.sleep] asleep=0 drivers_told={}", resumed);
            return Ok(resumed);
        }
        let mut holders = crate::device_irq::holders();
        let n = holders.iter().take_while(|&&p| p != 0).count();
        holders[..n].sort_by_key(|&p| core::cmp::Reverse(sex_pdx::power::sleep_tier_of(tier_order, p)));
        let mut told = 0;
        for &pd in &holders[..n] {
            SLEEP_ACK_STATE[pd as usize].store(0, Ordering::Release);
            if let Some(domain) = crate::ipc::DOMAIN_REGISTRY.get(pd) {
                if crate::ipc::notify(domain, sex_pdx::power::OP_DEVICE_SLEEP, [0, 0, 0]) { told += 1; }
            }
        }
        serial_println!("[pci.power.sleep] asleep=0 drivers_told={}", told);
        return Ok(told);
    }

    SLEEP_VETO_PD.store(0, Ordering::Release);
    let mut holders = crate::device_irq::holders();
    let n = holders.iter().take_while(|&&p| p != 0).count();
    holders[..n].sort_by_key(|&p| sex_pdx::power::sleep_tier_of(tier_order, p));
    SLEEP_QUIESCED.lock().1 = 0;
    let mut told = 0;
    for rank in 0..=3u8 {
        let mut tier = [0u32; 16];
        let mut tn = 0;
        for &pd in &holders[..n] {
            if sex_pdx::power::sleep_tier_of(tier_order, pd) != rank { continue; }
            SLEEP_ACK_STATE[pd as usize].store(0, Ordering::Release);
            if let Some(domain) = crate::ipc::DOMAIN_REGISTRY.get(pd) {
                if crate::ipc::notify(domain, sex_pdx::power::OP_DEVICE_SLEEP, [1, 0, 0]) {
                    let mut q = SLEEP_QUIESCED.lock();
                    if q.1 < q.0.len() { let idx = q.1; q.0[idx] = pd; q.1 += 1; }
                    tier[tn] = pd;
                    tn += 1;
                    told += 1;
                }
            }
        }
        if tn > 0 && crate::smp::ONLINE.load(Ordering::Acquire) > 1 {
            for _ in 0..50 {
                if check_sleep_veto().is_some() { break; }
                if tier[..tn].iter().all(|&pd| SLEEP_ACK_STATE[pd as usize].load(Ordering::Acquire) != 0) { break; }
                crate::hal::acpi::stall_us(200);
            }
        }
        if let Some(veto_pd) = check_sleep_veto() {
            let rolled = rollback_quiesced();
            serial_println!("[pci.power.sleep.veto] pd={} rank={} rolled_back={}", veto_pd, rank, rolled);
            return Err(veto_pd);
        }
    }
    serial_println!("[pci.power.sleep] asleep=1 drivers_told={}", told);
    Ok(told)
}
