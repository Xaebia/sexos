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
use alloc::{alloc::{alloc_zeroed, Layout}, boxed::Box, vec::Vec};
use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};
use sex_iommu::{
    amdvi, dmar::Dmar, ivrs::Ivrs, offer::{Offer, Offers},
    table::{Format, Frames, Table, READ, WRITE},
    vtd::{self, Cap, Ecap}, window::{self, Window}, Bdf, Fault, PAGE,
};
use sex_pdx::dma_lend as abi;
use sex_pdx::memory_region::RegionGrant;
use spin::Mutex;

use crate::{boot_cmdline, boot_option, capability::{CapabilityData, ProtectionDomain}, serial_println};

/// Physical RSDP, recorded by early boot.
pub static RSDP: AtomicU64 = AtomicU64::new(0);
static TICKS: AtomicU32 = AtomicU32::new(0);
static FAULTS_LOGGED: AtomicU32 = AtomicU32::new(0);
const FAULT_LOG_LIMIT: u32 = 64;
/// 32768 pages: the 128 MiB lending window of each domain.
const WINDOW_WORDS: usize = (abi::WINDOW_BYTES / PAGE / 64) as usize;
const LARGE_WORDS: usize = (abi::LARGE_WINDOW_BYTES / PAGE / 64) as usize;

struct Unit {
    phys: u64,
    va: u64,
    hhdm: u64,
    enabled: bool,
    /// VT-d primary fault overflows seen on this unit (records were lost).
    vtd_fault_overflows: u64,
    hw: Hw,
}

enum Hw {
    Vtd { cap: Cap, ecap: Ecap, root: u64, contexts: [u64; 256] },
    /// `devices` is the device table every AMD unit shares; `blocked` an empty
    /// page table that every device nobody leased points at (domain 0), so its
    /// DMA faults and is logged. `commands` is the ring page, followed by the
    /// completion-wait semaphore page.
    Amd { features: u64, devices: u64, blocked: u64, commands: u64, tail: u64, events: u64 },
}
/// `client` != 0: a program's heap pages, lent by `lender`: Files for one read, or a
/// large-window service to its own devices (OP_LEND_SELF).
struct Loan { address: u64, pages: u64, lender: u32, client: u32, frames: Vec<u64> }

/// Handle returned by [`pin_pair`]: one buffer persistently mapped in two IOMMU domains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinPairHandle { pub id: u64, pub iova_a: u64, pub iova_b: u64, pub pages: u64 }

struct PinPair { id: u64, owner: u32, pages: u64, ends: [(u32, u64); 2] }

struct Domain {
    pd: u32,
    did: u16,
    table: Table,
    window: Window<WINDOW_WORDS>,
    /// The window for OP_LEND_SELF (`abi::LARGE_PDS`).
    large: Option<Box<Window<LARGE_WORDS>>>,
    loans: Vec<Loan>,
    faults: u64,
    /// Of `faults`: VT-d blocked reads of device address 0 (`vtd::is_page_zero_read`).
    page_zero_reads: u64,
    /// Every unit translating this service's devices is on. Only then do
    /// device addresses from loans mean anything; otherwise LEND is refused.
    active: bool,
    /// Pages whose IOTLB flush did not complete: never handed out again.
    stuck: u64,
}

impl Domain {
    fn used(&self) -> u64 { self.window.pages_used() + self.large.as_ref().map_or(0, |w| w.pages_used()) }
    fn full(&self) -> bool { self.loans.len() >= if self.large.is_some() { abi::LARGE_LOANS } else { abi::MAX_LOANS } }
    fn take_any(&mut self, pages: u64) -> Option<u64> {
        pages.checked_mul(PAGE)?;
        fn t<const W: usize>(w: &mut Window<W>, p: u64) -> Option<u64> { w.base.checked_add(w.bytes())?; w.take(p) }
        self.large.as_mut().and_then(|w| t(w, pages)).or_else(|| t(&mut self.window, pages))
    }
    fn give(&mut self, address: u64, pages: u64) {
        match &mut self.large { Some(w) if w.contains(address) => w.give(address, pages), _ => self.window.give(address, pages) };
    }
}
struct Device { bdf: Bdf, pd: u32, unit: usize }

struct State {
    format: Format,
    units: Vec<Unit>,
    domains: Vec<Domain>,
    devices: Vec<Device>,
    levels: u8,
    frames: KernelFrames,
    /// Next free domain id (services, firmware-reserved devices, self-test).
    next_did: u16,
    /// The page a client loan points at once its program ended (`end_client`).
    sink: u64,
    /// What programs offered and no lender has taken yet (OP_OFFER).
    offers: Offers<256>,
    /// Persistent dual-domain slabs (`pin_pair` / `unpin_pair`).
    pin_pairs: Vec<PinPair>,
    next_pair_id: u64,
}

impl State {
    fn domain(&self, pd: u32) -> Option<usize> { self.domains.iter().position(|d| d.pd == pd) }
    fn active(&self, pd: u32) -> Option<usize> { self.domain(pd).filter(|&i| self.domains[i].active) }
    fn next_table(&mut self, max_did: u32, msg: &str) -> Option<(u16, Table)> {
        let did = self.next_did;
        if did as u32 >= max_did { return None; }
        let t = Table::new(&mut self.frames, self.levels, self.format).expect(msg);
        self.next_did += 1;
        Some((did, t))
    }
    fn flush_domain(&mut self, did: u16, map_only: bool) -> bool {
        let mut ok = true;
        for u in self.units.iter_mut().filter(|u| u.enabled && (!map_only || u.flush_after_map())) {
            ok &= u.invalidate_domain(did);
        }
        ok
    }
    /// Allocate a window span, map `frames` with `rights`, record the loan and flush if needed.
    /// `owner`: `None` for OP_LEND, `Some((lender, client))` for OP_LEND_CLIENT / OP_LEND_SELF.
    fn map_at(&mut self, i: usize, loan: Loan, rights: u8, frames: &[u64]) -> Result<u64, u64> {
        let (d, addr, pages) = (&mut self.domains[i], loan.address, loan.pages);
        if d.table.map_pages(&mut self.frames, addr, pages * PAGE, rights, false, |n| frames[n as usize]).is_err() {
            d.give(addr, pages);
            return Err(abi::DENIED);
        }
        let did = d.did;
        d.loans.push(loan);
        self.flush_domain(did, true);
        Ok(addr)
    }
    fn map_loan(&mut self, i: usize, large: bool, pages: u64, rights: u8, owner: Option<(u32, u32)>, frames: &[u64]) -> Result<u64, u64> {
        let d = &mut self.domains[i];
        if d.full() { return Err(abi::EXHAUSTED); }
        if let Some((_, c)) = owner.filter(|_| large) {
            let used: u64 = d.loans.iter().filter(|l| l.client == c).map(|l| l.pages).sum();
            if (used + pages) * PAGE > abi::CLIENT_BYTES { return Err(abi::EXHAUSTED); }
        }
        let miss = if owner.is_some() { abi::DENIED } else { abi::EXHAUSTED };
        let address = if large { d.large.as_mut().ok_or(miss)?.take(pages) } else { d.window.take(pages) }.ok_or(abi::EXHAUSTED)?;
        let (lender, client, saved) = owner.map_or((0, 0, Vec::new()), |(l, c)| (l, c, frames.to_vec()));
        let loan = Loan { address, pages, lender, client, frames: saved };
        self.map_at(i, loan, rights, frames)
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Table frames come from one BOOT reservation, sized for the domains found.
struct KernelFrames { hhdm: u64, coherent: bool, base: u64, next: u64, count: u64 }

impl KernelFrames {
    fn write_sync(&mut self, table: u64, index: usize, value: u64) { self.write(table, index, value); self.sync(table, index, index); }
}

impl Frames for KernelFrames {
    fn alloc(&mut self) -> Option<u64> {
        // Tables are BOOT memory; the runtime path only fills prepared leaves.
        if crate::ipc::BOOT_PHASE.load(Ordering::Acquire) != crate::ipc::BootPhase::RegistryBuild as u8 || self.next >= self.count { return None; }
        let table = self.base + self.next * PAGE;
        self.next += 1;
        // Its zeroes too: a walker that does not snoop must not read what was there before.
        self.sync(table, 0, 511);
        Some(table)
    }
    fn read(&self, table: u64, index: usize) -> u64 { unsafe { ((self.hhdm + table + index as u64 * 8) as *const u64).read_volatile() } }
    fn write(&mut self, table: u64, index: usize, value: u64) { unsafe { ((self.hhdm + table + index as u64 * 8) as *mut u64).write_volatile(value); } }
    /// Each 64-byte line of the range once (8 entries), then one fence.
    fn sync(&mut self, table: u64, first: usize, last: usize) {
        if self.coherent { return; }
        for line in first / 8..=last / 8 { unsafe { core::arch::asm!("clflush [{p}]", p = in(reg) self.hhdm + table + line as u64 * 64, options(nostack, preserves_flags)); } }
        unsafe { core::arch::asm!("mfence", options(nostack, preserves_flags)); }
    }
}

fn spin_until(mut ready: impl FnMut() -> bool) -> bool {
    for _ in 0..50_000_000u32 {
        if ready() { return true; }
        core::hint::spin_loop();
    }
    false
}

/// Write an AMD-Vi device table entry with the valid word last so the IOMMU never sees half an entry.
fn write_dte(hhdm: u64, devices: u64, sid: u64, words: [u64; 4]) {
    let dte = (hhdm + devices + sid * 32) as *mut u64;
    unsafe {
        for w in (1..4).rev() { dte.add(w).write_volatile(words[w]); }
        dte.write_volatile(words[0]);
    }
}

fn map_id(table: &Table, frames: &mut KernelFrames, start: u64, len: u64, rights: u8) -> bool {
    table.map_pages(frames, start, len, rights, true, |n| start + n * PAGE).is_ok()
}

struct BdfFmt(Bdf);
impl core::fmt::Display for BdfFmt {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { write!(f, "{:02x}:{:02x}.{}", self.0.bus, self.0.dev, self.0.func) }
}

fn log_fault(f: &Fault, owner: impl core::fmt::Display) {
    serial_println!("[iommu.fault] device={} owner_pd={owner} address={:#x} access={} reason={:#x} {} blocked=1", BdfFmt(f.source), f.address, if f.write { "write" } else { "read" }, f.reason, f.reason_text());
}

impl Unit {
    fn r32(&self, off: usize) -> u32 { unsafe { ((self.va + off as u64) as *const u32).read_volatile() } }
    fn w32(&self, off: usize, v: u32) { unsafe { ((self.va + off as u64) as *mut u32).write_volatile(v) } }
    fn r64(&self, off: usize) -> u64 { unsafe { ((self.va + off as u64) as *const u64).read_volatile() } }
    fn w64(&self, off: usize, v: u64) { unsafe { ((self.va + off as u64) as *mut u64).write_volatile(v) } }
    fn mem(&self, pa: u64) -> *mut u64 { (self.hhdm + pa) as *mut u64 }
    fn wait(&self, off: usize, mask: u64, set: bool, wide: bool) -> bool {
        spin_until(|| ((if wide { self.r64(off) } else { self.r32(off) as u64 }) & mask != 0) == set)
    }
    fn cap(&self) -> Cap { match self.hw { Hw::Vtd { cap, .. } => cap, Hw::Amd { .. } => Cap(0) } }
    fn ecap(&self) -> Ecap { match self.hw { Hw::Vtd { ecap, .. } => ecap, Hw::Amd { .. } => Ecap(0) } }

    /// Issue a VT-d global command bit and wait for GSTS to show `wait_set`.
    fn gcmd(&self, bit: u32, on: bool, wait_set: bool) -> bool {
        self.w32(vtd::GCMD, vtd::command(self.r32(vtd::GSTS), bit, on));
        self.wait(vtd::GSTS, bit as u64, wait_set, false)
    }

    /// Flush the VT-d write buffer if required, issue an invalidation command, and wait for it to clear.
    fn vtd_inv(&self, reg: usize, cmd: u64, done: u64) -> bool {
        if self.cap().required_write_buffer_flush() { self.gcmd(vtd::WBF, true, false); }
        self.w64(reg, cmd);
        self.wait(reg, done, false, true)
    }

    fn invalidate_context(&self) -> bool { self.vtd_inv(vtd::CCMD, vtd::CCMD_ICC | vtd::CCMD_GLOBAL, vtd::CCMD_ICC) }

    fn invalidate_iotlb(&self, did: Option<u16>) -> bool {
        let cmd = did.map_or(vtd::IOTLB_IVT | vtd::IOTLB_GLOBAL | vtd::IOTLB_DRAIN, vtd::iotlb_domain);
        self.vtd_inv(self.ecap().iotlb_offset() + 8, cmd, vtd::IOTLB_IVT)
    }

    /// Queue one AMD-Vi command, waiting while the ring is full.
    fn submit(&mut self, cmd: [u64; 2]) -> bool {
        let Hw::Amd { commands: ring, tail: at, .. } = self.hw else { return false };
        let next = (at + 16) % amdvi::RING_BYTES;
        if !spin_until(|| self.r64(amdvi::COMMAND_HEAD) & 0x7fff0 != next) { return false; }
        let slot = self.mem(ring + at);
        unsafe { slot.write_volatile(cmd[0]); slot.add(1).write_volatile(cmd[1]); }
        fence(Ordering::SeqCst);
        if let Hw::Amd { tail, .. } = &mut self.hw { *tail = next; }
        self.w64(amdvi::COMMAND_TAIL, next);
        true
    }

    /// Every AMD-Vi command queued so far has finished.
    fn sync(&mut self) -> bool {
        let Hw::Amd { commands, .. } = self.hw else { return true };
        let semaphore = commands + amdvi::RING_BYTES;
        unsafe { self.mem(semaphore).write_volatile(0); }
        self.submit(amdvi::completion_wait(semaphore, 1)) && spin_until(|| unsafe { self.mem(semaphore).read_volatile() } == 1)
    }

    /// Point `bdf` at a domain's page table, or at nothing. Takes effect at
    /// once on a running unit; at BOOT the enable step flushes everything.
    fn attach(&mut self, frames: &mut KernelFrames, bdf: Bdf, entry: Option<(u64, u16)>, levels: u8) -> bool {
        match &mut self.hw {
            Hw::Vtd { root, contexts, .. } => {
                let bus = bdf.bus as usize;
                if contexts[bus] == 0 {
                    let Some(table) = frames.alloc() else { return false };
                    contexts[bus] = table;
                    frames.write_sync(*root, bus * 2, vtd::root_entry(table));
                }
                let at = bdf.devfn() as usize * 2;
                let aw = if levels == 4 { 2 } else { 1 };
                let (lo, hi) = entry.map_or((0, 0), |(t, did)| vtd::context_entry(t, aw, did));
                // Clear present first, fill the high word, then publish the low word.
                let table = contexts[bus];
                for (idx, val) in [(at, 0), (at + 1, hi), (at, lo)] { frames.write_sync(table, idx, val); }
                !self.enabled || (self.invalidate_context() && self.invalidate_iotlb(None))
            }
            Hw::Amd { devices, blocked, .. } => {
                let (table, did) = entry.unwrap_or((*blocked, 0));
                write_dte(self.hhdm, *devices, bdf.sid() as u64, amdvi::dte(Some(table), levels, did));
                fence(Ordering::SeqCst);
                !self.enabled || (self.submit(amdvi::invalidate_device(bdf.sid())) && self.submit(amdvi::invalidate_domain(did)) && self.sync())
            }
        }
    }

    /// Forget cached translations of one domain; false if the unit did not confirm.
    fn invalidate_domain(&mut self, did: u16) -> bool {
        match self.hw {
            Hw::Vtd { .. } => self.invalidate_iotlb(Some(did)),
            Hw::Amd { .. } => self.submit(amdvi::invalidate_domain(did)) && self.sync(),
        }
    }

    /// Does a new mapping need a flush (the unit may cache "not present")?
    fn flush_after_map(&self) -> bool {
        match self.hw { Hw::Vtd { cap, .. } => cap.caching_mode(), Hw::Amd { .. } => true }
    }

    /// Program the root of translation and turn translation on.
    fn enable(&mut self, max_bus: u8, dids: u16) -> (bool, usize) {
        let mut stale = Vec::new();
        match self.hw {
            Hw::Vtd { root, .. } => {
                self.w32(vtd::FECTL, vtd::FECTL_IM);
                self.w64(vtd::RTADDR, root);
                let ok = self.gcmd(vtd::SRTP, true, true) && self.invalidate_context() && self.invalidate_iotlb(None);
                self.take_faults(&mut stale);
                self.enabled = ok && self.gcmd(vtd::TE, true, true);
                if self.enabled && self.r32(vtd::PMEN) & (1 << 31) != 0 { self.w32(vtd::PMEN, 0); self.wait(vtd::PMEN, 1, false, false); }
            }
            Hw::Amd { features, devices, commands, events, .. } => {
                // Firmware may have left it on; base registers change only while it is off.
                self.w64(amdvi::CONTROL, 0);
                self.w64(amdvi::DEVICE_TABLE, amdvi::device_table(devices, amdvi::DEVICE_TABLE_BYTES));
                self.w64(amdvi::COMMAND_BUFFER, amdvi::ring(commands));
                self.w64(amdvi::EVENT_LOG, amdvi::ring(events));
                for r in [amdvi::COMMAND_HEAD, amdvi::COMMAND_TAIL, amdvi::EVENT_HEAD, amdvi::EVENT_TAIL, amdvi::EXCLUSION_BASE] { self.w64(r, 0); }
                if let Hw::Amd { tail, .. } = &mut self.hw { *tail = 0; }
                self.w64(amdvi::STATUS, amdvi::STATUS_EVENT_OVERFLOW | 0b110);
                let control = amdvi::CONTROL_COMMAND_BUFFER | amdvi::CONTROL_EVENT_LOG | amdvi::CONTROL_COHERENT | amdvi::CONTROL_TIMEOUT_1MS;
                self.w64(amdvi::CONTROL, control);
                // Some implementations (QEMU) start the command ring only once translation is on.
                self.w64(amdvi::CONTROL, control | amdvi::CONTROL_IOMMU);
                let mut ok = self.wait(amdvi::STATUS, amdvi::STATUS_COMMAND_RUN, true, true);
                self.enabled = true;
                // Nothing cached from firmware's tables may survive.
                if features & amdvi::FEATURE_INVALIDATE_ALL != 0 { ok &= self.submit(amdvi::invalidate_all()); } else {
                    for sid in 0..=((max_bus as u32) << 8 | 0xff) { ok &= self.submit(amdvi::invalidate_device(sid as u16)); }
                    for did in 0..dids { ok &= self.submit(amdvi::invalidate_domain(did)); }
                }
                ok = ok && self.sync();
                self.take_faults(&mut stale);
                if !ok { self.w64(amdvi::CONTROL, 0); }
                self.enabled = ok;
            }
        }
        (self.enabled, stale.len())
    }

    fn take_faults(&mut self, out: &mut Vec<Fault>) {
        match self.hw {
            Hw::Vtd { cap, .. } => {
                let st = self.r32(vtd::FSTS);
                if st & (vtd::FSTS_PPF | vtd::FSTS_PFO) == 0 { return; }
                let (recs, first) = (cap.fault_records(), ((st >> 8) & 0xff) as usize);
                for n in 0..recs {
                    let at = cap.fault_offset() + ((first + n) % recs) * 16;
                    if let Some(f) = vtd::decode_fault(self.r64(at), self.r64(at + 8)) { out.push(f); self.w32(at + 12, 1 << 31); }
                }
                if st & vtd::FSTS_PFO != 0 { self.w32(vtd::FSTS, vtd::FSTS_PFO); self.vtd_fault_overflows = self.vtd_fault_overflows.saturating_add(1); }
            }
            Hw::Amd { events, .. } => {
                let (tail, mut head) = (self.r64(amdvi::EVENT_TAIL) & 0x7fff0, self.r64(amdvi::EVENT_HEAD) & 0x7fff0);
                while head != tail {
                    let e = self.mem(events + head);
                    let (lo, hi) = unsafe { (e.read_volatile(), e.add(1).read_volatile()) };
                    unsafe { e.write_volatile(0); e.add(1).write_volatile(0); }
                    if let Some(f) = amdvi::decode_event(lo, hi) { out.push(f); }
                    head = (head + 16) % amdvi::RING_BYTES;
                }
                self.w64(amdvi::EVENT_HEAD, head);
                if self.r64(amdvi::STATUS) & amdvi::STATUS_EVENT_OVERFLOW != 0 {
                    let c = self.r64(amdvi::CONTROL);
                    self.w64(amdvi::CONTROL, c & !amdvi::CONTROL_EVENT_LOG);
                    self.w64(amdvi::STATUS, amdvi::STATUS_EVENT_OVERFLOW);
                    for r in [amdvi::EVENT_HEAD, amdvi::EVENT_TAIL] { self.w64(r, 0); }
                    self.w64(amdvi::CONTROL, c);
                }
            }
        }
    }
}

pub(crate) fn find_table(signature: &[u8; 4]) -> Option<&'static [u8]> {
    let (rsdp, hhdm) = (RSDP.load(Ordering::Acquire), crate::HHDM_REQUEST.response()?.offset);
    let rd = |pa, n| unsafe { core::slice::from_raw_parts((hhdm + pa) as *const u8, n) };
    let u32_le = |b: &[u8]| u32::from_le_bytes(b[..4].try_into().unwrap());
    let u64_le = |b: &[u8]| u64::from_le_bytes(b[..8].try_into().unwrap());
    let r = (rsdp != 0).then(|| rd(rsdp, 36))?;
    let xsdt = if r[15] >= 2 { u64_le(&r[24..]) } else { 0 };
    let (sdt, w) = if xsdt != 0 { (xsdt, 8) } else { (u32_le(&r[16..]) as u64, 4) };
    for e in rd(sdt, (u32_le(&rd(sdt, 8)[4..]) as usize).max(36))[36..].chunks_exact(w) {
        let pa = if w == 8 { u64_le(e) } else { u32_le(e) as u64 };
        let h = rd(pa, 8);
        if &h[..4] == signature { let t = rd(pa, u32_le(&h[4..]) as usize); return sex_iommu::checksum_ok(t).then_some(t); }
    }
    None
}

fn map_registers(phys: u64, bytes: u64) -> u64 {
    use x86_64::structures::paging::PageTableFlags as F;
    let va = crate::memory::va_allocator::allocate_va(bytes as usize).expect("IOMMU_REGISTER_VA");
    let flags = F::PRESENT | F::WRITABLE | F::NO_CACHE | F::WRITE_THROUGH | F::NO_EXECUTE;
    let mut vas = crate::memory::manager::GLOBAL_VAS.lock();
    vas.as_mut().expect("IOMMU_REGISTER_VAS").map_physical_range(x86_64::VirtAddr::new(va), phys, bytes, flags, 0).expect("IOMMU_REGISTER_MAP");
    va
}

/// A bridge's (secondary, subordinate) bus numbers.
fn secondary_bus(b: Bdf) -> Option<(u8, u8)> {
    let cfg = |off| unsafe { crate::hal::pci::pci_config_read(b.bus, b.dev, b.func, off) };
    if (cfg(0x0c) >> 16) & 0x7f != 1 { return None; }
    let buses = cfg(0x18);
    Some(((buses >> 8) as u8, (buses >> 16) as u8))
}

/// Who leases what: every device lease with registers, and every BOOT DMA pool.
fn leases() -> (Vec<(Bdf, u32)>, Vec<(u32, u64, u64)>) {
    let (mut devices, mut pools) = (Vec::new(), Vec::new());
    for id in 1..crate::ipc::MAX_DOMAINS as u32 {
        let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(id) else { continue };
        for slot in 1..=1024u32 {
            match pd.find_capability(slot).map(|c| c.data) {
                Some(CapabilityData::Pci(d)) if d.bar0_view.is_some() => devices.push((Bdf::new(d.bus, d.dev, d.func), id)),
                Some(CapabilityData::Region(RegionGrant { dma_base: Some(base), length, .. })) => pools.push((id, base, length)),
                _ => {}
            }
        }
    }
    (devices, pools)
}

/// Memory firmware keeps using for DMA by requester ids first..=last.
struct Reserved { start: u64, end: u64, first: u16, last: u16, rights: u8 }

/// What the firmware tables say: units, which unit translates a device, reserved memory.
enum Firmware { Intel(Dmar<'static>), Amd(Ivrs<'static>) }

impl Firmware {
    fn find() -> Result<Self, &'static str> {
        if let Some(t) = find_table(sex_iommu::dmar::SIGNATURE) {
            return Dmar::parse(t).map(Firmware::Intel).map_err(|_| "dmar_malformed");
        }
        find_table(sex_iommu::ivrs::SIGNATURE)
            .ok_or("no_dmar_or_ivrs")
            .and_then(|t| Ivrs::parse(t).map(Firmware::Amd).map_err(|_| "ivrs_malformed"))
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
    fn reserved(&self) -> Vec<Reserved> {
        let mut out = Vec::new();
        match self {
            Firmware::Intel(d) => for r in d.reserved() {
                let Some((start, end)) = r.span() else { continue };
                for t in r.scopes().filter_map(|s| s.resolve(&secondary_bus)) {
                    out.push(Reserved { start, end, first: t.sid(), last: t.sid(), rights: READ | WRITE });
                }
            },
            Firmware::Amd(i) => for r in i.reserved() {
                let rights = (r.read as u8 * READ) | (r.write as u8 * WRITE);
                if rights != 0 { out.push(Reserved { start: r.start, end: r.end, first: r.first, last: r.last, rights }); }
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
fn find_units(firmware: &Firmware, hhdm: u64) -> Option<(Vec<Unit>, u8, u32, bool)> {
    let r64 = |va: u64, off: usize| unsafe { ((va + off as u64) as *const u64).read_volatile() };
    let mk = |phys, va, hw| Unit { phys, va, hhdm, enabled: false, vtd_fault_overflows: 0, hw };
    let skip = |b, s| { serial_println!("[iommu.unit.skip] base={b:#x} segment={s} reason=segment"); };
    let mut units = Vec::new();
    match firmware {
        Firmware::Intel(dmar) => {
            for d in dmar.units() {
                if d.segment != 0 { skip(d.register_base, d.segment); continue; }
                let va = map_registers(d.register_base, d.register_bytes.max(PAGE));
                let (cap, ecap) = (Cap(r64(va, vtd::CAP)), Ecap(r64(va, vtd::ECAP)));
                let u = mk(d.register_base, va, Hw::Vtd { cap, ecap, root: 0, contexts: [0; 256] });
                serial_println!("[iommu.unit] index={} vendor=intel base={:#x} version={:#x} include_all={} sagaw={:#x} mgaw={} domains={} coherent={} pass_through={} queued_invalidation={} interrupt_remap={} caching_mode={} firmware_te={}",
                    units.len(), u.phys, u.r32(vtd::VER), d.include_all as u8, cap.sagaw(), cap.mgaw(), cap.domains(),
                    ecap.coherent() as u8, ecap.pass_through() as u8, ecap.queued_invalidation() as u8,
                    ecap.interrupt_remapping() as u8, cap.caching_mode() as u8, (u.r32(vtd::GSTS) & vtd::TE != 0) as u8);
                units.push(u);
            }
            let sagaw = |b| units.iter().all(|u| u.cap().sagaw() & b != 0);
            let lv = if sagaw(4) { 4 } else if sagaw(2) { 3 } else { 0 };
            if units.is_empty() || lv == 0 {
                serial_println!("[iommu.absent] vendor=intel reason=no_usable_unit units={} translation=off dma=boot_pools", units.len());
                return None;
            }
            let (dids, coh) = (units.iter().map(|u| u.cap().domains()).min().unwrap_or(16), units.iter().all(|u| u.ecap().coherent()));
            Some((units, lv, dids, coh))
        }
        Firmware::Amd(ivrs) => {
            for d in ivrs.units() {
                if d.segment != 0 { skip(d.register_base, d.segment); continue; }
                let va = map_registers(d.register_base, 0x4000);
                let features = r64(va, amdvi::EXTENDED_FEATURES);
                let u = mk(d.register_base, va, Hw::Amd { features, devices: 0, blocked: 0, commands: 0, tail: 0, events: 0 });
                serial_println!("[iommu.unit] index={} vendor=amd base={:#x} ivhd={:#x} device={:04x} features={:#x} invalidate_all={} va_bits={} firmware_on={}",
                    units.len(), u.phys, d.kind, d.device_id, features, (features & amdvi::FEATURE_INVALIDATE_ALL != 0) as u8,
                    ivrs.virtual_address_bits(), (u.r64(amdvi::CONTROL) & amdvi::CONTROL_IOMMU) as u8);
                units.push(u);
            }
            if units.is_empty() { serial_println!("[iommu.absent] vendor=amd reason=no_usable_unit translation=off dma=boot_pools"); return None; }
            Some((units, if (1..=47).contains(&ivrs.virtual_address_bits()) { 3 } else { 4 }, 65536, true))
        }
    }
}

/// BOOT, after every lease and DMA pool exists and before the seal.
pub fn init_boot() {
    // A way out on a machine whose firmware tables or IOMMU misbehave: the
    // "without DMA protection" boot entry. Drivers then keep their pools.
    let cmdline = boot_cmdline();
    if !cmdline.is_empty() { serial_println!("[iommu.boot_options] cmdline=\"{cmdline}\""); }
    let absent = |reason: &str| { serial_println!("[iommu.absent] reason={reason} translation=off dma=boot_pools"); };
    if boot_option("iommu=off") { return absent("boot_option_iommu_off"); }
    if crate::safe_start() { return absent("safe_start"); }
    let firmware = match Firmware::find() { Ok(f) => f, Err(r) => return absent(r) };
    let format = match firmware { Firmware::Intel(_) => Format::Vtd, Firmware::Amd(_) => Format::AmdVi };
    let hhdm = crate::HHDM_REQUEST.response().expect("IOMMU_HHDM").offset;
    let Some((mut units, levels, max_did, coherent)) = find_units(&firmware, hhdm) else { return };
    let (leased, pools) = leases();
    let reserved = firmware.reserved();
    let pci = crate::hal::pci::enumerate_bus();
    let present: Vec<Bdf> = pci.iter().map(|d| Bdf::new(d.bus, d.dev, d.func)).collect();
    let max_bus = present.iter().map(|b| b.bus).max().unwrap_or(0);
    let vmd = pci.iter().find(|d| sex_hwdb::is_vmd(crate::devmgr::id(d))).map(|d| Bdf::new(d.bus, d.dev, d.func));
    let covers = |r: &Reserved, b: Bdf| r.first <= b.sid() && b.sid() <= r.last;
    let rlen = |r: &Reserved| r.end.saturating_sub(r.start);
    // Upper bound on 4 KiB page-table frames for units, leased services, firmware RMRRs, and self-test.
    let rt = |a: u64, n: u64| {
        let s = |k| a.saturating_add(n).div_ceil(1u64 << k).saturating_sub(a >> k);
        if n == 0 { 0 } else { s(21) + s(30) + s(39) }
    };
    let has = |pd, r: &Reserved| leased.iter().any(|&(lb, lp)| lp == pd && covers(r, lb));
    let mut pds: Vec<u32> = leased.iter().map(|l| l.1).collect();
    pds.sort_unstable();
    pds.dedup();
    let mut need: u64 = 65 + units.len() as u64 + leased.len() as u64 * 2;
    for &pd in &pds {
        let large = if abi::LARGE_PDS.contains(&pd) { rt(0, abi::LARGE_WINDOW_BYTES) + 3 } else { 0 };
        need += 4 + rt(0, abi::WINDOW_BYTES) + large;
        need += pools.iter().filter(|p| p.0 == pd).map(|&(_, b, l)| rt(b, l)).sum::<u64>();
        need += reserved.iter().filter(|r| has(pd, r)).map(|r| rt(r.start, rlen(r))).sum::<u64>();
    }
    for r in &reserved {
        let n = if r.first == r.last { 1 } else { present.iter().filter(|b| covers(r, **b)).count() as u64 };
        need += n * (2 + rt(r.start, rlen(r)));
    }
    let count = need.next_power_of_two();
    let base = crate::boot_memory::backing(count * PAGE);
    let mut frames = KernelFrames { hhdm, coherent, base, next: 0, count };
    let amd = (format == Format::AmdVi).then(|| {
        // One device table for the segment, every entry blocked until a lease says otherwise.
        let dev = crate::boot_memory::backing(amdvi::DEVICE_TABLE_BYTES);
        let blk = frames.alloc().expect("IOMMU_BLOCKED_TABLE");
        let entry = amdvi::dte(Some(blk), levels, 0);
        for sid in 0..amdvi::DEVICE_TABLE_BYTES / 32 { write_dte(hhdm, dev, sid, entry); }
        (dev, blk)
    });
    for u in &mut units {
        match &mut u.hw {
            Hw::Amd { devices, blocked, commands, events, .. } => {
                let (dev, blk) = amd.unwrap();
                (*devices, *blocked) = (dev, blk);
                (*commands, *events) = (crate::boot_memory::backing(2 * PAGE), crate::boot_memory::backing(PAGE));
            }
            Hw::Vtd { root, .. } => *root = frames.alloc().expect("IOMMU_ROOT"),
        }
    }
    // The spare page ended runs' loans point at: table frames exist only at BOOT.
    let sink = frames.alloc().expect("IOMMU_SINK");
    unsafe { core::ptr::write_bytes((hhdm + sink) as *mut u8, 0, PAGE as usize); }
    let mut state = State { format, units, domains: Vec::new(), devices: Vec::new(), levels, frames, next_did: 1, sink, offers: Offers::new(), pin_pairs: Vec::new(), next_pair_id: 1 };

    // One domain per service with at least one translated device.
    for &(bdf, pd) in &leased {
        // A drive behind Intel VMD ("RAID On") is not on the real bus: its DMA
        // arrives with the VMD endpoint's requester id, so that id joins the domain.
        let behind_vmd = if present.contains(&bdf) { None } else { vmd };
        let Some(unit) = unit_index(&state.units, &firmware, bdf).or_else(|| unit_index(&state.units, &firmware, behind_vmd?)) else {
            serial_println!("[iommu.device] {} pd={pd} unit=none translation=off", BdfFmt(bdf));
            continue;
        };
        let di = match state.domain(pd) {
            Some(i) => i,
            None => {
                let Some((did, table)) = state.next_table(max_did, "IOMMU_DOMAIN_TABLE") else { serial_println!("[iommu.domain.skip] pd={pd} reason=domain_ids"); continue; };
                let mut busy: Vec<(u64, u64)> = Vec::new();
                for &(owner, base, length) in pools.iter().filter(|p| p.0 == pd) {
                    assert!(map_id(&table, &mut state.frames, base, length, READ | WRITE), "IOMMU_POOL_MAP");
                    busy.push((base, base + length));
                    serial_println!("[iommu.domain.pool] pd={owner} did={did} base={base:#x} bytes={length} identity=1");
                }
                for r in &reserved {
                    if !has(pd, r) || busy.iter().any(|&(s, e)| s < r.end && r.start < e) { continue; }
                    let len = rlen(r);
                    if map_id(&table, &mut state.frames, r.start, len, r.rights) {
                        busy.push((r.start, r.end));
                        serial_println!("[iommu.domain.reserved] pd={pd} did={did} base={:#x} bytes={len}", r.start);
                    }
                }
                let (lim, wb, lb) = (table.limit(), abi::WINDOW_BYTES, abi::LARGE_WINDOW_BYTES);
                let place = |b: &[_], n, lo, hi| window::place(b, n, 1 << 30, lo, hi);
                let base = place(&busy, wb, 1 << 30, lim.min(1 << 32)).or_else(|| place(&busy, wb, 1 << 32, lim)).expect("IOMMU_WINDOW_PLACE");
                table.prepare(&mut state.frames, base, wb).expect("IOMMU_WINDOW_TABLES");
                serial_println!("[iommu.domain] pd={pd} did={did} levels={levels} lend_window={base:#x} lend_bytes={wb}");
                let large = abi::LARGE_PDS.contains(&pd).then(|| {
                    busy.push((base, base + wb));
                    let at = place(&busy, lb, 1 << 32, lim).expect("IOMMU_LARGE_WINDOW_PLACE");
                    table.prepare(&mut state.frames, at, lb).expect("IOMMU_LARGE_WINDOW_TABLES");
                    serial_println!("[iommu.domain.large] pd={pd} did={did} lend_window={at:#x} lend_bytes={lb}");
                    // Zeroed where it will live: the map is too big for a stack.
                    unsafe {
                        let w = alloc_zeroed(Layout::new::<Window<LARGE_WORDS>>()) as *mut Window<LARGE_WORDS>;
                        assert!(!w.is_null(), "IOMMU_LARGE_WINDOW_MAP");
                        (*w).base = at;
                        Box::from_raw(w)
                    }
                });
                state.domains.push(Domain { pd, did, table, window: Window::new(base), large, loans: Vec::new(), faults: 0, page_zero_reads: 0, active: false, stuck: 0 });
                state.domains.len() - 1
            }
        };
        let (root, did) = (state.domains[di].table.root, state.domains[di].did);
        for (source, how) in [(Some(bdf), ""), (firmware.alias(bdf), " alias=1"), (behind_vmd, " vmd_endpoint=1")] {
            let Some(src) = source else { continue };
            if let Some(o) = state.devices.iter().find(|d| d.bdf == src) {
                if o.pd != pd { serial_println!("[iommu.device.shared] {} pd={pd} kept_pd={} reason=one_requester_id_one_domain", BdfFmt(src), o.pd); }
                continue;
            }
            let u = unit_index(&state.units, &firmware, src).unwrap_or(unit);
            assert!(state.units[u].attach(&mut state.frames, src, Some((root, did)), levels), "IOMMU_CONTEXT");
            state.devices.push(Device { bdf: src, pd, unit: u });
            serial_println!("[iommu.device] {} pd={pd} did={did} unit={u} translation=domain{how}", BdfFmt(src));
        }
    }

    // Reserved memory of devices nobody leased stays reachable by them alone:
    // each such device gets its own domain holding only its own reserved memory.
    let mut firmware_domains: Vec<(Bdf, u16, Table)> = Vec::new();
    for r in &reserved {
        let targets: Vec<Bdf> = if r.first == r.last { alloc::vec![Bdf::from_sid(r.first)] }
            else { present.iter().copied().filter(|b| covers(r, *b)).collect() };
        for target in targets {
            if leased.iter().any(|&(b, _)| b == target) || state.devices.iter().any(|d| d.bdf == target && d.pd != 0) { continue; }
            let Some(unit) = unit_index(&state.units, &firmware, target) else { continue };
            let fi = match firmware_domains.iter().position(|f| f.0 == target) {
                Some(idx) => idx,
                None => match state.next_table(max_did, "IOMMU_FIRMWARE_TABLE") {
                    Some((did, t)) => { firmware_domains.push((target, did, t)); firmware_domains.len() - 1 }
                    None => { serial_println!("[iommu.domain.skip] firmware_device reason=domain_ids"); continue; }
                },
            };
            let (_, did, ref table) = firmware_domains[fi];
            let len = rlen(r);
            let _ = map_id(table, &mut state.frames, r.start, len, r.rights);
            state.units[unit].attach(&mut state.frames, target, Some((table.root, did)), levels);
            if !state.devices.iter().any(|d| d.bdf == target) { state.devices.push(Device { bdf: target, pd: 0, unit }); }
            serial_println!("[iommu.device] {} pd=0 did={did} translation=firmware_reserved base={:#x} bytes={len}", BdfFmt(target), r.start);
        }
    }

    // Turn on the units that translate something; leave the rest as firmware set them.
    let mut enabled = 0;
    let dids = state.next_did;
    for (i, u) in state.units.iter_mut().enumerate() {
        let phys = u.phys;
        if !state.devices.iter().any(|d| d.unit == i) { serial_println!("[iommu.unit.idle] index={i} base={phys:#x} translation=off reason=no_leased_devices"); continue; }
        let (ok, stale) = u.enable(max_bus, dids);
        enabled += ok as usize;
        serial_println!("[iommu.unit.enable] index={i} base={phys:#x} translation={} stale_faults={stale}", if ok { "on" } else { "failed" });
    }
    for dom in &mut state.domains {
        let (pd, did) = (dom.pd, dom.did);
        dom.active = state.devices.iter().filter(|d| d.pd == pd).all(|d| state.units[d.unit].enabled);
        if !dom.active { serial_println!("[iommu.domain.inactive] pd={pd} did={did} lending=refused reason=unit_not_enabled"); }
    }
    let vendor = if format == Format::Vtd { "intel" } else { "amd" };
    serial_println!("[iommu.enabled] vendor={vendor} units={} enabled={enabled} domains={} devices={} levels={} coherent={} table_frames={}/{} unleased=blocked lend_syscall={}",
        state.units.len(), state.domains.len(), state.devices.len(), state.levels, state.frames.coherent as u8, state.frames.next, state.frames.count, abi::SYS_DMA);
    *STATE.lock() = Some(state);
    if enabled > 0 { crate::iommu_selftest::run(); }
}

/// From the timer with IF masked: log and attribute faults, rate-limited.
pub fn poll() {
    if TICKS.fetch_add(1, Ordering::Relaxed) % 16 != 0 { return; }
    let Some(mut guard) = STATE.try_lock() else { return };
    let Some(state) = guard.as_mut() else { return };
    drain_faults(state);
}

fn drain_faults(state: &mut State) -> usize {
    let mut faults = Vec::new();
    for u in state.units.iter_mut().filter(|u| u.enabled) { u.take_faults(&mut faults); }
    for f in &faults {
        let owner = state.devices.iter().find(|d| d.bdf == f.source).map_or(0, |d| d.pd);
        if let Some(i) = (owner != 0).then(|| state.domain(owner)).flatten() {
            state.domains[i].faults += 1;
            if state.format == Format::Vtd && vtd::is_page_zero_read(*f) { state.domains[i].page_zero_reads += 1; }
        }
        if FAULTS_LOGGED.fetch_add(1, Ordering::Relaxed) < FAULT_LOG_LIMIT { log_fault(f, owner); }
    }
    faults.len()
}

fn access_rights(a: u64) -> Option<u8> {
    (a != 0 && a & !(abi::DEVICE_READ | abi::DEVICE_WRITE) == 0).then_some(((a & abi::DEVICE_READ != 0) as u8 * READ) | ((a & abi::DEVICE_WRITE != 0) as u8 * WRITE))
}

/// Syscall 90: lend memory a service holds to its own devices, or end a loan.
pub fn call(pd: &ProtectionDomain, op: u64, a: u64, b: u64, c: u64, d: u64) -> [u64; 5] {
    if op == abi::OP_OFFER { return offer(Offer::own(pd.id, a, b, c as u32, d)); }
    if op == abi::OP_OFFER_SHOWN {
        // The caller's read-only view of a program's pixels, for the driver's devices to read.
        return region(pd, a).and_then(|v| Offer::shown(pd.id, (v.virtual_base, v.length, v.peer_pd), b, c, d as u32, abi::DEVICE_READ)).map_or([abi::DENIED, 0, 0, 0, 0], offer);
    }
    let res = match op {
        abi::OP_LEND_SELF => lend_client(pd, None, a as u32, b, c, d),
        abi::OP_LEND_CLIENT => lend_client(pd, Some(a), b as u32, c, d, 0),
        _ => call_locked(pd, op, a, b, c, d),
    };
    match res { Ok([r1, r2, r3, r4]) => [0, r1, r2, r3, r4], Err(e) => [e, 0, 0, 0, 0] }
}

fn call_locked(pd: &ProtectionDomain, op: u64, a: u64, b: u64, c: u64, d: u64) -> Result<[u64; 4], u64> {
    let mut guard = STATE.lock();
    let state = guard.as_mut();
    let domain = state.as_ref().and_then(|s| s.domain(pd.id));
    let active = state.as_ref().and_then(|s| s.active(pd.id));
    let finish = |r: Option<Result<u64, u64>>| match r { Some(Ok(p)) => Ok([p, 0, 0, 0]), Some(Err(_)) => Err(abi::UNCERTAIN), None => Err(abi::DENIED) };
    match op {
        abi::OP_VTD_FAULT_COUNTS => {
            if a > abi::VTD_DRAIN_AND_CHECK || b | c | d != 0 { return Err(abi::DENIED); }
            let (Some(s), Some(i)) = (state, active) else { return Err(abi::NO_IOMMU) };
            if s.format != Format::Vtd { return Err(abi::NO_IOMMU); }
            let drained = a == abi::VTD_DRAIN_AND_CHECK;
            if drained && s.domains[i].window.pages_used() != 0 { return Err(abi::VTD_ACTIVE_LOANS); }
            if drained { drain_faults(s); }
            let (mut epoch, mut has_unit) = (1u64, false);
            for (idx, u) in s.units.iter().enumerate() {
                if !s.devices.iter().any(|x| x.pd == pd.id && x.unit == idx) { continue; }
                has_unit = true;
                if drained && !u.enabled { return Err(abi::NO_IOMMU); }
                let st = u.r32(vtd::FSTS);
                if drained && st & vtd::FSTS_PPF != 0 { return Err(abi::VTD_PENDING); }
                epoch = epoch.saturating_add(u.vtd_fault_overflows).saturating_add((st & vtd::FSTS_PFO != 0) as u64);
            }
            let x = &s.domains[i];
            Ok([x.did as u64, x.faults, x.page_zero_reads, has_unit as u64 * epoch])
        }
        abi::OP_INFO if a | b | c | d == 0 => Ok(match (state, active) {
            (Some(s), Some(i)) => { let x = &s.domains[i]; [1, x.did as u64, x.faults, x.used()] }
            _ => [0; 4],
        }),
        abi::OP_LEND => {
            let (Some(s), Some(i)) = (state, active) else { return Err(abi::NO_IOMMU) };
            lend(s, i, pd, a, b, c, d)
        }
        abi::OP_RETURN_CLIENT => {
            let s = state.ok_or(abi::DENIED)?;
            let i = driver_of(pd, a).and_then(|drv| s.domain(drv)).ok_or(abi::DENIED)?;
            let owns = s.domains[i].loans.iter().any(|l| l.address == b && l.lender == pd.id);
            if b == 0 || c | d != 0 || !owns { return Err(abi::DENIED); }
            finish(end_loan(s, i, b))
        }
        abi::OP_RETURN => {
            let (Some(s), Some(i)) = (state, domain) else { return Err(abi::NO_IOMMU) };
            if b | c | d != 0 || s.pin_pairs.iter().any(|p| p.ends.contains(&(pd.id, a))) { return Err(abi::DENIED); }
            finish(end_loan(s, i, a))
        }
        _ => Err(abi::DENIED),
    }
}

fn lend(s: &mut State, i: usize, pd: &ProtectionDomain, slot: u64, offset: u64, length: u64, access: u64) -> Result<[u64; 4], u64> {
    use sex_pdx::memory_region as m;
    // DEVICE_LARGE: a large-window service puts the loan in that window (its own choice).
    let large = access & abi::DEVICE_LARGE != 0;
    let rights = access_rights(access & !abi::DEVICE_LARGE).ok_or(abi::DENIED)?;
    if offset % PAGE != 0 || length % PAGE != 0 || length == 0 || length > abi::WINDOW_BYTES { return Err(abi::DENIED); }
    let grant = region(pd, slot).ok_or(abi::DENIED)?;
    // The device gets no more than the service: reading needs READ, writing WRITE.
    let need = m::QUERY_VIEW | m::READ | (rights & WRITE != 0) as u8 * m::WRITE;
    let req = m::ViewRequest { offset, length, rights: need };
    let view = m::resolve_view(Some(&grant), req).map_err(|_| abi::DENIED)?;
    if s.domains[i].full() { return Err(abi::EXHAUSTED); }
    let pages = length / PAGE;
    // Every page must be mapped for this service now; collect the frames first.
    let frames: Vec<u64> = (0..pages).map(|n| {
        let leaf = crate::boot_memory::existing_leaf_address(view.virtual_address + n * PAGE)?;
        let pte = unsafe { (leaf as *const u64).read_volatile() };
        let ok = pte & 5 == 5 && ((pte >> 59) & 15) as u8 == pd.pku_key && (rights & WRITE == 0 || pte & 2 != 0);
        ok.then_some(pte & 0x000f_ffff_ffff_f000)
    }).collect::<Option<_>>().ok_or(abi::DENIED)?;
    Ok([s.map_loan(i, large, pages, rights, None, &frames)?, pages, 0, 0])
}

/// Ok(pages) once no unit can still use the loan; Err(pages) when an IOTLB
/// flush did not complete: the device may still hold the old translation, so
/// its device addresses are never reused and the caller must not trust the memory.
fn end_loan(s: &mut State, i: usize, address: u64) -> Option<Result<u64, u64>> {
    let d = &mut s.domains[i];
    let at = d.loans.iter().position(|l| l.address == address)?;
    let loan = d.loans.swap_remove(at);
    d.table.unmap(&mut s.frames, loan.address, loan.pages * PAGE);
    let (did, pd) = (d.did, d.pd);
    if !s.flush_domain(did, false) {
        s.domains[i].stuck += loan.pages;
        serial_println!("[iommu.loan.uncertain] pd={pd} did={did} device_address={:#x} pages={} reason=iotlb_flush_timeout window_kept=1", loan.address, loan.pages);
        return Some(Err(loan.pages));
    }
    s.domains[i].give(loan.address, loan.pages);
    Some(Ok(loan.pages))
}

fn sink_loan(s: &mut State, i: usize, n: usize, flush: bool) {
    let d = &mut s.domains[i];
    let l = &mut d.loans[n];
    d.table.redirect(&mut s.frames, l.address, l.pages * PAGE, s.sink, WRITE);
    (l.client, l.frames) = (0, Vec::new());
    let did = d.did;
    if flush { s.flush_domain(did, false); }
}
fn sink_end(s: &mut State, pd: u32, addr: u64) {
    if let Some(i) = (pd != 0).then(|| s.domain(pd)).flatten() {
        if let Some(n) = s.domains[i].loans.iter().position(|l| l.address == addr) { sink_loan(s, i, n, true); }
    }
}
fn end_pages(s: &mut State, i: usize, addr: u64) -> u64 {
    match end_loan(s, i, addr) { Some(Ok(p) | Err(p)) => p, None => 0 }
}

/// Persistently maps one frame list into two active IOMMU domains under one lock.
pub fn pin_pair(owner: u32, client: u32, ends: [(u32, u64); 2], frames: &[u64]) -> Result<PinPairHandle, u64> {
    let [(pa, aa), (pb, ab)] = ends;
    let (ra, rb) = (access_rights(aa).ok_or(abi::DENIED)?, access_rights(ab).ok_or(abi::DENIED)?);
    let pages = frames.len() as u64;
    let bad_f = |&f: &u64| f == 0 || f & 0xfff != 0 || f > 0x000f_ffff_ffff_f000;
    if owner == 0 || pa == pb || pages == 0 || pages > abi::WINDOW_BYTES / PAGE || frames.iter().any(bad_f) { return Err(abi::DENIED); }
    let mut saved = Vec::new();
    if client != 0 {
        saved.try_reserve_exact(frames.len()).map_err(|_| abi::EXHAUSTED)?;
        saved.extend_from_slice(frames);
    }
    let mut g = STATE.lock();
    let s = g.as_mut().ok_or(abi::NO_IOMMU)?;
    let ia = s.active(pa).ok_or(abi::NO_IOMMU)?;
    let ib = s.active(pb).ok_or(abi::NO_IOMMU)?;
    let next = s.next_pair_id.checked_add(1).ok_or(abi::EXHAUSTED)?;
    if s.pin_pairs.len() >= abi::MAX_LOANS || s.domains[ia].full() || s.domains[ib].full() { return Err(abi::EXHAUSTED); }
    let iova_a = s.domains[ia].take_any(pages).ok_or(abi::EXHAUSTED)?;
    let Some(iova_b) = s.domains[ib].take_any(pages) else {
        s.domains[ia].give(iova_a, pages);
        return Err(abi::EXHAUSTED);
    };
    let mk = |address, frames| Loan { address, pages, lender: 0, client, frames };
    if s.map_at(ia, mk(iova_a, saved), ra, frames).is_err() {
        s.domains[ib].give(iova_b, pages);
        return Err(abi::DENIED);
    }
    if s.map_at(ib, mk(iova_b, Vec::new()), rb, frames).is_err() {
        return Err(if matches!(end_loan(s, ia, iova_a), Some(Err(_))) { abi::UNCERTAIN } else { abi::DENIED });
    }
    let id = core::mem::replace(&mut s.next_pair_id, next);
    let ends = [(pa, iova_a), (pb, iova_b)];
    s.pin_pairs.push(PinPair { id, owner, pages, ends });
    Ok(PinPairHandle { id, iova_a, iova_b, pages })
}

/// Unpins a persistent dual-domain slab; rejects double-unpin and unauthorized callers.
pub fn unpin_pair(caller: u32, id: u64) -> Result<u64, u64> {
    let mut g = STATE.lock();
    let s = g.as_mut().ok_or(abi::NO_IOMMU)?;
    let ok = |p: &PinPair| p.id == id && (p.owner == caller || p.ends.iter().any(|e| e.0 == 0) && p.ends.iter().any(|e| e.0 == caller));
    let at = (caller != 0 && id != 0).then(|| s.pin_pairs.iter().position(ok)).flatten().ok_or(abi::DENIED)?;
    let PinPair { pages, ends, .. } = s.pin_pairs.swap_remove(at);
    let mut bad = false;
    for (pd, a) in ends {
        if let Some(i) = (pd != 0).then(|| s.domain(pd)).flatten() { bad |= matches!(end_loan(s, i, a), Some(Err(_))); }
    }
    if bad { Err(abi::UNCERTAIN) } else { Ok(pages) }
}

/// OP_OFFER: any program, for its own memory: `bytes` at `va` that `lender`'s devices
/// may use with `access` (replacing its earlier offer to that lender; 0 bytes withdraws
/// it). `lender` 0 is Files, for the next direct read: device-write, used up by one loan.
/// A named lender takes its offer from the front, a step at a time.
fn offer(mut offer: Offer) -> [u64; 5] {
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return [abi::NO_IOMMU, 0, 0, 0, 0] };
    let rw = abi::DEVICE_READ | abi::DEVICE_WRITE;
    let (most, allowed) = if offer.lender == 0 { offer.access = (offer.access == 0) as u64 * abi::DEVICE_WRITE; (abi::WINDOW_BYTES, rw) }
        else { (abi::LARGE_WINDOW_BYTES, abi::LARGE_PDS.contains(&offer.lender) as u64 * rw) };
    let rc = if s.offers.put(offer, most, allowed) { 0 } else { abi::DENIED };
    [rc, offer.va, offer.client as u64, 0, 0]
}

/// The driver behind region `slot` of the caller (Files' block buffer: SexDrive).
fn driver_of(pd: &ProtectionDomain, slot: u64) -> Option<u32> { region(pd, slot)?.peer_pd }
/// Region `slot` of the caller.
fn region(pd: &ProtectionDomain, slot: u64) -> Option<RegionGrant> {
    let slot = crate::capability_slot::decode_capability_slot(slot)?;
    match pd.find_capability(slot)?.data { CapabilityData::Region(grant) => Some(grant), _ => None }
}

/// OP_LEND_CLIENT (`slot`): the caller (Files) lends `bytes` of `client`'s heap at `va`
/// to the devices of the driver it shares region `slot` with, so a read lands straight
/// in the program's memory: device-write, and the client's offer is used up.
/// OP_LEND_SELF (no slot): a large-window service lends them to its own devices with
/// `access`, from the front of the client's offer to it, for a run it watches.
/// Either way only memory the client offered for it, and only pages `grow` gave it.
fn lend_client(pd: &ProtectionDomain, slot: Option<u64>, client: u32, va: u64, bytes: u64, access: u64) -> Result<[u64; 4], u64> {
    let most = if slot.is_some() { abi::WINDOW_BYTES } else { abi::SELF_STEP };
    if va % PAGE != 0 || bytes % PAGE != 0 || bytes == 0 || bytes > most || client == pd.id { return Err(abi::DENIED); }
    let (driver, lender, access, rights) = match slot {
        Some(slot) => (driver_of(pd, slot).ok_or(abi::DENIED)?, 0, abi::DEVICE_WRITE, WRITE),
        None => (pd.id, pd.id, access, access_rights(access).ok_or(abi::DENIED)?),
    };
    // An offer the service showing the client's pixels made names that service's view
    // and ends with the run; the client's own offer needs the lender's watch on the run.
    let by = STATE.lock().as_ref().map_or(0, |s| s.offers.by(client, lender, va, bytes, access));
    if slot.is_none() && by == 0 && !crate::app_resources::watches(pd.id, client) { return Err(abi::DENIED); }
    let owner = crate::ipc::DOMAIN_REGISTRY.get(client).ok_or(abi::DENIED)?;
    let pages = bytes / PAGE;
    let mut frames = Vec::new();
    frames.try_reserve(pages as usize).map_err(|_| abi::EXHAUSTED)?;
    // The program table stays held until the loan is recorded (`client_lent`, `end_client`).
    let map = |frames: &[u64]| {
        let mut guard = STATE.lock();
        let s = guard.as_mut().ok_or(abi::NO_IOMMU)?;
        let i = s.active(driver).ok_or(abi::NO_IOMMU)?;
        let offer = s.offers.find(client, lender, va, bytes, access).ok_or(abi::DENIED)?;
        if s.offers.by(client, lender, va, bytes, access) != by { return Err(abi::DENIED); }
        let addr = s.map_loan(i, slot.is_none(), pages, rights, Some((pd.id, client)), frames)?;
        s.offers.take(offer, bytes);
        Ok(addr)
    };
    let wr = rights & WRITE != 0;
    let res = crate::app_resources::heap_frames(owner, by, va, pages as usize, wr, &mut frames, map);
    let address = res.map_err(|e| if e == abi::NO_IOMMU || e == abi::EXHAUSTED { e } else { abi::DENIED })?;
    Ok([address, pages, 0, 0])
}

/// A frame of `pd`'s is lent to a device for a read (its pages must stay where they are).
pub fn client_lent(pd: u32, frame: u64) -> bool {
    STATE.lock().as_ref().is_some_and(|s| s.domains.iter().any(|d| d.loans.iter().any(|l| l.client == pd && l.frames.contains(&frame))))
}

/// `pd`'s run ended: a read into its memory may still be in flight, so the device
/// addresses it was lent now reach one spare page instead, until the lender returns
/// the loan; and loans `pd` made as a lender end.
pub fn end_client(pd: u32) {
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return };
    s.offers.end(pd);
    if pd == 0 { return; }
    // Dead PinPair owner: redirect live PTEs to sink + flush, then detach PinPair so surviving
    // drivers can safely reclaim their own IOVAs via OP_RETURN once drained (or revoke).
    while let Some(at) = s.pin_pairs.iter().position(|p| p.owner == pd) {
        for (ep, addr) in s.pin_pairs.swap_remove(at).ends { sink_end(s, ep, addr); }
    }
    for i in 0..s.domains.len() {
        while let Some(addr) = s.domains[i].loans.iter().find(|l| l.lender == pd).map(|l| l.address) { let _ = end_loan(s, i, addr); }
        let mut moved = false;
        for n in 0..s.domains[i].loans.len() {
            if s.domains[i].loans[n].client == pd { sink_loan(s, i, n, false); moved = true; }
        }
        let did = s.domains[i].did;
        if moved { s.flush_domain(did, false); }
    }
}

/// A parked lease's function reaches no memory: its requester id points at nothing
/// until the lease is claimed again, when it points at its owner's domain as BOOT set it.
pub fn requester(pd: u32, at: (u8, u8, u8), attached: bool) -> bool {
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return true };
    let bdf = Bdf::new(at.0, at.1, at.2);
    let Some(u) = s.devices.iter().find(|d| d.bdf == bdf && d.pd == pd).map(|d| d.unit) else { return true };
    let entry = attached.then(|| s.domain(pd).map(|i| (s.domains[i].table.root, s.domains[i].did))).flatten();
    if attached && entry.is_none() { return false; }
    s.units[u].attach(&mut s.frames, bdf, entry, s.levels)
}

/// A restarted service's old loans end with its old run (after its devices are quiesced).
pub fn revoke(pd_id: u32) {
    // Loans it made for its clients (Files restarting) end too.
    end_client(pd_id);
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return };
    let Some(i) = s.domain(pd_id) else { return };
    let (mut ended, mut idx) = (0, 0);
    while idx < s.pin_pairs.len() {
        let Some(k) = s.pin_pairs[idx].ends.iter().position(|e| e.0 == pd_id) else { idx += 1; continue };
        let (_, addr) = core::mem::replace(&mut s.pin_pairs[idx].ends[k], (0, 0));
        let (peer, peer_addr) = s.pin_pairs[idx].ends[1 - k];
        ended += end_pages(s, i, addr);
        sink_end(s, peer, peer_addr);
        if peer == 0 { s.pin_pairs.swap_remove(idx); } else { idx += 1; }
    }
    while let Some(address) = s.domains[i].loans.first().map(|l| l.address) { ended += end_pages(s, i, address); }
    serial_println!("[iommu.loans.revoked] pd={pd_id} pages={ended}");
}

/// For the self-test: run `f` with the unit translating `bdf`, its frames and a fresh domain id.
pub(crate) fn with_unit<R>(bdf: Bdf, f: impl FnOnce(&mut TestAccess) -> R) -> Option<R> {
    let mut guard = STATE.lock();
    let s = guard.as_mut()?;
    let firmware = Firmware::find().ok()?;
    let unit = unit_index(&s.units, &firmware, bdf).filter(|&u| s.units[u].enabled)?;
    let did = s.next_did;
    Some(f(&mut TestAccess { state: s, unit, did }))
}

pub(crate) struct TestAccess<'a> { state: &'a mut State, unit: usize, did: u16 }

impl TestAccess<'_> {
    pub fn table(&mut self) -> Option<Table> { Table::new(&mut self.state.frames, self.state.levels, self.state.format) }
    pub fn map(&mut self, t: &Table, iova: u64, frame: u64, rights: u8) -> bool { t.map_pages(&mut self.state.frames, iova, PAGE, rights, true, |_| frame).is_ok() }
    pub fn attach(&mut self, bdf: Bdf, t: Option<&Table>) -> bool {
        let (levels, entry) = (self.state.levels, t.map(|t| (t.root, self.did)));
        let u = &mut self.state.units[self.unit];
        u.attach(&mut self.state.frames, bdf, entry, levels) && (entry.is_none() || u.invalidate_domain(self.did))
    }
    /// Does this unit log every blocked DMA? QEMU's AMD-Vi model blocks
    /// without logging (empty entries, read-only pages), so there only the
    /// data proves isolation; real AMD hardware logs IO_PAGE_FAULT events.
    pub fn logs_every_fault(&self) -> bool { self.state.format == Format::Vtd }
    pub fn faults_from(&mut self, bdf: Bdf) -> Vec<Fault> {
        let mut all = Vec::new();
        self.state.units[self.unit].take_faults(&mut all);
        for f in &all { log_fault(f, "selftest"); }
        all.into_iter().filter(|f| f.source == bdf).collect()
    }
}
