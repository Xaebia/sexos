// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free device IRQ routing, pending-IRQ coalescing, IOAPIC line
//! reservation/binding, PCI capability/MSI/MSI-X/FLR config-space state machines,
//! and device-manager claim/slot/BAR/class validation rules.
//!
//! The kernel (`kernel/src/device_irq.rs` and `kernel/src/devmgr.rs`) links this
//! module and keeps only Ring-0 IOAPIC/LAPIC MMIO, PCIe MSI-X table MMIO, static
//! locks, and IDT/syscall plumbing.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub const FIRST_VECTOR: u8 = 0x50;
pub const VECTORS: usize = 64;

pub const CAP_LIST: u32 = 1 << 20;
pub const CAP_MSI: u8 = 0x05;
pub const CAP_PCIE: u8 = 0x10;
pub const CAP_MSIX: u8 = 0x11;
pub const INTX_DISABLE: u32 = 1 << 10;

/// Command/status, cache line, BAR0..5, interrupt line: what a function reset clears.
pub const SAVED_CONFIG_OFFSETS: [u8; 9] = [0x04, 0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20, 0x24, 0x3C];

/// Abstract 32-bit PCI configuration space access so capability walking, MSI/FLR
/// programming, and config snapshots run identically on hardware and in host tests.
pub trait PciConfigSpace {
    fn read_u32(&self, offset: u8) -> u32;
    fn write_u32(&self, offset: u8, value: u32);
}

impl<T: PciConfigSpace> PciConfigSpace for &T {
    fn read_u32(&self, offset: u8) -> u32 {
        (*self).read_u32(offset)
    }
    fn write_u32(&self, offset: u8, value: u32) {
        (*self).write_u32(offset, value);
    }
}

/// Abstract I/O APIC index/data register access (Ring-0 volatile MMIO in the kernel).
pub trait IoApicMmio {
    fn reg(&self, address: u32, register: u32, write: Option<u32>) -> u32;
}

/// Abstract MSI-X table MMIO access (Ring-0 volatile MMIO in the kernel).
pub trait MsixTableMmio {
    fn read(&self, table: u64, offset: u64) -> u32;
    fn write(&self, table: u64, offset: u64, value: u32);
}

/// Descriptor of one I/O APIC discovered from ACPI MADT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoApicDesc {
    pub address: u32,
    pub gsi_base: u32,
}

#[inline]
fn config_byte<C: PciConfigSpace>(dev: &C, at: u8) -> u8 {
    (dev.read_u32(at & !3) >> ((at & 3) * 8)) as u8
}

/// Offsets of the MSI and MSI-X capabilities, if the device has them.
pub fn capabilities<C: PciConfigSpace>(dev: &C) -> (Option<u8>, Option<u8>) {
    let (mut msi, mut msix) = (None, None);
    if dev.read_u32(0x04) & CAP_LIST == 0 {
        return (None, None);
    }
    let mut at = config_byte(dev, 0x34) & !3;
    // At most 48 capabilities fit in config space; a longer chain is a loop.
    for _ in 0..48 {
        if at < 0x40 {
            break;
        }
        match config_byte(dev, at) {
            CAP_MSI => msi = msi.or(Some(at)),
            CAP_MSIX => msix = msix.or(Some(at)),
            _ => {}
        }
        at = config_byte(dev, at + 1) & !3;
    }
    (msi, msix)
}

/// Offset of the PCIe capability (`0x10`), if present.
pub fn find_pcie_cap<C: PciConfigSpace>(dev: &C) -> Option<u8> {
    if dev.read_u32(0x04) & CAP_LIST == 0 {
        return None;
    }
    let mut at = config_byte(dev, 0x34) & !3;
    for _ in 0..48 {
        if at < 0x40 {
            break;
        }
        if config_byte(dev, at) == CAP_PCIE {
            return Some(at);
        }
        at = config_byte(dev, at + 1) & !3;
    }
    None
}

/// MSI address for fixed delivery to one local APIC.
#[inline]
pub const fn msi_address(apic: u32) -> u32 {
    0xFEE0_0000 | (apic & 0xff) << 12
}

/// Read MSI-X table size, BAR index (BIR), and table offset from capability `cap`.
pub fn msix_table_layout<C: PciConfigSpace>(dev: &C, cap: u8) -> (u32, u8, u64) {
    let control = dev.read_u32(cap) >> 16;
    let size = (control & 0x7ff) + 1;
    let place = dev.read_u32(cap + 4);
    let (bir, offset) = ((place & 7) as u8, (place & !7) as u64);
    (size, bir, offset)
}

/// Validate that the MSI-X table fits inside its BAR and compute `(page_pa, bytes, page_offset)`.
pub const fn msix_table_mapping(
    physical: u64,
    length: u64,
    offset: u64,
    size: u32,
) -> Option<(u64, u64, u64)> {
    let table_bytes = size as u64 * 16;
    let Some(end) = offset.checked_add(table_bytes) else {
        return None;
    };
    if end > length {
        return None;
    }
    let table_pa = physical + offset;
    let page = table_pa & !0xfff;
    let page_offset = table_pa - page;
    let bytes = (page_offset + table_bytes + 0xfff) & !0xfff;
    Some((page, bytes, page_offset))
}

/// Enable MSI-X with the function mask bit set so entries can be programmed safely.
pub fn msix_enable_masked<C: PciConfigSpace>(dev: &C, cap: u8) {
    dev.write_u32(cap, dev.read_u32(cap) | (0xC000 << 16));
}

/// Leave MSI-X enabled and clear the function mask bit.
pub fn msix_unmask_function<C: PciConfigSpace>(dev: &C, cap: u8) {
    dev.write_u32(cap, (dev.read_u32(cap) | (0x8000 << 16)) & !(0x4000 << 16));
}

/// Disable legacy INTx in PCI command register (preserving W1C status bits as 0).
pub fn disable_intx<C: PciConfigSpace>(dev: &C) {
    dev.write_u32(0x04, (dev.read_u32(0x04) & 0xffff) | INTX_DISABLE);
}

/// Outcome of delivering a routed interrupt to a domain's pending word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WakeDelivery {
    pub pd: u32,
    pub bit: u8,
    pub first: bool,
}

/// Lock-free vector routing, pending-IRQ bit coalescing, bound notification state,
/// and I/O APIC line RTE cache.
pub struct IrqRouter<const MAX_DOMAINS: usize> {
    /// One service's pending bits, by domain id.
    pending: [AtomicU64; MAX_DOMAINS],
    /// Next free pending bit, by domain id.
    next_bit: [AtomicU32; MAX_DOMAINS],
    /// vector index -> valid << 40 | bit << 32 | domain id.
    route: [AtomicU64; VECTORS],
    /// Interrupts delivered, by vector index.
    fired: [AtomicU64; VECTORS],
    next_vector: AtomicU32,
    /// vector index -> 1 << 63 | notification bit << 48 | pool entry << 32 | object id (OP_BIND).
    bound: [AtomicU64; VECTORS],
    /// The bound notification's object generation (bound names its id).
    bound_generation: [AtomicU32; VECTORS],
    /// vector index -> bound << 63 | level << 62 | redirection entry << 32 | I/O APIC address.
    line_rte: [AtomicU64; VECTORS],
}

impl<const MAX_DOMAINS: usize> IrqRouter<MAX_DOMAINS> {
    pub const fn new() -> Self {
        Self {
            pending: [const { AtomicU64::new(0) }; MAX_DOMAINS],
            next_bit: [const { AtomicU32::new(0) }; MAX_DOMAINS],
            route: [const { AtomicU64::new(0) }; VECTORS],
            fired: [const { AtomicU64::new(0) }; VECTORS],
            next_vector: AtomicU32::new(0),
            bound: [const { AtomicU64::new(0) }; VECTORS],
            bound_generation: [const { AtomicU32::new(0) }; VECTORS],
            line_rte: [const { AtomicU64::new(0) }; VECTORS],
        }
    }

    /// Reserve `want` consecutive vectors and pending bits for domain `pd`.
    pub fn allocate(
        &self,
        pd: u32,
        want: u32,
        max_vectors_per_service: u32,
    ) -> Option<(usize, u8)> {
        if (pd as usize) >= MAX_DOMAINS {
            return None;
        }
        let bit = self.next_bit[pd as usize].load(Ordering::Relaxed);
        let vector = self.next_vector.load(Ordering::Relaxed) as usize;
        if want == 0 || bit + want > max_vectors_per_service || vector + want as usize > VECTORS {
            return None;
        }
        self.next_bit[pd as usize].store(bit + want, Ordering::Relaxed);
        self.next_vector
            .store((vector + want as usize) as u32, Ordering::Relaxed);
        for i in 0..want as usize {
            self.route[vector + i].store(
                (1u64 << 40) | ((bit as u64 + i as u64) << 32) | pd as u64,
                Ordering::Release,
            );
        }
        Some((vector, bit as u8))
    }

    /// Atomically take and clear all pending bits for domain `pd`.
    pub fn take_pending(&self, pd: u32) -> u64 {
        if (pd as usize) >= MAX_DOMAINS {
            return 0;
        }
        self.pending[pd as usize].swap(0, Ordering::AcqRel)
    }

    /// Forget pending bits left over by a previous run of domain `pd`.
    pub fn clear_pending(&self, pd: u32) {
        if (pd as usize) < MAX_DOMAINS {
            self.pending[pd as usize].store(0, Ordering::Release);
        }
    }

    /// Whether domain `pd` has interrupt bits it has not taken.
    pub fn pending(&self, pd: u32) -> bool {
        (pd as usize) < MAX_DOMAINS && self.pending[pd as usize].load(Ordering::Acquire) != 0
    }

    /// How many interrupts BOOT-programmed vector `index` has delivered.
    pub fn fired(&self, index: usize) -> u64 {
        self.fired[index].load(Ordering::Relaxed)
    }

    /// Bind vector `index` to an IPC v2 notification target.
    pub fn bind(&self, index: usize, entry: u16, object: u32, generation: u32, bit: u64) {
        self.bound_generation[index].store(generation, Ordering::Release);
        self.bound[index].store(
            (1u64 << 63) | (bit << 48) | ((entry as u64) << 32) | object as u64,
            Ordering::Release,
        );
    }

    /// Unbind vector `index` so it wakes the domain's main task again.
    pub fn unbind(&self, index: usize) {
        self.bound[index].store(0, Ordering::Release);
    }

    /// Cache the bound I/O APIC redirection entry for vector `index`.
    pub fn store_line_rte(&self, index: usize, level: bool, entry: u32, address: u32) {
        self.line_rte[index].store(
            (1u64 << 63) | ((level as u64) << 62) | ((entry as u64) << 32) | address as u64,
            Ordering::Release,
        );
    }

    /// Read the cached I/O APIC redirection entry word for vector `index`.
    pub fn line_rte(&self, index: usize) -> u64 {
        self.line_rte[index].load(Ordering::Acquire)
    }

    /// If vector `index` is a bound level-triggered line, return its RTE word so the
    /// caller masks it at the I/O APIC before sending EOI.
    pub fn level_rte_to_mask(&self, index: usize) -> Option<u64> {
        let rte = self.line_rte[index].load(Ordering::Acquire);
        (rte >> 62 == 3).then_some(rte)
    }

    /// Deliver one interrupt on vector `index`: first tries a bound notification via
    /// `signal_bound`, falling back to coalescing the pending bit and waking `pd`.
    pub fn deliver<F>(&self, index: usize, signal_bound: F) -> Option<WakeDelivery>
    where
        F: FnOnce(usize, u32, u32, u64) -> bool,
    {
        let route = self.route[index].load(Ordering::Acquire);
        let bound = self.bound[index].load(Ordering::Acquire);
        if bound >> 63 != 0 {
            self.fired[index].fetch_add(1, Ordering::Relaxed);
            if signal_bound(
                (bound >> 32) as u16 as usize,
                bound as u32,
                self.bound_generation[index].load(Ordering::Acquire),
                1u64 << ((bound >> 48) & 63),
            ) {
                return None;
            }
            // The notification is gone: the vector wakes the main task again.
            let _ = self.bound[index].compare_exchange(
                bound,
                0,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
        if (route >> 40) & 1 != 0 {
            let (pd, bit) = (route as u32, ((route >> 32) as u8) & 63);
            if (pd as usize) < MAX_DOMAINS {
                self.pending[pd as usize].fetch_or(1u64 << bit, Ordering::AcqRel);
            }
            let n = self.fired[index].fetch_add(1, Ordering::Relaxed) + 1;
            return Some(WakeDelivery {
                pd,
                bit,
                first: n == 1,
            });
        }
        None
    }
}

/// A line BOOT reserved: owner, vector index, pending bit, target core; the bound input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line {
    pub pd: u32,
    pub vector: usize,
    pub bit: u8,
    pub apic: u32,
    pub gsi: Option<u32>,
}

/// Fixed-capacity table of BOOT-reserved I/O APIC interrupt lines.
pub struct LineTable<const N: usize> {
    slots: [Option<Line>; N],
}

impl<const N: usize> LineTable<N> {
    pub const fn new() -> Self {
        Self { slots: [None; N] }
    }

    pub fn has_free(&self) -> bool {
        self.slots.iter().any(|l| l.is_none())
    }

    pub fn insert(&mut self, line: Line) -> bool {
        if let Some(free) = self.slots.iter_mut().find(|l| l.is_none()) {
            *free = Some(line);
            true
        } else {
            false
        }
    }

    pub fn is_gsi_taken(&self, gsi: u32) -> bool {
        self.slots.iter().flatten().any(|l| l.gsi == Some(gsi))
    }

    pub fn find_for_pd(&self, pd: u32, index: usize) -> Option<Line> {
        self.slots
            .iter()
            .flatten()
            .filter(|l| l.pd == pd)
            .nth(index)
            .copied()
    }

    pub fn find_for_pd_mut(&mut self, pd: u32, index: usize) -> Option<&mut Line> {
        self.slots
            .iter_mut()
            .flatten()
            .filter(|l| l.pd == pd)
            .nth(index)
    }

    /// Validate that `pd`'s `index`-th reserved line may bind `gsi`.
    pub fn validate_bind(
        &self,
        pd: u32,
        index: usize,
        gsi: u32,
        isa_busy: bool,
    ) -> Option<Line> {
        let taken = self.is_gsi_taken(gsi);
        let line = self.find_for_pd(pd, index)?;
        if line.gsi.is_some() || isa_busy || taken {
            return None;
        }
        Some(line)
    }

    /// Record `gsi` on `pd`'s `index`-th reserved line after programming the I/O APIC.
    pub fn commit_bind(&mut self, pd: u32, index: usize, gsi: u32) -> bool {
        if let Some(line) = self.find_for_pd_mut(pd, index) {
            line.gsi = Some(gsi);
            true
        } else {
            false
        }
    }

    /// Reserve up to `n` (clamped to `max_lines`) I/O APIC lines for domain `pd`.
    pub fn reserve_for_pd<const M: usize>(
        &mut self,
        router: &IrqRouter<M>,
        pd: u32,
        n: u8,
        max_lines: usize,
        max_vectors_per_service: u32,
        apic: u32,
        mut on_reserved: impl FnMut(usize, u8),
    ) {
        for _ in 0..(n as usize).min(max_lines) {
            if !self.has_free() {
                break;
            }
            let Some((vector, bit)) = router.allocate(pd, 1, max_vectors_per_service) else {
                break;
            };
            let _ = self.insert(Line { pd, vector, bit, apic, gsi: None });
            on_reserved(vector, bit);
        }
    }

    /// Mask or unmask a previously bound line for `pd`. Returns `false` if not bound.
    pub fn mask_line<const M: usize>(
        &self,
        router: &IrqRouter<M>,
        pd: u32,
        index: usize,
        masked: bool,
        set_mask: impl FnOnce(u64, bool),
    ) -> bool {
        let Some(rte) = self
            .find_for_pd(pd, index)
            .map(|l| router.line_rte(l.vector))
            .filter(|&r| line_rte_is_bound(r))
        else {
            return false;
        };
        set_mask(rte, masked);
        true
    }

    /// Validate and commit an `OP_LINE_BIND` call, invoking `is_isa_busy` and `program`
    /// for the hardware I/O APIC checks/writes and caching the resulting RTE in `router`.
    pub fn bind_line<const M: usize, B, P>(
        &mut self,
        router: &IrqRouter<M>,
        pd: u32,
        index: usize,
        gsi: u32,
        level: bool,
        is_isa_busy: B,
        program: P,
    ) -> Option<Line>
    where
        B: FnOnce(u32) -> bool,
        P: FnOnce(Line) -> Option<(u32, u32)>,
    {
        let line = self.validate_bind(pd, index, gsi, is_isa_busy(gsi))?;
        let (address, entry) = program(line)?;
        self.commit_bind(pd, index, gsi);
        router.store_line_rte(line.vector, level, entry, address);
        Some(line)
    }

    /// Dispatch `OP_LINE_MASK` or `OP_LINE_BIND` against this table and `router`.
    /// Returns `Ok(Some(line))` on a newly bound line, `Ok(None)` on mask/unmask, or `Err(())`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_call<const M: usize>(
        &mut self,
        router: &IrqRouter<M>,
        pd: u32,
        is_mask_op: bool,
        index: usize,
        arg: u64,
        edge_flag: u64,
        active_low_flag: u64,
        set_mask: impl FnOnce(u64, bool),
        is_isa_busy: impl FnOnce(u32) -> bool,
        program: impl FnOnce(Line, u32, bool, bool) -> Option<(u32, u32)>,
    ) -> Result<Option<(Line, u32, bool, bool)>, ()> {
        let (gsi, level, active_low) = decode_line_bind_arg(arg, edge_flag, active_low_flag);
        if is_mask_op {
            return if self.mask_line(router, pd, index, arg & 1 != 0, set_mask) {
                Ok(None)
            } else {
                Err(())
            };
        }
        let line = self
            .bind_line(router, pd, index, gsi, level, is_isa_busy, |l| {
                program(l, gsi, level, active_low)
            })
            .ok_or(())?;
        Ok(Some((line, gsi, level, active_low)))
    }
}

/// Number of redirection entries reported by an I/O APIC's version register (reg 1).
#[inline]
pub const fn ioapic_entry_count(version_reg: u32) -> u32 {
    ((version_reg >> 16) & 0xff) + 1
}

/// Redirection entry index for `gsi` within an I/O APIC starting at `gsi_base`.
#[inline]
pub const fn ioapic_find_entry(gsi: u32, gsi_base: u32, version_reg: u32) -> Option<u32> {
    let entries = ioapic_entry_count(version_reg);
    match gsi.checked_sub(gsi_base) {
        Some(i) if i < entries => Some(i),
        _ => None,
    }
}

#[inline]
pub const fn ioapic_reg_low(entry: u32) -> u32 {
    0x10 + 2 * entry
}

#[inline]
pub const fn ioapic_reg_high(entry: u32) -> u32 {
    0x10 + 2 * entry + 1
}

#[inline]
pub const fn ioapic_rte_low(vector_index: usize, level: bool, active_low: bool) -> u32 {
    (FIRST_VECTOR as u32 + vector_index as u32)
        | ((level as u32) << 15)
        | ((active_low as u32) << 13)
        | (1 << 16)
}

#[inline]
pub const fn ioapic_rte_high(apic: u32) -> u32 {
    (apic & 0xff) << 24
}

#[inline]
pub const fn ioapic_mask_value(current: u32, masked: bool) -> u32 {
    if masked {
        current | (1 << 16)
    } else {
        current & !(1 << 16)
    }
}

#[inline]
pub const fn ioapic_rte_address_and_low(rte: u64) -> (u32, u32) {
    (rte as u32, 0x10 + 2 * ((rte >> 32) & 0xff) as u32)
}

#[inline]
pub const fn line_rte_is_bound(rte: u64) -> bool {
    rte >> 63 != 0
}

/// Find the `(ioapic_address, entry_index)` owning `gsi` across the system's I/O APICs.
pub fn find_line_entry<I: IoApicMmio>(
    io: &I,
    gsi: u32,
    ioapics: impl IntoIterator<Item = IoApicDesc>,
) -> Option<(u32, u32)> {
    ioapics.into_iter().find_map(|desc| {
        let entry = ioapic_find_entry(gsi, desc.gsi_base, io.reg(desc.address, 1, None))?;
        Some((desc.address, entry))
    })
}

/// Mask or unmask a bound I/O APIC redirection entry.
pub fn set_ioapic_line_mask<I: IoApicMmio>(io: &I, rte: u64, masked: bool) {
    let (address, low) = ioapic_rte_address_and_low(rte);
    let v = io.reg(address, low, None);
    io.reg(address, low, Some(ioapic_mask_value(v, masked)));
}

/// Whether ISA `gsi` (< 16) is already unmasked (driven by the kernel) or unreachable.
pub fn is_isa_gsi_busy<I: IoApicMmio>(
    io: &I,
    gsi: u32,
    ioapics: impl IntoIterator<Item = IoApicDesc>,
) -> bool {
    gsi < 16
        && find_line_entry(io, gsi, ioapics).map_or(true, |(address, entry)| {
            io.reg(address, ioapic_reg_low(entry), None) & (1 << 16) == 0
        })
}

/// Program an I/O APIC redirection entry for `gsi` aimed at `apic`, initially masked.
pub fn program_ioapic_line<I: IoApicMmio>(
    io: &I,
    gsi: u32,
    ioapics: impl IntoIterator<Item = IoApicDesc>,
    vector_index: usize,
    apic: u32,
    level: bool,
    active_low: bool,
) -> Option<(u32, u32)> {
    let (address, entry) = find_line_entry(io, gsi, ioapics)?;
    io.reg(address, ioapic_reg_high(entry), Some(ioapic_rte_high(apic)));
    io.reg(
        address,
        ioapic_reg_low(entry),
        Some(ioapic_rte_low(vector_index, level, active_low)),
    );
    Some((address, entry))
}

#[inline]
pub const fn decode_line_bind_arg(
    arg: u64,
    edge_flag: u64,
    active_low_flag: u64,
) -> (u32, bool, bool) {
    let gsi = (arg & 0xffff) as u32;
    let level = (arg & edge_flag) == 0;
    let active_low = (arg & active_low_flag) != 0;
    (gsi, level, active_low)
}

#[inline]
pub const fn decode_steer_arg(arg: u64, steer_here: u32, current_core: u32) -> (u64, u32) {
    let index = arg & 0xffff;
    let raw_core = (arg >> 16) as u32;
    let core = if raw_core == steer_here {
        current_core
    } else {
        raw_core
    };
    (index, core)
}

#[inline]
pub const fn decode_bind_arg(arg: u64) -> (u64, u64, u32) {
    (arg & 0xffff, (arg >> 16) & 0xff, (arg >> 32) as u32)
}

/// Interrupt mode recorded for a device lease (matches `sex_pdx::device::Mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum IrqMode {
    None = 0,
    Msi = 1,
    MsiX = 2,
}

impl IrqMode {
    pub const fn name(self) -> &'static str {
        match self {
            IrqMode::None => "none",
            IrqMode::Msi => "msi",
            IrqMode::MsiX => "msix",
        }
    }
}

/// Hardware-free lease metadata stored per recorded device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseDesc {
    pub slot: u64,
    pub vendor: u16,
    pub device: u16,
    pub class: u32,
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub mode: IrqMode,
    pub vectors: u8,
    pub first_bit: u8,
}

impl LeaseDesc {
    /// Construct an unprogrammed lease descriptor from PCI identity and BDF fields.
    #[allow(clippy::too_many_arguments)]
    pub const fn from_pci(
        slot: u64,
        vendor: u16,
        device: u16,
        class: u8,
        subclass: u8,
        prog_if: u8,
        bus: u8,
        dev: u8,
        func: u8,
    ) -> Self {
        Self {
            slot,
            vendor,
            device,
            class: pack_pci_class(class, subclass, prog_if),
            bus,
            dev,
            func,
            mode: IrqMode::None,
            vectors: 0,
            first_bit: 0,
        }
    }

    /// Pack into the 4-word `SYS_DEVICE` `OP_LIST` wire format (identical to `sex_pdx::device::Lease::pack`).
    pub const fn pack(&self) -> [u64; 4] {
        [
            self.slot,
            self.vendor as u64 | ((self.device as u64) << 16) | ((self.class as u64) << 32),
            ((self.bus as u64) << 16) | ((self.dev as u64) << 8) | self.func as u64,
            self.mode as u64 | ((self.vectors as u64) << 8) | ((self.first_bit as u64) << 16),
        ]
    }
}

/// Recorded device lease and its interrupt / FLR restoration metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceRecord {
    pub pd: u32,
    pub lease: LeaseDesc,
    /// Index of the device's first vector in `IrqRouter`.
    pub vector: usize,
    /// Kernel-only mapping of the MSI-X table (`IrqMode::MsiX`).
    pub table: u64,
    /// MSI capability offset, its 64-bit flag and per-vector masking (`IrqMode::Msi`).
    pub msi: u8,
    pub msi_wide: bool,
    pub msi_masking: bool,
    /// MSI-X capability offset, to program it again after a reset.
    pub msix: u8,
    pub ecam: u64,
    /// BOOT's config words (`SAVED_CONFIG_OFFSETS`), the PCIe capability offset (0: none)
    /// and its device control words, put back after a function-level reset.
    pub saved: [u32; 9],
    pub pcie: u8,
    pub devctl: [u32; 2],
}

impl DeviceRecord {
    pub const fn new(pd: u32, lease: LeaseDesc, ecam: u64) -> Self {
        Self {
            pd,
            lease,
            vector: 0,
            table: 0,
            msi: 0,
            msi_wide: false,
            msi_masking: false,
            msix: 0,
            ecam,
            saved: [0; 9],
            pcie: 0,
            devctl: [0; 2],
        }
    }

    #[inline]
    pub const fn vendor_device_word(&self) -> u32 {
        self.lease.vendor as u32 | ((self.lease.device as u32) << 16)
    }

    /// Validate `index` against this lease's vector count and return its IDT vector number.
    #[inline]
    pub const fn validate_vector(&self, index: u64) -> Option<u32> {
        if index >= self.lease.vectors as u64 {
            return None;
        }
        Some((FIRST_VECTOR as usize + self.vector + index as usize) as u32)
    }

    /// Validate `OP_BIND` arguments and return the router vector index.
    #[inline]
    pub const fn validate_bind(&self, index: u64, bit: u64) -> Option<usize> {
        if index >= self.lease.vectors as u64 || bit >= 64 {
            return None;
        }
        Some(self.vector + index as usize)
    }

    #[inline]
    pub const fn msix_entry_addr(&self, index: u64) -> u64 {
        self.table + index * 16
    }

    #[inline]
    pub const fn msi_data_offset(&self) -> u8 {
        if self.msi_wide {
            self.msi + 12
        } else {
            self.msi + 8
        }
    }

    #[inline]
    pub const fn msi_mask_offset(&self) -> u8 {
        if self.msi_wide {
            self.msi + 16
        } else {
            self.msi + 12
        }
    }

    /// Program a plain MSI capability at `cap` for one vector aimed at `apic`, masked.
    pub fn program_msi<C: PciConfigSpace>(
        &mut self,
        dev: &C,
        cap: u8,
        vector: usize,
        bit: u8,
        apic: u32,
    ) -> (bool, bool) {
        let control = dev.read_u32(cap) >> 16;
        let (wide, masking) = (control & 0x80 != 0, control & 0x100 != 0);
        // One vector (MME=0), disabled while written.
        dev.write_u32(cap, dev.read_u32(cap) & !(0x71 << 16));
        dev.write_u32(cap + 4, msi_address(apic));
        let data_at = if wide {
            dev.write_u32(cap + 8, 0);
            cap + 12
        } else {
            cap + 8
        };
        dev.write_u32(data_at, FIRST_VECTOR as u32 + vector as u32);
        if masking {
            dev.write_u32(data_at + 4, dev.read_u32(data_at + 4) | 1);
            dev.write_u32(cap, dev.read_u32(cap) | (1 << 16));
            disable_intx(dev);
        }
        self.msi = cap;
        self.msi_wide = wide;
        self.msi_masking = masking;
        self.vector = vector;
        self.lease.mode = IrqMode::Msi;
        self.lease.vectors = 1;
        self.lease.first_bit = bit;
        (wide, masking)
    }

    /// Aim a plain MSI vector at `apic` if the capability still holds our vector.
    pub fn aim_msi<C: PciConfigSpace>(&self, dev: &C, index: u64, apic: u32) -> bool {
        let Some(ours) = self.validate_vector(index) else {
            return false;
        };
        if dev.read_u32(self.msi_data_offset()) & 0xffff != ours {
            return false;
        }
        dev.write_u32(self.msi + 4, msi_address(apic));
        true
    }

    /// Mask or unmask a plain MSI capability.
    pub fn set_msi_mask<C: PciConfigSpace>(&self, dev: &C, masked: bool) {
        let cap = self.msi;
        if self.msi_masking {
            let at = self.msi_mask_offset();
            let bits = dev.read_u32(at);
            dev.write_u32(at, if masked { bits | 1 } else { bits & !1 });
        } else {
            // No per-vector mask: the enable bit is the mask, and INTx goes off with it.
            let control = dev.read_u32(cap);
            dev.write_u32(
                cap,
                if masked {
                    control & !(1 << 16)
                } else {
                    control | (1 << 16)
                },
            );
            if !masked {
                disable_intx(dev);
            }
        }
    }

    /// Snapshot BOOT's config header words and PCIe device control words for later FLR restore.
    pub fn snapshot<C: PciConfigSpace>(&mut self, dev: &C) {
        for (i, at) in SAVED_CONFIG_OFFSETS.iter().enumerate() {
            self.saved[i] = dev.read_u32(*at);
        }
        if let Some(at) = find_pcie_cap(dev) {
            self.pcie = at;
            self.devctl = [dev.read_u32(at + 8), dev.read_u32(at + 0x28)];
        }
    }

    /// Trigger PCIe Function-Level Reset if this function still matches BOOT's lease
    /// and advertises FLR capability.
    pub fn trigger_flr<C: PciConfigSpace>(&self, dev: &C) -> bool {
        if self.pcie == 0 {
            return false;
        }
        if dev.read_u32(0x00) != self.vendor_device_word() {
            return false;
        }
        if dev.read_u32(self.pcie + 4) & (1 << 28) == 0 {
            return false;
        }
        dev.write_u32(self.pcie + 8, dev.read_u32(self.pcie + 8) | (1 << 15));
        true
    }

    /// Silence a parked lease: MSI/MSI-X off and legacy INTx disabled.
    pub fn park<C: PciConfigSpace>(&self, dev: &C) {
        match self.lease.mode {
            IrqMode::MsiX => dev.write_u32(
                self.msix,
                (dev.read_u32(self.msix) | (0x4000 << 16)) & !(0x8000 << 16),
            ),
            IrqMode::Msi => dev.write_u32(self.msi, dev.read_u32(self.msi) & !(1 << 16)),
            IrqMode::None => {}
        }
        disable_intx(dev);
    }

    /// Restore BOOT's snapshotted config words after FLR (command word last).
    pub fn restore_config<C: PciConfigSpace>(&self, dev: &C) {
        if self.saved[0] != 0 && dev.read_u32(0x00) == self.vendor_device_word() {
            for (i, at) in SAVED_CONFIG_OFFSETS.iter().enumerate().skip(1) {
                dev.write_u32(*at, self.saved[i]);
            }
            if self.pcie != 0 {
                dev.write_u32(self.pcie + 8, self.devctl[0] & 0xffff & !(1 << 15));
                dev.write_u32(self.pcie + 0x28, self.devctl[1] & 0xffff);
            }
            dev.write_u32(0x04, self.saved[0] & 0xffff);
        }
    }

    /// Re-program a plain MSI capability after reset/reclaim, masked.
    pub fn rearm_msi<C: PciConfigSpace>(&self, dev: &C, apic: u32) {
        let data_at = if self.msi_wide {
            dev.write_u32(self.msi + 8, 0);
            self.msi + 12
        } else {
            self.msi + 8
        };
        dev.write_u32(self.msi + 4, msi_address(apic));
        dev.write_u32(data_at, FIRST_VECTOR as u32 + self.vector as u32);
        if self.msi_masking {
            dev.write_u32(data_at + 4, dev.read_u32(data_at + 4) | 1);
            dev.write_u32(self.msi, dev.read_u32(self.msi) | (1 << 16));
        } else {
            dev.write_u32(self.msi, dev.read_u32(self.msi) & !(1 << 16));
        }
    }

    /// Program all MSI-X table entries (masked) for `size` entries, populating the first
    /// `n` entries via `entry_addr_data(i)`, then unmask the function and disable INTx.
    pub fn program_msix<C: PciConfigSpace, M: MsixTableMmio, F>(
        &mut self,
        dev: &C,
        mmio: &M,
        cap: u8,
        table: u64,
        size: u32,
        n: u32,
        vector: usize,
        bit: u8,
        mut entry_addr_data: F,
    ) where
        F: FnMut(u64) -> (u32, u32),
    {
        // Function-masked while the table is written; enabled first so INTx stays off.
        msix_enable_masked(dev, cap);
        for i in 0..size as u64 {
            let base = i * 16;
            mmio.write(table, base + 12, 1);
            if i < n as u64 {
                let (addr, data) = entry_addr_data(i);
                mmio.write(table, base, addr);
                mmio.write(table, base + 4, 0);
                mmio.write(table, base + 8, data);
            }
        }
        msix_unmask_function(dev, cap);
        disable_intx(dev);
        self.table = table;
        self.msix = cap;
        self.vector = vector;
        self.lease.mode = IrqMode::MsiX;
        self.lease.vectors = n as u8;
        self.lease.first_bit = bit;
    }

    /// Aim vector `index` at `apic` (MSI-X or plain MSI). Entries routed through another
    /// table (such as Intel VMD) do not match our IDT vector and stay put.
    pub fn aim_vector<C: PciConfigSpace, M: MsixTableMmio>(
        &self,
        dev: &C,
        mmio: &M,
        index: u64,
        apic: u32,
    ) -> bool {
        let Some(ours) = self.validate_vector(index) else {
            return false;
        };
        match self.lease.mode {
            IrqMode::MsiX => {
                let base = index * 16;
                if mmio.read(self.table, base + 8) != ours {
                    return false;
                }
                let masked = mmio.read(self.table, base + 12);
                // Masked while the address changes, so no message goes out half-written.
                mmio.write(self.table, base + 12, masked | 1);
                mmio.write(self.table, base, msi_address(apic));
                mmio.write(self.table, base + 12, masked);
                true
            }
            IrqMode::Msi => self.aim_msi(dev, index, apic),
            IrqMode::None => false,
        }
    }

    /// Mask or unmask vector `index` (MSI-X or plain MSI).
    pub fn set_vector_mask<C: PciConfigSpace, M: MsixTableMmio>(
        &self,
        dev: &C,
        mmio: &M,
        index: u64,
        masked: bool,
    ) -> bool {
        if self.validate_vector(index).is_none() {
            return false;
        }
        match self.lease.mode {
            IrqMode::MsiX => mmio.write(self.table, index * 16 + 12, masked as u32),
            IrqMode::Msi => self.set_msi_mask(dev, masked),
            IrqMode::None => return false,
        }
        true
    }

    /// Restore BOOT's config words after FLR/reclaim and re-program all vectors masked.
    pub fn rearm_device<C: PciConfigSpace, M: MsixTableMmio>(
        &self,
        dev: &C,
        mmio: &M,
        apic: u32,
    ) {
        self.restore_config(dev);
        match self.lease.mode {
            IrqMode::MsiX => {
                msix_enable_masked(dev, self.msix);
                for i in 0..self.lease.vectors as u64 {
                    let base = i * 16;
                    mmio.write(self.table, base + 12, 1);
                    mmio.write(self.table, base, msi_address(apic));
                    mmio.write(self.table, base + 4, 0);
                    mmio.write(
                        self.table,
                        base + 8,
                        FIRST_VECTOR as u32 + self.vector as u32 + i as u32,
                    );
                }
                msix_unmask_function(dev, self.msix);
            }
            IrqMode::Msi => self.rearm_msi(dev, apic),
            IrqMode::None => return,
        }
        disable_intx(dev);
    }
}

/// Fixed-capacity table of BOOT-recorded device leases.
pub struct RecordTable<const N: usize> {
    slots: [Option<DeviceRecord>; N],
}

impl<const N: usize> RecordTable<N> {
    pub const fn new() -> Self {
        Self { slots: [None; N] }
    }

    pub fn insert(&mut self, record: DeviceRecord) -> bool {
        if let Some(free) = self.slots.iter_mut().find(|r| r.is_none()) {
            *free = Some(record);
            true
        } else {
            false
        }
    }

    pub fn holds_lease(&self, pd: u32) -> bool {
        self.slots.iter().flatten().any(|r| r.pd == pd)
    }

    pub fn find(&self, pd: u32, slot: u64) -> Option<DeviceRecord> {
        self.slots
            .iter()
            .flatten()
            .find(|r| r.pd == pd && r.lease.slot == slot)
            .copied()
    }

    pub fn nth_for_pd(&self, pd: u32, index: usize) -> Option<DeviceRecord> {
        self.slots
            .iter()
            .flatten()
            .filter(|r| r.pd == pd)
            .nth(index)
            .copied()
    }

    /// Unique domain ids holding at least one device lease (0 = unused entry).
    pub fn holders<const M: usize>(&self) -> [u32; M] {
        let mut out = [0u32; M];
        let mut n = 0;
        for r in self.slots.iter().flatten() {
            if n < out.len() && !out[..n].contains(&r.pd) {
                out[n] = r.pd;
                n += 1;
            }
        }
        out
    }

    pub fn iter_pd(&self, pd: u32) -> impl Iterator<Item = &DeviceRecord> {
        self.slots.iter().flatten().filter(move |r| r.pd == pd)
    }

    pub fn iter_pd_mut(&mut self, pd: u32) -> impl Iterator<Item = &mut DeviceRecord> {
        self.slots.iter_mut().flatten().filter(move |r| r.pd == pd)
    }

    /// Pack the `index`-th lease held by `pd` for `OP_LIST`.
    pub fn list_pd(&self, pd: u32, index: u64, max_leases: usize) -> Option<[u64; 4]> {
        self.nth_for_pd(pd, index.min(max_leases as u64) as usize)
            .map(|r| r.lease.pack())
    }

    /// Snapshot BOOT config state for every device leased to `pd`.
    pub fn snapshot_pd<C: PciConfigSpace>(&mut self, pd: u32, mut dev_of: impl FnMut(&DeviceRecord) -> C) {
        for r in self.iter_pd_mut(pd) {
            let dev = dev_of(r);
            r.snapshot(&dev);
        }
    }

    /// Trigger PCIe FLR on every FLR-capable device leased to `pd`. Returns true if any started.
    pub fn trigger_flr_pd<C: PciConfigSpace>(
        &self,
        pd: u32,
        mut dev_of: impl FnMut(&DeviceRecord) -> C,
        mut on_flr: impl FnMut(&LeaseDesc),
    ) -> bool {
        let mut started = false;
        for r in self.iter_pd(pd) {
            if r.trigger_flr(&dev_of(r)) {
                on_flr(&r.lease);
                started = true;
            }
        }
        started
    }

    /// Rearm every held device leased to `pd` after restart and clear stale pending bits.
    pub fn rearm_pd<const M: usize, C: PciConfigSpace, Mm: MsixTableMmio>(
        &self,
        router: &IrqRouter<M>,
        pd: u32,
        apic: u32,
        mmio: &Mm,
        mut is_held: impl FnMut(u32, u32) -> bool,
        mut dev_of: impl FnMut(&DeviceRecord) -> C,
    ) {
        for r in self.iter_pd(pd).filter(|r| is_held(pd, r.lease.slot as u32)) {
            r.rearm_device(&dev_of(r), mmio, apic);
        }
        router.clear_pending(pd);
    }

    /// Set up IRQs for a newly leased PCI device and insert its record into this table.
    /// Returns `(outcome, inserted)`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_device_irqs<
        const M: usize,
        C: PciConfigSpace,
        Mm: MsixTableMmio,
        ProbeBar,
        MapMmio,
        RouteVmd,
        ChildMsi,
    >(
        &mut self,
        router: &IrqRouter<M>,
        dev: &C,
        mmio: &Mm,
        pd: u32,
        lease: LeaseDesc,
        ecam: u64,
        want: u8,
        apic: u32,
        max_vectors_per_service: u32,
        probe_bar: ProbeBar,
        map_mmio: MapMmio,
        route_vmd: RouteVmd,
        child_msi: ChildMsi,
    ) -> (RecordOutcome, bool)
    where
        ProbeBar: FnOnce(u8) -> Option<(u64, u64)>,
        MapMmio: FnOnce(u64, u64) -> u64,
        RouteVmd: FnOnce(u16, u8, u32) -> Option<u16>,
        ChildMsi: FnMut(u16) -> (u32, u32),
    {
        let (record, outcome) = setup_device_irqs(
            router,
            dev,
            mmio,
            pd,
            lease,
            ecam,
            want,
            apic,
            max_vectors_per_service,
            probe_bar,
            map_mmio,
            route_vmd,
            child_msi,
        );
        let inserted = self.insert(record);
        (outcome, inserted)
    }
}

/// Outcome of BOOT-time IRQ setup for a newly leased PCI device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordOutcome {
    Msix {
        size: u32,
        vectors: u32,
        first_vector: u8,
        first_bit: u8,
        vmd_vector: Option<u16>,
    },
    Msi {
        vector: u8,
        bit: u8,
        wide: bool,
        masking: bool,
    },
    SkipPolling(&'static str),
    SkipMsixTableOrVectors {
        bir: u8,
        offset: u64,
    },
    Silent,
}

/// Pure BOOT-time IRQ setup state machine for a leased PCI device.
#[allow(clippy::too_many_arguments)]
pub fn setup_device_irqs<
    const M: usize,
    C: PciConfigSpace,
    Mm: MsixTableMmio,
    ProbeBar,
    MapMmio,
    RouteVmd,
    ChildMsi,
>(
    router: &IrqRouter<M>,
    dev: &C,
    mmio: &Mm,
    pd: u32,
    lease: LeaseDesc,
    ecam: u64,
    want: u8,
    apic: u32,
    max_vectors_per_service: u32,
    probe_bar: ProbeBar,
    map_mmio: MapMmio,
    route_vmd: RouteVmd,
    mut child_msi: ChildMsi,
) -> (DeviceRecord, RecordOutcome)
where
    ProbeBar: FnOnce(u8) -> Option<(u64, u64)>,
    MapMmio: FnOnce(u64, u64) -> u64,
    RouteVmd: FnOnce(u16, u8, u32) -> Option<u16>,
    ChildMsi: FnMut(u16) -> (u32, u32),
{
    let behind_vmd = ecam != 0;
    let mut record = DeviceRecord::new(pd, lease, ecam);
    let (msi, msix) = if want == 0 {
        (None, None)
    } else {
        capabilities(dev)
    };
    let msi = if behind_vmd { None } else { msi };
    if let Some(cap) = msix {
        let (size, bir, offset) = msix_table_layout(dev, cap);
        let n = (want as u32).min(size);
        let mapping =
            probe_bar(bir).and_then(|(phys, len)| msix_table_mapping(phys, len, offset, size));
        match (mapping, router.allocate(pd, n, max_vectors_per_service)) {
            (Some((page, bytes, page_offset)), Some((vector, bit))) => {
                let via = if behind_vmd {
                    match route_vmd(n as u16, FIRST_VECTOR + vector as u8, apic) {
                        Some(first) => Some(first),
                        None => return (record, RecordOutcome::SkipPolling("vmd_vectors")),
                    }
                } else {
                    None
                };
                let table = map_mmio(page, bytes) + page_offset;
                record.program_msix(dev, mmio, cap, table, size, n, vector, bit, |i| match via {
                    Some(first) => child_msi(first + i as u16),
                    None => (
                        msi_address(apic),
                        (FIRST_VECTOR as usize + vector + i as usize) as u32,
                    ),
                });
                return (
                    record,
                    RecordOutcome::Msix {
                        size,
                        vectors: n,
                        first_vector: FIRST_VECTOR + vector as u8,
                        first_bit: bit,
                        vmd_vector: via,
                    },
                );
            }
            _ => return (record, RecordOutcome::SkipMsixTableOrVectors { bir, offset }),
        }
    } else if let Some(cap) = msi {
        if let Some((vector, bit)) = router.allocate(pd, 1, max_vectors_per_service) {
            let (wide, masking) = record.program_msi(dev, cap, vector, bit, apic);
            return (
                record,
                RecordOutcome::Msi {
                    vector: FIRST_VECTOR + vector as u8,
                    bit,
                    wide,
                    masking,
                },
            );
        }
    } else if want != 0 {
        return (record, RecordOutcome::SkipPolling("no_msi_capability"));
    }
    (record, RecordOutcome::Silent)
}

/// Mask or unmask a device vector, aiming at `local_apic` on unmask.
/// Returns `Ok((mode_name, aimed))` on success.
pub fn op_mask_vector<C: PciConfigSpace, Mm: MsixTableMmio>(
    record: Option<DeviceRecord>,
    dev_of: impl FnOnce(&LeaseDesc) -> C,
    mmio: &Mm,
    index: u64,
    masked: bool,
    local_apic: u32,
) -> Option<(&'static str, bool)> {
    let r = record?;
    r.validate_vector(index)?;
    let dev = dev_of(&r.lease);
    let aimed = !masked && r.aim_vector(&dev, mmio, index, local_apic);
    if !r.set_vector_mask(&dev, mmio, index, masked) {
        return None;
    }
    Some((r.lease.mode.name(), aimed))
}

/// Steer a device vector to a target core's local APIC.
/// Returns `Some((index, core, apic))` on success.
pub fn op_steer_vector<C: PciConfigSpace, Mm: MsixTableMmio>(
    record: Option<DeviceRecord>,
    dev_of: impl FnOnce(&LeaseDesc) -> C,
    mmio: &Mm,
    arg: u64,
    steer_here: u32,
    current_core: u32,
    apic_of: impl FnOnce(u32) -> Option<u32>,
) -> Option<(u64, u32, u32)> {
    let (index, core) = decode_steer_arg(arg, steer_here, current_core);
    let r = record?;
    let apic = apic_of(core)?;
    if r.aim_vector(&dev_of(&r.lease), mmio, index, apic) {
        Some((index, core, apic))
    } else {
        None
    }
}

/// Bind or unbind a device vector to/from an IPC v2 notification.
/// Returns `Ok(None)` on unbind, `Ok(Some((index, nslot, bit)))` on bind, or `Err(code)`.
pub fn op_bind_vector<const M: usize, F>(
    router: &IrqRouter<M>,
    record: Option<DeviceRecord>,
    arg: u64,
    err_invalid: u64,
    signal_target: F,
) -> Result<Option<(u64, u32, u64)>, u64>
where
    F: FnOnce(u32) -> Result<(usize, u32, u32), u64>,
{
    let (index, bit, nslot) = decode_bind_arg(arg);
    let at = record
        .and_then(|r| r.validate_bind(index, bit))
        .ok_or(err_invalid)?;
    if nslot == u32::MAX {
        router.unbind(at);
        return Ok(None);
    }
    let (entry, object, generation) = signal_target(nslot)?;
    router.bind(at, entry as u16, object, generation, bit);
    Ok(Some((index, nslot, bit)))
}

/// Pure syscall 86 (`SYS_DEVICE`) register output + optional diagnostic event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyscallReply {
    pub ret: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub r10: u64,
    pub event: SyscallEvent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyscallEvent {
    None,
    Unmask { mode: &'static str, core: u32, aimed: bool },
    Steer { index: u64, core: u32, apic: u32 },
    Bind { index: u64, nslot: u32, bit: u64 },
}

/// Dispatch `OP_LIST`, `OP_UNMASK`, `OP_MASK`, `OP_STEER`, `OP_BIND`, `OP_TAKE`,
/// `OP_LINE_BIND`, `OP_LINE_MASK`, and `OP_POWER` for `SYS_DEVICE`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_device_syscall<const M: usize, C: PciConfigSpace, Mm: MsixTableMmio>(
    router: &IrqRouter<M>,
    mmio: &Mm,
    pd: u32,
    op: u64,
    a: u64,
    b: u64,
    current_core: u32,
    local_apic: u32,
    err_none: u64,
    err_invalid: u64,
    steer_here: u32,
    list_record: impl FnOnce(u32, u64) -> Option<[u64; 4]>,
    find_record: impl FnOnce(u32, u64) -> Option<DeviceRecord>,
    dev_of: impl FnOnce(&LeaseDesc) -> C,
    apic_of: impl FnOnce(u32) -> Option<u32>,
    signal_target: impl FnOnce(u32) -> Result<(usize, u32, u32), u64>,
    line_call: impl FnOnce(u32, u64, u64, u64) -> u64,
    set_power: impl FnOnce(&LeaseDesc, u64, u64) -> u64,
) -> SyscallReply {
    let mut reply = SyscallReply {
        ret: err_invalid,
        rsi: 0,
        rdx: 0,
        r10: 0,
        event: SyscallEvent::None,
    };
    match op {
        0 => {
            // OP_LIST
            let Some(w) = list_record(pd, a) else {
                reply.ret = err_none;
                return reply;
            };
            reply.ret = w[0];
            reply.rsi = w[1];
            reply.rdx = w[2];
            reply.r10 = w[3];
        }
        1 | 2 => {
            // OP_UNMASK | OP_MASK
            if let Some((mode, aimed)) =
                op_mask_vector(find_record(pd, a), dev_of, mmio, b, op == 2, local_apic)
            {
                reply.ret = 0;
                if op == 1 {
                    reply.event = SyscallEvent::Unmask {
                        mode,
                        core: current_core,
                        aimed,
                    };
                }
            }
        }
        3 => {
            // OP_TAKE
            reply.ret = router.take_pending(pd);
        }
        4 | 5 => {
            // OP_LINE_BIND | OP_LINE_MASK
            reply.ret = line_call(pd, op, a, b);
        }
        6 => {
            // OP_POWER
            if let Some(r) = find_record(pd, a) {
                reply.ret = set_power(&r.lease, r.table, b);
            }
        }
        7 => {
            // OP_STEER
            if let Some((index, core, apic)) = op_steer_vector(
                find_record(pd, a),
                dev_of,
                mmio,
                b,
                steer_here,
                current_core,
                apic_of,
            ) {
                reply.ret = 0;
                reply.event = SyscallEvent::Steer { index, core, apic };
            }
        }
        8 => {
            // OP_BIND
            match op_bind_vector(router, find_record(pd, a), b, err_invalid, signal_target) {
                Ok(Some((index, nslot, bit))) => {
                    reply.ret = 0;
                    reply.event = SyscallEvent::Bind { index, nslot, bit };
                }
                Ok(None) => reply.ret = 0,
                Err(e) => reply.ret = e,
            }
        }
        _ => {}
    }
    reply
}

// ---------------------------------------------------------------------------
// Device manager claim routing, slot allocation, and BAR/class matching rules
// ---------------------------------------------------------------------------

/// Service identity tags for device-owner routing (mirrors `sex_hwdb::Service`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceTag {
    Drive,
    Usb,
    Net,
    Bell,
    Display,
    Input,
    Gpu,
    Saddle,
    Other,
}

/// The domains BOOT started for each driver service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceOwners {
    pub drive: u32,
    pub display: u32,
    pub usb: u32,
    pub net: u32,
    pub bell: u32,
    pub input: u32,
    pub gpu: u32,
    pub saddle: u32,
}

impl ServiceOwners {
    pub const fn owner(&self, service: ServiceTag) -> u32 {
        match service {
            ServiceTag::Drive => self.drive,
            // Older boot graphs ran the xHCI probe inside the drive service.
            ServiceTag::Usb => {
                if self.usb != 0 {
                    self.usb
                } else {
                    self.drive
                }
            }
            ServiceTag::Net => self.net,
            ServiceTag::Bell => self.bell,
            ServiceTag::Display => self.display,
            ServiceTag::Input => self.input,
            ServiceTag::Gpu => self.gpu,
            ServiceTag::Saddle => self.saddle,
            ServiceTag::Other => 0,
        }
    }

    /// Whether a manifest claim for `service` is eligible in this boot configuration.
    #[inline]
    pub const fn service_present(&self, service: ServiceTag) -> bool {
        !matches!(service, ServiceTag::Gpu) || self.gpu != 0
    }
}

/// Lease kind tags for safe-start filtering and claim validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseKind {
    Nvme,
    Xhci,
    Nic,
    Hda,
    Ahci,
    Wifi,
    SerialIo,
    Thunderbolt,
    NvidiaGpu,
    Generic,
    Acp,
    Virtio,
    Display,
    IntelDisplay,
    AmdDisplay,
}

/// Reason a candidate device was skipped during BOOT discovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipReason {
    ServiceAbsent,
    ManifestLimit,
    NoFreeSlot,
    SafeStart,
}

impl SkipReason {
    pub const fn label(self) -> &'static str {
        match self {
            SkipReason::ServiceAbsent => "service_absent",
            SkipReason::ManifestLimit => "manifest_limit",
            SkipReason::NoFreeSlot => "no_free_slot",
            SkipReason::SafeStart => "safe_start",
        }
    }
}

/// Pure BOOT device-discovery state machine: tracks per-service lease counts, NVMe count,
/// safe-start filtering, and claim/slot planning across `N` driver manifests.
pub struct BootDiscovery<const N: usize> {
    held: [u8; N],
    nvme: u32,
    safe_start: bool,
}

impl<const N: usize> BootDiscovery<N> {
    pub const fn new(safe_start: bool) -> Self {
        Self {
            held: [0; N],
            nvme: 0,
            safe_start,
        }
    }

    #[inline]
    pub const fn safe_start(&self) -> bool {
        self.safe_start
    }

    #[inline]
    pub fn note_nvme(&mut self) {
        self.nvme += 1;
    }

    #[inline]
    pub const fn nvme_absent(&self) -> bool {
        self.nvme == 0
    }

    #[inline]
    pub const fn held(&self, index: usize) -> u8 {
        if index < N {
            self.held[index]
        } else {
            0
        }
    }

    /// Plan a claim for manifest `index`, enforcing owner presence, manifest limit,
    /// slot allocation, and safe-start filtering.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_claim<F>(
        &self,
        index: usize,
        owner: u32,
        owner_exists: bool,
        max_devices: u8,
        safe_skip: bool,
        preferred_slot: u64,
        extra_base: u64,
        extra_count: u64,
        is_slot_free: F,
    ) -> Result<(u64, bool), SkipReason>
    where
        F: FnMut(u64) -> bool,
    {
        plan_claim_with_safe_flag(
            owner,
            owner_exists,
            max_devices,
            self.held(index),
            self.safe_start && safe_skip,
            preferred_slot,
            extra_base,
            extra_count,
            is_slot_free,
        )
    }

    /// Record a granted lease for manifest `index`, returning its 1-based ordinal.
    pub fn record_lease(&mut self, index: usize) -> u8 {
        if index < N {
            self.held[index] += 1;
            self.held[index]
        } else {
            0
        }
    }

    #[inline]
    pub const fn irq_vectors(&self, manifest_vectors: u8) -> u8 {
        irq_vectors_for_lease(self.safe_start, manifest_vectors)
    }

    #[inline]
    pub const fn should_reserve_amd_fch(&self, amd_fch: bool, fch_mapped: bool, input_index: usize) -> bool {
        should_reserve_amd_fch_line(amd_fch, self.safe_start, fch_mapped, self.held(input_index))
    }

    /// Resolve the owning domain id for a manifest service using `ServiceOwners` rules
    /// (USB falls back to Drive when no dedicated USB domain was started).
    #[inline]
    pub const fn resolve_usb_owner(usb: u32, drive: u32) -> u32 {
        if usb != 0 { usb } else { drive }
    }
}

/// Safe start skips optional hardware not needed to reach the desktop and disk.
#[inline]
pub const fn is_skipped_in_safe_start(kind: LeaseKind) -> bool {
    matches!(
        kind,
        LeaseKind::Wifi
            | LeaseKind::Hda
            | LeaseKind::Acp
            | LeaseKind::SerialIo
            | LeaseKind::IntelDisplay
    )
}

/// Choose the capability slot for a newly leased device: slot 0 stays 0, the preferred
/// slot is kept for the first device, and additional devices take the first free slot
/// in `extra_base..extra_base + extra_count`. Returns `(slot, is_first)`.
pub fn choose_lease_slot<F>(
    preferred: u64,
    extra_base: u64,
    extra_count: u64,
    mut is_free: F,
) -> Option<(u64, bool)>
where
    F: FnMut(u64) -> bool,
{
    if preferred == 0 {
        return Some((0, true));
    }
    if is_free(preferred) {
        return Some((preferred, true));
    }
    let extra = (extra_base..extra_base + extra_count).find(|&s| is_free(s))?;
    Some((extra, false))
}

/// Validate service presence, manifest device limit, safe-start policy, and slot availability.
#[allow(clippy::too_many_arguments)]
pub fn plan_device_claim<F>(
    owner: u32,
    owner_exists: bool,
    max_devices: u8,
    held_count: u8,
    safe_start: bool,
    kind: LeaseKind,
    preferred_slot: u64,
    extra_base: u64,
    extra_count: u64,
    is_slot_free: F,
) -> Result<(u64, bool), SkipReason>
where
    F: FnMut(u64) -> bool,
{
    plan_claim_with_safe_flag(
        owner,
        owner_exists,
        max_devices,
        held_count,
        safe_start && is_skipped_in_safe_start(kind),
        preferred_slot,
        extra_base,
        extra_count,
        is_slot_free,
    )
}

/// Same as [`plan_device_claim`], when the caller already evaluated `safe_skip`.
#[allow(clippy::too_many_arguments)]
pub fn plan_claim_with_safe_flag<F>(
    owner: u32,
    owner_exists: bool,
    max_devices: u8,
    held_count: u8,
    safe_skip: bool,
    preferred_slot: u64,
    extra_base: u64,
    extra_count: u64,
    is_slot_free: F,
) -> Result<(u64, bool), SkipReason>
where
    F: FnMut(u64) -> bool,
{
    if owner == 0 || !owner_exists {
        return Err(SkipReason::ServiceAbsent);
    }
    if max_devices != 0 && held_count >= max_devices {
        return Err(SkipReason::ManifestLimit);
    }
    let Some((slot, first)) =
        choose_lease_slot(preferred_slot, extra_base, extra_count, is_slot_free)
    else {
        return Err(SkipReason::NoFreeSlot);
    };
    if safe_skip {
        return Err(SkipReason::SafeStart);
    }
    Ok((slot, first))
}

#[inline]
pub const fn pack_pci_class(class: u8, subclass: u8, prog_if: u8) -> u32 {
    ((class as u32) << 16) | ((subclass as u32) << 8) | prog_if as u32
}

#[inline]
pub const fn display_register_class(prog_if: u8) -> u32 {
    0x03_00_00 | prog_if as u32
}

/// Turn on PCI memory space and bus mastering while leaving W1C status bits zero.
#[inline]
pub const fn enable_mem_bus_master(command_word: u32) -> u32 {
    (command_word & 0xFFFF) | 0x0006
}

/// The FCH SMBus function marks an AMD chipset (every Zen part).
#[inline]
pub const fn is_amd_fch(vendor: u16, device: u16) -> bool {
    vendor == 0x1022 && device == 0x790b
}

/// Monitor-only HD Audio is sorted last so a chipset controller takes the sound slot first.
#[inline]
pub const fn should_defer_hda(class: u8, subclass: u8, is_display_audio: bool) -> bool {
    class == 0x04 && subclass == 0x03 && is_display_audio
}

#[inline]
pub const fn should_skip_display_audio(is_display_audio: bool, is_driven: bool) -> bool {
    is_display_audio && !is_driven
}

#[inline]
pub const fn needs_amd_hda_snoop_fix(vendor: u16) -> bool {
    vendor == 0x1002 || vendor == 0x1022
}

#[inline]
pub const fn is_intel_vendor(vendor: u16) -> bool {
    vendor == 0x8086
}

#[inline]
pub const fn is_amd_vendor(vendor: u16) -> bool {
    vendor == 0x1002
}

#[inline]
pub const fn bar_config_offset(bar: u8) -> u8 {
    0x10 + bar * 4
}

#[inline]
pub const fn bar_is_64bit(bar_lo: u32, bar: u8) -> bool {
    ((bar_lo >> 1) & 3) == 2 && bar < 5
}

/// BAR and command register snapshot for invalid-BAR diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarDiag {
    pub bar: u8,
    pub bar_lo: u32,
    pub bar_hi: u32,
    pub cmd: u32,
}

/// Read low/high BAR words and PCI command word for diagnostics when BAR mapping fails.
pub fn read_bar_diag<C: PciConfigSpace>(dev: &C, bar: u8) -> BarDiag {
    let at = bar_config_offset(bar);
    let bar_lo = dev.read_u32(at);
    let bar_hi = if bar_is_64bit(bar_lo, bar) {
        dev.read_u32(at + 4)
    } else {
        0
    };
    let cmd = dev.read_u32(0x04) & 0xffff;
    BarDiag {
        bar,
        bar_lo,
        bar_hi,
        cmd,
    }
}

#[inline]
pub const fn class_view_valid(view_length: u64, registers_end: u64, view_max: u64) -> bool {
    view_length >= registers_end && view_length <= view_max
}

#[inline]
pub const fn should_grant_virtio_dma(first: bool, device_id: u16, virtio_net_id: u16) -> bool {
    first && device_id != virtio_net_id
}

#[inline]
pub const fn irq_vectors_for_lease(safe_start: bool, manifest_vectors: u8) -> u8 {
    if safe_start { 0 } else { manifest_vectors }
}

#[inline]
pub const fn should_reserve_amd_fch_line(
    amd_fch: bool,
    safe_start: bool,
    fch_mapped: bool,
    input_held: u8,
) -> bool {
    amd_fch && !safe_start && fch_mapped && input_held == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;

    struct MockPci {
        words: RefCell<[u32; 64]>,
    }

    impl MockPci {
        fn new() -> Self {
            Self {
                words: RefCell::new([0u32; 64]),
            }
        }
        fn set(&self, offset: u8, val: u32) {
            self.words.borrow_mut()[(offset / 4) as usize] = val;
        }
        fn get(&self, offset: u8) -> u32 {
            self.words.borrow()[(offset / 4) as usize]
        }
    }

    impl PciConfigSpace for MockPci {
        fn read_u32(&self, offset: u8) -> u32 {
            self.get(offset & !3)
        }
        fn write_u32(&self, offset: u8, value: u32) {
            self.set(offset & !3, value);
        }
    }

    fn sample_lease(slot: u64, vendor: u16, device: u16) -> LeaseDesc {
        LeaseDesc {
            slot,
            vendor,
            device,
            class: pack_pci_class(0x01, 0x08, 0x02),
            bus: 1,
            dev: 0,
            func: 0,
            mode: IrqMode::None,
            vectors: 0,
            first_bit: 0,
        }
    }

    #[test]
    fn router_allocates_coalesces_and_takes_pending_bits() {
        let router: IrqRouter<16> = IrqRouter::new();
        assert_eq!(router.allocate(2, 0, 64), None);
        assert_eq!(router.allocate(2, 3, 64), Some((0, 0)));
        assert_eq!(router.allocate(2, 2, 64), Some((3, 3)));
        assert!(!router.pending(2));

        // Deliver vector 0 twice (coalesces into bit 0) and vector 4 once (bit 4).
        let w1 = router.deliver(0, |_, _, _, _| unreachable!()).unwrap();
        assert_eq!(w1, WakeDelivery { pd: 2, bit: 0, first: true });
        let w2 = router.deliver(0, |_, _, _, _| unreachable!()).unwrap();
        assert_eq!(w2, WakeDelivery { pd: 2, bit: 0, first: false });
        let w3 = router.deliver(4, |_, _, _, _| unreachable!()).unwrap();
        assert_eq!(w3, WakeDelivery { pd: 2, bit: 4, first: true });

        assert!(router.pending(2));
        assert_eq!(router.fired(0), 2);
        assert_eq!(router.fired(4), 1);
        assert_eq!(router.take_pending(2), (1 << 0) | (1 << 4));
        assert!(!router.pending(2));
        assert_eq!(router.take_pending(2), 0);
    }

    #[test]
    fn router_rejects_exhaustion_and_oob_domain() {
        let router: IrqRouter<4> = IrqRouter::new();
        assert_eq!(router.allocate(4, 1, 64), None);
        assert_eq!(router.allocate(1, 65, 64), None);
        assert_eq!(router.allocate(1, 60, 64), Some((0, 0)));
        assert_eq!(router.allocate(2, 5, 64), None);
        assert_eq!(router.allocate(2, 4, 64), Some((60, 0)));
    }

    #[test]
    fn router_bound_notification_delivers_and_falls_back_when_stale() {
        let router: IrqRouter<8> = IrqRouter::new();
        let (vec, _) = router.allocate(3, 1, 64).unwrap();
        router.bind(vec, 7, 99, 42, 5);

        let mut seen = None;
        let wake = router.deliver(vec, |entry, obj, gen, mask| {
            seen = Some((entry, obj, gen, mask));
            true
        });
        assert_eq!(wake, None);
        assert_eq!(seen, Some((7, 99, 42, 1 << 5)));
        assert!(!router.pending(3));
        assert_eq!(router.fired(vec), 1);

        // Stale notification returns false -> unbinds and falls back to pending bit + wake.
        let wake = router.deliver(vec, |_, _, _, _| false).unwrap();
        assert_eq!(wake.pd, 3);
        assert_eq!(wake.bit, 0);
        assert!(router.pending(3));
        assert_eq!(router.take_pending(3), 1);
    }

    #[test]
    fn router_level_line_rte_requests_mask_only_when_level_and_bound() {
        let router: IrqRouter<8> = IrqRouter::new();
        assert_eq!(router.level_rte_to_mask(2), None);
        router.store_line_rte(2, false, 7, 0xFEC0_0000);
        assert!(line_rte_is_bound(router.line_rte(2)));
        assert_eq!(router.level_rte_to_mask(2), None);

        router.store_line_rte(3, true, 9, 0xFEC0_0000);
        let rte = router.level_rte_to_mask(3).unwrap();
        assert_eq!(ioapic_rte_address_and_low(rte), (0xFEC0_0000, 0x10 + 18));
    }

    #[test]
    fn line_table_prevents_double_bind_and_duplicate_gsi() {
        let mut lines: LineTable<4> = LineTable::new();
        assert!(lines.insert(Line { pd: 5, vector: 10, bit: 0, apic: 0, gsi: None }));
        assert!(lines.insert(Line { pd: 6, vector: 11, bit: 0, apic: 1, gsi: None }));

        // ISA busy rejected.
        assert_eq!(lines.validate_bind(5, 0, 1, true), None);
        // Valid bind succeeds and commits.
        assert!(lines.validate_bind(5, 0, 7, false).is_some());
        assert!(lines.commit_bind(5, 0, 7));
        // Re-binding same line rejected.
        assert_eq!(lines.validate_bind(5, 0, 8, false), None);
        // Another service taking already-bound GSI 7 rejected.
        assert_eq!(lines.validate_bind(6, 0, 7, false), None);
        // Free GSI 24 succeeds for pd 6.
        assert!(lines.validate_bind(6, 0, 24, false).is_some());
    }

    #[test]
    fn ioapic_entry_lookup_and_rte_encoding() {
        // Max redir = 23 -> 24 entries, base = 0.
        assert_eq!(ioapic_entry_count(23 << 16), 24);
        assert_eq!(ioapic_find_entry(7, 0, 23 << 16), Some(7));
        assert_eq!(ioapic_find_entry(24, 0, 23 << 16), None);
        assert_eq!(ioapic_find_entry(30, 24, 23 << 16), Some(6));

        let low = ioapic_rte_low(4, true, true);
        assert_eq!(low & 0xff, (FIRST_VECTOR as u32) + 4);
        assert_ne!(low & (1 << 15), 0); // level
        assert_ne!(low & (1 << 13), 0); // active low
        assert_ne!(low & (1 << 16), 0); // masked
        assert_eq!(ioapic_mask_value(low, false) & (1 << 16), 0);
        assert_eq!(ioapic_rte_high(3), 3 << 24);
    }

    #[test]
    fn capability_walker_finds_msi_msix_and_pcie_and_breaks_cycles() {
        let dev = MockPci::new();
        dev.set(0x04, CAP_LIST);
        dev.set(0x34, 0x40);
        dev.set(0x40, (CAP_MSI as u32) | (0x50 << 8));
        dev.set(0x50, (CAP_PCIE as u32) | (0x60 << 8));
        dev.set(0x60, (CAP_MSIX as u32) | (0x40 << 8)); // cycle back to 0x40

        assert_eq!(capabilities(&dev), (Some(0x40), Some(0x60)));
        assert_eq!(find_pcie_cap(&dev), Some(0x50));
    }

    #[test]
    fn msix_table_mapping_validates_bounds_and_page_alignment() {
        assert_eq!(
            msix_table_mapping(0xF000_0000, 0x4000, 0x2010, 4),
            Some((0xF000_2000, 0x1000, 0x10))
        );
        // Table spills past BAR length.
        assert_eq!(msix_table_mapping(0xF000_0000, 0x2020, 0x2010, 4), None);
        // Overflow rejected.
        assert_eq!(msix_table_mapping(0xF000_0000, u64::MAX, u64::MAX, 1), None);
    }

    #[test]
    fn msi_programming_masking_aiming_and_rearm() {
        let dev = MockPci::new();
        // 64-bit capable + per-vector masking at cap 0x50.
        dev.set(0x50, (CAP_MSI as u32) | ((0x0180u32) << 16));
        let mut rec = DeviceRecord::new(4, sample_lease(16, 0x8086, 0x1234), 0);

        let (wide, masking) = rec.program_msi(&dev, 0x50, 2, 1, 3);
        assert!(wide && masking);
        assert_eq!(rec.lease.mode, IrqMode::Msi);
        assert_eq!(dev.get(0x54), msi_address(3));
        assert_eq!(dev.get(0x58), 0);
        assert_eq!(dev.get(0x5C), FIRST_VECTOR as u32 + 2);
        assert_eq!(dev.get(0x60) & 1, 1); // masked
        assert_ne!(dev.get(0x04) & INTX_DISABLE, 0);

        // Unmask and aim at APIC 5.
        rec.set_msi_mask(&dev, false);
        assert_eq!(dev.get(0x60) & 1, 0);
        assert!(rec.aim_msi(&dev, 0, 5));
        assert_eq!(dev.get(0x54), msi_address(5));
        // Out of range vector index fails.
        assert!(!rec.aim_msi(&dev, 1, 5));

        // Park disables MSI enable bit; rearm re-programs masked at APIC 1.
        rec.park(&dev);
        assert_eq!(dev.get(0x50) & (1 << 16), 0);
        rec.rearm_msi(&dev, 1);
        assert_eq!(dev.get(0x54), msi_address(1));
        assert_eq!(dev.get(0x60) & 1, 1);
        assert_ne!(dev.get(0x50) & (1 << 16), 0);
    }

    #[test]
    fn flr_snapshot_trigger_and_config_restore() {
        let dev = MockPci::new();
        dev.set(0x00, 0x8086 | (0xABCD << 16));
        dev.set(0x04, CAP_LIST | 0x0006);
        dev.set(0x10, 0xFE00_0000);
        dev.set(0x34, 0x70);
        dev.set(0x70, CAP_PCIE as u32);
        dev.set(0x74, 1 << 28); // FLR capable
        dev.set(0x78, 0x0020);
        dev.set(0x98, 0x0010);

        let mut rec = DeviceRecord::new(7, sample_lease(16, 0x8086, 0xABCD), 0);
        rec.snapshot(&dev);
        assert_eq!(rec.pcie, 0x70);
        assert_eq!(rec.saved[2], 0xFE00_0000);

        assert!(rec.trigger_flr(&dev));
        assert_ne!(dev.get(0x78) & (1 << 15), 0);

        // Simulate reset clearing BAR0 and command register.
        dev.set(0x04, 0);
        dev.set(0x10, 0);
        rec.restore_config(&dev);
        assert_eq!(dev.get(0x10), 0xFE00_0000);
        assert_eq!(dev.get(0x04), 0x0006);
        assert_eq!(dev.get(0x78), 0x0020);
    }

    #[test]
    fn record_table_lookup_and_unique_holders() {
        let mut table: RecordTable<4> = RecordTable::new();
        assert!(table.insert(DeviceRecord::new(10, sample_lease(16, 1, 2), 0)));
        assert!(table.insert(DeviceRecord::new(10, sample_lease(160, 1, 3), 0)));
        assert!(table.insert(DeviceRecord::new(20, sample_lease(19, 4, 5), 0)));

        assert!(table.holds_lease(10));
        assert!(!table.holds_lease(99));
        assert_eq!(table.find(10, 160).unwrap().lease.device, 3);
        assert_eq!(table.nth_for_pd(10, 1).unwrap().lease.slot, 160);
        assert_eq!(table.holders::<4>(), [10, 20, 0, 0]);
    }

    #[test]
    fn syscall_argument_decoders() {
        assert_eq!(decode_steer_arg(2 | (0xffffu64 << 16), 0xffff, 3), (2, 3));
        assert_eq!(decode_steer_arg(2 | (5u64 << 16), 0xffff, 3), (2, 5));
        assert_eq!(
            decode_bind_arg(1 | (7u64 << 16) | (12u64 << 32)),
            (1, 7, 12)
        );
        assert_eq!(
            decode_line_bind_arg(9 | (1 << 17), 1 << 16, 1 << 17),
            (9, true, true)
        );
        assert_eq!(
            decode_line_bind_arg(9 | (1 << 16), 1 << 16, 1 << 17),
            (9, false, false)
        );
    }

    #[test]
    fn service_owners_and_usb_fallback() {
        let owners = ServiceOwners {
            drive: 2,
            display: 3,
            usb: 0,
            net: 5,
            bell: 6,
            input: 7,
            gpu: 0,
            saddle: 9,
        };
        assert_eq!(owners.owner(ServiceTag::Usb), 2);
        assert!(!owners.service_present(ServiceTag::Gpu));
        assert!(owners.service_present(ServiceTag::Display));
    }

    #[test]
    fn claim_planning_and_slot_allocation() {
        // First device takes preferred slot.
        let r = plan_device_claim(2, true, 2, 0, false, LeaseKind::Nvme, 16, 160, 4, |_| true);
        assert_eq!(r, Ok((16, true)));

        // Second device spills into extra slots.
        let r = plan_device_claim(2, true, 2, 1, false, LeaseKind::Nvme, 16, 160, 4, |s| s >= 161);
        assert_eq!(r, Ok((161, false)));

        // Manifest limit enforced.
        let r = plan_device_claim(2, true, 2, 2, false, LeaseKind::Nvme, 16, 160, 4, |_| true);
        assert_eq!(r, Err(SkipReason::ManifestLimit));

        // Safe start skips Wi-Fi / HDA / IntelDisplay but allows NVMe.
        let r = plan_device_claim(5, true, 0, 0, true, LeaseKind::Wifi, 19, 160, 4, |_| true);
        assert_eq!(r, Err(SkipReason::SafeStart));

        // Missing owner fails before slot check.
        let r = plan_device_claim(0, false, 0, 0, false, LeaseKind::Nic, 19, 160, 4, |_| true);
        assert_eq!(r, Err(SkipReason::ServiceAbsent));

        // Exhausted extra slots fail with NoFreeSlot.
        let r = plan_device_claim(2, true, 0, 1, false, LeaseKind::Nvme, 16, 160, 2, |_| false);
        assert_eq!(r, Err(SkipReason::NoFreeSlot));
    }

    #[test]
    fn bar_class_and_hda_matching_rules() {
        assert!(is_amd_fch(0x1022, 0x790b));
        assert!(!is_amd_fch(0x8086, 0x790b));
        assert!(should_defer_hda(0x04, 0x03, true));
        assert!(!should_defer_hda(0x04, 0x03, false));
        assert!(should_skip_display_audio(true, false));
        assert!(!should_skip_display_audio(true, true));
        assert!(needs_amd_hda_snoop_fix(0x1002));
        assert!(needs_amd_hda_snoop_fix(0x1022));
        assert!(!needs_amd_hda_snoop_fix(0x8086));
        assert_eq!(bar_config_offset(2), 0x18);
        assert!(bar_is_64bit(0x0000_0004, 0));
        assert!(!bar_is_64bit(0x0000_0004, 5));
        assert!(class_view_valid(0x2000, 0x1000, 0x4000));
        assert!(!class_view_valid(0x800, 0x1000, 0x4000));
        assert_eq!(enable_mem_bus_master(0xFFFF_0000), 0x0006);
        assert!(should_reserve_amd_fch_line(true, false, true, 0));
        assert!(!should_reserve_amd_fch_line(true, true, true, 0));

        let dev = MockPci::new();
        dev.set(0x04, 0x1234_0006);
        dev.set(0x10, 0xFE00_0004);
        dev.set(0x14, 0x0000_0010);
        assert_eq!(
            read_bar_diag(&dev, 0),
            BarDiag {
                bar: 0,
                bar_lo: 0xFE00_0004,
                bar_hi: 0x0000_0010,
                cmd: 0x0006,
            }
        );
    }

    struct MockMsix {
        entries: RefCell<[u32; 16]>,
    }

    impl MockMsix {
        fn new() -> Self {
            Self {
                entries: RefCell::new([0u32; 16]),
            }
        }
    }

    impl MsixTableMmio for MockMsix {
        fn read(&self, _table: u64, offset: u64) -> u32 {
            self.entries.borrow()[(offset / 4) as usize]
        }
        fn write(&self, _table: u64, offset: u64, value: u32) {
            self.entries.borrow_mut()[(offset / 4) as usize] = value;
        }
    }

    #[test]
    fn msix_program_aim_mask_and_rearm() {
        let dev = MockPci::new();
        let mmio = MockMsix::new();
        dev.set(0x00, 0x1234 | (0x5678 << 16));
        dev.set(0x04, 0x0006);
        let mut rec = DeviceRecord::new(3, sample_lease(16, 0x1234, 0x5678), 0);

        rec.program_msix(&dev, &mmio, 0x60, 0x1000, 4, 2, 5, 1, |i| {
            (msi_address(0), FIRST_VECTOR as u32 + 5 + i as u32)
        });
        assert_eq!(rec.lease.mode, IrqMode::MsiX);
        assert_eq!(rec.lease.mode.name(), "msix");
        assert_eq!(rec.lease.vectors, 2);
        // Entry 0 programmed and masked.
        assert_eq!(mmio.read(0x1000, 0), msi_address(0));
        assert_eq!(mmio.read(0x1000, 8), FIRST_VECTOR as u32 + 5);
        assert_eq!(mmio.read(0x1000, 12), 1);
        // Unmask and aim vector 1 at APIC 4.
        assert!(rec.set_vector_mask(&dev, &mmio, 1, false));
        assert_eq!(mmio.read(0x1000, 16 + 12), 0);
        assert!(rec.aim_vector(&dev, &mmio, 1, 4));
        assert_eq!(mmio.read(0x1000, 16), msi_address(4));
        // Rearm re-masks and aims at APIC 2.
        rec.rearm_device(&dev, &mmio, 2);
        assert_eq!(mmio.read(0x1000, 0), msi_address(2));
        assert_eq!(mmio.read(0x1000, 12), 1);

        // LeaseDesc::pack wire layout.
        let packed = rec.lease.pack();
        assert_eq!(packed[0], 16);
        assert_eq!(packed[3], (IrqMode::MsiX as u64) | (2 << 8) | (1 << 16));
    }

    struct MockIoApic {
        regs: RefCell<[u32; 64]>,
    }

    impl MockIoApic {
        fn new() -> Self {
            let mut r = [0u32; 64];
            r[1] = 23 << 16; // 24 entries
            // Entry 1 (keyboard) unmasked; entry 7 (AMD GPIO) masked.
            r[(0x10 + 2 * 1) as usize] = 0x21;
            r[(0x10 + 2 * 7) as usize] = 1 << 16;
            Self {
                regs: RefCell::new(r),
            }
        }
    }

    impl IoApicMmio for MockIoApic {
        fn reg(&self, _address: u32, register: u32, write: Option<u32>) -> u32 {
            let mut regs = self.regs.borrow_mut();
            let idx = register as usize;
            if let Some(v) = write {
                regs[idx] = v;
                v
            } else {
                regs[idx]
            }
        }
    }

    #[test]
    fn ioapic_mmio_isa_check_program_and_mask() {
        let io = MockIoApic::new();
        let descs = [IoApicDesc {
            address: 0xFEC0_0000,
            gsi_base: 0,
        }];
        assert!(is_isa_gsi_busy(&io, 1, descs));
        assert!(!is_isa_gsi_busy(&io, 7, descs));
        assert!(!is_isa_gsi_busy(&io, 20, descs));

        let (addr, entry) = program_ioapic_line(&io, 7, descs, 3, 2, true, true).unwrap();
        assert_eq!((addr, entry), (0xFEC0_0000, 7));
        assert_eq!(io.reg(addr, ioapic_reg_high(7), None), 2 << 24);
        assert_ne!(io.reg(addr, ioapic_reg_low(7), None) & (1 << 16), 0);

        let rte = (1u64 << 63) | (1u64 << 62) | ((entry as u64) << 32) | addr as u64;
        set_ioapic_line_mask(&io, rte, false);
        assert_eq!(io.reg(addr, ioapic_reg_low(7), None) & (1 << 16), 0);
    }

    #[test]
    fn boot_discovery_tracks_limits_slots_safe_start_and_fch() {
        let mut disc: BootDiscovery<4> = BootDiscovery::new(false);
        assert!(disc.nvme_absent());
        disc.note_nvme();
        assert!(!disc.nvme_absent());

        let (slot, first) = disc
            .plan_claim(0, 2, true, 1, false, 16, 160, 4, |_| true)
            .unwrap();
        assert_eq!((slot, first), (16, true));
        assert_eq!(disc.record_lease(0), 1);
        assert_eq!(
            disc.plan_claim(0, 2, true, 1, false, 16, 160, 4, |_| true),
            Err(SkipReason::ManifestLimit)
        );
        assert_eq!(SkipReason::ManifestLimit.label(), "manifest_limit");
        assert_eq!(disc.irq_vectors(4), 4);
        assert!(disc.should_reserve_amd_fch(true, true, 2));

        let safe_disc: BootDiscovery<4> = BootDiscovery::new(true);
        assert_eq!(safe_disc.irq_vectors(4), 0);
        assert!(!safe_disc.should_reserve_amd_fch(true, true, 2));
        assert_eq!(
            safe_disc.plan_claim(1, 5, true, 0, true, 19, 160, 4, |_| true),
            Err(SkipReason::SafeStart)
        );
    }

    #[test]
    fn setup_device_irqs_and_syscall_ops_end_to_end() {
        let router: IrqRouter<8> = IrqRouter::new();
        let dev = MockPci::new();
        let mmio = MockMsix::new();
        dev.set(0x04, CAP_LIST);
        dev.set(0x34, 0x50);
        // MSI-X cap at 0x50: table size = 4 (encoded 3), BIR 0, offset 0x1000.
        dev.set(0x50, (CAP_MSIX as u32) | (3u32 << 16));
        dev.set(0x54, 0x1000);

        let lease = LeaseDesc::from_pci(16, 0x144d, 0xa808, 1, 8, 2, 1, 0, 0);
        let (rec, outcome) = setup_device_irqs(
            &router,
            &dev,
            &mmio,
            2,
            lease,
            0,
            2,
            0,
            64,
            |_| Some((0xF000_0000, 0x4000)),
            |page, _| page,
            |_, _, _| None,
            |_| (0, 0),
        );
        assert_eq!(
            outcome,
            RecordOutcome::Msix {
                size: 4,
                vectors: 2,
                first_vector: FIRST_VECTOR,
                first_bit: 0,
                vmd_vector: None,
            }
        );

        let (mode, aimed) = op_mask_vector(Some(rec), |_| &dev, &mmio, 0, false, 3).unwrap();
        assert_eq!((mode, aimed), ("msix", true));

        let steered = op_steer_vector(
            Some(rec),
            |_| &dev,
            &mmio,
            1 | (4u64 << 16),
            0xffff,
            0,
            |core| Some(core * 2),
        );
        assert_eq!(steered, Some((1, 4, 8)));

        let bound = op_bind_vector(&router, Some(rec), 0 | (3u64 << 16) | (9u64 << 32), u64::MAX, |_| {
            Ok((2, 77, 5))
        });
        assert_eq!(bound, Ok(Some((0, 9, 3))));
        let unbind = op_bind_vector(&router, Some(rec), (u32::MAX as u64) << 32, u64::MAX, |_| {
            unreachable!()
        });
        assert_eq!(unbind, Ok(None));
    }

    #[test]
    fn dispatch_device_syscall_covers_all_ops() {
        let router: IrqRouter<8> = IrqRouter::new();
        let mut table: RecordTable<4> = RecordTable::new();
        let dev = MockPci::new();
        let mmio = MockMsix::new();
        dev.set(0x04, CAP_LIST);
        dev.set(0x34, 0x50);
        dev.set(0x50, (CAP_MSIX as u32) | (1u32 << 16));
        dev.set(0x54, 0x1000);

        let lease = LeaseDesc::from_pci(16, 0x8086, 0x100e, 2, 0, 0, 0, 3, 0);
        let (_, inserted) = table.record_device_irqs(
            &router, &dev, &mmio, 4, lease, 0, 1, 0, 64,
            |_| Some((0xF000_0000, 0x4000)), |p, _| p, |_, _, _| None, |_| (0, 0),
        );
        assert!(inserted);

        let list = dispatch_device_syscall(
            &router, &mmio, 4, 0, 0, 0, 0, 0, u64::MAX, u64::MAX - 1, 0xffff,
            |p, i| table.list_pd(p, i, 4), |p, s| table.find(p, s), |_| &dev,
            |_| Some(0), |_| Ok((0, 0, 0)), |_, _, _, _| 0, |_, _, _| 0,
        );
        assert_eq!(list.ret, 16);

        let unmask = dispatch_device_syscall(
            &router, &mmio, 4, 1, 16, 0, 2, 2, u64::MAX, u64::MAX - 1, 0xffff,
            |p, i| table.list_pd(p, i, 4), |p, s| table.find(p, s), |_| &dev,
            |_| Some(2), |_| Ok((0, 0, 0)), |_, _, _, _| 0, |_, _, _| 0,
        );
        assert_eq!(unmask.ret, 0);
        assert_eq!(unmask.event, SyscallEvent::Unmask { mode: "msix", core: 2, aimed: true });

        let bad = dispatch_device_syscall(
            &router, &mmio, 4, 99, 0, 0, 0, 0, u64::MAX, u64::MAX - 1, 0xffff,
            |p, i| table.list_pd(p, i, 4), |p, s| table.find(p, s), |_| &dev,
            |_| None, |_| Err(1), |_, _, _, _| 0, |_, _, _| 0,
        );
        assert_eq!(bad.ret, u64::MAX - 1);
    }
}
