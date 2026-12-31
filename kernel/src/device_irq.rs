// SPDX-License-Identifier: GPL-3.0-only
//! Device leases and their message-signalled interrupts (stage D3).
//!
//! BOOT records every device lease devmgr makes, and for a lease whose manifest wants
//! interrupts it programs the device's MSI-X table (or MSI capability) with vectors from
//! `FIRST_VECTOR..FIRST_VECTOR + VECTORS`, aimed at the boot core, every vector masked.
//! The device's legacy INTx line is turned off at the same time.
//!
//! An interrupt sets one bit in the owning service's pending word and wakes its main
//! task; nothing is queued, so a storm costs a bit, not ring space. The driver unmasks
//! the vectors it is ready for and takes the bits through syscall 86 (`SYS_DEVICE`).
//! Nothing here is created after BOOT: the syscall only reads records, flips mask
//! bits of vectors BOOT already gave the caller, and clears the caller's own bits.
//!
//! Each vector is aimed at the core of the task that unmasks it, so a driver homed
//! away from core 0 takes its own interrupts without an IPI hop; `OP_STEER` aims one
//! vector at any core (one queue per core). `OP_BIND` makes a vector signal an IPC v2
//! notification the caller holds instead of the main task, so each per-core worker
//! sleeps on its own queue's interrupt.
//!
//! Lines are the same bits fed by an I/O APIC input instead of a message: BOOT reserves
//! the vector and bit (`sex_hwdb::manifest::LINES`), the service binds the input firmware
//! named once, and a level line is masked here each time it fires (the driver unmasks
//! it after quieting the device), so a wire stuck asserted cannot storm.
//!
//! Without interrupt remapping (D4) a driver that can DMA can also forge an MSI
//! write; that is the same trust a DMA-capable driver already has before the IOMMU.
use crate::hal::pci::PciDevice;
use crate::serial_println;
use core::sync::atomic::Ordering;
pub(crate) use sex_kernel_rules::device_irq_rules::msi_address as address;
use sex_kernel_rules::device_irq_rules::{self as rules, FireOutcome, IrqRouter, Line, LineTable};
pub use sex_kernel_rules::device_irq_rules::{FIRST_VECTOR, VECTORS};
use sex_pdx::{device::*, ERR_CAP_INVALID};
use x86_64::structures::idt::InterruptStackFrame;

const CAP_LIST: u32 = 1 << 20;
const CAP_MSI: u8 = 0x05;
const CAP_PCIE: u8 = 0x10;
const CAP_MSIX: u8 = 0x11;
const INTX_DISABLE: u32 = 1 << 10;

static ROUTER: IrqRouter<{ crate::ipc::MAX_DOMAINS }> = IrqRouter::new();
static LINES: spin::Mutex<LineTable> = spin::Mutex::new(LineTable::new());
/// The I/O APIC's index/data pair is one shared window; interrupts are off while held.
static IOAPIC: spin::Mutex<()> = spin::Mutex::new(());

fn set_bit(v: u32, bit: u32, on: bool) -> u32 {
    if on {
        v | bit
    } else {
        v & !bit
    }
}

fn ioapic(addr: u32, reg: u32, write: Option<u32>) -> u32 {
    let base = crate::HHDM_REQUEST.response().map_or(0, |h| h.offset) + addr as u64;
    unsafe {
        (base as *mut u32).write_volatile(reg);
        let win = (base + 0x10) as *mut u32;
        if let Some(v) = write {
            win.write_volatile(v);
            return v;
        }
        win.read_volatile()
    }
}

/// The I/O APIC address and redirection entry for `gsi`, by each one's own entry count.
/// Caller holds `IOAPIC` with interrupts off.
fn line_entry(gsi: u32) -> Option<(u32, u32)> {
    crate::apic::IO_APICS.lock().iter().find_map(|io| {
        let entries = (ioapic(io.address, 1, None) >> 16 & 0xff) + 1;
        let i = gsi.checked_sub(io.global_system_interrupt_base)?;
        (i < entries).then_some((io.address, i))
    })
}

fn with_ioapic<T>(f: impl FnOnce() -> T) -> T {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _held = IOAPIC.lock();
        f()
    })
}

fn set_line_mask(addr: u32, low: u32, masked: bool) {
    let _held = IOAPIC.lock();
    let v = ioapic(addr, low, None);
    ioapic(addr, low, Some(set_bit(v, 1 << 16, masked)));
}

/// BOOT: reserve `n` lines for a service holding a device that may need one.
pub fn reserve_lines(pd: u32, n: u8) {
    let mut lines = LINES.lock();
    for _ in 0..(n as usize).min(MAX_LINES) {
        let apic = crate::apic::local_id();
        let make = || {
            ROUTER.allocate(pd, 1).map(|(vector, bit)| Line {
                pd,
                vector,
                bit,
                apic,
                gsi: None,
            })
        };
        let Some(l) = lines.reserve_with(make) else {
            break;
        };
        let v = rules::vector_num(l.vector);
        serial_println!(
            "[device.irq.line.reserved] pd={pd} vector={v:#x} bit={}",
            l.bit
        );
    }
}

fn line_call(pd: u32, op: u64, index: u64, arg: u64) -> u64 {
    let mut lines = LINES.lock();
    let gsi = (arg & 0xffff) as u32;
    let taken = lines.gsi_taken(gsi);
    let Some(line) = lines.get_mut(pd, index as usize) else {
        return ERR_CAP_INVALID;
    };
    if op == OP_LINE_MASK {
        let Some((addr, low, _)) = ROUTER.line_rte(line.vector) else {
            return ERR_CAP_INVALID;
        };
        x86_64::instructions::interrupts::without_interrupts(|| {
            set_line_mask(addr, low, arg & 1 != 0)
        });
        return 0;
    }
    if line.gsi.is_some() || taken {
        return ERR_CAP_INVALID;
    }
    let (level, active_low) = (arg & LINE_EDGE == 0, arg & LINE_ACTIVE_LOW != 0);
    let (low, high) = rules::ioapic_rte(line.vector, line.apic, level, active_low);
    // One owner per input; an unmasked ISA input (<16) belongs to the kernel.
    let Some((addr, entry)) = with_ioapic(|| {
        let (a, e) = line_entry(gsi)?;
        let reg = 0x10 + 2 * e;
        if gsi < 16 && ioapic(a, reg, None) & 1 << 16 == 0 {
            return None;
        }
        ioapic(a, reg + 1, Some(high));
        ioapic(a, reg, Some(low));
        Some((a, e))
    }) else {
        return ERR_CAP_INVALID;
    };
    line.gsi = Some(gsi);
    ROUTER.set_line_rte(line.vector, addr, entry, level);
    serial_println!(
        "[device.irq.line.bound] pd={} gsi={} level={} active_low={} vector={:#x} bit={} masked=1",
        pd,
        gsi,
        level as u8,
        active_low as u8,
        rules::vector_num(line.vector),
        line.bit
    );
    line.bit as u64
}

#[derive(Clone, Copy)]
struct Record {
    pd: u32,
    lease: Lease,
    vector: usize,
    table: u64,
    msi: u8,
    msi_wide: bool,
    msi_masking: bool,
    msix: u8,
    ecam: u64,
    saved: [u32; 9],
    pcie: u8,
    devctl: [u32; 2],
}
/// Command/status, cache line, BAR0..5, interrupt line: what a function reset clears.
const SAVED: [u8; 9] = [0x04, 0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20, 0x24, 0x3C];

static RECORDS: spin::Mutex<[Option<Record>; MAX_LEASES]> = spin::Mutex::new([None; MAX_LEASES]);

fn byte(dev: &PciDevice, at: u8) -> u8 {
    (dev.read_u32(at & !3) >> ((at & 3) * 8)) as u8
}

fn walk_caps(dev: &PciDevice, mut visit: impl FnMut(u8, u8)) {
    if dev.read_u32(0x04) & CAP_LIST == 0 {
        return;
    }
    let mut at = byte(dev, 0x34) & !3;
    // At most 48 capabilities fit in config space; a longer chain is a loop.
    for _ in 0..48 {
        if at < 0x40 {
            break;
        }
        visit(byte(dev, at), at);
        at = byte(dev, at + 1) & !3;
    }
}

/// Offsets of the MSI and MSI-X capabilities, if the device has them.
pub(crate) fn capabilities(dev: &PciDevice) -> (Option<u8>, Option<u8>) {
    let (mut msi, mut msix) = (None, None);
    walk_caps(dev, |id, at| match id {
        CAP_MSI => msi = msi.or(Some(at)),
        CAP_MSIX => msix = msix.or(Some(at)),
        _ => {}
    });
    (msi, msix)
}

fn pci_device(l: &Lease, ecam: u64) -> PciDevice {
    PciDevice {
        bus: l.bus,
        dev: l.dev,
        func: l.func,
        vendor_id: l.vendor,
        device_id: l.device,
        class_id: (l.class >> 16) as u8,
        subclass_id: (l.class >> 8) as u8,
        prog_if: l.class as u8,
        ecam,
    }
}

fn disable_intx(dev: &PciDevice) {
    dev.write_u32(0x04, (dev.read_u32(0x04) & 0xffff) | INTX_DISABLE);
}
fn msi_data_at(r: &Record) -> u8 {
    r.msi + 8 + 4 * r.msi_wide as u8
}
fn matches_id(dev: &PciDevice, l: &Lease) -> bool {
    dev.read_u32(0x00) == l.vendor as u32 | (l.device as u32) << 16
}

fn program_msix(dev: &PciDevice, r: &Record, size: u32, apic: u32, via: Option<u16>) {
    // Function-masked while the table is written; enabled first so INTx stays off.
    // BAR-resident MSI-X tables drop MMIO writes while PCI Memory Space (bit 1) is
    // off (UEFI leaves it off on the x17 R1's Killer AX1675x); enable it while
    // programming the table, then restore the original decode bits with INTx off.
    let orig_cmd = dev.read_u32(0x04) & 0xffff;
    if orig_cmd & 0x2 == 0 {
        dev.write_u32(0x04, orig_cmd | 0x2);
    }
    dev.write_u32(r.msix, dev.read_u32(r.msix) | 0xC000 << 16);
    for i in 0..size as u64 {
        let entry = (r.table + i * 16) as *mut u32;
        unsafe {
            entry.add(3).write_volatile(1);
            if i < r.lease.vectors as u64 {
                let (addr, data) = via.map_or_else(
                    || (address(apic), rules::vector_num(r.vector + i as usize)),
                    |first| sex_vmd::child_msi(first + i as u16),
                );
                entry.write_volatile(addr);
                entry.add(1).write_volatile(0);
                entry.add(2).write_volatile(data);
            }
        }
    }
    dev.write_u32(
        r.msix,
        (dev.read_u32(r.msix) | 0x8000 << 16) & !(0x4000 << 16),
    );
    dev.write_u32(0x04, orig_cmd | INTX_DISABLE);
}

fn program_msi(dev: &PciDevice, r: &Record, apic: u32) {
    // One vector (MME=0), disabled while written.
    dev.write_u32(r.msi, dev.read_u32(r.msi) & !(0x71 << 16));
    dev.write_u32(r.msi + 4, address(apic));
    if r.msi_wide {
        dev.write_u32(r.msi + 8, 0);
    }
    let data_at = msi_data_at(r);
    dev.write_u32(data_at, rules::vector_num(r.vector));
    if r.msi_masking {
        dev.write_u32(data_at + 4, dev.read_u32(data_at + 4) | 1);
        dev.write_u32(r.msi, dev.read_u32(r.msi) | 1 << 16);
    }
    disable_intx(dev);
}

/// BOOT: remember a lease devmgr just granted, and give it up to `want` vectors.
pub fn record(pd: u32, slot: u64, dev: &PciDevice, want: u8) {
    // Behind Intel VMD, MSI-X goes through VMD's own table (`vmd::route`); plain MSI
    // is not routed there, so such a device polls.
    let behind_vmd = dev.ecam != 0;
    assert_eq!(
        crate::ipc::BOOT_PHASE.load(Ordering::Acquire),
        crate::ipc::BootPhase::RegistryBuild as u8,
        "DEVICE_IRQ_AFTER_GENESIS"
    );
    let class = (dev.class_id as u32) << 16 | (dev.subclass_id as u32) << 8 | dev.prog_if as u32;
    let lease = Lease {
        slot,
        vendor: dev.vendor_id,
        device: dev.device_id,
        class,
        bus: dev.bus,
        dev: dev.dev,
        func: dev.func,
        mode: Mode::None,
        vectors: 0,
        first_bit: 0,
    };
    let mut rec = Record {
        pd,
        lease,
        table: 0,
        msi: 0,
        msi_wide: false,
        msi_masking: false,
        msix: 0,
        vector: 0,
        ecam: dev.ecam,
        saved: [0; 9],
        pcie: 0,
        devctl: [0; 2],
    };
    let (msi, msix) = (want != 0)
        .then(|| capabilities(dev))
        .unwrap_or((None, None));
    let apic = crate::apic::local_id();
    if let Some(cap) = msix {
        let size = ((dev.read_u32(cap) >> 16) & 0x7ff) + 1;
        let place = dev.read_u32(cap + 4);
        let (bir, offset) = ((place & 7) as u8, (place & !7) as u64);
        let n = (want as u32).min(size);
        let win = dev
            .probe_boot_bar(bir)
            .and_then(|(pa, len)| rules::msix_table_window(pa, offset, size, len));
        if let (Some((page, bytes, off)), Some((vector, bit))) = (win, ROUTER.allocate(pd, n)) {
            let via = behind_vmd
                .then(|| crate::vmd::route(dev, n as u16, FIRST_VECTOR + vector as u8, apic));
            if matches!(via, Some(None)) {
                serial_println!(
                    "[device.irq.skip] pd={pd} slot={slot} reason=vmd_vectors polling=1"
                );
                return keep(rec);
            }
            let via = via.flatten();
            rec.table = crate::boot_memory::kernel_mmio(page, bytes) + off;
            (rec.msix, rec.vector) = (cap, vector);
            (rec.lease.mode, rec.lease.vectors, rec.lease.first_bit) = (Mode::MsiX, n as u8, bit);
            program_msix(dev, &rec, size, apic, via);
            serial_println!(
                "[device.irq.msix] pd={pd} slot={slot} {:02x}:{:02x}.{} table_size={size} vectors={n} first_vector={:#x} first_bit={bit} apic={apic} masked=1 vmd_vector={}",
                dev.bus, dev.dev, dev.func, rules::vector_num(vector), via.map_or(-1, |v| v as i32)
            );
        } else {
            serial_println!("[device.irq.skip] pd={pd} slot={slot} reason=msix_table_or_vectors bir={bir} offset={offset:#x}");
        }
    } else if let Some(cap) = msi.filter(|_| !behind_vmd) {
        if let Some((vector, bit)) = ROUTER.allocate(pd, 1) {
            let ctrl = dev.read_u32(cap) >> 16;
            (rec.msi, rec.msi_wide, rec.msi_masking, rec.vector) =
                (cap, ctrl & 0x80 != 0, ctrl & 0x100 != 0, vector);
            (rec.lease.mode, rec.lease.vectors, rec.lease.first_bit) = (Mode::Msi, 1, bit);
            program_msi(dev, &rec, apic);
            serial_println!(
                "[device.irq.msi] pd={pd} slot={slot} {:02x}:{:02x}.{} vector={:#x} bit={bit} wide={} masking={} apic={apic} masked=1",
                dev.bus, dev.dev, dev.func, rules::vector_num(vector), rec.msi_wide as u8, rec.msi_masking as u8
            );
        }
    } else if want != 0 {
        serial_println!("[device.irq.skip] pd={pd} slot={slot} reason=no_msi_capability polling=1");
    }
    keep(rec);
}

fn keep(record: Record) {
    let (pd, slot) = (record.pd, record.lease.slot);
    if let Some(free) = RECORDS.lock().iter_mut().find(|r| r.is_none()) {
        *free = Some(record);
    } else {
        serial_println!("[device.lease.unrecorded] pd={pd} slot={slot} reason=table_full");
    }
}

/// Whether domain `pd` holds any device lease: a driver service.
pub fn holds_lease(pd: u32) -> bool {
    RECORDS.lock().iter().flatten().any(|r| r.pd == pd)
}

fn find(pd: u32, slot: u64) -> Option<Record> {
    RECORDS
        .lock()
        .iter()
        .flatten()
        .find(|r| r.pd == pd && r.lease.slot == slot)
        .copied()
}

/// Points vector `index` at local APIC `apic`. Only entries that name our own vector
/// directly are moved: one routed through another table (Intel VMD) stays put.
fn aim(r: &Record, index: u64, apic: u32) -> bool {
    if index >= r.lease.vectors as u64 {
        return false;
    }
    let ours = rules::vector_num(r.vector + index as usize);
    match r.lease.mode {
        Mode::MsiX => unsafe {
            let e = (r.table + index * 16) as *mut u32;
            let data = e.add(2).read_volatile();
            if data != ours && r.ecam != 0 {
                return false;
            }
            let masked = e.add(3).read_volatile();
            // Masked while the entry changes; for direct devices, also repair msg_addr_hi/data.
            e.add(3).write_volatile(masked | 1);
            e.write_volatile(address(apic));
            if data != ours {
                e.add(1).write_volatile(0);
                e.add(2).write_volatile(ours);
            }
            e.add(3).write_volatile(masked);
        },
        Mode::Msi => {
            let dev = pci_device(&r.lease, 0);
            if dev.read_u32(msi_data_at(r)) & 0xffff != ours {
                return false;
            }
            dev.write_u32(r.msi + 4, address(apic));
        }
        Mode::None => return false,
    }
    true
}

fn set_mask(r: &Record, index: u64, masked: bool) -> bool {
    if index >= r.lease.vectors as u64 {
        return false;
    }
    match r.lease.mode {
        Mode::MsiX => unsafe {
            ((r.table + index * 16 + 12) as *mut u32).write_volatile(masked as u32);
        },
        Mode::Msi => {
            let dev = pci_device(&r.lease, 0);
            if r.msi_masking {
                let at = msi_data_at(r) + 4;
                dev.write_u32(at, set_bit(dev.read_u32(at), 1, masked));
            } else {
                // No per-vector mask: the enable bit is the mask, and INTx goes off with it.
                dev.write_u32(r.msi, set_bit(dev.read_u32(r.msi), 1 << 16, !masked));
                if !masked {
                    disable_intx(&dev);
                }
            }
        }
        Mode::None => return false,
    }
    true
}

/// BOOT, as a restartable service is captured: remember how each of its devices is set up.
pub fn snapshot(pd: u32) {
    for r in RECORDS.lock().iter_mut().flatten().filter(|r| r.pd == pd) {
        let dev = pci_device(&r.lease, r.ecam);
        for (i, at) in SAVED.iter().enumerate() {
            r.saved[i] = dev.read_u32(*at);
        }
        walk_caps(&dev, |id, at| {
            if id == CAP_PCIE && r.pcie == 0 {
                r.pcie = at;
                r.devctl = [dev.read_u32(at + 8), dev.read_u32(at + 0x28)];
            }
        });
    }
}

/// A restartable service ended: reset each of its devices that can do a function-level
/// reset (PCIe FLR), with bus mastering already off. True if one started: the caller
/// waits 100 ms before `reset_end` touches the device again (PCIe base spec 6.6.2).
pub fn reset_begin(pd: u32) -> bool {
    let mut started = false;
    for r in RECORDS
        .lock()
        .iter()
        .flatten()
        .filter(|r| r.pd == pd && r.pcie != 0)
    {
        let dev = pci_device(&r.lease, r.ecam);
        if !matches_id(&dev, &r.lease) || dev.read_u32(r.pcie + 4) & 1 << 28 == 0 {
            continue;
        }
        dev.write_u32(r.pcie + 8, dev.read_u32(r.pcie + 8) | 1 << 15);
        serial_println!(
            "[device.reset.flr] pd={} {:02x}:{:02x}.{}",
            pd,
            r.lease.bus,
            r.lease.dev,
            r.lease.func
        );
        started = true;
    }
    started
}

/// Before a restarted service runs: put back BOOT's config words after a reset, program
/// its interrupt vectors again, every one masked, and forget bits the old run left.
pub fn reset_end(pd: u32) {
    // A parked lease stays silent until it is claimed (`rearm`).
    for r in RECORDS
        .lock()
        .iter()
        .flatten()
        .filter(|r| r.pd == pd && crate::lease_handover::held(pd, r.lease.slot as u32))
    {
        rearm_one(r);
    }
    ROUTER.clear_pending(pd);
}

/// A parked lease's function raises nothing: MSI and MSI-X off, the legacy line off.
pub fn park(pd: u32, slot: u64) {
    let Some(r) = find(pd, slot) else { return };
    let dev = pci_device(&r.lease, r.ecam);
    match r.lease.mode {
        Mode::MsiX => dev.write_u32(
            r.msix,
            (dev.read_u32(r.msix) | 0x4000 << 16) & !(0x8000 << 16),
        ),
        Mode::Msi => dev.write_u32(r.msi, dev.read_u32(r.msi) & !(1 << 16)),
        Mode::None => {}
    }
    disable_intx(&dev);
}

/// A claimed lease starts as a restarted service's does: vectors programmed, all masked.
pub fn rearm(pd: u32, slot: u64) {
    if let Some(r) = find(pd, slot) {
        rearm_one(&r);
    }
}

fn rearm_one(r: &Record) {
    let dev = pci_device(&r.lease, r.ecam);
    if r.saved[0] != 0 && matches_id(&dev, &r.lease) {
        // Command last, once the BARs decode where they did.
        for (i, at) in SAVED.iter().enumerate().skip(1) {
            dev.write_u32(*at, r.saved[i]);
        }
        if r.pcie != 0 {
            dev.write_u32(r.pcie + 8, r.devctl[0] & 0xffff & !(1 << 15));
            dev.write_u32(r.pcie + 0x28, r.devctl[1] & 0xffff);
        }
        dev.write_u32(0x04, r.saved[0] & 0xffff);
    }
    let apic = crate::apic::local_id();
    match r.lease.mode {
        Mode::MsiX => program_msix(&dev, r, r.lease.vectors as u32, apic, None),
        Mode::Msi => program_msi(&dev, r, apic),
        Mode::None => {}
    }
}

/// Syscall 86. rdi=op; see `sex_pdx::device`.
pub fn syscall(regs: &mut crate::interrupts::SyscallRegs) -> u64 {
    let cl = crate::core_local::CoreLocal::get();
    let pd = cl.current_pd_ref().id;
    let (op, a, b) = (regs.rdi, regs.rsi, regs.rdx);
    (regs.rsi, regs.rdx, regs.r10) = (0, 0, 0);
    match op {
        OP_LIST => {
            let records = RECORDS.lock();
            let Some(r) = records
                .iter()
                .flatten()
                .filter(|r| r.pd == pd)
                .nth(a.min(MAX_LEASES as u64) as usize)
            else {
                return ERR_NONE;
            };
            let w = r.lease.pack();
            (regs.rsi, regs.rdx, regs.r10) = (w[1], w[2], w[3]);
            w[0]
        }
        OP_UNMASK | OP_MASK => {
            let Some(r) = find(pd, a).filter(|r| b < r.lease.vectors as u64) else {
                return ERR_CAP_INVALID;
            };
            // The unmasking task is the one that will wait: its core takes the interrupt.
            let here = op == OP_UNMASK && aim(&r, b, crate::apic::local_id());
            if !set_mask(&r, b, op == OP_MASK) {
                return ERR_CAP_INVALID;
            }
            if op == OP_UNMASK {
                serial_println!(
                    "[device.irq.unmask] pd={} slot={} vector_index={} mode={} core={} aimed={}",
                    pd,
                    a,
                    b,
                    r.lease.mode.name(),
                    cl.core_id,
                    here as u8
                );
            }
            0
        }
        // rsi=slot, rdx=vector index | core << 16 (STEER_HERE: the caller's core).
        OP_STEER => {
            let (i, raw) = (b & 0xffff, (b >> 16) as u32);
            let core = if raw == STEER_HERE { cl.core_id } else { raw };
            let (Some(r), Some(apic)) = (find(pd, a), crate::smp::local_apic_of(core)) else {
                return ERR_CAP_INVALID;
            };
            if !aim(&r, i, apic) {
                return ERR_CAP_INVALID;
            }
            serial_println!(
                "[device.irq.steer] pd={pd} slot={a} vector_index={i} core={core} apic={apic}"
            );
            0
        }
        // rsi=slot, rdx=vector index | notification bit << 16 | notification slot << 32.
        // A notification slot of 0xffff_ffff unbinds: the vector wakes the main task again.
        OP_BIND => {
            let (i, bit, nslot) = (b & 0xffff, (b >> 16) & 0xff, (b >> 32) as u32);
            let Some(r) = find(pd, a).filter(|r| i < r.lease.vectors as u64 && bit < 64) else {
                return ERR_CAP_INVALID;
            };
            let at = r.vector + i as usize;
            if nslot == u32::MAX {
                ROUTER.set_bound(at, None);
                return 0;
            }
            match crate::ipc_v2::syscall::signal_target(nslot) {
                Ok((entry, obj, gen)) => {
                    ROUTER.set_bound(at, Some((entry, obj, gen, bit as u8)));
                    serial_println!("[device.irq.bind] pd={} slot={} vector_index={} notification_slot={} bit={}", pd, a, i, nslot, bit);
                    0
                }
                Err(e) => e,
            }
        }
        OP_TAKE => ROUTER.take_pending(pd),
        OP_LINE_BIND | OP_LINE_MASK => line_call(pd, op, a, b),
        OP_POWER => find(pd, a).map_or(ERR_CAP_INVALID, |r| {
            crate::pci_power::set_power(&r.lease, r.table, b)
        }),
        OP_SLEEP_ACK => crate::pci_power::sleep_ack(pd, a != 0, b),
        _ => ERR_CAP_INVALID,
    }
}

/// The services holding at least one device lease (0 = unused entry).
pub fn holders() -> [u32; 16] {
    let mut out = [0u32; 16];
    let mut n = 0;
    for r in RECORDS.lock().iter().flatten() {
        if n < out.len() && !out[..n].contains(&r.pd) {
            out[n] = r.pd;
            n += 1;
        }
    }
    out
}

/// Whether this domain has interrupt bits it has not taken; a wait returns at once.
pub fn pending(pd: u32) -> bool {
    ROUTER.pending(pd)
}

/// How many interrupts BOOT-programmed vectors have delivered, for diagnostics.
pub fn fired(index: usize) -> u64 {
    ROUTER.fired(index)
}

fn fire(index: usize) {
    // A level line stays asserted until the driver quiets its device: hold it masked.
    if let Some((addr, low, true)) = ROUTER.line_rte(index) {
        set_line_mask(addr, low, true);
    }
    // Every routed interrupt counts as a wake source, also one bound to a notification
    // (a driver that waits on its notification still wakes the machine; #1563).
    if let Some(pd) = ROUTER.route_pd(index) {
        let wake_bit = if matches!(pd, 4 | 5 | 53) {
            crate::hal::acpi::note_input_activity();
            sex_pdx::power::WAKE_HID as u8
        } else {
            sex_pdx::power::WAKE_PME as u8
        };
        crate::hal::acpi::note_wake(wake_bit);
    }
    if let FireOutcome::Pending { pd, bit, first } =
        ROUTER.dispatch(index, crate::ipc_v2::syscall::signal_bound)
    {
        if first {
            serial_println!(
                "[device.irq.first] vector={:#x} pd={} bit={}",
                rules::vector_num(index),
                pd,
                bit
            );
        }
        if let Some(target) = crate::ipc::DOMAIN_REGISTRY.get(pd) {
            let main = target.main_task.load(Ordering::Acquire);
            if !main.is_null() {
                crate::scheduler::unpark_thread(main);
            }
        }
    }
    unsafe {
        crate::interrupts::send_eoi();
    }
}

macro_rules! handlers {
    ($($n:literal)*) => {
        /// One entry per vector: an interrupt handler cannot ask which vector it is.
        pub static HANDLERS: [extern "x86-interrupt" fn(InterruptStackFrame); VECTORS] = [$({
            extern "x86-interrupt" fn h(_frame: InterruptStackFrame) { fire($n) }
            h
        }),*];
    };
}
handlers!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
          32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63);
