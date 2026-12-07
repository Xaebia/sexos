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
use core::sync::atomic::Ordering;
use sex_kernel_rules::device_routing as dr;
use sex_pdx::device::{
    Lease, ERR_NONE, LINE_ACTIVE_LOW, LINE_EDGE, MAX_LEASES, MAX_LINES, MAX_VECTORS_PER_SERVICE,
    OP_LINE_MASK, STEER_HERE,
};
use x86_64::structures::idt::InterruptStackFrame;

pub use dr::{msi_address as address, FIRST_VECTOR, VECTORS};

static ROUTER: dr::IrqRouter<{ crate::ipc::MAX_DOMAINS }> = dr::IrqRouter::new();
static LINES: spin::Mutex<dr::LineTable<8>> = spin::Mutex::new(dr::LineTable::new());
/// The I/O APIC's index/data pair is one shared window; interrupts are off while held.
static IOAPIC: spin::Mutex<()> = spin::Mutex::new(());
static RECORDS: spin::Mutex<dr::RecordTable<MAX_LEASES>> = spin::Mutex::new(dr::RecordTable::new());

struct KernelIoApic;
impl dr::IoApicMmio for KernelIoApic {
    fn reg(&self, address: u32, register: u32, write: Option<u32>) -> u32 {
        let base = crate::HHDM_REQUEST.response().map_or(0, |h| h.offset) + address as u64;
        unsafe {
            (base as *mut u32).write_volatile(register);
            let window = (base + 0x10) as *mut u32;
            match write {
                Some(v) => {
                    window.write_volatile(v);
                    v
                }
                None => window.read_volatile(),
            }
        }
    }
}

struct KernelMsix;
impl dr::MsixTableMmio for KernelMsix {
    fn read(&self, table: u64, offset: u64) -> u32 {
        unsafe { ((table + offset) as *const u32).read_volatile() }
    }
    fn write(&self, table: u64, offset: u64, value: u32) {
        unsafe { ((table + offset) as *mut u32).write_volatile(value) }
    }
}

impl dr::PciConfigSpace for crate::hal::pci::PciDevice {
    fn read_u32(&self, offset: u8) -> u32 {
        self.read_u32(offset)
    }
    fn write_u32(&self, offset: u8, value: u32) {
        self.write_u32(offset, value);
    }
}

fn pci_device(l: &dr::LeaseDesc, ecam: u64) -> crate::hal::pci::PciDevice {
    crate::hal::pci::PciDevice {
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

fn set_line_mask(rte: u64, masked: bool) {
    let _held = IOAPIC.lock();
    dr::set_ioapic_line_mask(&KernelIoApic, rte, masked);
}

/// BOOT: reserve `n` lines for a service holding a device that may need one.
pub fn reserve_lines(pd: u32, n: u8) {
    LINES.lock().reserve_for_pd(&ROUTER, pd, n, MAX_LINES, MAX_VECTORS_PER_SERVICE, crate::apic::local_id(), |vector, bit| {
        crate::serial_println!("[device.irq.line.reserved] pd={} vector={:#x} bit={}", pd, FIRST_VECTOR as usize + vector, bit);
    });
}

fn with_ioapic<R>(f: impl FnOnce() -> R) -> R {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _held = IOAPIC.lock();
        f()
    })
}

fn line_call(pd: u32, op: u64, index: u64, arg: u64) -> u64 {
    // One owner per input. An ISA input (under 16) the kernel already drives (keyboard,
    // SCI) is unmasked and stays the kernel's; a masked one (the AMD GPIO line 7) is free.
    let apics = crate::apic::IO_APICS.lock();
    let descs = || apics.iter().map(|io| dr::IoApicDesc { address: io.address, gsi_base: io.global_system_interrupt_base });
    match LINES.lock().dispatch_call(
        &ROUTER, pd, op == OP_LINE_MASK, index as usize, arg, LINE_EDGE, LINE_ACTIVE_LOW,
        |rte, masked| with_ioapic(|| dr::set_ioapic_line_mask(&KernelIoApic, rte, masked)),
        |g| with_ioapic(|| dr::is_isa_gsi_busy(&KernelIoApic, g, descs())),
        |l, g, lv, al| with_ioapic(|| dr::program_ioapic_line(&KernelIoApic, g, descs(), l.vector, l.apic, lv, al)),
    ) {
        Ok(Some((line, gsi, level, active_low))) => {
            crate::serial_println!(
                "[device.irq.line.bound] pd={} gsi={} level={} active_low={} vector={:#x} bit={} masked=1",
                pd, gsi, level as u8, active_low as u8, FIRST_VECTOR as usize + line.vector, line.bit
            );
            line.bit as u64
        }
        Ok(None) => 0,
        Err(()) => sex_pdx::ERR_CAP_INVALID,
    }
}

/// Offsets of the MSI and MSI-X capabilities, if the device has them.
pub(crate) fn capabilities(dev: &crate::hal::pci::PciDevice) -> (Option<u8>, Option<u8>) {
    dr::capabilities(dev)
}

/// BOOT: remember a lease devmgr just granted, and give it up to `want` vectors.
pub fn record(pd: u32, slot: u64, dev: &crate::hal::pci::PciDevice, want: u8) {
    // Behind Intel VMD, MSI-X goes through VMD's own table (`vmd::route`); plain MSI
    // is not routed there, so such a device polls.
    assert_eq!(
        crate::ipc::BOOT_PHASE.load(Ordering::Acquire),
        crate::ipc::BootPhase::RegistryBuild as u8,
        "DEVICE_IRQ_AFTER_GENESIS"
    );
    let lease = dr::LeaseDesc::from_pci(
        slot, dev.vendor_id, dev.device_id, dev.class_id, dev.subclass_id, dev.prog_if, dev.bus, dev.dev, dev.func,
    );
    let apic = crate::apic::local_id();
    let (outcome, inserted) = RECORDS.lock().record_device_irqs(
        &ROUTER, dev, &KernelMsix, pd, lease, dev.ecam, want, apic, MAX_VECTORS_PER_SERVICE,
        |bir| dev.probe_boot_bar(bir), crate::boot_memory::kernel_mmio,
        |n, first, ap| crate::vmd::route(dev, n, first, ap), sex_vmd::child_msi,
    );
    match outcome {
        dr::RecordOutcome::Msix { size, vectors, first_vector, first_bit, vmd_vector } => {
            crate::serial_println!(
                "[device.irq.msix] pd={} slot={} {:02x}:{:02x}.{} table_size={} vectors={} first_vector={:#x} first_bit={} apic={} masked=1 vmd_vector={}",
                pd, slot, dev.bus, dev.dev, dev.func, size, vectors, first_vector, first_bit, apic, vmd_vector.map(|v| v as i32).unwrap_or(-1)
            );
        }
        dr::RecordOutcome::Msi { vector, bit, wide, masking } => {
            crate::serial_println!(
                "[device.irq.msi] pd={} slot={} {:02x}:{:02x}.{} vector={:#x} bit={} wide={} masking={} apic={} masked=1",
                pd, slot, dev.bus, dev.dev, dev.func, vector, bit, wide as u8, masking as u8, apic
            );
        }
        dr::RecordOutcome::SkipPolling(reason) => {
            crate::serial_println!("[device.irq.skip] pd={} slot={} reason={} polling=1", pd, slot, reason);
        }
        dr::RecordOutcome::SkipMsixTableOrVectors { bir, offset } => {
            crate::serial_println!("[device.irq.skip] pd={} slot={} reason=msix_table_or_vectors bir={} offset={:#x}", pd, slot, bir, offset);
        }
        dr::RecordOutcome::Silent => {}
    }
    if !inserted {
        crate::serial_println!("[device.lease.unrecorded] pd={} slot={} reason=table_full", pd, slot);
    }
}

/// Whether domain `pd` holds any device lease: a driver service.
pub fn holds_lease(pd: u32) -> bool {
    RECORDS.lock().holds_lease(pd)
}

fn find(pd: u32, slot: u64) -> Option<dr::DeviceRecord> {
    RECORDS.lock().find(pd, slot)
}

/// BOOT, as a restartable service is captured: remember how each of its devices is set up.
pub fn snapshot(pd: u32) {
    RECORDS.lock().snapshot_pd(pd, |r| pci_device(&r.lease, r.ecam));
}

/// A restartable service ended: reset each of its devices that can do a function-level
/// reset (PCIe FLR), with bus mastering already off. True if one started: the caller
/// waits 100 ms before `reset_end` touches the device again (PCIe base spec 6.6.2).
pub fn reset_begin(pd: u32) -> bool {
    // The function must still be the one BOOT leased, and say it can reset itself.
    RECORDS.lock().trigger_flr_pd(pd, |r| pci_device(&r.lease, r.ecam), |l| {
        crate::serial_println!("[device.reset.flr] pd={} {:02x}:{:02x}.{}", pd, l.bus, l.dev, l.func);
    })
}

/// Before a restarted service runs: put back BOOT's config words after a reset, program
/// its interrupt vectors again, every one masked, and forget bits the old run left.
pub fn reset_end(pd: u32) {
    // A parked lease stays silent until it is claimed (`rearm`).
    RECORDS.lock().rearm_pd(
        &ROUTER, pd, crate::apic::local_id(), &KernelMsix,
        crate::lease_handover::held, |r| pci_device(&r.lease, r.ecam),
    );
}

/// A parked lease's function raises nothing: MSI and MSI-X off, the legacy line off.
pub fn park(pd: u32, slot: u64) {
    if let Some(r) = find(pd, slot) {
        r.park(&pci_device(&r.lease, r.ecam));
    }
}

/// A claimed lease starts as a restarted service's does: vectors programmed, all masked.
pub fn rearm(pd: u32, slot: u64) {
    if let Some(r) = find(pd, slot) {
        r.rearm_device(&pci_device(&r.lease, r.ecam), &KernelMsix, crate::apic::local_id());
    }
}

/// Syscall 86. rdi=op; see `sex_pdx::device`.
pub fn syscall(regs: &mut crate::interrupts::SyscallRegs) -> u64 {
    let pd = crate::core_local::CoreLocal::get().current_pd_ref().id;
    let (op, a, b) = (regs.rdi, regs.rsi, regs.rdx);
    // OP_UNMASK aims at the unmasking task's core; OP_STEER takes index | core << 16
    // (STEER_HERE: the caller's core); OP_BIND takes index | bit << 16 | nslot << 32
    // (nslot = 0xffff_ffff unbinds so the vector wakes the main task again).
    let reply = dr::dispatch_device_syscall(
        &ROUTER, &KernelMsix, pd, op, a, b,
        crate::core_local::CoreLocal::get().core_id, crate::apic::local_id(),
        ERR_NONE, sex_pdx::ERR_CAP_INVALID, STEER_HERE,
        |p, i| RECORDS.lock().list_pd(p, i, MAX_LEASES),
        find, |l| pci_device(l, 0), crate::smp::local_apic_of,
        crate::ipc_v2::syscall::signal_target, line_call,
        |l, table, state| crate::pci_power::set_power(&Lease::unpack(l.pack()), table, state),
    );
    regs.rsi = reply.rsi;
    regs.rdx = reply.rdx;
    regs.r10 = reply.r10;
    match reply.event {
        dr::SyscallEvent::Unmask { mode, core, aimed } => {
            crate::serial_println!(
                "[device.irq.unmask] pd={} slot={} vector_index={} mode={} core={} aimed={}",
                pd, a, b, mode, core, aimed as u8
            );
        }
        dr::SyscallEvent::Steer { index, core, apic } => {
            crate::serial_println!(
                "[device.irq.steer] pd={} slot={} vector_index={} core={} apic={}",
                pd, a, index, core, apic
            );
        }
        dr::SyscallEvent::Bind { index, nslot, bit } => {
            crate::serial_println!(
                "[device.irq.bind] pd={} slot={} vector_index={} notification_slot={} bit={}",
                pd, a, index, nslot, bit
            );
        }
        dr::SyscallEvent::None => {}
    }
    reply.ret
}

/// The services holding at least one device lease (0 = unused entry).
pub fn holders() -> [u32; 16] {
    RECORDS.lock().holders()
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
    if let Some(rte) = ROUTER.level_rte_to_mask(index) {
        set_line_mask(rte, true);
    }
    if let Some(wake) = ROUTER.deliver(index, crate::ipc_v2::syscall::signal_bound) {
        if wake.first {
            crate::serial_println!(
                "[device.irq.first] vector={:#x} pd={} bit={}",
                FIRST_VECTOR as usize + index, wake.pd, wake.bit
            );
        }
        if let Some(target) = crate::ipc::DOMAIN_REGISTRY.get(wake.pd) {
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
