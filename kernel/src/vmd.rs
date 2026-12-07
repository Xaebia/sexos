//! Intel VMD bus driver (BOOT only). With Intel RST "RAID On", NVMe drives sit
//! in VMD's own PCI domain and the normal bus scan never sees them. For every
//! VMD controller found, map its config window (CFGBAR), let `sex_vmd` number
//! the buses and place every BAR inside VMD's memory windows, and add the
//! devices behind it to the device list. From then on they are ordinary PCI
//! devices whose config space is reached through `PciDevice::ecam`, and the
//! normal leases (NVMe to sexdrive) apply to them unchanged.
//!
//! Interrupts behind VMD go through VMD's own MSI-X table (VMCONFIG MSI remap). Each
//! domain's table is set up here, every entry masked; `route` aims one entry at a CPU
//! vector when `device_irq` gives a device behind VMD its vectors.

use crate::hal::pci::PciDevice;
use crate::serial_println;
use alloc::vec::Vec;
use sex_kernel_rules::pci_rules;
use x86_64::{structures::paging::PageTableFlags, VirtAddr};

/// Devices kept per VMD domain; a laptop has two or three root ports.
const MAX_DEVICES: usize = 32;

/// One VMD domain's interrupt table: the ECAM range of its devices, VMD's MSI-X
/// table (kernel mapping) and the vectors not yet given out.
static REMAPS: spin::Mutex<pci_rules::RemapTable<sex_vmd::Vectors, 4>> =
    spin::Mutex::new(pci_rules::RemapTable::new());

/// BOOT: `n` VMD vectors for `dev` (a device behind VMD), each aimed at CPU vector
/// `cpu_vector + i` on `apic`. Returns the first VMD vector, for the device's MSI-X.
pub fn route(dev: &PciDevice, n: u16, cpu_vector: u8, apic: u32) -> Option<u16> {
    let mut remaps = REMAPS.lock();
    let r = remaps.find_mut(dev.ecam)?;
    let first = r.vectors.take(n)?;
    for i in 0..n as u64 {
        let entry = (r.table + pci_rules::msix_entry_offset(first, i)) as *mut u32;
        unsafe {
            entry.write_volatile(crate::device_irq::address(apic));
            entry.add(1).write_volatile(0);
            entry.add(2).write_volatile(cpu_vector as u32 + i as u32);
            entry.add(3).write_volatile(0);
        }
    }
    Some(first)
}

/// BOOT: VMD's own MSI-X on, every entry masked, MSI remapping on.
fn msi_remap(vmd: &PciDevice, ecam: u64, bytes: u64) {
    if crate::safe_start() {
        serial_println!("[kernel.vmd.msi] remap=0 reason=safe_start");
        return;
    }
    let Some(cap) = crate::device_irq::capabilities(vmd).1 else {
        serial_println!("[kernel.vmd.msi] remap=0 reason=no_msix");
        return;
    };
    let (size, bir, offset, table, vmconfig) = match pci_rules::setup_vmd_msix(
        vmd,
        cap,
        sex_vmd::VMCONFIG as u8,
        sex_vmd::VMCONFIG_MSI_REMAP,
        |bir| vmd.probe_boot_bar(bir),
        crate::boot_memory::kernel_mmio,
        |addr| unsafe { (addr as *mut u32).write_volatile(1) },
    ) {
        pci_rules::VmdMsixSetup::Ready { size, bir, offset, table, vmconfig } => {
            (size, bir, offset, table, vmconfig)
        }
        pci_rules::VmdMsixSetup::OutsideBar { bir, offset } => {
            serial_println!(
                "[kernel.vmd.msi] remap=0 reason=table_outside_bar bir={} offset={:#x}",
                bir, offset
            );
            return;
        }
    };
    let vectors = sex_vmd::Vectors::new(size as u16);
    if !REMAPS.lock().insert(ecam, bytes, table, vectors) {
        serial_println!("[kernel.vmd.msi] remap=0 reason=too_many_vmd");
        return;
    }
    serial_println!(
        "[kernel.vmd.msi] remap=1 table_size={} child_vectors={} bir={} offset={:#x} vmconfig={:#x}",
        size, vectors.free(), bir, offset, vmconfig
    );
}

struct Ecam {
    base: u64,
    buses: u16,
}

impl Ecam {
    fn at(&self, bus: u8, dev: u8, func: u8, offset: u16) -> Option<u64> {
        pci_rules::ecam_address(self.base, self.buses, bus, dev, func, offset)
    }
}

impl sex_vmd::ConfigSpace for Ecam {
    fn read(&mut self, bus: u8, dev: u8, func: u8, offset: u16) -> u32 {
        match self.at(bus, dev, func, offset) {
            Some(va) => unsafe { core::ptr::read_volatile(va as *const u32) },
            None => u32::MAX,
        }
    }
    fn write(&mut self, bus: u8, dev: u8, func: u8, offset: u16, value: u32) {
        if let Some(va) = self.at(bus, dev, func, offset) {
            unsafe { core::ptr::write_volatile(va as *mut u32, value) }
        }
    }
}

/// Add the devices behind every VMD controller in `devices` to `devices`.
pub fn expand(devices: &mut Vec<PciDevice>) {
    let controllers: Vec<PciDevice> = devices
        .iter()
        .copied()
        .filter(|d| d.ecam == 0 && sex_vmd::is_vmd(d.vendor_id, d.device_id))
        .collect();
    for vmd in controllers {
        let found = domain(&vmd, devices);
        serial_println!(
            "[kernel.vmd.done] {:02x}:{:02x}.{} device={:04x} added={}",
            vmd.bus, vmd.dev, vmd.func, vmd.device_id, found
        );
    }
}

fn domain(vmd: &PciDevice, devices: &mut Vec<PciDevice>) -> usize {
    let (Some((cfg, cfg_len)), Some((m1, m1_len)), Some((m2, m2_len))) = (
        vmd.probe_boot_bar(0),
        vmd.probe_boot_bar(2),
        vmd.probe_boot_bar(4),
    ) else {
        serial_println!(
            "[kernel.vmd.skip] reason=bars_unassigned cfgbar={:#x} membar1={:#x} membar2={:#x}",
            vmd.get_bar(0), vmd.get_bar(2), vmd.get_bar(4)
        );
        return 0;
    };
    let start = sex_vmd::bus_start(
        vmd.read_u32(sex_vmd::VMCAP as u8),
        vmd.read_u32(sex_vmd::VMCONFIG as u8),
    );
    let win = pci_rules::vmd_bus_window(cfg_len, start);
    let buses = win.map_or(0, |w| w.0);
    serial_println!(
        "[kernel.vmd.found] {:02x}:{:02x}.{} device={:04x} cfgbar={:#x} buses={} first_bus={} membar1={:#x}+{:#x} membar2={:#x}+{:#x}",
        vmd.bus, vmd.dev, vmd.func, vmd.device_id, cfg, buses, start, m1, m1_len, m2, m2_len
    );
    let Some((buses, bytes)) = win else {
        serial_println!("[kernel.vmd.skip] reason=cfgbar_too_small bytes={:#x}", cfg_len);
        return 0;
    };

    // VMD itself must decode its windows and pass DMA through.
    vmd.write_u32(0x04, pci_rules::command_enable_mem_bm(vmd.read_u32(0x04)));

    let Some(va) = crate::memory::va_allocator::allocate_va(bytes as usize) else {
        serial_println!("[kernel.vmd.skip] reason=no_address_space bytes={:#x}", bytes);
        return 0;
    };
    let flags = PageTableFlags::PRESENT
        | PageTableFlags::WRITABLE
        | PageTableFlags::NO_CACHE
        | PageTableFlags::WRITE_THROUGH
        | PageTableFlags::NO_EXECUTE;
    let mapped = crate::memory::manager::GLOBAL_VAS
        .lock()
        .as_mut()
        .map(|vas| vas.map_physical_range(VirtAddr::new(va), cfg, bytes, flags, 0).is_ok())
        .unwrap_or(false);
    if !mapped {
        serial_println!("[kernel.vmd.skip] reason=cfgbar_map_failed");
        return 0;
    }

    let mut ecam = Ecam { base: va, buses };
    let mut out = [sex_vmd::Device::default(); MAX_DEVICES];
    let count = match sex_vmd::configure(
        &mut ecam,
        start,
        buses,
        sex_vmd::Window { base: m1, length: m1_len },
        sex_vmd::Window { base: m2, length: m2_len },
        &mut out,
    ) {
        Ok(n) => n,
        Err(e) => {
            serial_println!("[kernel.vmd.err] {:?}", e);
            return 0;
        }
    };
    msi_remap(vmd, va, bytes);
    let mut added = 0;
    for d in &out[..count] {
        let bar0 = d.bar(0).map(|b| b.address).unwrap_or(0);
        serial_println!(
            "[kernel.vmd.device] bus={:02x} dev={:02x} fn={} vendor={:04x} device={:04x} class={:02x}:{:02x}:{:02x} bridge={} bar0={:#x}",
            start as u16 + d.bus as u16, d.dev, d.func, d.vendor, d.device, d.class, d.subclass, d.prog_if, d.bridge as u8, bar0
        );
        if d.bridge {
            continue;
        }
        devices.push(PciDevice {
            bus: start.wrapping_add(d.bus),
            dev: d.dev,
            func: d.func,
            vendor_id: d.vendor,
            device_id: d.device,
            class_id: d.class,
            subclass_id: d.subclass,
            prog_if: d.prog_if,
            ecam: ecam.at(d.bus, d.dev, d.func, 0).unwrap_or(0),
        });
        added += 1;
    }
    added
}
