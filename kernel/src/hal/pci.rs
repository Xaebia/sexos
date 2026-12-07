use crate::serial_println;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use sex_kernel_rules::pci_rules;

#[derive(Debug, Clone, Copy)]
pub struct PciDevice {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub class_id: u8,
    pub subclass_id: u8,
    pub prog_if: u8,
    /// 0: reached through the legacy config ports. Otherwise the kernel address
    /// of this function's 4 KiB ECAM page (a device behind Intel VMD).
    pub ecam: u64,
}

static NET_DIAG_HTTP_STATUS: AtomicU32 = AtomicU32::new(0);
static NET_DIAG_HTTP_BYTES: AtomicU32 = AtomicU32::new(0);
static NET_DIAG_HTTP_SOURCE: AtomicU8 = AtomicU8::new(0);
static NET_DIAG_HTTP_BODY_LEN: AtomicU32 = AtomicU32::new(0);
static mut NET_DIAG_HTTP_BODY: [u8; 64] = [0u8; 64];

pub fn get_net_diag() -> (u32, u32, u8) {
    (
        NET_DIAG_HTTP_STATUS.load(Ordering::Acquire),
        NET_DIAG_HTTP_BYTES.load(Ordering::Acquire),
        NET_DIAG_HTTP_SOURCE.load(Ordering::Acquire),
    )
}

pub fn get_net_diag_body_len() -> u32 {
    NET_DIAG_HTTP_BODY_LEN.load(Ordering::Acquire)
}

pub fn get_net_diag_body_chunk(idx: usize) -> u64 {
    let len = NET_DIAG_HTTP_BODY_LEN.load(Ordering::Acquire) as usize;
    let body = unsafe { &*core::ptr::addr_of!(NET_DIAG_HTTP_BODY) };
    pci_rules::pack_body_chunk(body, len, idx)
}

struct PortConfig;

impl pci_rules::ConfigSpace for PortConfig {
    fn read_u32(&self, bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
        unsafe { pci_config_read(bus, dev, func, offset) }
    }
    fn write_u32(&self, bus: u8, dev: u8, func: u8, offset: u8, value: u32) {
        unsafe { pci_config_write(bus, dev, func, offset, value) }
    }
}

impl pci_rules::FunctionConfig for PciDevice {
    fn read_u32(&self, offset: u8) -> u32 {
        PciDevice::read_u32(self, offset)
    }
    fn write_u32(&self, offset: u8, value: u32) {
        PciDevice::write_u32(self, offset, value)
    }
}

fn require_registry_build(msg: &str) {
    assert_eq!(
        crate::ipc::BOOT_PHASE.load(Ordering::Acquire),
        crate::ipc::BootPhase::RegistryBuild as u8,
        "{}",
        msg
    );
}

impl PciDevice {
    /// Boot discovery only. Restore both BAR words and the command register;
    /// upper status bits are W1C and must never be echoed into a config write.
    pub fn probe_boot_bar0(&self) -> Option<(u64, u64)> {
        self.probe_boot_bar(0)
    }

    /// Boot discovery only. Restore both BAR words and the command register;
    /// upper status bits are W1C and must never be echoed into a config write.
    pub fn probe_boot_bar(&self, index: u8) -> Option<(u64, u64)> {
        require_registry_build("PCI_PROBE_AFTER_GENESIS");
        let (low, high, mask_low, mask_high) = pci_rules::probe_bar_words(self, index)?;
        crate::pci_bar_bounds::decode_bar0(low, high, mask_low, mask_high)
    }

    /// Boot discovery only. Gives an unassigned 64-bit memory BAR (base 0, as the
    /// Alienware x17's firmware leaves its touchpad's Serial IO controller) an address:
    /// naturally aligned, at least 1 MiB above the end of every 64-bit window that
    /// firmware already placed above 4 GiB on this bus (function BARs, bridge prefetch windows),
    /// below 2^39 (Tiger Lake's physical address width). Linux would take the host
    /// bridge's `_CRS` window, which only the ACPI service can read; firmware packs its
    /// own assignments at the low end of that window, so the space above them is free.
    /// Returns the new base, or None when the BAR is not an empty 64-bit memory BAR.
    pub fn assign_boot_bar64(&self, index: u8) -> Option<u64> {
        require_registry_build("PCI_ASSIGN_AFTER_GENESIS");
        let present = present_functions();
        match pci_rules::assign_bar64(self, self.bus, self.dev, self.func, index, &present, &PortConfig) {
            pci_rules::Bar64Assign::Assigned { base, length, top } => {
                serial_println!(
                    "[pci.bar.assign] {:02x}:{:02x}.{} bar={} base={:#x} length={:#x} top={:#x}",
                    self.bus, self.dev, self.func, index, base, length, top
                );
                Some(base)
            }
            pci_rules::Bar64Assign::Skipped { length, top } => {
                serial_println!(
                    "[pci.bar.assign.skip] {:02x}:{:02x}.{} bar={} length={:#x} top={:#x}",
                    self.bus, self.dev, self.func, index, length, top
                );
                None
            }
            pci_rules::Bar64Assign::NotApplicable => None,
        }
    }

    /// Like `probe_boot_bar`, but a BAR shorter than a page is accepted too.
    pub fn probe_boot_bar_any(&self, index: u8) -> Option<(u64, u64)> {
        require_registry_build("PCI_PROBE_AFTER_GENESIS");
        let (low, high, mask_low, mask_high) = pci_rules::probe_bar_words(self, index)?;
        crate::pci_bar_bounds::decode_bar0(low, high, mask_low, mask_high)
            .or_else(|| crate::pci_bar_bounds::decode_subpage(low, high, mask_low, mask_high))
    }

    pub fn read_u32(&self, offset: u8) -> u32 {
        if self.ecam != 0 {
            return unsafe {
                core::ptr::read_volatile((self.ecam + pci_rules::legacy_reg_offset(offset)) as *const u32)
            };
        }
        unsafe { pci_config_read(self.bus, self.dev, self.func, offset) }
    }

    pub fn write_u32(&self, offset: u8, value: u32) {
        if self.ecam != 0 {
            return unsafe {
                core::ptr::write_volatile(
                    (self.ecam + pci_rules::legacy_reg_offset(offset)) as *mut u32,
                    value,
                )
            };
        }
        unsafe { pci_config_write(self.bus, self.dev, self.func, offset, value) }
    }

    pub fn get_bar(&self, index: u8) -> u64 {
        pci_rules::read_bar_address(self, index)
    }
}

static PCI_CONFIG_LOCK: spin::Mutex<()> = spin::Mutex::new(());

fn config_locked<R>(operation: impl FnOnce() -> R) -> R {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _guard = PCI_CONFIG_LOCK.lock();
        operation()
    })
}

unsafe fn config_read_unlocked(bus: u8, slot: u8, func: u8, offset: u8) -> u32 {
    x86_64::instructions::port::Port::new(0xCF8)
        .write(pci_rules::config_address(bus, slot, func, offset));
    x86_64::instructions::port::Port::new(0xCFC).read()
}

unsafe fn config_write_unlocked(bus: u8, slot: u8, func: u8, offset: u8, value: u32) {
    x86_64::instructions::port::Port::new(0xCF8)
        .write(pci_rules::config_address(bus, slot, func, offset));
    x86_64::instructions::port::Port::new(0xCFC).write(value);
}

pub unsafe fn pci_config_read(bus: u8, slot: u8, func: u8, offset: u8) -> u32 {
    config_locked(|| config_read_unlocked(bus, slot, func, offset))
}

pub unsafe fn pci_config_write(bus: u8, slot: u8, func: u8, offset: u8, value: u32) {
    config_locked(|| config_write_unlocked(bus, slot, func, offset, value))
}

/// Capability authorization precedes this bounded mechanism. One config lock
/// covers identity/read/optional16-bit command write/readback. Status at+6 is
/// never echoed through a32-bit write (its error fields are write-one-to-clear).
pub(crate) fn apply_command(
    update: sex_pdx::pci_command::Update,
) -> Result<sex_pdx::pci_command::Reply, u64> {
    use sex_pdx::pci_command::{Reply, IO};
    config_locked(|| {
        let g = update.grant();
        let r = pci_rules::execute_command(
            g.vendor_id,
            g.device_id,
            |off| unsafe { config_read_unlocked(g.bus, g.device, g.function, off) },
            |val| unsafe {
                x86_64::instructions::port::Port::new(0xCF8)
                    .write(pci_rules::config_address(g.bus, g.device, g.function, 4));
                x86_64::instructions::port::Port::<u16>::new(0xCFC).write(val);
            },
            |b| update.next(b),
        )
        .ok_or(IO)?;
        Ok(Reply { before: r.before, after: r.after, changed: r.changed })
    })
}

/// Every PCI function present, as (bus, device, function, vendor|device id), found by
/// one walk of all 256 buses while the boot registry is built and reused by every boot
/// caller after it (device manager, IOMMU, GPU power, BAR page checks). Each config read
/// is two port accesses, two exits to the hypervisor under KVM: one walk is ~16k exits,
/// which nested CI virtualisation turned into a third of a second per walk, and boot
/// used to walk the bus several times. Functions 1-7 are read only on multi-function
/// devices (header type bit 7), as the GPU and BAR walks already did. Outside the boot
/// registry phase nothing is cached: devices may come and go.
static PRESENT: spin::Mutex<Option<Vec<(u8, u8, u8, u32)>>> = spin::Mutex::new(None);
pub fn present_functions() -> Vec<(u8, u8, u8, u32)> {
    let boot =
        crate::ipc::BOOT_PHASE.load(Ordering::Acquire) == crate::ipc::BootPhase::RegistryBuild as u8;
    if boot {
        if let Some(found) = PRESENT.lock().as_ref() {
            return found.clone();
        }
    }
    let t = crate::boot_cost::now();
    let mut found = Vec::new();
    pci_rules::scan_present(&PortConfig, |b, d, f, id| found.push((b, d, f, id)));
    crate::boot_cost::add(crate::boot_cost::Bucket::PciWalk, t, 1);
    if boot {
        serial_println!("[pci.walk] functions={} cached=1", found.len());
        *PRESENT.lock() = Some(found.clone());
    }
    found
}

pub fn enumerate_bus() -> Vec<PciDevice> {
    require_registry_build("PCI_ENUMERATION_AFTER_GENESIS");
    let mut devices = Vec::new();
    for (bus, slot, func, id) in present_functions() {
        let h = pci_rules::decode_header(id, unsafe { pci_config_read(bus, slot, func, 8) });
        devices.push(PciDevice {
            bus,
            dev: slot,
            func,
            vendor_id: h.vendor_id,
            device_id: h.device_id,
            class_id: h.class_id,
            subclass_id: h.subclass_id,
            prog_if: h.prog_if,
            ecam: 0,
        });
    }

    // Log discovery for XPS 17 target
    for dev in &devices {
        match pci_rules::classify_discovery(dev.vendor_id, dev.device_id, dev.class_id) {
            pci_rules::DiscoveryBanner::IntelIrisXe => {
                serial_println!("HAL: Detected Intel Iris Xe (XPS 17)");
            }
            pci_rules::DiscoveryBanner::SamsungNvme => {
                serial_println!("HAL: Detected Samsung NVMe (XPS 17)");
            }
            // Network Controller (class 0x02) detection — e1000, virtio-net, etc.
            // Marker only: no BAR mapping, no IRQ routing, no driver attach.
            // Discovery only. The BOOT-assigned SexNet domain owns the controller; the kernel
            // never programs NIC registers, rings or frames (DESIGN_GUARDRAILS: no protocol
            // stacks in the kernel).
            pci_rules::DiscoveryBanner::NetworkController => {
                serial_println!(
                    "[pci.net.device] vendor=0x{:04X} device=0x{:04X} class=0x02 subclass=0x{:02X} prog_if=0x{:02X} ok=1 reason=network_controller_detected",
                    dev.vendor_id, dev.device_id, dev.subclass_id, dev.prog_if
                );
                serial_println!(
                    "[pci.net.passive] vendor=0x{:04X} device=0x{:04X} config_writes=0 mmio=0 rings=0 dma=0 packets=0 owner=boot_assigned_sexnet ok=1",
                    dev.vendor_id, dev.device_id
                );
            }
            pci_rules::DiscoveryBanner::Other => {}
        }
    }

    devices
}

/// True when no memory BAR of any PCI function other than `(bus,dev,func,index)`
/// starts inside the 4 KiB page at `page`. BARs are naturally aligned powers of
/// two, so another window overlapping that page must start inside it. Reads BAR
/// registers only; nothing is probed or written.
pub fn page_exclusive(page: u64, bus: u8, dev: u8, func: u8, index: u8) -> bool {
    pci_rules::is_page_exclusive(&PortConfig, &present_functions(), page, bus, dev, func, index)
}
