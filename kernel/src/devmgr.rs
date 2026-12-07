use crate::capability::{CapabilityData, InterruptCapData, PciCapData, ProtectionDomain};
use crate::hal::{HardwareAbstractionLayer, HAL};
use crate::ipc::DOMAIN_REGISTRY;
use crate::serial_println;
use sex_hwdb::manifest::Lease;
use sex_kernel_rules::device_routing as dr;

// Which device goes to which service is data: the driver manifests in
// `sex_hwdb::manifest`. This file only builds leases of each kind.

pub fn init(
    sexdrive_pd_id: u32,
    sexdisplay_pd_id: u32,
    sexusb_pd_id: u32,
    sexnet_pd_id: u32,
    sexbell_pd_id: u32,
    sexinput_pd_id: u32,
    sexgpu_pd_id: u32,
) {
    serial_println!("DevMgr: Starting hardware discovery...");

    let mut devices = HAL.enumerate_pci();
    // Drives behind Intel VMD (RST "RAID On") join the list as ordinary devices.
    crate::vmd::expand(&mut devices);
    serial_println!("DevMgr: Enumerated {} PCI devices.", devices.len());
    // Link power states before any driver touches its device.
    crate::pci_power::boot(&devices);

    let mut census = sex_hwdb::Census::default();
    for dev in &devices {
        census_line(&mut census, dev);
    }
    serial_println!(
        "[hw.census] devices={} working={} in_progress={} planned={} unsupported={} warnings={}",
        census.devices, census.working, census.in_progress, census.planned, census.unsupported, census.warnings
    );

    // Thunderbolt/USB4 and dock ports that take devices after BOOT.
    crate::hotplug::init(&devices);
    let behind_vmd = devices.iter().any(|d| sex_hwdb::is_vmd(id(d)));
    // The FCH SMBus function marks an AMD chipset (every Zen part).
    let amd_fch = devices
        .iter()
        .any(|d| dr::is_amd_fch(d.vendor_id, d.device_id));
    // Saddle is optional: BOOT spawned it at its fixed id only when its module is present.
    let owner_of = |service: sex_hwdb::Service| {
        use sex_hwdb::Service::*;
        match service {
            Drive => sexdrive_pd_id,
            // Older boot graphs ran the xHCI probe inside the drive service.
            Usb => dr::BootDiscovery::<1>::resolve_usb_owner(sexusb_pd_id, sexdrive_pd_id),
            Net => sexnet_pd_id,
            Bell => sexbell_pd_id,
            Display => sexdisplay_pd_id,
            Input => sexinput_pd_id,
            Gpu => sexgpu_pd_id,
            Saddle => sex_pdx::pci_command::SADDLE_PD,
            _ => 0,
        }
    };
    let mut disc = dr::BootDiscovery::<{ sex_hwdb::manifest::ALL.len() }>::new(crate::safe_start());
    if disc.safe_start() {
        serial_println!("[kernel.safe_start] skipped=dgpu_power_off,iommu,msi,wifi,sound,touchpad,intel_display");
    }
    // Monitor-only HD Audio last, so a chipset controller with analog sound always
    // takes the sound slot first (the order is otherwise PCI order).
    devices.sort_by_key(|d| {
        dr::should_defer_hda(d.class_id, d.subclass_id, crate::device_lease::display_audio(d))
    });
    let manifest_idx = |s: sex_hwdb::Service| {
        sex_hwdb::manifest::ALL.iter().position(|m| m.service == s).unwrap_or(0)
    };
    for dev in devices {
        // A service this boot did not start passes its devices on (the NVIDIA GPU to
        // Display) instead of leaving them unleased.
        let Some((manifest, entry)) =
            sex_hwdb::manifest::claim_present(id(&dev), |s| s != sex_hwdb::Service::Gpu || sexgpu_pd_id != 0)
        else {
            continue;
        };
        let index = manifest_idx(manifest.service);
        if entry.lease == Lease::Nvme {
            disc.note_nvme();
        }
        let owner = owner_of(manifest.service);
        let pd_opt = DOMAIN_REGISTRY.get(owner).filter(|_| owner != 0);
        // The first device keeps the slot its driver always read; later ones of the same
        // service take the next free extra slot, so none ever replaces another.
        // Safe start: nothing that is new on real hardware and not needed to reach the
        // desktop and the disk. The firmware framebuffer still shows the picture.
        let (slot, first) = match disc.plan_claim(
            index,
            owner,
            pd_opt.is_some(),
            manifest.max_devices,
            matches!(entry.lease, Lease::Wifi | Lease::Hda | Lease::Acp | Lease::SerialIo | Lease::IntelDisplay),
            entry.slot,
            sex_pdx::device::EXTRA_SLOT_BASE,
            sex_pdx::device::EXTRA_SLOTS,
            |s| pd_opt.map_or(false, |pd| pd.find_capability(s as u32).is_none()),
        ) {
            Ok(plan) => plan,
            Err(reason) => {
                serial_println!(
                    "[devmgr.lease.skip] {:02x}:{:02x}.{} {:04x}:{:04x} service={} reason={}",
                    dev.bus, dev.dev, dev.func, dev.vendor_id, dev.device_id, manifest.service.name(), reason.label()
                );
                continue;
            }
        };
        let pd = pd_opt.unwrap();
        let leased = match entry.lease {
            Lease::Nvme => nvme_lease(&dev, pd, slot),
            Lease::Xhci => xhci_lease(&dev, pd, slot),
            Lease::Nic => nic_lease(&dev, pd, slot),
            // HDMI/DisplayPort-only audio on a graphics card plays nothing from the
            // speakers; it must not take the sound slot.
            Lease::Hda
                if dr::should_skip_display_audio(
                    crate::device_lease::display_audio(&dev),
                    crate::device_lease::display_audio_driven(&dev),
                ) =>
            {
                serial_println!(
                    "[kernel.cap.class.skip] kind=Hda reason=display_audio vendor={:04x} device={:04x}",
                    dev.vendor_id, dev.device_id
                );
                false
            }
            Lease::Hda => class_lease(&dev, crate::device_lease::Kind::Hda, pd, slot, first),
            Lease::Ahci => class_lease(&dev, crate::device_lease::Kind::Ahci, pd, slot, first),
            Lease::Wifi => class_lease(&dev, crate::device_lease::Kind::Wifi, pd, slot, first),
            Lease::SerialIo => class_lease(&dev, crate::device_lease::Kind::SerialIo, pd, slot, first),
            Lease::Thunderbolt => class_lease(&dev, crate::device_lease::Kind::Thunderbolt, pd, slot, first),
            Lease::NvidiaGpu => class_lease(&dev, crate::device_lease::Kind::NvidiaGpu, pd, slot, first),
            Lease::Generic => class_lease(&dev, crate::device_lease::Kind::Generic, pd, slot, first),
            Lease::Acp => class_lease(&dev, crate::device_lease::Kind::Acp, pd, slot, first),
            Lease::Virtio => virtio(&dev, pd, slot, first),
            Lease::Display => display_lease(&dev, pd),
            Lease::IntelDisplay => {
                display_registers_lease(&dev, pd, slot, 0, sex_pdx::display_frames::INTEL_REGISTERS)
            }
            Lease::AmdDisplay => display_registers_lease(
                &dev,
                pd,
                slot,
                sex_pdx::display_frames::AMD_REGISTER_BAR,
                sex_pdx::display_frames::AMD_REGISTERS,
            ),
        };
        if !leased {
            continue;
        }
        let nth = disc.record_lease(index);
        serial_println!(
            "[devmgr.lease] {:02x}:{:02x}.{} {:04x}:{:04x} service={} pd={} slot={} kind={:?} nth={}",
            dev.bus, dev.dev, dev.func, dev.vendor_id, dev.device_id, manifest.service.name(), owner, slot, entry.lease, nth
        );
        if slot != 0 {
            crate::device_irq::record(owner, slot, &dev, disc.irq_vectors(manifest.vectors));
        }
    }
    for &(service, lines) in sex_hwdb::manifest::LINES {
        if disc.held(manifest_idx(service)) != 0 {
            crate::device_irq::reserve_lines(owner_of(service), lines);
        }
    }
    // AMD laptops: the touchpad's I2C controller and GPIO pin are FCH (ACPI) devices.
    if disc.should_reserve_amd_fch(amd_fch, crate::boot_memory::amd_fch(sexinput_pd_id), manifest_idx(sex_hwdb::Service::Input)) {
        crate::device_irq::reserve_lines(sexinput_pd_id, 1);
    }
    let held_by = |s: sex_hwdb::Service| disc.held(manifest_idx(s));
    {
        use sex_hwdb::Service::*;
        serial_println!(
            "[devmgr.manifest] services={} drive={} usb={} net={} bell={} display={} input={} gpu={} saddle={}",
            sex_hwdb::manifest::ALL.len(),
            held_by(Drive),
            held_by(Usb),
            held_by(Net),
            held_by(Bell),
            held_by(Display),
            held_by(Input),
            held_by(Gpu),
            held_by(Saddle)
        );
    }

    if disc.nvme_absent() {
        serial_println!("[kernel.pci.nvme.absent] behind_vmd={}", behind_vmd as u8);
    }
    serial_println!("DevMgr: Hardware discovery complete.");
}

/// The lease a service holds for `dev`: its identity, the register view, the command
/// bits BOOT allows (if any) and the class word the command path reads the kind from.
fn cap(
    dev: &crate::hal::pci::PciDevice,
    bar0_view: Option<sex_pdx::memory_region::RegionGrant>,
    command: Option<sex_pdx::pci_command::Grant>,
    virtio: Option<sex_pdx::virtio::Layout>,
    class: u32,
    window: (u32, u32),
) -> CapabilityData {
    CapabilityData::Pci(PciCapData {
        bus: dev.bus,
        dev: dev.dev,
        func: dev.func,
        vendor_id: dev.vendor_id,
        device_id: dev.device_id,
        bar0_view,
        command,
        virtio,
        class,
        window,
    })
}

pub fn id(dev: &crate::hal::pci::PciDevice) -> sex_hwdb::Id {
    sex_hwdb::Id {
        vendor: dev.vendor_id,
        device: dev.device_id,
        class: dev.class_id,
        subclass: dev.subclass_id,
        prog_if: dev.prog_if,
        revision: dev.read_u32(0x08) as u8,
    }
}

/// NVMe: BAR0 view; firmware may leave the controller cold with DMA off, so BOOT
/// turns memory space and bus mastering on (the status half is write-one-to-clear).
fn nvme_lease(dev: &crate::hal::pci::PciDevice, pd: &ProtectionDomain, slot: u64) -> bool {
    serial_println!(
        "[kernel.pci.nvme.found] {:02x}:{:02x}.{} vendor={:04x} device={:04x} behind_vmd={}",
        dev.bus, dev.dev, dev.func, dev.vendor_id, dev.device_id, (dev.ecam != 0) as u8
    );
    dev.write_u32(0x04, dr::enable_mem_bus_master(dev.read_u32(0x04)));
    pd.grant_capability(
        slot,
        cap(dev, Some(crate::boot_memory::pci_bar0(pd, dev, slot)), None, None, 0, (0, 0)),
    );
    serial_println!("[kernel.cap.nvme_bar.grant] pd={} slot={}", pd.id, slot);
    true
}

/// xHCIs leased to SexUSB at BOOT (its DMA grant grows by 1 MiB for each extra one).
static XHCI_LEASES: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
pub fn xhci_leases() -> u32 {
    XHCI_LEASES.load(core::sync::atomic::Ordering::Relaxed)
}

fn xhci_lease(dev: &crate::hal::pci::PciDevice, pd: &ProtectionDomain, slot: u64) -> bool {
    let irq_line = (dev.read_u32(0x3C) & 0xFF) as u8;
    // Firmware may leave a controller it does not boot from (Tiger Lake's Type-C xHCI)
    // in D3hot or with memory decoding off; its registers then read all ones.
    let woke = crate::device_lease::wake_d0(dev);
    let command = dev.read_u32(0x04);
    dev.write_u32(0x04, dr::enable_mem_bus_master(command));
    serial_println!(
        "[kernel.pci.xhci.power] {:02x}:{:02x}.{} woke_d0={} command={:#06x}",
        dev.bus, dev.dev, dev.func, woke as u8, command & 0xFFFF
    );
    serial_println!(
        "DevMgr: Discovered USB XHCI ({:02x}:{:02x}.{}) vendor={:04x} device={:04x} bar0={:#x} irq_line={:#x}",
        dev.bus, dev.dev, dev.func, dev.vendor_id, dev.device_id, dev.get_bar(0), irq_line
    );
    // Strict lease boundary: one xHCI PCI capability per driver slot.
    pd.grant_capability(
        slot,
        cap(dev, Some(crate::boot_memory::pci_bar0(pd, dev, slot)), None, None, 0, (0, 0)),
    );
    pd.grant(CapabilityData::Interrupt(InterruptCapData { irq: irq_line }));
    XHCI_LEASES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    serial_println!("DevMgr: Leased XHCI to pd={} slot={}", pd.id, slot);
    true
}

/// Wired Ethernet: only parts whose register layout the driver ABI knows.
fn nic_lease(dev: &crate::hal::pci::PciDevice, pd: &ProtectionDomain, slot: u64) -> bool {
    serial_println!(
        "[kernel.pci.nic.found] {:02x}:{:02x}.{} vendor={:04x} device={:04x}",
        dev.bus, dev.dev, dev.func, dev.vendor_id, dev.device_id
    );
    let Some((view, window)) = crate::boot_memory::nic_lease(pd, dev, slot) else {
        serial_println!(
            "[kernel.cap.nic.skip] reason=unsupported_or_invalid_bar vendor={:04x} device={:04x}",
            dev.vendor_id, dev.device_id
        );
        return false;
    };
    pd.grant_capability(
        slot,
        cap(
            dev,
            Some(view),
            Some(crate::boot_memory::nic_command(pd, dev, slot, view)),
            None,
            0,
            window,
        ),
    );
    serial_println!(
        "[kernel.cap.nic.grant] pd={} slot={} vendor={:04x} device={:04x} model={:?}",
        pd.id, slot, dev.vendor_id, dev.device_id, crate::nic_boot::model(dev.vendor_id, dev.device_id)
    );
    true
}

/// Display controllers: identity only; the picture still comes from firmware.
fn display_lease(dev: &crate::hal::pci::PciDevice, pd: &ProtectionDomain) -> bool {
    serial_println!(
        "DevMgr: Assigning GPU ({:02x}:{:02x}.{}) to sexdisplay",
        dev.bus, dev.dev, dev.func
    );
    pd.grant(cap(dev, None, None, None, 0, (0, 0)));
    true
}

/// Intel or AMD display engine: a read/write view of its display registers so
/// Display can read what firmware lit and talk to the panel over AUX. No command
/// grant (firmware left memory decode on) and no DMA pool.
fn display_registers_lease(
    dev: &crate::hal::pci::PciDevice,
    pd: &ProtectionDomain,
    slot: u64,
    bar: u8,
    length: u64,
) -> bool {
    let Some(view) = crate::boot_memory::display_register_bar(pd, dev, slot, bar, length) else {
        serial_println!(
            "[kernel.cap.display.skip] vendor={:04x} device={:04x} reason=bar{}",
            dev.vendor_id, dev.device_id, bar
        );
        return false;
    };
    pd.grant_capability(
        slot,
        cap(
            dev,
            Some(view),
            None,
            None,
            dr::display_register_class(dev.prog_if),
            (0, view.length as u32),
        ),
    );
    serial_println!(
        "[kernel.cap.display.grant] pd={} slot={} vendor={:04x} device={:04x} bar={} bytes={}",
        pd.id, slot, dev.vendor_id, dev.device_id, bar, view.length
    );
    if dr::is_intel_vendor(dev.vendor_id) {
        crate::boot_memory::intel_scanout(pd, dev);
    }
    if dr::is_amd_vendor(dev.vendor_id) {
        crate::boot_memory::amd_scanout(pd, dev);
        crate::boot_memory::amd_vbios(pd, dev);
    }
    true
}

/// One line per device naming it, the service that owns its kind, and how far that
/// support goes, so a first boot on new hardware says what works. Description only:
/// leases are decided below, never by the table.
fn census_line(census: &mut sex_hwdb::Census, dev: &crate::hal::pci::PciDevice) {
    let id = id(dev);
    let d = census.add(id);
    let model = if d.model.is_empty() {
        sex_hwdb::class_name(id.class, id.subclass, id.prog_if)
    } else {
        d.model
    };
    serial_println!(
        "[hw.device] {:02x}:{:02x}.{} {:04x}:{:04x} class={:02x}{:02x}{:02x} {} {} service={} support={}",
        dev.bus, dev.dev, dev.func, dev.vendor_id, dev.device_id, dev.class_id, dev.subclass_id, dev.prog_if,
        sex_hwdb::vendor_name(id.vendor), model, d.service.name(), d.support.name()
    );
    if let Some(text) = sex_hwdb::advice(id) {
        serial_println!("[hw.warning] {:02x}:{:02x}.{} {}", dev.bus, dev.dev, dev.func, text);
    }
}

/// Modern virtio PCI: the one BAR holding all four register blocks.
fn virtio(dev: &crate::hal::pci::PciDevice, pd: &ProtectionDomain, slot: u64, first: bool) -> bool {
    serial_println!(
        "[kernel.pci.virtio.found] {:02x}:{:02x}.{} product={:#06x}",
        dev.bus, dev.dev, dev.func, dev.device_id
    );
    let Some((bar, layout)) = crate::virtio_boot::layout(dev) else {
        serial_println!(
            "[kernel.cap.virtio.skip] product={:#06x} reason=no_modern_layout",
            dev.device_id
        );
        return false;
    };
    let Some(view) = crate::boot_memory::virtio_bar(pd, dev, slot, bar, &layout) else {
        serial_println!(
            "[kernel.cap.virtio.skip] product={:#06x} reason=invalid_bar bar={}",
            dev.device_id, bar
        );
        return false;
    };
    let command = crate::boot_memory::lease_command(
        pd,
        dev,
        slot,
        view,
        crate::virtio_boot::supported(dev.vendor_id, dev.device_id) && layout.valid(view.length),
        sex_pdx::pci_command::NIC_BITS,
        "virtio",
        sex_pdx::virtio::DMA_REGION_ID,
    );
    pd.grant_capability(slot, cap(dev, Some(view), Some(command), Some(layout), 0, (0, 0)));
    // One DMA pool per service: a second device shares the first one's.
    // sexnet already holds its 256 KiB DMA pool from `boot_memory::init`.
    if dr::should_grant_virtio_dma(first, dev.device_id, sex_pdx::virtio::NET) {
        crate::boot_memory::virtio_dma(pd.id);
    }
    serial_println!(
        "[kernel.cap.virtio.grant] pd={} slot={} product={:#06x} bar={} common={:#x} notify={:#x} isr={:#x} device={:#x} multiplier={}",
        pd.id, slot, dev.device_id, bar, layout.common.offset, layout.notify.offset, layout.isr.offset, layout.device.offset, layout.notify_multiplier
    );
    true
}

/// HD Audio goes to the Bell service, AHCI to the drive service, Intel Wi-Fi to
/// the network service: one BAR view, memory and bus-master command bits, and
/// (for the first device) a DMA pool.
fn class_lease(
    dev: &crate::hal::pci::PciDevice,
    kind: crate::device_lease::Kind,
    pd: &ProtectionDomain,
    slot: u64,
    first: bool,
) -> bool {
    serial_println!(
        "[kernel.pci.class.found] {:02x}:{:02x}.{} kind={:?} vendor={:04x} device={:04x}",
        dev.bus, dev.dev, dev.func, kind, dev.vendor_id, dev.device_id
    );
    // Firmware may leave a part it does not use in D3hot (its BARs or registers read invalid/all ones).
    if kind.wakes() && crate::device_lease::wake_d0(dev) {
        crate::hal::acpi::stall_us(10_000);
        serial_println!(
            "[kernel.pci.class.d0] {:02x}:{:02x}.{} kind={:?}",
            dev.bus, dev.dev, dev.func, kind
        );
    }
    // Firmware may also leave a Serial IO controller it does not use unassigned.
    if kind == crate::device_lease::Kind::SerialIo {
        let _ = dev.assign_boot_bar64(kind.bar());
    }
    let Some((view, window)) = crate::boot_memory::class_bar(pd, dev, slot, kind) else {
        let diag = dr::read_bar_diag(dev, kind.bar());
        let pmcsr = crate::device_lease::pmcsr(dev).unwrap_or(0xffff);
        serial_println!(
            "[kernel.cap.class.skip] {:02x}:{:02x}.{} kind={:?} reason=invalid_bar bar={} bar_lo={:#010x} bar_hi={:#010x} cmd={:#06x} pmcsr={:#06x}",
            dev.bus, dev.dev, dev.func, kind, diag.bar, diag.bar_lo, diag.bar_hi, diag.cmd, pmcsr
        );
        return false;
    };
    if kind == crate::device_lease::Kind::Hda
        && dr::needs_amd_hda_snoop_fix(dev.vendor_id)
        && crate::device_lease::snoop_always(dev)
    {
        serial_println!(
            "[kernel.pci.hda.snoop] {:02x}:{:02x}.{} no_snoop=off",
            dev.bus, dev.dev, dev.func
        );
    }
    if kind == crate::device_lease::Kind::Thunderbolt {
        let ready = crate::device_lease::force_power(dev);
        serial_println!(
            "[kernel.pci.tb.force_power] {:02x}:{:02x}.{} fw_ready={}",
            dev.bus, dev.dev, dev.func, ready >> 31
        );
    }
    let command = crate::boot_memory::lease_command(
        pd,
        dev,
        slot,
        view,
        dr::class_view_valid(view.length, kind.registers_end(), kind.view_max()),
        kind.command_bits(),
        "class",
        kind.dma().0,
    );
    pd.grant_capability(
        slot,
        cap(
            dev,
            Some(view),
            Some(command),
            None,
            kind.class(dr::pack_pci_class(dev.class_id, dev.subclass_id, dev.prog_if)),
            window,
        ),
    );
    if first {
        crate::boot_memory::class_dma(pd.id, kind);
    }
    crate::lease_handover::enroll(pd, slot, dev, &view);
    if first && kind == crate::device_lease::Kind::Hda {
        crate::boot_memory::hda_dsp(pd, dev, view.length);
    }
    serial_println!(
        "[kernel.cap.class.grant] pd={} slot={} kind={:?} bytes={}",
        pd.id, slot, kind, view.length
    );
    true
}
