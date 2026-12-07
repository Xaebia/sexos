// SPDX-License-Identifier: GPL-3.0-only
//! Transition mechanism for immutable device-command authority, not a PCI API.
use crate::capability::{CapabilityData, ProtectionDomain};
use sex_kernel_rules::pci_rules;
use sex_pdx::{display_frames as df, memory_region as m, pci_command as w};

const IDENTITY_CFG: pci_rules::IdentityConfig = pci_rules::IdentityConfig {
    denied: w::DENIED,
    query_window: w::QUERY_WINDOW,
    query_subsystem: w::QUERY_SUBSYSTEM,
    query_nvidia_bars: sex_pdx::nvidia_gpu::QUERY_BARS,
    lease_state: w::LEASE_STATE,
    lease_claim: w::LEASE_CLAIM,
    lease_release: w::LEASE_RELEASE,
    intel_slot: df::INTEL_SLOT,
    intel_max: df::INTEL_REGISTERS,
    amd_slot: df::AMD_SLOT,
    amd_max: df::AMD_REGISTERS,
};

const USB_NET_CFG: pci_rules::UsbNetConfig = pci_rules::UsbNetConfig {
    denied: w::DENIED,
    slot: sex_pdx::usb_net::SLOT,
    region_id: sex_pdx::usb_net::REGION_ID,
    bytes: sex_pdx::usb_net::BYTES,
};

struct Host<'a>(&'a ProtectionDomain);

impl Host<'_> {
    fn pci_cap(&self, slot: u32) -> Option<crate::capability::PciCapData> {
        match self.0.find_capability(slot)?.data {
            CapabilityData::Pci(d) => Some(d),
            _ => None,
        }
    }
}

impl pci_rules::CommandHost for Host<'_> {
    type Update = w::Update;

    fn pd_id(&self) -> u32 {
        self.0.id
    }

    fn decode_slot(&self, raw: u64) -> Option<u32> {
        crate::capability_slot::decode_capability_slot(raw)
    }

    fn pci_lease(&self, slot: u32) -> Option<pci_rules::PciLeaseInfo> {
        let d = self.pci_cap(slot)?;
        let kind = crate::device_lease::Kind::of_class(d.class);
        let view = d.bar0_view.map(|v| pci_rules::ViewInfo {
            region_id: v.region_id,
            length: v.length,
            info_ok: m::resolve_info(Some(&v)).is_ok(),
            rights_exact: v.rights == m::QUERY_VIEW | m::READ | m::WRITE,
            has_dma_base: v.dma_base.is_some(),
            has_peer_pd: v.peer_pd.is_some(),
        });
        // A virtio lease is sized by its register layout, a NIC's by its fixed registers.
        let complete = view.is_some_and(|v| match d.virtio {
            Some(l) => crate::virtio_boot::supported(d.vendor_id, d.device_id) && l.valid(v.length),
            None => v.length >= kind.map_or_else(
                || crate::nic_boot::registers_end(d.vendor_id, d.device_id),
                |k| k.registers_end(),
            ),
        });
        let (dma_region_id, dma_bytes) = pci_rules::select_dma_pool(
            d.virtio.is_some(),
            d.device_id == sex_pdx::virtio::NET,
            (sex_pdx::virtio::DMA_REGION_ID, sex_pdx::virtio::DMA_BYTES),
            kind.map(|k| k.dma()),
            (w::DMA_REGION_ID, w::DMA_BYTES),
        );
        Some(pci_rules::PciLeaseInfo {
            bus: d.bus,
            dev: d.dev,
            func: d.func,
            vendor_id: d.vendor_id,
            device_id: d.device_id,
            class: d.class,
            window: d.window,
            has_command: d.command.is_some(),
            has_virtio: d.virtio.is_some(),
            view,
            view_max: kind.map_or(65536, |k| k.view_max()),
            complete,
            dma_slot: kind.map_or(sex_pdx::SLOT_DMA_REGION, |k| k.dma_slot()) as u32,
            dma_region_id,
            dma_bytes,
            is_nvidia_gpu: kind == Some(crate::device_lease::Kind::NvidiaGpu),
        })
    }

    fn region_info(&self, slot: u32) -> Option<pci_rules::RegionInfo> {
        let CapabilityData::Region(g) = self.0.find_capability(slot)?.data else {
            return None;
        };
        let req = m::ViewRequest {
            offset: 0,
            length: g.length,
            rights: m::QUERY_VIEW | m::READ | m::WRITE | m::DMA_ADDRESS,
        };
        Some(pci_rules::RegionInfo {
            region_id: g.region_id,
            length: g.length,
            has_peer_pd: g.peer_pd.is_some(),
            dma_view_ok: m::resolve_view(Some(&g), req).is_ok(),
        })
    }

    fn lease_held(&self, slot: u32) -> bool {
        // A lease that changes hands answers only while this domain holds it.
        crate::lease_handover::held(self.0.id, slot)
    }

    fn authorize(&self, slot: u32, set: u64, clear: u64) -> Option<(w::Update, (u8, u8, u8, u16, u16), bool)> {
        let d = self.pci_cap(slot)?;
        let u = w::authorize(d.command.as_ref(), self.0.id, set, clear).ok()?;
        let g = u.grant();
        Some((u, (g.bus, g.device, g.function, g.vendor_id, g.device_id), u.needs_dma()))
    }

    fn virtio_page(&self, slot: u32, page: u64) -> Option<[u64; 4]> {
        self.pci_cap(slot)?.virtio?.page(page)
    }

    fn config_read(&self, bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
        unsafe { crate::hal::pci::pci_config_read(bus, dev, func, offset) }
    }

    fn lease_handover(&self, slot: u32, a: u64, b: u64, c: u64) -> [u64; 5] {
        crate::lease_handover::call(self.0, slot, a, b, c)
    }

    fn boot_network(&self) -> Option<[u64; 4]> {
        crate::boot_network::query(self.0.id)
    }

    fn apply_command(&self, slot: u32, update: w::Update, set: u64, clear: u64) -> [u64; 5] {
        match crate::hal::pci::apply_command(update) {
            Ok(r) => {
                crate::serial_println!(
                    "[pci.command.apply] pd={} slot={} before={} after={} set={} clear={} changed={}",
                    self.0.id, slot, r.before, r.after, set, clear, r.changed as u8
                );
                [0, r.before as u64, r.after as u64, r.changed as u64, 0]
            }
            Err(error) => [error, 0, 0, 0, 0],
        }
    }
}

/// Dispatch device identity, window, subsystem, NVIDIA BARs, and lease handover queries.
/// Also supports command-less Intel/AMD display register leases, which `held_device` refuses.
pub fn identity(pd: &ProtectionDomain, slot: u64, a: u64, b: u64, c: u64, d: u64) -> [u64; 5] {
    match pci_rules::handle_identity(&Host(pd), &IDENTITY_CFG, slot, a, b, c, d) {
        pci_rules::IdentityResult::Reply(reply) => reply,
        pci_rules::IdentityResult::Resolved { slot, vendor, product } => {
            crate::serial_println!(
                "[pci.device.identity] pd={} slot={} vendor={} product={} runtime_mint=0",
                pd.id, slot, vendor, product
            );
            [0, vendor as u64, product as u64, 0, 0]
        }
    }
}

/// Where the held virtio device's register blocks sit inside its leased view.
pub fn virtio_layout(
    pd: &ProtectionDomain,
    slot: u64,
    page: u64,
    a: u64,
    b: u64,
    c: u64,
) -> [u64; 5] {
    pci_rules::handle_virtio_layout(&Host(pd), w::DENIED, slot, page, a, b, c)
}

/// Read BOOT data only after the exact held device lease passes sex-pdx checks.
/// A USB network adapter's frames come through BOOT's shared region with SexUSB, not a
/// PCI lease: holding that exact region also lets the network owner read its settings.
pub fn network_config(pd: &ProtectionDomain, slot: u64, a: u64, b: u64, c: u64, d: u64) -> [u64; 5] {
    let Some(reply) = pci_rules::handle_network_config(&Host(pd), &USB_NET_CFG, slot, a, b, c, d)
    else {
        return [w::DENIED, 0, 0, 0, 0];
    };
    crate::serial_println!(
        "[pci.network.config] pd={} slot={} origin=boot_descriptor runtime_mint=0",
        pd.id, slot
    );
    reply
}

/// Only bus-master enable needs DMA authority; querying or disabling a
/// controller remains possible when DMA metadata is absent or invalid.
pub fn invoke(
    pd: &ProtectionDomain,
    slot: u64,
    set: u64,
    clear: u64,
    reserved0: u64,
    reserved1: u64,
) -> [u64; 5] {
    pci_rules::handle_invoke(&Host(pd), w::DENIED, slot, set, clear, reserved0, reserved1)
}

/// When the kernel restarts a service, devices it held stop DMA first: the new run
/// finds them idle, as at BOOT, and proves custody again before enabling them.
pub fn quiesce(pd: &ProtectionDomain) {
    for slot in 0..1024u32 {
        quiesce_slot(pd, slot);
    }
}

/// One leased device stops DMA (also as its lease is parked).
pub fn quiesce_slot(pd: &ProtectionDomain, slot: u32) {
    let Some(CapabilityData::Pci(device)) = pd.find_capability(slot).map(|c| c.data) else {
        return;
    };
    let Ok(update) = w::authorize(device.command.as_ref(), pd.id, 0, w::BUS_MASTER as u64) else {
        return;
    };
    match crate::hal::pci::apply_command(update) {
        Ok(r) => {
            crate::serial_println!(
                "[pci.command.quiesce] pd={} slot={} before={} after={}",
                pd.id, slot, r.before, r.after
            );
        }
        Err(error) => {
            crate::serial_println!(
                "[pci.command.quiesce] pd={} slot={} error={}",
                pd.id, slot, error
            );
        }
    }
}
