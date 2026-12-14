use crate::capability::DisplayHardwareLease;
use spin::Mutex;
use core::sync::atomic::{AtomicBool, Ordering};

pub static PRIMARY_GPU_LEASE: Mutex<Option<DisplayHardwareLease>> = Mutex::new(None);
static ALREADY_CLAIMED: AtomicBool = AtomicBool::new(false);
static INITIALIZED: AtomicBool = AtomicBool::new(false);

pub fn select_primary_gpu() -> Option<DisplayHardwareLease> {
    if INITIALIZED.swap(true, Ordering::SeqCst) {
        // Return None if already initialized to prevent re-selection paths
        return None;
    }

    let mut intel = None;
    let mut amd = None;
    let mut virtio = None;
    let mut fallback = None;

    for (bus, dev, func, id) in crate::hal::pci::present_functions() {
        if (unsafe { crate::hal::pci::pci_config_read(bus, dev, func, 0x08) } >> 24) as u8 != 0x03 { continue; }
        let (vendor_id, device_id) = (id as u16, (id >> 16) as u16);
        let entry = (bus, dev, func, vendor_id, device_id);
        match vendor_id {
            0x8086 if intel.is_none() => intel = Some(entry),
            0x1002 if amd.is_none() => amd = Some(entry),
            0x1af4 if virtio.is_none() => virtio = Some(entry),
            _ if fallback.is_none() => fallback = Some(entry),
            _ => {}
        }
    }

    let (bus, dev, func, vendor_id, device_id) = intel.or(amd).or(virtio).or(fallback)?;
    Some(DisplayHardwareLease { domain: 0, bus, dev, func, vendor_id, device_id })
}

pub fn claim_primary_for_pd1() -> DisplayHardwareLease {
    if ALREADY_CLAIMED.swap(true, Ordering::SeqCst) {
        panic!("FATAL: DisplayHardwareLease already claimed");
    }
    PRIMARY_GPU_LEASE.lock().take().expect("FATAL: PRIMARY_GPU_LEASE is None (Ownership Violation)")
}
