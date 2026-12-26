use crate::capability::DisplayHardwareLease;
use spin::Mutex;
use core::sync::atomic::{AtomicBool, Ordering};

pub static PRIMARY_GPU_LEASE: Mutex<Option<DisplayHardwareLease>> = Mutex::new(None);
static ALREADY_CLAIMED: AtomicBool = AtomicBool::new(false);
static INITIALIZED: AtomicBool = AtomicBool::new(false);

pub fn select_primary_gpu() -> Option<DisplayHardwareLease> {
    if INITIALIZED.swap(true, Ordering::SeqCst) {
        return None;
    }

    let mut intel = None;
    let mut amd = None;
    let mut virtio = None;
    let mut fallback = None;

    for (bus, dev, func, id) in crate::hal::pci::present_functions() {
        if bus >= 8 || func != 0 { continue; }
        let class = (unsafe { crate::hal::pci::pci_config_read(bus, dev, 0, 0x08) } >> 24) as u8;
        if class != 0x03 { continue; }
        let d = (bus, dev, func, id as u16, (id >> 16) as u16);
        match d.3 {
            0x8086 => { intel.get_or_insert(d); }
            0x1002 => { amd.get_or_insert(d); }
            0x1af4 => { virtio.get_or_insert(d); }
            _ => { fallback.get_or_insert(d); }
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
