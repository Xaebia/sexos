// SPDX-License-Identifier: GPL-3.0-only
//! Modern VirtIO 1.0+ block disk (`1af4:1042` modern or `1af4:1001` transitional
//! with modern PCI capabilities) behind the drive service's BOOT lease at
//! `sex_pdx::virtio::SLOT_BLOCK`.
//!
//! Operates strictly inside the leased BAR view and `sexdrive`'s own DMA pool:
//! one 4 KiB control page holds the 16-entry split virtqueue (desc, avail, used),
//! the 16-byte request header, and the 1-byte device status word. Data moves
//! through the caller's bounce buffer (with its DmaTransfer guard), matching
//! `ahci.rs`. Every wait has a bounded tick deadline.
use core::sync::atomic::{fence, Ordering};
use sex_pdx::memory_region::{QUERY_VIEW, READ, WRITE};
use sex_pdx::pci_command::NIC_BITS;
use sex_pdx::virtio as v;

// virtio_pci_common_cfg field offsets (virtio 1.x, §4.1.4.3).
const DEVICE_FEATURE_SELECT: u32 = 0x00;
const DEVICE_FEATURE: u32 = 0x04;
const DRIVER_FEATURE_SELECT: u32 = 0x08;
const DRIVER_FEATURE: u32 = 0x0c;
const DEVICE_STATUS: u32 = 0x14;
const QUEUE_SELECT: u32 = 0x16;
const QUEUE_SIZE: u32 = 0x18;
const QUEUE_MSIX_VECTOR: u32 = 0x1a;
const QUEUE_ENABLE: u32 = 0x1c;
const QUEUE_NOTIFY_OFF: u32 = 0x1e;
const QUEUE_DESC: u32 = 0x20;
const QUEUE_DRIVER: u32 = 0x28;
const QUEUE_DEVICE: u32 = 0x30;

// Device status bits (virtio 1.x, §2.1).
const S_ACK: u8 = 1;
const S_DRIVER: u8 = 2;
const S_DRIVER_OK: u8 = 4;
const S_FEATURES_OK: u8 = 8;

// Feature bits (virtio 1.x, §5.2.3 & §6).
const F_RO: u64 = 1 << 5;
const F_BLK_SIZE: u64 = 1 << 6;
const F_FLUSH: u64 = 1 << 9;
const F_VERSION_1: u64 = 1 << 32;

// VirtIO block request types (§5.2.6).
const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_T_OUT: u32 = 1;
const VIRTIO_BLK_T_FLUSH: u32 = 4;

// VirtIO block status bytes (§5.2.6).
const VIRTIO_BLK_S_OK: u8 = 0;

// Split virtqueue descriptor flags (§2.7.5).
const VIRTQ_DESC_F_NEXT: u16 = 1;
const VIRTQ_DESC_F_WRITE: u16 = 2;
const VIRTIO_MSI_NO_VECTOR: u16 = 0xffff;

// Control page layout (all within one 4 KiB page):
//   0x000..0x100  desc[16]  (16 * 16 = 256 bytes, 16-byte aligned)
//   0x200..0x226  avail     (4 + 16*2 + 2 = 38 bytes, 2-byte aligned)
//   0x400..0x486  used      (4 + 16*8 + 2 = 134 bytes, 4-byte aligned)
//   0x600..0x610  req_hdr   (16 bytes: type: u32, reserved: u32, sector: u64)
//   0x640..0x641  status    (1 byte, device-written)
const PAGE: u64 = 4096;
const MAX_Q_SIZE: u16 = 16;
const DESC_OFF: u64 = 0x000;
const AVAIL_OFF: u64 = 0x200;
const USED_OFF: u64 = 0x400;
const HDR_OFF: u64 = 0x600;
const STATUS_OFF: u64 = 0x640;

const SECTOR: u64 = 512;
const RESET_SPINS: u32 = 1_000_000;
const IO_TICKS: u64 = 5_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    NotReady,
    BadArgs,
    ReadOnly,
    SubmitRefused,
    DeviceStatus(u8),
    Deadline,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VirtqDesc {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VirtioBlkReqHdr {
    req_type: u32,
    reserved: u32,
    sector: u64,
}

#[derive(Clone, Copy)]
struct Device {
    ready: bool,
    bar: u64,
    layout: v::Layout,
    ctl_va: u64,
    ctl_phys: u64,
    q_size: u16,
    notify_off: u16,
    avail_idx: u16,
    used_idx: u16,
    sectors: u64,
    read_only: bool,
    has_flush: bool,
}

impl Device {
    const fn empty() -> Self {
        Self {
            ready: false,
            bar: 0,
            layout: v::Layout {
                common: v::Window { offset: 0, length: 0 },
                notify: v::Window { offset: 0, length: 0 },
                notify_multiplier: 0,
                isr: v::Window { offset: 0, length: 0 },
                device: v::Window { offset: 0, length: 0 },
            },
            ctl_va: 0,
            ctl_phys: 0,
            q_size: 0,
            notify_off: 0,
            avail_idx: 0,
            used_idx: 0,
            sectors: 0,
            read_only: false,
            has_flush: false,
        }
    }

    #[inline]
    fn common_r8(&self, off: u32) -> u8 {
        unsafe { ((self.bar + self.layout.common.offset as u64 + off as u64) as *const u8).read_volatile() }
    }
    #[inline]
    fn common_r16(&self, off: u32) -> u16 {
        unsafe { ((self.bar + self.layout.common.offset as u64 + off as u64) as *const u16).read_volatile() }
    }
    #[inline]
    fn common_r32(&self, off: u32) -> u32 {
        unsafe { ((self.bar + self.layout.common.offset as u64 + off as u64) as *const u32).read_volatile() }
    }
    #[inline]
    fn common_w8(&self, off: u32, val: u8) {
        unsafe { ((self.bar + self.layout.common.offset as u64 + off as u64) as *mut u8).write_volatile(val) }
    }
    #[inline]
    fn common_w16(&self, off: u32, val: u16) {
        unsafe { ((self.bar + self.layout.common.offset as u64 + off as u64) as *mut u16).write_volatile(val) }
    }
    #[inline]
    fn common_w32(&self, off: u32, val: u32) {
        unsafe { ((self.bar + self.layout.common.offset as u64 + off as u64) as *mut u32).write_volatile(val) }
    }
    #[inline]
    fn common_w64(&self, off: u32, val: u64) {
        self.common_w32(off, val as u32);
        self.common_w32(off + 4, (val >> 32) as u32);
    }
    #[inline]
    fn dev_r32(&self, off: u32) -> u32 {
        unsafe { ((self.bar + self.layout.device.offset as u64 + off as u64) as *const u32).read_volatile() }
    }
    #[inline]
    fn notify(&self) {
        let off = (self.notify_off as u64) * (self.layout.notify_multiplier as u64);
        if off + 2 <= self.layout.notify.length as u64 {
            let addr = self.bar + self.layout.notify.offset as u64 + off;
            unsafe { (addr as *mut u16).write_volatile(0); }
        }
    }
}

static mut DEV: Device = Device::empty();

pub fn ready() -> bool { unsafe { DEV.ready } }
pub fn sectors() -> u64 { unsafe { if DEV.ready { DEV.sectors } else { 0 } } }

pub fn stop_io() {
    let d = unsafe { &mut *core::ptr::addr_of_mut!(DEV) };
    if d.bar != 0 {
        d.common_w8(DEVICE_STATUS, 0);
    }
    d.ready = false;
}

/// Probe `v::SLOT_BLOCK`, initialize virtqueue 0, and read capacity.
/// `alloc_page` supplies one zeroable 4 KiB `(va, phys)` page from `sexdrive`'s DMA pool.
pub fn probe(alloc_page: impl FnOnce() -> Option<(u64, u64)>) -> bool {
    let Ok(identity) = sex_pdx::device_identity(v::SLOT_BLOCK) else { return false; };
    if identity.vendor != v::VENDOR
        || !matches!(identity.product, v::BLOCK | v::BLOCK_TRANSITIONAL)
    {
        return false;
    }
    let Ok(view) = sex_pdx::memory_region_full_view(v::SLOT_BLOCK, QUERY_VIEW | READ | WRITE) else {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=no_view");
        return false;
    };
    let Ok(layout) = v::layout(v::SLOT_BLOCK) else {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=no_layout");
        return false;
    };
    if !layout.valid(view.length) || view.dma_address.is_some() || view.virtual_address == 0 {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=invalid_layout len={}", view.length);
        return false;
    }
    if sex_pdx::device_command(v::SLOT_BLOCK, NIC_BITS as u64, 0).is_err() {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=command_denied");
        return false;
    }
    let Some((ctl_va, ctl_phys)) = alloc_page() else {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=no_ctl_page");
        return false;
    };
    unsafe { core::ptr::write_bytes(ctl_va as *mut u8, 0, PAGE as usize); }

    let mut d = Device {
        ready: false,
        bar: view.virtual_address,
        layout,
        ctl_va,
        ctl_phys,
        q_size: 0,
        notify_off: 0,
        avail_idx: 0,
        used_idx: 0,
        sectors: 0,
        read_only: false,
        has_flush: false,
    };

    // 1. Reset device.
    d.common_w8(DEVICE_STATUS, 0);
    let mut reset_ok = false;
    for _ in 0..RESET_SPINS {
        if d.common_r8(DEVICE_STATUS) == 0 {
            reset_ok = true;
            break;
        }
        core::hint::spin_loop();
    }
    if !reset_ok {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=reset_timeout");
        return false;
    }

    // 2. Acknowledge + Driver.
    d.common_w8(DEVICE_STATUS, S_ACK);
    d.common_w8(DEVICE_STATUS, S_ACK | S_DRIVER);

    // 3. Negotiate features.
    d.common_w32(DEVICE_FEATURE_SELECT, 0);
    let f_lo = d.common_r32(DEVICE_FEATURE) as u64;
    d.common_w32(DEVICE_FEATURE_SELECT, 1);
    let f_hi = d.common_r32(DEVICE_FEATURE) as u64;
    let offered = f_lo | (f_hi << 32);
    if offered & F_VERSION_1 == 0 {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=no_version_1 features={:#x}", offered);
        return false;
    }
    let accepted = F_VERSION_1 | (offered & (F_FLUSH | F_RO | F_BLK_SIZE));
    d.common_w32(DRIVER_FEATURE_SELECT, 0);
    d.common_w32(DRIVER_FEATURE, accepted as u32);
    d.common_w32(DRIVER_FEATURE_SELECT, 1);
    d.common_w32(DRIVER_FEATURE, (accepted >> 32) as u32);

    d.common_w8(DEVICE_STATUS, S_ACK | S_DRIVER | S_FEATURES_OK);
    if d.common_r8(DEVICE_STATUS) & S_FEATURES_OK == 0 {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=features_rejected");
        return false;
    }

    d.read_only = accepted & F_RO != 0;
    d.has_flush = accepted & F_FLUSH != 0;

    // 4. Read capacity (512-byte sectors) and optional logical block size.
    if layout.device.length < 8 {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=short_dev_cfg len={}", layout.device.length);
        return false;
    }
    let cap_lo = d.dev_r32(0) as u64;
    let cap_hi = d.dev_r32(4) as u64;
    let sectors = cap_lo | (cap_hi << 32);
    if sectors == 0 {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=zero_capacity");
        return false;
    }
    let blk_size = if accepted & F_BLK_SIZE != 0 && layout.device.length >= 24 {
        d.dev_r32(0x14)
    } else {
        SECTOR as u32
    };
    if blk_size != SECTOR as u32 {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=unsupported_blk_size blk_size={}", blk_size);
        return false;
    }
    d.sectors = sectors;

    // 5. Configure virtqueue 0.
    d.common_w16(QUEUE_SELECT, 0);
    let max_q = d.common_r16(QUEUE_SIZE);
    if max_q < 4 {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=small_queue max_q={}", max_q);
        return false;
    }
    let q_size = max_q.min(MAX_Q_SIZE);
    if !q_size.is_power_of_two() {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=non_pow2_queue q_size={}", q_size);
        return false;
    }
    d.q_size = q_size;
    d.common_w16(QUEUE_SIZE, q_size);
    d.common_w16(QUEUE_MSIX_VECTOR, VIRTIO_MSI_NO_VECTOR);
    d.common_w64(QUEUE_DESC, ctl_phys + DESC_OFF);
    d.common_w64(QUEUE_DRIVER, ctl_phys + AVAIL_OFF);
    d.common_w64(QUEUE_DEVICE, ctl_phys + USED_OFF);
    d.notify_off = d.common_r16(QUEUE_NOTIFY_OFF);
    d.common_w16(QUEUE_ENABLE, 1);
    if d.common_r16(QUEUE_ENABLE) != 1 {
        sex_pdx::serial_record!("[sexdrive.virtio.skip] reason=queue_enable_failed");
        return false;
    }

    // 6. Driver OK.
    fence(Ordering::SeqCst);
    d.common_w8(DEVICE_STATUS, S_ACK | S_DRIVER | S_FEATURES_OK | S_DRIVER_OK);
    d.ready = true;
    unsafe { DEV = d; }
    sex_pdx::serial_record!(
        "[sexdrive.virtio.ready] product={:#06x} sectors={} lba_bytes={} q_size={} flush={} ro={}",
        identity.product,
        sectors,
        SECTOR,
        q_size,
        d.has_flush as u8,
        d.read_only as u8
    );
    true
}

fn wait_used(d: &mut Device) -> Result<(), Failure> {
    let used_idx_ptr = (d.ctl_va + USED_OFF + 2) as *const u16;
    let deadline = sex_pdx::get_ticks().saturating_add(IO_TICKS);
    loop {
        fence(Ordering::Acquire);
        let cur = unsafe { used_idx_ptr.read_volatile() };
        if cur != d.used_idx {
            d.used_idx = cur;
            return Ok(());
        }
        if sex_pdx::get_ticks() >= deadline {
            stop_io();
            return Err(Failure::Deadline);
        }
        core::hint::spin_loop();
    }
}

/// Submit one synchronous read or write over virtqueue 0.
/// `on_submit` runs immediately before the doorbell notify (for the DMA guard).
pub fn transfer(
    write: bool,
    lba: u64,
    bytes: u64,
    data_phys: u64,
    on_submit: impl FnOnce() -> bool,
) -> Result<(), Failure> {
    let d = unsafe { &mut *core::ptr::addr_of_mut!(DEV) };
    if !d.ready { return Err(Failure::NotReady); }
    if write && d.read_only { return Err(Failure::ReadOnly); }
    if bytes == 0 || bytes > u32::MAX as u64 || bytes % SECTOR != 0 || data_phys == 0 {
        return Err(Failure::BadArgs);
    }
    let count = bytes / SECTOR;
    if lba.checked_add(count).map_or(true, |end| end > d.sectors) {
        return Err(Failure::BadArgs);
    }

    let hdr = (d.ctl_va + HDR_OFF) as *mut VirtioBlkReqHdr;
    let status = (d.ctl_va + STATUS_OFF) as *mut u8;
    let desc = (d.ctl_va + DESC_OFF) as *mut VirtqDesc;

    unsafe {
        hdr.write_volatile(VirtioBlkReqHdr {
            req_type: if write { VIRTIO_BLK_T_OUT } else { VIRTIO_BLK_T_IN },
            reserved: 0,
            sector: lba,
        });
        status.write_volatile(0xFF);
        desc.add(0).write_volatile(VirtqDesc {
            addr: d.ctl_phys + HDR_OFF,
            len: core::mem::size_of::<VirtioBlkReqHdr>() as u32,
            flags: VIRTQ_DESC_F_NEXT,
            next: 1,
        });
        desc.add(1).write_volatile(VirtqDesc {
            addr: data_phys,
            len: bytes as u32,
            flags: VIRTQ_DESC_F_NEXT | if write { 0 } else { VIRTQ_DESC_F_WRITE },
            next: 2,
        });
        desc.add(2).write_volatile(VirtqDesc {
            addr: d.ctl_phys + STATUS_OFF,
            len: 1,
            flags: VIRTQ_DESC_F_WRITE,
            next: 0,
        });
    }

    if !on_submit() {
        return Err(Failure::SubmitRefused);
    }

    let slot = (d.avail_idx % d.q_size) as usize;
    let avail_ring = (d.ctl_va + AVAIL_OFF + 4) as *mut u16;
    let avail_idx_ptr = (d.ctl_va + AVAIL_OFF + 2) as *mut u16;
    unsafe { avail_ring.add(slot).write_volatile(0); }
    fence(Ordering::Release);
    d.avail_idx = d.avail_idx.wrapping_add(1);
    unsafe { avail_idx_ptr.write_volatile(d.avail_idx); }
    fence(Ordering::SeqCst);
    d.notify();

    wait_used(d)?;
    let st = unsafe { status.read_volatile() };
    if st == VIRTIO_BLK_S_OK {
        Ok(())
    } else {
        Err(Failure::DeviceStatus(st))
    }
}

/// Issue a VIRTIO_BLK_T_FLUSH if the device negotiated `VIRTIO_BLK_F_FLUSH`.
pub fn flush() -> Result<(), Failure> {
    let d = unsafe { &mut *core::ptr::addr_of_mut!(DEV) };
    if !d.ready { return Err(Failure::NotReady); }
    if !d.has_flush { return Ok(()); }

    let hdr = (d.ctl_va + HDR_OFF) as *mut VirtioBlkReqHdr;
    let status = (d.ctl_va + STATUS_OFF) as *mut u8;
    let desc = (d.ctl_va + DESC_OFF) as *mut VirtqDesc;
    unsafe {
        hdr.write_volatile(VirtioBlkReqHdr {
            req_type: VIRTIO_BLK_T_FLUSH,
            reserved: 0,
            sector: 0,
        });
        status.write_volatile(0xFF);
        desc.add(0).write_volatile(VirtqDesc {
            addr: d.ctl_phys + HDR_OFF,
            len: core::mem::size_of::<VirtioBlkReqHdr>() as u32,
            flags: VIRTQ_DESC_F_NEXT,
            next: 1,
        });
        desc.add(1).write_volatile(VirtqDesc {
            addr: d.ctl_phys + STATUS_OFF,
            len: 1,
            flags: VIRTQ_DESC_F_WRITE,
            next: 0,
        });
    }

    let slot = (d.avail_idx % d.q_size) as usize;
    let avail_ring = (d.ctl_va + AVAIL_OFF + 4) as *mut u16;
    let avail_idx_ptr = (d.ctl_va + AVAIL_OFF + 2) as *mut u16;
    unsafe { avail_ring.add(slot).write_volatile(0); }
    fence(Ordering::Release);
    d.avail_idx = d.avail_idx.wrapping_add(1);
    unsafe { avail_idx_ptr.write_volatile(d.avail_idx); }
    fence(Ordering::SeqCst);
    d.notify();

    wait_used(d)?;
    let st = unsafe { status.read_volatile() };
    if st == VIRTIO_BLK_S_OK {
        Ok(())
    } else {
        Err(Failure::DeviceStatus(st))
    }
}
