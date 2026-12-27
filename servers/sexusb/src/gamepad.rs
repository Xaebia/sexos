// SPDX-License-Identifier: GPL-3.0-only
//! USB & Bluetooth HID gamepad management inside SexUSB (`servers/sexusb`).
//!
//! Detects USB gamepads (`Usage Page 0x01, Usage 0x04/0x05` or known console VID:PIDs
//! including DualSense `054C:0CE6`, DS4, Xbox 360/One/Series `045E:*`, Switch Pro `057E:2009`),
//! forwards attach/detach/raw HID input reports to `SexInput`, and dispatches
//! rumble/LED/feature output reports from `SilkShell` (`SLOT_SHELL_USB`) back to
//! the USB device or Bluetooth (`bt_hci`).

use super::Usb;
use crate::send_report_to_sexinput;
use sex_pdx::bt_hci::{HidOutput, Shared as BtShared};
use sex_pdx::gamepad::{
    self, AttachInfo, BUS_BLUETOOTH, BUS_USB, OP_GAMEPAD_ATTACH, OP_GAMEPAD_DETACH,
    OP_GAMEPAD_FEATURE_SET, OP_GAMEPAD_REPORT,
};
use sex_pdx::serial_record as log;

pub const MAX_GAMEPADS: usize = 8;

#[derive(Clone, Copy)]
struct PadSlot {
    active: bool,
    dev_id: i32,
    bus: u16,
    usb_idx: usize,
    intr_idx: usize,
    bt_dev: u8,
    iface: u8,
    vendor: u16,
    product: u16,
    version: u16,
    out_buf: [u8; 128],
    out_len: usize,
}

impl PadSlot {
    const EMPTY: Self = Self {
        active: false,
        dev_id: -1,
        bus: BUS_USB,
        usb_idx: 0,
        intr_idx: 0,
        bt_dev: 0,
        iface: 0,
        vendor: 0,
        product: 0,
        version: 0,
        out_buf: [0; 128],
        out_len: 0,
    };
}

static mut PADS: [PadSlot; MAX_GAMEPADS] = [PadSlot::EMPTY; MAX_GAMEPADS];
static mut NEXT_ID: i32 = 1;

fn pads() -> &'static mut [PadSlot; MAX_GAMEPADS] {
    unsafe { &mut *core::ptr::addr_of_mut!(PADS) }
}

fn alloc_dev_id() -> i32 {
    unsafe {
        let id = NEXT_ID;
        NEXT_ID = NEXT_ID.wrapping_add(1).max(1);
        id
    }
}

fn send_attach(slot: &PadSlot) {
    let (a0, a1, a2) = gamepad::pack_attach(AttachInfo {
        dev_id: slot.dev_id,
        bus: slot.bus,
        vendor: slot.vendor,
        product: slot.product,
        version: slot.version,
    });
    let _ = send_report_to_sexinput(OP_GAMEPAD_ATTACH, a0, a1, a2);
}

fn send_detach(dev_id: i32) {
    let (a0, a1, a2) = gamepad::pack_detach(dev_id);
    let _ = send_report_to_sexinput(OP_GAMEPAD_DETACH, a0, a1, a2);
}

fn send_report(dev_id: i32, report: &[u8]) {
    if report.is_empty() {
        return;
    }
    let total = report.len().min(gamepad::MAX_REPORT_BYTES);
    let slice = &report[..total];
    let chunks = slice.chunks(16);
    let count = chunks.len();
    for (idx, chunk) in chunks.enumerate() {
        let eof = idx + 1 == count;
        let (a0, a1, a2) = gamepad::pack_report_chunk(dev_id, chunk, eof);
        let _ = send_report_to_sexinput(OP_GAMEPAD_REPORT, a0, a1, a2);
    }
}

impl Usb {
    pub(super) fn start_gamepad(&mut self, i: usize, k: usize, iface: u8) {
        let table = pads();
        let Some(pos) = table.iter().position(|p| !p.active) else {
            return;
        };
        let dev_id = alloc_dev_id();
        let (vendor, product) = (self.dev[i].vendor, self.dev[i].product);
        table[pos] = PadSlot {
            active: true,
            dev_id,
            bus: BUS_USB,
            usb_idx: i,
            intr_idx: k,
            bt_dev: 0,
            iface,
            vendor,
            product,
            version: 0x0100,
            out_buf: [0; 128],
            out_len: 0,
        };
        send_attach(&table[pos]);
        // Rule 9 hardware init notes (Linux xpad.c / hid-nintendo.c):
        // - Xbox One/Series (0x045e): Linux `xpadone_start_input()` sends GIP power-on
        //   `[0x05, 0x20, 0x00, 0x01, 0x00]` over the interrupt OUT endpoint (`0x02`).
        //   When no interrupt OUT pipe is opened yet we issue HID SET_REPORT best-effort
        //   on EP0 (works on GIP-HID bridges; native GIP bulk/intr OUT needs `intr_out`).
        // - Switch Pro (0x057e:0x2009): Linux `joycon_send_usb_cmd()` sends USB handshake
        //   `[0x80, 0x02]` + baud `[0x80, 0x04]` over interrupt OUT; raw HID mode works
        //   on interfaces that already respond without Switch proprietary baud handshake.
        if gamepad::is_xbox_vendor_class(vendor, product) {
            if let Some(mem) = self.dev[i].mem {
                let gip_start: [u8; 5] = [0x05, 0x20, 0x00, 0x01, 0x00];
                unsafe {
                    core::ptr::copy_nonoverlapping(gip_start.as_ptr(), mem.buf.1 as *mut u8, gip_start.len());
                }
                let _ = self.get(i, 0x21, 0x09, 0x0205, iface as u16, mem.buf.0, gip_start.len() as u16);
            }
        }
        log!(
            "[sexusb.gamepad.attach] bus=usb dev_id={} slot={} iface={} vid={:#06x} pid={:#06x}",
            dev_id,
            self.dev[i].slot,
            iface,
            vendor,
            product
        );
    }

    pub(super) fn gamepad_usb_report(&mut self, i: usize, k: usize, report: &[u8]) {
        if let Some(p) = pads()
            .iter()
            .find(|p| p.active && p.bus == BUS_USB && p.usb_idx == i && p.intr_idx == k)
        {
            send_report(p.dev_id, report);
        }
    }

    pub(super) fn gamepad_usb_gone(&mut self, i: usize) {
        for p in pads().iter_mut() {
            if p.active && p.bus == BUS_USB && p.usb_idx == i {
                let id = p.dev_id;
                *p = PadSlot::EMPTY;
                send_detach(id);
                log!("[sexusb.gamepad.detach] bus=usb dev_id={}", id);
            }
        }
    }

    pub(super) fn gamepad_bt_attach(&mut self, bt_dev: u8, vendor: u16, product: u16, version: u16) {
        let table = pads();
        if let Some(existing) = table
            .iter_mut()
            .find(|p| p.active && p.bus == BUS_BLUETOOTH && p.bt_dev == bt_dev)
        {
            existing.vendor = vendor;
            existing.product = product;
            existing.version = version;
            send_attach(existing);
            return;
        }
        let Some(pos) = table.iter().position(|p| !p.active) else {
            return;
        };
        let dev_id = alloc_dev_id();
        table[pos] = PadSlot {
            active: true,
            dev_id,
            bus: BUS_BLUETOOTH,
            usb_idx: 0,
            intr_idx: 0,
            bt_dev,
            iface: 0,
            vendor,
            product,
            version,
            out_buf: [0; 128],
            out_len: 0,
        };
        send_attach(&table[pos]);
        log!(
            "[sexusb.gamepad.attach] bus=bt dev_id={} bt_dev={} vid={:#06x} pid={:#06x}",
            dev_id,
            bt_dev,
            vendor,
            product
        );
    }

    pub(super) fn gamepad_bt_report(&mut self, bt_dev: u8, report: &[u8]) {
        if let Some(p) = pads()
            .iter()
            .find(|p| p.active && p.bus == BUS_BLUETOOTH && p.bt_dev == bt_dev)
        {
            send_report(p.dev_id, report);
        }
    }

    pub(super) fn gamepad_bt_gone(&mut self, bt_dev: u8) {
        for p in pads().iter_mut() {
            if p.active && p.bus == BUS_BLUETOOTH && p.bt_dev == bt_dev {
                let id = p.dev_id;
                *p = PadSlot::EMPTY;
                send_detach(id);
                log!("[sexusb.gamepad.detach] bus=bt dev_id={}", id);
            }
        }
    }

    /// Dispatch `OP_GAMEPAD_OUTPUT` / `OP_GAMEPAD_FEATURE_SET` (from `SilkShell`) to the
    /// target USB or Bluetooth gamepad. Returns `0` on acceptance, `u64::MAX` on error.
    pub fn gamepad_output_request(&mut self, op: u64, a0: u64, a1: u64, a2: u64) -> u64 {
        let Some((dev_id, _bus, total, idx, chunk_len, eof, chunk)) =
            gamepad::unpack_output_chunk(a0, a1, a2)
        else {
            return u64::MAX;
        };
        let Some(p) = pads().iter_mut().find(|p| p.active && p.dev_id == dev_id) else {
            return u64::MAX;
        };
        if idx == 0 {
            p.out_len = 0;
        }
        let off = idx * 8;
        let end = (off + chunk_len).min(total).min(p.out_buf.len());
        if off < end {
            p.out_buf[off..end].copy_from_slice(&chunk[..end - off]);
            p.out_len = end;
        }
        if !eof {
            return 0;
        }
        let report_len = p.out_len;
        let mut pkt = [0u8; 128];
        pkt[..report_len].copy_from_slice(&p.out_buf[..report_len]);
        let (bus, usb_idx, bt_dev, iface) = (p.bus, p.usb_idx, p.bt_dev, p.iface);
        if bus == BUS_BLUETOOTH {
            if self.bt_region != 0 && report_len > 0 {
                let n = report_len.min(64);
                let mut data = [0u8; 64];
                data[..n].copy_from_slice(&pkt[..n]);
                let ok = unsafe { BtShared::at(self.bt_region as *mut u8) }.hid_out_push(HidOutput {
                    device: bt_dev,
                    len: n as u8,
                    data,
                });
                return if ok { 0 } else { u64::MAX };
            }
            return u64::MAX;
        }
        // USB: HID SET_REPORT (Output = 0x0200, Feature = 0x0300) over EP0.
        if usb_idx < super::MAX_DEVICES && self.dev[usb_idx].used {
            if let Some(mem) = self.dev[usb_idx].mem {
                let n = report_len.min(64);
                unsafe {
                    core::ptr::copy_nonoverlapping(pkt.as_ptr(), mem.buf.1 as *mut u8, n);
                }
                let rtype = if op == OP_GAMEPAD_FEATURE_SET { 0x0300u16 } else { 0x0200u16 };
                let rid = pkt[0] as u16;
                let _ = self.get(usb_idx, 0x21, 0x09, rtype | rid, iface as u16, mem.buf.0, n as u16);
                let _ = op;
                return 0;
            }
        }
        u64::MAX
    }

    /// Dispatch `OP_GAMEPAD_FEATURE_GET` (`(dev_id << 16) | report_id`, `cap`) over USB EP0
    /// HID `GET_REPORT` (`0xA1, 0x01, 0x0300 | report_id`). Returns up to 8 feature bytes
    /// packed little-endian (`u64::MAX` on BT/unimplemented or hardware failure).
    pub fn gamepad_feature_get_request(&mut self, a0: u64, a1: u64) -> u64 {
        let dev_id = ((a0 >> 16) & 0xFFFF_FFFF) as u32 as i32;
        let report_id = (a0 & 0xFF) as u16;
        let cap = (a1 as usize).clamp(1, 8);
        let Some((bus, usb_idx, iface)) = pads()
            .iter()
            .find(|p| p.active && p.dev_id == dev_id)
            .map(|p| (p.bus, p.usb_idx, p.iface))
        else {
            return u64::MAX;
        };
        if bus != BUS_USB || usb_idx >= super::MAX_DEVICES || !self.dev[usb_idx].used {
            return u64::MAX;
        }
        let Some(mem) = self.dev[usb_idx].mem else {
            return u64::MAX;
        };
        let Ok(got) = self.get(usb_idx, 0xA1, 0x01, 0x0300u16 | report_id, iface as u16, mem.buf.0, cap as u16) else {
            return u64::MAX;
        };
        let n = (got as usize).min(cap).min(8);
        if n == 0 {
            return u64::MAX;
        }
        let mut out = [0u8; 8];
        unsafe {
            core::ptr::copy_nonoverlapping(mem.buf.1 as *const u8, out.as_mut_ptr(), n);
        }
        let val = u64::from_le_bytes(out);
        if val == u64::MAX { 0 } else { val }
    }
}
