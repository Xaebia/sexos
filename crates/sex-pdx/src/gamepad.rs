// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Wire protocol and HID report-descriptor classification for USB and Bluetooth
//! gamepads (`SexUSB` / `Cufflinks` -> `SexInput` -> `SilkShell` -> `sex-app` / `sex-sdl`).
//!
//! Opcodes `0x262..=0x267` extend the `OP_USB_MOUSE_REPORT` (`0x260`) /
//! `OP_USB_KEYBOARD_REPORT` (`0x261`) input family. Pure `no_std`, zero heap.

pub const OP_GAMEPAD_ATTACH: u64 = 0x262;
pub const OP_GAMEPAD_REPORT: u64 = 0x263;
pub const OP_GAMEPAD_OUTPUT: u64 = 0x264;
pub const OP_GAMEPAD_FEATURE_SET: u64 = 0x265;
pub const OP_GAMEPAD_FEATURE_GET: u64 = 0x266;
pub const OP_GAMEPAD_DETACH: u64 = 0x267;

pub const BUS_USB: u16 = 0x03;
pub const BUS_BLUETOOTH: u16 = 0x05;

pub const MAX_REPORT_BYTES: usize = 64;

/// Known console/PC controller VID:PID table (matches `linux/drivers/hid/hid-ids.h`,
/// `xpad.c`, `hid-playstation.c`, and `hid-nintendo.c`).
pub const fn is_known_gamepad_vid_pid(vendor: u16, product: u16) -> bool {
    match (vendor, product) {
        // Sony DualSense, DualSense Edge, DualShock 4 v1/v2/dongle, DualShock 3
        (0x054C, 0x0CE6 | 0x0DF2 | 0x05C4 | 0x09CC | 0x0BA0 | 0x0268) => true,
        // Microsoft Xbox 360 wired/wireless
        (0x045E, 0x028E | 0x028F | 0x0291 | 0x0719) => true,
        // Microsoft Xbox One / Elite / Series X|S / Adaptive (USB & BT)
        (
            0x045E,
            0x02D1 | 0x02DD | 0x02E0 | 0x02E3 | 0x02EA | 0x02FD | 0x0B00 | 0x0B0A | 0x0B12
            | 0x0B13 | 0x0B20 | 0x0B22,
        ) => true,
        // Nintendo Switch Pro, Joy-Con L/R/Grip, NSO controllers
        (0x057E, 0x2006 | 0x2007 | 0x2009 | 0x200E | 0x2017 | 0x2019) => true,
        // Logitech F310 / F510 / F710
        (0x046D, 0xC216 | 0xC218 | 0xC219 | 0xC21D | 0xC21E | 0xC21F) => true,
        // 8BitDo controllers
        (0x2DC8, _) => true,
        _ => false,
    }
}

/// True when `(vendor, product)` is an Xbox 360 / One / Series vendor-class (`0xFF`) device.
pub const fn is_xbox_vendor_class(vendor: u16, product: u16) -> bool {
    vendor == 0x045E
        && matches!(
            product,
            0x028E | 0x028F | 0x0291 | 0x0719 | 0x02D1 | 0x02DD | 0x02E3 | 0x02EA | 0x0B00
                | 0x0B0A | 0x0B12 | 0x0B13
        )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachInfo {
    pub dev_id: i32,
    pub bus: u16,
    pub vendor: u16,
    pub product: u16,
    pub version: u16,
}

#[inline]
pub const fn pack_attach(info: AttachInfo) -> (u64, u64, u64) {
    let a0 = (info.bus as u64)
        | ((info.vendor as u64) << 16)
        | ((info.product as u64) << 32)
        | ((info.version as u64) << 48);
    (a0, info.dev_id as u32 as u64, 0)
}

#[inline]
pub const fn unpack_attach(a0: u64, a1: u64) -> AttachInfo {
    AttachInfo {
        dev_id: a1 as u32 as i32,
        bus: (a0 & 0xFFFF) as u16,
        vendor: ((a0 >> 16) & 0xFFFF) as u16,
        product: ((a0 >> 32) & 0xFFFF) as u16,
        version: ((a0 >> 48) & 0xFFFF) as u16,
    }
}

#[inline]
pub const fn pack_detach(dev_id: i32) -> (u64, u64, u64) {
    (dev_id as u32 as u64, 0, 0)
}

#[inline]
pub const fn unpack_detach(a0: u64) -> i32 {
    a0 as u32 as i32
}

#[cfg(not(test))]
use crate::shell_ready::{INPUT_PD_ID, SHELL_PD_ID};
#[cfg(test)]
const SHELL_PD_ID: u32 = 3;
#[cfg(test)]
const INPUT_PD_ID: u32 = 4;

/// Pure caller check for `SexUSB`: only `SilkShell` (`SHELL_PD_ID = 3`) may send
/// gamepad rumble/LED output or HID feature requests to `SexUSB`.
#[inline]
pub const fn usb_output_caller_allowed(caller_pd: u32) -> bool {
    caller_pd == SHELL_PD_ID
}

/// Pure caller check for `SilkShell`: `OP_GAMEPAD_{ATTACH,REPORT,DETACH}` only
/// come from `SexInput` (`INPUT_PD_ID = 4`).
#[inline]
pub const fn shell_input_caller_allowed(caller_pd: u32, caller_task: u32) -> bool {
    caller_pd == INPUT_PD_ID && caller_task == INPUT_PD_ID
}

/// Pure caller check for `SilkShell`: `OP_GAMEPAD_{OUTPUT,FEATURE_SET,FEATURE_GET}`
/// only come from the live focused `App::Program` participant.
#[inline]
pub fn shell_program_output_caller_allowed(
    caller_pd: u32,
    caller_task: u32,
    focused: Option<(u32, u32)>,
) -> bool {
    matches!(focused, Some((pd, task)) if pd == caller_pd && task == caller_task)
}

/// Encode up to 16 bytes of a raw HID input report into one PDX message.
#[inline]
pub fn pack_report_chunk(dev_id: i32, chunk: &[u8], eof: bool) -> (u64, u64, u64) {
    let len = chunk.len().min(16);
    let mut raw = [0u8; 16];
    raw[..len].copy_from_slice(&chunk[..len]);
    let a0 = (dev_id as u32 as u64) | ((len as u64) << 32) | (u64::from(eof) << 40);
    let a1 = u64::from_le_bytes([raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]]);
    let a2 = u64::from_le_bytes([raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]]);
    (a0, a1, a2)
}

/// Decode one 16-byte raw HID input report chunk. Returns `(dev_id, len, eof, bytes)`.
#[inline]
pub fn unpack_report_chunk(a0: u64, a1: u64, a2: u64) -> Option<(i32, usize, bool, [u8; 16])> {
    let dev_id = (a0 & 0xFFFF_FFFF) as u32 as i32;
    let len = ((a0 >> 32) & 0xFF) as usize;
    if len == 0 || len > 16 {
        return None;
    }
    let eof = ((a0 >> 40) & 1) != 0;
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&a1.to_le_bytes());
    buf[8..16].copy_from_slice(&a2.to_le_bytes());
    Some((dev_id, len, eof, buf))
}

pub const OUTPUT_BURST_MAX: u8 = 8;
pub const OUTPUT_WINDOW_TICKS: u64 = 16;

/// Pure input-routing gate: controller input reports may only be delivered when
/// a live `App::Program` window has active focus and Spotlight is not covering it.
/// Background windows and the desktop receive zero controller events.
#[inline]
pub const fn shell_input_delivery_allowed(focused_pd: Option<u32>, spotlight_open: bool) -> bool {
    focused_pd.is_some() && !spotlight_open
}

/// Pure fixed-window rate limiter for `OP_GAMEPAD_{OUTPUT,FEATURE_SET,FEATURE_GET}`
/// so a focused game cannot flood `SexUSB` / Bluetooth HCI with motor/LED/EP0 calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutputRateLimiter {
    window_start_tick: u64,
    used_in_window: u8,
    owner_pd: u32,
    owner_task: u32,
}

impl OutputRateLimiter {
    pub const fn new() -> Self {
        Self {
            window_start_tick: 0,
            used_in_window: 0,
            owner_pd: 0,
            owner_task: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn check_and_record(&mut self, now_tick: u64, pd: u32, task: u32) -> bool {
        if pd == 0 || task == 0 {
            return false;
        }
        if self.owner_pd != pd
            || self.owner_task != task
            || now_tick.saturating_sub(self.window_start_tick) >= OUTPUT_WINDOW_TICKS
        {
            self.owner_pd = pd;
            self.owner_task = task;
            self.window_start_tick = now_tick;
            self.used_in_window = 0;
        }
        if self.used_in_window >= OUTPUT_BURST_MAX {
            return false;
        }
        self.used_in_window += 1;
        true
    }
}

/// Pack one 8-byte output/feature chunk matching [`unpack_output_chunk`].
#[inline]
pub fn pack_output_chunk(
    dev_id: i32,
    bus: u16,
    total: usize,
    idx: usize,
    chunk: &[u8],
    eof: bool,
) -> (u64, u64, u64) {
    let clen = chunk.len().min(8);
    let mut w = [0u8; 8];
    w[..clen].copy_from_slice(&chunk[..clen]);
    let a0 = ((dev_id as u32 as u64) << 32) | (u64::from(bus) << 16) | (total as u64);
    let a1 = (idx as u64) | ((clen as u64) << 16) | (u64::from(eof) << 24);
    (a0, a1, u64::from_le_bytes(w))
}

/// Encode a zero-motor stop report for `(vendor, product, bus)` when focus leaves a game
/// so rumble motors never stay latched on.
pub fn stop_rumble_report(vendor: u16, product: u16, bus: u16) -> ([u8; 78], usize) {
    let mut r = [0u8; 78];
    match vendor {
        0x054C if product == 0x0CE6 || product == 0x0DF2 => {
            if bus == BUS_BLUETOOTH {
                r[0] = 0x31;
                r[2] = 0x10;
                r[3] = 0x03;
                (r, 78)
            } else {
                r[0] = 0x02;
                r[1] = 0x03;
                (r, 48)
            }
        }
        0x054C => {
            if bus == BUS_BLUETOOTH {
                r[0] = 0x11;
                r[1] = 0xC0;
                r[3] = 0x07;
                (r, 78)
            } else {
                r[0] = 0x05;
                r[1] = 0x07;
                (r, 32)
            }
        }
        0x045E if is_xbox_vendor_class(vendor, product) || product >= 0x02D1 => {
            if bus == BUS_BLUETOOTH {
                r[..9].copy_from_slice(&[0x03, 0x0F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
                (r, 9)
            } else {
                r[..13].copy_from_slice(&[0x09, 0x00, 0x00, 0x09, 0x00, 0x0F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
                (r, 13)
            }
        }
        0x045E => {
            r[..8].copy_from_slice(&[0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
            (r, 8)
        }
        _ => {
            r[..6].copy_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
            (r, 6)
        }
    }
}

/// Unpack one 8-byte output/feature chunk sent by `HermitHidTransport::send_pdx_report`.
/// Returns `(dev_id, bus, total_len, seq_idx, chunk_len, eof, payload_8)`.
#[inline]
pub fn unpack_output_chunk(a0: u64, a1: u64, a2: u64) -> Option<(i32, u16, usize, usize, usize, bool, [u8; 8])> {
    let dev_id = (a0 >> 32) as u32 as i32;
    let bus = ((a0 >> 16) & 0xFFFF) as u16;
    let total = (a0 & 0xFFFF) as usize;
    let idx = (a1 & 0xFFFF) as usize;
    let chunk_len = ((a1 >> 16) & 0xFF) as usize;
    let eof = ((a1 >> 24) & 1) != 0;
    if total == 0 || total > 128 || chunk_len == 0 || chunk_len > 8 || idx * 8 >= total {
        return None;
    }
    Some((dev_id, bus, total, idx, chunk_len, eof, a2.to_le_bytes()))
}

/// Check whether a HID report descriptor declares a top-level Joystick (`0x01/0x04`)
/// or Game Pad (`0x01/0x05`) application collection.
pub fn is_hid_gamepad_descriptor(desc: &[u8]) -> bool {
    let mut page: u32 = 0;
    let mut usages = [0u32; 8];
    let mut n = 0usize;
    let mut i = 0usize;
    while i < desc.len() {
        let prefix = desc[i];
        if prefix == 0xFE {
            let Some(&len) = desc.get(i + 1) else { break };
            i += 3 + len as usize;
            continue;
        }
        let len = match prefix & 3 { 3 => 4, k => k as usize };
        if i + 1 + len > desc.len() {
            break;
        }
        let raw = desc[i + 1..i + 1 + len]
            .iter()
            .rev()
            .fold(0u32, |acc, &b| (acc << 8) | b as u32);
        let kind = (prefix >> 2) & 3;
        let tag = prefix >> 4;
        i += 1 + len;
        match (kind, tag) {
            (1, 0) => page = raw,
            (2, 0) => {
                let u = if len == 4 { raw } else { (page << 16) | raw };
                if n < usages.len() {
                    usages[n] = u;
                    n += 1;
                }
            }
            (0, 10) => {
                // Collection (Application = 0x01)
                if raw == 0x01
                    && usages[..n]
                        .iter()
                        .any(|&u| u == 0x0001_0004 || u == 0x0001_0005)
                {
                    return true;
                }
            }
            _ => {}
        }
        if kind == 0 {
            n = 0;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_attach_detach_and_report_chunks() {
        let info = AttachInfo {
            dev_id: 2,
            bus: BUS_BLUETOOTH,
            vendor: 0x054C,
            product: 0x0CE6,
            version: 0x0100,
        };
        let (a0, a1, _) = pack_attach(info);
        assert_eq!(unpack_attach(a0, a1), info);

        let (da0, _, _) = pack_detach(2);
        assert_eq!(unpack_detach(da0), 2);

        let payload = [0x31u8, 0x00, 0x80, 0x80, 0x80, 0x80, 0x00, 0xFF, 0x00, 0x28];
        let (r0, r1, r2) = pack_report_chunk(2, &payload, true);
        let (id, len, eof, out) = unpack_report_chunk(r0, r1, r2).unwrap();
        assert_eq!((id, len, eof), (2, payload.len(), true));
        assert_eq!(&out[..len], &payload);
    }

    #[test]
    fn detects_generic_gamepad_descriptor_and_rejects_mouse() {
        // Usage Page (Generic Desktop 0x01), Usage (Game Pad 0x05), Collection (Application)
        let pad = [0x05, 0x01, 0x09, 0x05, 0xA1, 0x01, 0xC0];
        assert!(is_hid_gamepad_descriptor(&pad));
        // Usage Page (Generic Desktop 0x01), Usage (Joystick 0x04), Collection (Application)
        let joy = [0x05, 0x01, 0x09, 0x04, 0xA1, 0x01, 0xC0];
        assert!(is_hid_gamepad_descriptor(&joy));
        // Usage Page (Generic Desktop 0x01), Usage (Mouse 0x02), Collection (Application)
        let mouse = [0x05, 0x01, 0x09, 0x02, 0xA1, 0x01, 0xC0];
        assert!(!is_hid_gamepad_descriptor(&mouse));
        assert!(is_known_gamepad_vid_pid(0x054C, 0x0CE6));
        assert!(is_known_gamepad_vid_pid(0x045E, 0x0B13));
        assert!(is_known_gamepad_vid_pid(0x057E, 0x2009));
    }

    #[test]
    fn caller_checks_enforce_shell_input_and_focused_program_only() {
        assert!(usb_output_caller_allowed(3));
        assert!(!usb_output_caller_allowed(0));
        assert!(!usb_output_caller_allowed(15));

        assert!(shell_input_caller_allowed(4, 4));
        assert!(!shell_input_caller_allowed(4, 99));
        assert!(!shell_input_caller_allowed(15, 4));

        assert!(shell_program_output_caller_allowed(20, 4, Some((20, 4))));
        assert!(!shell_program_output_caller_allowed(20, 5, Some((20, 4))));
        assert!(!shell_program_output_caller_allowed(21, 4, Some((20, 4))));
        assert!(!shell_program_output_caller_allowed(20, 4, None));

        // Controller input must drop cleanly when unfocused or obscured by Spotlight.
        assert!(shell_input_delivery_allowed(Some(20), false));
        assert!(!shell_input_delivery_allowed(None, false));
        assert!(!shell_input_delivery_allowed(Some(20), true));

        // Output rate limiter allows burst up to OUTPUT_BURST_MAX then throttles until next window.
        let mut lim = OutputRateLimiter::new();
        for _ in 0..OUTPUT_BURST_MAX {
            assert!(lim.check_and_record(100, 20, 4));
        }
        assert!(!lim.check_and_record(105, 20, 4));
        assert!(lim.check_and_record(100 + OUTPUT_WINDOW_TICKS, 20, 4));
        // Focus switch to another program gives fresh budget.
        assert!(lim.check_and_record(100 + OUTPUT_WINDOW_TICKS, 21, 5));

        let (pkt, n) = stop_rumble_report(0x054C, 0x0CE6, BUS_USB);
        assert_eq!(n, 48);
        assert_eq!(pkt[0], 0x02);
        let (a0, a1, a2) = pack_output_chunk(1, BUS_USB, 6, 0, &pkt[..6], true);
        let (id, bus, tot, idx, clen, eof, _) = unpack_output_chunk(a0, a1, a2).unwrap();
        assert_eq!((id, bus, tot, idx, clen, eof), (1, BUS_USB, 6, 0, 6, true));
    }
}
