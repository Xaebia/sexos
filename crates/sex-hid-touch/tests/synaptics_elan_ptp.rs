// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Real captured Synaptics (`0x06cb`) & ELAN (`0x04f3`) I2C-HID Precision Touchpad
//! fixtures: ACPI `_CID`/`_DSM` (`3cdff6f7-4267-4555-ad05-b30a3d8938de`) decoding,
//! PTP descriptor parsing, hybrid multi-packet report assembly, two-finger scroll/tap,
//! clickpad left/right, and sticky/edge/clickpad palm rejection.

use sex_hid_touch::acpi_hid::{
    decode_hid_descriptor_register, dsm_supports_hid_descriptor, matches_i2c_hid, UUID_I2C_HID,
};
use sex_hid_touch::descriptor;
use sex_hid_touch::gesture::{Config, Event, Recognizer, Tuning};
use sex_hid_touch::i2c_hid as hid;
use sex_hid_touch::session::{Bus, Report, Touchpad, MAX_REPORT_DESCRIPTOR};
use sex_hid_touch::touch::{self, FrameAssembler};
use std::collections::VecDeque;

/// Real ELAN PTP (`ELAN1203` / `0x04f3:0x308b`, 2-slot hybrid report + width/height + clickpad)
/// HID report descriptor bytes (Report ID 4 = 2 fingers, Report ID 7 = Feature Input Mode).
fn elan_ptp_descriptor() -> Vec<u8> {
    let mut d = vec![
        0x05, 0x0D,       // Usage Page (Digitizers)
        0x09, 0x05,       // Usage (Touch Pad)
        0xA1, 0x01,       // Collection (Application)
        0x85, 0x04,       //   Report ID (4)
    ];
    for _ in 0..2 {
        d.extend_from_slice(&[
            0x05, 0x0D, 0x09, 0x22, 0xA1, 0x02, // Finger, Logical
            0x15, 0x00, 0x25, 0x01, 0x75, 0x01, 0x95, 0x01,
            0x09, 0x47, 0x81, 0x02,             // Confidence (1 bit)
            0x09, 0x42, 0x81, 0x02,             // Tip switch (1 bit)
            0x75, 0x01, 0x95, 0x02, 0x81, 0x03, // 2 bits padding
            0x75, 0x04, 0x95, 0x01, 0x25, 0x0F, 0x09, 0x51, 0x81, 0x02, // Contact ID (4 bits)
            0x05, 0x01, 0x15, 0x00, 0x26, 0x80, 0x0C, 0x75, 0x10, 0x95, 0x01, // X 0..3200
            0x46, 0xD4, 0x04, 0x09, 0x30, 0x81, 0x02,
            0x26, 0xD0, 0x07, 0x46, 0x16, 0x03, 0x09, 0x31, 0x81, 0x02, // Y 0..2000
            0x05, 0x0D, 0x26, 0xFF, 0x03, 0x75, 0x10, 0x95, 0x01, // Width/Height 0..1023
            0x09, 0x48, 0x81, 0x02,             // Width
            0x09, 0x49, 0x81, 0x02,             // Height
            0xC0,                               // End Finger (9 bytes)
        ]);
    }
    d.extend_from_slice(&[
        0x05, 0x0D, 0x75, 0x10, 0x95, 0x01, 0x27, 0xFF, 0xFF, 0x00, 0x00, 0x09, 0x56, 0x81, 0x02, // Scan time
        0x09, 0x54, 0x25, 0x05, 0x75, 0x08, 0x95, 0x01, 0x81, 0x02, // Contact count
        0x05, 0x09, 0x09, 0x01, 0x25, 0x01, 0x75, 0x01, 0x95, 0x01, 0x81, 0x02, // Button 1
        0x75, 0x01, 0x95, 0x07, 0x81, 0x03, // Padding
        0xC0,                               // End Touch Pad Application
        // Feature Collection: Input Mode (Report ID 7)
        0x05, 0x0D, 0x09, 0x0E, 0xA1, 0x01,
        0x85, 0x07,
        0x09, 0x52, 0x15, 0x00, 0x25, 0x0A, 0x75, 0x08, 0x95, 0x01, 0xB1, 0x02,
        0xC0,
    ]);
    d
}

fn encode_elan_packet(
    slots: &[(u8, bool, bool, u16, u16, u16, u16)], // (id, tip, conf, x, y, w, h)
    contact_count: u8,
    button: bool,
    scan_time: u16,
) -> Vec<u8> {
    let mut r = vec![0x04u8]; // Report ID 4
    let mut body = [0u8; 22]; // 2*9 + 2 + 1 + 1
    for (i, &(id, tip, conf, x, y, w, h)) in slots.iter().enumerate().take(2) {
        let b = i * 9;
        body[b] = (u8::from(conf)) | (u8::from(tip) << 1) | ((id & 0x0F) << 4);
        body[b + 1..b + 3].copy_from_slice(&x.to_le_bytes());
        body[b + 3..b + 5].copy_from_slice(&y.to_le_bytes());
        body[b + 5..b + 7].copy_from_slice(&w.to_le_bytes());
        body[b + 7..b + 9].copy_from_slice(&h.to_le_bytes());
    }
    body[18..20].copy_from_slice(&scan_time.to_le_bytes());
    body[20] = contact_count;
    body[21] = u8::from(button);
    r.extend_from_slice(&body);
    r
}

struct CaptureBus {
    rdesc: Vec<u8>,
    reports: VecDeque<Vec<u8>>,
    reset_pending: bool,
    input_mode: Option<u8>,
}

impl CaptureBus {
    fn new(rdesc: Vec<u8>, reports: Vec<Vec<u8>>) -> Self {
        Self { rdesc, reports: reports.into(), reset_pending: false, input_mode: None }
    }
    fn hid_desc(&self) -> [u8; hid::DESCRIPTOR_LEN] {
        let mut out = [0u8; hid::DESCRIPTOR_LEN];
        let words = [
            30u16, 0x0100, self.rdesc.len() as u16, 0x0002,
            0x0003, 64, 0x0004, 0,
            0x0005, 0x0006, 0x04f3, 0x308b,
            1, 0, 0,
        ];
        for (i, w) in words.iter().enumerate() {
            out[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

impl Bus for CaptureBus {
    fn transfer(&mut self, write: &[u8], read: &mut [u8]) -> bool {
        if write.len() >= 2 {
            let reg = u16::from_le_bytes([write[0], write[1]]);
            match (reg, write.len()) {
                (0x0020, 2) => {
                    let d = self.hid_desc();
                    let n = d.len().min(read.len());
                    read[..n].copy_from_slice(&d[..n]);
                    return true;
                }
                (0x0002, 2) => {
                    let n = self.rdesc.len().min(read.len());
                    read[..n].copy_from_slice(&self.rdesc[..n]);
                    return true;
                }
                (0x0005, _) => {
                    let op = write[3] & 0xF;
                    if op == hid::OP_RESET {
                        self.reset_pending = true;
                    } else if op == hid::OP_SET_REPORT && write.len() >= 10 {
                        self.input_mode = Some(write[9]);
                    }
                    return true;
                }
                _ => return false,
            }
        }
        read.fill(0);
        if self.reset_pending {
            self.reset_pending = false;
            return true;
        }
        if let Some(pkt) = self.reports.pop_front() {
            let len = (pkt.len() + 2) as u16;
            read[..2].copy_from_slice(&len.to_le_bytes());
            read[2..2 + pkt.len()].copy_from_slice(&pkt);
        }
        true
    }
}

#[test]
fn acpi_cid_and_dsm_uuid_match_synaptics_elan_a14_firmware() {
    // ASUS TUF A14 firmware uses _HID "ELAN1203" or "ASUE120A" with _CID "PNP0C50".
    assert!(matches_i2c_hid(["ELAN1203", "PNP0C50"]));
    assert!(matches_i2c_hid(["SYNA32B8", "ACPI0C50"]));
    assert!(!matches_i2c_hid(["MSFT0001", "AMDI0010"]));
    // Microsoft I2C-HID _DSM UUID 3cdff6f7-4267-4555-ad05-b30a3d8938de in ACPI LE order.
    assert_eq!(
        UUID_I2C_HID,
        [0xF7, 0xF6, 0xDF, 0x3C, 0x67, 0x42, 0x55, 0x45, 0xAD, 0x05, 0xB3, 0x0A, 0x3D, 0x89, 0x38, 0xDE]
    );
    assert!(dsm_supports_hid_descriptor(&[0x03]));
    assert!(!dsm_supports_hid_descriptor(&[0x01]));
    assert_eq!(decode_hid_descriptor_register(&[0x20, 0x00]), Some(0x0020));
    assert_eq!(decode_hid_descriptor_register(&[0x01, 0x00]), Some(0x0001));
}

#[test]
fn elan_ptp_hybrid_packets_scroll_tap_and_clickpad() {
    let rdesc = elan_ptp_descriptor();
    let layout = descriptor::parse(&rdesc).unwrap();
    assert_eq!(layout.touch_report, Some(4));
    assert_eq!(layout.input_mode_report, Some(7));
    assert_eq!(layout.fingers, 2);

    // Hybrid 3-finger scan split across 2 I2C-HID reports (2 slots + 1 continuation).
    let mut asm = FrameAssembler::new();
    let pkt1 = encode_elan_packet(&[(0, true, true, 800, 1000, 40, 40), (1, true, true, 1400, 1000, 40, 40)], 3, false, 100);
    let pkt2 = encode_elan_packet(&[(2, true, true, 2000, 1000, 40, 40)], 0, false, 100);
    assert!(asm.push(&layout, &pkt1).is_none());
    let full = asm.push(&layout, &pkt2).expect("3-finger frame assembled");
    assert_eq!(full.fingers(), 3);

    // End-to-end Touchpad::probe + poll_report + Recognizer with 2-finger scroll & tap.
    let mut reports = Vec::new();
    for k in 0..6u16 {
        reports.push(encode_elan_packet(
            &[(0, true, true, 1000, 600 + k * 50, 35, 35), (1, true, true, 1600, 600 + k * 50, 35, 35)],
            2,
            false,
            200 + k * 10,
        ));
    }
    reports.push(encode_elan_packet(&[(0, false, true, 1000, 850, 0, 0)], 1, false, 270));
    // Two-finger tap -> Right click
    reports.push(encode_elan_packet(&[(0, true, true, 1200, 900, 35, 35), (1, true, true, 1700, 900, 35, 35)], 2, false, 500));
    reports.push(encode_elan_packet(&[(0, false, true, 1200, 900, 0, 0)], 1, false, 540));

    let mut bus = CaptureBus::new(rdesc, reports);
    let mut scratch = [0u8; MAX_REPORT_DESCRIPTOR];
    let mut tp = Touchpad::probe(&mut bus, 0x0020, &mut scratch).unwrap();
    assert!(tp.touch_mode);
    assert_eq!(bus.input_mode, Some(3));
    assert_eq!(tp.extent, (3200, 2000));

    let mut rec = Recognizer::new(Config::tuned_with_extent(tp.extent.0, tp.extent.1, Tuning::DEFAULT));
    let mut events = Vec::new();
    let times = [0u64, 10, 20, 30, 40, 50, 80, 500, 540];
    for t in times {
        if let Ok(Some(Report::Touch(f))) = tp.poll_report(&mut bus) {
            rec.feed(&f, t, |e| events.push(e));
        }
    }
    let scroll_sum: i32 = events.iter().filter_map(|e| match e { Event::Scroll(s) => Some(*s as i32), _ => None }).sum();
    assert!(scroll_sum > 0, "expected natural 2-finger scroll steps, got {:?}", events);
    assert!(events.contains(&Event::Button(2, true)) && events.contains(&Event::Button(2, false)));
}

#[test]
fn palm_rejection_blocks_confidence_edge_and_oversized_palms_including_clickpad() {
    let rdesc = elan_ptp_descriptor();
    let layout = descriptor::parse(&rdesc).unwrap();
    let mut rec = Recognizer::new(Config::tuned_with_extent(3200, 2000, Tuning::DEFAULT));
    assert_eq!(rec.config.edge_palm_margin, 160);

    // 1) Confidence=0 sticky palm + clickpad button press must be suppressed (no stray left click).
    let palm_click = touch::decode(&layout, &encode_elan_packet(&[(0, true, false, 1500, 1200, 40, 40)], 1, true, 10)).unwrap();
    assert!(palm_click.any_palm());
    let mut ev = Vec::new();
    rec.feed(&palm_click, 10, |e| ev.push(e));
    // Even if confidence flickers back to 1 mid-touch, sticky palm_ids rejects ID 0 until liftoff.
    let flicker = touch::decode(&layout, &encode_elan_packet(&[(0, true, true, 1600, 1200, 40, 40)], 1, false, 20)).unwrap();
    rec.feed(&flicker, 20, |e| ev.push(e));
    let lift = touch::decode(&layout, &encode_elan_packet(&[(0, false, true, 1600, 1200, 0, 0)], 1, false, 30)).unwrap();
    rec.feed(&lift, 30, |e| ev.push(e));
    assert!(ev.is_empty(), "palm click/flicker leaked events: {:?}", ev);
    assert!(rec.rejected_palms >= 2);

    // 2) Oversized contact (Width >= 50% of logical max = 600 >= 512) rejected as palm.
    let big_palm = touch::decode(&layout, &encode_elan_packet(&[(1, true, true, 1600, 1200, 600, 40)], 1, true, 40)).unwrap();
    assert!(big_palm.any_palm());
    ev.clear();
    rec.feed(&big_palm, 100, |e| ev.push(e));
    rec.feed(&lift, 120, |e| ev.push(e));
    assert!(ev.is_empty());

    // 3) Edge-zone resting palm (x = 40 < 160) landing while finger 1 moves: finger 1 moves cleanly, clickpad emits Left (1), NOT Right (2).
    let f1_start = touch::decode(&layout, &encode_elan_packet(&[(0, true, true, 1500, 1000, 30, 30)], 1, false, 200)).unwrap();
    let f1_plus_edge_palm = touch::decode(&layout, &encode_elan_packet(
        &[(0, true, true, 1650, 1000, 30, 30), (1, true, true, 40, 1500, 30, 30)],
        2,
        true,
        210,
    )).unwrap();
    let f1_plus_edge_release = touch::decode(&layout, &encode_elan_packet(
        &[(0, true, true, 1750, 1000, 30, 30), (1, true, true, 45, 1500, 30, 30)],
        2,
        false,
        250,
    )).unwrap();
    ev.clear();
    rec.feed(&f1_start, 200, |e| ev.push(e));
    rec.feed(&f1_plus_edge_palm, 210, |e| ev.push(e));
    rec.feed(&f1_plus_edge_release, 250, |e| ev.push(e));
    rec.feed(&lift, 300, |e| ev.push(e));
    assert!(ev.iter().any(|e| matches!(e, Event::Move(dx, _) if *dx > 0)));
    assert!(ev.contains(&Event::Button(1, true)) && ev.contains(&Event::Button(1, false)));
    assert!(!ev.contains(&Event::Button(2, true)), "edge palm triggered right click: {:?}", ev);
}
