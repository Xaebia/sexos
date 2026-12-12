// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Slice A5d: HDMI sink caps from the CTA extension, the VIC, the AVI info
//! frame bytes (DC's `set_avi_info_frame`) and the VPG / HDMI generic packet
//! writes (`enc3_stream_encoder_update_hdmi_info_packets`).
mod common;
use common::*;
use sex_gpu_amd::cmdtable::Depth;
use sex_gpu_amd::infoframe::{self, HdmiSink};
use sex_gpu_amd::modeset::Timing;

const fn s2(x: u32) -> u32 { (0x34C0 + x) * 4 }
const fn v(x: u32) -> u32 { s2(x + 0x124) } // DIG / VPG instance 1

fn fhd60() -> Timing {
    Timing { pixel_khz: 148_500, h_active: 1920, h_front: 88, h_sync: 44, h_back: 148, v_active: 1080, v_front: 4, v_sync: 5, v_back: 36,
        hsync_positive: true, vsync_positive: true, depth: Depth::Bpc8 }
}

/// Base block (contents irrelevant here) plus a CTA block with an HDMI VSDB,
/// an HF-VSDB (SCDC present, LTE_340Mcsc_scramble) and a VCDB with QS.
fn cta_edid(scdc: bool) -> Vec<u8> {
    let mut e = vec![0u8; 256];
    e[126] = 1;
    let c = &mut e[128..];
    c[0] = 0x02;
    c[1] = 3;
    let blocks: Vec<u8> = [
        vec![0x65, 0x03, 0x0C, 0x00, 0x10, 0x00],                          // HDMI VSDB, 1.0.0.0
        vec![0x66, 0xD8, 0x5D, 0xC4, 0x01, 0x78, if scdc { 0x88 } else { 0 }], // HF-VSDB
        vec![0xE2, 0x00, 0x40],                                            // VCDB: QS
    ].concat();
    c[4..4 + blocks.len()].copy_from_slice(&blocks);
    c[2] = 4 + blocks.len() as u8;
    e
}

#[test]
fn cta_caps_vic_and_range() {
    let s = infoframe::parse_cta(&cta_edid(true));
    assert_eq!(s, HdmiSink { is_hdmi: true, scdc_present: true, lte_340_scramble: true, qs: true, hdmi2: true });
    let plain = infoframe::parse_cta(&cta_edid(false));
    assert!(!plain.scdc_present && !plain.hdmi2 && plain.is_hdmi);
    assert_eq!(infoframe::vic(&fhd60(), &s), 16);
    // 148.35 MHz (60/1.001) is still VIC 16; 1080p50 has no 1/1.001 variant.
    assert_eq!(infoframe::vic(&Timing { pixel_khz: 148_352, ..fhd60() }, &s), 16);
    assert_eq!(infoframe::vic(&Timing { h_front: 528, pixel_khz: 148_352, ..fhd60() }, &s), 0);
    assert_eq!(infoframe::vic(&Timing { h_front: 528, ..fhd60() }, &s), 31);
    // 2160p60 only for an HDMI 2 sink.
    let uhd = Timing { pixel_khz: 594_000, h_active: 3840, h_front: 176, h_sync: 88, h_back: 296, v_active: 2160, v_front: 8, v_sync: 10,
        v_back: 72, ..fhd60() };
    assert_eq!(infoframe::vic(&uhd, &s), 97);
    assert_eq!(infoframe::vic(&uhd, &plain), 0);
    assert!(infoframe::limited_range(&s, 16) && !infoframe::limited_range(&s, 1) && !infoframe::limited_range(&HdmiSink::default(), 16));
}

#[test]
fn avi_bytes_for_1080p60_limited() {
    let p = infoframe::avi(&fhd60(), 16, true, true);
    assert_eq!(p.hb, [0x82, 2, 13, 0]);
    assert_eq!(&p.sb[..14], &[0xAA, 0x1E, 0x08, 0x84, 16, 0, 0, 0, 0x66, 0x04, 0, 0, 0x99, 0x08]);
    assert!(p.sb[14..].iter().all(|&b| b == 0));
    // Header + body sum to zero.
    let sum = p.sb[..14].iter().fold(0x82u8.wrapping_add(2).wrapping_add(13), |a, &b| a.wrapping_add(b));
    assert_eq!(sum, 0);
    // No QS bit: Q stays 0; VIC 0 for an unknown mode.
    let q = infoframe::avi(&fhd60(), 0, false, false);
    assert_eq!((q.sb[3], q.sb[4]), (0x80, 0));
}

#[test]
fn hdmi_info_packets_through_vpg() {
    let mut m = Dcn::new();
    let p = infoframe::avi(&fhd60(), 16, true, true);
    infoframe::vpg_poweron(&mut m, 1);
    infoframe::update_hdmi_info_packets(&mut m, 1, &p);
    let mut want = vec![
        (v(0x206D), 1),
        (v(0x20B1), 0x1000), (v(0x20BA), 1),
        (v(0x206C), 0x10), (v(0x2068), 0), (v(0x2069), 0x000D_0282),
        (v(0x2069), 0x8408_1EAA), (v(0x2069), 0x10), (v(0x2069), 0x0466), (v(0x2069), 0x0899),
    ];
    want.extend([(v(0x2069), 0); 4]);
    want.extend([(v(0x206B), 1), (v(0x20A5), 3), (v(0x20A9), 2),
        // hfvsif(5), gamut(2), vendor(1), spd(3), hdrsmd(4), vtem(6): off
        (v(0x20A5), 3), (v(0x20AB), 0), (v(0x20A5), 3), (v(0x20AA), 0), (v(0x20A5), 3), (v(0x20A9), 2),
        (v(0x20A5), 3), (v(0x20AA), 0), (v(0x20A5), 3), (v(0x20AB), 0), (v(0x20A5), 3), (v(0x20AC), 0)]);
    assert_eq!(m.log, want);
}
