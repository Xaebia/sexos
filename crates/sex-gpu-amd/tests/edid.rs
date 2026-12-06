// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Slice A5c: the preferred mode of a hand-built, real-shaped 2560x1600 @ 165 Hz
//! eDP EDID. Like the 16" 165 Hz panels in this class, the base block can only
//! hold the 60 Hz timing (a base-block detailed timing tops out at 655.35 MHz)
//! and the 165 Hz one sits in a DisplayID 2.0 Type VII block, both preferred;
//! DRM's sort puts the 165 Hz one first, so amdgpu lights it.
use sex_gpu_amd::cmdtable::Depth;
use sex_gpu_amd::edid::{self, EdidError, Source};

fn checksum(b: &mut [u8]) { let s = b[..127].iter().fold(0u8, |a, &x| a.wrapping_add(x)); b[127] = 0u8.wrapping_sub(s); }

/// 2560x1600, h 48/32/80, v 3/6/37, +hsync -vsync, at `clock_10khz`.
fn dtd(clock_10khz: u16) -> [u8; 18] {
    let (ha, hb, va, vb, hf, hs, vf, vs) = (2560u16, 160u16, 1600u16, 46u16, 48u16, 32u16, 3u16, 6u16);
    let mut d = [0u8; 18];
    d[0..2].copy_from_slice(&clock_10khz.to_le_bytes());
    d[2] = ha as u8; d[3] = hb as u8; d[4] = ((ha >> 8) << 4 | (hb >> 8)) as u8;
    d[5] = va as u8; d[6] = vb as u8; d[7] = ((va >> 8) << 4 | (vb >> 8)) as u8;
    d[8] = hf as u8; d[9] = hs as u8; d[10] = ((vf & 0xF) << 4 | (vs & 0xF)) as u8;
    d[11] = ((hf >> 8) << 6 | (hs >> 8) << 4 | (vf >> 4) << 2 | (vs >> 4)) as u8;
    d[12] = 0x54; d[13] = 0xD2; d[14] = 0x10; // 340 x 210 mm
    d[17] = 0x18 | 0x02; // digital separate sync, hsync +, vsync -
    d
}

fn text(tag: u8, s: &[u8]) -> [u8; 18] {
    let mut d = [0u8; 18];
    d[3] = tag;
    let mut t = [0x20u8; 13];
    t[..s.len()].copy_from_slice(s);
    if s.len() < 13 { t[s.len()] = 0x0A; }
    d[5..].copy_from_slice(&t);
    d
}

/// DisplayID 2.0 Type VII timing: fields minus one, clock in kHz.
fn type7(clock_khz: u32, preferred: bool) -> [u8; 20] {
    let mut t = [0u8; 20];
    t[0..3].copy_from_slice(&(clock_khz - 1).to_le_bytes()[..3]);
    t[3] = if preferred { 0x80 } else { 0 } | 0x08;
    let mut w = |i: usize, v: u16| t[i..i + 2].copy_from_slice(&v.to_le_bytes());
    w(4, 2559); w(6, 159); w(8, 0x8000 | 47); w(10, 31);
    w(12, 1599); w(14, 45); w(16, 2); w(18, 5);
    t
}

fn edid(ext: Option<bool>) -> Vec<u8> {
    let mut b = vec![0u8; 128];
    b[..8].copy_from_slice(&edid::HEADER);
    b[8] = 0x09; b[9] = 0xE5; // "BOE"
    b[10] = 0x2C; b[11] = 0x0C; b[16] = 1; b[17] = 34;
    b[0x12] = 1; b[0x13] = 4;
    b[0x14] = 0xA5; // digital, 8 bpc, DisplayPort
    b[0x15] = 34; b[0x16] = 21; b[0x17] = 0x78; b[0x18] = 0x02;
    b[0x19..0x23].copy_from_slice(&[0x0A, 0x25, 0xA5, 0x54, 0x4C, 0x99, 0x26, 0x0E, 0x50, 0x54]);
    for i in 0..8 { b[0x26 + 2 * i] = 1; b[0x27 + 2 * i] = 1; }
    // 2560x1600 at 60 Hz: 2720 x 1646 x 60 = 268.63 MHz.
    b[0x36..0x48].copy_from_slice(&dtd(26863));
    b[0x48..0x5A].copy_from_slice(&text(0x10, b""));
    b[0x5A..0x6C].copy_from_slice(&text(0xFE, b"BOE CQ"));
    b[0x6C..0x7E].copy_from_slice(&text(0xFE, b"NE160QDM-NM4"));
    b[0x7E] = ext.is_some() as u8;
    checksum(&mut b);
    if let Some(pref) = ext {
        let mut e = vec![0u8; 128];
        e[0] = edid::DISPLAYID_EXT;
        e[1] = 0x20; e[2] = 23; e[3] = 0x07; e[4] = 0;
        e[5] = edid::DISPLAYID_TYPE_7; e[6] = 0; e[7] = 20;
        // 2560x1600 at 165 Hz: 738.71 MHz.
        e[8..28].copy_from_slice(&type7(738_710, pref));
        let s = e[1..28].iter().fold(0u8, |a, &x| a.wrapping_add(x));
        e[28] = 0u8.wrapping_sub(s);
        checksum(&mut e);
        b.extend(e);
    }
    b
}

#[test]
fn picks_the_165_hz_displayid_mode() {
    let e = edid(Some(true));
    assert_eq!(e.len(), 256);
    let d = edid::preferred(&e).unwrap();
    assert_eq!(d.source, Source::DisplayIdType7);
    let t = d.timing;
    assert_eq!((t.pixel_khz, t.h_active, t.h_front, t.h_sync, t.h_back), (738_710, 2560, 48, 32, 80));
    assert_eq!((t.v_active, t.v_front, t.v_sync, t.v_back), (1600, 3, 6, 37));
    assert_eq!((t.h_total(), t.v_total()), (2720, 1646));
    assert_eq!((t.hsync_positive, t.vsync_positive), (true, false));
    assert_eq!(edid::vrefresh(&t), 165);
    assert_eq!(t.depth, Depth::Bpc8);
    assert_eq!(d.panel_bpc, Some(8));
}

#[test]
fn base_block_alone_gives_the_60_hz_timing() {
    let e = edid(None);
    let d = edid::preferred(&e).unwrap();
    assert_eq!(d.source, Source::BaseBlock);
    assert!(d.preferred);
    assert_eq!((d.timing.pixel_khz, edid::vrefresh(&d.timing), d.width_mm, d.height_mm), (268_630, 60, 340, 210));
    // The same descriptor through sex-kms's (heap) parser.
    let k = sex_kms::edid_parser::parse_dtd(&e[0x36..0x48]).unwrap();
    assert_eq!((k.pixel_clock_khz, k.h_active as u32, k.h_sync_offset as u32, k.h_sync_pulse as u32, k.h_blanking as u32),
        (d.timing.pixel_khz, d.timing.h_active, d.timing.h_front, d.timing.h_sync, d.timing.h_front + d.timing.h_sync + d.timing.h_back));
    assert_eq!((k.v_active as u32, k.v_sync_offset as u32, k.v_sync_pulse as u32, k.h_sync_positive, k.v_sync_positive),
        (d.timing.v_active, d.timing.v_front, d.timing.v_sync, d.timing.hsync_positive, d.timing.vsync_positive));
}

#[test]
fn a_non_preferred_displayid_mode_does_not_win() {
    let d = edid::preferred(&edid(Some(false))).unwrap();
    assert_eq!(d.source, Source::BaseBlock);
    let mut seen = 0;
    edid::for_each_detailed(&edid(Some(false)), |_| seen += 1).unwrap();
    assert_eq!(seen, 2);
}

#[test]
fn rejects_broken_edids() {
    let mut e = edid(None);
    e[0x40] ^= 1;
    assert_eq!(edid::preferred(&e), Err(EdidError::Checksum));
    assert_eq!(edid::preferred(&e[..100]), Err(EdidError::Short));
    let mut h = edid(None);
    h[1] = 0;
    assert_eq!(edid::preferred(&h), Err(EdidError::Header));
    // A DisplayID section with a bad section checksum is ignored (DRM does the same).
    let mut x = edid(Some(true));
    x[128 + 28] ^= 0x55;
    let s = x[128..255].iter().fold(0u8, |a, &v| a.wrapping_add(v));
    x[255] = 0u8.wrapping_sub(s);
    assert_eq!(edid::preferred(&x).unwrap().source, Source::BaseBlock);
}
