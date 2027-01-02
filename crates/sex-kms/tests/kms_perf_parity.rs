// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Comprehensive parity, adversarial boundary/overflow hardening, and
//! `black_box` microbenchmark suite for `sex-kms`.

use std::hint::black_box;
use std::time::Instant;

use sex_kms::atomic_modeset::{
    AtomicCommit, ConnectorBinding, CrtcState, GammaLut, HardwareCaps, ModesetError,
    ModesetPlanner, PlaneCaps, PlaneState as AtomicPlaneState,
};
use sex_kms::commit::{self, Change, Commit, ALLOW_MODESET};
use sex_kms::edid::{self, Edid, EdidError, BLOCK, HEADER};
use sex_kms::edid_parser::{
    parse_edid, verify_block_checksum, EdidParseError, VrrCapabilities, VrrSource, CTA_EXT_TAG,
    DISPLAYID_EXT_TAG,
};
use sex_kms::mode::{
    best_mode, cta_vic, cvt_rb, cvt_rb2, gtf, sort_modes, Mode, ESTABLISHED, FLAG_HSYNC_POSITIVE,
    FLAG_INTERLACED, FLAG_PREFERRED, FLAG_VSYNC_POSITIVE,
};
use sex_kms::model::{
    coalesce_damage, Connector, ConnectorKind, Device, Format, Framebuffer, Plane, PlaneKind, Rect,
    State, Status,
};

#[path = "fixtures/edid.rs"]
mod fixtures;

/// Simple deterministic xorshift64 PRNG for adversarial fuzzing (zero external deps).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

fn make_rich_tv_edid() -> Vec<u8> {
    let mut b = vec![0u8; 256];
    b[..8].copy_from_slice(&HEADER);
    b[8] = 0x10;
    b[9] = 0xac;
    b[18] = 1;
    b[19] = 4;
    b[20] = 0xa5;
    b[21] = 60;
    b[22] = 34;
    b[126] = 1;
    b[35] = 0xff;
    b[36] = 0xff;
    for i in 0..8 {
        b[38 + 2 * i] = 1;
        b[39 + 2 * i] = 1;
    }
    b[38] = (1920 / 8 - 31) as u8;
    b[39] = 0xc0;
    b[40] = (1280 / 8 - 31) as u8;
    b[41] = 0xc0;
    let m1 = cta_vic(97).unwrap();
    let m2 = cta_vic(16).unwrap();
    b[54..72].copy_from_slice(&fixtures::dtd(&m1, 600, 340));
    b[72..90].copy_from_slice(&fixtures::dtd(&m2, 600, 340));
    b[90..108].copy_from_slice(&[
        0, 0, 0, 0xfc, 0, b'D', b'E', b'L', b'L', b' ', b'U', b'3', b'2', b'2', b'3', b'Q', b'E',
        0x0a,
    ]);
    b[108..126].copy_from_slice(&[
        0, 0, 0, 0xfd, 0, 48, 144, 30, 250, 60, 0, 0x0a, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    ]);
    fixtures::fix(&mut b[..128]);
    let x = &mut b[128..];
    x[0] = CTA_EXT_TAG;
    x[1] = 3;
    x[3] = 0x40;
    let mut p = 4usize;
    let vics = [
        97u8, 96, 95, 94, 93, 16, 31, 32, 34, 4, 19, 1, 97, 16, 118, 117,
    ];
    x[p] = (2 << 5) | (vics.len() as u8);
    x[p + 1..p + 1 + vics.len()].copy_from_slice(&vics);
    p += 1 + vics.len();
    // HDMI 1.4 VSDB
    x[p..p + 8].copy_from_slice(&[0x67, 0x03, 0x0c, 0x00, 0x10, 0x00, 0x38, 120]);
    p += 8;
    // HDMI 2.1 HF-VSDB
    x[p..p + 11].copy_from_slice(&[
        0x6a, 0xd8, 0x5d, 0xc4, 1, 120, 0x88, 0x61, 0x12, 40, 144,
    ]);
    p += 11;
    // HDR Static Metadata
    x[p..p + 7].copy_from_slice(&[0xe6, 0x06, 0x0d, 0x01, 138, 112, 10]);
    p += 7;
    x[2] = p as u8;
    let m720 = cta_vic(19).unwrap();
    x[p..p + 18].copy_from_slice(&fixtures::dtd(&m720, 600, 340));
    fixtures::fix(x);
    b
}

#[test]
fn cta_vic_exhaustive_256_table_parity_and_established_validity() {
    const P: u8 = FLAG_HSYNC_POSITIVE | FLAG_VSYNC_POSITIVE;
    const PI: u8 = P | FLAG_INTERLACED;
    let reference = |vic: u8| -> Option<Mode> {
        Some(match vic {
            1 => Mode::new(25_175, [640, 656, 752, 800], [480, 490, 492, 525], 0),
            2 | 3 => Mode::new(27_000, [720, 736, 798, 858], [480, 489, 495, 525], 0),
            17 | 18 => Mode::new(27_000, [720, 732, 796, 864], [576, 581, 586, 625], 0),
            60 | 65 => Mode::new(59_400, [1280, 3040, 3080, 3300], [720, 725, 730, 750], P),
            61 | 66 => Mode::new(74_250, [1280, 3700, 3740, 3960], [720, 725, 730, 750], P),
            62 | 67 => Mode::new(74_250, [1280, 3040, 3080, 3300], [720, 725, 730, 750], P),
            108 | 109 => Mode::new(90_000, [1280, 2240, 2280, 2500], [720, 725, 730, 750], P),
            19 | 68 => Mode::new(74_250, [1280, 1720, 1760, 1980], [720, 725, 730, 750], P),
            4 | 69 => Mode::new(74_250, [1280, 1390, 1430, 1650], [720, 725, 730, 750], P),
            41 | 70 => Mode::new(148_500, [1280, 1720, 1760, 1980], [720, 725, 730, 750], P),
            47 | 71 => Mode::new(148_500, [1280, 1390, 1430, 1650], [720, 725, 730, 750], P),
            5 => Mode::new(74_250, [1920, 2008, 2052, 2200], [1080, 1084, 1094, 1125], PI),
            20 => Mode::new(74_250, [1920, 2448, 2492, 2640], [1080, 1084, 1094, 1125], PI),
            32 | 72 => Mode::new(74_250, [1920, 2558, 2602, 2750], [1080, 1084, 1089, 1125], P),
            33 | 73 => Mode::new(74_250, [1920, 2448, 2492, 2640], [1080, 1084, 1089, 1125], P),
            34 | 74 => Mode::new(74_250, [1920, 2008, 2052, 2200], [1080, 1084, 1089, 1125], P),
            111 | 112 => Mode::new(148_500, [1920, 2558, 2602, 2750], [1080, 1084, 1089, 1125], P),
            31 | 75 => Mode::new(148_500, [1920, 2448, 2492, 2640], [1080, 1084, 1089, 1125], P),
            16 | 76 => Mode::new(148_500, [1920, 2008, 2052, 2200], [1080, 1084, 1089, 1125], P),
            64 | 77 => Mode::new(297_000, [1920, 2448, 2492, 2640], [1080, 1084, 1089, 1125], P),
            63 | 78 => Mode::new(297_000, [1920, 2008, 2052, 2200], [1080, 1084, 1089, 1125], P),
            86 => Mode::new(99_000, [2560, 3558, 3602, 3750], [1080, 1084, 1089, 1100], P),
            87 => Mode::new(90_000, [2560, 3008, 3052, 3200], [1080, 1084, 1089, 1125], P),
            88 => Mode::new(118_800, [2560, 3328, 3372, 3520], [1080, 1084, 1089, 1125], P),
            113 => Mode::new(198_000, [2560, 3558, 3602, 3750], [1080, 1084, 1089, 1100], P),
            89 => Mode::new(185_625, [2560, 3108, 3152, 3300], [1080, 1084, 1089, 1125], P),
            90 => Mode::new(198_000, [2560, 2808, 2852, 3000], [1080, 1084, 1089, 1100], P),
            91 => Mode::new(371_250, [2560, 2778, 2822, 2970], [1080, 1084, 1089, 1250], P),
            92 => Mode::new(495_000, [2560, 3108, 3152, 3300], [1080, 1084, 1089, 1250], P),
            93 | 103 => Mode::new(297_000, [3840, 5116, 5204, 5500], [2160, 2168, 2178, 2250], P),
            94 | 104 => Mode::new(297_000, [3840, 4896, 4984, 5280], [2160, 2168, 2178, 2250], P),
            95 | 105 => Mode::new(297_000, [3840, 4016, 4104, 4400], [2160, 2168, 2178, 2250], P),
            114 | 116 => Mode::new(594_000, [3840, 5116, 5204, 5500], [2160, 2168, 2178, 2250], P),
            96 | 106 => Mode::new(594_000, [3840, 4896, 4984, 5280], [2160, 2168, 2178, 2250], P),
            97 | 107 => Mode::new(594_000, [3840, 4016, 4104, 4400], [2160, 2168, 2178, 2250], P),
            117 | 119 => Mode::new(1_188_000, [3840, 4896, 4984, 5280], [2160, 2168, 2178, 2250], P),
            118 | 120 => Mode::new(1_188_000, [3840, 4016, 4104, 4400], [2160, 2168, 2178, 2250], P),
            98 => Mode::new(297_000, [4096, 5116, 5204, 5500], [2160, 2168, 2178, 2250], P),
            99 => Mode::new(297_000, [4096, 5064, 5152, 5280], [2160, 2168, 2178, 2250], P),
            100 => Mode::new(297_000, [4096, 4184, 4272, 4400], [2160, 2168, 2178, 2250], P),
            115 => Mode::new(594_000, [4096, 5116, 5204, 5500], [2160, 2168, 2178, 2250], P),
            101 => Mode::new(594_000, [4096, 5064, 5152, 5280], [2160, 2168, 2178, 2250], P),
            102 => Mode::new(594_000, [4096, 4184, 4272, 4400], [2160, 2168, 2178, 2250], P),
            218 => Mode::new(1_188_000, [4096, 4896, 4984, 5280], [2160, 2168, 2178, 2250], P),
            219 => Mode::new(1_188_000, [4096, 4184, 4272, 4400], [2160, 2168, 2178, 2250], P),
            121 => Mode::new(396_000, [5120, 7116, 7204, 7500], [2160, 2168, 2178, 2200], P),
            122 => Mode::new(396_000, [5120, 6816, 6904, 7200], [2160, 2168, 2178, 2200], P),
            123 => Mode::new(396_000, [5120, 5784, 5872, 6000], [2160, 2168, 2178, 2200], P),
            124 => Mode::new(742_500, [5120, 5866, 5954, 6250], [2160, 2168, 2178, 2475], P),
            125 => Mode::new(742_500, [5120, 6216, 6304, 6600], [2160, 2168, 2178, 2250], P),
            126 => Mode::new(742_500, [5120, 5284, 5372, 5500], [2160, 2168, 2178, 2250], P),
            127 => Mode::new(1_485_000, [5120, 6216, 6304, 6600], [2160, 2168, 2178, 2250], P),
            193 => Mode::new(1_485_000, [5120, 5284, 5372, 5500], [2160, 2168, 2178, 2250], P),
            194 | 202 => Mode::new(1_188_000, [7680, 10232, 10408, 11000], [4320, 4336, 4356, 4500], P),
            195 | 203 => Mode::new(1_188_000, [7680, 10032, 10208, 10800], [4320, 4336, 4356, 4400], P),
            196 | 204 => Mode::new(1_188_000, [7680, 8232, 8408, 9000], [4320, 4336, 4356, 4400], P),
            197 | 205 => Mode::new(2_376_000, [7680, 10232, 10408, 11000], [4320, 4336, 4356, 4500], P),
            198 | 206 => Mode::new(2_376_000, [7680, 10032, 10208, 10800], [4320, 4336, 4356, 4400], P),
            199 | 207 => Mode::new(2_376_000, [7680, 8232, 8408, 9000], [4320, 4336, 4356, 4400], P),
            200 | 208 => Mode::new(4_752_000, [7680, 9792, 9968, 10560], [4320, 4336, 4356, 4500], P),
            201 | 209 => Mode::new(4_752_000, [7680, 8032, 8208, 8800], [4320, 4336, 4356, 4500], P),
            _ => return None,
        })
    };
    let mut count = 0usize;
    for vic in 0..=255u8 {
        let got = cta_vic(vic);
        let exp = reference(vic);
        assert_eq!(got, exp, "cta_vic({vic}) mismatch");
        if let Some(m) = got {
            assert!(m.valid(), "cta_vic({vic}) must be valid");
            count += 1;
        }
    }
    assert_eq!(count, 95);

    for (idx, slot) in ESTABLISHED.iter().enumerate() {
        if let Some(m) = slot {
            assert!(m.valid(), "ESTABLISHED[{idx}] must be valid");
        }
    }
}

#[test]
fn mode_u64_vs_u128_oracle_parity_and_cvt_rb2_gtf_matching() {
    // Exhaustive oracle parity for u64 fast paths against u128 reference math.
    let cases = [
        Mode::default(),
        Mode::new(u32::MAX, [1, 1, 2, 1], [1, 1, 2, 1], 0),
        Mode::new(u32::MAX, [1, 1, 2, 1], [1, 1, 2, 1], FLAG_INTERLACED),
        Mode::new(u32::MAX, [1, 2, 3, u16::MAX], [1, 2, 3, u16::MAX], FLAG_INTERLACED),
        Mode::new(1, [1, 2, 3, u16::MAX], [1, 2, 3, u16::MAX], 0),
        Mode::new(148_500, [1920, 2008, 2052, 2200], [1080, 1084, 1089, 1000], 0),
        cta_vic(97).unwrap(),
        cta_vic(201).unwrap(),
        cta_vic(5).unwrap(),
    ];
    for m in cases {
        let frame = m.htotal as u128 * m.vtotal as u128;
        let ref_rmhz = if frame == 0 {
            0
        } else {
            let mut r = (m.clock_khz as u128 * 1_000_000) / frame;
            if m.flags & FLAG_INTERLACED != 0 {
                r = r.saturating_mul(2);
            }
            r.min(u32::MAX as u128) as u32
        };
        assert_eq!(m.refresh_mhz(), ref_rmhz);

        let ref_vblank = if m.clock_khz == 0 {
            0
        } else {
            let lines = m.vtotal.saturating_sub(m.vdisplay) as u128;
            let us = (lines * m.htotal as u128 * 1000) / m.clock_khz as u128;
            us.min(u32::MAX as u128) as u32
        };
        assert_eq!(m.vblank_us(), ref_vblank);
    }

    // from_measured u64 vs u128 boundary parity.
    for (ht, vt, rmhz) in [
        (0u16, 0u16, 0u32),
        (u16::MAX, u16::MAX, u32::MAX),
        (u16::MAX, u16::MAX, 60_000),
        (4400, 2250, 60_000),
        (2200, 1125, 120_000),
    ] {
        let got = Mode::from_measured([1, 2, 3, ht], [1, 2, 3, vt], 0, rmhz);
        let ref_clk = ((ht as u128 * vt as u128 * rmhz as u128) / 1_000_000).min(u32::MAX as u128) as u32;
        assert_eq!(got.clock_khz, ref_clk);
    }

    // CVT-RB1, CVT-RB2, and GTF standard + hostile boundary checks.
    for (w, h, hz) in [
        (640, 480, 60),
        (1280, 720, 60),
        (1920, 1080, 60),
        (1920, 1080, 144),
        (2560, 1440, 60),
        (2560, 1440, 144),
        (3840, 2160, 60),
        (3840, 2160, 120),
        (5120, 2880, 60),
    ] {
        let rb1 = cvt_rb(w, h, hz).expect("cvt_rb valid");
        let rb2 = cvt_rb2(w, h, hz, false).expect("cvt_rb2 valid");
        let rb2_vid = cvt_rb2(w, h, hz, true).expect("cvt_rb2 video valid");
        let g = gtf(w, h, hz).expect("gtf valid");
        for m in [rb1, rb2, rb2_vid, g] {
            assert!(m.valid());
            assert_eq!((m.hdisplay, m.vdisplay), (w & !7, h));
        }
        assert!(rb1.refresh_hz().abs_diff(hz as u32) <= 1);
        assert!(rb2.refresh_hz().abs_diff(hz as u32) <= 1);
        assert!(rb2_vid.clock_khz < rb2.clock_khz);
        assert!(rb2.clock_khz < rb1.clock_khz); // 80px vs 160px hblank
        assert!(g.refresh_hz().abs_diff(hz as u32) <= 1);
    }
    // 4K60 CVT-RBv2 exact pixel clock = 522_614 kHz (VESA CVT 1.2).
    assert_eq!(cvt_rb2(3840, 2160, 60, false).unwrap().clock_khz, 522_614);

    // Hostile timing inputs must never panic in debug or release.
    for (w, h, hz) in [
        (0, 0, 0),
        (63, 64, 60),
        (64, 63, 60),
        (64, 64, 0),
        (64, 64, 1),
        (u16::MAX, u16::MAX, u16::MAX),
        (u16::MAX, 1080, 60),
        (1920, u16::MAX, 60),
        (1920, 1080, 2173),
        (1920, 1080, 2174),
        (65_500, 65_500, 1),
        (65_400, 1080, 60),
    ] {
        if let Some(m) = cvt_rb(w, h, hz) { assert!(m.valid()); }
        if let Some(m) = cvt_rb2(w, h, hz, false) { assert!(m.valid()); }
        if let Some(m) = cvt_rb2(w, h, hz, true) { assert!(m.valid()); }
        if let Some(m) = gtf(w, h, hz) { assert!(m.valid()); }
    }

    // sort_modes & best_mode parity.
    let mut pref_1080 = cta_vic(16).unwrap();
    pref_1080.flags |= FLAG_PREFERRED;
    let m4k60 = cta_vic(97).unwrap();
    let m4k120 = cta_vic(118).unwrap();
    let m1080i = cta_vic(5).unwrap();
    let m720 = cta_vic(4).unwrap();
    let mut list = vec![m720, m1080i, m4k60, pref_1080, m4k120];
    sort_modes(&mut list);
    assert_eq!(list[0], pref_1080); // preferred first
    assert_eq!(list[1], m4k120); // highest area + refresh
    assert_eq!(list[2], m4k60);
    assert_eq!(list[3], m1080i);
    assert_eq!(list[4], m720);

    assert_eq!(best_mode(&[], 1920, 1080, 60), None);
    assert_eq!(best_mode(&[Mode::default()], 1920, 1080, 60), None);
    assert_eq!(best_mode(&list, 3840, 2160, 120), Some(m4k120));
    assert_eq!(best_mode(&list, 3840, 2160, 60), Some(m4k60));
    assert_eq!(best_mode(&list, 1920, 1080, 60), Some(pref_1080)); // progressive+preferred beats 1080i
}

#[test]
fn gamma_lut_identity_bit_exact_parity_against_u128_oracle() {
    let check_size = |size: usize| {
        let lut = GammaLut::identity(size);
        assert_eq!(lut.len(), size);
        assert_eq!(lut.red, lut.green);
        assert_eq!(lut.green, lut.blue);
        if size == 1 {
            assert_eq!(lut.red[0], u16::MAX);
        } else if size > 1 {
            let denom = (size - 1) as u128;
            for (i, &got) in lut.red.iter().enumerate() {
                let exp = (((i as u128) * (u16::MAX as u128)) + denom / 2) / denom;
                assert_eq!(got, exp as u16, "size={size} idx={i}");
            }
        }
    };
    for size in 0..=520 {
        check_size(size);
    }
    for size in [1023, 1024, 1025, 4095, 4096, 4097, 65535, 65536, 70_000] {
        check_size(size);
    }
}

#[test]
fn adversarial_edid_truncation_checksum_and_fuzz_zero_panic() {
    let rich = make_rich_tv_edid();
    assert!(edid::checksum_ok(&rich[..128]));
    assert!(verify_block_checksum(&rich[..128]));
    assert!(edid::checksum_ok(&rich[128..256]));
    assert!(verify_block_checksum(&rich[128..256]));

    // Single-bit flip at every byte offset 0..128 must fail checksum.
    for pos in 0..BLOCK {
        let mut flipped = rich[..BLOCK].to_vec();
        flipped[pos] ^= 0x01;
        assert!(!edid::checksum_ok(&flipped));
        assert!(!verify_block_checksum(&flipped));
    }

    // Every truncated length 0..256 must return cleanly with zero panics.
    for len in 0..=rich.len() {
        let slice = &rich[..len];
        let r1 = Edid::parse(slice);
        let r2 = parse_edid(slice);
        if len < BLOCK {
            assert_eq!(r1, Err(EdidError::TooShort));
            assert_eq!(r2, Err(EdidParseError::TooShort));
        } else if len % BLOCK != 0 {
            assert!(r1.is_ok());
            assert_eq!(r2, Err(EdidParseError::InvalidLength));
        }
    }

    // Bloom filter & seen_vics dedup stress: pack all 94 supported CTA VICs + duplicates across 4 CTA blocks.
    let all_vics: Vec<u8> = (1..=219u8).filter(|&v| cta_vic(v).is_some()).collect();
    assert_eq!(all_vics.len(), 95);
    let mut multi = vec![0u8; BLOCK * 5];
    multi[..8].copy_from_slice(&HEADER);
    multi[8] = 0x10;
    multi[9] = 0xac;
    multi[18] = 1;
    multi[19] = 4;
    multi[126] = 4;
    fixtures::fix(&mut multi[..BLOCK]);
    let mut offset = 0usize;
    for blk in 0..4usize {
        let x = &mut multi[(blk + 1) * BLOCK..(blk + 2) * BLOCK];
        x[0] = CTA_EXT_TAG;
        x[1] = 3;
        let chunk_end = (offset + 25).min(all_vics.len());
        let mut vdb = Vec::new();
        vdb.extend_from_slice(&all_vics[offset..chunk_end]);
        // Also inject duplicates from earlier blocks.
        if offset > 0 {
            vdb.push(all_vics[0]);
            vdb.push(all_vics[1]);
        }
        x[4] = (2 << 5) | (vdb.len() as u8);
        x[5..5 + vdb.len()].copy_from_slice(&vdb);
        x[2] = (5 + vdb.len()) as u8;
        fixtures::fix(x);
        offset = chunk_end;
    }
    let parsed_e = Edid::parse(&multi).unwrap();
    let parsed_i = parse_edid(&multi).unwrap();
    assert_eq!(parsed_i.cta_vics.len(), 95);
    // Distinct timing count among the 94 VICs (some VIC pairs like 97/107 share identical timing).
    let mut unique_ref: Vec<Mode> = Vec::new();
    for &v in &all_vics {
        let m = cta_vic(v).unwrap();
        if !unique_ref.iter().any(|o| o.same_timing(&m)) {
            unique_ref.push(m);
        }
    }
    assert_eq!(parsed_e.modes.len(), unique_ref.len());
    for m in &unique_ref {
        assert!(parsed_e.modes.iter().any(|o| o.same_timing(m)));
    }

    // DisplayID Type VII (0x22, 1 kHz units) + hostile DisplayID overflows.
    let mut did = vec![0u8; 256];
    did[..8].copy_from_slice(&HEADER);
    did[8] = 0x10;
    did[9] = 0xac;
    did[18] = 1;
    did[19] = 4;
    did[126] = 1;
    fixtures::fix(&mut did[..128]);
    {
        let d = &mut did[128..256];
        d[0] = DISPLAYID_EXT_TAG;
        d[1] = 0x20; // DisplayID 2.0
        d[2] = 43; // 3 + 40 bytes (two Type VII descriptors: one valid, one overflowing)
        d[5] = 0x22; // Type VII
        d[7] = 40;
        // Descriptor 0: 7680x4320@60 (clock = 2_376_000 kHz -> raw = 2_375_999)
        let clk: u32 = 2_376_000 - 1;
        let t0 = &mut d[8..28];
        t0[0] = clk as u8;
        t0[1] = (clk >> 8) as u8;
        t0[2] = (clk >> 16) as u8;
        t0[3] = 0x80;
        t0[4..6].copy_from_slice(&(7680u16 - 1).to_le_bytes());
        t0[6..8].copy_from_slice(&(1320u16 - 1).to_le_bytes());
        t0[8..10].copy_from_slice(&((552u16 - 1) | 0x8000).to_le_bytes());
        t0[10..12].copy_from_slice(&(176u16 - 1).to_le_bytes());
        t0[12..14].copy_from_slice(&(4320u16 - 1).to_le_bytes());
        t0[14..16].copy_from_slice(&(80u16 - 1).to_le_bytes());
        t0[16..18].copy_from_slice(&((16u16 - 1) | 0x8000).to_le_bytes());
        t0[18..20].copy_from_slice(&(20u16 - 1).to_le_bytes());
        // Descriptor 1: hostile max values (ha + hb overflows u16!)
        d[28..48].fill(0xFF);
        let sum = d[1..48].iter().fold(0u8, |a, &b| a.wrapping_add(b));
        d[48] = 0u8.wrapping_sub(sum);
        fixtures::fix(d);
    }
    let e_did = Edid::parse(&did).unwrap();
    assert_eq!(e_did.modes.len(), 1);
    assert_eq!((e_did.modes[0].hdisplay, e_did.modes[0].vdisplay, e_did.modes[0].clock_khz), (7680, 4320, 2_376_000));
    let i_did = parse_edid(&did).unwrap();
    assert_eq!(i_did.detailed_timings.len(), 1);

    // Deterministic 500-iteration adversarial fuzz across 128B/256B/384B valid-checksum EDIDs.
    let mut rng = Rng(0x5E50_5F00_CAFE_BABEu64);
    for iter in 0..500 {
        let blocks = 1 + (iter % 3);
        let mut buf = vec![0u8; blocks * BLOCK];
        for b in &mut buf {
            *b = rng.next_u8();
        }
        buf[..8].copy_from_slice(&HEADER);
        buf[126] = (blocks - 1) as u8;
        fixtures::fix(&mut buf[..BLOCK]);
        for ext in 1..blocks {
            let s = &mut buf[ext * BLOCK..(ext + 1) * BLOCK];
            s[0] = match iter % 3 {
                0 => CTA_EXT_TAG,
                1 => DISPLAYID_EXT_TAG,
                _ => s[0],
            };
            fixtures::fix(s);
        }
        let e = Edid::parse(&buf).expect("valid header+checksum base must parse");
        assert!(e.vendor_str().bytes().all(|b| b.is_ascii_graphic()));
        assert!(e.name.bytes().all(|b| (0x20..0x7f).contains(&b)));
        for m in &e.modes {
            assert!(m.valid());
            let _ = m.refresh_mhz();
            let _ = m.vblank_us();
            let _ = m.frame_us();
        }
        let info = parse_edid(&buf).expect("valid checksum EDID must parse");
        assert!(info.manufacturer_str().bytes().all(|b| b.is_ascii_graphic()));
        for dt in &info.detailed_timings {
            assert!(dt.is_valid());
            let _ = dt.refresh_mhz();
        }
    }
}

#[test]
fn dirty_damage_rect_coalescing_and_extreme_coords() {
    // Empty & cap = 0
    let mut r = vec![Rect::new(0, 0, 0, 10), Rect::new(5, 5, 10, 0)];
    coalesce_damage(&mut r, 8);
    assert!(r.is_empty());

    let mut r = vec![Rect::new(0, 0, 100, 100)];
    coalesce_damage(&mut r, 0);
    assert!(r.is_empty());

    // Overlapping & edge-aligned horizontal/vertical strips coalesce cleanly into one rect.
    let mut strips = vec![
        Rect::new(0, 0, 100, 50),
        Rect::new(0, 50, 100, 50),   // touches vertically with identical x/w
        Rect::new(100, 0, 50, 100),  // touches horizontally with merged (0,0,100,100)
        Rect::new(10, 10, 20, 20),   // fully contained
        Rect::new(0, 0, 0, 0),       // empty dropped
    ];
    coalesce_damage(&mut strips, 8);
    assert_eq!(strips, vec![Rect::new(0, 0, 150, 100)]);

    // Disjoint checkerboard capped to max_rects = 4 must preserve full coverage invariant.
    let orig: Vec<Rect> = (0..16)
        .map(|i| Rect::new((i % 4) * 100, (i / 4) * 100, 40, 40))
        .collect();
    let mut capped = orig.clone();
    coalesce_damage(&mut capped, 4);
    assert!(capped.len() <= 4);
    for o in &orig {
        assert!(
            capped.iter().any(|c| c.contains(o)),
            "coalesced output must cover every original damage rect {o:?}"
        );
    }

    // max_rects = 1 collapses to exact bounding box.
    let mut one = orig.clone();
    coalesce_damage(&mut one, 1);
    assert_eq!(one, vec![Rect::new(0, 0, 340, 340)]);

    // Extreme i32/u32 coordinates must never overflow/panic.
    let a = Rect::new(i32::MIN, i32::MIN, u32::MAX, u32::MAX);
    let b = Rect::new(i32::MAX, i32::MAX, u32::MAX, u32::MAX);
    let u = a.union(&b);
    assert_eq!((u.x, u.y, u.w, u.h), (i32::MIN, i32::MIN, u32::MAX, u32::MAX));
    assert!(a.intersection(&b).is_none());
    let mut ext = vec![a, b, Rect::new(0, 0, 10, 10)];
    coalesce_damage(&mut ext, 2);
    assert!(ext.len() <= 2);
}

#[test]
fn atomic_commit_diff_and_modeset_planner_high_cardinality_edges() {
    // 1. commit::diff & route-and-unroute no-op parity.
    let edid = Edid::parse(&make_rich_tv_edid()).unwrap();
    let mut conns = Vec::new();
    for i in 0..70u8 {
        let mut c = Connector::new(ConnectorKind::DisplayPort, i + 1, 0b1111);
        c.apply_edid(&edid);
        conns.push(c);
    }
    let mut planes = Vec::new();
    for c in 0..4 {
        planes.push(Plane {
            kind: PlaneKind::Primary,
            possible_crtcs: 1 << c,
            formats: Format::Xrgb8888.bit(),
            max_width: 7680,
            max_height: 4320,
            scaling: false,
        });
    }
    let dev = Device { connectors: conns, crtcs: 4, planes };
    let mut st = State::off(&dev);
    st.add_fb(Framebuffer { width: 3840, height: 2160, stride: 3840 * 4, format: Format::Xrgb8888 }).unwrap();
    st.add_fb(Framebuffer { width: 3840, height: 2160, stride: 3840 * 4, format: Format::Xrgb8888 }).unwrap();

    let light = commit::light(&dev, 0, 0, 0, 3840, 2160).unwrap();
    let lit = commit::check(&dev, &st, Commit { changes: &light, flags: ALLOW_MODESET }).unwrap();
    let d_lit = commit::diff(&st, &lit.state);
    assert_eq!(d_lit.crtcs, 1);
    assert_eq!(d_lit.modeset, 1);
    assert_eq!(d_lit.connectors, 1);
    assert_eq!(d_lit.planes, 1);
    assert!(!d_lit.overflow_connectors);

    // Route connector 0 to CRTC 1 and back to CRTC 0 in the same commit -> net routing unchanged -> modeset == 0!
    let noop_route = [
        Change::Route { connector: 0, crtc: Some(1) },
        Change::Route { connector: 0, crtc: Some(0) },
        Change::Flip { plane: 0, fb: 1 },
    ];
    let res = commit::check(&dev, &lit.state, Commit { changes: &noop_route, flags: 0 }).unwrap();
    assert_eq!(res.modeset, 0);
    assert_eq!(res.touched, 0b11);
    let d_flip = commit::diff(&lit.state, &res.state);
    assert_eq!(d_flip.modeset, 0);
    assert_eq!(d_flip.planes, 1);
    assert_eq!(d_flip.connectors, 0);

    // Connector index >= 64 sets overflow_connectors in commit::diff.
    let route68 = [Change::Route { connector: 68, crtc: Some(0) }];
    let lit68 = commit::check(&dev, &lit.state, Commit { changes: &route68, flags: ALLOW_MODESET }).unwrap();
    let d68 = commit::diff(&lit.state, &lit68.state);
    assert!(d68.overflow_connectors);
    assert_eq!(d68.modeset, 1);

    // 2. ModesetPlanner high-cardinality stress: 36 active planes on 1 CRTC (spills 32-entry stack buffer),
    //    high zpos >= 64 conflict detection, and > 64 connectors (exercises non-stack-link fallback).
    let m4k = cta_vic(97).unwrap();
    let mut pcaps = Vec::new();
    for id in 0..36u32 {
        pcaps.push(PlaneCaps {
            id,
            kind: if id == 0 { PlaneKind::Primary } else { PlaneKind::Overlay },
            possible_crtcs: 0b01,
            supported_formats: Format::Xrgb8888.bit(),
            max_width: 4096,
            max_height: 2160,
            supports_scaling: false,
            zpos_min: if id == 0 { 0 } else { 1 },
            zpos_max: 200,
        });
    }
    let caps = HardwareCaps {
        crtc_count: 1,
        max_total_pixel_clock_khz: 1_000_000,
        gamma_lut_size: 256,
        planes: pcaps,
    };
    let mut cbs = Vec::new();
    for id in 0..68u32 {
        cbs.push(ConnectorBinding {
            connector_id: id,
            crtc_id: None,
            connected: true,
            possible_crtcs: 0b01,
            max_pixel_clock_khz: 600_000,
            vrr: None,
            supported_modes: vec![m4k],
            any_mode: false,
        });
    }
    let mut planner = ModesetPlanner::new(caps, cbs.clone());
    let mut c67 = cbs[67].clone();
    c67.crtc_id = Some(0);
    let mut big = AtomicCommit::new()
        .with_allow_modeset(true)
        .add_crtc(CrtcState {
            id: 0,
            active: true,
            mode: Some(m4k),
            vrr_enabled: false,
            gamma_lut: Some(GammaLut::identity(256)),
            max_pixel_clock_khz: 600_000,
        })
        .add_connector(c67);
    for id in 0..36u32 {
        big = big.add_plane(AtomicPlaneState {
            id,
            kind: if id == 0 { PlaneKind::Primary } else { PlaneKind::Overlay },
            crtc_id: Some(0),
            fb_id: Some(id + 1),
            format: Format::Xrgb8888,
            fb_width: 3840,
            fb_height: 2160,
            src: Rect::new(0, 0, 100, 100),
            dst: Rect::new(0, 0, 100, 100),
            zpos: if id == 0 { 0 } else { 50 + id as u16 }, // mixes < 64 and >= 64 zpos
        });
    }
    let plan = planner.validate(&big).expect("36 planes + 68 connectors valid");
    let adiff = planner.diff_plan(&plan);
    assert_eq!(adiff.crtcs, 1);
    assert_eq!(adiff.modeset_crtcs, 1);
    assert_eq!(adiff.planes, (1u64 << 36) - 1);
    assert!(adiff.overflow_connectors);
    planner.commit(&big).expect("commit succeeds");

    // Trigger high-zpos (>= 64) collision on plane 34 and plane 35.
    let mut collide = big.clone();
    collide.planes[35].zpos = collide.planes[34].zpos; // both 84 >= 64
    assert_eq!(
        planner.validate(&collide),
        Err(ModesetError::PlaneZOrderConflict {
            crtc_id: 0,
            zpos: 84,
            plane_a: 34,
            plane_b: 35,
        })
    );

    // Duplicate connector ID >= 64 rejected with zero clone.
    let dup_c = AtomicCommit::new()
        .add_connector(cbs[66].clone())
        .add_connector(cbs[66].clone());
    assert_eq!(planner.validate(&dup_c), Err(ModesetError::DuplicateConnector(66)));
}

#[test]
fn bench_kms_hot_paths_release() {
    let scale: u64 = if cfg!(debug_assertions) { 1 } else { 100 };
    let run = |name: &str, base_iters: u64, mut f: Box<dyn FnMut()>| {
        let iters = (base_iters * scale).max(10);
        for _ in 0..(iters / 10).max(2) {
            f();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let dt = t0.elapsed();
        let ns = dt.as_nanos() as f64 / iters as f64;
        if !cfg!(debug_assertions) {
            eprintln!("[sex-kms bench] {name:42} {:9.2} ns/op  ({iters} iters)", ns);
        }
    };

    let raw = make_rich_tv_edid();
    let parsed = Edid::parse(&raw).unwrap();

    run("edid::checksum_ok (128B)", 20_000, Box::new({
        let blk = raw[..128].to_vec();
        move || { black_box(edid::checksum_ok(black_box(&blk))); }
    }));
    run("edid::Edid::parse (256B rich)", 1_000, Box::new({
        let r = raw.clone();
        move || { black_box(Edid::parse(black_box(&r)).unwrap()); }
    }));
    run("edid_parser::parse_edid (256B rich)", 1_000, Box::new({
        let r = raw.clone();
        move || { black_box(parse_edid(black_box(&r)).unwrap()); }
    }));
    run("mode::cta_vic (256 codes sweep)", 2_000, Box::new(|| {
        let mut sum = 0u64;
        for v in 0..=255u8 {
            if let Some(m) = cta_vic(black_box(v)) { sum += m.clock_khz as u64; }
        }
        black_box(sum);
    }));
    let modes: Vec<Mode> = (1..=219u8).filter_map(cta_vic).collect();
    run("mode::refresh_mhz+vblank_us (95 modes)", 2_000, Box::new({
        let ms = modes.clone();
        move || {
            let mut sum = 0u64;
            for m in &ms {
                let m = black_box(*m);
                sum += m.refresh_mhz() as u64 + m.vblank_us() as u64;
            }
            black_box(sum);
        }
    }));
    run("mode::cvt_rb (6 resolutions)", 2_000, Box::new(|| {
        let mut sum = 0u64;
        for (w, h, hz) in [
            (1920, 1080, 60), (2560, 1440, 144), (3840, 2160, 60),
            (3840, 2160, 120), (5120, 2880, 60), (1280, 720, 60),
        ] {
            if let Some(m) = cvt_rb(black_box(w), black_box(h), black_box(hz)) {
                sum += m.clock_khz as u64;
            }
        }
        black_box(sum);
    }));
    run("model::coalesce_damage (16 rects -> 4)", 1_000, Box::new(|| {
        let mut rects = vec![
            Rect::new(0, 0, 100, 40), Rect::new(50, 10, 80, 40),
            Rect::new(0, 40, 130, 30), Rect::new(300, 300, 64, 64),
            Rect::new(320, 320, 64, 64), Rect::new(800, 100, 40, 40),
            Rect::new(840, 100, 40, 40), Rect::new(1200, 500, 100, 100),
            Rect::new(1250, 550, 100, 100), Rect::new(2000, 200, 50, 50),
            Rect::new(2100, 200, 50, 50), Rect::new(0, 0, 0, 0),
        ];
        coalesce_damage(black_box(&mut rects), 4);
        black_box(rects.len());
    }));

    // commit::check & commit::diff
    let mut conns = Vec::new();
    for i in 0..16u8 {
        let mut c = Connector::new(
            if i == 0 { ConnectorKind::Edp } else { ConnectorKind::DisplayPort },
            i + 1,
            0b1111,
        );
        if i < 2 { c.apply_edid(&parsed); } else { c.status = Status::Disconnected; }
        conns.push(c);
    }
    let mut planes = Vec::new();
    for c in 0..4 {
        planes.push(Plane { kind: PlaneKind::Primary, possible_crtcs: 1 << c, formats: Format::Xrgb8888.bit() | Format::Argb8888.bit(), max_width: 7680, max_height: 4320, scaling: false });
        planes.push(Plane { kind: PlaneKind::Cursor, possible_crtcs: 1 << c, formats: Format::Argb8888.bit(), max_width: 256, max_height: 256, scaling: false });
        planes.push(Plane { kind: PlaneKind::Overlay, possible_crtcs: 1 << c, formats: Format::Nv12.bit() | Format::Xrgb8888.bit(), max_width: 7680, max_height: 4320, scaling: true });
    }
    let dev = Device { connectors: conns, crtcs: 4, planes };
    let mut st = State::off(&dev);
    st.add_fb(Framebuffer { width: 3840, height: 2160, stride: 3840 * 4, format: Format::Xrgb8888 }).unwrap();
    st.add_fb(Framebuffer { width: 3840, height: 2160, stride: 3840 * 4, format: Format::Xrgb8888 }).unwrap();
    st.add_fb(Framebuffer { width: 64, height: 64, stride: 256, format: Format::Argb8888 }).unwrap();
    let mut light_changes = commit::light(&dev, 0, 0, 0, 3840, 2160).unwrap();
    light_changes.extend(commit::light(&dev, 1, 1, 0, 3840, 2160).unwrap());
    let lit = commit::check(&dev, &st, Commit { changes: &light_changes, flags: ALLOW_MODESET }).unwrap().state;
    let flip_changes = [
        Change::Flip { plane: 0, fb: 1 },
        Change::Plane { plane: 1, crtc: Some(0), fb: Some(2), src: Rect::new(0, 0, 64, 64), dst: Rect::new(100, 100, 64, 64) },
    ];
    let flipped = commit::check(&dev, &lit, Commit { changes: &flip_changes, flags: 0 }).unwrap().state;

    run("commit::check (flip+cursor, 4C/16cn/12p)", 2_000, Box::new({
        let d = dev.clone();
        let l = lit.clone();
        move || {
            black_box(commit::check(black_box(&d), black_box(&l), Commit { changes: black_box(&flip_changes), flags: 0 }).unwrap());
        }
    }));
    run("commit::diff (4C/16cn/12p, zero-alloc)", 10_000, Box::new({
        let l = lit.clone();
        let f = flipped.clone();
        move || { black_box(commit::diff(black_box(&l), black_box(&f))); }
    }));

    // ModesetPlanner validate, commit_with_apply, GammaLut::identity
    let m4k = cta_vic(97).unwrap();
    let m1080 = cta_vic(16).unwrap();
    let mut pcaps = Vec::new();
    for c in 0..4u32 {
        let base = c * 3;
        pcaps.push(PlaneCaps { id: base, kind: PlaneKind::Primary, possible_crtcs: 1 << c, supported_formats: Format::Xrgb8888.bit() | Format::Xrgb2101010.bit(), max_width: 7680, max_height: 4320, supports_scaling: false, zpos_min: 0, zpos_max: 0 });
        pcaps.push(PlaneCaps { id: base + 1, kind: PlaneKind::Overlay, possible_crtcs: 1 << c, supported_formats: Format::Argb8888.bit() | Format::Nv12.bit(), max_width: 7680, max_height: 4320, supports_scaling: true, zpos_min: 1, zpos_max: 3 });
        pcaps.push(PlaneCaps { id: base + 2, kind: PlaneKind::Cursor, possible_crtcs: 1 << c, supported_formats: Format::Argb8888.bit(), max_width: 256, max_height: 256, supports_scaling: false, zpos_min: 4, zpos_max: 7 });
    }
    let caps = HardwareCaps { crtc_count: 4, max_total_pixel_clock_khz: 2_400_000, gamma_lut_size: 256, planes: pcaps };
    let mut cbindings = Vec::new();
    for i in 0..8u32 {
        cbindings.push(ConnectorBinding {
            connector_id: i,
            crtc_id: None,
            connected: i < 2,
            possible_crtcs: 0b1111,
            max_pixel_clock_khz: 600_000,
            vrr: Some(VrrCapabilities { min_hz: 48, max_hz: 144, source: VrrSource::FreeSync, cinema_vrr: false, m_delta: false }),
            supported_modes: vec![m4k, m1080],
            any_mode: false,
        });
    }
    let mut planner = ModesetPlanner::new(caps, cbindings.clone());
    let mut init_c0 = cbindings[0].clone();
    init_c0.crtc_id = Some(0);
    let mut init_c1 = cbindings[1].clone();
    init_c1.crtc_id = Some(1);
    let init_commit = AtomicCommit::new()
        .with_allow_modeset(true)
        .add_crtc(CrtcState { id: 0, active: true, mode: Some(m4k), vrr_enabled: true, gamma_lut: Some(GammaLut::identity(256)), max_pixel_clock_khz: 600_000 })
        .add_crtc(CrtcState { id: 1, active: true, mode: Some(m1080), vrr_enabled: false, gamma_lut: Some(GammaLut::identity(256)), max_pixel_clock_khz: 600_000 })
        .add_connector(init_c0)
        .add_connector(init_c1)
        .add_plane(AtomicPlaneState { id: 0, kind: PlaneKind::Primary, crtc_id: Some(0), fb_id: Some(1), format: Format::Xrgb2101010, fb_width: 3840, fb_height: 2160, src: Rect::new(0, 0, 3840, 2160), dst: Rect::new(0, 0, 3840, 2160), zpos: 0 })
        .add_plane(AtomicPlaneState { id: 1, kind: PlaneKind::Overlay, crtc_id: Some(0), fb_id: Some(2), format: Format::Nv12, fb_width: 1920, fb_height: 1080, src: Rect::new(0, 0, 1920, 1080), dst: Rect::new(100, 100, 2560, 1440), zpos: 2 })
        .add_plane(AtomicPlaneState { id: 2, kind: PlaneKind::Cursor, crtc_id: Some(0), fb_id: Some(3), format: Format::Argb8888, fb_width: 64, fb_height: 64, src: Rect::new(0, 0, 64, 64), dst: Rect::new(3820, 2140, 64, 64), zpos: 5 })
        .add_plane(AtomicPlaneState { id: 3, kind: PlaneKind::Primary, crtc_id: Some(1), fb_id: Some(4), format: Format::Xrgb8888, fb_width: 1920, fb_height: 1080, src: Rect::new(0, 0, 1920, 1080), dst: Rect::new(0, 0, 1920, 1080), zpos: 0 });
    planner.commit(&init_commit).unwrap();

    let flip_atomic = AtomicCommit::new()
        .with_allow_modeset(false)
        .add_plane(AtomicPlaneState { id: 0, kind: PlaneKind::Primary, crtc_id: Some(0), fb_id: Some(99), format: Format::Xrgb2101010, fb_width: 3840, fb_height: 2160, src: Rect::new(0, 0, 3840, 2160), dst: Rect::new(0, 0, 3840, 2160), zpos: 0 });

    run("ModesetPlanner::validate (page flip)", 1_000, Box::new({
        let pl = planner.clone();
        let fc = flip_atomic.clone();
        move || { black_box(pl.validate(black_box(&fc)).unwrap()); }
    }));
    run("ModesetPlanner::commit_with_apply (ok)", 500, Box::new({
        let mut pl = planner.clone();
        let fc = flip_atomic.clone();
        move || { black_box(pl.commit_with_apply(black_box(&fc), |_| Ok(())).unwrap()); }
    }));
    run("ModesetPlanner::commit_with_apply (fail)", 500, Box::new({
        let mut pl = planner.clone();
        let fc = flip_atomic.clone();
        move || { let _ = black_box(pl.commit_with_apply(black_box(&fc), |_| Err(ModesetError::HardwareApplyFailed))); }
    }));
    run("GammaLut::identity(256)", 2_000, Box::new(|| {
        black_box(GammaLut::identity(black_box(256)));
    }));
    run("GammaLut::identity(4096)", 200, Box::new(|| {
        black_box(GammaLut::identity(black_box(4096)));
    }));
}
