// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
use sex_kms::commit::{self, Change, Commit, CommitError, FrameCounter, ALLOW_MODESET};
use sex_kms::edid::{self, Edid, EdidError};
use sex_kms::layout::{Desktop, Output};
use sex_kms::mode::{cta_vic, cvt_rb, Mode, FLAG_PREFERRED};
use sex_kms::model::*;
use sex_kms::wire;

#[path = "fixtures/edid.rs"]
mod fixtures;
use fixtures::{panel_edid, tv_edid};

#[test]
fn panel_edid_parses() {
    let e = Edid::parse(&panel_edid()).unwrap();
    assert_eq!(e.vendor_str(), "AUO");
    assert_eq!(e.product, 0x409d);
    assert_eq!(e.year, 2020);
    assert_eq!(e.bpc, Some(8));
    assert_eq!((e.width_mm, e.height_mm), (382, 215));
    assert_eq!(e.name, "AUO B173HAN");
    assert_eq!(e.range.unwrap().max_hz, 165);
    let p = e.preferred().unwrap();
    assert_eq!((p.hdisplay, p.vdisplay, p.refresh_hz()), (1920, 1080, 165));
    assert!(p.flags & FLAG_PREFERRED != 0);
    assert!(e.modes.iter().any(|m| m.hdisplay == 640 && m.refresh_hz() == 60));
    // Standard 1920x1080@60 CVT-RB equals the second DTD, so it is not listed twice.
    assert_eq!(e.modes.iter().filter(|m| m.hdisplay == 1920 && m.refresh_hz() == 60).count(), 1);
    assert_eq!(e.modes.len(), 3);
}

#[test]
fn tv_edid_has_cta_modes_and_hdmi() {
    let e = Edid::parse(&tv_edid()).unwrap();
    assert!(e.hdmi && e.audio);
    assert_eq!(e.vendor_str(), "DEL");
    assert!(e.modes.iter().any(|m| m.hdisplay == 3840 && m.refresh_hz() == 60));
    assert!(e.modes.iter().any(|m| m.hdisplay == 1280 && m.refresh_hz() == 50));
    assert_eq!(e.modes.iter().filter(|m| m.hdisplay == 1920 && m.vdisplay == 1080 && m.refresh_hz() == 60).count(), 1);
    assert_eq!(edid::total_len(&tv_edid()), 256);
}

#[test]
fn hdmi_forum_capabilities_are_sink_receipts() {
    let mut bytes = tv_edid();
    // HDMI Forum VSDB: 600 MHz TMDS, SCDC + low-rate scrambling, FRL code 6,
    // ALLM, and 40..144 Hz VRR. No source support follows from these bytes.
    {
        let cta = &mut bytes[128..256];
        cta[4..15].copy_from_slice(&[0x6a, 0xd8, 0x5d, 0xc4, 1, 120, 0x88, 0x61, 0x02, 40, 144]);
        cta[2] = 15;
        cta[15..127].fill(0);
        fixtures::fix(cta);
    }
    let edid = Edid::parse(&bytes).unwrap();
    let caps = edid.hdmi_forum.unwrap();
    assert_eq!(edid.max_tmds_clock_khz, Some(600_000));
    assert!(caps.scdc && caps.scrambling && caps.scramble_low_rates);
    assert_eq!(caps.max_frl_rate_code, 6);
    assert_eq!(caps.y420_max_bpc, 10);
    assert!(caps.allm && caps.vrr_supported);
    assert_eq!((caps.vrr_min_hz, caps.vrr_max_hz), (Some(40), Some(144)));

    // Truncated gaming fields cannot become an affirmative capability.
    {
        let cta = &mut bytes[128..256];
        cta[4] = 0x67;
        cta[2] = 12;
        cta[11..127].fill(0);
        fixtures::fix(cta);
    }
    let short = Edid::parse(&bytes).unwrap().hdmi_forum.unwrap();
    assert!(!short.allm && !short.vrr_supported);

    // Linux DRM requires at least seven payload bytes for either Forum form.
    let cta = &mut bytes[128..256];
    cta[4] = 0xe1;
    cta[5] = 0x79;
    cta[2] = 6;
    cta[6..127].fill(0);
    fixtures::fix(cta);
    let malformed = Edid::parse(&bytes).unwrap();
    assert!(malformed.hdmi_forum.is_none());
    assert!(!malformed.hdmi);
}

#[test]
fn hdmi_deep_color_and_hdr_are_sink_receipts_only() {
    let mut bytes = tv_edid();
    {
        let cta = &mut bytes[128..256];
        // HDMI VSDB: RGB 10/12 bpc and YCbCr 4:4:4 deep colour.
        cta[4..12].copy_from_slice(&[0x67, 0x03, 0x0c, 0x00, 0, 0, 0x38, 120]);
        // CTA HDR Static Metadata: SDR + PQ + HLG, type 1, luminance bytes.
        cta[12..19].copy_from_slice(&[0xe6, 0x06, 0x0d, 0x01, 100, 50, 1]);
        cta[2] = 19;
        cta[19..127].fill(0);
        fixtures::fix(cta);
    }
    let edid = Edid::parse(&bytes).unwrap();
    assert_eq!((edid.hdmi_rgb_max_bpc, edid.hdmi_y444_max_bpc), (12, 12));
    let hdr = edid.hdr_static_metadata.unwrap();
    assert!(hdr.pq() && hdr.hlg() && hdr.type1());
    assert_eq!(hdr.desired_content_max_luminance, Some(100));
    assert_eq!(hdr.desired_content_max_frame_average_luminance, Some(50));
    assert_eq!(hdr.desired_content_min_luminance, Some(1));

    // A truncated HDR block cannot become an affirmative capability.
    let cta = &mut bytes[128..256];
    cta[12] = 0xe2;
    cta[2] = 15;
    cta[15..127].fill(0);
    fixtures::fix(cta);
    assert!(Edid::parse(&bytes).unwrap().hdr_static_metadata.is_none());
}

#[test]
fn edid_errors_and_bad_extension() {
    assert_eq!(Edid::parse(&[0u8; 10]), Err(EdidError::TooShort));
    let mut b = panel_edid(); b[0] = 1;
    assert_eq!(Edid::parse(&b), Err(EdidError::BadHeader));
    let mut b = panel_edid(); b[100] ^= 1;
    assert_eq!(Edid::parse(&b), Err(EdidError::BadChecksum));
    let mut t = tv_edid(); t[140] ^= 0x55;
    let e = Edid::parse(&t).unwrap();
    assert_eq!(e.bad_extensions, 1);
    assert!(!e.hdmi);
}

#[test]
fn mode_math() {
    let m = cvt_rb(1920, 1080, 60).unwrap();
    assert_eq!((m.clock_khz, m.htotal, m.vtotal), (138_500, 2080, 1111));
    assert_eq!(m.refresh_hz(), 60);
    let m4 = cvt_rb(2560, 1600, 60).unwrap();
    assert_eq!((m4.clock_khz, m4.vtotal), (268_500, 1646));
    let v = cta_vic(16).unwrap();
    assert_eq!(v.refresh_mhz(), 60_000);
    assert_eq!(v.frame_us(), 16_666);
    assert!(v.vblank_us() > 600 && v.vblank_us() < 700);
    let meas = Mode::from_measured([1920, 2008, 2052, 2200], [1080, 1084, 1089, 1125], 0, 60_000);
    assert_eq!(meas.clock_khz, 148_500);
    assert!(!Mode::new(1, [10, 5, 6, 7], [1, 2, 3, 4], 0).valid());
}

fn laptop() -> (Device, State) {
    let mut edp = Connector::new(ConnectorKind::Edp, 1, 0b1111);
    edp.apply_edid(&Edid::parse(&panel_edid()).unwrap());
    let mut hdmi = Connector::new(ConnectorKind::Hdmi, 1, 0b1110);
    hdmi.status = Status::Disconnected;
    let mut planes = Vec::new();
    for c in 0..4 {
        planes.push(Plane { kind: PlaneKind::Primary, possible_crtcs: 1 << c, formats: Format::Xrgb8888.bit() | Format::Argb8888.bit(), max_width: 5120, max_height: 4096, scaling: false });
        planes.push(Plane { kind: PlaneKind::Cursor, possible_crtcs: 1 << c, formats: Format::Argb8888.bit(), max_width: 256, max_height: 256, scaling: false });
        planes.push(Plane { kind: PlaneKind::Overlay, possible_crtcs: 1 << c, formats: Format::Nv12.bit() | Format::Xrgb8888.bit(), max_width: 5120, max_height: 4096, scaling: true });
    }
    let dev = Device { connectors: vec![edp, hdmi], crtcs: 4, planes };
    let mut st = State::off(&dev);
    st.add_fb(Framebuffer { width: 1920, height: 1080, stride: 7680, format: Format::Xrgb8888 }).unwrap();
    st.add_fb(Framebuffer { width: 1920, height: 1080, stride: 7680, format: Format::Xrgb8888 }).unwrap();
    st.add_fb(Framebuffer { width: 64, height: 64, stride: 256, format: Format::Argb8888 }).unwrap();
    (dev, st)
}

#[test]
fn light_panel_then_flip_without_modeset() {
    let (dev, st) = laptop();
    let changes = commit::light(&dev, 0, 0, 0, 1920, 1080).unwrap();
    assert_eq!(commit::check(&dev, &st, Commit { changes: &changes, flags: 0 }), Err(CommitError::ModesetNotAllowed));
    let lit = commit::check(&dev, &st, Commit { changes: &changes, flags: ALLOW_MODESET }).unwrap();
    assert_eq!(lit.modeset, 1);
    let st = lit.state;
    assert!(!st.clone().remove_fb(0));
    let flip = [Change::Flip { plane: 0, fb: 1 }, Change::Plane { plane: 1, crtc: Some(0), fb: Some(2), src: Rect::new(0, 0, 64, 64), dst: Rect::new(100, 100, 64, 64) }];
    let f = commit::check(&dev, &st, Commit { changes: &flip, flags: 0 }).unwrap();
    assert_eq!((f.modeset, f.touched), (0, 1));
    // Cursor partly off the edge is fine; fully off is not.
    let mv = [Change::Move { plane: 1, x: 1900, y: 1070 }];
    assert!(commit::check(&dev, &f.state, Commit { changes: &mv, flags: 0 }).is_ok());
    let mv = [Change::Move { plane: 1, x: 5000, y: 10 }];
    assert_eq!(commit::check(&dev, &f.state, Commit { changes: &mv, flags: 0 }), Err(CommitError::Offscreen(1)));
}

#[test]
fn commit_refusals() {
    let (dev, st) = laptop();
    let base = commit::light(&dev, 0, 0, 0, 1920, 1080).unwrap();
    let go = |extra: &[Change]| {
        let mut c = base.clone(); c.extend_from_slice(extra);
        commit::check(&dev, &st, Commit { changes: &c, flags: ALLOW_MODESET })
    };
    assert_eq!(go(&[Change::Route { connector: 1, crtc: Some(0) }]), Err(CommitError::CrtcNotPossible { connector: 1, crtc: 0 }));
    assert_eq!(go(&[Change::Route { connector: 1, crtc: Some(1) }]), Err(CommitError::ConnectorDisconnected(1)));
    let odd = Mode::new(100_000, [1000, 1010, 1020, 1100], [700, 701, 702, 710], 0);
    assert_eq!(go(&[Change::Mode { crtc: 0, mode: Some(odd) }]), Err(CommitError::ModeRejected { connector: 0, crtc: 0 }));
    assert_eq!(go(&[Change::Plane { plane: 0, crtc: Some(0), fb: None, src: Rect::default(), dst: Rect::default() }]), Err(CommitError::NoPrimary(0)));
    assert_eq!(go(&[Change::Plane { plane: 1, crtc: Some(0), fb: Some(0), src: Rect::new(0, 0, 64, 64), dst: Rect::new(0, 0, 64, 64) }]), Err(CommitError::FormatUnsupported(1)));
    assert_eq!(go(&[Change::Plane { plane: 1, crtc: Some(0), fb: Some(2), src: Rect::new(0, 0, 65, 64), dst: Rect::new(0, 0, 65, 64) }]), Err(CommitError::BadSource(1)));
    assert_eq!(go(&[Change::Plane { plane: 1, crtc: Some(0), fb: Some(2), src: Rect::new(0, 0, 32, 32), dst: Rect::new(0, 0, 64, 64) }]), Err(CommitError::BadSize(1)));
    assert_eq!(go(&[Change::Plane { plane: 2, crtc: Some(0), fb: Some(0), src: Rect::new(0, 0, 1920, 1080), dst: Rect::new(0, 0, 960, 540) }]).map(|c| c.modeset), Ok(1));
    assert_eq!(go(&[Change::Plane { plane: 3, crtc: Some(1), fb: Some(1), src: Rect::new(0, 0, 10, 10), dst: Rect::new(0, 0, 10, 10) }]), Err(CommitError::PlaneOnInactiveCrtc(3)));
    assert_eq!(go(&[Change::Active { crtc: 2, on: true }]), Err(CommitError::CrtcIncomplete(2)));
    assert_eq!(go(&[Change::Flip { plane: 4, fb: 0 }]), Err(CommitError::PlaneDisabled(4)));
    assert_eq!(go(&[Change::Active { crtc: 9, on: true }]), Err(CommitError::NoSuchCrtc(9)));
    assert_eq!(go(&[Change::Plane { plane: 0, crtc: Some(0), fb: Some(7), src: Rect::new(0, 0, 1, 1), dst: Rect::new(0, 0, 1, 1) }]), Err(CommitError::NoSuchFramebuffer(7)));
}

#[test]
fn virtual_connector_takes_any_mode() {
    let mut c = Connector::new(ConnectorKind::Virtual, 1, 1);
    c.status = Status::Connected;
    assert!(c.accepts(&cvt_rb(1366, 768, 60).unwrap()));
    assert!(!c.accepts(&Mode::default()));
}

#[test]
fn frame_counter_wraps() {
    let mut f = FrameCounter::new(32);
    assert_eq!(f.update(u32::MAX - 1), 0);
    assert_eq!(f.update(1), 3);
    let mut g = FrameCounter::new(24);
    g.update(0xff_fffe); assert_eq!(g.update(0x00_0002), 4);
}

#[test]
fn desktop_layout() {
    let o = |connector, width, height, scale, internal| Output { connector, width, height, scale, x: 0, y: 0, internal };
    let d = Desktop::arrange(vec![o(1, 3840, 2160, 2, false), o(0, 1920, 1080, 1, true)]);
    assert_eq!(d.outputs[0].connector, 0);
    assert_eq!(d.outputs[1].x, 1920);
    assert_eq!(d.bounds(), Rect::new(0, 0, 3840, 1080));
    assert_eq!(d.output_at(2000, 10), Some(1));
    assert_eq!(d.output_at(10, 2000), None);
    let w = Rect::new(960, 540, 800, 600);
    let moved = d.move_to(&w, 1).unwrap();
    assert_eq!(moved, Rect::new(1920 + 960, 480, 800, 600));
    assert_eq!(d.output_of(&moved), Some(1));
}

#[test]
fn wire_round_trip() {
    let m = cta_vic(97).unwrap();
    assert_eq!(wire::unpack_mode(wire::pack_mode(&m)), m);
    let changes = [
        Change::Route { connector: 3, crtc: Some(1) }, Change::Route { connector: 0, crtc: None },
        Change::Active { crtc: 2, on: true }, Change::Mode { crtc: 1, mode: Some(m) }, Change::Mode { crtc: 0, mode: None },
        Change::Plane { plane: 5, crtc: Some(1), fb: Some(300), src: Rect::new(0, 0, 3840, 2160), dst: Rect::new(-20, -5, 64, 64) },
        Change::Plane { plane: 1, crtc: None, fb: None, src: Rect::default(), dst: Rect::default() },
        Change::Flip { plane: 2, fb: 9 }, Change::Move { plane: 1, x: -63, y: 2000 },
    ];
    for c in changes { assert_eq!(wire::unpack_change(wire::pack_change(&c)), Some(c)); }
}

#[test]
fn hostile_edid_dtd_truncation_sanitization_and_displayid() {
    use sex_kms::edid_parser::{
        parse_dtd, parse_edid, EdidParseError, VrrSource, CTA_EXT_TAG, DISPLAYID_EXT_TAG,
        EDID_MAGIC,
    };

    // 1. Hostile DTDs: hblank < hfront + hsync, vblank < vfront + vsync, zero active/sync.
    let mut bad_hblank = [0u8; 18];
    bad_hblank[0..2].copy_from_slice(&14850u16.to_le_bytes()); // 148.5 MHz
    bad_hblank[2] = 0x80; bad_hblank[4] = 0x70; // h_active = 1920, h_blank = 100
    bad_hblank[3] = 100;
    bad_hblank[5] = 0x38; bad_hblank[7] = 0x40; // v_active = 1080, v_blank = 45
    bad_hblank[6] = 45;
    bad_hblank[8] = 88; bad_hblank[9] = 44; // hso + hsw = 132 > h_blank (100)!
    bad_hblank[10] = (4 << 4) | 5;
    assert!(edid::detailed(&bad_hblank).is_none());
    assert!(parse_dtd(&bad_hblank).is_none());

    let mut bad_vblank = bad_hblank;
    bad_vblank[3] = 200; // fix hblank >= 132
    bad_vblank[6] = 8; // v_blank = 8 < vso(4) + vsw(5) = 9
    assert!(edid::detailed(&bad_vblank).is_none());
    assert!(parse_dtd(&bad_vblank).is_none());

    let mut zero_active = bad_hblank;
    zero_active[2] = 0; zero_active[4] = 0x01; // h_active = 0, h_blank = 256
    zero_active[3] = 0;
    assert!(edid::detailed(&zero_active).is_none());
    assert!(parse_dtd(&zero_active).is_none());

    // 2. Hostile monitor name (ANSI ESC + CR/LF + DEL + high bytes) & invalid PNP vendor bits.
    let mut base = panel_edid();
    base[8] = 0x00; base[9] = 0x00; // PNP bits = 0,0,0 -> "???"
    base[90..108].copy_from_slice(&[
        0, 0, 0, 0xfc, 0,
        0x1b, b'[', b'3', b'1', b'm', b'O', b'K', 0x7f, 0x80, 0x0d, b'X', 0x0a, 0x20,
    ]);
    fixtures::fix(&mut base);
    let e = Edid::parse(&base).unwrap();
    assert_eq!(e.vendor_str(), "???");
    assert_eq!(e.name, "[31mOKX");
    assert!(e.name.bytes().all(|b| (0x20..0x7f).contains(&b)));
    let info = parse_edid(&base).unwrap();
    assert_eq!(info.manufacturer_str(), "???");
    assert_eq!(info.monitor_name.as_deref(), Some("[31mOKX"));

    // Hand-constructed Edid with control chars in vendor must not leak through vendor_str().
    let mut poisoned = Edid::default();
    poisoned.vendor = [0x1b, b'A', 0x0a];
    assert_eq!(poisoned.vendor_str(), "???");

    // 3. Truncated extension blocks: Edid::parse accounts for missing blocks in bad_extensions;
    //    edid_parser::parse_edid returns TruncatedExtensions.
    let mut trunc = panel_edid();
    trunc[126] = 2; // claims 2 extensions, only base block present
    fixtures::fix(&mut trunc);
    let parsed_trunc = Edid::parse(&trunc).unwrap();
    assert_eq!(parsed_trunc.extensions, 2);
    assert_eq!(parsed_trunc.bad_extensions, 2);
    assert_eq!(
        parse_edid(&trunc),
        Err(EdidParseError::TruncatedExtensions { expected_blocks: 3, actual_blocks: 1 })
    );

    // 4. Hostile CTA-861: dtd_offset > 127, truncated data block extending past dtd_offset,
    //    1-byte audio/colorimetry blocks, and corrupt DTD followed by valid DTD.
    let mut hostile = tv_edid();
    {
        let cta = &mut hostile[128..256];
        cta.fill(0);
        cta[0] = CTA_EXT_TAG;
        cta[1] = 3;
        cta[2] = 250; // invalid dtd_offset > 127
        cta[4..11].copy_from_slice(&[0xe6, 0x06, 0x0d, 0x01, 100, 50, 1]);
        fixtures::fix(cta);
    }
    let h1 = Edid::parse(&hostile).unwrap();
    assert!(h1.hdr_static_metadata.is_none());
    let h1p = parse_edid(&hostile).unwrap();
    assert!(h1p.hdr_metadata.is_none());

    // Data block claims len=10 when dtd_offset only leaves 4 payload bytes -> must break, not parse truncated HDR!
    {
        let cta = &mut hostile[128..256];
        cta.fill(0);
        cta[0] = CTA_EXT_TAG;
        cta[1] = 3;
        cta[2] = 9; // bytes 4..9 => header at 4, only 4 payload bytes available
        cta[4] = (7 << 5) | 10; // claims 10 bytes (> 4 available!)
        cta[5] = 0x06; cta[6] = 0x0d; cta[7] = 0x01; cta[8] = 138;
        // Corrupt DTD at offset 9, followed by valid 720p50 DTD at offset 27.
        cta[9..27].copy_from_slice(&bad_hblank);
        let m720 = cta_vic(19).unwrap();
        cta[27..45].copy_from_slice(&fixtures::dtd(&m720, 0, 0));
        fixtures::fix(cta);
    }
    let h2 = Edid::parse(&hostile).unwrap();
    assert!(h2.hdr_static_metadata.is_none());
    assert!(h2.modes.iter().any(|m| m.hdisplay == 1280 && m.vdisplay == 720 && m.refresh_hz() == 50));
    let h2p = parse_edid(&hostile).unwrap();
    assert!(h2p.hdr_metadata.is_none());
    assert!(h2p.detailed_timings.iter().any(|t| t.h_active == 1280 && t.v_active == 720));

    // 1-byte Audio DB & 1-byte Colorimetry DB must not grant affirmative audio/BT.2020.
    {
        let cta = &mut hostile[128..256];
        cta.fill(0);
        cta[0] = CTA_EXT_TAG;
        cta[1] = 3;
        cta[3] = 0; // no basic audio flag
        cta[4] = (1 << 5) | 1; cta[5] = 0x09; // 1-byte truncated SAD
        cta[6] = (7 << 5) | 2; cta[7] = 0x05; cta[8] = 0xc0; // 1-byte truncated Colorimetry
        cta[2] = 9;
        fixtures::fix(cta);
    }
    assert!(!Edid::parse(&hostile).unwrap().audio);
    let h3p = parse_edid(&hostile).unwrap();
    assert!(!h3p.basic_audio);
    assert!(!h3p.bt2020_supported);

    // 5. Parity between edid.rs and edid_parser.rs on identical HDMI 2.1 HF-VSDB & HF-SCDB bytes.
    let mut hdmi21 = tv_edid();
    {
        let cta = &mut hdmi21[128..256];
        cta.fill(0);
        cta[0] = CTA_EXT_TAG;
        cta[1] = 3;
        // HF-VSDB (10-byte payload): VRRmin=40, VRRmax=144, CinemaVRR(0x10)|ALLM(0x02)=0x12
        cta[4..15].copy_from_slice(&[0x6a, 0xd8, 0x5d, 0xc4, 1, 120, 0x88, 0x61, 0x12, 40, 144]);
        cta[2] = 15;
        fixtures::fix(cta);
    }
    let e_vrr = Edid::parse(&hdmi21).unwrap().hdmi_forum.unwrap();
    let p_vrr = parse_edid(&hdmi21).unwrap().vrr.unwrap();
    assert_eq!(e_vrr.vrr_min_hz, Some(40));
    assert_eq!(e_vrr.vrr_max_hz, Some(144));
    assert!(e_vrr.allm && e_vrr.vrr_supported);
    assert_eq!(p_vrr.source, VrrSource::HdmiVrr);
    assert_eq!((p_vrr.min_hz, p_vrr.max_hz), (40, 144));
    assert!(p_vrr.cinema_vrr && !p_vrr.m_delta);

    // 6. DisplayID (0x70) Type I (> 655.35 MHz 5K60!) and bad inner checksum rejection.
    let mut did_edid = vec![0u8; 256];
    did_edid[..8].copy_from_slice(&EDID_MAGIC);
    did_edid[8] = 0x10; did_edid[9] = 0xac; did_edid[18] = 1; did_edid[19] = 4; did_edid[126] = 1;
    fixtures::fix(&mut did_edid[..128]);
    {
        let d = &mut did_edid[128..256];
        d[0] = DISPLAYID_EXT_TAG;
        d[1] = 0x12; // DisplayID 1.2
        d[2] = 23; // section_len: 3-byte block header + 20-byte Type I descriptor
        d[3] = 0x03; // desktop monitor
        d[4] = 0x00;
        d[5] = 0x03; // Type I Detailed Timing Data Block
        d[6] = 0x00;
        d[7] = 20;
        // 5120x2880 @ 60 Hz CVT-RB: clock = 969_250 kHz => raw = 96_924 (0x017A9C)
        let clk: u32 = 96_925 - 1;
        let t = &mut d[8..28];
        t[0] = clk as u8; t[1] = (clk >> 8) as u8; t[2] = (clk >> 16) as u8;
        t[3] = 0x80; // preferred
        t[4..6].copy_from_slice(&(5120u16 - 1).to_le_bytes());
        t[6..8].copy_from_slice(&(160u16 - 1).to_le_bytes());
        t[8..10].copy_from_slice(&((48u16 - 1) | 0x8000).to_le_bytes()); // +hsync
        t[10..12].copy_from_slice(&(32u16 - 1).to_le_bytes());
        t[12..14].copy_from_slice(&(2880u16 - 1).to_le_bytes());
        t[14..16].copy_from_slice(&(178u16 - 1).to_le_bytes());
        t[16..18].copy_from_slice(&(3u16 - 1).to_le_bytes()); // -vsync
        t[18..20].copy_from_slice(&(5u16 - 1).to_le_bytes());
        // DisplayID inner checksum at byte 5 + 23 = 28 covers bytes 1..=28.
        let inner_sum = d[1..28].iter().fold(0u8, |a, &b| a.wrapping_add(b));
        d[28] = 0u8.wrapping_sub(inner_sum);
        fixtures::fix(d);
    }
    let e_did = Edid::parse(&did_edid).unwrap();
    let m5k = e_did.preferred().expect("5K DisplayID timing parsed");
    assert_eq!((m5k.hdisplay, m5k.vdisplay, m5k.clock_khz), (5120, 2880, 969_250));
    assert_eq!(m5k.refresh_hz(), 60);
    let p_did = parse_edid(&did_edid).unwrap();
    assert_eq!(p_did.detailed_timings.len(), 1);
    assert_eq!(p_did.detailed_timings[0].pixel_clock_khz, 969_250);

    // Corrupt DisplayID inner checksum (while keeping outer EDID block checksum valid) -> ignored.
    did_edid[128 + 28] ^= 0x01;
    fixtures::fix(&mut did_edid[128..256]);
    assert!(Edid::parse(&did_edid).unwrap().modes.is_empty());
    assert!(parse_edid(&did_edid).unwrap().detailed_timings.is_empty());
}

#[test]
fn mode_overflow_zero_divisor_link_bandwidth_and_cta_vic_parity() {
    // 1. Zero-divisor and underflow/overflow guards.
    let zero = Mode::default();
    assert_eq!(zero.refresh_mhz(), 0);
    assert_eq!(zero.refresh_hz(), 0);
    assert_eq!(zero.frame_us(), 0);
    assert_eq!(zero.vblank_us(), 0);

    let underflow_vblank = Mode::new(148_500, [1920, 2008, 2052, 2200], [1080, 1084, 1089, 1000], 0);
    assert_eq!(underflow_vblank.vblank_us(), 0);

    let extreme = Mode::new(u32::MAX, [1, 1, 2, 1], [1, 1, 2, 1], sex_kms::mode::FLAG_INTERLACED);
    assert_eq!(extreme.refresh_mhz(), u32::MAX);
    assert_eq!(extreme.refresh_hz(), ((u32::MAX as u64 + 500) / 1000) as u32);
    assert_eq!(extreme.vblank_us(), 0);

    let meas_max = Mode::from_measured([1, 2, 3, u16::MAX], [1, 2, 3, u16::MAX], 0, u32::MAX);
    assert_eq!(meas_max.clock_khz, u32::MAX);

    // 2. cvt_rb extreme inputs never truncate vbi or return invalid modes.
    assert!(cvt_rb(64, 64, 1).is_none()); // clock rounds to 0 -> must return None
    assert!(cvt_rb(60_000, 60_000, 1000).is_none()); // vbi > u16::MAX -> must return None
    assert!(cvt_rb(u16::MAX, u16::MAX, 60).is_none());
    let wqhd144 = cvt_rb(2560, 1440, 144).unwrap();
    assert!(wqhd144.valid());
    assert_eq!(wqhd144.refresh_hz(), 144);

    // 3. Link-bandwidth exact precision checks (HDMI TMDS + DP 8b/10b + DP 128b/132b).
    let m4k60 = cta_vic(97).unwrap();
    assert_eq!(m4k60.hdmi_tmds_clock_khz(8), Some(594_000));
    assert_eq!(m4k60.hdmi_tmds_clock_khz(10), Some(742_500));
    assert_eq!(m4k60.hdmi_tmds_clock_khz(12), Some(891_000));
    assert!(m4k60.fits_hdmi_tmds(600_000, 8));
    assert!(!m4k60.fits_hdmi_tmds(600_000, 10)); // 742.5 MHz > 600 MHz
    assert!(!m4k60.fits_hdmi_tmds(340_000, 8));
    assert!(!m4k60.fits_hdmi_tmds(600_000, 9)); // invalid bpc
    // 4K60 24bpp = 14.256 Gbps: fits DP HBR2 4 lanes (17.28 Gbps) but not 2 lanes (8.64 Gbps)
    assert!(m4k60.fits_dp_8b10b(4, 540_000, 24));
    assert!(!m4k60.fits_dp_8b10b(2, 540_000, 24));
    assert!(!m4k60.fits_dp_8b10b(3, 540_000, 24)); // invalid lane count
    // 4K60 30bpp = 17.82 Gbps: exceeds HBR2 4 lanes (17.28 Gbps), fits HBR3 4 lanes (25.92 Gbps)
    assert!(!m4k60.fits_dp_8b10b(4, 540_000, 30));
    assert!(m4k60.fits_dp_8b10b(4, 810_000, 30));
    // 8K60 24bpp = 57.024 Gbps: fits DP 2.1 UHBR20 4 lanes (~77.57 Gbps), exceeds UHBR13.5 (~52.36 Gbps)
    let m8k60 = cta_vic(199).unwrap();
    assert!(m8k60.fits_dp_128b132b(4, 20_000, 24));
    assert!(!m8k60.fits_dp_128b132b(4, 13_500, 24));

    // 4. CTA-861-G VIC parity check across all 255 codes.
    let mut supported_vics = 0usize;
    for vic in 0..=255u8 {
        if let Some(m) = cta_vic(vic) {
            supported_vics += 1;
            assert!(m.valid(), "VIC {vic} must be valid");
            assert!(m.refresh_hz() >= 24 && m.refresh_hz() <= 120, "VIC {vic} refresh={}", m.refresh_hz());
        }
    }
    assert!(supported_vics >= 90, "expected full modern CTA-861-G parity, got {supported_vics}");
    assert!(cta_vic(0).is_none());
    assert!(cta_vic(255).is_none());
    // Spot-check key modern formats: 1080p24/100/120, 2560x1080@60/120, 4K@24/60/120, DCI 4K@120, 5K2K@60/120, 8K@60/120.
    for (vic, w, h, hz) in [
        (5, 1920, 1080, 60), (20, 1920, 1080, 50), (32, 1920, 1080, 24), (64, 1920, 1080, 100),
        (90, 2560, 1080, 60), (92, 2560, 1080, 120),
        (93, 3840, 2160, 24), (117, 3840, 2160, 100), (118, 3840, 2160, 120),
        (102, 4096, 2160, 60), (218, 4096, 2160, 100), (219, 4096, 2160, 120),
        (121, 5120, 2160, 24), (126, 5120, 2160, 60), (193, 5120, 2160, 120),
        (194, 7680, 4320, 24), (199, 7680, 4320, 60), (201, 7680, 4320, 120),
    ] {
        let m = cta_vic(vic).unwrap_or_else(|| panic!("VIC {vic} missing"));
        assert_eq!((m.hdisplay, m.vdisplay, m.refresh_hz()), (w, h, hz), "VIC {vic} mismatch");
    }
}

#[test]
fn hostile_state_overflow_and_atomic_modeset_guards() {
    use sex_kms::atomic_modeset::{
        AtomicCommit, ConnectorBinding, CrtcState, GammaLut, HardwareCaps, ModesetError,
        ModesetPlanner, PlaneCaps, PlaneState as AtomicPlaneState,
    };
    use sex_kms::edid_parser::{VrrCapabilities, VrrSource};

    // 1. Framebuffer stride*width u32 overflow must return false (no panic/wrap).
    let evil_fb = Framebuffer { width: 0x4000_0001, height: 1, stride: 4, format: Format::Xrgb8888 };
    assert!(!evil_fb.valid());

    // 2. Device::primary_plane / plane_of with crtc >= 32 must return None (no shift panic).
    let (dev, st) = laptop();
    assert!(dev.primary_plane(32).is_none());
    assert!(dev.plane_of(u32::MAX, PlaneKind::Overlay).is_none());

    // 3. commit::check with > 64 connectors (twin crack!) & crtcs > 32 & Move on disabled plane.
    let mut big_dev = dev.clone();
    big_dev.crtcs = 40;
    for idx in 2..70u8 {
        let mut c = Connector::new(ConnectorKind::Virtual, idx, 0b11);
        c.status = Status::Connected;
        big_dev.connectors.push(c);
    }
    let mut big_st = State::off(&big_dev);
    big_st.add_fb(Framebuffer { width: 1920, height: 1080, stride: 7680, format: Format::Xrgb8888 }).unwrap();
    let route68 = [Change::Route { connector: 68, crtc: Some(0) }];
    assert_eq!(
        commit::check(&big_dev, &big_st, Commit { changes: &route68, flags: 0 }),
        Err(CommitError::ModesetNotAllowed)
    );
    assert_eq!(
        commit::check(&big_dev, &big_st, Commit { changes: &[Change::Active { crtc: 35, on: true }], flags: ALLOW_MODESET }),
        Err(CommitError::NoSuchCrtc(35))
    );
    // Change::Move on disabled plane with crtc=Some(0), fb=None must return PlaneDisabled.
    let mut st_disabled = st.clone();
    st_disabled.planes[1].crtc = Some(0);
    st_disabled.planes[1].fb = None;
    assert_eq!(
        commit::check(&dev, &st_disabled, Commit { changes: &[Change::Move { plane: 1, x: 10, y: 10 }], flags: 0 }),
        Err(CommitError::PlaneDisabled(1))
    );

    // 4. AtomicModeset: PlaneKind spoofing, VRR u16 refresh truncation, u32 bandwidth wrap, GammaLut size > 65537.
    let lut_large = GammaLut::identity(70_000);
    assert_eq!(lut_large.len(), 70_000);
    assert_eq!(lut_large.red[0], 0);
    assert_eq!(lut_large.red[69_999], u16::MAX);

    let caps = HardwareCaps {
        crtc_count: 40, // > 32 must not shift-panic
        max_total_pixel_clock_khz: u32::MAX,
        gamma_lut_size: 0,
        planes: vec![
            PlaneCaps {
                id: 0, kind: PlaneKind::Primary, possible_crtcs: 0b11,
                supported_formats: Format::Xrgb8888.bit(),
                max_width: 4096, max_height: 2160, supports_scaling: false, zpos_min: 0, zpos_max: 0,
            },
            PlaneCaps {
                id: 1, kind: PlaneKind::Overlay, possible_crtcs: 0b11,
                supported_formats: Format::Xrgb8888.bit(),
                max_width: 4096, max_height: 2160, supports_scaling: false, zpos_min: 1, zpos_max: 3,
            },
            PlaneCaps {
                id: 2, kind: PlaneKind::Primary, possible_crtcs: 0b10,
                supported_formats: Format::Xrgb8888.bit(),
                max_width: 4096, max_height: 2160, supports_scaling: false, zpos_min: 0, zpos_max: 0,
            },
        ],
    };
    let fast_mode = Mode::new(3_000_000_000, [100, 110, 120, 200], [100, 110, 120, 228], 0);
    assert!(fast_mode.valid());
    // refresh_hz ~ 65_789 Hz (would truncate to 253 as u16!)
    let high_vrr_mode = Mode::new(655_960, [10, 11, 12, 100], [10, 11, 12, 100], 0);
    assert_eq!(high_vrr_mode.refresh_hz(), 65_596);
    assert_eq!(high_vrr_mode.refresh_hz() as u16, 60); // classic u16 truncation trap!

    let conns = vec![
        ConnectorBinding {
            connector_id: 0, crtc_id: None, connected: true, possible_crtcs: 0b01,
            max_pixel_clock_khz: 0,
            vrr: Some(VrrCapabilities { min_hz: 48, max_hz: 144, source: VrrSource::FreeSync, cinema_vrr: false, m_delta: false }),
            supported_modes: vec![fast_mode, high_vrr_mode], any_mode: false,
        },
        ConnectorBinding {
            connector_id: 1, crtc_id: None, connected: true, possible_crtcs: 0b10,
            max_pixel_clock_khz: 0, vrr: None,
            supported_modes: vec![fast_mode], any_mode: false,
        },
    ];
    let planner = ModesetPlanner::new(caps, conns.clone());

    // Spoofing Overlay (id=1) as Cursor must fail with PlaneKindMismatch!
    let spoof = AtomicCommit::new()
        .with_allow_modeset(true)
        .add_plane(AtomicPlaneState::disabled(1, PlaneKind::Cursor));
    assert_eq!(
        planner.validate(&spoof),
        Err(ModesetError::PlaneKindMismatch { plane_id: 1, expected: PlaneKind::Overlay, got: PlaneKind::Cursor })
    );

    // Disabled plane carrying unknown crtc_id=35 must be rejected!
    let mut bad_crtc_plane = AtomicPlaneState::disabled(1, PlaneKind::Overlay);
    bad_crtc_plane.crtc_id = Some(35);
    assert_eq!(
        planner.validate(&AtomicCommit::new().add_plane(bad_crtc_plane)),
        Err(ModesetError::UnknownCrtc(35))
    );

    // VRR rate 65_596 Hz must NOT truncate to 60 Hz and slip into [48..=144]!
    let mut c0 = conns[0].clone(); c0.crtc_id = Some(0);
    let vrr_trap = AtomicCommit::new()
        .with_allow_modeset(true)
        .add_crtc(CrtcState { id: 0, active: true, mode: Some(high_vrr_mode), vrr_enabled: true, gamma_lut: None, max_pixel_clock_khz: 0 })
        .add_connector(c0.clone())
        .add_plane(AtomicPlaneState {
            id: 0, kind: PlaneKind::Primary, crtc_id: Some(0), fb_id: Some(1), format: Format::Xrgb8888,
            fb_width: 10, fb_height: 10, src: Rect::new(0, 0, 10, 10), dst: Rect::new(0, 0, 10, 10), zpos: 0,
        });
    assert_eq!(
        planner.validate(&vrr_trap),
        Err(ModesetError::VrrRateOutOfRange { crtc_id: 0, mode_hz: u16::MAX, min_hz: 48, max_hz: 144 })
    );

    // Two 3 GHz CRTCs sum to 6 GHz > u32::MAX -> must trigger AggregateBandwidthExceeded!
    let mut c1 = conns[1].clone(); c1.crtc_id = Some(1);
    let bw_overflow = AtomicCommit::new()
        .with_allow_modeset(true)
        .add_crtc(CrtcState { id: 0, active: true, mode: Some(fast_mode), vrr_enabled: false, gamma_lut: None, max_pixel_clock_khz: 0 })
        .add_crtc(CrtcState { id: 1, active: true, mode: Some(fast_mode), vrr_enabled: false, gamma_lut: None, max_pixel_clock_khz: 0 })
        .add_connector(c0)
        .add_connector(c1)
        .add_plane(AtomicPlaneState {
            id: 0, kind: PlaneKind::Primary, crtc_id: Some(0), fb_id: Some(1), format: Format::Xrgb8888,
            fb_width: 100, fb_height: 100, src: Rect::new(0, 0, 100, 100), dst: Rect::new(0, 0, 100, 100), zpos: 0,
        })
        .add_plane(AtomicPlaneState {
            id: 2, kind: PlaneKind::Primary, crtc_id: Some(1), fb_id: Some(2), format: Format::Xrgb8888,
            fb_width: 100, fb_height: 100, src: Rect::new(0, 0, 100, 100), dst: Rect::new(0, 0, 100, 100), zpos: 0,
        });
    assert_eq!(
        planner.validate(&bw_overflow),
        Err(ModesetError::AggregateBandwidthExceeded { required_khz: u32::MAX, max_khz: u32::MAX })
    );

    // 5. Desktop layout overflow immunity (arrange, bounds, output_of, move_to).
    let huge = Desktop::arrange(vec![
        Output { connector: 0, width: u32::MAX, height: u32::MAX, scale: 1, x: 0, y: 0, internal: true },
        Output { connector: 1, width: u32::MAX, height: u32::MAX, scale: 1, x: 0, y: 0, internal: false },
    ]);
    assert_eq!(huge.outputs[1].x, i32::MAX);
    let _ = huge.bounds();
    let big_win = Rect::new(i32::MAX, 0, u32::MAX, u32::MAX);
    assert!(huge.output_of(&big_win).is_some());
    assert!(huge.move_to(&big_win, 0).is_some());
    // Moving a smaller window onto an output at x = i32::MAX must not wrap x negative on `as i32`.
    let moved = huge.move_to(&Rect::new(1_000_000_000, 0, 800, 600), 1).unwrap();
    assert!(moved.x >= huge.outputs[1].x);
    assert_eq!(moved.x, i32::MAX);
}
