// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Slice A5d: the wired flow against the simulated register file and the
//! scripted VBIOS: EDID -> mode -> back end -> front end -> scanout, the clone
//! mode choice, seamless boot and the clone flips.
mod common;
use common::*;
use sex_gpu_amd::cmdtable::{Bios, Depth, Signal};
use sex_gpu_amd::dcn35::{dig, hubp, opp, s2, vpg};
use sex_gpu_amd::infoframe::{self, HdmiSink};
use sex_gpu_amd::modeset::{Clocks, Ctx, GlobalSync, Hdmi, Head, Panel, Request, Timing};
use sex_gpu_amd::pipe::Template;
use sex_gpu_amd::plane;
use sex_gpu_amd::wire::{self, Mirror, Scanout};
use sex_gpu_amd::{identify, Asic};

fn halo() -> Asic { identify(0x1002, 0x1586).unwrap() }
fn hdmi_head() -> Head {
    Head { otg: 1, opps: [2, 0], opp_count: 1, dig: 1, phy: 1, hpd: Some(1), connector: 12, encoder_object: 0x1E, signal: Signal::Hdmi }
}
fn fhd60() -> Timing {
    Timing { pixel_khz: 148_500, h_active: 1920, h_front: 88, h_sync: 44, h_back: 148, v_active: 1080, v_front: 4, v_sync: 5, v_back: 36,
        hsync_positive: true, vsync_positive: true, depth: Depth::Bpc8 }
}
const PANEL_FB: Scanout = Scanout { address: 0x10_0000_0000, pitch_px: 2560, width: 2560, height: 1600 };

/// An 18-byte detailed timing descriptor.
fn dtd(t: &Timing) -> [u8; 18] {
    let hb = t.h_front + t.h_sync + t.h_back;
    let vb = t.v_front + t.v_sync + t.v_back;
    let c = (t.pixel_khz / 10) as u16;
    let flags = 0x18 | (t.vsync_positive as u8) << 2 | (t.hsync_positive as u8) << 1;
    [c as u8, (c >> 8) as u8, t.h_active as u8, hb as u8, ((t.h_active >> 8) << 4 | hb >> 8) as u8, t.v_active as u8, vb as u8,
        ((t.v_active >> 8) << 4 | vb >> 8) as u8, t.h_front as u8, t.h_sync as u8, ((t.v_front & 0xF) << 4 | (t.v_sync & 0xF)) as u8,
        ((t.h_front >> 8) << 6 | (t.h_sync >> 8) << 4 | (t.v_front >> 4) << 2 | t.v_sync >> 4) as u8, 0, 0, 0, 0, 0, flags]
}
fn base_block(modes: &[Timing]) -> Vec<u8> {
    let mut e = vec![0u8; 128];
    e[..8].copy_from_slice(&[0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0]);
    e[18] = 1;
    e[19] = 4;
    e[24] = 0x0A; // preferred timing is the first DTD
    for (i, t) in modes.iter().take(4).enumerate() { e[0x36 + 18 * i..0x36 + 18 * (i + 1)].copy_from_slice(&dtd(t)); }
    let s = e[..127].iter().fold(0u8, |a, &x| a.wrapping_add(x));
    e[127] = 0u8.wrapping_sub(s);
    e
}
fn uhd60() -> Timing {
    Timing { pixel_khz: 594_000, h_active: 3840, h_front: 176, h_sync: 88, h_back: 296, v_active: 2160, v_front: 8, v_sync: 10, v_back: 72, ..fhd60() }
}

#[test]
fn clone_mode_choice() {
    // A 4K TV: the preferred mode does not fit the panel's framebuffer; 1080p does.
    let e = base_block(&[uhd60(), fhd60()]);
    assert_eq!(wire::choose(&e, None).unwrap().timing, uhd60());
    assert_eq!(wire::choose(&e, Some(&PANEL_FB)).unwrap().timing, fhd60());
    // A monitor with the panel's own size wins over its preferred mode.
    let qhd = Timing { pixel_khz: 268_500, h_active: 2560, h_front: 48, h_sync: 32, h_back: 80, v_active: 1600, v_front: 3, v_sync: 6,
        v_back: 37, hsync_positive: true, vsync_positive: false, depth: Depth::Bpc8 };
    let e = base_block(&[fhd60(), qhd]);
    assert_eq!(wire::choose(&e, Some(&PANEL_FB)).unwrap().timing.h_active, 2560);
    // Nothing fits: no mode.
    let small = Scanout { width: 1280, height: 800, pitch_px: 1280, ..PANEL_FB };
    assert!(wire::choose(&base_block(&[uhd60(), fhd60()]), Some(&small)).is_none());
}

#[test]
fn hdmi_clone_head_lit_end_to_end() {
    let asic = halo();
    let mut d = Dcn::new();
    d.set(s2(0x4BB + 2), 12); // DET for pipe 2
    let img = dcn35_rom(7);
    let mut scratch = [0u32; 64];
    let mut work = [0u32; 256];
    let mut bios = Bios::new(interpreter(&img), &mut scratch, &mut work, 10_000);
    let mut sink = Sink::edp(Behaviour::Cooperative);
    let sync = GlobalSync { vready_offset: 0x18, vstartup_start: 40, vupdate_offset: 0x30, vupdate_width: 0x8 };
    let req = Request { head: hdmi_head(), timing: fhd60(), sync, clocks: Clocks { dprefclk_khz: 600_000 } };
    let caps = HdmiSink { is_hdmi: true, ..Default::default() };
    let vic = infoframe::vic(&fhd60(), &caps);
    let hdmi = Hdmi { ddc: None, sink: caps, avi: infoframe::avi(&fhd60(), vic, infoframe::limited_range(&caps, vic), caps.qs) };
    let lit = {
        let mut ctx = Ctx::new(&mut d, &mut bios, &mut sink, Panel::DARK);
        wire::light(&mut ctx, &asic, 0x9000, None, &req, None, Some(&hdmi), &PANEL_FB, &Template::default()).unwrap()
    };
    assert_eq!(lit.timing, fhd60());
    // The AVI frame went out twice (link_set_dpms_on pre, dcn20_enable_stream), VIC 16, slot 0 sending on line 2.
    let v = |r| vpg::at(1, r);
    assert_eq!(d.writes_to(v(vpg::GSP_IMMEDIATE_UPDATE_CTRL)).len(), 2);
    assert_eq!(d.get(v(vpg::HDMI_GENERIC_PACKET_CONTROL0)), 3);
    assert_eq!(d.get(v(vpg::generic_line_reg(0))) & 0xFFFF, 2);
    assert!(d.writes_to(v(vpg::PACKET_DATA)).contains(&0x8008_1EAE));
    // Front end: pipe 2 on OTG1 / OPP2, scanning the panel framebuffer's top-left 1920x1080.
    let h = |r| d.get(hubp::at(2, r));
    assert_eq!(h(hubp::PRIMARY_SURFACE_ADDRESS_HIGH), 0x10);
    assert_eq!(h(hubp::PRIMARY_SURFACE_ADDRESS), 0);
    assert_eq!(h(hubp::SURFACE_PITCH), 2559);
    assert_eq!(h(hubp::PRI_VIEWPORT_DIMENSION), 1080 << 16 | 1920);
    assert_eq!(h(hubp::DCHUBP_CNTL) & (hubp::VTG_SEL | hubp::BLANK_EN), 1 << 4);
    assert_eq!(d.get(s2(0x183F + 2 * 0x5A)), 0x11);
    // DPG off, and everything after the back end ran under OTG1's update lock.
    assert_eq!(d.get(opp::at(2, opp::DPG_CONTROL)), 0);
    let lock = plane::otg_master_update_lock(asic.layout, asic.dcn);
    let lock_reg = sex_gpu_amd::regs::otg(1, lock);
    let locks: Vec<usize> = d.log.iter().enumerate().filter(|(_, w)| w.0 == lock_reg).map(|(i, _)| i).collect();
    assert_eq!(locks.len(), 2);
    let unmute = d.log.iter().rposition(|w| w.0 == dig::at(1, dig::HDMI_GC)).unwrap();
    let first_hubp = d.log.iter().position(|w| w.0 == hubp::at(2, hubp::CLK_CNTL)).unwrap();
    assert!(unmute < locks[0] && locks[0] < first_hubp && *d.log.last().unwrap() == (lock_reg, 0));
    // Firmware-style seamless check now sees OTG1 at 1080p60.
    assert!(wire::seamless(&mut d, &asic, 1, &fhd60()));
    assert!(!wire::seamless(&mut d, &asic, 1, &uhd60()));
}

#[test]
fn a_mode_larger_than_the_framebuffer_is_refused_before_any_write() {
    let asic = halo();
    let mut d = Dcn::new();
    let img = dcn35_rom(7);
    let mut scratch = [0u32; 64];
    let mut work = [0u32; 256];
    let mut bios = Bios::new(interpreter(&img), &mut scratch, &mut work, 10_000);
    let mut sink = Sink::edp(Behaviour::Cooperative);
    let req = Request { head: hdmi_head(), timing: uhd60(), sync: Default::default(), clocks: Clocks { dprefclk_khz: 600_000 } };
    let r = {
        let mut ctx = Ctx::new(&mut d, &mut bios, &mut sink, Panel::DARK);
        wire::light(&mut ctx, &asic, 0x9000, None, &req, None, None, &PANEL_FB, &Template::default())
    };
    assert_eq!(r.unwrap_err().step, "dc_validate_plane");
    assert!(d.log.is_empty());
}

#[test]
fn clone_pipes_flip_with_the_primary() {
    let asic = halo();
    let mut d = Dcn::new();
    let m = Mirror::new(&hdmi_head(), &fhd60());
    assert_eq!(m.pipes, [Some(2), None]);
    m.flip(&mut d, &asic, 0x10_0064_0000).unwrap();
    assert_eq!(d.get(hubp::at(2, hubp::PRIMARY_SURFACE_ADDRESS)), 0x0064_0000);
    assert_eq!(d.get(hubp::at(2, hubp::PRIMARY_SURFACE_ADDRESS_HIGH)), 0x10);
    assert!(m.wait(&mut d, &asic, 4).is_ok());
    m.blank(&mut d);
    assert_eq!(d.get(hubp::at(2, hubp::DCHUBP_CNTL)) & (hubp::BLANK_EN | hubp::TTU_DISABLE), hubp::BLANK_EN);
}

#[test]
fn head_assignment_and_firmware_timing() {
    use sex_gpu_amd::vbios::{Connector, Path};
    let p = Path { connector: Connector::Hdmi, object: 0x310C, encoder: 0x221E, transmitter: Some(1), hpd: Some(1), ddc: Some(1), ..Path::EMPTY };
    let h = wire::head_for(&p, 2, [2, 0], 1).unwrap();
    assert_eq!((h.dig, h.phy, h.connector, h.encoder_object, h.signal), (1, 1, 12, 0x1E, Signal::Hdmi));
    assert!(wire::head_for(&Path { transmitter: None, ..p }, 2, [2, 0], 1).is_none());
    // OTG0 lit with HUBP0/1 on it: pipe 2 is the first free one.
    let asic = halo();
    let mut d = Dcn::new();
    d.set(sex_gpu_amd::regs::otg(0, 0x1B43), 1);
    for i in 0..2 { d.set(hubp::at(i, hubp::PRIMARY_SURFACE_ADDRESS), 0x10_0000); }
    assert_eq!(wire::free_pipe(&mut d, &asic), Some(2));
    let s = wire::borrowed_sync(&GlobalSync { vready_offset: 1, vstartup_start: 200, vupdate_offset: 2, vupdate_width: 3 }, &fhd60());
    assert_eq!(s.vstartup_start, 44);
}
