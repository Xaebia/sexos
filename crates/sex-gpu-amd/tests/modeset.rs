// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Slice A5c: the DCN 3.5 modeset against a simulated register file, a
//! scripted VBIOS (its tables copy their parameter blocks to marker registers)
//! and a simulated DPCD sink. The expected values are what amdgpu's DC
//! programs for the same heads (see the ledger's provenance table).
mod common;
use common::*;
use sex_gpu_amd::cmdtable::{action, Bios, Depth, Signal};
use sex_gpu_amd::dcn35::{dccg, dig, odm, opp, otg, s1, vtg};
use sex_gpu_amd::modeset::{self, Clocks, Ctx, Failed, Head, Lit, Panel, Report, Request, Timing, Why};
use sex_gpu_amd::training::{rate, LinkSettings, Outcome};

fn edp_head() -> Head {
    Head { otg: 0, opps: [0, 1], opp_count: 2, dig: 0, phy: 0, hpd: Some(0), connector: 20, encoder_object: 0x1E, signal: Signal::Edp }
}
fn qhd165() -> Timing {
    Timing { pixel_khz: 738_710, h_active: 2560, h_front: 48, h_sync: 32, h_back: 80, v_active: 1600, v_front: 3, v_sync: 6, v_back: 37,
        hsync_positive: true, vsync_positive: false, depth: Depth::Bpc8 }
}
const DPREF_KHZ: u32 = 600_000;

/// What GOP leaves on the A14's panel: OTG0 with ODM 2:1 over OPP0/OPP1,
/// DIG A driving UNIPHY A in DP SST, DTO from a 600 MHz reference.
fn firmware_edp(d: &mut Dcn) {
    d.set(otg::at(0, otg::CONTROL), otg::MASTER_EN | 1 << 12 | 2 << 8);
    d.set(otg::at(0, otg::CLOCK_CONTROL), otg::CLOCK_EN | otg::CLOCK_GATE_DIS);
    d.set(odm::at(0, odm::INPUT_CLOCK_CONTROL), odm::INPUT_CLK_EN | odm::INPUT_CLK_GATE_DIS);
    d.set(odm::at(0, odm::DATA_SOURCE_SELECT), 0x0010_0001);
    d.set(odm::at(0, odm::MEMORY_CONFIG), 0x5);
    d.set(vtg::control(0), vtg::ENABLE);
    d.set(otg::at(0, otg::VSTARTUP_PARAM), 60);
    d.set(otg::at(0, otg::VUPDATE_PARAM), 0x10 << 16 | 0x20);
    d.set(otg::at(0, otg::VREADY_PARAM), 0x30);
    d.set(dig::at(0, dig::BE_CLK_CNTL), dig::BE_CLK_EN);
    d.set(dig::at(0, dig::BE_CNTL), 1 << 8);
    d.set(dig::at(0, dig::FE_CLK_CNTL), dig::FE_CLK_EN);
    d.set(dig::at(0, dig::FE_EN_CNTL), dig::FE_ENABLE);
    d.set(dig::at(0, dig::FIFO_CTRL0), dig::FIFO_ENABLE | dig::FIFO_OUTPUT_PIXEL_MODE | 7 << 2);
    d.set(dig::at(0, dig::DP_VID_STREAM_CNTL), dig::DP_VID_STREAM_ENABLE);
    d.set(dccg::symclk(0), dccg::SYMCLK_EN | dccg::SYMCLK_FE_EN);
    d.set(dccg::per_otg(0, dccg::DP_DTO_MODULO), DPREF_KHZ * 1000);
    d.set(dccg::per_otg(0, dccg::PIXEL_RATE_CNTL), dccg::DP_DTO_ENABLE | 1 << 12);
    d.set(s1(dccg::OTG_PIXEL_RATE_DIV), 1 << 1);
}

/// Transmitter calls as (action, mode/laneset, lanes, dword1, dword2).
fn tx_calls(d: &Dcn) -> Vec<(u8, u8, u8, u32, u32)> {
    d.calls(TX_BASE, 15).iter().map(|c| ((c[0] >> 8) as u8, (c[0] >> 16) as u8, (c[0] >> 24) as u8, c[1], c[2])).collect()
}

struct Run { dcn: Dcn, sink: Sink, result: Result<Lit, Failed>, report: Report, panel: Panel }

fn run(mut dcn: Dcn, mut sink: Sink, panel: Panel, lit: Option<Lit>, req: Request) -> Run {
    let img = dcn35_rom(7);
    let mut scratch = [0u32; 64];
    let mut work = [0u32; 256];
    let mut bios = Bios::new(interpreter(&img), &mut scratch, &mut work, 10_000);
    let (result, report, panel) = {
        let mut ctx = Ctx::new(&mut dcn, &mut bios, &mut sink, panel);
        let r = if req.head.signal.is_dp() {
            modeset::read_sink(&mut ctx, req.head.signal == Signal::Edp).and_then(|s| modeset::set_mode(&mut ctx, lit.as_ref(), &req, Some(&s)))
        } else {
            modeset::set_mode(&mut ctx, lit.as_ref(), &req, None)
        };
        (r, ctx.report, ctx.panel)
    };
    Run { dcn, sink, result, report, panel }
}

fn edp_relight(b: Behaviour) -> Run {
    let mut dcn = Dcn::new();
    firmware_edp(&mut dcn);
    let sync = modeset::read_global_sync(&mut dcn, 0);
    let dpref = modeset::firmware_dprefclk_khz(&mut dcn, 0).unwrap();
    assert_eq!(dpref, DPREF_KHZ);
    let lit = Lit { head: edp_head(), timing: qhd165(), link: Some(LinkSettings { rate: rate::RATE_8, lanes: 4, spread: 0x10, rate_set: Some(3) }) };
    let req = Request { head: edp_head(), timing: qhd165(), sync, clocks: Clocks { dprefclk_khz: dpref } };
    run(dcn, Sink::edp(b), Panel::LIT, Some(lit), req)
}

#[test]
fn edp_2560x1600_165_odm_2to1() {
    let r = edp_relight(Behaviour::Cooperative);
    let lit = r.result.unwrap();
    let d = &r.dcn;
    let o = |reg| d.get(otg::at(0, reg));
    let l = LinkSettings { rate: rate::RATE_8, lanes: 4, spread: 0x10, rate_set: Some(3) };
    assert_eq!(lit.link, Some(l));
    assert_eq!((r.report.attempts, r.report.outcome, r.report.timeouts), (1, Some(Outcome::Success), 0));
    assert_eq!(r.panel, Panel::LIT);

    // Teardown then enable, through the command tables: backlight off, PHY off,
    // panel VDD off; VDD on, PHY on (DP, 4 lanes, 6.75 Gbps), drive levels per
    // lane for CR and EQ, backlight on.
    let tx = tx_calls(d);
    let actions: Vec<u8> = tx.iter().map(|t| t.0).collect();
    let mut want = vec![action::BACKLIGHT_OFF, action::DISABLE, action::POWER_OFF, action::POWER_ON, action::ENABLE];
    want.extend([action::SET_VOLTAGE_AND_PREEMPASIS; 8]);
    want.push(action::BACKLIGHT_ON);
    assert_eq!(actions, want);
    // DISABLE: eDP signal (DP mode, HPO 0xF4), connector 20, HPD 1.
    assert_eq!(tx[1], (action::DISABLE, 0, 0, 0, 0xF414_0001));
    // POWER_ON: no signal (DVI mode 2, HPO 0xF6), 4 lanes.
    assert_eq!(tx[3], (action::POWER_ON, 2, 4, 0, 0xF614_0001));
    // ENABLE: DP, 4 lanes, 675 MHz symbol clock in 10 kHz, connector 0.
    assert_eq!(tx[4], (action::ENABLE, 0, 4, 67_500, 0xF400_0001));
    assert_eq!(tx[5], (action::SET_VOLTAGE_AND_PREEMPASIS, 0, 4, 67_500, 0xF614_0001));
    assert_eq!(tx[13], (action::BACKLIGHT_ON, 0, 4, 0, 0xF414_0001));
    // T12: 500 ms from VDD off to on, less the frame the OTG waited in between.
    let frame_us = 1646 * (2720 * 10_000 / 7_387_100);
    assert_eq!(frame_us, 4938);
    assert!(d.delays.contains(&(500_000 - frame_us)));

    // OTG timing (optc1_program_timing).
    assert_eq!(o(otg::H_TOTAL), 2719);
    assert_eq!(o(otg::H_SYNC_A), 32 << 16);
    assert_eq!(o(otg::H_BLANK_START_END), 112 << 16 | 2672);
    assert_eq!(o(otg::H_SYNC_A_CNTL), 0);
    assert_eq!(o(otg::V_TOTAL), 1645);
    assert_eq!(o(otg::V_SYNC_A), 6 << 16);
    assert_eq!(o(otg::V_BLANK_START_END), 43 << 16 | 1643);
    assert_eq!(o(otg::V_SYNC_A_CNTL), 1);
    // DRR off afterwards, static screen two frames.
    assert_eq!((o(otg::V_TOTAL_MIN), o(otg::V_TOTAL_MAX), o(otg::V_COUNT_STOP_CONTROL)), (0, 0, 0x7FFF));
    assert_eq!(o(otg::STATIC_SCREEN_CONTROL), 2 << 16);
    assert_eq!(o(otg::CONTROL), otg::MASTER_EN | 2 << 8 | 1 << 12);
    assert_eq!((o(otg::VSTARTUP_PARAM), o(otg::VUPDATE_PARAM), o(otg::VREADY_PARAM)), (60, 0x10 << 16 | 0x20, 0x30));
    // VTG: VCOUNT_INIT = 1646 - 3, FP2 = -(43 - 60 + 1).
    assert_eq!(d.get(vtg::control(0)), vtg::ENABLE | 1643 << 16 | 16);
    // ODM 2:1 (optc35_set_odm_combine; enable_crtc rewrites SEG0 with the OTG instance).
    assert_eq!(d.get(odm::at(0, odm::DATA_SOURCE_SELECT)), 1 << 20 | 1);
    assert_eq!(d.get(odm::at(0, odm::MEMORY_CONFIG)), 0x5);
    assert_eq!(d.get(odm::at(0, odm::WIDTH_CONTROL)), 1280);
    assert_eq!(o(otg::H_TIMING_CNTL), 1);
    // DP DTO: half the pixel clock (ODM), 600 MHz reference.
    assert_eq!(d.get(dccg::per_otg(0, dccg::DP_DTO_PHASE)), 369_355_000);
    assert_eq!(d.get(dccg::per_otg(0, dccg::DP_DTO_MODULO)), 600_000_000);
    assert_eq!(d.get(dccg::per_otg(0, dccg::PIXEL_RATE_CNTL)), dccg::DP_DTO_ENABLE | 1 << 12);
    // K2 = /2 already: no write, no dentist handshake.
    assert!(d.writes_to(s1(dccg::OTG_PIXEL_RATE_DIV)).is_empty());
    // OPP clocks on and DPG black over both slices.
    for (p, x) in [(0, 0), (1, 1280)] {
        assert_eq!(d.get(opp::at(p, opp::OPP_PIPE_CONTROL)), 1);
        assert_eq!(d.get(opp::at(p, opp::DPG_CONTROL)), 1 | 4 << 4);
        assert_eq!(d.get(opp::at(p, opp::DPG_DIMENSIONS)), 1280 << 16 | 1600);
        assert_eq!(d.get(opp::at(p, opp::DPG_OFFSET_SEGMENT)), x);
    }
    // DIG: stream attributes, M/N, stream on.
    let f = |reg| d.get(dig::at(0, reg));
    assert_eq!(f(dig::FE_CNTL), dig::STEREOSYNC_GATE_EN);
    assert_eq!(f(dig::FE_CLK_CNTL), dig::FE_CLK_EN);
    assert_eq!(f(dig::DP_PIXEL_FORMAT), 1 << 24 | 1 << 30);
    assert_eq!(f(dig::DP_MSA_COLORIMETRY), 1 << 29);
    assert_eq!(f(dig::DP_MSA_TIMING_PARAM1), 2720 << 16 | 1646);
    assert_eq!(f(dig::DP_MSA_TIMING_PARAM2), 112 << 16 | 43);
    assert_eq!(f(dig::DP_MSA_TIMING_PARAM3), 32 << 16 | 1 << 15 | 6);
    assert_eq!(f(dig::DP_MSA_TIMING_PARAM4), 2560 << 16 | 1600);
    assert_eq!(f(dig::DP_VID_N), 0x8000);
    assert_eq!(f(dig::DP_VID_M), (0x8000u64 * 369_355 / 675_000) as u32);
    assert_eq!(f(dig::DP_VID_TIMING), dig::DP_VID_M_N_GEN_EN | 1 << 10);
    assert_eq!(f(dig::DP_VID_STREAM_CNTL), dig::DP_VID_STREAM_ENABLE | 2 << 8);
    assert_eq!(f(dig::FIFO_CTRL0), dig::FIFO_ENABLE | dig::FIFO_OUTPUT_PIXEL_MODE | 7 << 2);
    assert_eq!(d.get(dig::mapper(0)), 0);
    // Link encoder: DP SST, 4 lanes, trained, eDP alternate scrambler reset.
    assert_eq!(f(dig::BE_CLK_CNTL), dig::BE_CLK_EN);
    assert_eq!(f(dig::BE_CNTL), 1 << 8);
    assert_eq!(f(dig::DP_CONFIG), 3);
    assert_eq!(f(dig::DP_LINK_CNTL), dig::DP_LINK_TRAINING_COMPLETE);
    assert_eq!(f(dig::DP_DPHY_INTERNAL_CTRL), 1);
    assert_eq!(f(dig::DP_DPHY_TRAINING_PATTERN_SEL), 2);
    assert_eq!(f(dig::DP_DPHY_SCRAM_CNTL), dig::DPHY_SCRAMBLER_ADVANCE | 0x1FF << 8);
    assert_eq!(f(dig::DP_LINK_FRAMING_CNTL), 0x2000 | dig::DP_VID_ENHANCED_FRAME_MODE);
    // SYMCLK A on, FE A from BE A, root gates held open.
    assert_eq!(d.get(dccg::symclk(0)), dccg::SYMCLK_EN | dccg::SYMCLK_FE_EN);
    assert_eq!(d.get(s1(dccg::GATE_DISABLE_CNTL5)), dccg::symclk_root_gate(0) | dccg::symclk_fe_root_gate(0));
    // Sink: D3 then D0, eDP panel mode, ILR index 3, 4 lanes with enhanced framing.
    let pw: Vec<u8> = r.sink.written(0x600).iter().map(|v| v[0]).collect();
    assert_eq!(pw, vec![2, 1]);
    assert_eq!(r.sink.written(0x10A), vec![vec![1]]);
    assert_eq!(r.sink.written(0x115), vec![vec![3]]);
    assert_eq!(r.sink.written(0x101), vec![vec![0x84]]);
}

#[test]
fn show_planes_turns_the_pattern_generator_off() {
    let mut r = edp_relight(Behaviour::Cooperative);
    modeset::show_planes(&mut r.dcn, &edp_head());
    for p in 0..2 { assert_eq!(r.dcn.get(opp::at(p, opp::DPG_CONTROL)), 0); }
}

#[test]
fn edp_retries_on_a_sink_that_wants_more_swing() {
    let r = edp_relight(Behaviour::WantsSwing(2));
    r.result.unwrap();
    assert_eq!((r.report.attempts, r.report.outcome), (1, Some(Outcome::Success)));
    // Lane settings: swing 0 on four lanes, then swing 2 on four lanes (CR), then EQ at 2.
    let lanes: Vec<u8> = tx_calls(&r.dcn).iter().filter(|t| t.0 == action::SET_VOLTAGE_AND_PREEMPASIS).map(|t| t.1).collect();
    assert_eq!(lanes, vec![0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2]);
}

#[test]
fn edp_dead_sink_fails_with_a_named_step() {
    let mut dcn = Dcn::new();
    dcn.set(otg::at(0, otg::VSTARTUP_PARAM), 60);
    let sync = modeset::read_global_sync(&mut dcn, 0);
    let req = Request { head: edp_head(), timing: qhd165(), sync, clocks: Clocks { dprefclk_khz: DPREF_KHZ } };
    let r = run(dcn, Sink::edp(Behaviour::Dead), Panel::DARK, None, req);
    let e = r.result.unwrap_err();
    assert_eq!(e, Failed { step: "perform_link_training_with_retries", why: Why::Training(Outcome::CrFailLane0) });
    assert_eq!(r.report.attempts, 4);
    // LINK_TRAINING_RETRY_DELAY grows by 50 ms before each wait: 100, 150, 200.
    for ms in [100_000, 150_000, 200_000] { assert!(r.dcn.delays.contains(&ms)); }
    // A dark panel waits the whole T12 before VDD on.
    assert!(r.dcn.delays.contains(&500_000));
    // Each failed attempt but the last takes the PHY down; the end leaves the
    // panel off, the PHY off and the backlight never lit.
    let actions: Vec<u8> = tx_calls(&r.dcn).iter().map(|t| t.0).filter(|&a| a != action::SET_VOLTAGE_AND_PREEMPASIS).collect();
    assert_eq!(actions, vec![action::POWER_ON, action::ENABLE, action::DISABLE, action::ENABLE, action::DISABLE, action::ENABLE,
        action::DISABLE, action::ENABLE, action::DISABLE, action::POWER_OFF]);
    assert_eq!(r.panel, Panel { powered: false, backlight: false, off_wait_us: modeset::EDP_T12_US, off_timed: true });
    assert_eq!(r.sink.written(0x600).last().unwrap(), &vec![2]);
}

#[test]
fn silent_aux_fails_before_touching_the_head() {
    let mut s = Sink::edp(Behaviour::Cooperative);
    s.silent = true;
    let req = Request { head: edp_head(), timing: qhd165(), sync: Default::default(), clocks: Clocks { dprefclk_khz: DPREF_KHZ } };
    let r = run(Dcn::new(), s, Panel::DARK, None, req);
    assert_eq!(r.result.unwrap_err().step, "retrieve_link_cap");
    assert!(r.dcn.log.is_empty());
}

fn hdmi_head() -> Head {
    Head { otg: 1, opps: [2, 0], opp_count: 1, dig: 1, phy: 1, hpd: Some(1), connector: 12, encoder_object: 0x1E, signal: Signal::Hdmi }
}
fn fhd60() -> Timing {
    Timing { pixel_khz: 148_500, h_active: 1920, h_front: 88, h_sync: 44, h_back: 148, v_active: 1080, v_front: 4, v_sync: 5, v_back: 36,
        hsync_positive: true, vsync_positive: true, depth: Depth::Bpc8 }
}

#[test]
fn hdmi_1920x1080_60() {
    let sync = modeset::GlobalSync { vready_offset: 0x18, vstartup_start: 40, vupdate_offset: 0x30, vupdate_width: 0x8 };
    let req = Request { head: hdmi_head(), timing: fhd60(), sync, clocks: Clocks { dprefclk_khz: DPREF_KHZ } };
    let r = run(Dcn::new(), Sink::edp(Behaviour::Cooperative), Panel::DARK, None, req);
    let lit = r.result.unwrap();
    assert_eq!(lit.link, None);
    let d = &r.dcn;
    // No DPCD on HDMI.
    assert!(r.sink.writes.is_empty());
    // SetPixelClock v7: 148.5 MHz, COMBOPHY PLL1, UNIPHY object, HDMI, CRTC 1, 24 bpp.
    assert_eq!(d.calls(PIX_BASE, 4), vec![vec![1_485_000, 21 | 0x1E << 8 | 3 << 16, 1, 0]]);
    // DIGxEncoderControl v5 STREAM_SETUP: DIG B, HDMI, 4 lanes, 14850 x 10 kHz.
    assert_eq!(d.calls(ENC_BASE, 3), vec![vec![1 | 0x0F << 8 | 3 << 16 | 4 << 24, 14_850, 0]]);
    // DIG1TransmitterControl: one ENABLE, UNIPHY B, HDMI mode, 4 lanes, HPD 2, HPO 0xF6.
    assert_eq!(tx_calls(d), vec![(action::ENABLE, 3, 4, 14_850, 0xF600_0002)]);
    // Pixel rate divider K2 = /4 for OTG1, then the dentist handshake.
    assert_eq!(d.writes_to(s1(dccg::OTG_PIXEL_RATE_DIV)), vec![3 << 4]);
    assert_eq!(d.writes_to(s1(dccg::DENTIST_DISPCLK_CNTL)).len(), 1);
    // The PHY PLL feeds the pipe (DTO source 0), deep colour DTO 0.
    assert_eq!(d.get(dccg::per_otg(1, dccg::PIXEL_RATE_CNTL)), 0);
    assert_eq!(d.writes_to(dccg::resync(1)), vec![0]);
    // OTG1 timing, TMDS start point.
    let o = |reg| d.get(otg::at(1, reg));
    assert_eq!(o(otg::H_TOTAL), 2199);
    assert_eq!(o(otg::H_BLANK_START_END), 192 << 16 | 2112);
    assert_eq!(o(otg::H_SYNC_A), 44 << 16);
    assert_eq!(o(otg::V_TOTAL), 1124);
    assert_eq!(o(otg::V_BLANK_START_END), 41 << 16 | 1121);
    assert_eq!((o(otg::H_SYNC_A_CNTL), o(otg::V_SYNC_A_CNTL)), (0, 0));
    assert_eq!(o(otg::CONTROL), otg::MASTER_EN | 2 << 8);
    assert_eq!(o(otg::H_TIMING_CNTL), 0);
    assert_eq!(d.get(odm::at(1, odm::DATA_SOURCE_SELECT)), 1 << 16);
    assert_eq!(d.get(vtg::control(1)), vtg::ENABLE | 1121 << 16);
    // One frame: 1125 lines of 14 us.
    assert!(d.delays.contains(&(1125 * 14)));
    // OPP2 black.
    assert_eq!(d.get(opp::at(2, opp::DPG_CONTROL)), 1 | 4 << 4);
    assert_eq!(d.get(opp::at(2, opp::DPG_DIMENSIONS)), 1920 << 16 | 1080);
    // HDMI engine: packet gen v1, keepout, no extra null packets, GC + null packets, AV unmuted.
    let f = |reg| d.get(dig::at(1, reg));
    assert_eq!(f(dig::HDMI_CONTROL), dig::HDMI_PACKET_GEN_VERSION | dig::HDMI_KEEPOUT_MODE | dig::HDMI_NO_EXTRA_NULL_PACKET_FILLED);
    assert_eq!(f(dig::HDMI_VBI_PACKET_CONTROL), dig::HDMI_GC_CONT | dig::HDMI_GC_SEND | dig::HDMI_NULL_SEND);
    assert_eq!(d.writes_to(dig::at(1, dig::HDMI_GC)), vec![0]);
    assert_eq!(f(dig::FE_CNTL), 1 | 1 << 4 | dig::STEREOSYNC_GATE_EN);
    assert_eq!(f(dig::FE_CLK_CNTL), 3 | dig::FE_CLK_EN);
    assert_eq!(f(dig::FIFO_CTRL0), dig::FIFO_ENABLE | 7 << 2);
    assert_eq!(f(dig::BE_CLK_CNTL), 3 | dig::BE_CLK_EN);
    assert_eq!(f(dig::BE_CNTL), 1 << 9);
    assert_eq!(d.get(dig::mapper(1)), 1);
    assert_eq!(d.get(dccg::symclk(1)), dccg::SYMCLK_EN | dccg::SYMCLK_FE_EN | 1 << 8);
    // No DP stream on an HDMI head.
    assert_eq!(f(dig::DP_VID_STREAM_CNTL), 0);
}

#[test]
fn hdmi_enable_and_teardown_resets_encoder_phy_and_crtc() {
    let sync = modeset::GlobalSync { vready_offset: 0x18, vstartup_start: 40, vupdate_offset: 0x30, vupdate_width: 0x8 };
    let req = Request { head: hdmi_head(), timing: fhd60(), sync, clocks: Clocks { dprefclk_khz: DPREF_KHZ } };
    let mut r = run(Dcn::new(), Sink::edp(Behaviour::Cooperative), Panel::DARK, None, req);
    let lit = r.result.unwrap();
    let img = dcn35_rom(7);
    let (mut scratch, mut work) = ([0u32; 64], [0u32; 256]);
    let mut bios = Bios::new(interpreter(&img), &mut scratch, &mut work, 10_000);
    {
        let mut ctx = Ctx::new(&mut r.dcn, &mut bios, &mut r.sink, r.panel);
        modeset::teardown(&mut ctx, &lit).unwrap();
    }
    let d = &r.dcn;
    let f = |reg| d.get(dig::at(1, reg));
    assert_eq!(f(dig::HDMI_GC) & dig::HDMI_GC_AVMUTE, dig::HDMI_GC_AVMUTE);
    assert_eq!(f(dig::HDMI_VBI_PACKET_CONTROL) & (dig::HDMI_GC_CONT | dig::HDMI_GC_SEND | dig::HDMI_NULL_SEND), 0);
    assert_eq!(f(dig::HDMI_CONTROL) & dig::HDMI_DATA_SCRAMBLE_EN, 0);
    assert_eq!(d.get(otg::at(1, otg::CONTROL)) & otg::MASTER_EN, 0);
    assert_eq!(d.get(vtg::control(1)) & vtg::ENABLE, 0);
    assert_eq!(d.get(odm::at(1, odm::DATA_SOURCE_SELECT)) & (odm::NUM_OF_INPUT_SEGMENT | odm::SEG0_SRC_SEL), 1 << 16);
}

#[test]
fn video_optimized_rates_and_policies() {
    // 148.35 MHz (148.5 / 1.001) is a table rate; 369.355 MHz is not.
    assert_eq!(modeset::video_optimized_rate(148_351), Some((148_500, 1000, 1001)));
    assert_eq!(modeset::video_optimized_rate(369_355), None);
    assert!(modeset::dp_dig_pixel_rate_div_policy(&edp_head(), &qhd165()));
    assert_eq!(modeset::pixels_per_cycle(&hdmi_head(), &fhd60()), 1);
    let odd = Timing { h_sync: 33, ..qhd165() };
    assert!(!odd.h_divisible_by_2());
    assert_eq!(qhd165().refresh_mhz(), 164_996);
}
