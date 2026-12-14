// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Slice A5c: the command-table parameter blocks, byte for byte as amdgpu's
//! command_table2.c builds them, and the content-revision dispatch through a
//! scripted VBIOS.
mod common;
use common::*;
use sex_gpu_amd::atom::table as tbl;
use sex_gpu_amd::cmdtable::{action, Bios, CmdError, Depth, EncoderSetup, PixelClock, Pll, Signal, Transmitter};

fn enable_dp() -> Transmitter {
    Transmitter { action: action::ENABLE, phy: 0, signal: Signal::DisplayPort, lane_set: 0, lanes: 4, pixel_khz: 675_000, hpd: Some(0), connector: 0 }
}

#[test]
fn transmitter_v1_6_layout() {
    let b = enable_dp().v1_6();
    // phyid, action, mode (DP), lanes, symclk 67500 x 10 kHz, hpdsel 1, digfe_sel 0, connobj 0.
    assert_eq!(&b[..12], &[0, 1, 0, 4, 0xAC, 0x07, 0x01, 0x00, 1, 0, 0, 0]);
    assert!(b[12..].iter().all(|&x| x == 0));
    // Lane settings carry the DPCD lane byte in the mode/laneset slot.
    let l = Transmitter { action: action::SET_VOLTAGE_AND_PREEMPASIS, signal: Signal::None, lane_set: 0x0A, ..enable_dp() };
    assert_eq!(l.v1_6()[2], 0x0A);
    // HDMI: DIGMODE_V6_HDMI = 3; eDP power with SIGNAL_TYPE_NONE: DVI's 2.
    assert_eq!(Transmitter { signal: Signal::Hdmi, ..enable_dp() }.v1_6()[2], 3);
    assert_eq!(Transmitter { action: action::POWER_ON, signal: Signal::None, connector: 20, ..enable_dp() }.v1_6()[..11], [0, 12, 2, 4, 0xAC, 0x07, 1, 0, 1, 0, 20]);
}

#[test]
fn transmitter_v1_7_layout() {
    let b = enable_dp().v1_7();
    assert_eq!(b.len(), 60);
    assert_eq!(&b[..11], &enable_dp().v1_6()[..11]);
    // HPO_instance: 0 - ENGINE_ID_HPO_DP_0 for DP signals, 0 - ENGINE_ID_HPO_0 otherwise.
    assert_eq!(b[11], 0xF4);
    assert_eq!(Transmitter { signal: Signal::Hdmi, ..enable_dp() }.v1_7()[11], 0xF6);
    assert_eq!(Transmitter { signal: Signal::None, ..enable_dp() }.v1_7()[11], 0xF6);
    assert!(b[12..].iter().all(|&x| x == 0));
}

#[test]
fn encoder_v1_5_layout() {
    let e = EncoderSetup { dig: 1, signal: Signal::Hdmi, audio: false, pixel_khz: 148_500, lanes: 4, depth: None };
    // digid, ENCODER_CMD_STREAM_SETUP, HDMI mode 3, lanes, 14850 x 10 kHz, bpc undefined.
    assert_eq!(e.v1_5(), [1, 0x0F, 3, 4, 0x02, 0x3A, 0, 0, 0, 0, 0, 0]);
    // HDMI 10 bpc scales the clock by 30/24 and says PANEL_10BIT_PER_COLOR.
    let d = EncoderSetup { depth: Some(Depth::Bpc10), ..e }.v1_5();
    assert_eq!(u32::from_le_bytes(d[4..8].try_into().unwrap()), 14850 * 30 / 24);
    assert_eq!(d[8], 3);
    assert_eq!(EncoderSetup { signal: Signal::DisplayPort, audio: true, ..e }.v1_5()[2], 5);
}

#[test]
fn pixel_clock_v1_7_layout() {
    let p = PixelClock { pixel_100hz: 1_485_000, pll: Pll::ComboPhy(1), encoder_object: 0x1E, signal: Signal::Hdmi, otg: 1, depth: Depth::Bpc8, yuv420: false };
    assert_eq!(p.v1_7().unwrap(), [0xC8, 0xA8, 0x16, 0x00, 21, 0x1E, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(PixelClock { depth: Depth::Bpc12, ..p }.v1_7().unwrap()[9], 2);
    assert_eq!(PixelClock { pll: Pll::DpDto, ..p }.v1_7().unwrap()[4], 11);
    assert!(PixelClock { otg: 6, ..p }.v1_7().is_none());
}

fn run_tx(crev: u8) -> (Dcn, Result<(), CmdError>) {
    let img = dcn35_rom(crev);
    let mut scratch = [0u32; 64];
    let mut work = [0u32; 256];
    let mut bios = Bios::new(interpreter(&img), &mut scratch, &mut work, 10_000);
    let mut dcn = Dcn::new();
    let r = bios.transmitter(&mut dcn, &enable_dp()).map(|_| ());
    (dcn, r)
}

#[test]
fn transmitter_dispatches_on_content_revision() {
    for crev in [6u8, 7] {
        let (dcn, r) = run_tx(crev);
        r.unwrap();
        let calls = dcn.calls(TX_BASE, 15);
        assert_eq!(calls.len(), 1);
        let want: Vec<u32> = if crev == 6 { enable_dp().v1_6().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }
            else { enable_dp().v1_7().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
        assert_eq!(calls[0], want, "crev {crev}");
    }
    let (_, r) = run_tx(8);
    assert_eq!(r, Err(CmdError::NeedsDmub { table: tbl::DIG1_TRANSMITTER_CONTROL, crev: 8 }));
}

#[test]
fn encoder_and_pixel_clock_need_their_revisions() {
    let img = image(&[(tbl::DIGX_ENCODER_CONTROL, copy_table(4, 3, ENC_BASE)), (tbl::SET_PIXEL_CLOCK, copy_table(7, 4, PIX_BASE))]);
    let mut scratch = [0u32; 64];
    let mut work = [0u32; 256];
    let mut bios = Bios::new(interpreter(&img), &mut scratch, &mut work, 10_000);
    let mut dcn = Dcn::new();
    let e = EncoderSetup { dig: 0, signal: Signal::Hdmi, audio: false, pixel_khz: 148_500, lanes: 4, depth: None };
    assert_eq!(bios.encoder_setup(&mut dcn, &e).map(|_| ()), Err(CmdError::NeedsDmub { table: tbl::DIGX_ENCODER_CONTROL, crev: 4 }));
    let p = PixelClock { pixel_100hz: 1_485_000, pll: Pll::ComboPhy(0), encoder_object: 0x1E, signal: Signal::Hdmi, otg: 0, depth: Depth::Bpc8, yuv420: false };
    bios.set_pixel_clock(&mut dcn, &p).unwrap();
    assert_eq!(dcn.calls(PIX_BASE, 4)[0][0], 1_485_000);
    assert_eq!(bios.calls, 1);
    // No transmitter table in this image.
    assert!(matches!(bios.transmitter(&mut dcn, &enable_dp()), Err(CmdError::Atom(_))));
}
