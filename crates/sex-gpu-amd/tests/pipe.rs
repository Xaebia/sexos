// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Slice A5d: the front end of one pipe, register by register. The expected
//! list is written out by hand from amdgpu's DCN 3.5.1 sequence
//! (`dcn35_enable_plane`, `dcn20_update_dchubp_dpp`, `dcn32_set_*_transfer_func`,
//! `opp1_set_dyn_expansion`) and the `dcn_3_5_1` headers, with literal
//! offsets, so it checks the crate's tables as well as its order.
mod common;
use common::*;
use sex_gpu_amd::pipe::{self, Output, Plane, Rect, Template};

const fn s1(x: u32) -> u32 { (0xC0 + x) * 4 }
const fn s2(x: u32) -> u32 { (0x34C0 + x) * 4 }
const fn s3(x: u32) -> u32 { (0x9000 + x) * 4 }
// Pipe 2 (HUBP stride 0xDC, DPP 0x16B, MPCC 0x15, OGAM 0x5E, MCM 0x90), OPP 2 (stride 0x5A).
const fn h(x: u32) -> u32 { s2(x + 2 * 0xDC) }
const fn d(x: u32) -> u32 { s2(x + 2 * 0x16B) }
const fn c(x: u32) -> u32 { s3(x + 2 * 0x15) }
const fn o(x: u32) -> u32 { s2(x + 2 * 0x5A) }

fn plane() -> Plane {
    Plane { pipe: 2, otg: 1, opp: 2, address: 0x80_1234_5600, pitch_px: 2560, viewport: Rect { x: 0, y: 0, width: 1920, height: 1080 },
        mpc_width: 1920, mpc_height: 1080 }
}
fn output() -> Output {
    Output { limited: true, expand: true, bpc: 8, vstartup: 40, vready_offset: 0x18, vupdate_width: 8, vupdate_offset: 0x30, htotal: 2200, vblank_end: 41 }
}
fn template() -> Template {
    let mut t = Template { det_plane1_base: 0x123, rq: [0x11, 0x22, 0x33], addr_config: 0x3 | 1 << 6 | 2 << 12 | 1 << 16, unbounded: true, ..Default::default() };
    for (i, v) in t.deadline.iter_mut().enumerate() { *v = 0x100 + i as u32; }
    for (i, v) in t.interdependent.iter_mut().enumerate() { *v = 0x200 + i as u32; }
    t
}

#[test]
fn front_end_of_a_new_pipe_in_amdgpu_order() {
    let mut m = Dcn::new();
    m.set(s2(0x4BB + 2), 12); // DCHUBBUB_DET2_CTRL: firmware gave pipe 2 a DET
    pipe::program(&mut m, 0x9000, &plane(), &output(), &template()).unwrap();

    let mut want: Vec<(u32, u32)> = vec![
        // dcn35_enable_plane: HUBP clock, hubp3_init, FGCG, DPP clock, OPP pipe clock
        (h(0x5F4), 1), (h(0x5F9), 1 << 26), (h(0x5F3), 0), (h(0x5F4), 1), (d(0xCC5), 0x10), (o(0x188C), 1),
        // dpp_dppclk_control again, dccg35_update_dpp_dto at full rate
        (d(0xCC5), 0x10), (s1(0xA9), 1 << 2), (DELAY, 10), (s1(0x99 + 2), 0x00FF_00FF), (s1(0xA8), 1 << 6), (DELAY, 10),
        // hubp1_vtg_sel(OTG1), HUBPREQ_DEBUG_DB, VREADY_AT_OR_AFTER_VSYNC (40 - 80/2200 <= 41)
        (h(0x5F3), 0x10), (h(0x5F8), 0x100), (h(0x5F3), 0x110),
        // hubp21_program_requestor
        (h(0x66C), 0x123 << 4), (h(0x628), 0x11), (h(0x5F1), 0x22), (h(0x5F2), 0x33),
    ];
    let deadline = [0x643, 0x644, 0x645, 0x646, 0x65C, 0x64A, 0x651, 0x652, 0x655, 0x656, 0x65A, 0x64B, 0x653, 0x654, 0x657, 0x658,
        0x629, 0x62B, 0x62D, 0x62F, 0x64F, 0x633];
    for (i, r) in deadline.iter().enumerate() { want.push((h(*r), 0x100 + i as u32)); }
    // hubp31_set_unbounded_requesting
    want.extend([(h(0x5F3), 0x510), (s2(0x678 + 2 * 0xDC), 0x4)]);
    let inter = [0x647, 0x648, 0x649, 0x64E, 0x64C, 0x64D, 0x650, 0x659, 0x62C, 0x62E, 0x630, 0x632, 0x62A];
    for (i, r) in inter.iter().enumerate() { want.push((h(*r), 0x200 + i as u32)); }
    want.extend([
        // dpp3_cnv_setup
        (d(0xCD0), 1), (d(0xCD0), 1), (d(0xCD0), 1), (d(0xCD0), 1), (d(0xCD0), 1), (d(0xCD0), 1), (d(0xCD0), 0x0400_0001),
        (d(0xCD0), 0x2400_0001), (d(0xCCF), 8), (d(0xCD0), 0x2400_0101), (d(0xCDE), 0), (d(0xCEE), 0), (d(0xD21), 0),
        // dpp35_program_bias_and_scale_fcnv
        (d(0xCD1), 0), (d(0xCD2), 0), (d(0xCD3), 0), (d(0xCD4), 0x1F000), (d(0xCD5), 0x1F000), (d(0xCD6), 0x1F000),
        // mpc1_insert_plane, mpc2_update_blending, mpc1_set_bg_color
        (c(0x1), 0xF), (c(0x3), 2), (c(0x0), 2), (c(0x2), 2), (c(0x5), 2), (s3(0x3D8 + 2 * 4), 2),
        (c(0x3), 0xFFFF_0422), (c(0x6), 0x1F000), (c(0x7), 0x1F000), (c(0x8), 0x1F000), (c(0xA), 0), (c(0xB), 0), (c(0xC), 0),
        // dpp1_dscl_set_scaler_manual_scale
        (d(0xD17), 0), (d(0xD0C), 0), (d(0xCFD), 0), (d(0xD11), 0), (d(0xD12), 1080 << 16 | 1920), (d(0xD13), 1080 << 16 | 1920),
        (d(0xCFB), 0), (d(0xD14), 0), (d(0xD15), 31 << 8),
        // min_set_viewport
        (h(0x5EA), 1080 << 16 | 1920), (h(0x5E9), 0), (h(0x5EE), 1080 << 16 | 1920), (h(0x5ED), 0),
        (h(0x5EC), 1080 << 16 | 1920), (h(0x5EB), 0), (h(0x5F0), 1080 << 16 | 1920), (h(0x5EF), 0),
        // gamut remap bypass (DPP, MPCC)
        (d(0xD2E), 0), (s3(0xF3 + 2 * 0x5E), 0),
        // mpc3_power_on_ogam_lut, mpc3_set_ocsc_default(SRGB_LIMITED, COEF_A)
        (c(0xD), 0x4), (s3(0x3F0), 0), (s3(0x3F1 + 2 * 0xD), 1),
        (s3(0x3F2 + 2 * 0xD), 0x1B67), (s3(0x3F3 + 2 * 0xD), 0x0201_0000), (s3(0x3F4 + 2 * 0xD), 0x1B67_0000),
        (s3(0x3F5 + 2 * 0xD), 0x0201_0000), (s3(0x3F6 + 2 * 0xD), 0), (s3(0x3F7 + 2 * 0xD), 0x0201_1B67),
        // hubp35_program_surface_config
        (h(0x61A), 0), (h(0x5E6), 0x1_2043), (h(0x5E7), 0), (h(0x607), 2559), (h(0x5E5), 0), (h(0x66C), 0x00E4_1230), (h(0x5E5), 8),
        // hubp3_program_surface_flip_and_addr
        (h(0x61B), 0), (h(0x609), 0), (h(0x61B), 0), (h(0x61B), 0), (h(0x61A), 0), (h(0x60B), 0x80), (h(0x60A), 0x1234_5600),
        // hubp2_set_blank(false)
        (h(0x5F3), 0x510),
        // dcn10_set_hdr_multiplier
        (d(0xD87), 0x1F000),
        // dcn32_set_input_transfer_func: pre-degamma, CM on, GAMCOR off, MCM 1D LUT off + power, shaper, 3D LUT
        (d(0xCED), 0), (d(0xD20), 0), (d(0xD3D), 0), (s3(0x493 + 2 * 0x90), 0), (s3(0x4DD + 2 * 0x90), 0), (s3(0x453 + 2 * 0x90), 0),
        (c(0x9), 0), (s3(0x48A + 2 * 0x90), 0x10),
        // dcn32_set_output_transfer_func: OGAM off
        (s3(0xA8 + 2 * 0x5E), 0),
        // opp1_set_dyn_expansion: off, then 8 bpc -> 12 bpc for HDMI
        (o(0x183F), 0), (o(0x183F), 0x11),
    ]);
    assert_eq!(m.log.len(), want.len());
    for (i, (got, w)) in m.log.iter().zip(want.iter()).enumerate() {
        assert_eq!(got, w, "write {i}: got {:#x}={:#x}, want {:#x}={:#x}", got.0, got.1, w.0, w.1);
    }
}

#[test]
fn template_reads_back_what_firmware_left() {
    let mut m = Dcn::new();
    m.set(s2(0x66C), 0x45 << 4 | 0x00E4_0000);
    m.set(s2(0x5E6), 0x1_2043);
    m.set(s2(0x5F3), 1 << 10 | 1);
    m.set(s2(0x645), 0xABCD);
    m.set(s2(0x62A), 0x77);
    let t = Template::read(&mut m, 0);
    assert_eq!((t.det_plane1_base, t.addr_config, t.unbounded), (0x45, 0x1_2043, true));
    assert_eq!(t.deadline[2], 0xABCD);
    assert_eq!(t.interdependent[12], 0x77);
}

#[test]
fn a_pipe_without_det_or_with_a_bad_surface_is_refused_untouched() {
    let mut m = Dcn::new();
    assert_eq!(pipe::program(&mut m, 0x9000, &plane(), &output(), &template()), Err(sex_gpu_amd::Error::NotSupported));
    m.set(s2(0x4BB + 2), 12);
    let odd = Plane { address: 0x1234_5680, ..plane() };
    assert_eq!(pipe::program(&mut m, 0x9000, &odd, &output(), &template()), Err(sex_gpu_amd::Error::BadArgument));
    assert!(m.log.is_empty());
}

#[test]
fn srgb_full_range_edp_has_identity_ocsc_and_no_expansion() {
    let mut m = Dcn::new();
    m.set(s2(0x4BB), 4);
    let p = Plane { pipe: 0, otg: 0, opp: 0, ..plane() };
    let out = Output { limited: false, expand: false, ..output() };
    pipe::program(&mut m, 0x9000, &p, &out, &template()).unwrap();
    let coef: Vec<u32> = (0..6).map(|j| m.get(s3(0x3F2 + j))).collect();
    assert_eq!(coef, vec![0x2000, 0, 0x2000_0000, 0, 0, 0x2000]);
    assert_eq!(m.writes_to(s2(0x183F)), vec![0]);
}
