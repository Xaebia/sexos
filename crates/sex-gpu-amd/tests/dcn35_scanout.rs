// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host DCN 3.5+ HUBP / DPP / MPC / OPTC plane scanout & page-flip tests.

mod common;

use common::Dcn;
use sex_gpu_amd::dcn35::{dpp, hubp, mpc, odm, otg, scanout, SEG3_GUESS};
use sex_gpu_amd::{identify, plane, regs, Error, Mmio};

#[test]
fn dcn35_ids_include_strix_point_strix_halo_and_krackan() {
    for (dev, name) in [
        (0x150E, "Strix Point"),
        (0x1586, "Strix Halo"),
        (0x1114, "Krackan Point"),
    ] {
        let asic = identify(0x1002, dev).expect("known DCN 3.5 APU");
        assert_eq!(asic.name, name);
        assert!(asic.is_dcn35());
        assert!(asic.apu);
    }
    let intel_fake = identify(0x8086, 0x1586);
    assert!(intel_fake.is_none());
}

#[test]
fn dcn35_plane_scanout_programs_hubp_dpp_mpc_and_optc_under_lock() {
    let asic = identify(0x1002, 0x1586).unwrap();
    let mut r = Dcn::new();
    let cfg = scanout::PlaneScanout {
        pipe: 1,
        otg: 0,
        opp: 1,
        seg3: SEG3_GUESS,
        address: 0x0001_2000_1000,
        pitch_px: 2560,
        width: 2560,
        height: 1600,
    };

    scanout::program_plane_scanout(&mut r, &asic, &cfg).unwrap();

    // OPTC / ODM source & width
    assert_eq!(r.get(odm::at(0, odm::WIDTH_CONTROL)), 2560);
    assert_ne!(r.get(odm::at(0, odm::INPUT_CLOCK_CONTROL)) & odm::INPUT_CLK_EN, 0);
    assert_eq!(
        (r.get(odm::at(0, odm::DATA_SOURCE_SELECT)) & odm::SEG0_SRC_SEL) >> odm::SEG0_SRC_SEL.trailing_zeros(),
        1
    );
    // Lock released at end
    assert_eq!(r.get(regs::otg(0, plane::otg_master_update_lock(asic.layout, asic.dcn))), 0);

    // HUBP surface format, pitch, viewport, VTG select, and surface address
    assert_eq!(r.get(hubp::at(1, hubp::SURFACE_CONFIG)) & hubp::SURFACE_PIXEL_FORMAT, hubp::PIXEL_FORMAT_ARGB8888);
    assert_eq!(r.get(hubp::at(1, hubp::TILING_CONFIG)) & hubp::SW_MODE, 0);
    assert_eq!(r.get(hubp::at(1, hubp::SURFACE_PITCH)) & hubp::PITCH, 2559);
    assert_eq!(r.get(hubp::at(1, hubp::PRI_VIEWPORT_DIMENSION)), 2560 | (1600 << 16));
    assert_eq!(r.get(hubp::at(1, hubp::DCHUBP_CNTL)) & hubp::BLANK_EN, 0);
    assert_eq!(r.get(hubp::at(1, hubp::PRIMARY_SURFACE_ADDRESS)), 0x2000_1000);
    assert_eq!(r.get(hubp::at(1, hubp::PRIMARY_SURFACE_ADDRESS_HIGH)), 0x0001);

    // DPP bypass & output size
    assert_ne!(r.get(dpp::at(1, dpp::DPP_CONTROL)) & dpp::DPP_CLOCK_ENABLE, 0);
    assert_eq!(r.get(dpp::at(1, dpp::RECOUT_SIZE)), 2560 | (1600 << 16));
    assert_eq!(r.get(dpp::at(1, dpp::MPC_SIZE)), 2560 | (1600 << 16));
    assert_eq!(r.get(dpp::at(1, dpp::CM_CONTROL)) & dpp::CM_BYPASS, dpp::CM_BYPASS);

    // MPC MPCC -> OPP & out mux
    assert_eq!(r.get(mpc::mpcc(SEG3_GUESS, 1, mpc::TOP_SEL)), 1);
    assert_eq!(r.get(mpc::mpcc(SEG3_GUESS, 1, mpc::OPP_ID)), 1);
    assert_eq!(r.get(mpc::mpcc(SEG3_GUESS, 1, mpc::CONTROL)) & mpc::MODE, mpc::BLEND_MODE_TOP_LAYER_ONLY);
    assert_eq!(r.get(mpc::out_mux(SEG3_GUESS, 1)), 1);
}

#[test]
fn dcn35_flip_pipes_and_validation_checks() {
    let dcn35 = identify(0x1002, 0x1586).unwrap();
    let dcn21 = identify(0x1002, 0x1638).unwrap();
    let mut r = Dcn::new();

    // Non-DCN35 rejected cleanly
    let bad_cfg = scanout::PlaneScanout {
        pipe: 0,
        otg: 0,
        opp: 0,
        seg3: SEG3_GUESS,
        address: 0x1000,
        pitch_px: 1920,
        width: 1920,
        height: 1080,
    };
    assert_eq!(scanout::program_plane_scanout(&mut r, &dcn21, &bad_cfg), Err(Error::NotSupported));

    // Unaligned address rejected
    let unaligned = scanout::PlaneScanout { address: 0x1004, ..bad_cfg };
    assert_eq!(scanout::program_plane_scanout(&mut r, &dcn35, &unaligned), Err(Error::BadArgument));

    // Multi-pipe ODM flip updates both pipes and clears pending once bit drops
    scanout::flip_pipes(&mut r, &dcn35, 0, &[Some(0), Some(1)], 0x0002_0000_0000).unwrap();
    assert_eq!(r.get(regs::hubp(0, regs::HUBPREQ_PRIMARY_SURFACE_ADDRESS_HIGH)), 2);
    assert_eq!(r.get(regs::hubp(1, regs::HUBPREQ_PRIMARY_SURFACE_ADDRESS_HIGH)), 2);

    // Flip errors (wrong ASIC or unaligned address) return Err cleanly and preserve previous buffer addresses
    assert_eq!(
        scanout::flip_pipes(&mut r, &dcn21, 0, &[Some(0), Some(1)], 0x0003_0000_0000),
        Err(Error::NotSupported)
    );
    assert_eq!(
        scanout::flip_pipes(&mut r, &dcn35, 0, &[Some(0), Some(1)], 0x0003_0000_0004),
        Err(Error::BadArgument)
    );
    assert_eq!(r.get(regs::hubp(0, regs::HUBPREQ_PRIMARY_SURFACE_ADDRESS_HIGH)), 2);
    assert_eq!(r.get(regs::hubp(1, regs::HUBPREQ_PRIMARY_SURFACE_ADDRESS_HIGH)), 2);
    assert!(!scanout::any_flip_pending(&mut r, &[Some(0), Some(1)]));
    r.write(regs::hubp(1, regs::HUBPREQ_FLIP_CONTROL), regs::SURFACE_FLIP_PENDING);
    assert!(scanout::any_flip_pending(&mut r, &[Some(0), Some(1)]));

    // OTG status snapshot
    let late = regs::otg_late(dcn35.layout);
    r.write(otg::at(0, late.control), otg::MASTER_EN);
    r.write(otg::at(0, late.frame_count), 42);
    assert_eq!(scanout::otg_status(&mut r, &dcn35, 0), (true, 42));
}
