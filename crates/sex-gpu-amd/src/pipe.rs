// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The front end of one DCN 3.5.1 pipe (slice A5d): HUBP fetching a linear
//! ARGB8888 surface, DPP with every colour stage in bypass, one MPCC per OPP
//! (no blending), the MPC output CSC and the OPP's FMT dynamic expansion.
//!
//! The order is amdgpu's `dcn20_program_pipe` for a newly enabled pipe on
//! DCN 3.5.1 (`dcn351_init.c` hooks): `dcn35_enable_plane`, then
//! `dcn20_update_dchubp_dpp` (DPP DTO, VTG select, `hubp3_setup`,
//! `hubp2_setup_interdependent`, `dpp3_cnv_setup`,
//! `dpp35_program_bias_and_scale_fcnv`, `dcn20_update_mpcc`,
//! `dpp1_dscl_set_scaler_manual_scale`, `min_set_viewport`, gamut remap,
//! `dcn20_program_output_csc`, `hubp35_program_surface_config`,
//! `hubp3_program_surface_flip_and_addr`, `hubp2_set_blank`), then the HDR
//! multiplier, `dcn32_set_input_transfer_func`, `dcn32_set_output_transfer_func`
//! and `opp1_set_dyn_expansion`. The OTG is held locked meanwhile
//! (`dcn20_pipe_control_lock`) so it all latches on one vupdate.
//!
//! What DML would compute is not computed here. The request/deadline/TTU
//! registers and the HUBP address-config fields are copied from a pipe
//! firmware lit ([`Template`], ledger G1); the per-pipe DPP clock runs at the
//! full DPPCLK (`dccg35_update_dpp_dto` with the request equal to the
//! reference, ledger G3); the DET is left as firmware allocated it, and a pipe
//! without one is refused.

use crate::atom::Host;
use crate::dcn35::{dpp, dppclk, fmt, get, hubp, mpc, opp, set, update};
use crate::regs::{CURSOR_CONTROL, hubp as hubp_reg};
use crate::Error;

/// A rectangle in surface (viewport) or OTG (recout) pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect { pub x: u32, pub y: u32, pub width: u32, pub height: u32 }

/// One pipe of a head: which HUBP/DPP/MPCC (one index for all three, as DC
/// assigns them), which OTG and OPP it feeds, and what it scans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane {
    pub pipe: u32,
    pub otg: u32,
    pub opp: u32,
    /// Linear ARGB8888 surface: 256-byte aligned address, pitch in pixels.
    pub address: u64,
    pub pitch_px: u32,
    /// The part of the surface this pipe fetches.
    pub viewport: Rect,
    /// The OPP's active area (the ODM slice width and the active height).
    pub mpc_width: u32,
    pub mpc_height: u32,
}

/// Output stream properties the front end needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Output {
    /// Limited-range RGB (amdgpu picks COLOR_SPACE_SRGB_LIMITED for HDMI CTA modes).
    pub limited: bool,
    /// HDMI or DP (not eDP): FMT dynamic expansion is enabled.
    pub expand: bool,
    /// Stream bits per colour (8, 10 or 12).
    pub bpc: u32,
    /// `pipe_dest` inputs of `hubp2_vready_at_or_After_vsync`.
    pub vstartup: u32,
    pub vready_offset: u32,
    pub vupdate_width: u32,
    pub vupdate_offset: u32,
    pub htotal: u32,
    pub vblank_end: u32,
}

/// DML-derived HUBP registers, copied from a pipe firmware programmed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Template {
    pub det_plane1_base: u32,
    pub rq: [u32; RQ.len()],
    pub deadline: [u32; DEADLINE.len()],
    pub interdependent: [u32; INTERDEPENDENT.len()],
    pub addr_config: u32,
    pub unbounded: bool,
}

/// `hubp21_program_requestor` after HUBPRET_CONTROL, in its order.
pub const RQ: [u32; 3] = [hubp::DCN_EXPANSION_MODE, hubp::REQ_SIZE_CONFIG, hubp::REQ_SIZE_CONFIG_C];
/// `hubp2_program_deadline` then `hubp3_program_deadline`'s DMDATA line, in their order.
pub const DEADLINE: [u32; 22] = [
    hubp::BLANK_OFFSET_0, hubp::BLANK_OFFSET_1, hubp::DST_DIMENSIONS, hubp::DST_AFTER_SCALER, hubp::REF_FREQ_TO_PIX_FREQ,
    hubp::VBLANK_PARAMETERS_1, hubp::NOM_PARAMETERS_0, hubp::NOM_PARAMETERS_1, hubp::NOM_PARAMETERS_4, hubp::NOM_PARAMETERS_5,
    hubp::PER_LINE_DELIVERY, hubp::VBLANK_PARAMETERS_2, hubp::NOM_PARAMETERS_2, hubp::NOM_PARAMETERS_3, hubp::NOM_PARAMETERS_6,
    hubp::NOM_PARAMETERS_7, hubp::DCN_TTU_QOS_WM, hubp::DCN_SURF0_TTU_CNTL0, hubp::DCN_SURF1_TTU_CNTL0, hubp::DCN_CUR0_TTU_CNTL0,
    hubp::FLIP_PARAMETERS_1, hubp::DCN_DMDATA_VM_CNTL,
];
/// `hubp2_setup_interdependent`, in its order.
pub const INTERDEPENDENT: [u32; 13] = [
    hubp::PREFETCH_SETTINGS, hubp::PREFETCH_SETTINGS_C, hubp::VBLANK_PARAMETERS_0, hubp::FLIP_PARAMETERS_0,
    hubp::VBLANK_PARAMETERS_3, hubp::VBLANK_PARAMETERS_4, hubp::FLIP_PARAMETERS_2, hubp::PER_LINE_DELIVERY_PRE,
    hubp::DCN_SURF0_TTU_CNTL1, hubp::DCN_SURF1_TTU_CNTL1, hubp::DCN_CUR0_TTU_CNTL1, hubp::DCN_CUR1_TTU_CNTL1,
    hubp::DCN_GLOBAL_TTU_CNTL,
];
/// HUBP_UNBOUNDED_REQ_MODE (DCHUBP_CNTL bit 10) and CURSOR_REQ_MODE (CURSOR_CONTROL bit 2).
pub const UNBOUNDED_REQ_MODE: u32 = 1 << 10;
pub const CURSOR_REQ_MODE: u32 = 1 << 2;

impl Template {
    /// Read what DML put into pipe `p` (a pipe firmware lit).
    pub fn read(m: &mut impl crate::Mmio, p: u32) -> Template {
        let mut t = Template {
            det_plane1_base: get(m.read(hubp::at(p, hubp::HUBPRET_CONTROL)), hubp::DET_BUF_PLANE1_BASE_ADDRESS),
            addr_config: m.read(hubp::at(p, hubp::ADDR_CONFIG)),
            unbounded: m.read(hubp::at(p, hubp::DCHUBP_CNTL)) & UNBOUNDED_REQ_MODE != 0,
            ..Template::default()
        };
        for (v, &r) in t.rq.iter_mut().zip(RQ.iter()) { *v = m.read(hubp::at(p, r)); }
        for (v, &r) in t.deadline.iter_mut().zip(DEADLINE.iter()) { *v = m.read(hubp::at(p, r)); }
        for (v, &r) in t.interdependent.iter_mut().zip(INTERDEPENDENT.iter()) { *v = m.read(hubp::at(p, r)); }
        t
    }
}

/// The DET firmware gave pipe `p` (DCHUBBUB_DETn_CTRL.DETn_SIZE, in segments).
pub fn det_size(m: &mut impl crate::Mmio, p: u32) -> u32 { get(m.read(dppclk::det_ctrl(p)), dppclk::DET_SIZE) }

/// `MPC_OUT_CSC` coefficient sets (`dcn10_cm_common` default tables, format A):
/// C11..C34 in register order.
pub const OCSC_SRGB: [u32; 12] = [0x2000, 0, 0, 0, 0, 0x2000, 0, 0, 0, 0, 0x2000, 0];
pub const OCSC_SRGB_LIMITED: [u32; 12] = [0x1B67, 0, 0, 0x201, 0, 0x1B67, 0, 0x201, 0, 0, 0x1B67, 0x201];

/// The whole front-end bring-up of one pipe. `seg3` is the MPC segment base.
pub fn program<H: Host>(m: &mut H, seg3: u32, p: &Plane, out: &Output, tpl: &Template) -> Result<(), Error> {
    if p.address & 0xFF != 0 || p.address >> 48 != 0 || p.pitch_px == 0 || p.viewport.width == 0 || p.viewport.height == 0 {
        return Err(Error::BadArgument);
    }
    if det_size(m, p.pipe) == 0 { return Err(Error::NotSupported); }
    let h = |r| hubp::at(p.pipe, r);
    let d = |r| dpp::at(p.pipe, r);
    let i = p.pipe;

    // dcn35_enable_plane
    update(m, h(hubp::CLK_CNTL), &[(hubp::CLOCK_ENABLE, 1)]);
    m.write(h(hubp::HUBPREQ_DEBUG), 1 << 26);
    update(m, h(hubp::DCHUBP_CNTL), &[(hubp::TTU_DISABLE, 0)]);
    update(m, h(hubp::CLK_CNTL), &[(hubp::FGCG_REP_DIS, 0)]);
    update(m, d(dpp::DPP_CONTROL), &[(dpp::DPP_CLOCK_ENABLE, 1)]);
    update(m, opp::at(p.opp, opp::OPP_PIPE_CONTROL), &[(opp::OPP_PIPE_CLOCK_EN, 1)]);

    // dcn20_update_dchubp_dpp
    update(m, d(dpp::DPP_CONTROL), &[(dpp::DPP_CLOCK_ENABLE, 1)]);
    dpp_dto_full_rate(m, i);
    update(m, h(hubp::DCHUBP_CNTL), &[(hubp::VTG_SEL, p.otg)]);
    // hubp3_setup: vready, requestor, deadline
    m.write(h(hubp::HUBPREQ_DEBUG_DB), 1 << 8);
    let vready = if out.htotal != 0 {
        let lead = (out.vready_offset + out.vupdate_width + out.vupdate_offset) / out.htotal;
        (out.vstartup.wrapping_sub(lead) <= out.vblank_end) as u32
    } else { 0 };
    update(m, h(hubp::DCHUBP_CNTL), &[(hubp::VREADY_AT_OR_AFTER_VSYNC, vready)]);
    update(m, h(hubp::HUBPRET_CONTROL), &[(hubp::DET_BUF_PLANE1_BASE_ADDRESS, tpl.det_plane1_base)]);
    for (&r, &v) in RQ.iter().zip(tpl.rq.iter()) { m.write(h(r), v); }
    for (&r, &v) in DEADLINE.iter().zip(tpl.deadline.iter()) { m.write(h(r), v); }
    // hubp31_set_unbounded_requesting
    update(m, h(hubp::DCHUBP_CNTL), &[(UNBOUNDED_REQ_MODE, tpl.unbounded as u32)]);
    update(m, hubp_reg(i, CURSOR_CONTROL), &[(CURSOR_REQ_MODE, 1)]);
    for (&r, &v) in INTERDEPENDENT.iter().zip(tpl.interdependent.iter()) { m.write(h(r), v); }

    // dpp3_cnv_setup (ARGB8888, sRGB, no input CSC)
    set(m, d(dpp::FORMAT_CONTROL), &[(dpp::CNVC_BYPASS, 0), (dpp::FORMAT_EXPANSION_MODE, dpp::EXPANSION_MODE_ZERO)]);
    for (f, v) in [(dpp::FORMAT_CNV16, 0), (dpp::CNVC_BYPASS_MSB_ALIGN, 0), (dpp::CLAMP_POSITIVE, 0), (dpp::CLAMP_POSITIVE_C, 0),
        (dpp::FORMAT_CROSSBAR_R, 0), (dpp::FORMAT_CROSSBAR_G, 1), (dpp::FORMAT_CROSSBAR_B, 2)] {
        update(m, d(dpp::FORMAT_CONTROL), &[(f, v)]);
    }
    set(m, d(dpp::CNVC_SURFACE_PIXEL_FORMAT), &[(dpp::CNVC_PIXEL_FORMAT, hubp::PIXEL_FORMAT_ARGB8888), (dpp::CNVC_ALPHA_PLANE_ENABLE, 0)]);
    update(m, d(dpp::FORMAT_CONTROL), &[(dpp::ALPHA_EN, 1)]);
    set(m, d(dpp::PRE_DEALPHA), &[(dpp::PRE_EN, 0), (dpp::PRE_ABLND_EN, 0)]);
    set(m, d(dpp::PRE_REALPHA), &[(dpp::PRE_EN, 0), (dpp::PRE_ABLND_EN, 0)]);
    set(m, d(dpp::CM_POST_CSC_CONTROL), &[(dpp::MODE2, 0)]);
    // dpp35_program_bias_and_scale_fcnv (no bias/scale from the plane)
    for k in 0..3 { set(m, d(dpp::FCNV_FP_BIAS_R + k), &[(dpp::FCNV, 0)]); }
    for k in 0..3 { set(m, d(dpp::FCNV_FP_SCALE_R + k), &[(dpp::FCNV, dpp::FCNV_SCALE_ONE)]); }

    // dcn20_update_mpcc -> mpc1_insert_plane at the bottom of an empty tree
    let c = |r| mpc::mpcc(seg3, i, r);
    set(m, c(mpc::BOT_SEL), &[(mpc::SEL, 0xF)]);
    update(m, c(mpc::CONTROL), &[(mpc::MODE, mpc::BLEND_MODE_TOP_LAYER_ONLY)]);
    set(m, c(mpc::TOP_SEL), &[(mpc::SEL, i)]);
    set(m, c(mpc::OPP_ID), &[(mpc::SEL, p.opp)]);
    set(m, c(mpc::UPDATE_LOCK_SEL), &[(mpc::SEL, p.opp)]);
    update(m, mpc::out_mux(seg3, p.opp), &[(mpc::OUT_MUX, i)]);
    // mpc2_update_blending: global alpha 0xff, gain 0xff, BG 4 bpc, unity gains
    update(m, c(mpc::CONTROL), &[(mpc::ALPHA_BLND_MODE, mpc::ALPHA_GLOBAL), (mpc::ALPHA_MULTIPLIED_MODE, 0),
        (mpc::BLND_ACTIVE_OVERLAP_ONLY, 0), (mpc::GLOBAL_ALPHA, 0xFF), (mpc::GLOBAL_GAIN, 0xFF), (mpc::BG_BPC, 4), (mpc::BOT_GAIN_MODE, 0)]);
    for r in [mpc::TOP_GAIN, mpc::BOT_GAIN_INSIDE, mpc::BOT_GAIN_OUTSIDE] { set(m, c(r), &[(mpc::GAIN, 0x1F000)]); }
    // dcn10_update_visual_confirm_color -> mpc1_set_bg_color (visual confirm off: black)
    for r in [mpc::BG_R_CR, mpc::BG_G_Y, mpc::BG_B_CB] { set(m, c(r), &[(mpc::BG, 0)]); }

    // dpp1_dscl_set_scaler_manual_scale, 1:1 (DSCL_MODE_SCALING_444_BYPASS)
    update(m, d(dpp::DSCL_MEM_PWR_CTRL), &[(dpp::LUT_MEM_PWR_FORCE, 0)]);
    wait(m, d(dpp::DSCL_MEM_PWR_STATUS), dpp::LUT_MEM_PWR_STATE, 0, 1, 5);
    set(m, d(dpp::DSCL_AUTOCAL), &[(dpp::AUTOCAL_MODE, 0), (dpp::AUTOCAL_NUM_PIPE, 0), (dpp::AUTOCAL_PIPE_ID, 0)]);
    set(m, d(dpp::DSCL_CONTROL), &[(dpp::SCL_BOUNDARY_MODE, 0)]);
    set(m, d(dpp::RECOUT_START), &[(dpp::RECOUT_START_X, 0), (dpp::RECOUT_START_Y, 0)]);
    set(m, d(dpp::RECOUT_SIZE), &[(dpp::SIZE_W, p.mpc_width), (dpp::SIZE_H, p.mpc_height)]);
    set(m, d(dpp::MPC_SIZE), &[(dpp::SIZE_W, p.mpc_width), (dpp::SIZE_H, p.mpc_height)]);
    update(m, d(dpp::SCL_MODE), &[(dpp::DSCL_MODE, 0)]);
    set(m, d(dpp::LB_DATA_FORMAT), &[(dpp::INTERLEAVE_EN, 0), (dpp::LB_DATA_FORMAT_ALPHA_EN, 0)]);
    set(m, d(dpp::LB_MEMORY_CTRL), &[(dpp::MEMORY_CONFIG, 0), (dpp::LB_MAX_PARTITIONS, dpp::MAX_LB_PARTITIONS)]);

    // min_set_viewport (4:4:4: chroma viewport = luma viewport)
    let vp = p.viewport;
    for (start, dim) in [(hubp::PRI_VIEWPORT_START, hubp::PRI_VIEWPORT_DIMENSION), (hubp::SEC_VIEWPORT_START, hubp::SEC_VIEWPORT_DIMENSION),
        (hubp::PRI_VIEWPORT_START_C, hubp::PRI_VIEWPORT_DIMENSION_C), (hubp::SEC_VIEWPORT_START_C, hubp::SEC_VIEWPORT_DIMENSION_C)] {
        set(m, h(dim), &[(hubp::VP_LO, vp.width), (hubp::VP_HI, vp.height)]);
        set(m, h(start), &[(hubp::VP_LO, vp.x), (hubp::VP_HI, vp.y)]);
    }

    // dcn30_program_gamut_remap: DPP then MPCC remap in bypass
    set(m, d(dpp::CM_GAMUT_REMAP_CONTROL), &[(dpp::MODE2, 0)]);
    set(m, mpc::ogam(seg3, i, mpc::GAMUT_REMAP_MODE), &[(mpc::MODE2, 0)]);
    // dcn20_program_output_csc -> mpc3_power_on_ogam_lut, mpc3_set_ocsc_default (COEF_A)
    update(m, c(mpc::MEM_PWR_CTRL), &[(mpc::OGAM_MEM_PWR_DIS, 1)]);
    wait(m, c(mpc::MEM_PWR_CTRL), mpc::OGAM_MEM_PWR_STATE, 0, 10, 10);
    m.write(mpc::ocsc_coef_format(seg3), 0);
    set(m, mpc::ocsc_mode(seg3, p.opp), &[(mpc::OCSC_MODE, mpc::OCSC_COEF_A)]);
    let k = if out.limited { &OCSC_SRGB_LIMITED } else { &OCSC_SRGB };
    for j in 0..6 {
        set(m, mpc::ocsc_a(seg3, p.opp, j as u32), &[(mpc::C_LO, k[2 * j]), (mpc::C_HI, k[2 * j + 1])]);
    }

    // hubp35_program_surface_config (linear, no DCC, no rotation)
    update(m, h(hubp::SURFACE_CONTROL), &[(hubp::PRIMARY_SURFACE_DCC_EN, 0), (hubp::PRIMARY_SURFACE_DCC_IND_BLK, 0),
        (hubp::PRIMARY_SURFACE_DCC_IND_BLK_C, 0), (hubp::SECONDARY_SURFACE_DCC_EN, 0), (hubp::SECONDARY_SURFACE_DCC_IND_BLK, 0),
        (hubp::SECONDARY_SURFACE_DCC_IND_BLK_C, 0)]);
    let a = tpl.addr_config;
    update(m, h(hubp::ADDR_CONFIG), &[(hubp::NUM_PIPES, get(a, hubp::NUM_PIPES)), (hubp::PIPE_INTERLEAVE, get(a, hubp::PIPE_INTERLEAVE)),
        (hubp::MAX_COMPRESSED_FRAGS, get(a, hubp::MAX_COMPRESSED_FRAGS)), (hubp::NUM_PKRS, get(a, hubp::NUM_PKRS))]);
    update(m, h(hubp::TILING_CONFIG), &[(hubp::SW_MODE, 0), (hubp::META_LINEAR, 0), (hubp::PIPE_ALIGNED, 0)]);
    update(m, h(hubp::SURFACE_PITCH), &[(hubp::PITCH, p.pitch_px - 1), (hubp::META_PITCH, 0)]);
    update(m, h(hubp::SURFACE_CONFIG), &[(hubp::ROTATION_ANGLE, 0), (hubp::H_MIRROR_EN, 0)]);
    update(m, h(hubp::HUBPRET_CONTROL), &[(hubp::CROSSBAR_SRC_Y_G, 1), (hubp::CROSSBAR_SRC_CB_B, 2), (hubp::CROSSBAR_SRC_CR_R, 3)]);
    update(m, h(hubp::SURFACE_CONFIG), &[(hubp::SURFACE_PIXEL_FORMAT, hubp::PIXEL_FORMAT_ARGB8888)]);

    // hubp3_program_surface_flip_and_addr (vsync flip, VMID 0, not TMZ)
    program_address(m, i, p.address);
    // hubp2_set_blank(false)
    update(m, h(hubp::DCHUBP_CNTL), &[(hubp::BLANK_EN, 0), (hubp::TTU_DISABLE, 0)]);

    // dcn10_set_hdr_multiplier (1.0)
    update(m, d(CM_HDR_MULT_COEF), &[(dpp::FCNV, dpp::FCNV_SCALE_ONE)]);
    // dcn32_set_input_transfer_func, linear input: pre-degamma off, GAMCOR off, MCM LUTs off
    set(m, d(dpp::PRE_DEGAM), &[(dpp::PRE_DEGAM_MODE, 0), (dpp::PRE_DEGAM_SELECT, 0)]);
    update(m, d(dpp::CM_CONTROL), &[(dpp::CM_BYPASS, 0)]);
    set(m, d(dpp::CM_GAMCOR_CONTROL), &[(dpp::MODE2, 0)]);
    set(m, mpc::mcm(seg3, i, mpc::MCM_1DLUT_CONTROL), &[(mpc::MODE2, 0)]);
    m.write(mpc::mcm(seg3, i, mpc::MCM_MEM_PWR_CTRL), 0);
    set(m, mpc::mcm(seg3, i, mpc::MCM_SHAPER_CONTROL), &[(mpc::MODE2, 0)]);
    update(m, c(mpc::MOVABLE_CM_LOCATION_CONTROL), &[(mpc::MOVABLE_CM_LOCATION_CNTL, 0)]);
    update(m, mpc::mcm(seg3, i, mpc::MCM_3DLUT_MODE), &[(mpc::MODE2, 0), (mpc::MCM_3DLUT_SIZE, 1)]);
    // dcn32_set_output_transfer_func, no regamma: OGAM off
    set(m, mpc::ogam(seg3, i, mpc::OGAM_CONTROL), &[(mpc::MODE2, 0)]);

    // opp1_set_dyn_expansion
    let x = fmt::at(p.opp, fmt::DYNAMIC_EXP_CNTL);
    update(m, x, &[(fmt::DYNAMIC_EXP_EN, 0), (fmt::DYNAMIC_EXP_MODE, 0)]);
    if out.expand {
        match out.bpc {
            8 => update(m, x, &[(fmt::DYNAMIC_EXP_EN, 1), (fmt::DYNAMIC_EXP_MODE, 1)]),
            10 | 12 => update(m, x, &[(fmt::DYNAMIC_EXP_EN, 1), (fmt::DYNAMIC_EXP_MODE, 0)]),
            _ => {}
        }
    }
    Ok(())
}

/// CM_HDR_MULT_COEF (DPP, after CM_MEM_PWR_CTRL's neighbours).
pub const CM_HDR_MULT_COEF: u32 = 0xD87;

/// `hubp3_program_surface_flip_and_addr` for a linear graphics surface.
pub fn program_address(m: &mut impl crate::Mmio, i: u32, address: u64) {
    let h = |r| hubp::at(i, r);
    update(m, h(hubp::FLIP_CONTROL), &[(hubp::SURFACE_FLIP_TYPE, 0)]);
    update(m, h(hubp::VMID_SETTINGS_0), &[(hubp::VMID, 0)]);
    update(m, h(hubp::FLIP_CONTROL), &[(hubp::FLIP_MODE_FOR_STEREOSYNC, 0)]);
    update(m, h(hubp::FLIP_CONTROL), &[(hubp::FLIP_IN_STEREOSYNC, 0)]);
    if address == 0 { return; }
    update(m, h(hubp::SURFACE_CONTROL), &[(hubp::PRIMARY_SURFACE_TMZ, 0), (hubp::PRIMARY_META_SURFACE_TMZ, 0)]);
    set(m, h(hubp::PRIMARY_SURFACE_ADDRESS_HIGH), &[(hubp::ADDRESS_HIGH, (address >> 32) as u32)]);
    m.write(h(hubp::PRIMARY_SURFACE_ADDRESS), address as u32);
}

/// `dccg35_update_dpp_dto` with the requested DPP clock equal to the
/// reference: phase = modulo = 0xFF (full DPPCLK), root gate held off.
pub fn dpp_dto_full_rate<H: Host>(m: &mut H, i: u32) {
    update(m, dppclk::GATE_DISABLE_CNTL6, &[(dppclk::root_gate_disable(i), 1)]);
    m.delay_us(10);
    set(m, dppclk::dto_param(i), &[(dppclk::DTO_PHASE, 0xFF), (dppclk::DTO_MODULO, 0xFF)]);
    update(m, dppclk::CTRL, &[(dppclk::en(i), 1)]);
    m.delay_us(10);
}

/// `generic_reg_wait`: up to `tries` reads, `delay_us` apart. Like amdgpu a
/// timeout is not fatal (it logs and goes on).
fn wait<H: Host>(m: &mut H, reg: u32, mask: u32, want: u32, delay_us: u32, tries: u32) -> bool {
    for _ in 0..tries {
        if m.read(reg) & mask == want { return true; }
        m.delay_us(delay_us);
    }
    false
}
