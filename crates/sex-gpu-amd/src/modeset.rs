// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! A DCN 3.5 modeset driven by the VBIOS command tables (slice A5c).
//!
//! From a head firmware lit (or a dark one) and a requested timing to a
//! programmed back end, in the order amdgpu's DC uses on DCN 3.5.1
//! (`dcn351_init.c` names the hooks):
//!
//! * teardown, `dcn20_reset_back_end_for_pipe` -> `link_set_dpms_off`:
//!   `dce110_blank_stream` (eDP backlight off, `enc1_stream_encoder_dp_blank`,
//!   eDP T9), then for eDP `dce110_disable_stream` before `disable_link`
//!   (plain DP the other way round), then `optc35_disable_crtc`,
//!   `optc1_enable_optc_clock(false)`, `optc32_set_odm_bypass`;
//! * enable, `dce110_apply_single_controller_ctx_to_hw` ->
//!   `dcn20_enable_stream_timing` (pixel rate divider, ODM combine, OPTC clock,
//!   `dcn31_program_pix_clk`, `optc1_program_timing`, OPP clock, DPG black,
//!   `optc35_enable_crtc`, one frame, DRR off, static screen), DIG -> OTG, then
//!   `link_set_dpms_on`: pre (link encoder setup, OTG output mux, stream
//!   attributes), `enable_link_dp` (eDP power on and HPD, link training with
//!   DC's retries) or `enable_link_hdmi` (TMDS PHY), post (`dcn20_enable_stream`,
//!   `dcn32_unblank_stream`, eDP backlight on, HDMI AV unmute).
//!
//! PHY and panel power go through DIG1TransmitterControl, HDMI stream setup
//! through DIGxEncoderControl and the HDMI PLL through SetPixelClock, run by
//! [`cmdtable::Bios`]; everything else is register writes from [`dcn35`].
//! DPCD goes through [`Aux`]; [`Engine`] is the DCN AUX engine.
//!
//! The front end (HUBP/DPP/MPC/OPP) is [`crate::pipe`], driven by
//! [`crate::wire`]; HDMI info frames and SCDC come with [`enable_with`] (slice
//! A5d). What this does not do (each one named in the ledgers): MPC output
//! rate control, FMT dither/clamp, DRR, audio, DSC and FEC, ASSR, source OUI,
//! clock manager requests (DISPCLK/DPPCLK come from firmware), DMUB (LVTMA
//! power sequencing, PSR, panel state queries), HDMI teardown.

use crate::atom::Host;
use crate::cmdtable::{action, Bios, CmdError, Depth, EncoderSetup, PixelClock, Pll, Signal, Transmitter};
use crate::dcn35::{dccg, dig, get, odm, opp, otg, set, update, vtg};
use crate::training::{self, dpcd, Lane, LinkSettings, Outcome, Pattern, SinkCaps};
use crate::infoframe::{self, HdmiSink, Packet};
use crate::{ddc, hpd, Error, Mmio};

/// A CRTC timing (DC's `dc_crtc_timing`, progressive, no borders, RGB 4:4:4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timing {
    pub pixel_khz: u32,
    pub h_active: u32, pub h_front: u32, pub h_sync: u32, pub h_back: u32,
    pub v_active: u32, pub v_front: u32, pub v_sync: u32, pub v_back: u32,
    pub hsync_positive: bool, pub vsync_positive: bool,
    pub depth: Depth,
}
impl Timing {
    pub fn h_total(&self) -> u32 { self.h_active + self.h_front + self.h_sync + self.h_back }
    pub fn v_total(&self) -> u32 { self.v_active + self.v_front + self.v_sync + self.v_back }
    pub fn pixel_100hz(&self) -> u32 { self.pixel_khz * 10 }
    /// Refresh rate in mHz.
    pub fn refresh_mhz(&self) -> u32 { ((self.pixel_khz as u64 * 1_000_000) / (self.h_total() as u64 * self.v_total() as u64).max(1)) as u32 }
    /// `is_h_timing_divisible_by_2` (dc_resource.c): total, blank start/end and sync width even.
    pub fn h_divisible_by_2(&self) -> bool {
        let start = self.h_total() - self.h_front;
        let end = start - self.h_active;
        self.h_total() % 2 == 0 && start % 2 == 0 && end % 2 == 0 && self.h_sync % 2 == 0
    }
    /// `apply_front_porch_workaround` (progressive: at least one line).
    fn v_front_patched(&self) -> u32 { self.v_front.max(1) }
}

/// The OTG's global sync (DC's `pipe_dlg_param`), which DML computes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlobalSync { pub vready_offset: u32, pub vstartup_start: u32, pub vupdate_offset: u32, pub vupdate_width: u32 }

/// Read the global sync firmware programmed (for a head it lit).
pub fn read_global_sync(m: &mut impl Mmio, otg_inst: u32) -> GlobalSync {
    let vs = m.read(otg::at(otg_inst, otg::VSTARTUP_PARAM));
    let vu = m.read(otg::at(otg_inst, otg::VUPDATE_PARAM));
    let vr = m.read(otg::at(otg_inst, otg::VREADY_PARAM));
    GlobalSync { vstartup_start: get(vs, otg::VSTARTUP_START), vupdate_offset: get(vu, otg::VUPDATE_OFFSET),
        vupdate_width: get(vu, otg::VUPDATE_WIDTH), vready_offset: get(vr, otg::VREADY_OFFSET) }
}

/// One display path: the pipe resources and the connector they drive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub otg: u32,
    /// OPP instances, one per ODM segment (`opp_count` of them are used).
    pub opps: [u32; 2],
    pub opp_count: u32,
    /// DIG front end (stream encoder, `engine_id`).
    pub dig: u32,
    /// UNIPHY index: the transmitter, the link encoder (DIG back end) and the
    /// combo PHY PLL DC pairs with it (`find_matching_pll`).
    pub phy: u32,
    /// HPD source, 0-based.
    pub hpd: Option<u8>,
    /// DC connector id (`Connector::dc_id`).
    pub connector: u8,
    /// VBIOS encoder object id byte (0x1E, 0x20, 0x21, 0x25 for UNIPHY A..G).
    pub encoder_object: u8,
    pub signal: Signal,
}
impl Head {
    fn edp(&self) -> bool { self.signal == Signal::Edp }
    fn opps(&self) -> &[u32] { &self.opps[..self.opp_count.clamp(1, 2) as usize] }
}

/// What the modeset knows about the eDP panel's power. DC asks DMUB
/// (`dcn31_panel_cntl`); without DMUB it is tracked here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Panel {
    pub powered: bool,
    pub backlight: bool,
    /// What is left of the 500 ms eDP needs between VDD off and on (T12).
    pub off_wait_us: u32,
    /// The power-off time is known (this code turned VDD off), so the delays
    /// since then count against T12. DC waits the whole 500 ms when it has no
    /// power-off timestamp.
    pub off_timed: bool,
}
impl Panel {
    /// Firmware lit the panel: power and backlight on.
    pub const LIT: Panel = Panel { powered: true, backlight: true, off_wait_us: 0, off_timed: false };
    /// A panel never powered here: DC waits the whole T12 (no timestamp yet).
    pub const DARK: Panel = Panel { powered: false, backlight: false, off_wait_us: EDP_T12_US, off_timed: false };
}
/// "edp requires a min of 500ms from LCDVDD off to on".
pub const EDP_T12_US: u32 = 500_000;

/// The stream that is on a head now, as far as teardown needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lit { pub head: Head, pub timing: Timing, pub link: Option<LinkSettings> }

/// Clock inputs DC's clock manager would provide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clocks {
    /// DP DTO reference (`dprefclk_khz`, or `dp_dto_source_clock_in_khz` with
    /// spread). Read from firmware's DTO modulo for a lit DP head.
    pub dprefclk_khz: u32,
}

/// A step that failed: DC's function name and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failed { pub step: &'static str, pub why: Why }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why { Register(Error), Table(CmdError), Training(Outcome), Unsupported, NoLink }

/// DPCD access. [`Engine`] drives the DCN AUX engine; tests use a simulated sink.
pub trait Aux {
    fn read<M: Mmio>(&mut self, m: &mut M, addr: u32, buf: &mut [u8]) -> Result<(), Error>;
    fn write<M: Mmio>(&mut self, m: &mut M, addr: u32, data: &[u8]) -> Result<(), Error>;
}
/// The DCN AUX engine on one channel.
pub struct Engine(pub u32);
impl Aux for Engine {
    fn read<M: Mmio>(&mut self, m: &mut M, addr: u32, buf: &mut [u8]) -> Result<(), Error> {
        for (i, c) in buf.chunks_mut(crate::aux::MAX_PAYLOAD).enumerate() { crate::aux::dpcd_read(m, self.0, addr + (i * crate::aux::MAX_PAYLOAD) as u32, c)?; }
        Ok(())
    }
    fn write<M: Mmio>(&mut self, m: &mut M, addr: u32, data: &[u8]) -> Result<(), Error> {
        for (i, c) in data.chunks(crate::aux::MAX_PAYLOAD).enumerate() { crate::aux::dpcd_write(m, self.0, addr + (i * crate::aux::MAX_PAYLOAD) as u32, c)?; }
        Ok(())
    }
}

/// What a modeset did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub link: Option<LinkSettings>,
    /// Training attempts (`perform_link_training_with_retries`).
    pub attempts: u32,
    pub outcome: Option<Outcome>,
    /// REG_WAITs that ran out; amdgpu logs those and carries on, so do we.
    pub timeouts: u32,
    /// Microseconds of delay the sequence asked for (not counting tables).
    pub delay_us: u64,
}

/// The hardware, the tables and the sink for one modeset.
pub struct Ctx<'a, 'r, 'b, H: Host, A: Aux> {
    pub m: &'a mut H,
    pub bios: &'a mut Bios<'r, 'b>,
    pub aux: &'a mut A,
    pub panel: Panel,
    pub report: Report,
}

const fn fail(step: &'static str, why: Why) -> Failed { Failed { step, why } }

impl<'a, 'r, 'b, H: Host, A: Aux> Ctx<'a, 'r, 'b, H, A> {
    pub fn new(m: &'a mut H, bios: &'a mut Bios<'r, 'b>, aux: &'a mut A, panel: Panel) -> Self {
        Ctx { m, bios, aux, panel, report: Report::default() }
    }

    fn delay(&mut self, us: u32) {
        if us == 0 { return; }
        self.m.delay_us(us);
        self.report.delay_us += us as u64;
        if self.panel.off_timed { self.panel.off_wait_us = self.panel.off_wait_us.saturating_sub(us); }
    }
    /// `generic_reg_wait`: read, compare, wait; `tries` reads at most.
    fn wait(&mut self, reg: u32, mask: u32, want: u32, delay_us: u32, tries: u32) -> bool {
        for _ in 0..tries {
            if self.m.read(reg) & mask == want { return true; }
            self.delay(delay_us);
        }
        self.report.timeouts += 1;
        false
    }
    fn tx(&mut self, step: &'static str, t: &Transmitter) -> Result<(), Failed> {
        self.bios.transmitter(self.m, t).map(|_| ()).map_err(|e| fail(step, Why::Table(e)))
    }
    fn dpcd_read(&mut self, addr: u32, buf: &mut [u8]) -> Result<(), Error> { self.aux.read(self.m, addr, buf) }
    fn dpcd_write(&mut self, addr: u32, data: &[u8]) -> Result<(), Error> { self.aux.write(self.m, addr, data) }

    // ---- DCCG ------------------------------------------------------------

    /// `dcn32_calculate_dccg_k1_k2_values` + `dccg35_set_pixel_rate_div`
    /// (written only when it changes, then the dentist handshake).
    fn set_pixel_rate_div(&mut self, h: &Head, t: &Timing) {
        let (k1, k2) = match h.signal {
            Signal::Hdmi | Signal::DviSingle | Signal::DviDual => (0, 3),
            _ => if h.opp_count == 2 || dp_dig_pixel_rate_div_policy(h, t) { (0, 1) } else { (0, 3) },
        };
        let reg = dccg::OTG_PIXEL_RATE_DIV;
        let v = self.m.read(crate::dcn35::s1(reg));
        if get(v, dccg::divk1(h.otg)) == k1 && get(v, dccg::divk2(h.otg)) == k2 { return; }
        update(self.m, crate::dcn35::s1(reg), &[(dccg::divk1(h.otg), k1), (dccg::divk2(h.otg), k2)]);
        // dccg35_wait_for_dentist_change_done
        let d = crate::dcn35::s1(dccg::DENTIST_DISPCLK_CNTL);
        let cur = self.m.read(d);
        self.m.write(d, cur);
        self.wait(d, dccg::DENTIST_DISPCLK_CHG_DONE, dccg::DENTIST_DISPCLK_CHG_DONE, 50, 2000);
    }

    /// `dcn31_program_pix_clk`.
    fn program_pix_clk(&mut self, h: &Head, t: &Timing, clocks: &Clocks) -> Result<(), Failed> {
        let cntl = dccg::per_otg(h.otg, dccg::PIXEL_RATE_CNTL);
        if h.signal.is_dp() {
            // requested_pix_clk_100hz is halved for ODM 2:1 and for the DIG
            // pixel-rate-div policy (dcn20 get_pixel_clock_parameters).
            let req_100hz = t.pixel_100hz() / if h.opp_count == 2 || dp_dig_pixel_rate_div_policy(h, t) { 2 } else { 1 };
            let (phase, modulo) = match video_optimized_rate(req_100hz / 10) {
                Some((target, mult, div)) => (target * mult, clocks.dprefclk_khz * div),
                None => (req_100hz * 100, clocks.dprefclk_khz * 1000),
            };
            self.m.write(dccg::per_otg(h.otg, dccg::DP_DTO_PHASE), phase);
            self.m.write(dccg::per_otg(h.otg, dccg::DP_DTO_MODULO), modulo);
            update(self.m, cntl, &[(dccg::DP_DTO_ENABLE, 1), (dccg::PIPE_DTO_SRC_SEL, 1)]);
        } else {
            update(self.m, cntl, &[(dccg::PIPE_DTO_SRC_SEL, 0)]);
            let pc = PixelClock { pixel_100hz: t.pixel_100hz(), pll: Pll::ComboPhy(h.phy as u8), encoder_object: h.encoder_object,
                signal: h.signal, otg: h.otg as u8, depth: t.depth, yuv420: false };
            self.bios.set_pixel_clock(self.m, &pc).map_err(|e| fail("dcn31_program_pix_clk", Why::Table(e)))?;
            // dce112_program_pixel_clk_resync: HDMI deep colour DTO, 0 at 8 bpc.
            if h.signal == Signal::Hdmi {
                let dc = match t.depth { Depth::Bpc10 => 1, Depth::Bpc12 => 2, Depth::Bpc16 => 3, _ => 0 };
                update(self.m, dccg::resync(h.phy), &[(dccg::PHYPLL_DCCG_DEEP_COLOR_CNTL, dc)]);
            }
        }
        Ok(())
    }

    /// `dccg35_enable_symclk_se` (root clock optimization symclk32_se is on for DCN 3.5.1).
    fn enable_symclk_se(&mut self, fe: u32, be: u32) {
        update(self.m, dccg::symclk(be), &[(dccg::SYMCLK_EN, 1)]);
        update(self.m, crate::dcn35::s1(dccg::GATE_DISABLE_CNTL5), &[(dccg::symclk_root_gate(be), 1)]);
        update(self.m, dccg::symclk(fe), &[(dccg::SYMCLK_FE_EN, 1), (dccg::SYMCLK_FE_SRC_SEL, be)]);
        update(self.m, crate::dcn35::s1(dccg::GATE_DISABLE_CNTL5), &[(dccg::symclk_fe_root_gate(fe), 1)]);
    }
    /// `dccg35_disable_symclk_se`: the BE clock goes off once no enabled FE uses it.
    fn disable_symclk_se(&mut self, fe: u32, be: u32) {
        update(self.m, dccg::symclk(fe), &[(dccg::SYMCLK_FE_EN, 0), (dccg::SYMCLK_FE_SRC_SEL, 0)]);
        let users = (0..5).filter(|&i| {
            let v = self.m.read(dccg::symclk(i));
            get(v, dccg::SYMCLK_FE_EN) != 0 && get(v, dccg::SYMCLK_FE_SRC_SEL) == be
        }).count();
        if users == 0 { update(self.m, dccg::symclk(be), &[(dccg::SYMCLK_EN, 0)]); }
    }

    // ---- OTG / ODM / OPP ---------------------------------------------------

    /// `optc1_enable_optc_clock`.
    fn enable_optc_clock(&mut self, otg_inst: u32, on: bool) {
        let input = odm::at(otg_inst, odm::INPUT_CLOCK_CONTROL);
        let clock = otg::at(otg_inst, otg::CLOCK_CONTROL);
        if on {
            update(self.m, input, &[(odm::INPUT_CLK_EN, 1), (odm::INPUT_CLK_GATE_DIS, 1)]);
            self.wait(input, odm::INPUT_CLK_ON, odm::INPUT_CLK_ON, 1, 1000);
            update(self.m, clock, &[(otg::CLOCK_EN, 1), (otg::CLOCK_GATE_DIS, 1)]);
            self.wait(clock, otg::CLOCK_ON, otg::CLOCK_ON, 1, 1000);
        } else {
            self.clear_underflow_if_set(otg_inst);
            update(self.m, clock, &[(otg::CLOCK_GATE_DIS, 0), (otg::CLOCK_EN, 0)]);
            update(self.m, input, &[(odm::INPUT_CLK_GATE_DIS, 0), (odm::INPUT_CLK_EN, 0)]);
        }
    }
    fn clear_underflow_if_set(&mut self, otg_inst: u32) {
        let g = odm::at(otg_inst, odm::INPUT_GLOBAL_CONTROL);
        if self.m.read(g) & odm::UNDERFLOW_OCCURRED_STATUS != 0 { update(self.m, g, &[(odm::UNDERFLOW_CLEAR, 1)]); }
    }

    /// `optc35_set_odm_combine` (two segments).
    fn set_odm_combine(&mut self, h: &Head, t: &Timing) {
        let seg = t.h_active / 2;
        let mem_count = (seg * 2).div_ceil(2048);
        let (a, b) = (h.opps[0], h.opps[1]);
        let mask = if mem_count <= 2 { 1 << (a * 2) | 1 << (b * 2) } else if mem_count <= 4 { 3 << (a * 2) | 3 << (b * 2) } else { 0x77 };
        set(self.m, odm::at(h.otg, odm::MEMORY_CONFIG), &[(odm::MEM_SEL, mask)]);
        set(self.m, odm::at(h.otg, odm::DATA_SOURCE_SELECT), &[(odm::NUM_OF_INPUT_SEGMENT, 1), (odm::SEG0_SRC_SEL, a), (odm::SEG1_SRC_SEL, b)]);
        update(self.m, odm::at(h.otg, odm::WIDTH_CONTROL), &[(odm::SEGMENT_WIDTH, seg)]);
        update(self.m, otg::at(h.otg, otg::H_TIMING_CNTL), &[(otg::H_TIMING_DIV_MODE, 1)]);
    }

    /// `optc1_program_timing` with `optc1_program_global_sync` and `optc1_set_vtg_params`.
    fn program_timing(&mut self, h: &Head, t: &Timing, gs: &GlobalSync) {
        let o = |r| otg::at(h.otg, r);
        let (ht, vt) = (t.h_total(), t.v_total());
        let vfront = t.v_front_patched();
        set(self.m, o(otg::H_TOTAL), &[(otg::LO15, ht - 1)]);
        update(self.m, o(otg::H_SYNC_A), &[(otg::LO15, 0), (otg::HI15, t.h_sync)]);
        let hbs = ht - t.h_front;
        update(self.m, o(otg::H_BLANK_START_END), &[(otg::LO15, hbs), (otg::HI15, hbs - t.h_active)]);
        update(self.m, o(otg::H_SYNC_A_CNTL), &[(otg::POL, !t.hsync_positive as u32)]);
        set(self.m, o(otg::V_TOTAL), &[(otg::LO15, vt - 1)]);
        // optc1_set_vtotal_min_max: MAX first, then MIN.
        set(self.m, o(otg::V_TOTAL_MAX), &[(otg::LO15, vt - 1)]);
        set(self.m, o(otg::V_TOTAL_MIN), &[(otg::LO15, vt - 1)]);
        update(self.m, o(otg::V_SYNC_A), &[(otg::LO15, 0), (otg::HI15, t.v_sync)]);
        let vbs = vt - vfront;
        update(self.m, o(otg::V_BLANK_START_END), &[(otg::LO15, vbs), (otg::HI15, vbs - t.v_active)]);
        update(self.m, o(otg::V_SYNC_A_CNTL), &[(otg::POL, !t.vsync_positive as u32)]);
        update(self.m, o(otg::INTERLACE_CONTROL), &[(otg::INTERLACE_ENABLE, 0)]);
        update(self.m, vtg::control(h.otg), &[(vtg::ENABLE, 0)]);
        let start_point = matches!(h.signal, Signal::DisplayPort | Signal::DpMst | Signal::Edp) as u32;
        update(self.m, o(otg::CONTROL), &[(otg::START_POINT_CNTL, start_point), (otg::FIELD_NUMBER_CNTL, 0)]);
        if gs.vstartup_start != 0 {
            set(self.m, o(otg::VSTARTUP_PARAM), &[(otg::VSTARTUP_START, gs.vstartup_start)]);
            set(self.m, o(otg::VUPDATE_PARAM), &[(otg::VUPDATE_OFFSET, gs.vupdate_offset), (otg::VUPDATE_WIDTH, gs.vupdate_width)]);
            set(self.m, o(otg::VREADY_PARAM), &[(otg::VREADY_OFFSET, gs.vready_offset)]);
        }
        // set_vtg_params with program_fp2.
        let v_init = vt - vfront;
        let blank_end = v_init - t.v_active;
        let line_start = blank_end as i64 - gs.vstartup_start as i64 + 1;
        let fp2 = if line_start < 0 { (-line_start) as u32 } else { 0 };
        update(self.m, vtg::control(h.otg), &[(vtg::FP2, fp2), (vtg::VCOUNT_INIT, v_init)]);
        update(self.m, odm::at(h.otg, odm::DATA_FORMAT_CONTROL), &[(odm::DATA_FORMAT, 0)]);
        let h_div = (h.opp_count == 2) as u32;
        update(self.m, o(otg::H_TIMING_CNTL), &[(otg::H_TIMING_DIV_MODE, h_div)]);
    }

    /// `optc35_set_drr` with no DRR range, then the static screen control
    /// (no triggers, two frames), as both enable paths do.
    fn drr_off_and_static_screen(&mut self, otg_inst: u32) {
        let o = |r| otg::at(otg_inst, r);
        update(self.m, o(otg::V_TOTAL_CONTROL), &[(otg::SET_V_TOTAL_MIN_MASK, 0), (otg::V_TOTAL_MIN_SEL, 0), (otg::V_TOTAL_MAX_SEL, 0), (otg::FORCE_LOCK_ON_EVENT, 0)]);
        set(self.m, o(otg::V_TOTAL_MAX), &[(otg::LO15, 0)]);
        set(self.m, o(otg::V_TOTAL_MIN), &[(otg::LO15, 0)]);
        self.m.write(o(otg::V_COUNT_STOP_CONTROL), otg::MAX_V_TOTAL - 1);
        self.m.write(o(otg::V_COUNT_STOP_CONTROL2), 0);
        set(self.m, o(otg::STATIC_SCREEN_CONTROL), &[(otg::STATIC_SCREEN_EVENT_MASK, 0), (otg::STATIC_SCREEN_FRAME_COUNT, 2)]);
    }

    /// `dcn20_blank_pixel_data(true)` -> `opp2_set_disp_pattern_generator`
    /// SOLID_COLOR, black (RGB full range is 0, 0, 0), on every ODM slice.
    fn blank_pixel_data(&mut self, h: &Head, t: &Timing) {
        let n = h.opps().len() as u32;
        let width = t.h_active / n;
        for (i, &p) in h.opps().iter().enumerate() {
            let r = |reg| opp::at(p, reg);
            set(self.m, r(opp::DPG_DIMENSIONS), &[(opp::DPG_ACTIVE_WIDTH, width), (opp::DPG_ACTIVE_HEIGHT, t.v_active)]);
            set(self.m, r(opp::DPG_OFFSET_SEGMENT), &[(opp::DPG_X_OFFSET, width * i as u32), (opp::DPG_SEGMENT_WIDTH, 0)]);
            for c in [opp::DPG_COLOUR_B_CB, opp::DPG_COLOUR_G_Y, opp::DPG_COLOUR_R_CR] {
                set(self.m, r(c), &[(opp::DPG_COLOUR1, 0), (opp::DPG_COLOUR0, 0)]);
            }
            update(self.m, r(opp::DPG_CONTROL), &[(opp::DPG_EN, 1), (opp::DPG_MODE, opp::MODE_HORIZONTALBARS)]);
            set(self.m, r(opp::DPG_DIMENSIONS), &[(opp::DPG_ACTIVE_WIDTH, width), (opp::DPG_ACTIVE_HEIGHT, t.v_active)]);
        }
    }

    // ---- DIG ---------------------------------------------------------------

    fn fe(&self, h: &Head, reg: u32) -> u32 { dig::at(h.dig, reg) }
    fn be(&self, h: &Head, reg: u32) -> u32 { dig::at(h.phy, reg) }

    /// `dcn35_link_encoder_setup`.
    fn link_enc_setup(&mut self, h: &Head) {
        let r = self.be(h, dig::BE_CLK_CNTL);
        update(self.m, r, &[(dig::BE_MODE, h.signal.atom_dig_mode() as u32)]);
        update(self.m, r, &[(dig::BE_CLK_EN, 1)]);
    }
    /// `dcn10_link_encoder_connect_dig_be_to_fe`.
    fn connect_be_fe(&mut self, h: &Head, connect: bool) {
        let r = self.be(h, dig::BE_CNTL);
        let mut f = get(self.m.read(r), dig::FE_SOURCE_SELECT);
        if connect { f |= 1 << h.dig } else { f &= !(1 << h.dig) }
        update(self.m, r, &[(dig::FE_SOURCE_SELECT, f)]);
    }
    /// `enc35_stream_encoder_enable` (enable only; disable does nothing).
    fn stream_enc_enable(&mut self, h: &Head) {
        let mode = match h.signal { Signal::DviSingle | Signal::DviDual => 2, Signal::Hdmi => 3, Signal::DpMst => 5, _ => 0 };
        update(self.m, self.fe(h, dig::FE_CLK_CNTL), &[(dig::FE_MODE, mode)]);
    }
    /// `enc35_reset_fifo`.
    fn reset_fifo(&mut self, h: &Head, reset: bool) {
        let f = self.fe(h, dig::FIFO_CTRL0);
        update(self.m, f, &[(dig::FIFO_RESET, reset as u32)]);
        if self.m.read(self.fe(h, dig::FE_CLK_CNTL)) & dig::FE_SYMCLK_FE_G_CLOCK_ON != 0 {
            self.wait(f, dig::FIFO_RESET_DONE, if reset { dig::FIFO_RESET_DONE } else { 0 }, 10, 5000);
        } else {
            self.delay(10);
        }
    }
    /// `enc35_enable_fifo`.
    fn enable_fifo(&mut self, h: &Head) {
        update(self.m, self.fe(h, dig::FIFO_CTRL0), &[(dig::FIFO_READ_START_LEVEL, 7)]);
        update(self.m, self.fe(h, dig::FE_CLK_CNTL), &[(dig::FE_CLK_EN, 1)]);
        update(self.m, self.fe(h, dig::FE_EN_CNTL), &[(dig::FE_ENABLE, 1)]);
        self.reset_fifo(h, true);
        self.reset_fifo(h, false);
        update(self.m, self.fe(h, dig::FIFO_CTRL0), &[(dig::FIFO_ENABLE, 1)]);
    }
    /// `enc314_enable_fifo` (DCN 3.5 has no DIG_SYMCLK_FE_ON mask, so the waits are 10 us).
    fn enable_fifo_314(&mut self, h: &Head) {
        let f = self.fe(h, dig::FIFO_CTRL0);
        update(self.m, f, &[(dig::FIFO_READ_START_LEVEL, 7)]);
        update(self.m, f, &[(dig::FIFO_RESET, 1)]);
        self.delay(10);
        update(self.m, f, &[(dig::FIFO_RESET, 0)]);
        self.delay(10);
        update(self.m, f, &[(dig::FIFO_ENABLE, 1)]);
    }
    /// `enc35_disable_fifo`.
    fn disable_fifo(&mut self, h: &Head) {
        update(self.m, self.fe(h, dig::FIFO_CTRL0), &[(dig::FIFO_ENABLE, 0)]);
        update(self.m, self.fe(h, dig::FE_EN_CNTL), &[(dig::FE_ENABLE, 0)]);
        update(self.m, self.fe(h, dig::FE_CLK_CNTL), &[(dig::FE_CLK_EN, 0)]);
    }
    /// `setup_dio_stream_encoder`.
    fn setup_stream_encoder(&mut self, h: &Head, ppc: u32) {
        self.connect_be_fe(h, true);
        self.stream_enc_enable(h);
        update(self.m, dig::mapper(h.dig), &[(dig::DIG_STREAM_LINK_TARGET, h.phy)]);
        update(self.m, self.fe(h, dig::FIFO_CTRL0), &[(dig::FIFO_OUTPUT_PIXEL_MODE, (ppc == 2) as u32)]);
        self.enable_fifo(h);
    }
    /// `reset_dio_stream_encoder`.
    fn reset_stream_encoder(&mut self, h: &Head) {
        self.disable_fifo(h);
        update(self.m, self.fe(h, dig::FIFO_CTRL0), &[(dig::FIFO_OUTPUT_PIXEL_MODE, 0)]);
        self.connect_be_fe(h, false);
    }

    /// `enc2_stream_encoder_dp_set_stream_attribute` for RGB, sRGB, no VSC.
    fn dp_set_stream_attribute(&mut self, h: &Head, t: &Timing, sst_split_sdp: bool) {
        let depth = match t.depth { Depth::Bpc6 => 0, Depth::Bpc8 => 1, Depth::Bpc10 => 2, Depth::Bpc12 => 3, Depth::Bpc16 => 4 };
        update(self.m, self.fe(h, dig::DP_PIXEL_FORMAT), &[(dig::DP_PIXEL_ENCODING, 0), (dig::DP_COMPONENT_DEPTH, depth)]);
        let misc0 = depth << 5;
        let misc1 = self.m.read(self.fe(h, dig::DP_MSA_MISC)) & !0x40 & !0x80;
        set(self.m, self.fe(h, dig::DP_MSA_COLORIMETRY), &[(dig::DP_MSA_MISC0, misc0)]);
        self.m.write(self.fe(h, dig::DP_MSA_MISC), misc1);
        let (ht, vt) = (t.h_total(), t.v_total());
        set(self.m, self.fe(h, dig::DP_MSA_TIMING_PARAM1), &[(dig::HI16, ht), (dig::LO16, vt)]);
        set(self.m, self.fe(h, dig::DP_MSA_TIMING_PARAM2), &[(dig::HI16, t.h_sync + t.h_back), (dig::LO16, vt - t.v_active - t.v_front)]);
        set(self.m, self.fe(h, dig::DP_MSA_TIMING_PARAM3), &[(dig::BIT31, !t.hsync_positive as u32), (dig::HI15, t.h_sync),
            (dig::BIT15, !t.vsync_positive as u32), (dig::LO15, t.v_sync)]);
        set(self.m, self.fe(h, dig::DP_MSA_TIMING_PARAM4), &[(dig::HI16, t.h_active), (dig::LO16, t.v_active)]);
        update(self.m, self.fe(h, dig::DP_SEC_FRAMING4), &[(dig::DP_SST_SDP_SPLITTING, sst_split_sdp as u32)]);
    }

    /// `enc35_stream_encoder_hdmi_set_stream_attribute` (VBIOS stream setup path).
    fn hdmi_set_stream_attribute(&mut self, h: &Head, t: &Timing, lte_340_scramble: bool) -> Result<(), Failed> {
        let e = EncoderSetup { dig: h.dig as u8, signal: Signal::Hdmi, audio: false, pixel_khz: t.pixel_khz, lanes: 4, depth: None };
        self.bios.encoder_setup(self.m, &e).map_err(|e| fail("enc35_stream_encoder_hdmi_set_stream_attribute", Why::Table(e)))?;
        let fe = self.fe(h, dig::FE_CNTL);
        update(self.m, fe, &[(dig::FE_CNTL_TMDS_PIXEL_ENCODING_AS_LINUX, 0)]);
        update(self.m, fe, &[(dig::FE_CNTL_TMDS_COLOR_FORMAT_AS_LINUX, 0)]);
        let hc = self.fe(h, dig::HDMI_CONTROL);
        update(self.m, hc, &[(dig::HDMI_PACKET_GEN_VERSION, 1), (dig::HDMI_KEEPOUT_MODE, 1), (dig::HDMI_DEEP_COLOR_ENABLE, 0),
            (dig::HDMI_DATA_SCRAMBLE_EN, 0), (dig::HDMI_NO_EXTRA_NULL_PACKET_FILLED, 1), (dig::HDMI_CLOCK_CHANNEL_RATE, 0)]);
        match t.depth {
            Depth::Bpc8 => update(self.m, hc, &[(dig::HDMI_DEEP_COLOR_DEPTH, 0)]),
            Depth::Bpc10 => update(self.m, hc, &[(dig::HDMI_DEEP_COLOR_DEPTH, 1), (dig::HDMI_DEEP_COLOR_ENABLE, 1)]),
            Depth::Bpc12 => update(self.m, hc, &[(dig::HDMI_DEEP_COLOR_DEPTH, 2), (dig::HDMI_DEEP_COLOR_ENABLE, 1)]),
            Depth::Bpc16 => update(self.m, hc, &[(dig::HDMI_DEEP_COLOR_DEPTH, 3), (dig::HDMI_DEEP_COLOR_ENABLE, 1)]),
            Depth::Bpc6 => {}
        }
        // HDMI_CLOCK_CHANNEL_RATE_MORE_340M
        if t.pixel_khz >= 340_000 { update(self.m, hc, &[(dig::HDMI_DATA_SCRAMBLE_EN, 1), (dig::HDMI_CLOCK_CHANNEL_RATE, 1)]); }
        else if lte_340_scramble { update(self.m, hc, &[(dig::HDMI_DATA_SCRAMBLE_EN, 1), (dig::HDMI_CLOCK_CHANNEL_RATE, 0)]); }
        update(self.m, self.fe(h, dig::HDMI_VBI_PACKET_CONTROL), &[(dig::HDMI_GC_CONT, 1), (dig::HDMI_GC_SEND, 1), (dig::HDMI_NULL_SEND, 1)]);
        Ok(())
    }

    /// `setup_dio_stream_attribute`: stereo sync, then the signal's attributes.
    fn setup_stream_attribute(&mut self, h: &Head, t: &Timing, caps: Option<&SinkCaps>, sst_split_sdp: bool, lte_340_scramble: bool) -> Result<(), Failed> {
        // enc1_stream_encoder_setup_stereo_sync (no 3D: gate on).
        update(self.m, self.fe(h, dig::FE_CNTL), &[(dig::STEREOSYNC_SELECT, h.otg), (dig::STEREOSYNC_GATE_EN, 1)]);
        let _ = caps;
        if h.signal.is_dp() { self.dp_set_stream_attribute(h, t, sst_split_sdp); Ok(()) }
        else if h.signal == Signal::Hdmi { self.hdmi_set_stream_attribute(h, t, lte_340_scramble) }
        else { Err(fail("setup_dio_stream_attribute", Why::Unsupported)) }
    }

    /// `dcn10_link_encoder_disable_output` (skipped when the BE clock is off).
    fn link_enc_disable_output(&mut self, h: &Head, signal: Signal) -> Result<(), Failed> {
        if get(self.m.read(self.be(h, dig::BE_CLK_CNTL)), dig::BE_CLK_EN) == 0 { return Ok(()); }
        self.tx("dcn10_link_encoder_disable_output", &Transmitter { action: action::DISABLE, phy: h.phy as u8, signal, lane_set: 0,
            lanes: 0, pixel_khz: 0, hpd: h.hpd, connector: h.connector })?;
        if signal.is_dp() {
            // link_encoder_disable
            set(self.m, self.be(h, dig::DP_DPHY_TRAINING_PATTERN_SEL), &[(0x3, 0)]);
            update(self.m, self.be(h, dig::DP_LINK_CNTL), &[(dig::DP_LINK_TRAINING_COMPLETE, 0)]);
            self.setup_panel_mode(h, PanelMode::Default);
        }
        Ok(())
    }
    /// `setup_panel_mode`.
    fn setup_panel_mode(&mut self, h: &Head, mode: PanelMode) {
        let r = self.be(h, dig::DP_DPHY_INTERNAL_CTRL);
        let _ = self.m.read(r);
        self.m.write(r, match mode { PanelMode::Edp => 0x1, PanelMode::Default => 0x0 });
    }

    // ---- eDP panel power ---------------------------------------------------

    /// `dce110_edp_power_control`.
    fn edp_power(&mut self, h: &Head, on: bool) -> Result<(), Failed> {
        if !h.edp() || on == self.panel.powered { return Ok(()); }
        if on { let w = self.panel.off_wait_us; self.delay(w); }
        self.tx("dce110_edp_power_control", &Transmitter { action: if on { action::POWER_ON } else { action::POWER_OFF }, phy: h.phy as u8,
            signal: Signal::None, lane_set: 0, lanes: 4, pixel_khz: 0, hpd: h.hpd, connector: h.connector })?;
        self.panel.powered = on;
        self.panel.off_wait_us = if on { 0 } else { EDP_T12_US };
        self.panel.off_timed = !on;
        Ok(())
    }
    /// `dce110_edp_wait_for_hpd_ready(power_up = true)`: 10 ms polls up to 300 ms.
    fn edp_wait_for_hpd(&mut self, h: &Head) {
        let Some(src) = h.hpd else { return };
        let mut elapsed = 0;
        while elapsed < 300 {
            if hpd::sense(self.m, src as u32) { return; }
            self.delay(10_000);
            elapsed += 10;
        }
        self.report.timeouts += 1;
    }
    /// `dce110_edp_backlight_control`.
    fn edp_backlight(&mut self, h: &Head, on: bool) -> Result<(), Failed> {
        if !h.edp() || on == self.panel.backlight { return Ok(()); }
        if on { self.edp_t7(); }
        self.tx("dce110_edp_backlight_control", &Transmitter { action: if on { action::BACKLIGHT_ON } else { action::BACKLIGHT_OFF },
            phy: h.phy as u8, signal: Signal::Edp, lane_set: 0, lanes: 4, pixel_khz: 0, hpd: h.hpd, connector: h.connector })?;
        self.panel.backlight = on;
        Ok(())
    }
    /// `edp_receiver_ready_T7`: from eDP 1.2 on, poll SINK_STATUS for receive
    /// port 0 every 25 us, for at most 50 ms.
    fn edp_t7(&mut self) {
        let mut rev = [0u8];
        if self.dpcd_read(dpcd::EDP_DPCD_REV, &mut rev).is_err() || rev[0] < 0x01 { return; }
        let mut waited = 0u32;
        while waited < 50_000 {
            let mut s = [0u8];
            let r = self.dpcd_read(dpcd::SINK_STATUS, &mut s);
            if s[0] & dpcd::RECEIVE_PORT_0_STATUS != 0 || r.is_err() { return; }
            self.delay(25);
            waited += 25;
        }
    }
    /// `edp_receiver_ready_T9`: poll until receive port 0 drops, 100 us apart, 50 tries.
    fn edp_t9(&mut self) {
        let mut rev = [0u8];
        if self.dpcd_read(dpcd::EDP_DPCD_REV, &mut rev).is_err() || rev[0] < 0x01 { return; }
        for _ in 0..50 {
            let mut s = [1u8];
            let r = self.dpcd_read(dpcd::SINK_STATUS, &mut s);
            if s[0] & dpcd::RECEIVE_PORT_0_STATUS == 0 || r.is_err() { return; }
            self.delay(100);
        }
    }

    // ---- DP stream blank / unblank -----------------------------------------

    /// `enc1_stream_encoder_dp_blank`.
    fn dp_blank(&mut self, h: &Head) {
        let c = self.fe(h, dig::DP_VID_STREAM_CNTL);
        if self.m.read(c) & dig::DP_VID_STREAM_ENABLE == 0 { return; }
        update(self.m, c, &[(dig::DP_VID_STREAM_DIS_DEFER, 2)]);
        update(self.m, c, &[(dig::DP_VID_STREAM_ENABLE, 0)]);
        self.wait(c, dig::DP_VID_STREAM_STATUS, 0, 10, DP_BLANK_TRIES);
        update(self.m, self.fe(h, dig::DP_STEER_FIFO), &[(dig::DP_STEER_FIFO_RESET, 1)]);
    }

    /// `dcn32_unblank_stream` -> `enc314_dp_set_odm_combine` + `enc35_stream_encoder_dp_unblank`.
    fn dp_unblank(&mut self, h: &Head, t: &Timing, link: &LinkSettings, ppc: u32) {
        let two = h.opp_count > 1;
        let pix_100hz = if two { t.pixel_100hz() / 2 } else { t.pixel_100hz() };
        let ppc = if two { 2 } else { ppc };
        update(self.m, self.fe(h, dig::DP_PIXEL_FORMAT), &[(dig::DP_PIXEL_PER_CYCLE_PROCESSING_MODE, (ppc > 1) as u32)]);
        let n_vid: u32 = 0x8000;
        let (n_mul, ppc_mode) = if two || ppc > 1 { (1, 1) } else { (0, 0) };
        let m_vid = (n_vid as u64 * (pix_100hz / 10) as u64 / (link.rate as u64 * training::LINK_RATE_REF_KHZ as u64)) as u32;
        update(self.m, self.fe(h, dig::DP_VID_TIMING), &[(dig::DP_VID_M_N_GEN_EN, 0)]);
        update(self.m, self.fe(h, dig::DP_VID_N), &[(dig::DP_VID_MN, n_vid)]);
        update(self.m, self.fe(h, dig::DP_VID_M), &[(dig::DP_VID_MN, m_vid)]);
        update(self.m, self.fe(h, dig::DP_VID_TIMING), &[(dig::DP_VID_M_N_GEN_EN, 1), (dig::DP_VID_N_MUL, n_mul)]);
        update(self.m, self.fe(h, dig::DP_PIXEL_FORMAT), &[(dig::DP_PIXEL_PER_CYCLE_PROCESSING_MODE, ppc_mode)]);
        let c = self.fe(h, dig::DP_VID_STREAM_CNTL);
        update(self.m, c, &[(dig::DP_VID_STREAM_ENABLE, 0)]);
        self.wait(c, dig::DP_VID_STREAM_STATUS, 0, 10, 5000);
        let s = self.fe(h, dig::DP_STEER_FIFO);
        update(self.m, s, &[(dig::DP_STEER_FIFO_RESET, 1)]);
        self.delay(10);
        update(self.m, s, &[(dig::DP_STEER_FIFO_RESET, 0)]);
        self.delay(100);
        update(self.m, c, &[(dig::DP_VID_STREAM_ENABLE, 1)]);
        self.enable_fifo_314(h);
    }

    // ---- link ----------------------------------------------------------------

    /// `dp_disable_link_phy`: sink to D3, then `dcn32_disable_link_output`.
    fn dp_disable_link_phy(&mut self, h: &Head) -> Result<(), Failed> {
        let _ = self.dpcd_write(dpcd::SET_POWER, &[dpcd::SET_POWER_D3]);
        self.disable_link_output(h, h.signal)
    }
    /// `dcn32_disable_link_output`.
    fn disable_link_output(&mut self, h: &Head, signal: Signal) -> Result<(), Failed> {
        if signal == Signal::Edp { self.edp_backlight(h, false)?; }
        self.link_enc_disable_output(h, signal)
    }
    /// `disable_link` for DP/eDP: `disable_link_dp` (FEC was never enabled).
    fn disable_link_dp(&mut self, h: &Head) -> Result<(), Failed> {
        self.dp_disable_link_phy(h)?;
        if h.edp() { self.edp_power(h, false)?; }
        Ok(())
    }

    /// `dce110_enable_dp_link_output` -> `dcn10_link_encoder_enable_dp_output`,
    /// then the sink to D0 (`dp_enable_link_phy`).
    fn enable_dp_link_phy(&mut self, h: &Head, link: &LinkSettings) -> Result<(), Failed> {
        if h.edp() { self.edp_wait_for_hpd(h); }
        // enc1_configure_encoder
        set(self.m, self.be(h, dig::DP_CONFIG), &[(dig::DP_UDI_LANES, link.lanes as u32 - 1)]);
        update(self.m, self.be(h, dig::DP_DPHY_SCRAM_CNTL), &[(dig::DPHY_SCRAMBLER_ADVANCE, 1)]);
        self.tx("dcn10_link_encoder_enable_dp_output", &Transmitter { action: action::ENABLE, phy: h.phy as u8, signal: Signal::DisplayPort,
            lane_set: 0, lanes: link.lanes, pixel_khz: link.symbol_khz(), hpd: h.hpd, connector: 0 })?;
        let _ = self.dpcd_write(dpcd::SET_POWER, &[dpcd::SET_POWER_D0]);
        Ok(())
    }

    /// `dp_set_panel_mode`.
    fn dp_set_panel_mode(&mut self, mode: PanelMode) {
        let want = (mode == PanelMode::Edp) as u8;
        let mut b = [0u8];
        if self.dpcd_read(dpcd::EDP_CONFIGURATION_SET, &mut b).is_ok() && b[0] & 1 != want {
            b[0] = (b[0] & !1) | want;
            let _ = self.dpcd_write(dpcd::EDP_CONFIGURATION_SET, &b);
        }
    }

    /// `perform_link_training_with_retries` (no fallback: `do_fallback` is
    /// false for anything but USB4 DPIA).
    fn train_with_retries(&mut self, h: &Head, caps: &SinkCaps, link: &LinkSettings, ppc: u32) -> Result<(), Failed> {
        let mode = panel_mode(h, caps);
        self.setup_stream_encoder(h, ppc);
        let mut delay_ms = training::RETRY_DELAY_MS;
        let mut status = Outcome::CrFailLane0;
        for j in 0..training::ATTEMPTS {
            self.report.attempts += 1;
            self.enable_dp_link_phy(h, link)?;
            self.dp_set_panel_mode(mode);
            status = {
                let mut phy = Phy { ctx: self, head: *h, mode };
                training::train(&mut phy, caps, *link, h.edp())
            };
            self.report.outcome = Some(status);
            if status == Outcome::Success { return Ok(()); }
            if j == training::ATTEMPTS - 1 { break; }
            self.dp_disable_link_phy(h)?;
            delay_ms += training::RETRY_DELAY_MS;
            self.delay(delay_ms * 1000);
        }
        Err(fail("perform_link_training_with_retries", Why::Training(status)))
    }
}

/// DP panel modes the A14 path can reach (`dp_get_panel_mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PanelMode { Default, Edp }
fn panel_mode(h: &Head, caps: &SinkCaps) -> PanelMode {
    if caps.panel_mode_edp && h.edp() { PanelMode::Edp } else { PanelMode::Default }
}

/// `enc1_stream_encoder_dp_blank`: REG_WAIT 10 us apart, `DP_BLANK_MAX_RETRY * 501`
/// tries (DP_BLANK_MAX_RETRY = 20), about 100 ms.
pub const DP_BLANK_TRIES: u32 = 20 * 501;

/// `dcn35_is_dp_dig_pixel_rate_div_policy` for a DIO 8b/10b link without tunnelling.
pub fn dp_dig_pixel_rate_div_policy(h: &Head, t: &Timing) -> bool { h.signal.is_dp() && t.h_divisible_by_2() }

/// `dio_se_pix_per_cycle` (dcn20 get_pixel_clock_parameters).
pub fn pixels_per_cycle(h: &Head, t: &Timing) -> u32 { if h.opp_count > 1 || dp_dig_pixel_rate_div_policy(h, t) { 2 } else { 1 } }

/// `video_optimized_pixel_rates` (dce_clock_source.c): range in kHz, target
/// kHz, multiplier, divider.
const VIDEO_OPTIMIZED: [(u32, u32, u32, u32, u32); 28] = [
    (25170, 25180, 25200, 1000, 1001), (59340, 59350, 59400, 1000, 1001), (74170, 74180, 74250, 1000, 1001),
    (89910, 90000, 90000, 1000, 1001), (125870, 125880, 126000, 1000, 1001), (148350, 148360, 148500, 1000, 1001),
    (167830, 167840, 168000, 1000, 1001), (222520, 222530, 222750, 1000, 1001), (257140, 257150, 257400, 1000, 1001),
    (296700, 296710, 297000, 1000, 1001), (342850, 342860, 343200, 1000, 1001), (395600, 395610, 396000, 1000, 1001),
    (409090, 409100, 409500, 1000, 1001), (445050, 445060, 445500, 1000, 1001), (467530, 467540, 468000, 1000, 1001),
    (519230, 519240, 519750, 1000, 1001), (525970, 525980, 526500, 1000, 1001), (545450, 545460, 546000, 1000, 1001),
    (593400, 593410, 594000, 1000, 1001), (623370, 623380, 624000, 1000, 1001), (692300, 692310, 693000, 1000, 1001),
    (701290, 701300, 702000, 1000, 1001), (791200, 791210, 792000, 1000, 1001), (890100, 890110, 891000, 1000, 1001),
    (1186810, 1186820, 1188000, 1000, 1001),
    (27020, 27030, 27000, 1001, 1000), (54050, 54060, 54000, 1001, 1000), (108100, 108110, 108000, 1001, 1000),
];
/// `look_up_in_video_optimized_rate_tlb`: (target kHz, mult, div).
pub fn video_optimized_rate(khz: u32) -> Option<(u32, u32, u32)> {
    VIDEO_OPTIMIZED.iter().find(|e| e.0 <= khz && khz <= e.1).map(|e| (e.2, e.3, e.4))
}

/// The training source side over the link encoder and the transmitter table.
struct Phy<'c, 'a, 'r, 'b, H: Host, A: Aux> { ctx: &'c mut Ctx<'a, 'r, 'b, H, A>, head: Head, mode: PanelMode }
impl<H: Host, A: Aux> training::Hw for Phy<'_, '_, '_, '_, H, A> {
    fn dpcd_read(&mut self, addr: u32, buf: &mut [u8]) -> Result<(), Error> { self.ctx.dpcd_read(addr, buf) }
    fn dpcd_write(&mut self, addr: u32, data: &[u8]) -> Result<(), Error> { self.ctx.dpcd_write(addr, data) }
    fn delay_us(&mut self, us: u32) { self.ctx.delay(us) }
    /// `dcn10_link_encoder_set_dp_phy_pattern_training_pattern`.
    fn set_pattern(&mut self, p: Pattern) -> Result<(), Error> {
        let h = self.head;
        let c = &mut *self.ctx;
        c.m.write(c.be(&h, dig::DP_DPHY_TRAINING_PATTERN_SEL), p.hw_index());
        update(c.m, c.be(&h, dig::DP_LINK_CNTL), &[(dig::DP_LINK_TRAINING_COMPLETE, 0)]);
        update(c.m, c.be(&h, dig::DP_DPHY_CNTL), &[(dig::DPHY_BYPASS, 0)]);
        update(c.m, c.be(&h, dig::DP_DPHY_PRBS_CNTL), &[(dig::DPHY_PRBS_EN, 0)]);
        Ok(())
    }
    /// `dcn10_link_encoder_dp_set_lane_settings`: one table call per lane.
    fn set_lanes(&mut self, link: &LinkSettings, lanes: &[Lane; 4]) -> Result<(), Error> {
        let h = self.head;
        for l in lanes.iter().take(link.lanes as usize) {
            let t = Transmitter { action: action::SET_VOLTAGE_AND_PREEMPASIS, phy: h.phy as u8, signal: Signal::None, lane_set: l.table(link.rate),
                lanes: link.lanes, pixel_khz: link.symbol_khz(), hpd: h.hpd, connector: h.connector };
            self.ctx.tx("dcn10_link_encoder_dp_set_lane_settings", &t).map_err(|_| Error::NotSupported)?;
        }
        Ok(())
    }
    /// `set_dp_phy_pattern_passthrough_mode`.
    fn set_video(&mut self) -> Result<(), Error> {
        let h = self.head;
        let mode = self.mode;
        let c = &mut *self.ctx;
        c.setup_panel_mode(&h, mode);
        update(c.m, c.be(&h, dig::DP_LINK_FRAMING_CNTL), &[(dig::DP_IDLE_BS_INTERVAL, 0x2000), (dig::DP_VBID_DISABLE, 0), (dig::DP_VID_ENHANCED_FRAME_MODE, 1)]);
        update(c.m, c.be(&h, dig::DP_DPHY_SCRAM_CNTL), &[(dig::DPHY_SCRAMBLER_BS_COUNT, 0x1FF)]);
        update(c.m, c.be(&h, dig::DP_LINK_CNTL), &[(dig::DP_LINK_TRAINING_COMPLETE, 1)]);
        update(c.m, c.be(&h, dig::DP_DPHY_CNTL), &[(dig::DPHY_BYPASS, 0)]);
        update(c.m, c.be(&h, dig::DP_DPHY_PRBS_CNTL), &[(dig::DPHY_PRBS_EN, 0)]);
        Ok(())
    }
}

/// What a sink offers: the caps (DP/eDP) and DPCD 0x2210's SST split SDP bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sink { pub caps: SinkCaps, pub sst_split_sdp: bool }

/// Read the sink for a DP/eDP head (`retrieve_link_cap` subset).
pub fn read_sink<H: Host, A: Aux>(ctx: &mut Ctx<'_, '_, '_, H, A>, edp: bool) -> Result<Sink, Failed> {
    let caps = {
        let h = Head { otg: 0, opps: [0; 2], opp_count: 1, dig: 0, phy: 0, hpd: None, connector: 0, encoder_object: 0, signal: Signal::Edp };
        let mut phy = Phy { ctx, head: h, mode: PanelMode::Default };
        training::read_caps(&mut phy, edp).map_err(|e| fail("retrieve_link_cap", Why::Register(e)))?
    };
    // DP_DPRX_FEATURE_ENUMERATION_LIST (0x2210) bit 2: SST_SPLIT_SDP_CAP, only past DPCD 1.4.
    let mut f = [0u8];
    let split = caps.rev >= 0x14 && ctx.dpcd_read(0x2210, &mut f).is_ok() && f[0] & 0x04 != 0;
    Ok(Sink { caps, sst_split_sdp: split })
}

/// Turn a lit head off (`dcn20_reset_back_end_for_pipe` for DP/eDP and HDMI).
pub fn teardown<H: Host, A: Aux>(ctx: &mut Ctx<'_, '_, '_, H, A>, lit: &Lit) -> Result<(), Failed> {
    let h = &lit.head;
    if h.signal.is_dp() {
        // dce110_blank_stream
        if h.edp() { ctx.edp_backlight(h, false)?; }
        ctx.dp_blank(h);
        if h.edp() { ctx.edp_t9(); } else { ctx.delay(60_000); }
        // link_set_dpms_off: plain DP disables the link first, eDP the stream first.
        let stream_first = h.signal != Signal::DisplayPort;
        if !stream_first { ctx.disable_link_dp(h)?; }
        // dce110_disable_stream (DP info packets are not running).
        ctx.reset_stream_encoder(h);
        ctx.disable_symclk_se(h.dig, h.phy);
        if stream_first { ctx.disable_link_dp(h)?; }
    } else if h.signal == Signal::Hdmi {
        // dce110_blank_stream + disable_hdmi_info_packets + link_set_dpms_off (HDMI):
        // set AVMUTE, stop HDMI info packets / scrambling, disable TMDS PHY output,
        // then reset stream encoder and symclk before turning off the OTG.
        update(ctx.m, ctx.fe(h, dig::HDMI_GC), &[(dig::HDMI_GC_AVMUTE, 1)]);
        update(ctx.m, ctx.fe(h, dig::HDMI_VBI_PACKET_CONTROL), &[
            (dig::HDMI_GC_CONT, 0),
            (dig::HDMI_GC_SEND, 0),
            (dig::HDMI_NULL_SEND, 0),
        ]);
        update(ctx.m, ctx.fe(h, dig::HDMI_CONTROL), &[(dig::HDMI_DATA_SCRAMBLE_EN, 0)]);
        ctx.link_enc_disable_output(h, Signal::Hdmi)?;
        ctx.reset_stream_encoder(h);
        ctx.disable_symclk_se(h.dig, h.phy);
    } else {
        return Err(fail("link_set_dpms_off", Why::Unsupported));
    }
    // optc35_disable_crtc
    let o = h.otg;
    update(ctx.m, odm::at(o, odm::DATA_SOURCE_SELECT), &[(odm::SEG0_SRC_SEL, 0xF), (odm::SEG1_SRC_SEL, 0xF), (odm::SEG2_SRC_SEL, 0xF),
        (odm::SEG3_SRC_SEL, 0xF), (odm::NUM_OF_INPUT_SEGMENT, 0)]);
    update(ctx.m, odm::at(o, odm::MEMORY_CONFIG), &[(odm::MEM_SEL, 0)]);
    update(ctx.m, otg::at(o, otg::CONTROL), &[(otg::MASTER_EN, 0)]);
    update(ctx.m, vtg::control(o), &[(vtg::ENABLE, 0)]);
    ctx.wait(otg::at(o, otg::CLOCK_CONTROL), otg::BUSY, 0, 1, 100_000);
    ctx.wait(otg::at(o, otg::CONTROL), otg::CURRENT_MASTER_EN_STATE, 0, 1, 100_000);
    update(ctx.m, odm::at(o, odm::INPUT_GLOBAL_CONTROL), &[(odm::UNDERFLOW_CLEAR, 1)]);
    update(ctx.m, otg::at(o, otg::VERT_SYNC_CONTROL), &[(otg::AUTO_FORCE_VSYNC_MODE, 0)]);
    ctx.enable_optc_clock(o, false);
    // optc32_set_odm_bypass
    set(ctx.m, odm::at(o, odm::DATA_SOURCE_SELECT), &[(odm::NUM_OF_INPUT_SEGMENT, 0), (odm::SEG0_SRC_SEL, o), (odm::SEG1_SRC_SEL, 0xF),
        (odm::SEG2_SRC_SEL, 0xF), (odm::SEG3_SRC_SEL, 0xF)]);
    update(ctx.m, otg::at(o, otg::H_TIMING_CNTL), &[(otg::H_TIMING_DIV_MODE, 0)]);
    set(ctx.m, odm::at(o, odm::MEMORY_CONFIG), &[(odm::MEM_SEL, 0)]);
    Ok(())
}

/// What to light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request { pub head: Head, pub timing: Timing, pub sync: GlobalSync, pub clocks: Clocks }

/// Light a head that is off (`dce110_apply_single_controller_ctx_to_hw` and
/// `link_set_dpms_on`). For DP/eDP `sink` is required; the link is the
/// smallest one carrying the stream (`edp_decide_link_settings` for eDP, the
/// sink's maximum for DP). Returns the lit state for a later teardown.
pub fn enable<H: Host, A: Aux>(ctx: &mut Ctx<'_, '_, '_, H, A>, req: &Request, sink: Option<&Sink>) -> Result<Lit, Failed> {
    enable_with(ctx, req, sink, None)
}

/// What an HDMI head adds (slice A5d): the DDC line for SCDC, the sink's
/// HDMI capabilities and the AVI info frame. Without it an HDMI head is lit
/// as in A5c: no SCDC, no info packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hdmi { pub ddc: Option<ddc::Line>, pub sink: HdmiSink, pub avi: Packet }

/// [`enable`] with the HDMI extras: `vpg31_poweron` and
/// `dcn31_update_info_frame` after the stream attributes and again in
/// `dcn20_enable_stream`, `write_scdc_data` before the TMDS output and
/// `read_scdc_data` after it, and scrambling below 340 MHz when the sink asks.
pub fn enable_with<H: Host, A: Aux>(ctx: &mut Ctx<'_, '_, '_, H, A>, req: &Request, sink: Option<&Sink>, hdmi: Option<&Hdmi>) -> Result<Lit, Failed> {
    enable_with_audio(ctx, req, sink, hdmi, None)
}

/// [`enable_with`] with the sink's audio (slice A14): the endpoint, the audio
/// DTO and the encoder's audio before the timing
/// (`dce110_apply_ctx_to_hw`, `dce110_apply_single_controller_ctx_to_hw`), the
/// audio InfoFrame with the HDMI stream attributes, and the audio stream on
/// after unblank, before AVMUTE is cleared (`link_set_dpms_on`). `audio` must
/// be for this head's DIG and OTG; without it nothing changes.
pub fn enable_with_audio<H: Host, A: Aux>(ctx: &mut Ctx<'_, '_, '_, H, A>, req: &Request, sink: Option<&Sink>, hdmi: Option<&Hdmi>,
    audio: Option<&crate::audio::Stream>) -> Result<Lit, Failed> {
    let (h, t) = (&req.head, &req.timing);
    let audio = audio.filter(|a| a.dig == h.dig && a.otg == h.otg && a.signal == h.signal);
    let hdmi = if h.signal == Signal::Hdmi { hdmi } else { None };
    let lte = hdmi.is_some_and(|x| x.sink.lte_340_scramble);
    if !(1..=2).contains(&h.opp_count) { return Err(fail("resource_get_opp_heads_for_otg_master", Why::Unsupported)); }
    let link = if h.signal.is_dp() {
        let s = sink.ok_or(fail("retrieve_link_cap", Why::NoLink))?;
        let req_kbps = training::stream_kbps(t.pixel_khz, t.depth.bits());
        let l = if h.edp() { training::decide_edp(&s.caps, req_kbps) } else {
            let max = LinkSettings { rate: s.caps.max_rate, lanes: s.caps.max_lanes.min(4), spread: training::SPREAD_05_30KHZ, rate_set: None };
            (req_kbps <= max.bandwidth_kbps()).then_some(max)
        };
        Some(l.ok_or(fail("decide_link_settings", Why::NoLink))?)
    } else if h.signal == Signal::Hdmi { None } else { return Err(fail("enable_link", Why::Unsupported)); };
    ctx.report.link = link;
    let ppc = pixels_per_cycle(h, t);

    if let Some(a) = audio { crate::audio::program(ctx.m, a); }

    // dcn20_enable_stream_timing
    ctx.set_pixel_rate_div(h, t);
    if h.opp_count == 2 { ctx.set_odm_combine(h, t); }
    ctx.enable_optc_clock(h.otg, true);
    ctx.program_pix_clk(h, t, &req.clocks)?;
    ctx.program_timing(h, t, &req.sync);
    // optc32_set_h_timing_div_manual_mode
    update(ctx.m, otg::at(h.otg, otg::H_TIMING_CNTL), &[(otg::H_TIMING_DIV_MODE_MANUAL, !t.h_divisible_by_2() as u32)]);
    for &p in h.opps() {
        update(ctx.m, opp::at(p, opp::OPP_PIPE_CONTROL), &[(opp::OPP_PIPE_CLOCK_EN, 1)]);
        update(ctx.m, opp::at(p, opp::FMT_422_CONTROL), &[(opp::FMT_LEFT_EDGE_EXTRA_PIXEL_COUNT, 0)]);
    }
    ctx.blank_pixel_data(h, t);
    // optc35_enable_crtc
    update(ctx.m, odm::at(h.otg, odm::DATA_SOURCE_SELECT), &[(odm::SEG0_SRC_SEL, h.otg)]);
    update(ctx.m, vtg::control(h.otg), &[(vtg::ENABLE, 1)]);
    update(ctx.m, otg::at(h.otg, otg::CONTROL), &[(otg::DISABLE_POINT_CNTL, 2), (otg::MASTER_EN, 1)]);
    let line_us = t.h_total() * 10_000 / t.pixel_100hz();
    ctx.delay(t.v_total() * line_us);
    ctx.drr_off_and_static_screen(h.otg);

    // dce110_apply_single_controller_ctx_to_hw, after the timing.
    ctx.drr_off_and_static_screen(h.otg);
    update(ctx.m, ctx.fe(h, dig::FE_CNTL), &[(dig::SOURCE_SELECT, h.otg)]);

    // link_set_dpms_on: pre
    ctx.link_enc_setup(h);
    update(ctx.m, otg::at(h.otg, otg::CONTROL), &[(otg::OUT_MUX, otg::OUT_MUX_DIO)]);
    ctx.setup_stream_attribute(h, t, sink.map(|s| &s.caps), sink.is_some_and(|s| s.sst_split_sdp), lte)?;
    if audio.is_some() && h.signal == Signal::Hdmi { crate::audio::hdmi_audio_infoframe(ctx.m, h.dig); }
    if let Some(x) = hdmi {
        infoframe::vpg_poweron(ctx.m, h.dig);
        infoframe::update_hdmi_info_packets(ctx.m, h.dig, &x.avi);
    }

    // enable_link
    if let (Some(l), Some(s)) = (link, sink) {
        if h.edp() {
            ctx.edp_power(h, true)?;
            ctx.edp_wait_for_hpd(h);
        }
        if let Err(e) = ctx.train_with_retries(h, &s.caps, &l, ppc) {
            // DC goes on for eDP; SexOS stops with the head dark (see the ledger).
            let _ = ctx.disable_link_dp(h);
            return Err(e);
        }
    } else {
        // enable_link_hdmi: SCDC, stream encoder first, then the TMDS PHY.
        let scdc = hdmi.and_then(|x| x.ddc.filter(|_| x.sink.scdc_present));
        if let Some(line) = scdc {
            // A sink that does not answer SCDC is not fatal to DC either.
            let _ = ddc::write_scdc(ctx.m, line, t.pixel_khz, lte);
        }
        ctx.setup_stream_encoder(h, ppc);
        ctx.tx("dcn10_link_encoder_enable_tmds_output", &Transmitter { action: action::ENABLE, phy: h.phy as u8, signal: Signal::Hdmi,
            lane_set: 0, lanes: 4, pixel_khz: t.pixel_khz, hpd: h.hpd, connector: 0 })?;
        if let Some(line) = scdc { let _ = ddc::read_scdc(ctx.m, line); }
    }

    // link_set_dpms_on: post
    ctx.link_enc_setup(h);
    // dcn20_enable_stream
    ctx.enable_symclk_se(h.dig, h.phy);
    ctx.set_pixel_rate_div(h, t);
    ctx.setup_stream_encoder(h, ppc);
    if let Some(x) = hdmi { infoframe::update_hdmi_info_packets(ctx.m, h.dig, &x.avi); }
    // dcn32_unblank_stream
    if let Some(l) = link { ctx.dp_unblank(h, t, &l, ppc); }
    if h.edp() { ctx.edp_backlight(h, true)?; }
    if h.signal.is_dp() {
        // enable_stream_features: IGNORE_MSA_TIMING_PARAM off.
        let mut b = [0u8];
        if ctx.dpcd_read(dpcd::DOWNSPREAD_CTRL, &mut b).is_ok() && b[0] & 0x80 != 0 {
            let _ = ctx.dpcd_write(dpcd::DOWNSPREAD_CTRL, &[b[0] & !0x80]);
        }
    }
    if let Some(a) = audio { crate::audio::enable_audio_stream(ctx.m, a); }
    if h.signal == Signal::Hdmi { update(ctx.m, ctx.fe(h, dig::HDMI_GC), &[(dig::HDMI_GC_AVMUTE, 0)]); }
    Ok(Lit { head: *h, timing: *t, link })
}

/// Tear down what is lit (if anything) and light the request.
pub fn set_mode<H: Host, A: Aux>(ctx: &mut Ctx<'_, '_, '_, H, A>, lit: Option<&Lit>, req: &Request, sink: Option<&Sink>) -> Result<Lit, Failed> {
    if let Some(l) = lit { teardown(ctx, l)?; }
    enable(ctx, req, sink)
}

/// `dcn20_blank_pixel_data(false)`: DPG back to video (`opp2_set_disp_pattern_generator`
/// VIDEOMODE) once planes feed the head.
pub fn show_planes(m: &mut impl Mmio, h: &Head) {
    for &p in h.opps() {
        for r in [opp::DPG_CONTROL, opp::DPG_COLOUR_R_CR, opp::DPG_COLOUR_G_Y, opp::DPG_COLOUR_B_CB, opp::DPG_RAMP_CONTROL] {
            m.write(opp::at(p, r), 0);
        }
    }
}

/// Read what firmware left on a DP head: the DTO reference (modulo / 1000 on
/// the non-table path) and whether the stream is on.
pub fn firmware_dprefclk_khz(m: &mut impl Mmio, otg_inst: u32) -> Option<u32> {
    let modulo = m.read(dccg::per_otg(otg_inst, dccg::DP_DTO_MODULO));
    (modulo != 0).then_some(modulo / 1000)
}
