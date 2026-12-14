// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! VBIOS command tables a DCN 3.5 modeset calls, with their parameter blocks
//! laid out byte for byte as amdgpu's `command_table2.c` builds them (slice A5c).
//!
//! amdgpu sends these blocks to DMUB on DCN 3.5.1 (`dmub_command_table`);
//! SexOS has no DMUB and runs the same tables on the CPU through [`atom`]
//! (`EXEC_BIOS_CMD_TABLE`, the path command_table2.c takes without DMUB). The
//! parameter window the table sees is the block's own size, as amdgpu passes
//! `sizeof(params)`.
//!
//! Revision dispatch is command_table2.c's: DIGxEncoderControl content revision
//! 5 (`dig_encoder_stream_setup_parameters_v1_5`), DIG1TransmitterControl 6
//! (`dig_transmitter_control_ps_allocation_v1_6`) or 7
//! (`dmub_dig_transmitter_control_data_v1_7`), SetPixelClock 7
//! (`set_pixel_clock_parameter_v1_7`). Any other revision is amdgpu's
//! `*_fallback`, which fails unless DMUB is there: [`CmdError::NeedsDmub`].
//! The value conversions are `command_table_helper2_dce112.c`'s.

use crate::atom::{self, AtomError, Host, Interpreter, Stats};

/// Signal kinds the tables distinguish (DC's `enum signal_type`, the ones used
/// here). `None` is SIGNAL_TYPE_NONE, what a zeroed `bp_transmitter_control`
/// carries when the caller does not set the signal (lane settings, eDP power).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal { None, DisplayPort, Edp, DpMst, Hdmi, DviSingle, DviDual }
impl Signal {
    pub fn is_dp(self) -> bool { matches!(self, Signal::DisplayPort | Signal::Edp | Signal::DpMst) }
    /// `signal_type_to_atom_dig_mode`: ATOM_TRANSMITTER_DIGMODE_V6_*.
    pub fn atom_dig_mode(self) -> u8 {
        // Anything else (SIGNAL_TYPE_NONE) takes the function's default, DVI.
        match self { Signal::DisplayPort | Signal::Edp => 0, Signal::DviSingle | Signal::DviDual | Signal::None => 2, Signal::Hdmi => 3, Signal::DpMst => 5 }
    }
    /// `encoder_mode_bp_to_atom`: ATOM_ENCODER_MODE_* (DP with audio is DP_AUDIO).
    pub fn atom_encoder_mode(self, audio: bool) -> u8 {
        match self {
            Signal::DisplayPort | Signal::Edp | Signal::DpMst => if audio { 5 } else { 0 },
            Signal::Hdmi => 3,
            Signal::DviSingle | Signal::DviDual => 2,
            // encoder_mode_bp_to_atom is never reached with SIGNAL_TYPE_NONE.
            Signal::None => 0,
        }
    }
}

/// DC's `enum dc_color_depth`, the ones a stream uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Depth { Bpc6, Bpc8, Bpc10, Bpc12, Bpc16 }
impl Depth {
    /// `transmitter_color_depth_to_atom` after cmd's TRANSMITTER_COLOR_DEPTH_*:
    /// 24 bpp 0, 30 bpp 1, 36 bpp 2, 48 bpp 3.
    pub fn atom_deep_color(self) -> u8 { match self { Depth::Bpc10 => 1, Depth::Bpc12 => 2, Depth::Bpc16 => 3, _ => 0 } }
    pub fn bits(self) -> u32 { match self { Depth::Bpc6 => 6, Depth::Bpc8 => 8, Depth::Bpc10 => 10, Depth::Bpc12 => 12, Depth::Bpc16 => 16 } }
}

/// TRANSMITTER_CONTROL_* actions (bios_parser_types.h).
pub mod action {
    pub const DISABLE: u8 = 0;
    pub const ENABLE: u8 = 1;
    pub const BACKLIGHT_OFF: u8 = 2;
    pub const BACKLIGHT_ON: u8 = 3;
    pub const SET_VOLTAGE_AND_PREEMPASIS: u8 = 11;
    pub const POWER_ON: u8 = 12;
    pub const POWER_OFF: u8 = 13;
}
/// ATOM_ENCODER_CMD_STREAM_SETUP: `encoder_action_to_atom(ENCODER_CONTROL_SETUP)`.
pub const ENCODER_CMD_STREAM_SETUP: u8 = 0x0F;

/// One DIG1TransmitterControl call, in DC's `bp_transmitter_control` terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transmitter {
    pub action: u8,
    /// UNIPHY A..G = 0..6 (`phy_id_to_atom`).
    pub phy: u8,
    pub signal: Signal,
    /// Only SET_VOLTAGE_AND_PREEMPASIS: the DPCD TRAINING_LANEx_SET byte.
    pub lane_set: u8,
    pub lanes: u8,
    /// `cntl->pixel_clock` in kHz; the block carries it in 10 kHz units.
    pub pixel_khz: u32,
    /// HPD source, 0-based (HPD_SOURCEID1 = 0); None = unknown.
    pub hpd: Option<u8>,
    /// `connector_obj_id.id` (DC's connector id), 0 where DC leaves it unset.
    pub connector: u8,
}
impl Transmitter {
    /// `hpd_sel_to_atom`: ATOM_TRANSMITTER_V6_HPDn_SEL = n, 0 for unknown.
    fn hpd_sel(&self) -> u8 { match self.hpd { Some(h) if h < 6 => h + 1, _ => 0 } }
    fn mode_laneset(&self) -> u8 {
        if self.action == action::SET_VOLTAGE_AND_PREEMPASIS { self.lane_set } else { self.signal.atom_dig_mode() }
    }
    /// `dig_transmitter_control_ps_allocation_v1_6`: the 16-byte parameters
    /// (phyid, action, mode/laneset, lanenum, symclk_10khz, hpdsel, digfe_sel,
    /// connobj_id, reserved, reserved1) and four reserved dwords.
    pub fn v1_6(&self) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[0] = self.phy; b[1] = self.action; b[2] = self.mode_laneset(); b[3] = self.lanes;
        b[4..8].copy_from_slice(&(self.pixel_khz / 10).to_le_bytes());
        // digfe_sel: `dig_encoder_sel_to_atom` returns 0 for every engine.
        b[8] = self.hpd_sel(); b[9] = 0; b[10] = self.connector;
        b
    }
    /// `dmub_dig_transmitter_control_data_v1_7` (60 bytes): as v1.6 up to
    /// connobj_id, then HPO_instance, TxFFELaneSel, skip_phy_ssc_reduction,
    /// two reserved bytes and eleven reserved dwords. Every DIO caller builds
    /// `bp_transmitter_control` as `{ 0 }`, so `hpo_engine_id` is 0
    /// (ENGINE_ID_DIGA) and transmitter_control_v1_7 stores, truncated to a
    /// byte, 0 - ENGINE_ID_HPO_DP_0 (12) = 0xF4 for DP signals and
    /// 0 - ENGINE_ID_HPO_0 (10) = 0xF6 for the others. TxFFELaneSel and
    /// skip_phy_ssc_reduction are only set on the DMUB path.
    pub fn v1_7(&self) -> [u8; 60] {
        let mut b = [0u8; 60];
        b[..11].copy_from_slice(&self.v1_6()[..11]);
        b[11] = if self.signal.is_dp() { 0xF4 } else { 0xF6 };
        b
    }
}

/// One DIGxEncoderControl STREAM_SETUP call (`bp_encoder_control`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderSetup { pub dig: u8, pub signal: Signal, pub audio: bool, pub pixel_khz: u32, pub lanes: u8, pub depth: Option<Depth> }
impl EncoderSetup {
    /// `dig_encoder_stream_setup_parameters_v1_5` (12 bytes): digid, action,
    /// digmode, lanenum, pclk_10khz, bitpercolor, dplinkrate_270mhz, reserved[2].
    /// HDMI deep colour scales the clock by 30/24, 36/24 or 48/24.
    pub fn v1_5(&self) -> [u8; 12] {
        let mut b = [0u8; 12];
        let mut pclk = self.pixel_khz / 10;
        if self.signal == Signal::Hdmi {
            match self.depth { Some(Depth::Bpc10) => pclk = pclk * 30 / 24, Some(Depth::Bpc12) => pclk = pclk * 36 / 24,
                Some(Depth::Bpc16) => pclk = pclk * 48 / 24, _ => {} }
        }
        b[0] = self.dig; b[1] = ENCODER_CMD_STREAM_SETUP; b[2] = self.signal.atom_encoder_mode(self.audio); b[3] = self.lanes;
        b[4..8].copy_from_slice(&pclk.to_le_bytes());
        // PANEL_8BIT_PER_COLOR 2, 10 bit 3, 12 bit 4, 16 bit 5; other depths leave 0.
        b[8] = match self.depth { Some(Depth::Bpc8) => 2, Some(Depth::Bpc10) => 3, Some(Depth::Bpc12) => 4, Some(Depth::Bpc16) => 5, _ => 0 };
        b
    }
}

/// Pixel clock sources (`clock_source_id_to_atom`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pll { ComboPhy(u8), DpDto }
impl Pll {
    /// ATOM_COMBOPHY_PLL0 = 20 .. PLL5 = 25, ATOM_DP_DTO = 11.
    pub fn atom(self) -> Option<u8> { match self { Pll::ComboPhy(n) if n < 6 => Some(20 + n), Pll::ComboPhy(_) => None, Pll::DpDto => Some(11) } }
}

/// One SetPixelClock call (`bp_pixel_clock_parameters`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelClock {
    pub pixel_100hz: u32,
    pub pll: Pll,
    /// The VBIOS encoder object id byte (ObjectID.h, e.g. 0x1E UNIPHY).
    pub encoder_object: u8,
    pub signal: Signal,
    /// CONTROLLER_ID_D0.. = OTG 0..5.
    pub otg: u8,
    pub depth: Depth,
    pub yuv420: bool,
}
impl PixelClock {
    /// `set_pixel_clock_parameter_v1_7` (16 bytes): pixclk_100hz, pll_id,
    /// encoderobjid, encoder_mode, miscinfo, crtc_id, deep_color_ratio,
    /// reserved1[2], reserved2. `dcn31_program_pix_clk` sends PHY PLLs with
    /// SET_XTALIN_REF_SRC (miscinfo bits 0x00) and no genlock, YUV420 when asked.
    pub fn v1_7(&self) -> Option<[u8; 16]> {
        let mut b = [0u8; 16];
        let pll = self.pll.atom()?;
        if self.otg > 5 { return None; }
        b[0..4].copy_from_slice(&self.pixel_100hz.to_le_bytes());
        b[4] = pll; b[5] = self.encoder_object; b[6] = self.signal.atom_encoder_mode(false);
        let mut misc = 0u8;
        if self.yuv420 && self.pll != Pll::DpDto { misc |= 0x04; }
        if self.signal == Signal::DviDual { misc |= 0x08; }
        b[7] = misc; b[8] = self.otg;
        // dcn31_program_pix_clk sets the colour depth for HDMI only (24 bpp otherwise).
        b[9] = if self.signal == Signal::Hdmi { self.depth.atom_deep_color() } else { 0 };
        Some(b)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmdError {
    /// The table's content revision is one only DMUB runs (amdgpu's fallback).
    NeedsDmub { table: u8, crev: u8 },
    BadParameter(&'static str),
    Atom(AtomError),
}
impl From<AtomError> for CmdError { fn from(e: AtomError) -> Self { CmdError::Atom(e) } }

/// Little-endian dwords of a parameter block, as the interpreter's PS window.
fn dwords<const N: usize>(b: &[u8], out: &mut [u32; N]) -> usize {
    let n = b.len().div_ceil(4);
    for (i, w) in out.iter_mut().enumerate().take(n) {
        let mut d = [0u8; 4];
        for (j, x) in d.iter_mut().enumerate() { *x = *b.get(i * 4 + j).unwrap_or(&0); }
        *w = u32::from_le_bytes(d);
    }
    n
}

/// The VBIOS's command tables, with the scratch and workspace the interpreter
/// needs kept across calls (amdgpu keeps one scratch area per device).
pub struct Bios<'r, 'b> {
    pub interp: Interpreter<'r>,
    pub scratch: &'b mut [u32],
    pub work: &'b mut [u32],
    /// Bytecode steps one call may take.
    pub budget: u32,
    /// What the calls did, summed.
    pub stats: Stats,
    pub calls: u32,
}
impl<'r, 'b> Bios<'r, 'b> {
    pub fn new(interp: Interpreter<'r>, scratch: &'b mut [u32], work: &'b mut [u32], budget: u32) -> Self {
        Bios { interp, scratch, work, budget, stats: Stats::default(), calls: 0 }
    }
    fn crev(&self, table: u8) -> Result<u8, CmdError> { Ok(self.interp.table(table)?.2) }
    fn run(&mut self, host: &mut impl Host, table: u8, ps: &mut [u32]) -> Result<Stats, CmdError> {
        let st = self.interp.run(host, table, ps, self.scratch, self.work, self.budget)?;
        let t = &mut self.stats;
        t.steps += st.steps; t.reads += st.reads; t.writes += st.writes; t.delay_us += st.delay_us; t.calls += st.calls;
        t.ignored += st.ignored; t.ended_on_unknown += st.ended_on_unknown;
        self.calls += 1;
        Ok(st)
    }

    /// `transmitter_control_v1_6` / `_v1_7` by the table's content revision.
    pub fn transmitter(&mut self, host: &mut impl Host, t: &Transmitter) -> Result<Stats, CmdError> {
        let table = atom::table::DIG1_TRANSMITTER_CONTROL;
        let mut ps = [0u32; 15];
        let n = match self.crev(table)? {
            6 => dwords(&t.v1_6(), &mut ps),
            7 => dwords(&t.v1_7(), &mut ps),
            crev => return Err(CmdError::NeedsDmub { table, crev }),
        };
        self.run(host, table, &mut ps[..n])
    }

    /// `encoder_control_digx_v1_5` (content revision 5 only).
    pub fn encoder_setup(&mut self, host: &mut impl Host, e: &EncoderSetup) -> Result<Stats, CmdError> {
        let table = atom::table::DIGX_ENCODER_CONTROL;
        match self.crev(table)? { 5 => {}, crev => return Err(CmdError::NeedsDmub { table, crev }) }
        let mut ps = [0u32; 3];
        let n = dwords(&e.v1_5(), &mut ps);
        self.run(host, table, &mut ps[..n])
    }

    /// `set_pixel_clock_v7` (content revision 7 only).
    pub fn set_pixel_clock(&mut self, host: &mut impl Host, p: &PixelClock) -> Result<Stats, CmdError> {
        let table = atom::table::SET_PIXEL_CLOCK;
        match self.crev(table)? { 7 => {}, crev => return Err(CmdError::NeedsDmub { table, crev }) }
        let b = p.v1_7().ok_or(CmdError::BadParameter("pll_or_controller"))?;
        let mut ps = [0u32; 4];
        let n = dwords(&b, &mut ps);
        self.run(host, table, &mut ps[..n])
    }
}
