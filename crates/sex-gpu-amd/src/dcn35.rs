// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! DCN 3.5.1 registers the modeset (slice A5c) writes, from AMD's
//! `dcn_3_5_1_offset.h` / `dcn_3_5_1_sh_mask.h`: dword offsets inside their DCN
//! segment and the fields' masks. Instance strides are the headers' own
//! (DIG0 0x2093 -> DIG1 0x21B7, OTG0 0x1B2A -> OTG1 0x1BAA, ...).
//!
//! Segment 2 holds everything but DCCG (segment 1). The segment bases are the
//! ones `regs` and `refresh` already use (IP discovery gives the real ones;
//! amdgpu reads them from there).

use crate::Mmio;

pub use crate::refresh::SEG1;
pub use crate::regs::SEG2;
pub const fn s1(reg: u32) -> u32 { (SEG1 + reg) * 4 }
pub const fn s2(reg: u32) -> u32 { (SEG2 + reg) * 4 }

/// Write `val` into the field `mask` of `v`.
pub const fn field(v: u32, mask: u32, val: u32) -> u32 { (v & !mask) | ((val << mask.trailing_zeros()) & mask) }
pub const fn get(v: u32, mask: u32) -> u32 { (v & mask) >> mask.trailing_zeros() }
/// amdgpu's REG_UPDATE_N: read, change the named fields, write back.
pub fn update(m: &mut impl Mmio, reg: u32, fields: &[(u32, u32)]) {
    let mut v = m.read(reg);
    for &(mask, val) in fields { v = field(v, mask, val); }
    m.write(reg, v);
}
/// amdgpu's REG_SET_N: the named fields over an initial 0.
pub fn set(m: &mut impl Mmio, reg: u32, fields: &[(u32, u32)]) {
    let mut v = 0;
    for &(mask, val) in fields { v = field(v, mask, val); }
    m.write(reg, v);
}

/// DIG front end / back end, DP and HDMI blocks: one instance per DIG (A..E).
pub mod dig {
    pub const STRIDE: u32 = 0x124;
    pub const fn at(inst: u32, reg: u32) -> u32 { super::s2(reg + inst * STRIDE) }

    pub const FE_CNTL: u32 = 0x2093;
    pub const SOURCE_SELECT: u32 = 0x7;
    pub const STEREOSYNC_SELECT: u32 = 0x70;
    pub const STEREOSYNC_GATE_EN: u32 = 1 << 8;
    /// `enc1_stream_encoder_set_stream_attribute_helper` updates TMDS_PIXEL_ENCODING
    /// and TMDS_COLOR_FORMAT "in DIG_FE_CNTL", but DCN 3.5's mask list takes
    /// those fields from HDMI_CONTROL (bit 12, bits 14:13). amdgpu's REG_UPDATE
    /// therefore writes those bit positions of DIG_FE_CNTL; so do we.
    pub const FE_CNTL_TMDS_PIXEL_ENCODING_AS_LINUX: u32 = 1 << 12;
    pub const FE_CNTL_TMDS_COLOR_FORMAT_AS_LINUX: u32 = 0x6000;
    pub const FE_CLK_CNTL: u32 = 0x2094;
    pub const FE_MODE: u32 = 0x7;
    pub const FE_CLK_EN: u32 = 1 << 4;
    pub const FE_SYMCLK_FE_G_CLOCK_ON: u32 = 1 << 11;
    pub const FE_EN_CNTL: u32 = 0x2095;
    pub const FE_ENABLE: u32 = 1 << 0;
    pub const FIFO_CTRL0: u32 = 0x209B;
    pub const FIFO_ENABLE: u32 = 1 << 0;
    pub const FIFO_RESET: u32 = 1 << 1;
    pub const FIFO_READ_START_LEVEL: u32 = 0x7C;
    pub const FIFO_OUTPUT_PIXEL_MODE: u32 = 1 << 8;
    pub const FIFO_RESET_DONE: u32 = 1 << 20;
    pub const HDMI_CONTROL: u32 = 0x209E;
    pub const HDMI_KEEPOUT_MODE: u32 = 1 << 0;
    pub const HDMI_DATA_SCRAMBLE_EN: u32 = 1 << 1;
    pub const HDMI_CLOCK_CHANNEL_RATE: u32 = 1 << 2;
    pub const HDMI_NO_EXTRA_NULL_PACKET_FILLED: u32 = 1 << 3;
    pub const HDMI_PACKET_GEN_VERSION: u32 = 1 << 4;
    pub const TMDS_PIXEL_ENCODING: u32 = 1 << 12;
    pub const TMDS_COLOR_FORMAT: u32 = 0x6000;
    pub const HDMI_DEEP_COLOR_ENABLE: u32 = 1 << 24;
    pub const HDMI_DEEP_COLOR_DEPTH: u32 = 0x3000_0000;
    pub const HDMI_VBI_PACKET_CONTROL: u32 = 0x20A2;
    pub const HDMI_NULL_SEND: u32 = 1 << 0;
    pub const HDMI_GC_SEND: u32 = 1 << 4;
    pub const HDMI_GC_CONT: u32 = 1 << 5;
    pub const HDMI_ACP_SEND: u32 = 1 << 12;
    pub const HDMI_INFOFRAME_CONTROL0: u32 = 0x20A3;
    pub const HDMI_AUDIO_INFO_SEND: u32 = 1 << 4;
    pub const HDMI_INFOFRAME_CONTROL1: u32 = 0x20A4;
    pub const HDMI_AUDIO_INFO_LINE: u32 = 0x3F00;
    pub const HDMI_GC: u32 = 0x20A8;
    pub const HDMI_GC_AVMUTE: u32 = 1 << 0;
    pub const BE_CLK_CNTL: u32 = 0x20BB;
    pub const BE_MODE: u32 = 0x7;
    pub const BE_CLK_EN: u32 = 1 << 4;
    pub const BE_CNTL: u32 = 0x20BC;
    pub const FE_SOURCE_SELECT: u32 = 0x7F00;

    pub const DP_LINK_CNTL: u32 = 0x211E;
    pub const DP_LINK_TRAINING_COMPLETE: u32 = 1 << 4;
    pub const DP_PIXEL_FORMAT: u32 = 0x211F;
    pub const DP_PIXEL_ENCODING: u32 = 0x7;
    pub const DP_COMPONENT_DEPTH: u32 = 0x0700_0000;
    pub const DP_PIXEL_PER_CYCLE_PROCESSING_MODE: u32 = 1 << 30;
    pub const DP_MSA_COLORIMETRY: u32 = 0x2120;
    pub const DP_MSA_MISC0: u32 = 0xFF00_0000;
    pub const DP_CONFIG: u32 = 0x2121;
    pub const DP_UDI_LANES: u32 = 0x3;
    pub const DP_VID_STREAM_CNTL: u32 = 0x2122;
    pub const DP_VID_STREAM_ENABLE: u32 = 1 << 0;
    pub const DP_VID_STREAM_DIS_DEFER: u32 = 0x300;
    pub const DP_VID_STREAM_STATUS: u32 = 1 << 16;
    pub const DP_STEER_FIFO: u32 = 0x2123;
    pub const DP_STEER_FIFO_RESET: u32 = 1 << 0;
    pub const DP_MSA_MISC: u32 = 0x2124;
    pub const DP_DPHY_INTERNAL_CTRL: u32 = 0x2125;
    pub const DP_VID_TIMING: u32 = 0x2126;
    pub const DP_VID_M_N_GEN_EN: u32 = 1 << 8;
    pub const DP_VID_N_MUL: u32 = 0xC00;
    pub const DP_VID_N: u32 = 0x2127;
    pub const DP_VID_M: u32 = 0x2128;
    pub const DP_VID_MN: u32 = 0x00FF_FFFF;
    pub const DP_LINK_FRAMING_CNTL: u32 = 0x2129;
    pub const DP_IDLE_BS_INTERVAL: u32 = 0x3_FFFF;
    pub const DP_VBID_DISABLE: u32 = 1 << 24;
    pub const DP_VID_ENHANCED_FRAME_MODE: u32 = 1 << 28;
    pub const DP_DPHY_CNTL: u32 = 0x212D;
    pub const DPHY_BYPASS: u32 = 1 << 16;
    pub const DP_DPHY_TRAINING_PATTERN_SEL: u32 = 0x212E;
    pub const DP_DPHY_PRBS_CNTL: u32 = 0x2133;
    pub const DPHY_PRBS_EN: u32 = 1 << 0;
    pub const DP_DPHY_SCRAM_CNTL: u32 = 0x2134;
    pub const DPHY_SCRAMBLER_ADVANCE: u32 = 1 << 4;
    pub const DPHY_SCRAMBLER_BS_COUNT: u32 = 0x3_FF00;
    pub const DP_SEC_FRAMING4: u32 = 0x2146;
    pub const DP_SST_SDP_SPLITTING: u32 = 1 << 0;
    pub const DP_MSA_TIMING_PARAM1: u32 = 0x2162;
    pub const DP_MSA_TIMING_PARAM2: u32 = 0x2163;
    pub const DP_MSA_TIMING_PARAM3: u32 = 0x2164;
    pub const DP_MSA_TIMING_PARAM4: u32 = 0x2165;
    pub const LO16: u32 = 0x0000_FFFF;
    pub const HI16: u32 = 0xFFFF_0000;
    pub const LO15: u32 = 0x0000_7FFF;
    pub const BIT15: u32 = 1 << 15;
    pub const HI15: u32 = 0x7FFF_0000;
    pub const BIT31: u32 = 1 << 31;

    /// DIGn_STREAM_MAPPER_CONTROL: stride 1 (DIG0 0x1F0D .. DIG4 0x1F11).
    pub const STREAM_MAPPER_CONTROL: u32 = 0x1F0D;
    pub const DIG_STREAM_LINK_TARGET: u32 = 0x7;
    pub const fn mapper(inst: u32) -> u32 { super::s2(STREAM_MAPPER_CONTROL + inst) }
}

/// OTG (timing generator), stride 0x80.
pub mod otg {
    pub const STRIDE: u32 = 0x80;
    pub const fn at(inst: u32, reg: u32) -> u32 { super::s2(reg + inst * STRIDE) }
    pub const H_TOTAL: u32 = 0x1B2A;
    pub const H_BLANK_START_END: u32 = 0x1B2B;
    pub const H_SYNC_A: u32 = 0x1B2C;
    pub const H_SYNC_A_CNTL: u32 = 0x1B2D;
    pub const H_TIMING_CNTL: u32 = 0x1B2E;
    pub const H_TIMING_DIV_MODE: u32 = 0x3;
    pub const H_TIMING_DIV_MODE_MANUAL: u32 = 1 << 8;
    pub const V_TOTAL: u32 = 0x1B2F;
    pub const V_TOTAL_MIN: u32 = 0x1B30;
    pub const V_TOTAL_MAX: u32 = 0x1B31;
    pub const V_TOTAL_CONTROL: u32 = 0x1B33;
    pub const V_TOTAL_MIN_SEL: u32 = 1 << 0;
    pub const V_TOTAL_MAX_SEL: u32 = 1 << 1;
    pub const FORCE_LOCK_ON_EVENT: u32 = 1 << 4;
    pub const SET_V_TOTAL_MIN_MASK: u32 = 0xFFFF_0000;
    pub const V_COUNT_STOP_CONTROL: u32 = 0x1B34;
    pub const V_COUNT_STOP_CONTROL2: u32 = 0x1B35;
    /// optc35_construct: max_v_total = OTG_V_TOTAL mask + 1.
    pub const MAX_V_TOTAL: u32 = 0x8000;
    pub const V_BLANK_START_END: u32 = 0x1B38;
    pub const V_SYNC_A: u32 = 0x1B39;
    pub const V_SYNC_A_CNTL: u32 = 0x1B3A;
    pub const CONTROL: u32 = 0x1B43;
    pub const MASTER_EN: u32 = 1 << 0;
    pub const OUT_MUX: u32 = 0x30_0000;
    /// OUT_MUX_DIO (enum otg_out_mux_dest).
    pub const OUT_MUX_DIO: u32 = 0;
    pub const DISABLE_POINT_CNTL: u32 = 0x300;
    pub const START_POINT_CNTL: u32 = 1 << 12;
    pub const FIELD_NUMBER_CNTL: u32 = 1 << 13;
    pub const CURRENT_MASTER_EN_STATE: u32 = 1 << 16;
    pub const INTERLACE_CONTROL: u32 = 0x1B45;
    pub const INTERLACE_ENABLE: u32 = 1 << 0;
    pub const VERT_SYNC_CONTROL: u32 = 0x1B53;
    pub const AUTO_FORCE_VSYNC_MODE: u32 = 0x3_0000;
    pub const STATIC_SCREEN_CONTROL: u32 = 0x1B80;
    pub const STATIC_SCREEN_EVENT_MASK: u32 = 0xFFFF;
    pub const STATIC_SCREEN_FRAME_COUNT: u32 = 0xFF_0000;
    pub const CLOCK_CONTROL: u32 = 0x1B84;
    pub const CLOCK_EN: u32 = 1 << 0;
    pub const CLOCK_GATE_DIS: u32 = 1 << 1;
    pub const CLOCK_ON: u32 = 1 << 8;
    pub const BUSY: u32 = 1 << 16;
    pub const VSTARTUP_PARAM: u32 = 0x1B85;
    pub const VSTARTUP_START: u32 = 0x3FF;
    pub const VUPDATE_PARAM: u32 = 0x1B86;
    pub const VUPDATE_OFFSET: u32 = 0xFFFF;
    pub const VUPDATE_WIDTH: u32 = 0x3FF_0000;
    pub const VREADY_PARAM: u32 = 0x1B87;
    pub const VREADY_OFFSET: u32 = 0xFFFF;
    pub const LO15: u32 = 0x7FFF;
    pub const HI15: u32 = 0x7FFF_0000;
    pub const POL: u32 = 1 << 0;
}

/// ODM / OPTC input side, one per OTG, stride 0x10.
pub mod odm {
    pub const STRIDE: u32 = 0x10;
    pub const fn at(inst: u32, reg: u32) -> u32 { super::s2(reg + inst * STRIDE) }
    pub const INPUT_GLOBAL_CONTROL: u32 = 0x1ACA;
    pub const UNDERFLOW_OCCURRED_STATUS: u32 = 1 << 10;
    pub const UNDERFLOW_CLEAR: u32 = 1 << 12;
    pub const DATA_SOURCE_SELECT: u32 = 0x1ACB;
    pub const NUM_OF_INPUT_SEGMENT: u32 = 0x3;
    pub const SEG0_SRC_SEL: u32 = 0xF_0000;
    pub const SEG1_SRC_SEL: u32 = 0xF0_0000;
    pub const SEG2_SRC_SEL: u32 = 0xF00_0000;
    pub const SEG3_SRC_SEL: u32 = 0xF000_0000;
    pub const DATA_FORMAT_CONTROL: u32 = 0x1ACC;
    pub const DATA_FORMAT: u32 = 0x3;
    pub const WIDTH_CONTROL: u32 = 0x1ACE;
    pub const SEGMENT_WIDTH: u32 = 0x1FFF;
    pub const INPUT_CLOCK_CONTROL: u32 = 0x1ACF;
    pub const INPUT_CLK_GATE_DIS: u32 = 1 << 0;
    pub const INPUT_CLK_EN: u32 = 1 << 1;
    pub const INPUT_CLK_ON: u32 = 1 << 2;
    pub const MEMORY_CONFIG: u32 = 0x1AD0;
    pub const MEM_SEL: u32 = 0xFFFF;
}

/// VTGn_CONTROL (the OTG's vertical timing generator), stride 1.
pub mod vtg {
    pub const fn control(inst: u32) -> u32 { super::s2(CONTROL + inst) }
    pub const CONTROL: u32 = 0x0537;
    pub const FP2: u32 = 0x7FFF;
    pub const VCOUNT_INIT: u32 = 0x7FFF_0000;
    pub const ENABLE: u32 = 1 << 31;
}

/// OPP: display pattern generator (DPG), pipe control, FMT. Stride 0x5A.
pub mod opp {
    pub const STRIDE: u32 = 0x5A;
    pub const fn at(inst: u32, reg: u32) -> u32 { super::s2(reg + inst * STRIDE) }
    pub const FMT_422_CONTROL: u32 = 0x1849;
    pub const FMT_LEFT_EDGE_EXTRA_PIXEL_COUNT: u32 = 1 << 0;
    pub const DPG_CONTROL: u32 = 0x1854;
    pub const DPG_EN: u32 = 1 << 0;
    pub const DPG_MODE: u32 = 0x70;
    pub const DPG_RAMP_CONTROL: u32 = 0x1855;
    pub const DPG_DIMENSIONS: u32 = 0x1856;
    pub const DPG_ACTIVE_HEIGHT: u32 = 0x3FFF;
    pub const DPG_ACTIVE_WIDTH: u32 = 0x3FFF_0000;
    pub const DPG_COLOUR_R_CR: u32 = 0x1857;
    pub const DPG_COLOUR_G_Y: u32 = 0x1858;
    pub const DPG_COLOUR_B_CB: u32 = 0x1859;
    pub const DPG_COLOUR0: u32 = 0xFFFF;
    pub const DPG_COLOUR1: u32 = 0xFFFF_0000;
    pub const DPG_OFFSET_SEGMENT: u32 = 0x185A;
    pub const DPG_X_OFFSET: u32 = 0x3FFF;
    pub const DPG_SEGMENT_WIDTH: u32 = 0x3FFF_0000;
    pub const OPP_PIPE_CONTROL: u32 = 0x188C;
    pub const OPP_PIPE_CLOCK_EN: u32 = 1 << 0;
    /// TEST_PATTERN_MODE_HORIZONTALBARS (hw_shared.h).
    pub const MODE_HORIZONTALBARS: u32 = 4;
}

/// DCCG (segment 1).
pub mod dccg {
    use super::s1;
    pub const PHYPLL_PIXCLK_RESYNC_CNTL: u32 = 0x0040;
    pub const PHYPLL_DCCG_DEEP_COLOR_CNTL: u32 = 0x30;
    pub const fn resync(pll: u32) -> u32 { s1(PHYPLL_PIXCLK_RESYNC_CNTL + pll) }
    pub const DENTIST_DISPCLK_CNTL: u32 = 0x0064;
    pub const DENTIST_DISPCLK_CHG_DONE: u32 = 1 << 19;
    pub const GATE_DISABLE_CNTL5: u32 = 0x0069;
    /// SYMCLKA..E_ROOT_GATE_DISABLE at bits 18..22, SYMCLKA..E_FE_ROOT_GATE_DISABLE at 24..28.
    pub const fn symclk_root_gate(be: u32) -> u32 { 1 << (18 + be) }
    pub const fn symclk_fe_root_gate(fe: u32) -> u32 { 1 << (24 + fe) }
    pub const OTG_PIXEL_RATE_DIV: u32 = 0x006F;
    /// OTGn_PIXEL_RATE_DIVK1 (1 bit) and DIVK2 (2 bits), 3 bits per OTG.
    pub const fn divk1(otg: u32) -> u32 { 1 << (3 * otg) }
    pub const fn divk2(otg: u32) -> u32 { 0x6 << (3 * otg) }
    pub const PIXEL_RATE_CNTL: u32 = 0x0080;
    pub const DP_DTO_PHASE: u32 = 0x0081;
    pub const DP_DTO_MODULO: u32 = 0x0082;
    pub const fn per_otg(otg: u32, reg: u32) -> u32 { s1(reg + otg * 4) }
    pub const DP_DTO_ENABLE: u32 = 1 << 4;
    pub const PIPE_DTO_SRC_SEL: u32 = 0x3000;
    /// SYMCLKA_CLOCK_ENABLE .. SYMCLKE_CLOCK_ENABLE, stride 1.
    pub const SYMCLK_CLOCK_ENABLE: u32 = 0x00A0;
    pub const fn symclk(i: u32) -> u32 { s1(SYMCLK_CLOCK_ENABLE + i) }
    pub const SYMCLK_EN: u32 = 1 << 0;
    pub const SYMCLK_FE_EN: u32 = 1 << 4;
    pub const SYMCLK_FE_SRC_SEL: u32 = 0x700;
}
