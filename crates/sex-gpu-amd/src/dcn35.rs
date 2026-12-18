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

/// MPC lives in DCN segment 3. amdgpu takes the base from IP discovery; the
/// DCN 3.5.1 value is not in any header we have, so [`SEG3_GUESS`] is the
/// segment-3 base of the DCN 3.1 family (yellow carp: 0x12, 0xC0, 0x34C0,
/// 0x9000), whose segment 1 and 2 bases match the ones this crate already
/// uses. Callers that read IP discovery pass the real base instead (ledger G2).
pub const SEG3_GUESS: u32 = 0x9000;
pub const fn s3(seg3: u32, reg: u32) -> u32 { (seg3 + reg) * 4 }

/// Highest dword offset touched in MPC (segment 3): instance 3's MCM 3DLUT mode.
pub const MPC_MAX_DWORD: u32 = mpc::MCM_3DLUT_MODE + 3 * mpc::MCM_STRIDE;

/// True when `reg_bytes` (e.g. `AMD_REGISTERS`) covers segment 2 DCN registers
/// up through PWRSEQ and segment 3 MPC registers at `seg3`.
pub const fn registers_ready(reg_bytes: u64, seg3: u32) -> bool {
    let min_seg2 = crate::backlight::pwrseq(1, crate::backlight::BL_PWM_GRP1_REG_LOCK) as u64 + 4;
    let max_seg3 = (seg3 as u64 + MPC_MAX_DWORD as u64 + 1) * 4;
    reg_bytes >= min_seg2 && max_seg3 <= reg_bytes
}

/// Resolves DCN segment 3 (MPC base in dwords) from IP discovery when present
/// and fitting inside `reg_bytes`, otherwise safely falling back to [`SEG3_GUESS`].
pub fn resolve_seg3(discovery: Option<&crate::discovery::Discovery<'_>>, reg_bytes: u64) -> (u32, bool) {
    if let Some(d) = discovery {
        if let Some(seg3) = d.find(crate::discovery::hw::DMU, 0).and_then(|ip| ip.base(3)) {
            if seg3 != 0 && registers_ready(reg_bytes, seg3) {
                return (seg3, true);
            }
        }
    }
    (SEG3_GUESS, false)
}

/// HUBP / HUBPREQ / HUBPRET (one stride for all three), segment 2.
pub mod hubp {
    pub const STRIDE: u32 = 0xDC;
    pub const fn at(inst: u32, reg: u32) -> u32 { super::s2(reg + inst * STRIDE) }
    pub const SURFACE_CONFIG: u32 = 0x5E5;
    pub const SURFACE_PIXEL_FORMAT: u32 = 0x7F;
    pub const ROTATION_ANGLE: u32 = 0x300;
    pub const H_MIRROR_EN: u32 = 1 << 10;
    pub const ALPHA_PLANE_EN: u32 = 1 << 11;
    pub const ADDR_CONFIG: u32 = 0x5E6;
    pub const NUM_PIPES: u32 = 0x7;
    pub const PIPE_INTERLEAVE: u32 = 0xC0;
    pub const MAX_COMPRESSED_FRAGS: u32 = 0x3000;
    pub const NUM_PKRS: u32 = 0x7_0000;
    pub const TILING_CONFIG: u32 = 0x5E7;
    pub const SW_MODE: u32 = 0x1F;
    pub const META_LINEAR: u32 = 1 << 9;
    pub const PIPE_ALIGNED: u32 = 1 << 11;
    pub const PRI_VIEWPORT_START: u32 = 0x5E9;
    pub const PRI_VIEWPORT_DIMENSION: u32 = 0x5EA;
    pub const PRI_VIEWPORT_START_C: u32 = 0x5EB;
    pub const PRI_VIEWPORT_DIMENSION_C: u32 = 0x5EC;
    pub const SEC_VIEWPORT_START: u32 = 0x5ED;
    pub const SEC_VIEWPORT_DIMENSION: u32 = 0x5EE;
    pub const SEC_VIEWPORT_START_C: u32 = 0x5EF;
    pub const SEC_VIEWPORT_DIMENSION_C: u32 = 0x5F0;
    /// X_START / WIDTH and Y_START / HEIGHT share one layout.
    pub const VP_LO: u32 = 0x3FFF;
    pub const VP_HI: u32 = 0x3FFF_0000;
    pub const REQ_SIZE_CONFIG: u32 = 0x5F1;
    pub const REQ_SIZE_CONFIG_C: u32 = 0x5F2;
    pub const DCHUBP_CNTL: u32 = 0x5F3;
    pub const BLANK_EN: u32 = 1 << 0;
    pub const VTG_SEL: u32 = 0xF0;
    pub const VREADY_AT_OR_AFTER_VSYNC: u32 = 1 << 8;
    pub const TTU_DISABLE: u32 = 1 << 12;
    pub const CLK_CNTL: u32 = 0x5F4;
    pub const CLOCK_ENABLE: u32 = 1 << 0;
    pub const FGCG_REP_DIS: u32 = 1 << 24;
    pub const HUBPREQ_DEBUG_DB: u32 = 0x5F8;
    pub const HUBPREQ_DEBUG: u32 = 0x5F9;
    pub const SURFACE_PITCH: u32 = 0x607;
    pub const PITCH: u32 = 0x3FFF;
    pub const META_PITCH: u32 = 0x3FFF_0000;
    pub const VMID_SETTINGS_0: u32 = 0x609;
    pub const VMID: u32 = 0xF;
    pub const PRIMARY_SURFACE_ADDRESS: u32 = 0x60A;
    pub const PRIMARY_SURFACE_ADDRESS_HIGH: u32 = 0x60B;
    pub const ADDRESS_HIGH: u32 = 0xFFFF;
    pub const SURFACE_CONTROL: u32 = 0x61A;
    pub const PRIMARY_SURFACE_TMZ: u32 = 1 << 0;
    pub const PRIMARY_SURFACE_DCC_EN: u32 = 1 << 1;
    pub const PRIMARY_SURFACE_DCC_IND_BLK: u32 = 0xC;
    pub const PRIMARY_SURFACE_DCC_IND_BLK_C: u32 = 0x60;
    pub const SECONDARY_SURFACE_DCC_EN: u32 = 1 << 9;
    pub const SECONDARY_SURFACE_DCC_IND_BLK: u32 = 0xC00;
    pub const SECONDARY_SURFACE_DCC_IND_BLK_C: u32 = 0x6000;
    pub const PRIMARY_META_SURFACE_TMZ: u32 = 1 << 16;
    pub const FLIP_CONTROL: u32 = 0x61B;
    pub const SURFACE_FLIP_TYPE: u32 = 1 << 1;
    pub const FLIP_MODE_FOR_STEREOSYNC: u32 = 0x3000;
    pub const FLIP_IN_STEREOSYNC: u32 = 1 << 16;
    pub const DCN_EXPANSION_MODE: u32 = 0x628;
    pub const DCN_TTU_QOS_WM: u32 = 0x629;
    pub const DCN_GLOBAL_TTU_CNTL: u32 = 0x62A;
    pub const DCN_SURF0_TTU_CNTL0: u32 = 0x62B;
    pub const DCN_SURF0_TTU_CNTL1: u32 = 0x62C;
    pub const DCN_SURF1_TTU_CNTL0: u32 = 0x62D;
    pub const DCN_SURF1_TTU_CNTL1: u32 = 0x62E;
    pub const DCN_CUR0_TTU_CNTL0: u32 = 0x62F;
    pub const DCN_CUR0_TTU_CNTL1: u32 = 0x630;
    pub const DCN_CUR1_TTU_CNTL1: u32 = 0x632;
    pub const DCN_DMDATA_VM_CNTL: u32 = 0x633;
    pub const BLANK_OFFSET_0: u32 = 0x643;
    pub const BLANK_OFFSET_1: u32 = 0x644;
    pub const DST_DIMENSIONS: u32 = 0x645;
    pub const DST_AFTER_SCALER: u32 = 0x646;
    pub const PREFETCH_SETTINGS: u32 = 0x647;
    pub const PREFETCH_SETTINGS_C: u32 = 0x648;
    pub const VBLANK_PARAMETERS_0: u32 = 0x649;
    pub const VBLANK_PARAMETERS_1: u32 = 0x64A;
    pub const VBLANK_PARAMETERS_2: u32 = 0x64B;
    pub const VBLANK_PARAMETERS_3: u32 = 0x64C;
    pub const VBLANK_PARAMETERS_4: u32 = 0x64D;
    pub const FLIP_PARAMETERS_0: u32 = 0x64E;
    pub const FLIP_PARAMETERS_1: u32 = 0x64F;
    pub const FLIP_PARAMETERS_2: u32 = 0x650;
    pub const NOM_PARAMETERS_0: u32 = 0x651;
    pub const NOM_PARAMETERS_1: u32 = 0x652;
    pub const NOM_PARAMETERS_2: u32 = 0x653;
    pub const NOM_PARAMETERS_3: u32 = 0x654;
    pub const NOM_PARAMETERS_4: u32 = 0x655;
    pub const NOM_PARAMETERS_5: u32 = 0x656;
    pub const NOM_PARAMETERS_6: u32 = 0x657;
    pub const NOM_PARAMETERS_7: u32 = 0x658;
    pub const PER_LINE_DELIVERY_PRE: u32 = 0x659;
    pub const PER_LINE_DELIVERY: u32 = 0x65A;
    pub const REF_FREQ_TO_PIX_FREQ: u32 = 0x65C;
    pub const HUBPRET_CONTROL: u32 = 0x66C;
    pub const DET_BUF_PLANE1_BASE_ADDRESS: u32 = 0x7FF0;
    pub const CROSSBAR_SRC_Y_G: u32 = 0xC_0000;
    pub const CROSSBAR_SRC_CB_B: u32 = 0x30_0000;
    pub const CROSSBAR_SRC_CR_R: u32 = 0xC0_0000;
    /// SURFACE_PIXEL_FORMAT_GRPH_ARGB8888 as DCN's hardware encodes it.
    pub const PIXEL_FORMAT_ARGB8888: u32 = 8;
}

/// DPP (CNVC, DSCL, CM), segment 2.
pub mod dpp {
    pub const STRIDE: u32 = 0x16B;
    pub const fn at(inst: u32, reg: u32) -> u32 { super::s2(reg + inst * STRIDE) }
    pub const DPP_CONTROL: u32 = 0xCC5;
    pub const DPP_CLOCK_ENABLE: u32 = 1 << 4;
    pub const CNVC_SURFACE_PIXEL_FORMAT: u32 = 0xCCF;
    pub const CNVC_PIXEL_FORMAT: u32 = 0x7F;
    pub const CNVC_ALPHA_PLANE_ENABLE: u32 = 1 << 8;
    pub const FORMAT_CONTROL: u32 = 0xCD0;
    pub const FORMAT_EXPANSION_MODE: u32 = 1 << 0;
    pub const FORMAT_CNV16: u32 = 1 << 4;
    pub const ALPHA_EN: u32 = 1 << 8;
    pub const CNVC_BYPASS: u32 = 1 << 12;
    pub const CNVC_BYPASS_MSB_ALIGN: u32 = 1 << 13;
    pub const CLAMP_POSITIVE: u32 = 1 << 16;
    pub const CLAMP_POSITIVE_C: u32 = 1 << 17;
    pub const FORMAT_CROSSBAR_R: u32 = 0x300_0000;
    pub const FORMAT_CROSSBAR_G: u32 = 0xC00_0000;
    pub const FORMAT_CROSSBAR_B: u32 = 0x3000_0000;
    pub const FCNV_FP_BIAS_R: u32 = 0xCD1;
    pub const FCNV_FP_SCALE_R: u32 = 0xCD4;
    pub const FCNV: u32 = 0x7_FFFF;
    pub const PRE_DEALPHA: u32 = 0xCDE;
    pub const PRE_DEGAM: u32 = 0xCED;
    pub const PRE_DEGAM_MODE: u32 = 0x3;
    pub const PRE_DEGAM_SELECT: u32 = 0x70;
    pub const PRE_REALPHA: u32 = 0xCEE;
    pub const PRE_EN: u32 = 1 << 0;
    pub const PRE_ABLND_EN: u32 = 1 << 4;
    pub const SCL_MODE: u32 = 0xCFB;
    pub const DSCL_MODE: u32 = 0x7;
    pub const DSCL_CONTROL: u32 = 0xCFD;
    pub const SCL_BOUNDARY_MODE: u32 = 1 << 0;
    pub const DSCL_AUTOCAL: u32 = 0xD0C;
    pub const AUTOCAL_MODE: u32 = 0x3;
    pub const AUTOCAL_NUM_PIPE: u32 = 0x300;
    pub const AUTOCAL_PIPE_ID: u32 = 0x3000;
    pub const RECOUT_START: u32 = 0xD11;
    pub const RECOUT_START_X: u32 = 0x1FFF;
    pub const RECOUT_START_Y: u32 = 0x1FFF_0000;
    pub const RECOUT_SIZE: u32 = 0xD12;
    pub const MPC_SIZE: u32 = 0xD13;
    pub const SIZE_W: u32 = 0x3FFF;
    pub const SIZE_H: u32 = 0x3FFF_0000;
    pub const LB_DATA_FORMAT: u32 = 0xD14;
    pub const INTERLEAVE_EN: u32 = 1 << 0;
    pub const LB_DATA_FORMAT_ALPHA_EN: u32 = 1 << 4;
    pub const LB_MEMORY_CTRL: u32 = 0xD15;
    pub const MEMORY_CONFIG: u32 = 0x3;
    pub const LB_MAX_PARTITIONS: u32 = 0x3F00;
    pub const DSCL_MEM_PWR_CTRL: u32 = 0xD17;
    pub const LUT_MEM_PWR_FORCE: u32 = 0x3;
    pub const DSCL_MEM_PWR_STATUS: u32 = 0xD18;
    pub const LUT_MEM_PWR_STATE: u32 = 0x3;
    pub const CM_CONTROL: u32 = 0xD20;
    pub const CM_BYPASS: u32 = 1 << 0;
    pub const CM_POST_CSC_CONTROL: u32 = 0xD21;
    pub const CM_GAMUT_REMAP_CONTROL: u32 = 0xD2E;
    pub const CM_GAMCOR_CONTROL: u32 = 0xD3D;
    pub const MODE2: u32 = 0x3;
    /// dpp_input_csc / gamut remap / gamcor "bypass" and EXPANSION_MODE_ZERO.
    pub const EXPANSION_MODE_ZERO: u32 = 1;
    /// dcn32 caps: max_lb_partitions.
    pub const MAX_LB_PARTITIONS: u32 = 31;
    /// FCNV_FP_SCALE for 1.0 (`dpp35_program_bias_and_scale_fcnv` with no plane bias).
    pub const FCNV_SCALE_ONE: u32 = 0x1F000;
}

/// MPC (segment 3; base from the caller, see [`SEG3_GUESS`]).
pub mod mpc {
    use super::s3;
    pub const MPCC_STRIDE: u32 = 0x15;
    pub const fn mpcc(seg3: u32, inst: u32, reg: u32) -> u32 { s3(seg3, reg + inst * MPCC_STRIDE) }
    pub const TOP_SEL: u32 = 0x0;
    pub const BOT_SEL: u32 = 0x1;
    pub const OPP_ID: u32 = 0x2;
    pub const CONTROL: u32 = 0x3;
    pub const UPDATE_LOCK_SEL: u32 = 0x5;
    pub const TOP_GAIN: u32 = 0x6;
    pub const BOT_GAIN_INSIDE: u32 = 0x7;
    pub const BOT_GAIN_OUTSIDE: u32 = 0x8;
    pub const MOVABLE_CM_LOCATION_CONTROL: u32 = 0x9;
    pub const MOVABLE_CM_LOCATION_CNTL: u32 = 1 << 0;
    pub const BG_R_CR: u32 = 0xA;
    pub const BG_G_Y: u32 = 0xB;
    pub const BG_B_CB: u32 = 0xC;
    pub const BG: u32 = 0xFFF;
    pub const MEM_PWR_CTRL: u32 = 0xD;
    pub const OGAM_MEM_PWR_DIS: u32 = 1 << 2;
    pub const OGAM_MEM_PWR_STATE: u32 = 0x300;
    pub const SEL: u32 = 0xF;
    pub const MODE: u32 = 0x3;
    pub const ALPHA_BLND_MODE: u32 = 0x30;
    pub const ALPHA_MULTIPLIED_MODE: u32 = 1 << 6;
    pub const BLND_ACTIVE_OVERLAP_ONLY: u32 = 1 << 7;
    pub const BG_BPC: u32 = 0x700;
    pub const BOT_GAIN_MODE: u32 = 1 << 11;
    pub const GLOBAL_ALPHA: u32 = 0xFF_0000;
    pub const GLOBAL_GAIN: u32 = 0xFF00_0000;
    pub const GAIN: u32 = 0x7_FFFF;
    /// mpcc_blend_mode / mpcc_alpha_blend_mode values.
    pub const BLEND_MODE_TOP_LAYER_ONLY: u32 = 2;
    pub const ALPHA_GLOBAL: u32 = 2;
    pub const OGAM_STRIDE: u32 = 0x5E;
    pub const fn ogam(seg3: u32, inst: u32, reg: u32) -> u32 { s3(seg3, reg + inst * OGAM_STRIDE) }
    pub const OGAM_CONTROL: u32 = 0xA8;
    pub const GAMUT_REMAP_MODE: u32 = 0xF3;
    pub const MCM_STRIDE: u32 = 0x90;
    pub const fn mcm(seg3: u32, inst: u32, reg: u32) -> u32 { s3(seg3, reg + inst * MCM_STRIDE) }
    pub const MCM_SHAPER_CONTROL: u32 = 0x453;
    pub const MCM_3DLUT_MODE: u32 = 0x48A;
    pub const MCM_3DLUT_SIZE: u32 = 1 << 4;
    pub const MCM_1DLUT_CONTROL: u32 = 0x493;
    pub const MCM_MEM_PWR_CTRL: u32 = 0x4DD;
    pub const MODE2: u32 = 0x3;
    pub const fn out_mux(seg3: u32, opp: u32) -> u32 { s3(seg3, 0x3D8 + opp * 4) }
    pub const OUT_MUX: u32 = 0xF;
    pub const fn ocsc_coef_format(seg3: u32) -> u32 { s3(seg3, 0x3F0) }
    pub const OCSC_STRIDE: u32 = 0xD;
    pub const fn ocsc_mode(seg3: u32, opp: u32) -> u32 { s3(seg3, 0x3F1 + opp * OCSC_STRIDE) }
    /// MPC_OUTn_CSC_C11_C12_A; C33_C34_A is five dwords on.
    pub const fn ocsc_a(seg3: u32, opp: u32, i: u32) -> u32 { s3(seg3, 0x3F2 + opp * OCSC_STRIDE + i) }
    pub const OCSC_MODE: u32 = 0x3;
    pub const OCSC_COEF_A: u32 = 1;
    pub const C_LO: u32 = 0xFFFF;
    pub const C_HI: u32 = 0xFFFF_0000;
}

/// FMT (one per OPP, OPP stride), segment 2.
pub mod fmt {
    pub const fn at(opp: u32, reg: u32) -> u32 { super::opp::at(opp, reg) }
    pub const DYNAMIC_EXP_CNTL: u32 = 0x183F;
    pub const DYNAMIC_EXP_EN: u32 = 1 << 0;
    pub const DYNAMIC_EXP_MODE: u32 = 1 << 4;
}

/// DPP clocks and the HUBBUB DET, I2C timebase (DCCG is segment 1, HUBBUB 2).
pub mod dppclk {
    use super::{s1, s2};
    pub const fn dto_param(dpp: u32) -> u32 { s1(0x99 + dpp) }
    pub const DTO_PHASE: u32 = 0xFF;
    pub const DTO_MODULO: u32 = 0xFF_0000;
    pub const CTRL: u32 = s1(0xA8);
    /// DPPCLK0..3_EN at bits 0, 3, 6, 9.
    pub const fn en(dpp: u32) -> u32 { 1 << (3 * dpp) }
    pub const GATE_DISABLE_CNTL6: u32 = s1(0xA9);
    pub const fn root_gate_disable(dpp: u32) -> u32 { 1 << dpp }
    pub const MICROSECOND_TIME_BASE_DIV: u32 = s1(0x7B);
    pub const TIME_BASE_DIV: u32 = 0x7F;
    pub const XTAL_REF_DIV: u32 = 0x7F00;
    pub const fn det_ctrl(pipe: u32) -> u32 { s2(0x4BB + pipe) }
    pub const DET_SIZE: u32 = 0x1F;
}

/// DC_I2C engine and the DDC pads' GPIO registers, segment 2.
pub mod i2c {
    use super::s2;
    pub const CONTROL: u32 = s2(0x1E98);
    pub const GO: u32 = 1 << 0;
    pub const SOFT_RESET: u32 = 1 << 1;
    pub const SEND_RESET: u32 = 1 << 2;
    pub const SW_STATUS_RESET: u32 = 1 << 3;
    pub const DDC_SELECT: u32 = 0x700;
    pub const TRANSACTION_COUNT: u32 = 0x30_0000;
    pub const ARBITRATION: u32 = s2(0x1E99);
    pub const REG_RW_CNTL_STATUS: u32 = 0xC;
    pub const NO_QUEUED_SW_GO: u32 = 1 << 4;
    pub const SW_USE_I2C_REG_REQ: u32 = 1 << 20;
    pub const SW_DONE_USING_I2C_REG: u32 = 1 << 21;
    pub const SW_STATUS: u32 = s2(0x1E9B);
    pub const STATUS: u32 = 0x3;
    pub const DONE: u32 = 1 << 2;
    pub const ABORTED: u32 = 1 << 4;
    pub const TIMEOUT: u32 = 1 << 5;
    pub const STOPPED_ON_NACK: u32 = 1 << 8;
    pub const fn hw_status(line: u32) -> u32 { s2(0x1E9C + line) }
    pub const HW_STATUS: u32 = 0x3;
    pub const fn speed(line: u32) -> u32 { s2(0x1EA2 + 2 * line) }
    pub const THRESHOLD: u32 = 0x3;
    pub const START_STOP_TIMING_CNTL: u32 = 0x300;
    pub const PRESCALE: u32 = 0xFFFF_0000;
    pub const fn setup(line: u32) -> u32 { s2(0x1EA3 + 2 * line) }
    pub const DATA_DRIVE_EN: u32 = 1 << 0;
    pub const DATA_DRIVE_SEL: u32 = 1 << 1;
    pub const SEND_RESET_LENGTH: u32 = 1 << 2;
    pub const CLK_EN: u32 = 1 << 3;
    pub const ENABLE: u32 = 1 << 6;
    pub const CLK_DRIVE_EN: u32 = 1 << 7;
    pub const INTRA_BYTE_DELAY: u32 = 0xFF00;
    pub const INTRA_TRANSACTION_DELAY: u32 = 0xFF_0000;
    pub const TIME_LIMIT: u32 = 0xFF00_0000;
    pub const fn transaction(i: u32) -> u32 { s2(0x1EAE + i) }
    pub const T_RW: u32 = 1 << 0;
    pub const T_STOP_ON_NACK: u32 = 1 << 8;
    pub const T_START: u32 = 1 << 12;
    pub const T_STOP: u32 = 1 << 13;
    pub const T_COUNT: u32 = 0x3FF_0000;
    pub const DATA: u32 = s2(0x1EB2);
    pub const D_RW: u32 = 1 << 0;
    pub const D_DATA: u32 = 0xFF00;
    pub const D_INDEX: u32 = 0x3FF_0000;
    pub const D_INDEX_WRITE: u32 = 1 << 31;
    pub const DIO_MEM_PWR_STATUS: u32 = s2(0x1EDD);
    pub const I2C_MEM_PWR_STATE: u32 = 1 << 0;
    pub const DIO_MEM_PWR_CTRL: u32 = s2(0x1EDE);
    pub const I2C_LIGHT_SLEEP_FORCE: u32 = 1 << 0;
    /// DC_GPIO_DDCn_MASK / _A / _EN, stride 4 per line.
    pub const fn gpio_mask(line: u32) -> u32 { s2(0x28D0 + 4 * line) }
    pub const fn gpio_a(line: u32) -> u32 { s2(0x28D1 + 4 * line) }
    pub const fn gpio_en(line: u32) -> u32 { s2(0x28D2 + 4 * line) }
    pub const CLK_PIN: u32 = 1 << 0;
    pub const DATA_PIN: u32 = 1 << 8;
    pub const CLK_PD_EN: u32 = 1 << 4;
    pub const DATA_PD_EN: u32 = 1 << 12;
    pub const AUX_PAD_MODE: u32 = 1 << 16;
    pub const PHY_AUX_CNTL: u32 = s2(0x28FF);
    pub const fn aux_pad_rxsel(line: u32) -> u32 { 0xC00 << (2 * line) }
    pub const GPIO_AUX_CTRL_5: u32 = s2(0x291D);
    pub const fn ddc_pad_i2cmode(line: u32) -> u32 { 0x1000 << line }
    /// DC_I2C_STATUS values.
    pub const IDLE: u32 = 0;
    pub const USED_BY_SW: u32 = 1;
    pub const USED_BY_HW: u32 = 2;
    /// DC_I2C_REG_RW_CNTL_STATUS_DMCU_ONLY.
    pub const DMCU_ONLY: u32 = 2;
}

/// VPG (generic info packets, one per DIG) and the DIG's HDMI packet control.
pub mod vpg {
    pub const fn at(inst: u32, reg: u32) -> u32 { super::dig::at(inst, reg) }
    pub const PACKET_ACCESS_CTRL: u32 = 0x2068;
    pub const DATA_INDEX: u32 = 0xFF;
    pub const PACKET_DATA: u32 = 0x2069;
    pub const GSP_IMMEDIATE_UPDATE_CTRL: u32 = 0x206B;
    pub const GENERIC_STATUS: u32 = 0x206C;
    pub const CONFLICT_OCCURED: u32 = 1 << 1;
    pub const CONFLICT_CLR: u32 = 1 << 4;
    pub const MEM_PWR: u32 = 0x206D;
    pub const GSP_MEM_LIGHT_SLEEP_DIS: u32 = 1 << 0;
    pub const GSP_LIGHT_SLEEP_FORCE: u32 = 1 << 4;
    pub const GSP_MEM_PWR_STATE: u32 = 1 << 8;
    pub const HDMI_GENERIC_PACKET_CONTROL0: u32 = 0x20A5;
    pub const fn generic_send(i: u32) -> u32 { 1 << (4 * i) }
    pub const fn generic_cont(i: u32) -> u32 { 2 << (4 * i) }
    /// HDMI_GENERIC_PACKET_CONTROL1..4 hold GENERIC0..7_LINE, two per register.
    pub const fn generic_line_reg(i: u32) -> u32 { 0x20A9 + i / 2 }
    pub const fn generic_line(i: u32) -> u32 { 0xFFFF << (16 * (i % 2)) }
    pub const HDMI_DB_CONTROL: u32 = 0x20B1;
    pub const HDMI_DB_DISABLE: u32 = 1 << 12;
    pub const AFMT_CNTL: u32 = 0x20BA;
    pub const AFMT_AUDIO_CLOCK_EN: u32 = 1 << 0;
}

/// DCN 3.5+ HUBP / DPP / MPC / OPTC (OTG+ODM) plane scanout & page-flip coordination.
///
/// Studied against Linux `drivers/gpu/drm/amd/display/dc/` (`dcn35_hubp.c`, `dcn35_dpp.c`,
/// `dcn35_mpc.c`, `dcn35_optc.c`) and AMD's `dcn_3_5_1_offset.h` / `dcn_3_5_1_sh_mask.h`.
///
/// Assumptions / guesses (Rule 9):
/// - `seg3` defaults to `SEG3_GUESS` (0x9000, Yellow Carp DCN 3.1 family) when IP discovery
///   is unavailable; real hardware may place MPC at a different segment 3 base.
/// - Linear ARGB8888 scanout assumes UEFI GOP or `wire::light` already allocated DET for `pipe`.
pub mod scanout {
    use super::{dpp, hubp, mpc, odm, otg, set, update};
    use crate::asic::{Asic, Layout};
    use crate::{plane, Error, Mmio};

    /// Plane scanout configuration for a single DCN 3.5+ HUBP->DPP->MPC->OPTC pipeline.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PlaneScanout {
        pub pipe: u32,
        pub otg: u32,
        pub opp: u32,
        pub seg3: u32,
        /// Linear ARGB8888 surface address in display address space (256-byte aligned, <= 48-bit).
        pub address: u64,
        pub pitch_px: u32,
        pub width: u32,
        pub height: u32,
    }

    /// Programs HUBP, DPP, MPC, and OPTC (ODM + OTG lock) for linear ARGB8888 scanout on DCN 3.5+.
    pub fn program_plane_scanout(m: &mut impl Mmio, asic: &Asic, cfg: &PlaneScanout) -> Result<(), Error> {
        if asic.layout != Layout::Dcn35 {
            return Err(Error::NotSupported);
        }
        if cfg.width == 0 || cfg.height == 0 || cfg.pitch_px < cfg.width || cfg.address & 0xFF != 0 || cfg.address >> 48 != 0 {
            return Err(Error::BadArgument);
        }
        if cfg.pipe >= asic.pipes || cfg.otg >= asic.otgs {
            return Err(Error::BadArgument);
        }

        plane::otg_lock(m, asic, cfg.otg);

        // OPTC / ODM: route `opp` into `otg` as a single active segment and enable ODM input clock.
        update(m, odm::at(cfg.otg, odm::INPUT_CLOCK_CONTROL), &[
            (odm::INPUT_CLK_GATE_DIS, 1),
            (odm::INPUT_CLK_EN, 1),
        ]);
        update(m, odm::at(cfg.otg, odm::DATA_SOURCE_SELECT), &[
            (odm::NUM_OF_INPUT_SEGMENT, 0),
            (odm::SEG0_SRC_SEL, cfg.opp),
        ]);
        set(m, odm::at(cfg.otg, odm::WIDTH_CONTROL), &[(odm::SEGMENT_WIDTH, cfg.width)]);

        // HUBP: enable clock, set linear ARGB8888, pitch, primary viewport, VTG select, unblank, and address.
        update(m, hubp::at(cfg.pipe, hubp::CLK_CNTL), &[(hubp::CLOCK_ENABLE, 1)]);
        set(m, hubp::at(cfg.pipe, hubp::SURFACE_CONFIG), &[(hubp::SURFACE_PIXEL_FORMAT, hubp::PIXEL_FORMAT_ARGB8888)]);
        set(m, hubp::at(cfg.pipe, hubp::TILING_CONFIG), &[(hubp::SW_MODE, 0)]);
        set(m, hubp::at(cfg.pipe, hubp::SURFACE_PITCH), &[(hubp::PITCH, cfg.pitch_px - 1)]);
        m.write(hubp::at(cfg.pipe, hubp::PRI_VIEWPORT_START), 0);
        set(m, hubp::at(cfg.pipe, hubp::PRI_VIEWPORT_DIMENSION), &[
            (hubp::VP_LO, cfg.width),
            (hubp::VP_HI, cfg.height),
        ]);
        update(m, hubp::at(cfg.pipe, hubp::DCHUBP_CNTL), &[
            (hubp::BLANK_EN, 0),
            (hubp::VTG_SEL, cfg.otg),
        ]);
        plane::flip(m, cfg.pipe, cfg.address)?;

        // DPP: enable clock, bypass colour management/scaler for linear ARGB8888, match output size.
        update(m, dpp::at(cfg.pipe, dpp::DPP_CONTROL), &[(dpp::DPP_CLOCK_ENABLE, 1)]);
        set(m, dpp::at(cfg.pipe, dpp::CNVC_SURFACE_PIXEL_FORMAT), &[(dpp::CNVC_PIXEL_FORMAT, hubp::PIXEL_FORMAT_ARGB8888)]);
        set(m, dpp::at(cfg.pipe, dpp::FORMAT_CONTROL), &[
            (dpp::FORMAT_EXPANSION_MODE, dpp::EXPANSION_MODE_ZERO),
            (dpp::CNVC_BYPASS, 1),
        ]);
        m.write(dpp::at(cfg.pipe, dpp::RECOUT_START), 0);
        set(m, dpp::at(cfg.pipe, dpp::RECOUT_SIZE), &[(dpp::SIZE_W, cfg.width), (dpp::SIZE_H, cfg.height)]);
        set(m, dpp::at(cfg.pipe, dpp::MPC_SIZE), &[(dpp::SIZE_W, cfg.width), (dpp::SIZE_H, cfg.height)]);
        set(m, dpp::at(cfg.pipe, dpp::CM_CONTROL), &[(dpp::CM_BYPASS, 1)]);

        // MPC: bind MPCC[pipe] top layer -> OPP[opp] in top-layer-only mode.
        set(m, mpc::mpcc(cfg.seg3, cfg.pipe, mpc::TOP_SEL), &[(mpc::SEL, cfg.pipe)]);
        set(m, mpc::mpcc(cfg.seg3, cfg.pipe, mpc::BOT_SEL), &[(mpc::SEL, 0xF)]);
        set(m, mpc::mpcc(cfg.seg3, cfg.pipe, mpc::OPP_ID), &[(mpc::SEL, cfg.opp)]);
        set(m, mpc::mpcc(cfg.seg3, cfg.pipe, mpc::CONTROL), &[(mpc::MODE, mpc::BLEND_MODE_TOP_LAYER_ONLY)]);
        set(m, mpc::out_mux(cfg.seg3, cfg.opp), &[(mpc::OUT_MUX, cfg.pipe)]);

        plane::otg_unlock(m, asic, cfg.otg);
        Ok(())
    }

    /// Arms an atomic vsync page flip across all ODM pipes on `otg_index` under OPTC master lock.
    pub fn flip_pipes(m: &mut impl Mmio, asic: &Asic, otg_index: u32, pipes: &[Option<u32>], address: u64) -> Result<(), Error> {
        if asic.layout != Layout::Dcn35 {
            return Err(Error::NotSupported);
        }
        plane::otg_lock(m, asic, otg_index);
        let res = pipes.iter().flatten().try_for_each(|&p| plane::flip(m, p, address));
        plane::otg_unlock(m, asic, otg_index);
        res
    }

    /// True if any pipe's HUBP flip is still pending scanout latch.
    pub fn any_flip_pending(m: &mut impl Mmio, pipes: &[Option<u32>]) -> bool {
        pipes.iter().flatten().any(|&p| !plane::flip_done(m, p))
    }

    /// Current OTG master enable and frame count snapshot (`(enabled, frame_count)`).
    pub fn otg_status(m: &mut impl Mmio, asic: &Asic, otg_index: u32) -> (bool, u32) {
        let late = crate::regs::otg_late(asic.layout);
        let ctrl = m.read(otg::at(otg_index, late.control));
        let fc = plane::frame_count(m, asic, otg_index);
        (ctrl & otg::MASTER_EN != 0, fc)
    }
}
