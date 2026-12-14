// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! HDMI / DisplayPort audio on DCN 3.5.1: the display half of the Radeon's
//! HD Audio function (`1002:1640`, codec `1002:aa01`).
//!
//! The codec keeps no ELD of its own: DC writes what the sink's EDID says about
//! audio into the AZALIA endpoint of the stream (speaker allocation, the short
//! audio descriptors, the sink's name and ids), and the codec answers its
//! vendor verbs from there (Bell: `hdmi::ati_eld`). The stream encoder then
//! carries the samples: AFMT takes them from the endpoint, HDMI sends ACR
//! (N/CTS) and audio packets, DP sends its audio SDPs. Everything follows
//! amdgpu DC at torvalds/linux 007722b8211f7b34fdf21b1e6a9c32497633ea29:
//!
//! * [`AudioInfo::from_edid`]: `dm_helpers_parse_edid_caps` (`drm_edid_to_sad`,
//!   `drm_edid_to_speaker_allocation`, `drm_edid_get_monitor_name`) and the copy
//!   into `stream->audio_info` in `dc_stream_construct`; audio is only given to a
//!   stream with SADs and speakers (`resource_map_pool_resources`).
//! * [`endpoint_for`]: `find_first_free_audio` (endpoint = engine id).
//! * [`setup_audio_dto`]: `dce110_setup_audio_dto` with DCN 3.1's
//!   `dccg31_set_audio_dtbclk_dto` (off for DIO) then `dce_aud_wall_dto_setup`.
//! * [`setup_audio_output`] + [`az_configure`]: the audio part of
//!   `dce110_apply_single_controller_ctx_to_hw`, before the timing
//!   (`setup_dio_audio_output` -> `enc3_se_hdmi_audio_setup` /
//!   `enc3_se_dp_audio_setup`, then `dce_aud_az_configure`).
//! * [`hdmi_audio_infoframe`]: the audio tail of
//!   `enc35_stream_encoder_hdmi_set_stream_attribute`.
//! * [`enable_audio_stream`]: `dce110_enable_audio_stream` near the end of
//!   `link_set_dpms_on` (`dce_aud_az_enable`, `enable_dio_audio_packet`).
//! * [`disable_audio_stream`]: `dce110_disable_audio_stream` and `dce_aud_az_disable`.
//!
//! The endpoint's own registers are reached through the INDEX/DATA pair of
//! `AZF0ENDPOINTn` (`write_indirect_azalia_reg`); their indices and fields are
//! the ones `dce_audio.c` takes from `dce_11_0_d.h` / `dce_11_0_sh_mask.h`.
//! Heap-free.

use crate::cmdtable::{Depth, Signal};
use crate::dcn35::{dig, field, get, s1, s2, set, update};
use crate::modeset::Timing;
use crate::Mmio;

/// DCN 3.5.1 registers and fields (`dcn_3_5_1_offset.h`, `_sh_mask.h`).
pub mod regs {
    /// AZF0ENDPOINTn_AZALIA_F0_CODEC_ENDPOINT_INDEX/DATA, segment 2, 6 apart.
    pub const ENDPOINT_INDEX: u32 = 0x0386;
    pub const ENDPOINT_DATA: u32 = 0x0387;
    pub const ENDPOINT_STRIDE: u32 = 6;
    pub const ENDPOINT_REG_INDEX: u32 = 0x3FFF;
    /// AZALIA_F0_CODEC_FUNCTION_PARAMETER_*, segment 2.
    pub const SUPPORTED_SIZE_RATES: u32 = 0x040B;
    pub const AUDIO_RATE_CAPABILITIES: u32 = 0x0FFF;
    pub const STREAM_FORMATS: u32 = 0x040C;
    pub const POWER_STATES: u32 = 0x040D;
    pub const CLKSTOP: u32 = 1 << 30;
    pub const EPSS: u32 = 1 << 31;
    /// DCCG audio DTOs: segment 1.
    pub const DTO_SOURCE: u32 = 0x00AB;
    pub const DTO0_SOURCE_SEL: u32 = 0x7;
    pub const DTO_SEL: u32 = 0x70;
    pub const DTO2_USE_512FBR_DTO: u32 = 1 << 20;
    pub const DTO0_PHASE: u32 = 0x00AC;
    pub const DTO0_MODULE: u32 = 0x00AD;
    pub const DTO1_PHASE: u32 = 0x00AE;
    pub const DTO1_MODULE: u32 = 0x00AF;
    /// DCCG_AUDIO_DTBCLK_DTO_PHASE/MODULO: segment 2.
    pub const DTBCLK_DTO_PHASE: u32 = 0x0061;
    pub const DTBCLK_DTO_MODULO: u32 = 0x0062;

    /// Per DIG (stride `dig::STRIDE`): AFMT.
    pub const AFMT_AUDIO_PACKET_CONTROL2: u32 = 0x2075;
    pub const AFMT_AUDIO_LAYOUT_OVRD: u32 = 1 << 0;
    pub const AFMT_AUDIO_CHANNEL_ENABLE: u32 = 0xFF00;
    pub const AFMT_60958_OSF_OVRD: u32 = 1 << 28;
    pub const AFMT_60958_0: u32 = 0x2078;
    pub const AFMT_60958_CS_CHANNEL_NUMBER_L: u32 = 0x00F0_0000;
    pub const AFMT_60958_CS_CLOCK_ACCURACY: u32 = 0x3000_0000;
    pub const AFMT_60958_1: u32 = 0x2079;
    pub const AFMT_60958_CS_CHANNEL_NUMBER_R: u32 = 0x00F0_0000;
    pub const AFMT_60958_2: u32 = 0x207F;
    /// AFMT_60958_CS_CHANNEL_NUMBER_2..7, four bits each from bit 0.
    pub const fn afmt_60958_cs_channel_number(n: u32) -> u32 { 0xF << (4 * (n - 2)) }
    pub const AFMT_AUDIO_PACKET_CONTROL: u32 = 0x2082;
    pub const AFMT_AUDIO_SAMPLE_SEND: u32 = 1 << 0;
    pub const AFMT_60958_CS_UPDATE: u32 = 1 << 26;
    pub const AFMT_INFOFRAME_CONTROL0: u32 = 0x2083;
    pub const AFMT_AUDIO_INFO_UPDATE: u32 = 1 << 7;
    pub const AFMT_AUDIO_SRC_CONTROL: u32 = 0x2085;
    pub const AFMT_AUDIO_SRC_SELECT: u32 = 0x7;
    pub const AFMT_MEM_PWR: u32 = 0x2087;
    pub const AFMT_MEM_PWR_DIS: u32 = 1 << 0;
    pub const AFMT_MEM_PWR_FORCE: u32 = 0x30;
    /// Per DIG: the HDMI audio and ACR blocks, AFMT clock.
    pub const HDMI_AUDIO_PACKET_CONTROL: u32 = 0x20A0;
    pub const HDMI_AUDIO_DELAY_EN: u32 = 0x30;
    pub const HDMI_ACR_PACKET_CONTROL: u32 = 0x20A1;
    pub const HDMI_ACR_SOURCE: u32 = 1 << 8;
    pub const HDMI_ACR_AUTO_SEND: u32 = 1 << 12;
    pub const HDMI_ACR_AUDIO_PRIORITY: u32 = 1 << 31;
    pub const HDMI_ACR_32_0: u32 = 0x20B2;
    pub const HDMI_ACR_32_1: u32 = 0x20B3;
    pub const HDMI_ACR_44_0: u32 = 0x20B4;
    pub const HDMI_ACR_44_1: u32 = 0x20B5;
    pub const HDMI_ACR_48_0: u32 = 0x20B6;
    pub const HDMI_ACR_48_1: u32 = 0x20B7;
    /// HDMI_ACR_CTS_xx in the _0 registers, HDMI_ACR_N_xx in the _1 registers.
    pub const HDMI_ACR_CTS: u32 = 0xFFFF_F000;
    pub const HDMI_ACR_N: u32 = 0x000F_FFFF;
    pub const AFMT_CNTL: u32 = 0x20BA;
    pub const AFMT_AUDIO_CLOCK_EN: u32 = 1 << 0;
    /// Per DIG: the DP secondary-data block.
    pub const DP_SEC_CNTL: u32 = 0x2141;
    pub const DP_SEC_STREAM_ENABLE: u32 = 1 << 0;
    pub const DP_SEC_ASP_ENABLE: u32 = 1 << 4;
    pub const DP_SEC_ATP_ENABLE: u32 = 1 << 8;
    pub const DP_SEC_AIP_ENABLE: u32 = 1 << 12;
    pub const DP_SEC_ACM_ENABLE: u32 = 1 << 16;
    pub const DP_SEC_AUD_N: u32 = 0x2147;
    pub const DP_SEC_AUD_N_MASK: u32 = 0x00FF_FFFF;
    pub const DP_SEC_TIMESTAMP: u32 = 0x214B;
    pub const DP_SEC_TIMESTAMP_MODE: u32 = 1 << 0;
}

/// Endpoint registers behind INDEX/DATA (`ixAZALIA_F0_CODEC_PIN_CONTROL_*`, `dce_11_0_d.h`)
/// and their fields (`dce_11_0_sh_mask.h`).
pub mod ix {
    pub const CHANNEL_SPEAKER: u32 = 0x25;
    pub const SPEAKER_ALLOCATION: u32 = 0x7F;
    pub const HDMI_CONNECTION: u32 = 1 << 16;
    pub const DP_CONNECTION: u32 = 1 << 17;
    pub const EXTRA_CONNECTION_INFO: u32 = 0x00FC_0000;
    pub const LFE_PLAYBACK_LEVEL: u32 = 0x0300_0000;
    pub const ACP_DATA: u32 = 0x27;
    pub const SUPPORTS_AI: u32 = 1 << 6;
    pub const AUDIO_DESCRIPTOR0: u32 = 0x28;
    pub const MAX_CHANNELS: u32 = 0x7;
    pub const SUPPORTED_FREQUENCIES: u32 = 0xFF00;
    pub const DESCRIPTOR_BYTE_2: u32 = 0x00FF_0000;
    pub const SUPPORTED_FREQUENCIES_STEREO: u32 = 0xFF00_0000;
    pub const RESPONSE_LIPSYNC: u32 = 0x37;
    pub const VIDEO_LIPSYNC: u32 = 0xFF;
    pub const AUDIO_LIPSYNC: u32 = 0xFF00;
    pub const RESPONSE_HBR: u32 = 0x38;
    pub const HBR_CAPABLE: u32 = 1 << 0;
    pub const SINK_INFO0: u32 = 0x3A;
    pub const MANUFACTURER_ID: u32 = 0xFFFF;
    pub const PRODUCT_ID: u32 = 0xFFFF_0000;
    pub const SINK_INFO1: u32 = 0x3B;
    pub const SINK_DESCRIPTION_LEN: u32 = 0xFF;
    pub const SINK_INFO2: u32 = 0x3C;
    pub const SINK_INFO3: u32 = 0x3D;
    /// SINK_INFO4..8: the name, four characters per register (two in SINK_INFO8).
    pub const SINK_INFO4: u32 = 0x3E;
    pub const HOT_PLUG_CONTROL: u32 = 0x54;
    pub const CLOCK_GATING_DISABLE: u32 = 1 << 0;
    pub const AUDIO_ENABLED: u32 = 1 << 31;
    pub const RESPONSE_CONFIGURATION_DEFAULT: u32 = 0x56;
    pub const PORT_CONNECTIVITY: u32 = 0xC000_0000;
}

/// `pool->audio_count` on DCN 3.5.1 (`num_audio`).
pub const NUM_AUDIO: u32 = 5;
/// `DC_MAX_AUDIO_DESC_COUNT`.
pub const MAX_MODES: usize = 16;
/// `AUDIO_INFO_DISPLAY_NAME_SIZE_IN_CHARS`, `MAX_HW_AUDIO_INFO_DISPLAY_NAME_SIZE_IN_CHARS`.
pub const NAME_BYTES: usize = 20;
pub const HW_NAME_BYTES: usize = 18;
/// `DEFAULT_SPEAKER_LOCATION` (FL/FR and FC) when the EDID has no speaker block.
pub const DEFAULT_SPEAKERS: u8 = 5;
/// `dc_stream_construct`'s port id when the DM gives no container id (amdgpu gives none).
pub const PORT_ID: [u32; 2] = [0x5558_859e, 0x0d98_9449];

/// Audio format codes (`enum audio_format_code`).
pub mod format {
    pub const LPCM: u8 = 1;
    pub const AC3: u8 = 2;
    pub const ONE_BIT_AUDIO: u8 = 9;
    pub const DOLBY_DIGITAL_PLUS: u8 = 10;
    pub const DTS_HD: u8 = 11;
    pub const MAT_MLP: u8 = 12;
    pub const DST: u8 = 13;
    pub const WMAPRO: u8 = 14;
    /// `AUDIO_FORMAT_CODE_COUNT`: codes 1..=14.
    pub const COUNT: u8 = 14;
}

/// Sample-rate bits (`union audio_sample_rates`): 32, 44.1, 48, 88.2, 96, 176.4, 192 kHz.
pub mod rate {
    pub const R32: u8 = 1 << 0;
    pub const R44_1: u8 = 1 << 1;
    pub const R48: u8 = 1 << 2;
    pub const R88_2: u8 = 1 << 3;
    pub const R96: u8 = 1 << 4;
    pub const R176_4: u8 = 1 << 5;
    pub const R192: u8 = 1 << 6;
}

/// One short audio descriptor (`struct audio_mode`): the format, its channel
/// count (1..8), rates and the third byte (sample sizes for LPCM, max bit rate
/// for formats 2-8, vendor data for the rest).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mode { pub format: u8, pub channels: u8, pub rates: u8, pub byte2: u8 }

/// What DC knows about the sink's audio (`struct audio_info`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioInfo {
    /// `flags.all`: the speaker allocation byte (bits 0..6) and SUPPORT_AI (bit 7).
    pub speakers: u8,
    pub modes: [Mode; MAX_MODES],
    pub mode_count: usize,
    pub manufacturer_id: u16,
    pub product_id: u16,
    pub name: [u8; NAME_BYTES],
    pub video_latency: u32,
    pub audio_latency: u32,
    pub port_id: [u32; 2],
}

/// The CTA data blocks of every CTA extension (revision 3 and up), in order, as
/// DRM's `cea_db_iter` walks them; DisplayID CTA blocks are not walked.
fn for_each_cta_block(edid: &[u8], mut f: impl FnMut(u8, &[u8]) -> bool) {
    for ext in edid.chunks_exact(128).skip(1) {
        if ext[0] != 0x02 || ext[1] < 3 { continue; }
        let d = ext[2] as usize;
        if !(5..=127).contains(&d) { continue; }
        let mut i = 4;
        while i < d {
            let len = (ext[i] & 0x1F) as usize;
            if i + 1 + len > d { break; }
            if f(ext[i] >> 5, &ext[i + 1..i + 1 + len]) { return; }
            i += 1 + len;
        }
    }
}

/// `drm_edid_get_monitor_name` into a 20-byte buffer: the last monitor-name
/// descriptor (0xFC) of the base block and the CTA extensions' detailed blocks,
/// up to 13 characters or a line feed.
fn monitor_name(edid: &[u8]) -> [u8; NAME_BYTES] {
    let is_name = |at: usize| edid.len() >= at + 18 && edid[at] == 0 && edid[at + 1] == 0 && edid[at + 2] == 0 && edid[at + 3] == 0xFC;
    let mut found: Option<usize> = None;
    if edid.len() >= 128 { for at in crate::edid::DESCRIPTORS { if is_name(at) { found = Some(at + 5); } } }
    for (e, ext) in edid.chunks_exact(128).enumerate().skip(1) {
        // cea_for_each_detailed_block (VTB extensions are not walked).
        if ext[0] != 0x02 { continue; }
        let d = ext[2] as usize;
        if !(4..=127).contains(&d) { continue; }
        for k in 0..(127 - d) / 18 {
            let at = 128 * e + d + 18 * k;
            if is_name(at) { found = Some(at + 5); }
        }
    }
    let mut name = [0u8; NAME_BYTES];
    if let Some(at) = found {
        for (k, &c) in edid[at..at + 13].iter().enumerate().take(13) {
            if c == 0x0A { break; }
            name[k] = c;
        }
    }
    name
}

impl AudioInfo {
    /// The sink's audio from its EDID. None when the EDID lists no audio
    /// (`drm_edid_to_sad` finds no SAD): DC gives such a stream no endpoint.
    pub fn from_edid(edid: &[u8]) -> Option<AudioInfo> {
        if edid.len() < 128 { return None; }
        let mut modes = [Mode::default(); MAX_MODES];
        let mut count = 0;
        // The first audio data block only.
        for_each_cta_block(edid, |tag, data| {
            if tag != 1 { return false; }
            for sad in data.chunks_exact(3).take(MAX_MODES) {
                modes[count] = Mode { format: (sad[0] & 0x78) >> 3, channels: (sad[0] & 0x07) + 1, rates: sad[1] & 0x7F, byte2: sad[2] };
                count += 1;
            }
            true
        });
        if count == 0 { return None; }
        let mut speakers = DEFAULT_SPEAKERS;
        // The first speaker allocation block with a 3-byte payload.
        for_each_cta_block(edid, |tag, data| {
            if tag == 4 && data.len() == 3 { speakers = data[0]; true } else { false }
        });
        Some(AudioInfo {
            speakers, modes, mode_count: count,
            manufacturer_id: edid[8] as u16 | (edid[9] as u16) << 8,
            product_id: edid[10] as u16 | (edid[11] as u16) << 8,
            name: monitor_name(edid),
            video_latency: 0, audio_latency: 0, port_id: PORT_ID,
        })
    }
    /// `resource_map_pool_resources`: an endpoint only for a stream with modes and
    /// a speaker allocation.
    pub fn wants_endpoint(&self) -> bool { self.mode_count > 0 && self.speakers != 0 }
    /// `is_audio_format_supported`: the entry with the most channels (the first of equals).
    pub fn mode(&self, format: u8) -> Option<&Mode> {
        let mut best: Option<&Mode> = None;
        for m in self.modes[..self.mode_count].iter().filter(|m| m.format == format) {
            if best.is_none_or(|b| m.channels > b.channels) { best = Some(m); }
        }
        best
    }
}

/// `find_first_free_audio` with one stream: the endpoint of the same index as
/// the stream encoder (DIG), else the first.
pub const fn endpoint_for(dig: u32) -> u32 { if dig < NUM_AUDIO { dig } else { 0 } }

/// What `build_audio_output` hands the audio code about the timing (`audio_crtc_info`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crtc {
    pub h_total: u32, pub h_active: u32, pub v_active: u32,
    pub pixel_repetition: u32, pub interlaced: bool,
    pub refresh_rate: u32, pub depth: Depth,
    pub requested_100hz: u32, pub calculated_100hz: u32,
}
impl Crtc {
    /// `build_audio_output` for a progressive RGB stream without borders:
    /// pixel repetition 1, both clocks the requested pixel clock.
    pub fn of(t: &Timing) -> Crtc {
        Crtc { h_total: t.h_total(), h_active: t.h_active, v_active: t.v_active, pixel_repetition: 1, interlaced: false,
            refresh_rate: ((t.pixel_100hz() as u64 * 100) / (t.h_total() as u64 * t.v_total() as u64).max(1)) as u16 as u32,
            depth: t.depth, requested_100hz: t.pixel_100hz(), calculated_100hz: t.pixel_100hz() }
    }
}

/// `check_audio_bandwidth_hdmi`: the rates a timing's blanking can carry.
pub fn check_bandwidth_hdmi(c: &Crtc, channels: u32, rates: u8) -> u8 {
    let (mut to48, mut to88, mut to96, mut to176) = (false, false, false, false);
    if channels > 2 {
        let rep_2_or_4 = c.pixel_repetition == 2 || c.pixel_repetition == 4;
        if c.requested_100hz <= 270_000 && c.v_active <= 576 && !c.interlaced && !rep_2_or_4 { to48 = true; }
        else if c.requested_100hz <= 270_000 && c.v_active <= 576 && c.interlaced && c.pixel_repetition == 2 { to88 = true; }
        else if c.requested_100hz <= 540_000 && c.v_active <= 576 && !c.interlaced { to176 = true; }
    }
    // Unsigned arithmetic, as in C.
    let mut h_blank = c.h_total.wrapping_sub(c.h_active);
    if c.pixel_repetition != 0 { h_blank = h_blank.wrapping_mul(c.pixel_repetition); }
    h_blank = h_blank.wrapping_sub(58).wrapping_sub(16);
    let mut samples = h_blank.wrapping_mul(10);
    samples /= 32;
    samples = samples.wrapping_mul(c.v_active).wrapping_mul(c.refresh_rate);
    samples /= 10;
    samples = samples.wrapping_mul(match c.depth { Depth::Bpc10 => 5, Depth::Bpc12 => 6, _ => 4 });
    samples /= 4;
    if samples < 88_200 { to48 = true; }
    else if samples < 96_000 { to88 = true; }
    else if samples < 176_400 { to96 = true; }
    else if samples < 192_000 { to176 = true; }
    let mut r = rates;
    if to176 { r &= !rate::R192; }
    if to96 { r &= !(rate::R192 | rate::R176_4); }
    if to88 { r &= !(rate::R192 | rate::R176_4 | rate::R96); }
    if to48 { r &= !(rate::R192 | rate::R176_4 | rate::R96 | rate::R88_2); }
    r
}

/// `check_audio_bandwidth`: HDMI is checked; DP SST over 8b/10b (the only DP
/// SexOS drives) returns the rates unchanged.
pub fn check_bandwidth(c: &Crtc, channels: u32, signal: Signal, rates: u8) -> u8 {
    if signal == Signal::Hdmi { check_bandwidth_hdmi(c, channels, rates) } else { rates }
}

// ── The AZALIA endpoint ──────────────────────────────────────────────

fn index_reg(inst: u32) -> u32 { s2(regs::ENDPOINT_INDEX + inst * regs::ENDPOINT_STRIDE) }
fn data_reg(inst: u32) -> u32 { s2(regs::ENDPOINT_DATA + inst * regs::ENDPOINT_STRIDE) }
/// `read_indirect_azalia_reg`.
pub fn az_read(m: &mut impl Mmio, inst: u32, ix: u32) -> u32 {
    set(m, index_reg(inst), &[(regs::ENDPOINT_REG_INDEX, ix)]);
    m.read(data_reg(inst))
}
/// `write_indirect_azalia_reg`.
pub fn az_write(m: &mut impl Mmio, inst: u32, ix: u32, v: u32) {
    set(m, index_reg(inst), &[(regs::ENDPOINT_REG_INDEX, ix)]);
    m.write(data_reg(inst), v);
}
fn az_update(m: &mut impl Mmio, inst: u32, ix: u32, fields: &[(u32, u32)]) -> u32 {
    let mut v = az_read(m, inst, ix);
    for &(mask, val) in fields { v = field(v, mask, val); }
    az_write(m, inst, ix, v);
    v
}

/// `dce_aud_endpoint_valid`: the endpoint's pin is connected.
pub fn endpoint_valid(m: &mut impl Mmio, inst: u32) -> bool {
    get(az_read(m, inst, ix::RESPONSE_CONFIGURATION_DEFAULT), ix::PORT_CONNECTIVITY) != 1
}

/// `dce_aud_hw_init` (endpoint 0 only; DC runs it from `init_hw`): 32/44.1/48 kHz
/// advertised, CLKSTOP and EPSS set, clock gating held off around it.
pub fn hw_init(m: &mut impl Mmio, inst: u32) {
    if inst != 0 { return; }
    let v = az_update(m, inst, ix::HOT_PLUG_CONTROL, &[(ix::CLOCK_GATING_DISABLE, 1)]);
    update(m, s2(regs::SUPPORTED_SIZE_RATES), &[(regs::AUDIO_RATE_CAPABILITIES, 0x70)]);
    update(m, s2(regs::POWER_STATES), &[(regs::CLKSTOP, 1), (regs::EPSS, 1)]);
    az_write(m, inst, ix::HOT_PLUG_CONTROL, field(v, ix::CLOCK_GATING_DISABLE, 0));
}

/// `dce_aud_az_configure`: speaker allocation and connection type, AI support,
/// the descriptors, HBR, lip sync, the sink's ids, port id and name.
pub fn az_configure(m: &mut impl Mmio, inst: u32, signal: Signal, c: &Crtc, info: &AudioInfo) {
    az_update(m, inst, ix::HOT_PLUG_CONTROL, &[(ix::CLOCK_GATING_DISABLE, 1)]);
    let mut v = az_read(m, inst, ix::CHANNEL_SPEAKER);
    v = field(v, ix::SPEAKER_ALLOCATION, (info.speakers & 0x7F) as u32);
    v = field(v, ix::LFE_PLAYBACK_LEVEL, 0);
    v = field(v, ix::HDMI_CONNECTION, 0);
    v = field(v, ix::DP_CONNECTION, 0);
    v = field(v, ix::EXTRA_CONNECTION_INFO, get(v, ix::EXTRA_CONNECTION_INFO) & !1);
    match signal {
        Signal::Hdmi => v = field(v, ix::HDMI_CONNECTION, 1),
        Signal::Edp | Signal::DisplayPort | Signal::DpMst => v = field(v, ix::DP_CONNECTION, 1),
        _ => {}
    }
    az_write(m, inst, ix::CHANNEL_SPEAKER, v);
    az_update(m, inst, ix::ACP_DATA, &[(ix::SUPPORTS_AI, (info.speakers >> 7) as u32)]);
    let mut ac3 = false;
    for index in 0..format::COUNT as u32 {
        let code = 1 + index as u8;
        if code == format::ONE_BIT_AUDIO || code == format::DST { continue; }
        let mut v = 0;
        if let Some(mode) = info.mode(code) {
            let mut rates = mode.rates;
            let byte2 = mode.byte2;
            if code == format::LPCM {
                rates = check_bandwidth(c, mode.channels as u32, signal, rates);
                v = field(v, ix::SUPPORTED_FREQUENCIES_STEREO, rates as u32);
            } else if code == format::AC3 {
                ac3 = true;
            }
            v = field(v, ix::MAX_CHANNELS, mode.channels.wrapping_sub(1) as u32);
            v = field(v, ix::SUPPORTED_FREQUENCIES, rates as u32);
            v = field(v, ix::DESCRIPTOR_BYTE_2, byte2 as u32);
        }
        az_write(m, inst, ix::AUDIO_DESCRIPTOR0 + index, v);
    }
    if ac3 { m.write(s2(regs::STREAM_FORMATS), 0x05); }
    // 192 kHz at 8 channels: high bit rate audio.
    let hbr = check_bandwidth(c, 8, signal, rate::R192) & rate::R192 != 0;
    az_update(m, inst, ix::RESPONSE_HBR, &[(ix::HBR_CAPABLE, hbr as u32)]);
    if info.video_latency <= 255 { az_update(m, inst, ix::RESPONSE_LIPSYNC, &[(ix::VIDEO_LIPSYNC, info.video_latency)]); }
    az_update(m, inst, ix::RESPONSE_LIPSYNC, &[(ix::AUDIO_LIPSYNC, info.audio_latency.min(255))]);
    az_write(m, inst, ix::SINK_INFO0, field(field(0, ix::MANUFACTURER_ID, info.manufacturer_id as u32), ix::PRODUCT_ID, info.product_id as u32));
    // The length DC counts includes the terminating zero (at most 18).
    let mut len = 0;
    loop {
        let c = info.name[len];
        len += 1;
        if c == 0 || len >= HW_NAME_BYTES { break; }
    }
    az_write(m, inst, ix::SINK_INFO1, field(0, ix::SINK_DESCRIPTION_LEN, len as u32));
    az_write(m, inst, ix::SINK_INFO2, info.port_id[0]);
    az_write(m, inst, ix::SINK_INFO3, info.port_id[1]);
    for (k, chunk) in info.name[..HW_NAME_BYTES].chunks(4).enumerate() {
        let v = chunk.iter().enumerate().fold(0u32, |v, (i, &b)| v | (b as u32) << (8 * i));
        az_write(m, inst, ix::SINK_INFO4 + k as u32, v);
    }
    az_update(m, inst, ix::HOT_PLUG_CONTROL, &[(ix::CLOCK_GATING_DISABLE, 0)]);
}

/// `dce_aud_az_enable`: audio enabled with clock gating held off, then gating back.
pub fn az_enable(m: &mut impl Mmio, inst: u32) {
    let mut v = az_read(m, inst, ix::HOT_PLUG_CONTROL);
    v = field(v, ix::CLOCK_GATING_DISABLE, 1);
    v = field(v, ix::AUDIO_ENABLED, 1);
    az_write(m, inst, ix::HOT_PLUG_CONTROL, v);
    az_write(m, inst, ix::HOT_PLUG_CONTROL, field(v, ix::CLOCK_GATING_DISABLE, 0));
}

/// `dce_aud_az_disable`.
pub fn az_disable(m: &mut impl Mmio, inst: u32) {
    let mut v = az_read(m, inst, ix::HOT_PLUG_CONTROL);
    v = field(v, ix::CLOCK_GATING_DISABLE, 1);
    az_write(m, inst, ix::HOT_PLUG_CONTROL, v);
    v = field(v, ix::AUDIO_ENABLED, 0);
    az_write(m, inst, ix::HOT_PLUG_CONTROL, v);
    v = field(v, ix::CLOCK_GATING_DISABLE, 0);
    az_write(m, inst, ix::HOT_PLUG_CONTROL, v);
    let _ = az_read(m, inst, ix::HOT_PLUG_CONTROL);
}

// ── Audio clocks ─────────────────────────────────────────────────────

/// `dccg31_set_audio_dtbclk_dto` with no DTBCLK request (DIO streams): the
/// DTBCLK DTO off, DTO_SEL 3 (no audio DTO) until the wall clock DTO is set.
pub fn dtbclk_dto_off(m: &mut impl Mmio) {
    m.write(s2(regs::DTBCLK_DTO_PHASE), 0);
    m.write(s2(regs::DTBCLK_DTO_MODULO), 0);
    update(m, s1(regs::DTO_SOURCE), &[(regs::DTO_SEL, 3)]);
}

/// `dce_aud_wall_dto_setup`. HDMI: DTO0 from the stream's OTG, 24 MHz over the
/// pixel clock. DP: DTO1, 24 MHz over the DP reference clock, 512 fs.
pub fn wall_dto_setup(m: &mut impl Mmio, signal: Signal, otg: u32, c: &Crtc, dprefclk_khz: u32) {
    if signal == Signal::Hdmi {
        update(m, s1(regs::DTO_SOURCE), &[(regs::DTO0_SOURCE_SEL, otg), (regs::DTO_SEL, 0)]);
        update(m, s1(regs::DTO0_MODULE), &[(0xFFFF_FFFF, c.calculated_100hz)]);
        update(m, s1(regs::DTO0_PHASE), &[(0xFFFF_FFFF, 24 * 10_000)]);
    } else {
        update(m, s1(regs::DTO_SOURCE), &[(regs::DTO_SEL, 1)]);
        update(m, s1(regs::DTO1_MODULE), &[(0xFFFF_FFFF, dprefclk_khz * 10)]);
        update(m, s1(regs::DTO1_PHASE), &[(0xFFFF_FFFF, 24 * 10_000)]);
        update(m, s1(regs::DTO_SOURCE), &[(regs::DTO2_USE_512FBR_DTO, 1)]);
    }
}

/// `dce110_setup_audio_dto` for one stream.
pub fn setup_audio_dto(m: &mut impl Mmio, s: &Stream) {
    dtbclk_dto_off(m);
    wall_dto_setup(m, s.signal, s.otg, &s.crtc, s.dprefclk_khz);
}

/// HDMI audio clock regeneration (`struct audio_clock_info`): pixel clock in
/// 10 kHz, then N and CTS for 32, 44.1 and 48 kHz.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Acr { pub pixel_10khz: u32, pub n_32: u32, pub cts_32: u32, pub n_44: u32, pub cts_44: u32, pub n_48: u32, pub cts_48: u32 }
const fn acr(p: u32, n32: u32, c32: u32, n44: u32, c44: u32, n48: u32, c48: u32) -> Acr {
    Acr { pixel_10khz: p, n_32: n32, cts_32: c32, n_44: n44, cts_44: c44, n_48: n48, cts_48: c48 }
}
/// `audio_clock_info_table` (24 bpp).
pub const ACR_24BPP: [Acr; 16] = [
    acr(2517, 4576, 28125, 7007, 31250, 6864, 28125), acr(2518, 4576, 28125, 7007, 31250, 6864, 28125),
    acr(2520, 4096, 25200, 6272, 28000, 6144, 25200), acr(2700, 4096, 27000, 6272, 30000, 6144, 27000),
    acr(2702, 4096, 27027, 6272, 30030, 6144, 27027), acr(2703, 4096, 27027, 6272, 30030, 6144, 27027),
    acr(5400, 4096, 54000, 6272, 60000, 6144, 54000), acr(5405, 4096, 54054, 6272, 60060, 6144, 54054),
    acr(7417, 11648, 210937, 17836, 234375, 11648, 140625), acr(7425, 4096, 74250, 6272, 82500, 6144, 74250),
    acr(14835, 11648, 421875, 8918, 234375, 5824, 140625), acr(14850, 4096, 148500, 6272, 165000, 6144, 148500),
    acr(29670, 5824, 421875, 4459, 234375, 5824, 281250), acr(29700, 3072, 222750, 4704, 247500, 5120, 247500),
    acr(59340, 5824, 843750, 8918, 937500, 5824, 562500), acr(59400, 3072, 445500, 9408, 990000, 6144, 594000),
];
/// `audio_clock_info_table_36bpc`.
pub const ACR_36BPP: [Acr; 14] = [
    acr(2517, 9152, 84375, 7007, 48875, 9152, 56250), acr(2518, 9152, 84375, 7007, 48875, 9152, 56250),
    acr(2520, 4096, 37800, 6272, 42000, 6144, 37800), acr(2700, 4096, 40500, 6272, 45000, 6144, 40500),
    acr(2702, 8192, 81081, 6272, 45045, 8192, 54054), acr(2703, 8192, 81081, 6272, 45045, 8192, 54054),
    acr(5400, 4096, 81000, 6272, 90000, 6144, 81000), acr(5405, 4096, 81081, 6272, 90090, 6144, 81081),
    acr(7417, 11648, 316406, 17836, 351562, 11648, 210937), acr(7425, 4096, 111375, 6272, 123750, 6144, 111375),
    acr(14835, 11648, 632812, 17836, 703125, 11648, 421875), acr(14850, 4096, 222750, 6272, 247500, 6144, 222750),
    acr(29670, 5824, 632812, 8918, 703125, 5824, 421875), acr(29700, 4096, 445500, 4704, 371250, 5120, 371250),
];
/// `audio_clock_info_table_48bpc`.
pub const ACR_48BPP: [Acr; 14] = [
    acr(2517, 4576, 56250, 7007, 62500, 6864, 56250), acr(2518, 4576, 56250, 7007, 62500, 6864, 56250),
    acr(2520, 4096, 50400, 6272, 56000, 6144, 50400), acr(2700, 4096, 54000, 6272, 60000, 6144, 54000),
    acr(2702, 4096, 54054, 6267, 60060, 8192, 54054), acr(2703, 4096, 54054, 6272, 60060, 8192, 54054),
    acr(5400, 4096, 108000, 6272, 120000, 6144, 108000), acr(5405, 4096, 108108, 6272, 120120, 6144, 108108),
    acr(7417, 11648, 421875, 17836, 468750, 11648, 281250), acr(7425, 4096, 148500, 6272, 165000, 6144, 148500),
    acr(14835, 11648, 843750, 8918, 468750, 11648, 281250), acr(14850, 4096, 297000, 6272, 330000, 6144, 297000),
    acr(29670, 5824, 843750, 4459, 468750, 5824, 562500), acr(29700, 3072, 445500, 4704, 495000, 5120, 495000),
];

/// `get_audio_clock_info`: the table entry of exactly this pixel clock (in
/// 10 kHz), else HDMI's "other" N with CTS = the clock in kHz.
pub fn audio_clock_info(depth: Depth, requested_100hz: u32, actual_100hz: u32) -> Acr {
    let table: &[Acr] = match depth { Depth::Bpc16 => &ACR_48BPP, Depth::Bpc12 => &ACR_36BPP, _ => &ACR_24BPP };
    let p = requested_100hz / 100;
    for e in table {
        if e.pixel_10khz > p { break; }
        if e.pixel_10khz == p { return *e; }
    }
    let actual = if actual_100hz == 0 { requested_100hz } else { actual_100hz };
    acr(actual / 100, 4096, actual / 10, 6272, actual / 10, 6144, actual / 10)
}

// ── The stream encoder's audio (AFMT, HDMI ACR, DP SDP) ──────────────

/// `enc1_se_enable_audio_clock`.
pub fn enable_audio_clock(m: &mut impl Mmio, dig_inst: u32, on: bool) {
    update(m, dig::at(dig_inst, regs::AFMT_CNTL), &[(regs::AFMT_AUDIO_CLOCK_EN, on as u32)]);
}
/// `afmt31_poweron` (DCN 3.5.1 sets `enable_mem_low_power.afmt`).
pub fn afmt_poweron(m: &mut impl Mmio, dig_inst: u32) {
    update(m, dig::at(dig_inst, regs::AFMT_MEM_PWR), &[(regs::AFMT_MEM_PWR_DIS, 1), (regs::AFMT_MEM_PWR_FORCE, 0)]);
}
/// `afmt31_powerdown`.
pub fn afmt_powerdown(m: &mut impl Mmio, dig_inst: u32) {
    update(m, dig::at(dig_inst, regs::AFMT_MEM_PWR), &[(regs::AFMT_MEM_PWR_DIS, 0), (regs::AFMT_MEM_PWR_FORCE, 1)]);
}

/// `speakers_to_channels`: the speaker allocation byte to the channel mask.
pub fn speakers_to_channels(speakers: u8) -> u8 {
    let bit = |n: u32| (speakers >> n) & 1;
    let (fl_fr, lfe, fc, rl_rr, rc, flc_frc, rlc_rrc) = (bit(0), bit(1), bit(2), bit(3), bit(4), bit(5), bit(6));
    // FL, FR, LFE, FC, RL_RC, RR, RC_RLC_FLC, RRC_FRC in bits 0..7.
    let mut ch = [fl_fr, fl_fr, lfe, fc, 0, 0, 0, 0];
    if rl_rr != 0 { ch[4] = rl_rr; ch[5] = rl_rr; ch[6] = rc; } else { ch[4] = rc; }
    if flc_frc != 0 { ch[6] = flc_frc; ch[7] = flc_frc; } else { ch[6] = rlc_rrc; ch[7] = rlc_rrc; }
    ch.iter().enumerate().fold(0, |a, (i, &b)| a | b << i)
}

/// `afmt3_setup_hdmi_audio`.
pub fn afmt_setup_hdmi_audio(m: &mut impl Mmio, d: u32) {
    afmt_poweron(m, d);
    update(m, dig::at(d, regs::AFMT_AUDIO_PACKET_CONTROL), &[(regs::AFMT_60958_CS_UPDATE, 1)]);
    update(m, dig::at(d, regs::AFMT_AUDIO_PACKET_CONTROL2), &[(regs::AFMT_AUDIO_LAYOUT_OVRD, 0), (regs::AFMT_60958_OSF_OVRD, 0)]);
    update(m, dig::at(d, regs::AFMT_60958_0), &[(regs::AFMT_60958_CS_CHANNEL_NUMBER_L, 1), (regs::AFMT_60958_CS_CLOCK_ACCURACY, 0)]);
    update(m, dig::at(d, regs::AFMT_60958_1), &[(regs::AFMT_60958_CS_CHANNEL_NUMBER_R, 2)]);
    let mut f = [(0, 0); 6];
    for (k, slot) in f.iter_mut().enumerate() { *slot = (regs::afmt_60958_cs_channel_number(k as u32 + 2), k as u32 + 3); }
    update(m, dig::at(d, regs::AFMT_60958_2), &f);
}

/// `afmt3_se_audio_setup`: the endpoint feeding this encoder, and its channels.
pub fn afmt_se_audio_setup(m: &mut impl Mmio, d: u32, az_inst: u32, info: &AudioInfo) {
    set(m, dig::at(d, regs::AFMT_AUDIO_SRC_CONTROL), &[(regs::AFMT_AUDIO_SRC_SELECT, az_inst)]);
    update(m, dig::at(d, regs::AFMT_AUDIO_PACKET_CONTROL2), &[(regs::AFMT_AUDIO_CHANNEL_ENABLE, speakers_to_channels(info.speakers) as u32)]);
    // afmt_poweron exists on DCN 3.1+, so AFMT_MEM_PWR_FORCE is not touched here.
}

/// `enc3_se_hdmi_audio_setup`: AFMT clock on, `enc3_se_setup_hdmi_audio` (AFMT,
/// audio packet delay, automatic ACR from the table), then `afmt3_se_audio_setup`.
pub fn hdmi_audio_setup(m: &mut impl Mmio, d: u32, az_inst: u32, info: &AudioInfo, c: &Crtc) {
    enable_audio_clock(m, d, true);
    afmt_setup_hdmi_audio(m, d);
    update(m, dig::at(d, regs::HDMI_AUDIO_PACKET_CONTROL), &[(regs::HDMI_AUDIO_DELAY_EN, 1)]);
    update(m, dig::at(d, regs::HDMI_ACR_PACKET_CONTROL), &[(regs::HDMI_ACR_AUTO_SEND, 1), (regs::HDMI_ACR_SOURCE, 0), (regs::HDMI_ACR_AUDIO_PRIORITY, 0)]);
    let a = audio_clock_info(c.depth, c.requested_100hz, c.calculated_100hz);
    update(m, dig::at(d, regs::HDMI_ACR_32_0), &[(regs::HDMI_ACR_CTS, a.cts_32)]);
    update(m, dig::at(d, regs::HDMI_ACR_32_1), &[(regs::HDMI_ACR_N, a.n_32)]);
    update(m, dig::at(d, regs::HDMI_ACR_44_0), &[(regs::HDMI_ACR_CTS, a.cts_44)]);
    update(m, dig::at(d, regs::HDMI_ACR_44_1), &[(regs::HDMI_ACR_N, a.n_44)]);
    update(m, dig::at(d, regs::HDMI_ACR_48_0), &[(regs::HDMI_ACR_CTS, a.cts_48)]);
    update(m, dig::at(d, regs::HDMI_ACR_48_1), &[(regs::HDMI_ACR_N, a.n_48)]);
    afmt_se_audio_setup(m, d, az_inst, info);
}

/// `enc3_se_dp_audio_setup`.
pub fn dp_audio_setup(m: &mut impl Mmio, d: u32, az_inst: u32, info: &AudioInfo) { afmt_se_audio_setup(m, d, az_inst, info); }

/// `enc3_se_dp_audio_enable`: AFMT clock, `enc3_se_setup_dp_audio` (ATP N
/// 0x8000, automatic timestamps, `afmt3_setup_dp_audio`), then
/// `enc1_se_enable_dp_audio` (ASP, ATP and AIP, then the stream).
pub fn dp_audio_enable(m: &mut impl Mmio, d: u32) {
    enable_audio_clock(m, d, true);
    set(m, dig::at(d, regs::DP_SEC_AUD_N), &[(regs::DP_SEC_AUD_N_MASK, 0x8000)]);
    set(m, dig::at(d, regs::DP_SEC_TIMESTAMP), &[(regs::DP_SEC_TIMESTAMP_MODE, 1)]);
    afmt_poweron(m, d);
    update(m, dig::at(d, regs::AFMT_AUDIO_PACKET_CONTROL), &[(regs::AFMT_60958_CS_UPDATE, 1)]);
    update(m, dig::at(d, regs::AFMT_AUDIO_PACKET_CONTROL2), &[(regs::AFMT_AUDIO_LAYOUT_OVRD, 0), (regs::AFMT_60958_OSF_OVRD, 0)]);
    update(m, dig::at(d, regs::AFMT_INFOFRAME_CONTROL0), &[(regs::AFMT_AUDIO_INFO_UPDATE, 1)]);
    update(m, dig::at(d, regs::AFMT_60958_0), &[(regs::AFMT_60958_CS_CLOCK_ACCURACY, 0)]);
    let sec = dig::at(d, regs::DP_SEC_CNTL);
    update(m, sec, &[(regs::DP_SEC_ASP_ENABLE, 1)]);
    update(m, sec, &[(regs::DP_SEC_ATP_ENABLE, 1), (regs::DP_SEC_AIP_ENABLE, 1)]);
    update(m, sec, &[(regs::DP_SEC_STREAM_ENABLE, 1)]);
}

/// `enc1_se_dp_audio_disable`: the audio SDPs off, the secondary stream kept on
/// while anything else in DP_SEC_CNTL is, then the AFMT clock off.
pub fn dp_audio_disable(m: &mut impl Mmio, d: u32) {
    let sec = dig::at(d, regs::DP_SEC_CNTL);
    update(m, sec, &[(regs::DP_SEC_ASP_ENABLE, 0), (regs::DP_SEC_ATP_ENABLE, 0), (regs::DP_SEC_AIP_ENABLE, 0),
        (regs::DP_SEC_ACM_ENABLE, 0), (regs::DP_SEC_STREAM_ENABLE, 0)]);
    if m.read(sec) != 0 { update(m, sec, &[(regs::DP_SEC_STREAM_ENABLE, 1)]); }
    enable_audio_clock(m, d, false);
}

/// `enc1_se_hdmi_audio_disable`.
pub fn hdmi_audio_disable(m: &mut impl Mmio, d: u32) {
    afmt_powerdown(m, d);
    enable_audio_clock(m, d, false);
}

/// `afmt3_audio_mute_control`: AFMT memory on (or off), then the audio samples.
pub fn audio_mute_control(m: &mut impl Mmio, d: u32, mute: bool) {
    if mute { afmt_powerdown(m, d) } else { afmt_poweron(m, d) }
    update(m, dig::at(d, regs::AFMT_AUDIO_PACKET_CONTROL), &[(regs::AFMT_AUDIO_SAMPLE_SEND, !mute as u32)]);
}

/// The audio part of `enc35_stream_encoder_hdmi_set_stream_attribute`, after the
/// General Control packet: no ACP packets, the audio InfoFrame sent (the AFMT's
/// double-buffered AUDIO_INFO taken now) on line 2.
pub fn hdmi_audio_infoframe(m: &mut impl Mmio, d: u32) {
    update(m, dig::at(d, dig::HDMI_VBI_PACKET_CONTROL), &[(dig::HDMI_ACP_SEND, 0)]);
    update(m, dig::at(d, dig::HDMI_INFOFRAME_CONTROL0), &[(dig::HDMI_AUDIO_INFO_SEND, 1)]);
    update(m, dig::at(d, regs::AFMT_INFOFRAME_CONTROL0), &[(regs::AFMT_AUDIO_INFO_UPDATE, 1)]);
    update(m, dig::at(d, dig::HDMI_INFOFRAME_CONTROL1), &[(dig::HDMI_AUDIO_INFO_LINE, 2)]);
}

// ── One stream's audio, in DC's order ────────────────────────────────

/// One stream with audio: the endpoint, the DIG (stream encoder = AFMT = VPG),
/// the OTG, the signal, the timing's audio view and the sink's audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stream {
    pub endpoint: u32,
    pub dig: u32,
    pub otg: u32,
    pub signal: Signal,
    pub crtc: Crtc,
    pub info: AudioInfo,
    /// The DP DTO source clock (`get_dp_ref_clk_frequency`), for DP only.
    pub dprefclk_khz: u32,
}
impl Stream {
    /// The stream for a head lit at `t`, or None when DC would give it no endpoint.
    pub fn new(info: AudioInfo, signal: Signal, dig: u32, otg: u32, t: &Timing, dprefclk_khz: u32) -> Option<Stream> {
        if !info.wants_endpoint() || !matches!(signal, Signal::Hdmi | Signal::DisplayPort) { return None; }
        Some(Stream { endpoint: endpoint_for(dig), dig, otg, signal, crtc: Crtc::of(t), info, dprefclk_khz })
    }
}

/// `setup_dio_audio_output`.
pub fn setup_audio_output(m: &mut impl Mmio, s: &Stream) {
    if s.signal.is_dp() { dp_audio_setup(m, s.dig, s.endpoint, &s.info) }
    else { hdmi_audio_setup(m, s.dig, s.endpoint, &s.info, &s.crtc) }
}

/// Before the timing: `init_hw`'s endpoint setup (endpoint 0), the audio DTO
/// (`dce110_apply_ctx_to_hw`), the encoder's audio and the endpoint
/// (`dce110_apply_single_controller_ctx_to_hw`).
pub fn program(m: &mut impl Mmio, s: &Stream) {
    hw_init(m, 0);
    setup_audio_dto(m, s);
    setup_audio_output(m, s);
    az_configure(m, s.endpoint, s.signal, &s.crtc, &s.info);
}

/// `dce110_enable_audio_stream` (the PME workaround is an SMU message, not
/// sent: see the ledger): the endpoint on, then `enable_dio_audio_packet`.
pub fn enable_audio_stream(m: &mut impl Mmio, s: &Stream) {
    az_enable(m, s.endpoint);
    if s.signal.is_dp() { dp_audio_enable(m, s.dig); }
    audio_mute_control(m, s.dig, false);
}

/// `dce110_disable_audio_stream` (`disable_dio_audio_packet`), then the
/// endpoint off (`dce_aud_az_disable`), as `dcn20_reset_back_end_for_pipe` does.
pub fn disable_audio_stream(m: &mut impl Mmio, s: &Stream) {
    audio_mute_control(m, s.dig, true);
    if s.signal.is_dp() { dp_audio_disable(m, s.dig) } else { hdmi_audio_disable(m, s.dig) }
    az_disable(m, s.endpoint);
}
