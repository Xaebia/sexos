// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! NVIDIA HDMI 2.1 Audio (`01:00.1` `10de:228b`), VRR / G-Sync Adaptive Refresh
//! (48–360 Hz + LFC), and CTA-861.3 HDR10 Static Metadata Type 1 InfoFrames
//! (`no_std` + `alloc`).
//!
//! Covers three GA104 / HDMI 2.1 display-pipeline subsystems:
//! 1. **HDMI 2.1 Audio (`10de:228b`, PCI `01:00.1`):**
//!    - Intel HDA / CEA-861-G EDID-Like Data (ELD) packet encoder & validator,
//!      plus bridge to R535 `SET_ELD_AUDIO_CAPS` (`0x731144`).
//!    - HDA-over-HDMI stream format descriptor (2–8 channels LPCM,
//!      48 / 96 / 192 kHz, 16 / 24-bit) and CTA-861 Audio InfoFrame.
//!    - HDMI 2.1 Audio Clock Regeneration (`N` / `CTS`) solver for both TMDS
//!      (integer & 1000/1001 fractional clocks) and HDMI 2.1 FRL links
//!      (3/6/8/10/12 Gbps per lane).
//! 2. **VRR / G-Sync Adaptive Refresh (`VrrTimingConfig`):**
//!    - Exact min/max `vtotal` front-porch extension for `48–360 Hz` panels.
//!    - Low Framerate Compensation (LFC) integer frame-multiplication below
//!      `min_refresh_hz`.
//! 3. **CTA-861.3 HDR10 Static Metadata Type 1 InfoFrame (`Hdr10InfoFrame`):**
//!    - Bit-exact 30-byte Dynamic Range and Mastering InfoFrame (`0x87`, v1,
//!      len 26) with additive checksum, BT.2020 primaries, D65 white point,
//!      SMPTE ST 2084 (PQ) EOTF, mastering luminance (e.g., 1000 / 0.0005 nits),
//!      MaxCLL, and MaxFALL.

extern crate alloc;

use alloc::vec::Vec;

use crate::wr32;

/// PCI Vendor ID for NVIDIA Corporation.
pub const NV_HDA_PCI_VENDOR: u16 = 0x10DE;
/// PCI Device ID for Ampere GA104 High Definition Audio Controller (`01:00.1`).
pub const NV_HDA_PCI_DEVICE_GA104: u16 = 0x228B;
/// Canonical PCI BDF of the GA104 HDMI Audio function on RTX 3070 Laptop.
pub const NV_HDA_PCI_BDF: &str = "01:00.1";
/// PCI Bus / Device / Function tuple for the GA104 HDMI Audio function.
pub const NV_HDA_PCI_LOCATION: (u8, u8, u8) = (0x01, 0x00, 0x01);

/// Minimum supported VRR refresh rate (Hz).
pub const VRR_MIN_SUPPORTED_HZ: u16 = 48;
/// Maximum supported VRR refresh rate (Hz).
pub const VRR_MAX_SUPPORTED_HZ: u16 = 360;

/// CTA-861.3 Dynamic Range and Mastering InfoFrame packet type (`HB0`).
pub const HDR10_INFOFRAME_TYPE: u8 = 0x87;
/// CTA-861.3 DRM InfoFrame version (`HB1`).
pub const HDR10_INFOFRAME_VERSION: u8 = 0x01;
/// CTA-861.3 DRM InfoFrame payload length excluding checksum (`HB2`).
pub const HDR10_INFOFRAME_PAYLOAD_LEN: u8 = 26;
/// Total encoded CTA-861.3 HDR10 InfoFrame size in bytes (`3 + 1 + 26`).
pub const HDR10_INFOFRAME_SIZE: usize = 30;

/// CTA-861 Audio InfoFrame packet type (`HB0`).
pub const AUDIO_INFOFRAME_TYPE: u8 = 0x84;
/// CTA-861 Audio InfoFrame version (`HB1`).
pub const AUDIO_INFOFRAME_VERSION: u8 = 0x01;
/// CTA-861 Audio InfoFrame payload length (`HB2`).
pub const AUDIO_INFOFRAME_PAYLOAD_LEN: u8 = 10;
/// Total encoded CTA-861 Audio InfoFrame size in bytes (`3 + 1 + 10`).
pub const AUDIO_INFOFRAME_SIZE: usize = 14;

/// Maximum 20-bit unsigned value representable in HDMI ACR `N` and `CTS` fields.
pub const HDMI_ACR_20BIT_MAX: u32 = (1 << 20) - 1;

/// Errors returned by HDMI 2.1 audio, VRR, and HDR10 encoders/validators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayAudioError {
    /// Channel count is outside the supported 2..=8 LPCM range.
    InvalidChannels(u8),
    /// ELD monitor name exceeds the 16-byte CEA-861 / HDA limit.
    MonitorNameTooLong(usize),
    /// ELD contains zero or more than 15 Short Audio Descriptors.
    InvalidSadCount(usize),
    /// ELD packet is malformed or fails structural/checksum verification.
    InvalidEld(&'static str),
    /// Invalid HDMI link clock or unsupported FRL lane rate.
    InvalidLinkClock,
    /// Invalid VRR panel timing or refresh bounds outside 48–360 Hz.
    InvalidVrrTiming(&'static str),
    /// HDR10 InfoFrame header, length, descriptor ID, or checksum mismatch.
    InvalidHdr10InfoFrame(&'static str),
    /// R535 ELD parameter construction rejected display mask or head index.
    InvalidDisplayTarget,
}

// ---------------------------------------------------------------------------
// 1. NVIDIA HDMI 2.1 Audio (`01:00.1` `10de:228b`): ELD, HDA stream, N/CTS
// ---------------------------------------------------------------------------

/// Supported LPCM audio sample rates for HDA-over-HDMI 2.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AudioSampleRate {
    Hz48000,
    Hz96000,
    Hz192000,
}

impl AudioSampleRate {
    /// Sample rate in Hz.
    #[inline]
    pub const fn hz(self) -> u32 {
        match self {
            Self::Hz48000 => 48_000,
            Self::Hz96000 => 96_000,
            Self::Hz192000 => 192_000,
        }
    }

    /// CEA-861 Short Audio Descriptor sample-rate bit (byte 1).
    #[inline]
    pub const fn sad_bit(self) -> u8 {
        match self {
            Self::Hz48000 => 1 << 2,
            Self::Hz96000 => 1 << 4,
            Self::Hz192000 => 1 << 6,
        }
    }

    /// R535 `NV0073_CTRL_DFP_SET_ELD_AUDIO_CAPS` max-frequency CEA enum code.
    #[inline]
    pub const fn r535_max_freq_code(self) -> u32 {
        match self {
            Self::Hz48000 => 3,
            Self::Hz96000 => 5,
            Self::Hz192000 => 7,
        }
    }

    /// Intel HDA Stream Format (`FMT`) sample rate multiplier bits `[13:11]`.
    #[inline]
    pub const fn hda_fmt_mult_bits(self) -> u16 {
        match self {
            Self::Hz48000 => 0b000 << 11,  // x1 (48 kHz)
            Self::Hz96000 => 0b001 << 11,  // x2 (96 kHz)
            Self::Hz192000 => 0b011 << 11, // x4 (192 kHz)
        }
    }
}

/// Supported LPCM sample bit depths for HDA-over-HDMI 2.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AudioBitDepth {
    Bits16,
    Bits24,
}

impl AudioBitDepth {
    /// Sample width in bits.
    #[inline]
    pub const fn bits(self) -> u8 {
        match self {
            Self::Bits16 => 16,
            Self::Bits24 => 24,
        }
    }

    /// CEA-861 LPCM Short Audio Descriptor bit-depth flag (byte 2).
    #[inline]
    pub const fn sad_bit(self) -> u8 {
        match self {
            Self::Bits16 => 1 << 0,
            Self::Bits24 => 1 << 2,
        }
    }

    /// Intel HDA Stream Format (`FMT`) bits-per-sample field `[6:4]`.
    #[inline]
    pub const fn hda_fmt_bits(self) -> u16 {
        match self {
            Self::Bits16 => 0b001 << 4, // 16-bit in 16-bit container
            Self::Bits24 => 0b011 << 4, // 24-bit in 32-bit container
        }
    }
}

/// CEA-861 Short Audio Descriptor (3 bytes) embedded in an ELD packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortAudioDescriptor {
    /// Audio format code (`1` = LPCM per CEA-861).
    pub format_code: u8,
    /// Maximum channels supported (`1..=8`).
    pub max_channels: u8,
    /// Sample-rate bitmask (bit 0=32k, 1=44.1k, 2=48k, 3=88.2k, 4=96k, 5=176.4k, 6=192k).
    pub sample_rate_mask: u8,
    /// Format-specific byte (for LPCM: bit 0=16-bit, bit 1=20-bit, bit 2=24-bit).
    pub bit_depth_mask: u8,
}

impl ShortAudioDescriptor {
    /// Construct an LPCM Short Audio Descriptor for `channels` (`2..=8`),
    /// sample-rate mask, and bit-depth mask.
    pub const fn lpcm(
        max_channels: u8,
        sample_rate_mask: u8,
        bit_depth_mask: u8,
    ) -> Result<Self, DisplayAudioError> {
        if max_channels < 2 || max_channels > 8 {
            return Err(DisplayAudioError::InvalidChannels(max_channels));
        }
        Ok(Self {
            format_code: 1,
            max_channels,
            sample_rate_mask: sample_rate_mask & 0x7F,
            bit_depth_mask: bit_depth_mask & 0x07,
        })
    }

    /// Encode this SAD into its 3-byte CEA-861 wire representation.
    #[inline]
    pub const fn encode(self) -> [u8; 3] {
        let b0 = ((self.format_code & 0x0F) << 3) | (self.max_channels.saturating_sub(1) & 0x07);
        [b0, self.sample_rate_mask & 0x7F, self.bit_depth_mask]
    }

    /// Decode a 3-byte CEA-861 SAD.
    #[inline]
    pub const fn decode(raw: [u8; 3]) -> Self {
        let format_code = (raw[0] >> 3) & 0x0F;
        let max_channels = (raw[0] & 0x07) + 1;
        Self {
            format_code,
            max_channels,
            sample_rate_mask: raw[1] & 0x7F,
            bit_depth_mask: raw[2],
        }
    }
}

/// Speaker allocation bitmap (CEA-861 / HDA ELD byte 7).
pub mod speaker_alloc {
    /// Front Left / Front Right (2.0 stereo).
    pub const STEREO_2_0: u8 = 0x01;
    /// FL/FR + LFE + FC + RL/RR (5.1 surround).
    pub const SURROUND_5_1: u8 = 0x0F;
    /// FL/FR + LFE + FC + RL/RR + RLC/RRC (7.1 surround).
    pub const SURROUND_7_1: u8 = 0x4F;
}

/// EDID-Like Data (ELD) descriptor passed from the NVIDIA display engine to
/// the GA104 HDA-over-HDMI controller (`01:00.1` `10de:228b`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EldDescriptor {
    /// 3-character ASCII PNP manufacturer ID (e.g., `*b"DEL"`, `*b"GSM"`, `*b"SAM"`).
    pub vendor: [u8; 3],
    /// 16-bit little-endian EDID product code.
    pub product_code: u16,
    /// 64-bit hardware port identifier (ELD bytes 8..16).
    pub port_id: u64,
    /// Monitor name ASCII bytes (0..=16 bytes).
    pub monitor_name: Vec<u8>,
    /// Speaker allocation bitmap (see [`speaker_alloc`]).
    pub speaker_allocation: u8,
    /// Audio sync delay in 2 ms increments.
    pub audio_sync_delay_2ms: u8,
    /// Whether the HDMI sink supports HDCP.
    pub hdcp: bool,
    /// Whether the HDMI sink supports ACP/ISRC (Supports AI).
    pub supports_ai: bool,
    /// Short Audio Descriptors (1..=15 entries).
    pub sads: Vec<ShortAudioDescriptor>,
}

/// Encoded ELD wire payload + integrity checksum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedEld {
    /// DWORD-aligned ELD bytes (length = `4 + baseline_eld_len * 4`).
    pub bytes: Vec<u8>,
    /// Baseline ELD length in 32-bit DWORDs (ELD byte 2).
    pub baseline_dwords: u8,
    /// 2's-complement additive byte checksum over `bytes` (0 when appended).
    pub checksum: u8,
}

impl EldDescriptor {
    /// Encode the ELD descriptor into its DWORD-aligned HDA wire format
    /// (Intel HDA Spec Rev 1.0a §7.3.3.36).
    pub fn encode(&self) -> Result<EncodedEld, DisplayAudioError> {
        if self.monitor_name.len() > 16 {
            return Err(DisplayAudioError::MonitorNameTooLong(
                self.monitor_name.len(),
            ));
        }
        if self.sads.is_empty() || self.sads.len() > 15 {
            return Err(DisplayAudioError::InvalidSadCount(self.sads.len()));
        }

        let mnl = self.monitor_name.len();
        let sad_count = self.sads.len();
        let unpadded_len = 20 + mnl + 3 * sad_count;
        // Baseline ELD length is the number of 32-bit DWORDs after the 4-byte header.
        let baseline_dwords = (unpadded_len - 4).div_ceil(4);
        let total_len = 4 + baseline_dwords * 4;
        if baseline_dwords > u8::MAX as usize || total_len > 96 {
            return Err(DisplayAudioError::InvalidEld(
                "ELD exceeds 96-byte R535 buffer",
            ));
        }

        let mut buf = alloc::vec![0u8; total_len];
        // Byte 0: ELD_Ver = 2 (CEA-861D or later) in bits [7:3].
        buf[0] = 2 << 3;
        // Byte 1: reserved (0).
        // Byte 2: Baseline_ELD_Len (DWORDs).
        buf[2] = baseline_dwords as u8;
        // Byte 3: reserved (0).
        // Byte 4: CEA_EDID_Ver = 3 (CEA-861-C+) in bits [7:5] | MNL in bits [4:0].
        buf[4] = (3 << 5) | (mnl as u8 & 0x1F);
        // Byte 5: SAD_Count [7:4] | Conn_Type=0 (HDMI) [3:2] | S_AI [1] | HDCP [0].
        buf[5] = ((sad_count as u8 & 0x0F) << 4)
            | (u8::from(self.supports_ai) << 1)
            | u8::from(self.hdcp);
        // Byte 6: Audio sync delay (2 ms units).
        buf[6] = self.audio_sync_delay_2ms;
        // Byte 7: Speaker allocation bitmap.
        buf[7] = self.speaker_allocation & 0x7F;
        // Bytes 8..16: Port_ID (LE u64).
        buf[8..16].copy_from_slice(&self.port_id.to_le_bytes());
        // Bytes 16..18: Manufacturer_Name (packed 5-bit PNP ID, big-endian).
        let letter = |b: u8| u16::from(b.to_ascii_uppercase().saturating_sub(b'A') + 1) & 0x1F;
        let mfg = (letter(self.vendor[0]) << 10)
            | (letter(self.vendor[1]) << 5)
            | letter(self.vendor[2]);
        buf[16..18].copy_from_slice(&mfg.to_be_bytes());
        // Bytes 18..20: Product_Code (LE u16).
        buf[18..20].copy_from_slice(&self.product_code.to_le_bytes());
        // Bytes 20..20+MNL: Monitor_Name_String.
        buf[20..20 + mnl].copy_from_slice(&self.monitor_name);
        // Bytes 20+MNL..: Short Audio Descriptors (3 bytes each).
        for (i, sad) in self.sads.iter().enumerate() {
            let off = 20 + mnl + i * 3;
            buf[off..off + 3].copy_from_slice(&sad.encode());
        }

        let checksum = additive_checksum(&buf);
        Ok(EncodedEld {
            bytes: buf,
            baseline_dwords: baseline_dwords as u8,
            checksum,
        })
    }

    /// Encode into the 120-byte R535 `NV0073_CTRL_CMD_DFP_SET_ELD_AUDIO_CAPS`
    /// (`0x731144`) parameter block for GSP-RM publication.
    pub fn to_r535_eld_params(
        &self,
        display_id: u32,
        head: u8,
        max_rate: AudioSampleRate,
    ) -> Result<[u8; 120], DisplayAudioError> {
        if !display_id.is_power_of_two() || head >= 4 {
            return Err(DisplayAudioError::InvalidDisplayTarget);
        }
        let encoded = self.encode()?;
        let mut params = [0u8; 120];
        wr32(&mut params, 4, display_id);
        wr32(&mut params, 8, encoded.bytes.len() as u32);
        params[12..12 + encoded.bytes.len()].copy_from_slice(&encoded.bytes);
        wr32(&mut params, 108, max_rate.r535_max_freq_code());
        wr32(&mut params, 112, 3); // PD=1, ELDV=1
        wr32(&mut params, 116, u32::from(head));
        Ok(params)
    }
}

/// Compute the 2's-complement additive byte checksum (`(0 - sum) & 0xFF`).
#[inline]
pub fn additive_checksum(bytes: &[u8]) -> u8 {
    let sum = bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    0u8.wrapping_sub(sum)
}

/// Validate an encoded ELD packet's version, DWORD length, MNL/SAD bounds,
/// and additive checksum.
pub fn validate_eld(encoded: &EncodedEld) -> Result<(), DisplayAudioError> {
    let b = &encoded.bytes;
    if b.len() < 20 || b.len() % 4 != 0 {
        return Err(DisplayAudioError::InvalidEld(
            "ELD length must be >= 20 and 4-byte aligned",
        ));
    }
    if (b[0] >> 3) != 2 {
        return Err(DisplayAudioError::InvalidEld("unsupported ELD version"));
    }
    let expected_len = 4 + usize::from(b[2]) * 4;
    if b[2] != encoded.baseline_dwords || expected_len != b.len() {
        return Err(DisplayAudioError::InvalidEld("ELD baseline_dwords mismatch"));
    }
    let mnl = usize::from(b[4] & 0x1F);
    let sad_count = usize::from((b[5] >> 4) & 0x0F);
    if mnl > 16 || sad_count == 0 || 20 + mnl + 3 * sad_count > b.len() {
        return Err(DisplayAudioError::InvalidEld(
            "ELD MNL or SAD count exceeds payload",
        ));
    }
    let sum = b
        .iter()
        .fold(encoded.checksum, |acc, &x| acc.wrapping_add(x));
    if sum != 0 {
        return Err(DisplayAudioError::InvalidEld("ELD checksum mismatch"));
    }
    Ok(())
}

/// HDMI 2.1 link signaling mode for Audio Clock Regeneration (`N` / `CTS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdmiLinkMode {
    /// Legacy TMDS link with exact pixel/TMDS clock in kHz (e.g., 74250, 148500,
    /// 297000, 594000, or 1000/1001 fractional clocks like 148352, 296703, 593407).
    Tmds { tmds_clock_khz: u32 },
    /// HDMI 2.1 Fixed Rate Link (FRL) with per-lane rate in Gbps (3, 6, 8, 10, 12)
    /// and lane count (3 or 4).
    Frl { lane_rate_gbps: u8, lanes: u8 },
}

impl HdmiLinkMode {
    /// Effective ACR reference clock in Hz.
    ///
    /// For TMDS, this is the TMDS clock in Hz.
    /// For HDMI 2.1 FRL, this is the 16b/18b FRL character clock (`lane_rate_hz / 18`).
    pub const fn reference_clock_hz(self) -> Result<u64, DisplayAudioError> {
        match self {
            Self::Tmds { tmds_clock_khz } => {
                if tmds_clock_khz < 25_000 || tmds_clock_khz > 600_000 {
                    return Err(DisplayAudioError::InvalidLinkClock);
                }
                Ok(tmds_clock_khz as u64 * 1_000)
            }
            Self::Frl {
                lane_rate_gbps,
                lanes,
            } => {
                let valid = matches!(
                    (lanes, lane_rate_gbps),
                    (3, 3) | (3, 6) | (4, 6) | (4, 8) | (4, 10) | (4, 12)
                );
                if !valid {
                    return Err(DisplayAudioError::InvalidLinkClock);
                }
                // FRL character clock = lane_rate_bps / 18 (16b/18b line coding).
                Ok((lane_rate_gbps as u64 * 1_000_000_000) / 18)
            }
        }
    }

    /// Total aggregate FRL bandwidth in Gbps, or `None` for TMDS.
    pub const fn frl_bandwidth_gbps(self) -> Option<u8> {
        match self {
            Self::Frl {
                lane_rate_gbps,
                lanes,
            } => Some(lane_rate_gbps * lanes),
            Self::Tmds { .. } => None,
        }
    }
}

/// HDMI 2.1 Audio Clock Regeneration (ACR) `N` and `CTS` parameters.
///
/// Satisfies the HDMI specification relation:
/// `128 * f_s = f_link * N / CTS`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioClockRegen {
    /// 20-bit ACR divider `N`.
    pub n: u32,
    /// 20-bit Cycle Time Stamp `CTS`.
    pub cts: u32,
}

impl AudioClockRegen {
    /// Compute spec-compliant HDMI 2.1 `N` and `CTS` for `sample_rate` and `link`.
    ///
    /// Follows HDMI 2.1 Tables 7-1, 7-2 (TMDS), and 7-3 (FRL).
    pub const fn compute(
        sample_rate: AudioSampleRate,
        link: HdmiLinkMode,
    ) -> Result<Self, DisplayAudioError> {
        match link {
            HdmiLinkMode::Tmds { tmds_clock_khz } => {
                if tmds_clock_khz < 25_000 || tmds_clock_khz > 600_000 {
                    return Err(DisplayAudioError::InvalidLinkClock);
                }
                // Check standard 1000/1001 fractional TMDS clocks (HDMI 2.1 Table 7-2).
                let (n, cts) = match (sample_rate, tmds_clock_khz) {
                    (AudioSampleRate::Hz48000, 74_176) => (11_648, 140_625),
                    (AudioSampleRate::Hz48000, 148_352) => (11_648, 281_250),
                    (AudioSampleRate::Hz48000, 296_703) => (5_824, 281_250),
                    (AudioSampleRate::Hz48000, 593_407) => (5_824, 562_500),
                    (AudioSampleRate::Hz96000, 74_176) => (23_296, 140_625),
                    (AudioSampleRate::Hz96000, 148_352) => (23_296, 281_250),
                    (AudioSampleRate::Hz96000, 296_703) => (11_648, 281_250),
                    (AudioSampleRate::Hz96000, 593_407) => (11_648, 562_500),
                    (AudioSampleRate::Hz192000, 74_176) => (46_592, 140_625),
                    (AudioSampleRate::Hz192000, 148_352) => (46_592, 281_250),
                    (AudioSampleRate::Hz192000, 296_703) => (23_296, 281_250),
                    (AudioSampleRate::Hz192000, 593_407) => (23_296, 562_500),
                    // Integer TMDS clocks: N = 6144 / 12288 / 24576 gives exact CTS = tmds_clock_khz!
                    // (128 * 48_000 = 6_144_000; f_tmds_hz * 6144 / 6_144_000 = tmds_clock_khz.)
                    (AudioSampleRate::Hz48000, khz) => (6_144, khz),
                    (AudioSampleRate::Hz96000, khz) => (12_288, khz),
                    (AudioSampleRate::Hz192000, khz) => (24_576, khz),
                };
                Ok(Self { n, cts })
            }
            HdmiLinkMode::Frl {
                lane_rate_gbps,
                lanes,
            } => {
                // Validate FRL mode first.
                if let Err(e) = link.reference_clock_hz() {
                    return Err(e);
                }
                let _ = lanes;
                // HDMI 2.1 Table 7-3 exact integer (N, CTS) pairs for 16b/18b FRL character clocks:
                // 3 Gbps -> f_char = 3e9 / 18;  N_48k = 5760 -> CTS = 156250 (exact)
                // 6 Gbps -> f_char = 6e9 / 18;  N_48k = 5760 -> CTS = 312500 (exact)
                // 8 Gbps -> f_char = 8e9 / 18;  N_48k = 5184 -> CTS = 375000 (exact)
                // 10 Gbps -> f_char = 10e9 / 18; N_48k = 5184 -> CTS = 468750 (exact)
                // 12 Gbps -> f_char = 12e9 / 18; N_48k = 5760 -> CTS = 625000 (exact)
                let (base_n, cts) = match lane_rate_gbps {
                    3 => (5_760u32, 156_250u32),
                    6 => (5_760, 312_500),
                    8 => (5_184, 375_000),
                    10 => (5_184, 468_750),
                    12 => (5_760, 625_000),
                    _ => return Err(DisplayAudioError::InvalidLinkClock),
                };
                let mult = match sample_rate {
                    AudioSampleRate::Hz48000 => 1,
                    AudioSampleRate::Hz96000 => 2,
                    AudioSampleRate::Hz192000 => 4,
                };
                Ok(Self {
                    n: base_n * mult,
                    cts,
                })
            }
        }
    }

    /// True if both `N` and `CTS` fit in the 20-bit HDMI ACR packet fields.
    #[inline]
    pub const fn fits_20bit(self) -> bool {
        self.n > 0 && self.cts > 0 && self.n <= HDMI_ACR_20BIT_MAX && self.cts <= HDMI_ACR_20BIT_MAX
    }

    /// Reconstruct the audio sample rate in Hz implied by `(N, CTS)` and `link_clock_hz`:
    /// `f_s = round(link_clock_hz * N / (128 * CTS))`.
    pub const fn reconstructed_sample_rate_hz(self, link_clock_hz: u64) -> u64 {
        let num = (link_clock_hz as u128) * (self.n as u128);
        let den = 128u128 * (self.cts as u128);
        if den == 0 {
            return 0;
        }
        ((num + den / 2) / den) as u64
    }
}

/// HDA-over-HDMI 2.1 LPCM stream configuration for NVIDIA `01:00.1` (`10de:228b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HdaHdmiStreamConfig {
    /// PCI function ID (defaults to GA104 `10de:228b`).
    pub pci_vendor: u16,
    pub pci_device: u16,
    /// HDA stream tag (`1..=15`).
    pub stream_tag: u8,
    /// Number of LPCM channels (`2..=8`).
    pub channels: u8,
    /// Sample rate (48 / 96 / 192 kHz).
    pub sample_rate: AudioSampleRate,
    /// Sample bit depth (16 / 24-bit).
    pub bit_depth: AudioBitDepth,
    /// Active HDMI TMDS or FRL link mode.
    pub link: HdmiLinkMode,
    /// Computed Audio Clock Regeneration `N` / `CTS` values.
    pub acr: AudioClockRegen,
}

impl HdaHdmiStreamConfig {
    /// Construct and validate a GA104 HDA-over-HDMI 2.1 LPCM stream config.
    pub const fn new_ga104(
        stream_tag: u8,
        channels: u8,
        sample_rate: AudioSampleRate,
        bit_depth: AudioBitDepth,
        link: HdmiLinkMode,
    ) -> Result<Self, DisplayAudioError> {
        if channels < 2 || channels > 8 {
            return Err(DisplayAudioError::InvalidChannels(channels));
        }
        let acr = match AudioClockRegen::compute(sample_rate, link) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok(Self {
            pci_vendor: NV_HDA_PCI_VENDOR,
            pci_device: NV_HDA_PCI_DEVICE_GA104,
            stream_tag: if stream_tag == 0 { 1 } else { stream_tag & 0x0F },
            channels,
            sample_rate,
            bit_depth,
            link,
            acr,
        })
    }

    /// Encode the 16-bit Intel HDA Stream Format (`FMT`) register value
    /// (Intel HDA Spec §3.7.1).
    #[inline]
    pub const fn hda_format_word(self) -> u16 {
        // Bit 15 = 0 (PCM), Bit 14 = 0 (48 kHz base), Bits [13:11] = mult,
        // Bits [10:8] = 0 (div 1), Bits [6:4] = bit depth, Bits [3:0] = channels - 1.
        self.sample_rate.hda_fmt_mult_bits()
            | self.bit_depth.hda_fmt_bits()
            | ((self.channels - 1) as u16 & 0x0F)
    }

    /// CEA-861 Audio InfoFrame Channel Allocation (`CA`) byte for `channels`.
    #[inline]
    pub const fn cea_channel_allocation(self) -> u8 {
        match self.channels {
            2 => 0x00, // FL, FR
            3 => 0x01, // FL, FR, LFE
            4 => 0x03, // FL, FR, LFE, FC
            5 => 0x07, // FL, FR, LFE, FC, RC
            6 => 0x0B, // 5.1 (FL, FR, LFE, FC, RL, RR)
            7 => 0x0F, // 6.1
            8 => 0x13, // 7.1 (FL, FR, LFE, FC, RL, RR, RLC, RRC)
            _ => 0x00,
        }
    }

    /// Encode the 14-byte CTA-861 Audio InfoFrame (`0x84`, v1, len 10) + checksum.
    pub fn encode_audio_infoframe(self) -> [u8; AUDIO_INFOFRAME_SIZE] {
        let mut pkt = [0u8; AUDIO_INFOFRAME_SIZE];
        pkt[0] = AUDIO_INFOFRAME_TYPE;
        pkt[1] = AUDIO_INFOFRAME_VERSION;
        pkt[2] = AUDIO_INFOFRAME_PAYLOAD_LEN;
        // PB1 (pkt[4]): CT=0 (refer to stream header) [7:4] | CC = channels - 1 [2:0].
        pkt[4] = (self.channels - 1) & 0x07;
        // PB2 (pkt[5]): SF=0 (refer to stream header) | SS=0 (refer to stream header).
        // PB4 (pkt[7]): Channel Allocation (CA).
        pkt[7] = self.cea_channel_allocation();
        // PB0 (pkt[3]): checksum over all 14 bytes == 0 mod 256.
        pkt[3] = additive_checksum(&pkt);
        pkt
    }
}

// ---------------------------------------------------------------------------
// 2. VRR / G-Sync Adaptive Refresh (`VrrTimingConfig`, 48–360 Hz + LFC)
// ---------------------------------------------------------------------------

/// Vertical timing result for a requested target framerate under VRR / G-Sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrrFrameTiming {
    /// Requested content refresh rate in millihertz (e.g., `60_000` for 60 Hz).
    pub requested_refresh_mhz: u32,
    /// Actual panel scanout refresh rate in millihertz (after LFC / clamping).
    pub panel_refresh_mhz: u32,
    /// Programmed `vtotal` lines for this frame.
    pub vtotal: u32,
    /// Programmed vertical front porch lines (`vtotal - vactive - vsync - vback`).
    pub vfront_porch: u32,
    /// Whether Low Framerate Compensation (LFC) frame multiplication is active.
    pub lfc_active: bool,
    /// LFC frame repeat multiplier (`1` when native VRR, `2..` when LFC active).
    pub lfc_multiplier: u8,
}

/// VRR / G-Sync Adaptive Refresh timing configuration for 48–360 Hz panels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrrTimingConfig {
    /// Pixel clock in Hz.
    pub pixel_clock_hz: u64,
    /// Horizontal total pixels per scanline.
    pub htotal: u16,
    /// Active vertical lines (e.g., 1080, 1440, 2160).
    pub vactive: u16,
    /// Minimum vertical front porch at `max_refresh_hz`.
    pub vfront_porch_min: u16,
    /// Vertical sync pulse width in lines.
    pub vsync_width: u16,
    /// Vertical back porch in lines.
    pub vback_porch: u16,
    /// Panel minimum VRR refresh rate in Hz (within `48..=360`).
    pub min_refresh_hz: u16,
    /// Panel maximum VRR refresh rate in Hz (within `48..=360`).
    pub max_refresh_hz: u16,
    /// Minimum `vtotal` (corresponding to `max_refresh_hz`).
    pub vtotal_min: u32,
    /// Maximum `vtotal` (extended front porch corresponding to `min_refresh_hz`).
    pub vtotal_max: u32,
    /// Maximum vertical front porch at `min_refresh_hz`.
    pub vfront_porch_max: u32,
}

impl VrrTimingConfig {
    /// Build and validate a VRR / G-Sync timing configuration for a `48–360 Hz` panel.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        pixel_clock_hz: u64,
        htotal: u16,
        vactive: u16,
        vfront_porch_min: u16,
        vsync_width: u16,
        vback_porch: u16,
        min_refresh_hz: u16,
        max_refresh_hz: u16,
    ) -> Result<Self, DisplayAudioError> {
        if htotal == 0 || vactive == 0 || pixel_clock_hz == 0 {
            return Err(DisplayAudioError::InvalidVrrTiming(
                "htotal, vactive, and pixel_clock_hz must be non-zero",
            ));
        }
        if min_refresh_hz < VRR_MIN_SUPPORTED_HZ
            || max_refresh_hz > VRR_MAX_SUPPORTED_HZ
            || min_refresh_hz >= max_refresh_hz
        {
            return Err(DisplayAudioError::InvalidVrrTiming(
                "VRR refresh range must satisfy 48 <= min < max <= 360 Hz",
            ));
        }
        let fixed_v = (vactive as u32) + (vsync_width as u32) + (vback_porch as u32);
        let base_vtotal = fixed_v + (vfront_porch_min as u32);

        // Compute vtotal at max_refresh_hz and min_refresh_hz via front-porch extension.
        let den_max = (htotal as u64) * (max_refresh_hz as u64);
        let den_min = (htotal as u64) * (min_refresh_hz as u64);
        if den_max == 0 || den_min == 0 {
            return Err(DisplayAudioError::InvalidVrrTiming("timing divisor is zero"));
        }

        let computed_vtotal_min = ((pixel_clock_hz + den_max / 2) / den_max) as u32;
        let vtotal_min = if computed_vtotal_min < base_vtotal {
            base_vtotal
        } else {
            computed_vtotal_min
        };
        let vtotal_max = pixel_clock_hz.div_ceil(den_min) as u32;
        if vtotal_max <= vtotal_min {
            return Err(DisplayAudioError::InvalidVrrTiming(
                "pixel clock too low for requested VRR range",
            ));
        }
        let vfront_porch_max = vtotal_max - fixed_v;

        Ok(Self {
            pixel_clock_hz,
            htotal,
            vactive,
            vfront_porch_min,
            vsync_width,
            vback_porch,
            min_refresh_hz,
            max_refresh_hz,
            vtotal_min,
            vtotal_max,
            vfront_porch_max,
        })
    }

    /// True if the panel's VRR range supports Low Framerate Compensation
    /// (`max_refresh_hz >= 2 * min_refresh_hz`, standard G-Sync / VESA Adaptive-Sync rule).
    #[inline]
    pub const fn lfc_supported(&self) -> bool {
        self.max_refresh_hz >= self.min_refresh_hz.saturating_mul(2)
    }

    /// Compute the exact `vtotal`, extended front porch, and LFC frame-doubling
    /// multiplier for `target_refresh_mhz` (millihertz, e.g. `144_000` = 144 Hz,
    /// `23_976` = 23.976 Hz, `30_000` = 30 Hz).
    pub const fn compute_frame_timing(&self, target_refresh_mhz: u32) -> VrrFrameTiming {
        let min_mhz = (self.min_refresh_hz as u32) * 1_000;
        let max_mhz = (self.max_refresh_hz as u32) * 1_000;
        let fixed_v = (self.vactive as u32) + (self.vsync_width as u32) + (self.vback_porch as u32);

        let (panel_mhz, lfc_active, lfc_multiplier) = if target_refresh_mhz == 0 {
            (min_mhz, false, 1u8)
        } else if target_refresh_mhz >= max_mhz {
            (max_mhz, false, 1u8)
        } else if target_refresh_mhz >= min_mhz {
            (target_refresh_mhz, false, 1u8)
        } else if self.lfc_supported() {
            // Find smallest integer multiplier m >= 2 such that target * m >= min_mhz.
            let mut m: u32 = min_mhz.div_ceil(target_refresh_mhz);
            if m < 2 {
                m = 2;
            }
            let multiplied = target_refresh_mhz.saturating_mul(m);
            if multiplied <= max_mhz && m <= u8::MAX as u32 {
                (multiplied, true, m as u8)
            } else {
                // Clamp to max supported multiplier within panel ceiling.
                let max_m = max_mhz / target_refresh_mhz;
                if max_m >= 2 && target_refresh_mhz * max_m >= min_mhz {
                    (target_refresh_mhz * max_m, true, max_m as u8)
                } else {
                    (min_mhz, true, 2)
                }
            }
        } else {
            (min_mhz, false, 1u8)
        };

        // vtotal = round(pixel_clock_hz * 1000 / (htotal * panel_mhz))
        let num = (self.pixel_clock_hz as u128) * 1_000;
        let den = (self.htotal as u128) * (panel_mhz as u128);
        let raw_vtotal = ((num + den / 2) / den) as u32;
        let vtotal = if raw_vtotal < self.vtotal_min {
            self.vtotal_min
        } else if raw_vtotal > self.vtotal_max {
            self.vtotal_max
        } else {
            raw_vtotal
        };
        let vfront_porch = vtotal.saturating_sub(fixed_v);

        VrrFrameTiming {
            requested_refresh_mhz: target_refresh_mhz,
            panel_refresh_mhz: panel_mhz,
            vtotal,
            vfront_porch,
            lfc_active,
            lfc_multiplier,
        }
    }
}

// ---------------------------------------------------------------------------
// 3. CTA-861.3 HDR10 Static Metadata Type 1 InfoFrame (`Hdr10InfoFrame`)
// ---------------------------------------------------------------------------

/// CTA-861.3 Electro-Optical Transfer Function (`PB1[2:0]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HdrEotf {
    /// Traditional gamma - SDR luminance range.
    TraditionalGammaSdr = 0,
    /// Traditional gamma - HDR luminance range.
    TraditionalGammaHdr = 1,
    /// SMPTE ST 2084 Perceptual Quantizer (PQ — HDR10).
    SmpteSt2084Pq = 2,
    /// ITU-R BT.2100 Hybrid Log-Gamma (HLG).
    HybridLogGamma = 3,
}

impl HdrEotf {
    pub const fn from_u8(v: u8) -> Result<Self, DisplayAudioError> {
        match v {
            0 => Ok(Self::TraditionalGammaSdr),
            1 => Ok(Self::TraditionalGammaHdr),
            2 => Ok(Self::SmpteSt2084Pq),
            3 => Ok(Self::HybridLogGamma),
            _ => Err(DisplayAudioError::InvalidHdr10InfoFrame(
                "unknown CTA-861.3 EOTF code",
            )),
        }
    }
}

/// CIE 1931 chromaticity coordinate encoded in CTA-861.3 units of `0.00002`
/// (`raw = round(coord * 50_000)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cie1931Primary {
    pub x: u16,
    pub y: u16,
}

/// ITU-R BT.2020 color primaries and D65 white point in CTA-861.3 `0.00002` units.
pub mod bt2020_primaries {
    use super::Cie1931Primary;

    /// BT.2020 Green `(0.170, 0.797)` -> `(8500, 39850)`.
    pub const GREEN: Cie1931Primary = Cie1931Primary { x: 8_500, y: 39_850 };
    /// BT.2020 Blue `(0.131, 0.046)` -> `(6550, 2300)`.
    pub const BLUE: Cie1931Primary = Cie1931Primary { x: 6_550, y: 2_300 };
    /// BT.2020 Red `(0.708, 0.292)` -> `(35400, 14600)`.
    pub const RED: Cie1931Primary = Cie1931Primary { x: 35_400, y: 14_600 };
    /// CIE D65 White Point `(0.3127, 0.3290)` -> `(15635, 16450)`.
    pub const WHITE_D65: Cie1931Primary = Cie1931Primary { x: 15_635, y: 16_450 };
}

/// CTA-861.3 HDR10 Static Metadata Type 1 Dynamic Range and Mastering InfoFrame.
///
/// Encodes to a bit-exact 30-byte packet:
/// - `HB0 = 0x87`, `HB1 = 0x01`, `HB2 = 0x1A` (26)
/// - `PB0` = additive checksum (`sum(bytes[0..30]) % 256 == 0`)
/// - `PB1` = EOTF (`2` = SMPTE ST 2084 PQ)
/// - `PB2` = Static Metadata Descriptor ID (`0` = Type 1)
/// - `PB3..PB14` = Display primaries `[0..3]` (G, B, R) in `0.00002` units (LE u16)
/// - `PB15..PB18` = White point `(x, y)` in `0.00002` units (LE u16)
/// - `PB19..PB20` = Max display mastering luminance in `1 cd/m²` (nits)
/// - `PB21..PB22` = Min display mastering luminance in `0.0001 cd/m²` (e.g. `5` = `0.0005` nits)
/// - `PB23..PB24` = MaxCLL in `1 cd/m²` (nits)
/// - `PB25..PB26` = MaxFALL in `1 cd/m²` (nits)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hdr10InfoFrame {
    pub eotf: HdrEotf,
    /// Display primaries `[0, 1, 2]` (Green, Blue, Red per CTA-861.3 / SMPTE ST 2086).
    pub primaries: [Cie1931Primary; 3],
    /// Mastering display white point (typically D65).
    pub white_point: Cie1931Primary,
    /// Maximum mastering display luminance in 1 cd/m² (nits), e.g., `1000`.
    pub max_mastering_luminance_nits: u16,
    /// Minimum mastering display luminance in `0.0001 cd/m²` units (e.g. `5` = `0.0005` nits).
    pub min_mastering_luminance_0p0001_nits: u16,
    /// Maximum Content Light Level (`MaxCLL`) in 1 cd/m² (nits).
    pub max_cll_nits: u16,
    /// Maximum Frame-Average Light Level (`MaxFALL`) in 1 cd/m² (nits).
    pub max_fall_nits: u16,
}

impl Hdr10InfoFrame {
    /// Construct a standard HDR10 (BT.2020 + D65 + SMPTE ST 2084 PQ) InfoFrame.
    pub const fn bt2020_pq(
        max_mastering_luminance_nits: u16,
        min_mastering_luminance_0p0001_nits: u16,
        max_cll_nits: u16,
        max_fall_nits: u16,
    ) -> Self {
        Self {
            eotf: HdrEotf::SmpteSt2084Pq,
            primaries: [
                bt2020_primaries::GREEN,
                bt2020_primaries::BLUE,
                bt2020_primaries::RED,
            ],
            white_point: bt2020_primaries::WHITE_D65,
            max_mastering_luminance_nits,
            min_mastering_luminance_0p0001_nits,
            max_cll_nits,
            max_fall_nits,
        }
    }

    /// Encode to the exact 30-byte CTA-861.3 InfoFrame wire packet (with PB0 checksum).
    pub fn encode(&self) -> [u8; HDR10_INFOFRAME_SIZE] {
        let mut pkt = [0u8; HDR10_INFOFRAME_SIZE];
        pkt[0] = HDR10_INFOFRAME_TYPE;
        pkt[1] = HDR10_INFOFRAME_VERSION;
        pkt[2] = HDR10_INFOFRAME_PAYLOAD_LEN;
        // pkt[3] = PB0 checksum (computed last)
        pkt[4] = self.eotf as u8;
        pkt[5] = 0x00; // Static Metadata Descriptor ID = 0 (Type 1)

        let put_u16 = |buf: &mut [u8], off: usize, v: u16| {
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
        };
        put_u16(&mut pkt, 6, self.primaries[0].x);
        put_u16(&mut pkt, 8, self.primaries[0].y);
        put_u16(&mut pkt, 10, self.primaries[1].x);
        put_u16(&mut pkt, 12, self.primaries[1].y);
        put_u16(&mut pkt, 14, self.primaries[2].x);
        put_u16(&mut pkt, 16, self.primaries[2].y);
        put_u16(&mut pkt, 18, self.white_point.x);
        put_u16(&mut pkt, 20, self.white_point.y);
        put_u16(&mut pkt, 22, self.max_mastering_luminance_nits);
        put_u16(&mut pkt, 24, self.min_mastering_luminance_0p0001_nits);
        put_u16(&mut pkt, 26, self.max_cll_nits);
        put_u16(&mut pkt, 28, self.max_fall_nits);

        pkt[3] = additive_checksum(&pkt);
        pkt
    }

    /// Verify that a 30-byte CTA-861.3 HDR10 InfoFrame has a valid header and
    /// zero modulo-256 additive checksum.
    pub fn verify_checksum(pkt: &[u8; HDR10_INFOFRAME_SIZE]) -> bool {
        pkt[0] == HDR10_INFOFRAME_TYPE
            && pkt[1] == HDR10_INFOFRAME_VERSION
            && pkt[2] == HDR10_INFOFRAME_PAYLOAD_LEN
            && pkt.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)) == 0
    }

    /// Decode and verify a 30-byte CTA-861.3 HDR10 InfoFrame packet.
    pub fn decode(pkt: &[u8; HDR10_INFOFRAME_SIZE]) -> Result<Self, DisplayAudioError> {
        if pkt[0] != HDR10_INFOFRAME_TYPE
            || pkt[1] != HDR10_INFOFRAME_VERSION
            || pkt[2] != HDR10_INFOFRAME_PAYLOAD_LEN
        {
            return Err(DisplayAudioError::InvalidHdr10InfoFrame(
                "invalid CTA-861.3 DRM InfoFrame header",
            ));
        }
        if pkt.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)) != 0 {
            return Err(DisplayAudioError::InvalidHdr10InfoFrame(
                "CTA-861.3 DRM InfoFrame checksum mismatch",
            ));
        }
        if pkt[5] != 0x00 {
            return Err(DisplayAudioError::InvalidHdr10InfoFrame(
                "unsupported static metadata descriptor ID (expected Type 1 = 0)",
            ));
        }
        let get_u16 = |off: usize| u16::from_le_bytes([pkt[off], pkt[off + 1]]);
        Ok(Self {
            eotf: HdrEotf::from_u8(pkt[4] & 0x07)?,
            primaries: [
                Cie1931Primary {
                    x: get_u16(6),
                    y: get_u16(8),
                },
                Cie1931Primary {
                    x: get_u16(10),
                    y: get_u16(12),
                },
                Cie1931Primary {
                    x: get_u16(14),
                    y: get_u16(16),
                },
            ],
            white_point: Cie1931Primary {
                x: get_u16(18),
                y: get_u16(20),
            },
            max_mastering_luminance_nits: get_u16(22),
            min_mastering_luminance_0p0001_nits: get_u16(24),
            max_cll_nits: get_u16(26),
            max_fall_nits: get_u16(28),
        })
    }
}
