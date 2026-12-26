// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! A2DP MPEG-2,4 AAC-LC capability negotiation, RFC 3016 LATM-in-RTP framing/parsing,
//! ADTS framing, and caller-supplied AAC frame encoder interface (`#![no_std]`).
//!
//! Specification sources:
//! - Bluetooth A2DP 1.3 §4.5.2: MPEG-2,4 AAC Codec Specific Information Elements
//!   (6-octet CIE: object type, 12-bit sample rate, channel count, VBR flag, 23-bit bitrate).
//! - RFC 3016 §4.1 & ISO/IEC 14496-3 §1.7.3.1: `AudioMuxElement` / `StreamMuxConfig`
//!   (`muxConfigPresent = 0`) carrying `AudioSpecificConfig` (object type 2 = AAC-LC,
//!   sampling frequency index, channel config, `GASpecificConfig`) and `PayloadMux`.
//! - ISO/IEC 14496-3 §1.A.2.2: 7-byte ADTS header (for host verification with external
//!   decoders such as `ffmpeg` without touching the wire format).
//!
//! Honesty note (#1555 rule 4): this module intentionally does NOT ship a fake or silent
//! placeholder AAC-LC psychoacoustic encoder. `Host` only advertises and negotiates the
//! AAC SEP when a real `AacFrameEncoder` implementation is attached; otherwise it honestly
//! negotiates mandatory SBC.

use alloc::vec::Vec;

/// A2DP 1.3 §4.5.1 media codec id for MPEG-2,4 AAC.
pub const CODEC_AAC: u8 = 0x02;
/// Media type byte (high nibble) for audio.
pub const MEDIA_AUDIO: u8 = 0x00;
/// Samples (stereo pairs) per AAC-LC long frame.
pub const SAMPLES_PER_FRAME: usize = 1024;
/// Default A2DP AAC-LC peak bitrate advertised in bits/s.
pub const DEFAULT_BITRATE: u32 = 256_000;
/// Default Bell mix sample rate.
pub const RATE_48K: u32 = 48_000;
/// Standard AAC-LC RTP payload type (dynamic, matching A2DP/RFC 3016 convention).
pub const RTP_PAYLOAD_TYPE: u8 = 96;
/// RFC 3016 LATM resend period (frames) so a joining sink acquires `StreamMuxConfig`.
pub const MUX_CONFIG_RESEND_FRAMES: u32 = 16;

/// Object type bits in A2DP AAC octet 0.
pub mod object_type {
    pub const MPEG2_AAC_LC: u8 = 0x80;
    pub const MPEG4_AAC_LC: u8 = 0x40;
    pub const MPEG4_AAC_LTP: u8 = 0x20;
    pub const MPEG4_AAC_SCALABLE: u8 = 0x10;
}

/// Channel bits in A2DP AAC octet 2 (bits 3..=2).
pub mod channels {
    pub const MONO: u8 = 0x08;
    pub const STEREO: u8 = 0x04;
}

/// Validated single-choice AAC-LC stream configuration negotiated over AVDTP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// True for MPEG-4 AAC-LC (`0x40`), false for MPEG-2 AAC-LC (`0x80`).
    pub mpeg4: bool,
    /// Sampling rate in Hz (currently 48 000 or 44 100 Hz supported for framing).
    pub rate: u32,
    /// Channel count (`1` or `2`).
    pub channels: u8,
    /// Variable bit rate flag (A2DP octet 3 bit 7).
    pub vbr: bool,
    /// Maximum bitrate in bits per second (23-bit field).
    pub bitrate: u32,
}

impl Config {
    /// Default high-quality 48 kHz stereo MPEG-2 AAC-LC VBR 256 kbit/s configuration.
    pub const HIGH_QUALITY_48K: Config = Config {
        mpeg4: false,
        rate: RATE_48K,
        channels: 2,
        vbr: true,
        bitrate: DEFAULT_BITRATE,
    };

    /// ISO/IEC 14496-3 `samplingFrequencyIndex` for this rate.
    pub const fn freq_index(self) -> Option<u8> {
        match self.rate {
            96_000 => Some(0),
            88_200 => Some(1),
            64_000 => Some(2),
            48_000 => Some(3),
            44_100 => Some(4),
            32_000 => Some(5),
            24_000 => Some(6),
            22_050 => Some(7),
            16_000 => Some(8),
            12_000 => Some(9),
            11_025 => Some(10),
            8_000 => Some(11),
            _ => None,
        }
    }

    pub const fn valid(self) -> bool {
        (self.rate == 48_000 || self.rate == 44_100)
            && (self.channels == 1 || self.channels == 2)
            && self.bitrate > 0
            && self.bitrate <= 0x007F_FFFF
    }

    pub const fn samples(self) -> usize {
        SAMPLES_PER_FRAME
    }
}

/// A2DP 1.3 §4.5.2 6-octet MPEG-2,4 AAC Codec Specific Information Element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AacInfo(pub [u8; 6]);

/// Our advertised AAC-LC capabilities: MPEG-2 & MPEG-4 AAC-LC, 48 kHz, stereo, VBR 256 kbps.
pub const OUR_AAC: AacInfo = AacInfo([
    object_type::MPEG2_AAC_LC | object_type::MPEG4_AAC_LC,
    0x00,
    0x80 | channels::STEREO,
    0x80 | ((DEFAULT_BITRATE >> 16) as u8 & 0x7F),
    (DEFAULT_BITRATE >> 8) as u8,
    DEFAULT_BITRATE as u8,
]);

impl AacInfo {
    /// Parse an AAC info element from AVDTP media codec capability bytes.
    pub fn from_codec(data: &[u8]) -> Option<AacInfo> {
        if data.len() < 8 || data[0] >> 4 != MEDIA_AUDIO || data[1] != CODEC_AAC {
            return None;
        }
        Some(AacInfo(data[2..8].try_into().ok()?))
    }

    /// Encode as an 8-byte AVDTP media codec capability payload.
    pub fn codec(&self) -> [u8; 8] {
        let i = self.0;
        [MEDIA_AUDIO << 4, CODEC_AAC, i[0], i[1], i[2], i[3], i[4], i[5]]
    }

    /// Encode a single-choice `Config` into an `AacInfo`.
    pub fn from_config(c: &Config) -> AacInfo {
        let obj = if c.mpeg4 {
            object_type::MPEG4_AAC_LC
        } else {
            object_type::MPEG2_AAC_LC
        };
        let (f1, f2_hi) = match c.rate {
            44_100 => (0x01u8, 0x00u8),
            _ => (0x00u8, 0x80u8),
        };
        let ch = if c.channels == 1 {
            channels::MONO
        } else {
            channels::STEREO
        };
        let br = c.bitrate.min(0x007F_FFFF);
        let vbr_bit = if c.vbr { 0x80 } else { 0 };
        AacInfo([
            obj,
            f1,
            f2_hi | ch,
            vbr_bit | ((br >> 16) as u8 & 0x7F),
            (br >> 8) as u8,
            br as u8,
        ])
    }

    /// Choose the best 48 kHz AAC-LC stereo configuration within peer capabilities.
    /// Prefers MPEG-2 AAC-LC (mandatory per A2DP 1.3 §4.5.2) when both are offered,
    /// matching our Bell 48 kHz mix rate without resampling.
    pub fn choose(&self) -> Option<(Config, AacInfo)> {
        let [obj, _f1, f2, b3, b4, b5] = self.0;
        // Require 48 kHz (octet 2 bit 7 = 0x80) and stereo (octet 2 bit 2 = 0x04).
        if f2 & 0x80 == 0 || f2 & channels::STEREO == 0 {
            return None;
        }
        let mpeg4 = if obj & object_type::MPEG2_AAC_LC != 0 {
            false
        } else if obj & object_type::MPEG4_AAC_LC != 0 {
            true
        } else {
            return None;
        };
        let peer_br = u32::from_be_bytes([0, b3 & 0x7F, b4, b5]);
        // Peer bitrate 0 means "unspecified / maximum allowed" in A2DP practice.
        let bitrate = if peer_br == 0 {
            DEFAULT_BITRATE
        } else {
            peer_br.min(DEFAULT_BITRATE)
        };
        let cfg = Config {
            mpeg4,
            rate: RATE_48K,
            channels: 2,
            vbr: b3 & 0x80 != 0,
            bitrate,
        };
        cfg.valid().then(|| (cfg, AacInfo::from_config(&cfg)))
    }

    /// Validate a single-choice `SET_CONFIGURATION` AAC element.
    pub fn config(&self) -> Option<Config> {
        let [obj, f1, f2, b3, b4, b5] = self.0;
        let one = |v: u8| v != 0 && v & (v - 1) == 0;
        if !one(obj) || (obj & (object_type::MPEG2_AAC_LC | object_type::MPEG4_AAC_LC)) == 0 {
            return None;
        }
        let freq_bits = ((f1 as u16) << 4) | ((f2 >> 4) as u16);
        if freq_bits == 0 || freq_bits & (freq_bits - 1) != 0 {
            return None;
        }
        let rate = match freq_bits {
            0x0008 => 48_000,
            0x0010 => 44_100,
            _ => return None,
        };
        let ch_bits = f2 & 0x0C;
        if !one(ch_bits) {
            return None;
        }
        let channels = if ch_bits == channels::MONO { 1 } else { 2 };
        let bitrate = u32::from_be_bytes([0, b3 & 0x7F, b4, b5]);
        let cfg = Config {
            mpeg4: obj == object_type::MPEG4_AAC_LC,
            rate,
            channels,
            vbr: b3 & 0x80 != 0,
            bitrate: if bitrate == 0 { DEFAULT_BITRATE } else { bitrate },
        };
        cfg.valid().then_some(cfg)
    }
}

/// Caller-supplied real AAC-LC `raw_data_block` encoder (returns one encoded 1024-sample
/// AAC-LC access unit without ADTS header). No fake/silent fallback is provided here.
pub trait AacFrameEncoder {
    /// Configure encoder for the negotiated stream parameters. Returns `false` if unsupported.
    fn configure(&mut self, config: Config) -> bool;
    /// Encode exactly `SAMPLES_PER_FRAME` (1024) stereo PCM frames into a raw AAC-LC access unit.
    fn encode(&mut self, pcm: &[[i16; 2]], out: &mut Vec<u8>) -> bool;
    /// Reset encoder filterbank history on stream suspend/resume or HFP handoff.
    fn reset(&mut self);
}

/// Bit-level writer (MSB first) for LATM and ADTS headers.
struct BitPut {
    out: Vec<u8>,
    acc: u32,
    bits: u8,
}

impl BitPut {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }
    fn put(&mut self, val: u32, n: u8) {
        for i in (0..n).rev() {
            self.acc = (self.acc << 1) | ((val >> i) & 1);
            self.bits += 1;
            if self.bits == 8 {
                self.out.push(self.acc as u8);
                self.acc = 0;
                self.bits = 0;
            }
        }
    }
    fn put_bytes(&mut self, bytes: &[u8]) {
        if self.bits == 0 {
            self.out.extend_from_slice(bytes);
        } else {
            for &b in bytes {
                self.put(b as u32, 8);
            }
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.bits != 0 {
            self.out.push((self.acc << (8 - self.bits)) as u8);
        }
        self.out
    }
}

/// Bit-level reader (MSB first) for LATM `AudioMuxElement` parsing.
struct BitGet<'a> {
    src: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitGet<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, bit_pos: 0 }
    }
    fn get(&mut self, n: u8) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = *self.src.get(self.bit_pos / 8)?;
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            v = (v << 1) | bit as u32;
            self.bit_pos += 1;
        }
        Some(v)
    }
    fn get_bytes(&mut self, n: usize) -> Option<Vec<u8>> {
        let need_bits = n.checked_mul(8)?;
        let avail_bits = (self.src.len().checked_mul(8)?).checked_sub(self.bit_pos)?;
        if avail_bits < need_bits {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        if self.bit_pos % 8 == 0 {
            let start = self.bit_pos / 8;
            let end = start.checked_add(n)?;
            out.extend_from_slice(self.src.get(start..end)?);
            self.bit_pos += need_bits;
        } else {
            for _ in 0..n {
                out.push(self.get(8)? as u8);
            }
        }
        Some(out)
    }
}

/// Encode an AAC-LC `raw_data_block` inside an RFC 3016 §4.1 LATM `AudioMuxElement`
/// (`muxConfigPresent = 0`). When `include_config` is true, embeds `StreamMuxConfig`
/// containing `AudioSpecificConfig` (AOT=2 AAC-LC, `freq_index`, `channels`, 1024-sample frame).
pub fn pack_latm(config: Config, raw_access_unit: &[u8], include_config: bool) -> Option<Vec<u8>> {
    if !config.valid() || raw_access_unit.is_empty() {
        return None;
    }
    let freq_idx = config.freq_index()?;
    let mut bw = BitPut::new(raw_access_unit.len() + 16);
    if include_config {
        bw.put(0, 1); // useSameStreamMux = 0
        // StreamMuxConfig (audioMuxVersion = 0)
        bw.put(0, 1); // audioMuxVersion
        bw.put(1, 1); // allStreamsSameTimeFraming
        bw.put(0, 6); // numSubFrames = 0 (1 subframe)
        bw.put(0, 4); // numProgram = 0 (1 program)
        bw.put(0, 3); // numLayer = 0 (1 layer)
        // AudioSpecificConfig: AAC-LC (2), freq_idx, channels, GASpecificConfig(0,0,0)
        bw.put(2, 5);
        bw.put(freq_idx as u32, 4);
        bw.put(config.channels as u32, 4);
        bw.put(0, 1); // frameLengthFlag = 0 (1024)
        bw.put(0, 1); // dependsOnCoreCoder = 0
        bw.put(0, 1); // extensionFlag = 0
        bw.put(0, 3); // frameLengthType = 0 (variable)
        bw.put(0xFF, 8); // latmBufferFullness = unknown / VBR
        bw.put(0, 1); // otherDataPresent = 0
        bw.put(0, 1); // crcCheckPresent = 0
    } else {
        bw.put(1, 1); // useSameStreamMux = 1
    }
    // PayloadLengthInfo()
    let mut rem = raw_access_unit.len();
    while rem >= 255 {
        bw.put(255, 8);
        rem -= 255;
    }
    bw.put(rem as u32, 8);
    // PayloadMux()
    bw.put_bytes(raw_access_unit);
    Some(bw.finish())
}

/// Parsed RFC 3016 LATM `AudioMuxElement`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedLatm {
    /// Embedded `(rate_hz, channels)` if `StreamMuxConfig` was present in this element.
    pub stream_config: Option<(u32, u8)>,
    /// Extracted raw AAC-LC `raw_data_block`.
    pub raw_access_unit: Vec<u8>,
}

/// Parse an RFC 3016 §4.1 LATM `AudioMuxElement` (`muxConfigPresent = 0`).
pub fn parse_latm(latm: &[u8]) -> Option<ParsedLatm> {
    let mut br = BitGet::new(latm);
    let use_same = br.get(1)?;
    let stream_config = if use_same == 0 {
        let version = br.get(1)?;
        if version != 0 {
            return None;
        }
        let all_same = br.get(1)?;
        let num_sub = br.get(6)?;
        let num_prog = br.get(4)?;
        let num_layer = br.get(3)?;
        if all_same != 1 || num_sub != 0 || num_prog != 0 || num_layer != 0 {
            return None;
        }
        let aot = br.get(5)?;
        let freq_idx = br.get(4)?;
        let ch = br.get(4)? as u8;
        if aot != 2 || (ch != 1 && ch != 2) {
            return None;
        }
        let rate = match freq_idx {
            3 => 48_000,
            4 => 44_100,
            _ => return None,
        };
        let frame_len_flag = br.get(1)?;
        let depends = br.get(1)?;
        let ext = br.get(1)?;
        if frame_len_flag != 0 || depends != 0 || ext != 0 {
            return None;
        }
        let frame_len_type = br.get(3)?;
        if frame_len_type != 0 {
            return None;
        }
        let _fullness = br.get(8)?;
        let other_present = br.get(1)?;
        if other_present != 0 {
            return None;
        }
        let crc_present = br.get(1)?;
        if crc_present != 0 {
            return None;
        }
        Some((rate, ch))
    } else {
        None
    };
    let mut payload_len = 0usize;
    loop {
        let tmp = br.get(8)? as usize;
        payload_len = payload_len.checked_add(tmp)?;
        if payload_len > 8192 {
            return None;
        }
        if tmp < 255 {
            break;
        }
    }
    if payload_len == 0 {
        return None;
    }
    let raw_access_unit = br.get_bytes(payload_len)?;
    Some(ParsedLatm {
        stream_config,
        raw_access_unit,
    })
}

/// Build a 7-byte ISO/IEC 14496-3 §1.A.2.2 ADTS header (no CRC) around a raw AAC-LC frame.
pub fn adts_header(config: Config, raw_len: usize) -> Option<[u8; 7]> {
    let freq_idx = config.freq_index()?;
    let frame_len = raw_len.checked_add(7)?;
    if frame_len > 0x1FFF || !config.valid() {
        return None;
    }
    let id = if config.mpeg4 { 0u8 } else { 1u8 }; // 0 = MPEG-4, 1 = MPEG-2
    let profile = 1u8; // AAC-LC = objectType(2) - 1
    let ch = config.channels;
    Some([
        0xFF,
        0xF0 | (id << 3) | 0x01, // protection_absent = 1
        (profile << 6) | (freq_idx << 2) | (ch >> 2),
        ((ch & 3) << 6) | ((frame_len >> 11) as u8 & 0x03),
        (frame_len >> 3) as u8,
        (((frame_len & 0x07) as u8) << 5) | 0x1F, // buffer fullness 0x7FF (VBR)
        0xFC, // 1 raw data block per frame (num_raw_data_blocks = 0)
    ])
}

/// Strip a 7-byte (or 9-byte CRC) ADTS header and return the raw AAC-LC access unit slice
/// plus total consumed frame bytes.
pub fn strip_adts_frame(adts: &[u8]) -> Option<(&[u8], usize)> {
    if adts.len() < 7 || adts[0] != 0xFF || (adts[1] & 0xF0) != 0xF0 {
        return None;
    }
    let header_len = if adts[1] & 1 != 0 { 7 } else { 9 };
    let frame_len = (((adts[3] & 0x03) as usize) << 11)
        | ((adts[4] as usize) << 3)
        | ((adts[5] >> 5) as usize);
    if frame_len <= header_len || adts.len() < frame_len {
        return None;
    }
    Some((&adts[header_len..frame_len], frame_len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aac_info_negotiation_and_validation() {
        let (cfg, chosen) = OUR_AAC.choose().expect("valid 48k stereo AAC-LC");
        assert!(!cfg.mpeg4, "prefers MPEG-2 AAC-LC when both offered");
        assert_eq!((cfg.rate, cfg.channels, cfg.vbr, cfg.bitrate), (48_000, 2, true, DEFAULT_BITRATE));
        assert_eq!(AacInfo::from_codec(&chosen.codec()), Some(chosen));
        assert_eq!(chosen.config(), Some(cfg));

        // MPEG-4-only peer with lower bitrate cap (128 kbps CBR).
        let peer_m4 = AacInfo([object_type::MPEG4_AAC_LC, 0x00, 0x80 | channels::STEREO, 0x01, 0xF4, 0x00]);
        let (c4, info4) = peer_m4.choose().unwrap();
        assert!(c4.mpeg4 && !c4.vbr && c4.bitrate == 128_000);
        assert_eq!(info4.config(), Some(c4));

        // Reject peer without 48 kHz or stereo.
        let only_44k = AacInfo([object_type::MPEG2_AAC_LC, 0x01, channels::STEREO, 0, 0, 0]);
        assert!(only_44k.choose().is_none());
        let only_mono = AacInfo([object_type::MPEG2_AAC_LC, 0x00, 0x80 | channels::MONO, 0, 0, 0]);
        assert!(only_mono.choose().is_none());
    }

    #[test]
    fn latm_and_adts_framing_round_trip() {
        let cfg = Config::HIGH_QUALITY_48K;
        let payload = alloc::vec![0xABu8; 300]; // spans >255 PayloadLengthInfo escape!
        let latm_cfg = pack_latm(cfg, &payload, true).unwrap();
        let parsed = parse_latm(&latm_cfg).unwrap();
        assert_eq!(parsed.stream_config, Some((48_000, 2)));
        assert_eq!(parsed.raw_access_unit, payload);

        let latm_same = pack_latm(cfg, &payload[..42], false).unwrap();
        let parsed2 = parse_latm(&latm_same).unwrap();
        assert_eq!(parsed2.stream_config, None);
        assert_eq!(parsed2.raw_access_unit, &payload[..42]);

        let hdr = adts_header(cfg, payload.len()).unwrap();
        let mut adts = hdr.to_vec();
        adts.extend_from_slice(&payload);
        let (raw, total) = strip_adts_frame(&adts).unwrap();
        assert_eq!(total, adts.len());
        assert_eq!(raw, payload.as_slice());

        // Truncated/hostile LATM never panics and rejects oversized lengths & non-zero flags.
        assert!(parse_latm(&[]).is_none());
        assert!(parse_latm(&[0x00]).is_none());
        // useSameStreamMux=1, length=0xFF (escape) + 0x00 -> claims 255 bytes but truncated.
        assert!(parse_latm(&[0xFF, 0x80, 0x00]).is_none());
        // Payload length exceeding 8192 on the final escape byte is rejected before allocation.
        let mut huge = alloc::vec![0xFFu8; 34];
        huge[0] = 0xFF;
        huge[33] = 0x01;
        assert!(parse_latm(&huge).is_none());
        // Non-zero GASpecificConfig frameLengthFlag rejected (bit 29 = byte 3 mask 0x04).
        let mut bad_ga = latm_cfg.clone();
        bad_ga[3] |= 0x04;
        assert!(parse_latm(&bad_ga).is_none());
    }
}
