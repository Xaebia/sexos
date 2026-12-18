// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! A2DP media packets and codec capability negotiation:
//! - SBC frames in RTP (A2DP 4.3.4, RFC 3550)
//! - MPEG-2,4 AAC capability/configuration negotiation and RFC 3016 LATM-over-RTP
//!   framing (A2DP 4.5.2) alongside SBC.

use crate::avdtp::{SbcInfo, MEDIA_AUDIO};
use crate::sbc::{self, Encoder};
use alloc::vec::Vec;

pub const RTP_HEADER: usize = 12;
pub const PAYLOAD_TYPE: u8 = 96;
pub const PAYLOAD_TYPE_AAC: u8 = 97;
pub const SSRC: u32 = 1;
/// The SBC media payload header holds a 4-bit frame count.
pub const MAX_FRAMES: usize = 15;
/// A2DP Codec Type for MPEG-2,4 AAC (A2DP 4.5.1).
pub const CODEC_AAC: u8 = 0x02;
/// Samples per AAC-LC frame.
pub const AAC_SAMPLES_PER_FRAME: u32 = 1024;
/// Default maximum AAC bitrate negotiated when peer advertises VBR/unlimited (bps).
pub const DEFAULT_AAC_MAX_BITRATE: u32 = 320_000;

/// Encodes PCM into SBC media packets for one stream.
pub struct Packetizer { enc: Encoder, seq: u16, timestamp: u32, per_packet: usize }

impl Packetizer {
    /// None when the coding is invalid or one frame does not fit `mtu`.
    pub fn new(config: sbc::Config, mtu: usize) -> Option<Packetizer> {
        let per_packet = (mtu.checked_sub(RTP_HEADER + 1)? / config.frame_bytes()).min(MAX_FRAMES);
        if per_packet == 0 { return None; }
        Some(Packetizer { enc: Encoder::new(config)?, seq: 0, timestamp: 0, per_packet })
    }
    pub fn config(&self) -> sbc::Config { self.enc.config }
    /// SBC frames per packet.
    pub fn frames_per_packet(&self) -> usize { self.per_packet }
    /// PCM frames (stereo pairs) one SBC frame takes.
    pub fn samples_per_frame(&self) -> usize { self.enc.config.samples() }
    /// Next RTP sequence number to be sent.
    pub fn sequence(&self) -> u16 { self.seq }
    /// Next RTP timestamp (in samples) to be sent.
    pub fn timestamp(&self) -> u32 { self.timestamp }
    /// Reset the SBC analysis filter history while keeping RTP sequence/timestamp continuity.
    pub fn reset_encoder(&mut self) { self.enc.reset(); }

    /// One media packet from the front of `pcm`: as many whole SBC frames as it holds,
    /// up to a packet's worth. Returns (packet, pairs used); None when `pcm` is shorter
    /// than one frame.
    pub fn packet(&mut self, pcm: &[[i16; 2]]) -> Option<(Vec<u8>, usize)> {
        let n = self.samples_per_frame();
        let frames = (pcm.len() / n).min(self.per_packet);
        if frames == 0 { return None; }
        let mut p = Vec::with_capacity(RTP_HEADER + 1 + frames * self.enc.config.frame_bytes());
        p.extend_from_slice(&[0x80, PAYLOAD_TYPE]);
        p.extend_from_slice(&self.seq.to_be_bytes());
        p.extend_from_slice(&self.timestamp.to_be_bytes());
        p.extend_from_slice(&SSRC.to_be_bytes());
        p.push(frames as u8);
        for f in 0..frames { self.enc.encode(&pcm[f * n..(f + 1) * n], &mut p); }
        self.seq = self.seq.wrapping_add(1);
        self.timestamp = self.timestamp.wrapping_add((frames * n) as u32);
        Some((p, frames * n))
    }
}

/// A received SBC media packet: (sequence, timestamp, frame count, SBC data), checked for a
/// version 2 header without padding or extension tricks we do not expect.
pub fn parse(p: &[u8]) -> Option<(u16, u32, u8, &[u8])> {
    if p.len() < RTP_HEADER + 1 || p[0] >> 6 != 2 { return None; }
    let csrc = (p[0] & 0x0F) as usize * 4;
    let ext = p[0] & 0x10 != 0;
    let mut at = RTP_HEADER + csrc;
    if ext {
        let len = u16::from_be_bytes([*p.get(at + 2)?, *p.get(at + 3)?]) as usize;
        at += 4 + 4 * len;
    }
    let mut end = p.len();
    if p[0] & 0x20 != 0 { end = end.checked_sub(*p.last()? as usize)?; }
    let head = *p.get(at)?;
    if at + 1 > end { return None; }
    Some((u16::from_be_bytes([p[2], p[3]]), u32::from_be_bytes([p[4], p[5], p[6], p[7]]), head & 0x0F, &p[at + 1..end]))
}

// ── MPEG-2,4 AAC Capability & RFC 3016 LATM-over-RTP Framing ─────────────────

/// AAC Object Type supported in A2DP 4.5.2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AacObjectType {
    Mpeg2AacLc,
    Mpeg4AacLc,
    Mpeg4AacLtp,
    Mpeg4AacScalable,
}

impl AacObjectType {
    pub const fn bit(self) -> u8 {
        match self {
            Self::Mpeg2AacLc => 0x80,
            Self::Mpeg4AacLc => 0x40,
            Self::Mpeg4AacLtp => 0x20,
            Self::Mpeg4AacScalable => 0x10,
        }
    }

    pub const fn from_bit(b: u8) -> Option<Self> {
        match b {
            0x80 => Some(Self::Mpeg2AacLc),
            0x40 => Some(Self::Mpeg4AacLc),
            0x20 => Some(Self::Mpeg4AacLtp),
            0x10 => Some(Self::Mpeg4AacScalable),
            _ => None,
        }
    }
}

/// AAC channel mode (A2DP 4.5.2 byte 2 bits 3:2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AacChannels {
    Mono = 1,
    Stereo = 2,
}

/// Negotiated single-choice AAC stream configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AacConfig {
    pub object_type: AacObjectType,
    pub sample_rate: u32,
    pub channels: AacChannels,
    pub vbr: bool,
    pub bitrate: u32,
}

impl AacConfig {
    /// 2-byte AudioSpecificConfig (MPEG-4 Audio Object Type 2 = AAC-LC, frequency index, channel config).
    pub const fn audio_specific_config(&self) -> [u8; 2] {
        let aot: u8 = 2; // AAC-LC
        let freq_idx: u8 = match self.sample_rate {
            48_000 => 3,
            44_100 => 4,
            32_000 => 5,
            24_000 => 6,
            22_050 => 7,
            16_000 => 8,
            _ => 3,
        };
        let ch: u8 = match self.channels {
            AacChannels::Mono => 1,
            AacChannels::Stereo => 2,
        };
        [
            (aot << 3) | (freq_idx >> 1),
            ((freq_idx & 1) << 7) | (ch << 3),
        ]
    }
}

/// MPEG-2,4 AAC Media Codec Information Element (6 bytes, A2DP 4.5.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AacInfo(pub [u8; 6]);

/// Local SexOS AAC source capabilities: MPEG-4/2 AAC-LC, 48 kHz & 44.1 kHz, Mono & Stereo, VBR 320 kbps.
pub const OUR_AAC: AacInfo = AacInfo([
    0xC0, // MPEG-2 AAC LC | MPEG-4 AAC LC
    0x01, // 44.1 kHz bit (bit 0 of byte 1)
    0x80 | 0x0C, // 48 kHz (bit 7 of byte 2) | 1ch (0x08) | 2ch (0x04)
    0x80 | ((DEFAULT_AAC_MAX_BITRATE >> 16) as u8 & 0x7F),
    (DEFAULT_AAC_MAX_BITRATE >> 8) as u8,
    DEFAULT_AAC_MAX_BITRATE as u8,
]);

impl AacInfo {
    /// Parse an A2DP media codec capability slice (`[media_type, codec_type, 6 AAC bytes]`).
    pub fn from_codec(data: &[u8]) -> Option<Self> {
        if data.len() < 8 || (data[0] >> 4) != MEDIA_AUDIO || data[1] != CODEC_AAC {
            return None;
        }
        Some(Self(data[2..8].try_into().ok()?))
    }

    /// Encode as an 8-byte A2DP media codec capability value.
    pub fn codec(&self) -> [u8; 8] {
        let b = self.0;
        [MEDIA_AUDIO << 4, CODEC_AAC, b[0], b[1], b[2], b[3], b[4], b[5]]
    }

    /// Bitrate encoded in bytes 3..=5 (23-bit integer, 0 = unknown/unspecified).
    pub fn max_bitrate(&self) -> u32 {
        (((self.0[3] & 0x7F) as u32) << 16) | ((self.0[4] as u32) << 8) | (self.0[5] as u32)
    }

    pub fn vbr_supported(&self) -> bool {
        (self.0[3] & 0x80) != 0
    }

    /// Pick the best AAC configuration compatible with SexOS (prefers MPEG-4 AAC-LC, 48 kHz, Stereo).
    pub fn choose(&self) -> Option<(AacConfig, AacInfo)> {
        let obj = if (self.0[0] & 0x40) != 0 {
            AacObjectType::Mpeg4AacLc
        } else if (self.0[0] & 0x80) != 0 {
            AacObjectType::Mpeg2AacLc
        } else {
            return None;
        };

        // Sample rates we support: 48 kHz (byte2 & 0x80) preferred over 44.1 kHz (byte1 & 0x01).
        let (rate, b1, b2_rate) = if (self.0[2] & 0x80) != 0 {
            (48_000u32, 0x00u8, 0x80u8)
        } else if (self.0[1] & 0x01) != 0 {
            (44_100u32, 0x01u8, 0x00u8)
        } else {
            return None;
        };

        let (channels, b2_ch) = if (self.0[2] & 0x04) != 0 {
            (AacChannels::Stereo, 0x04u8)
        } else if (self.0[2] & 0x08) != 0 {
            (AacChannels::Mono, 0x08u8)
        } else {
            return None;
        };

        let peer_rate = self.max_bitrate();
        let bitrate = if peer_rate == 0 {
            DEFAULT_AAC_MAX_BITRATE
        } else {
            peer_rate.min(DEFAULT_AAC_MAX_BITRATE).max(64_000)
        };
        let vbr = self.vbr_supported();
        let cfg = AacConfig {
            object_type: obj,
            sample_rate: rate,
            channels,
            vbr,
            bitrate,
        };
        let info = AacInfo([
            obj.bit(),
            b1,
            b2_rate | b2_ch,
            ((vbr as u8) << 7) | ((bitrate >> 16) as u8 & 0x7F),
            (bitrate >> 8) as u8,
            bitrate as u8,
        ]);
        Some((cfg, info))
    }

    /// Validate a single-choice AAC configuration element.
    pub fn config(&self) -> Option<AacConfig> {
        let one = |v: u8| v != 0 && (v & (v - 1)) == 0;
        let obj = AacObjectType::from_bit(self.0[0])?;
        let sr_12 = ((self.0[1] as u16) << 4) | ((self.0[2] >> 4) as u16);
        if !one((sr_12 & 0xFF) as u8) && (sr_12 >> 8) == 0 {
            return None;
        }
        if sr_12.count_ones() != 1 {
            return None;
        }
        let sample_rate = match sr_12 {
            0x008 => 48_000,
            0x010 => 44_100,
            0x020 => 32_000,
            0x040 => 24_000,
            0x080 => 22_050,
            0x100 => 16_000,
            _ => return None,
        };
        let ch_bits = self.0[2] & 0x0C;
        if !one(ch_bits) {
            return None;
        }
        let channels = if ch_bits == 0x04 { AacChannels::Stereo } else { AacChannels::Mono };
        let bitrate = self.max_bitrate();
        Some(AacConfig {
            object_type: obj,
            sample_rate,
            channels,
            vbr: self.vbr_supported(),
            bitrate: if bitrate == 0 { DEFAULT_AAC_MAX_BITRATE } else { bitrate },
        })
    }
}

/// Negotiated A2DP codec choice (AAC preferred when available, otherwise SBC).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodecChoice {
    Aac(AacConfig, AacInfo),
    Sbc(sbc::Config, SbcInfo),
}

/// Select the best codec from a list of peer `MEDIA_CODEC` capability blobs (prefers AAC over SBC).
pub fn negotiate_codec(media_codecs: &[&[u8]]) -> Option<CodecChoice> {
    for &blob in media_codecs {
        if let Some(aac) = AacInfo::from_codec(blob) {
            if let Some((cfg, chosen)) = aac.choose() {
                return Some(CodecChoice::Aac(cfg, chosen));
            }
        }
    }
    for &blob in media_codecs {
        if let Some(sbc) = SbcInfo::from_codec(blob) {
            if let Some((cfg, chosen)) = sbc.choose() {
                return Some(CodecChoice::Sbc(cfg, chosen));
            }
        }
    }
    None
}

/// RFC 3016 LATM-over-RTP packetizer for A2DP MPEG-2,4 AAC streams.
pub struct AacPacketizer {
    config: AacConfig,
    seq: u16,
    timestamp: u32,
    mtu: usize,
    frame_index: u32,
}

impl AacPacketizer {
    pub fn new(config: AacConfig, mtu: usize) -> Option<Self> {
        if mtu <= RTP_HEADER + 8 {
            return None;
        }
        Some(Self {
            config,
            seq: 0,
            timestamp: 0,
            mtu,
            frame_index: 0,
        })
    }

    pub fn config(&self) -> AacConfig {
        self.config
    }

    pub fn sequence(&self) -> u16 {
        self.seq
    }

    pub fn timestamp(&self) -> u32 {
        self.timestamp
    }

    /// Frame one raw AAC Access Unit (`au`) into one or more RFC 3016 LATM RTP packets
    /// bounded by `self.mtu`. Sets the RTP Marker (`M`) bit on the final packet of the AU.
    pub fn packetize_au(&mut self, au: &[u8]) -> Option<Vec<Vec<u8>>> {
        if au.is_empty() {
            return None;
        }
        // Build compact LATM payload:
        // [muxConfigPresent=1 (every 8 frames) or 0, ASC(2 bytes if present), PayloadLengthInfo(len/255 * 0xFF + rem), au...]
        let include_mux_cfg = (self.frame_index % 8) == 0;
        let mut latm = Vec::with_capacity(au.len() + 16);
        if include_mux_cfg {
            let asc = self.config.audio_specific_config();
            latm.push(0x80); // muxConfigPresent = 1
            latm.extend_from_slice(&asc);
        } else {
            latm.push(0x00); // reuse previous StreamMuxConfig
        }
        let mut rem = au.len();
        while rem >= 255 {
            latm.push(0xFF);
            rem -= 255;
        }
        latm.push(rem as u8);
        latm.extend_from_slice(au);

        let max_payload = self.mtu - RTP_HEADER;
        let chunks: Vec<&[u8]> = latm.chunks(max_payload).collect();
        let total = chunks.len();
        let mut out = Vec::with_capacity(total);
        for (idx, chunk) in chunks.iter().enumerate() {
            let marker = if idx + 1 == total { 0x80 } else { 0x00 };
            let mut pkt = Vec::with_capacity(RTP_HEADER + chunk.len());
            pkt.extend_from_slice(&[0x80, marker | PAYLOAD_TYPE_AAC]);
            pkt.extend_from_slice(&self.seq.to_be_bytes());
            pkt.extend_from_slice(&self.timestamp.to_be_bytes());
            pkt.extend_from_slice(&SSRC.to_be_bytes());
            pkt.extend_from_slice(chunk);
            self.seq = self.seq.wrapping_add(1);
            out.push(pkt);
        }
        self.timestamp = self.timestamp.wrapping_add(AAC_SAMPLES_PER_FRAME);
        self.frame_index = self.frame_index.wrapping_add(1);
        Some(out)
    }
}

/// Decoded AAC RTP packet view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AacRtpPacket<'a> {
    pub seq: u16,
    pub timestamp: u32,
    pub marker: bool,
    pub latm: &'a [u8],
}

/// Parse an RTP packet carrying AAC LATM payload (`PAYLOAD_TYPE_AAC`).
pub fn parse_aac(p: &[u8]) -> Option<AacRtpPacket<'_>> {
    if p.len() < RTP_HEADER + 2 || (p[0] >> 6) != 2 || (p[1] & 0x7F) != PAYLOAD_TYPE_AAC {
        return None;
    }
    let marker = (p[1] & 0x80) != 0;
    let seq = u16::from_be_bytes([p[2], p[3]]);
    let timestamp = u32::from_be_bytes([p[4], p[5], p[6], p[7]]);
    Some(AacRtpPacket {
        seq,
        timestamp,
        marker,
        latm: &p[RTP_HEADER..],
    })
}

/// Extract `(audio_specific_config, au_slice)` from a complete LATM payload produced by [`AacPacketizer`].
pub fn decode_latm(latm: &[u8]) -> Option<(Option<[u8; 2]>, &[u8])> {
    let &flags = latm.first()?;
    let mut at = 1usize;
    let asc = if (flags & 0x80) != 0 {
        let s = latm.get(at..at + 2)?;
        at += 2;
        Some([s[0], s[1]])
    } else {
        None
    };
    let mut au_len = 0usize;
    loop {
        let &b = latm.get(at)?;
        at += 1;
        au_len += b as usize;
        if b < 0xFF {
            break;
        }
    }
    let au = latm.get(at..at + au_len)?;
    Some((asc, au))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aac_capability_negotiation_and_sbc_fallback() {
        let aac_cap = OUR_AAC.codec();
        let sbc_cap = crate::avdtp::OUR_SBC.codec();

        // Prefers AAC over SBC when both are offered
        match negotiate_codec(&[&sbc_cap, &aac_cap]).expect("negotiated") {
            CodecChoice::Aac(cfg, chosen) => {
                assert_eq!(cfg.object_type, AacObjectType::Mpeg4AacLc);
                assert_eq!(cfg.sample_rate, 48_000);
                assert_eq!(cfg.channels, AacChannels::Stereo);
                assert!(cfg.vbr);
                assert_eq!(chosen.config(), Some(cfg));
            }
            CodecChoice::Sbc(_, _) => panic!("expected AAC preference over SBC"),
        }

        // Falls back to SBC when AAC is absent or unsupported sample rate
        let bad_aac = [MEDIA_AUDIO << 4, CODEC_AAC, 0x40, 0x80, 0x04, 0x81, 0, 0]; // 8 kHz only
        match negotiate_codec(&[&bad_aac, &sbc_cap]).expect("sbc fallback") {
            CodecChoice::Sbc(cfg, _) => assert_eq!(cfg.rate, 48_000),
            CodecChoice::Aac(_, _) => panic!("expected SBC fallback"),
        }
    }

    #[test]
    fn aac_latm_rtp_framing_and_mtu_fragmentation() {
        let (cfg, _) = OUR_AAC.choose().unwrap();
        let mut pkt = AacPacketizer::new(cfg, 672).unwrap();

        // First AU fits in one packet and carries AudioSpecificConfig + marker bit
        let au1 = [0xABu8; 120];
        let pkts1 = pkt.packetize_au(&au1).unwrap();
        assert_eq!(pkts1.len(), 1);
        let parsed1 = parse_aac(&pkts1[0]).unwrap();
        assert!(parsed1.marker);
        assert_eq!(parsed1.seq, 0);
        assert_eq!(parsed1.timestamp, 0);
        let (asc1, dec_au1) = decode_latm(parsed1.latm).unwrap();
        assert_eq!(asc1, Some(cfg.audio_specific_config()));
        assert_eq!(dec_au1, &au1);

        // Large AU exceeding MTU segments cleanly across multiple RTP packets
        let au2 = [0xCDu8; 900];
        let pkts2 = pkt.packetize_au(&au2).unwrap();
        assert_eq!(pkts2.len(), 2);
        assert!(pkts2.iter().all(|p| p.len() <= 672));
        let p2a = parse_aac(&pkts2[0]).unwrap();
        let p2b = parse_aac(&pkts2[1]).unwrap();
        assert!(!p2a.marker);
        assert!(p2b.marker);
        assert_eq!(p2a.timestamp, AAC_SAMPLES_PER_FRAME);
        assert_eq!(p2b.timestamp, AAC_SAMPLES_PER_FRAME);
        assert_eq!(p2a.seq, 1);
        assert_eq!(p2b.seq, 2);

        let mut reassembled = Vec::new();
        reassembled.extend_from_slice(p2a.latm);
        reassembled.extend_from_slice(p2b.latm);
        let (asc2, dec_au2) = decode_latm(&reassembled).unwrap();
        assert_eq!(asc2, None);
        assert_eq!(dec_au2, &au2);
    }
}
