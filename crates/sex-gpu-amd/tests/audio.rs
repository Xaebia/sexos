// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Slice A14: HDMI / DP audio on DCN 3.5.1. The sink's audio from its EDID,
//! the AZALIA endpoint's indirect writes (`dce_aud_az_configure`,
//! `dce_aud_az_enable`, `dce_aud_az_disable`), the audio DTO, HDMI ACR from
//! DC's tables, the audio InfoFrame tail of the HDMI stream attributes, the
//! DP SDP enable, and where all of it lands in a modeset.
mod common;
use common::*;
use std::collections::HashMap;
use sex_gpu_amd::audio::{self, ix, regs, AudioInfo, Crtc, Mode, Stream};
use sex_gpu_amd::cmdtable::{Depth, Signal};
use sex_gpu_amd::dcn35::dig;
use sex_gpu_amd::modeset::Timing;
use sex_gpu_amd::Mmio;

const fn s1(x: u32) -> u32 { (0x00C0 + x) * 4 }
const fn s2(x: u32) -> u32 { (0x34C0 + x) * 4 }
/// DIG / AFMT / DP instance `n`.
const fn d(n: u32, x: u32) -> u32 { s2(x + n * 0x124) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    /// A write to the endpoint's register `ix` (through INDEX/DATA).
    Az(u32, u32, u32),
    /// Any other register write.
    W(u32, u32),
}

/// Registers plus the endpoints' indirect files; only writes are logged
/// (INDEX selects, DATA reaches the selected endpoint register).
#[derive(Default)]
struct Regs { r: HashMap<u32, u32>, az: HashMap<(u32, u32), u32>, index: [u32; 6], log: Vec<Op> }
impl Regs {
    fn endpoint(&self, off: u32) -> Option<(u32, bool)> {
        (0..6).find_map(|k| {
            if off == s2(regs::ENDPOINT_INDEX + 6 * k) { Some((k, true)) }
            else if off == s2(regs::ENDPOINT_DATA + 6 * k) { Some((k, false)) } else { None }
        })
    }
    fn az_writes(&self) -> Vec<(u32, u32)> {
        self.log.iter().filter_map(|o| if let Op::Az(_, i, v) = *o { Some((i, v)) } else { None }).collect()
    }
    fn writes(&self) -> Vec<(u32, u32)> {
        self.log.iter().filter_map(|o| if let Op::W(a, v) = *o { Some((a, v)) } else { None }).collect()
    }
}
impl Mmio for Regs {
    fn read(&mut self, off: u32) -> u32 {
        match self.endpoint(off) {
            Some((k, true)) => self.index[k as usize],
            Some((k, false)) => *self.az.get(&(k, self.index[k as usize])).unwrap_or(&0),
            None => *self.r.get(&off).unwrap_or(&0),
        }
    }
    fn write(&mut self, off: u32, v: u32) {
        match self.endpoint(off) {
            Some((k, true)) => self.index[k as usize] = v,
            Some((k, false)) => {
                let i = self.index[k as usize];
                self.az.insert((k, i), v);
                self.log.push(Op::Az(k, i, v));
            }
            None => { self.r.insert(off, v); self.log.push(Op::W(off, v)); }
        }
    }
}

fn fhd60() -> Timing {
    Timing { pixel_khz: 148_500, h_active: 1920, h_front: 88, h_sync: 44, h_back: 148, v_active: 1080, v_front: 4, v_sync: 5, v_back: 36,
        hsync_positive: true, vsync_positive: true, depth: Depth::Bpc8 }
}
fn sd480() -> Timing {
    Timing { pixel_khz: 27_000, h_active: 720, h_front: 16, h_sync: 62, h_back: 60, v_active: 480, v_front: 9, v_sync: 6, v_back: 30,
        hsync_positive: false, vsync_positive: false, depth: Depth::Bpc8 }
}

/// A base block with ids and a monitor name, and a CTA block with the given
/// data blocks.
fn edid(name: &[u8], blocks: &[&[u8]]) -> Vec<u8> {
    let mut e = vec![0u8; 256];
    e[8] = 0x10; e[9] = 0xAC; e[10] = 0x34; e[11] = 0x12;
    e[126] = 1;
    let mut n = [0u8; 18];
    n[3] = 0xFC;
    n[5..5 + name.len()].copy_from_slice(name);
    if name.len() < 13 { n[5 + name.len()] = 0x0A; for b in n.iter_mut().skip(6 + name.len()) { *b = 0x20; } }
    e[0x5A..0x6C].copy_from_slice(&n);
    let c = &mut e[128..];
    c[0] = 0x02; c[1] = 3;
    let all: Vec<u8> = blocks.concat();
    c[4..4 + all.len()].copy_from_slice(&all);
    c[2] = 4 + all.len() as u8;
    e
}
/// LPCM 2 ch 32/44.1/48 kHz 16/20/24 bit, AC-3 6 ch 32/44.1/48 kHz 640 kb/s.
const SADS: &[u8] = &[0x26, 0x09, 0x07, 0x07, 0x15, 0x07, 0x50];
/// FL/FR, LFE, FC.
const SPEAKERS: &[u8] = &[0x83, 0x07, 0x00, 0x00];

fn info() -> AudioInfo { AudioInfo::from_edid(&edid(b"DELL U2720Q", &[SADS, SPEAKERS])).unwrap() }

#[test]
fn sink_audio_from_the_edid() {
    let i = info();
    assert_eq!(i.mode_count, 2);
    assert_eq!(i.modes[0], Mode { format: 1, channels: 2, rates: 0x07, byte2: 0x07 });
    assert_eq!(i.modes[1], Mode { format: 2, channels: 6, rates: 0x07, byte2: 0x50 });
    assert_eq!(i.speakers, 0x07);
    assert_eq!((i.manufacturer_id, i.product_id), (0xAC10, 0x1234));
    assert_eq!(&i.name[..12], b"DELL U2720Q\0");
    assert_eq!(i.port_id, [0x5558_859e, 0x0d98_9449]);
    assert_eq!((i.video_latency, i.audio_latency), (0, 0));
    assert!(i.wants_endpoint());
    // No speaker block: DEFAULT_SPEAKER_LOCATION.
    assert_eq!(AudioInfo::from_edid(&edid(b"X", &[SADS])).unwrap().speakers, 5);
    // No audio block (or no extension): no endpoint.
    assert_eq!(AudioInfo::from_edid(&edid(b"X", &[SPEAKERS])), None);
    assert_eq!(AudioInfo::from_edid(&edid(b"X", &[SADS])[..128]), None);
    // A full 13-character name has no line feed.
    assert_eq!(&AudioInfo::from_edid(&edid(b"ABCDEFGHIJKLM", &[SADS])).unwrap().name[..14], b"ABCDEFGHIJKLM\0");
    // A speaker block of zero: DC gives the stream no endpoint.
    let mut z = info();
    z.speakers = 0;
    assert!(!z.wants_endpoint());
    assert_eq!(Stream::new(z, Signal::Hdmi, 1, 1, &fhd60(), 0), None);
}

#[test]
fn hdmi_bandwidth_limits() {
    let c = Crtc::of(&fhd60());
    assert_eq!((c.h_total, c.refresh_rate, c.requested_100hz), (2200, 60, 1_485_000));
    // 1080p60's blanking carries 192 kHz at 8 channels.
    assert_eq!(audio::check_bandwidth_hdmi(&c, 8, 0x7F), 0x7F);
    // 480p at more than two channels: up to 48 kHz.
    let sd = Crtc::of(&sd480());
    assert_eq!(audio::check_bandwidth_hdmi(&sd, 8, 0x7F), 0x07);
    // Two channels on 480p: (138-74)*10/32*480*59/10 = 56640 < 88200, also 48 kHz.
    assert_eq!(sd.refresh_rate, 59);
    assert_eq!(audio::check_bandwidth_hdmi(&sd, 2, 0x7F), 0x07);
    // DP is not limited.
    assert_eq!(audio::check_bandwidth(&sd, 8, Signal::DisplayPort, 0x7F), 0x7F);
}

/// Every write `dce_aud_az_configure` makes for the 1080p60 HDMI sink above,
/// with EXTRA_CONNECTION_INFO bit 0 set beforehand (DC clears it).
#[test]
fn az_configure_writes_the_eld() {
    let mut m = Regs::default();
    m.az.insert((1, ix::CHANNEL_SPEAKER), 0x0004_0000 | 0x0300_0000 | 0x2_0000);
    audio::az_configure(&mut m, 1, Signal::Hdmi, &Crtc::of(&fhd60()), &info());
    let mut want = vec![
        (0x54, 0x0000_0001),
        (0x25, 0x0001_0007),
        (0x27, 0),
        (0x28, 0x0707_0701), // LPCM: 2 ch, 32/44.1/48, 16/20/24 bit, stereo rates
        (0x29, 0x0050_0705), // AC-3: 6 ch, 640 kb/s
    ];
    for i in 2..14u32 { if i != 8 && i != 12 { want.push((0x28 + i, 0)); } }
    want.extend([
        (0x38, 1), // HBR capable
        (0x37, 0), (0x37, 0),
        (0x3A, 0x1234_AC10),
        (0x3B, 12), // "DELL U2720Q" and its NUL
        (0x3C, 0x5558_859e), (0x3D, 0x0d98_9449),
        (0x3E, u32::from_le_bytes(*b"DELL")), (0x3F, u32::from_le_bytes(*b" U27")), (0x40, u32::from_le_bytes(*b"20Q\0")), (0x41, 0), (0x42, 0),
        (0x54, 0),
    ]);
    assert_eq!(m.az_writes(), want);
    assert!(m.log.iter().all(|o| matches!(o, Op::Az(1, ..) | Op::W(..))));
    // AC-3 present: FUNCTION_PARAMETER_STREAM_FORMATS = 5, the only direct write.
    assert_eq!(m.writes(), vec![(s2(0x040C), 5)]);
}

#[test]
fn az_configure_dp_and_name_cap() {
    let mut m = Regs::default();
    let mut i = info();
    i.modes[1] = Mode::default();
    i.mode_count = 1;
    i.speakers = 0x80 | 0x0B;
    i.name = *b"ABCDEFGHIJKLMNOPQRST";
    audio::az_configure(&mut m, 0, Signal::DisplayPort, &Crtc::of(&sd480()), &i);
    let w = m.az_writes();
    assert_eq!(w[1], (0x25, 0x0002_000B));
    assert_eq!(w[2], (0x27, 0x40)); // SUPPORTS_AI
    // DP: rates not limited by the 480p blanking.
    assert_eq!(w[3], (0x28, 0x0707_0701));
    assert!(w.contains(&(0x3B, 18)));
    assert!(w.contains(&(0x42, u32::from_le_bytes([b'Q', b'R', 0, 0]))));
    assert!(m.writes().is_empty());
}

#[test]
fn endpoint_enable_disable_and_init() {
    let mut m = Regs::default();
    m.az.insert((2, ix::HOT_PLUG_CONTROL), 0x10);
    audio::az_enable(&mut m, 2);
    assert_eq!(m.az_writes(), vec![(0x54, 0x8000_0011), (0x54, 0x8000_0010)]);
    m.log.clear();
    audio::az_disable(&mut m, 2);
    assert_eq!(m.az_writes(), vec![(0x54, 0x8000_0011), (0x54, 0x11), (0x54, 0x10)]);
    m.log.clear();
    m.r.insert(s2(0x040B), 0x0001_F07F);
    m.r.insert(s2(0x040D), 0x8);
    audio::hw_init(&mut m, 0);
    assert_eq!(m.log, vec![Op::Az(0, 0x54, 1), Op::W(s2(0x040B), 0x0001_F070), Op::W(s2(0x040D), 0xC000_0008), Op::Az(0, 0x54, 0)]);
    m.log.clear();
    audio::hw_init(&mut m, 1);
    assert!(m.log.is_empty());
    m.az.insert((3, ix::RESPONSE_CONFIGURATION_DEFAULT), 0x4000_0000);
    assert!(!audio::endpoint_valid(&mut m, 3));
    m.az.insert((3, ix::RESPONSE_CONFIGURATION_DEFAULT), 0x8000_0000);
    assert!(audio::endpoint_valid(&mut m, 3));
}

#[test]
fn acr_from_dc_tables() {
    let a = audio::audio_clock_info(Depth::Bpc8, 1_485_000, 1_485_000);
    assert_eq!((a.n_32, a.cts_32, a.n_44, a.cts_44, a.n_48, a.cts_48), (4096, 148_500, 6272, 165_000, 6144, 148_500));
    let a = audio::audio_clock_info(Depth::Bpc8, 741_700, 741_700);
    assert_eq!((a.n_32, a.cts_32, a.n_44, a.cts_44, a.n_48, a.cts_48), (11648, 210_937, 17836, 234_375, 11648, 140_625));
    let a = audio::audio_clock_info(Depth::Bpc12, 2_970_000, 2_970_000);
    assert_eq!((a.n_44, a.cts_44), (4704, 371_250));
    let a = audio::audio_clock_info(Depth::Bpc16, 270_200, 270_200);
    assert_eq!((a.n_44, a.n_48), (6267, 8192));
    // Not in the table: N 4096/6272/6144, CTS the clock in kHz.
    let a = audio::audio_clock_info(Depth::Bpc8, 1_066_250, 1_066_000);
    assert_eq!((a.pixel_10khz, a.n_32, a.cts_32, a.n_44, a.cts_44, a.n_48, a.cts_48), (10660, 4096, 106_600, 6272, 106_600, 6144, 106_600));
    // 10 bpc uses the 24 bpp table.
    assert_eq!(audio::audio_clock_info(Depth::Bpc10, 1_485_000, 1_485_000).cts_32, 148_500);
}

#[test]
fn speakers_to_channel_mask() {
    assert_eq!(audio::speakers_to_channels(0x01), 0x03);
    assert_eq!(audio::speakers_to_channels(0x07), 0x0F);
    assert_eq!(audio::speakers_to_channels(0x0B), 0x37);
    // RC without RL/RR goes to channel 5.
    assert_eq!(audio::speakers_to_channels(0x13), 0x17);
    assert_eq!(audio::speakers_to_channels(0x4F), 0xFF);
}

#[test]
fn hdmi_dto_encoder_and_infoframe() {
    let t = fhd60();
    let s = Stream::new(info(), Signal::Hdmi, 1, 2, &t, 600_000).unwrap();
    assert_eq!(s.endpoint, 1);
    let mut m = Regs::default();
    m.r.insert(s1(0xAB), 0x0010_0070);
    audio::setup_audio_dto(&mut m, &s);
    assert_eq!(m.writes(), vec![
        (s2(0x61), 0), (s2(0x62), 0), (s1(0xAB), 0x0010_0030),
        (s1(0xAB), 0x0010_0002), (s1(0xAD), 1_485_000), (s1(0xAC), 240_000),
    ]);
    m.log.clear();
    m.r.insert(d(1, 0x2087), 0x30);
    audio::setup_audio_output(&mut m, &s);
    let cs = (2..8).fold(0, |v, n| v | (n + 1) << (4 * (n - 2)));
    assert_eq!(m.writes(), vec![
        (d(1, 0x20BA), 1),
        (d(1, 0x2087), 1),
        (d(1, 0x2082), 1 << 26),
        (d(1, 0x2075), 0),
        (d(1, 0x2078), 1 << 20),
        (d(1, 0x2079), 2 << 20),
        (d(1, 0x207F), cs),
        (d(1, 0x20A0), 0x10),
        (d(1, 0x20A1), 1 << 12),
        (d(1, 0x20B2), 148_500 << 12), (d(1, 0x20B3), 4096),
        (d(1, 0x20B4), 165_000 << 12), (d(1, 0x20B5), 6272),
        (d(1, 0x20B6), 148_500 << 12), (d(1, 0x20B7), 6144),
        (d(1, 0x2085), 1),
        (d(1, 0x2075), 0x0F00),
    ]);
    m.log.clear();
    audio::hdmi_audio_infoframe(&mut m, 1);
    let w = m.writes();
    assert_eq!(w.iter().map(|x| x.0).collect::<Vec<_>>(),
        vec![d(1, dig::HDMI_VBI_PACKET_CONTROL), d(1, dig::HDMI_INFOFRAME_CONTROL0), d(1, 0x2083), d(1, dig::HDMI_INFOFRAME_CONTROL1)]);
    assert_eq!(w[0].1 & dig::HDMI_ACP_SEND, 0);
    assert_eq!(w[1].1 & dig::HDMI_AUDIO_INFO_SEND, dig::HDMI_AUDIO_INFO_SEND);
    assert_eq!(w[2].1, 1 << 7);
    assert_eq!(w[3].1 & dig::HDMI_AUDIO_INFO_LINE, 2 << dig::HDMI_AUDIO_INFO_LINE.trailing_zeros());
}

#[test]
fn hdmi_stream_on_and_off() {
    let s = Stream::new(info(), Signal::Hdmi, 0, 0, &fhd60(), 0).unwrap();
    let mut m = Regs::default();
    audio::enable_audio_stream(&mut m, &s);
    assert_eq!(m.log, vec![Op::Az(0, 0x54, 0x8000_0001), Op::Az(0, 0x54, 0x8000_0000), Op::W(d(0, 0x2087), 1), Op::W(d(0, 0x2082), 1)]);
    m.log.clear();
    audio::disable_audio_stream(&mut m, &s);
    assert_eq!(m.log, vec![
        Op::W(d(0, 0x2087), 0x10), Op::W(d(0, 0x2082), 0),
        Op::W(d(0, 0x2087), 0x10), Op::W(d(0, 0x20BA), 0),
        Op::Az(0, 0x54, 0x8000_0001), Op::Az(0, 0x54, 0x01), Op::Az(0, 0x54, 0),
    ]);
}

#[test]
fn dp_dto_and_sdp() {
    let s = Stream::new(info(), Signal::DisplayPort, 4, 3, &fhd60(), 600_000).unwrap();
    assert_eq!(s.endpoint, 4);
    assert_eq!(Stream::new(info(), Signal::DisplayPort, 5, 3, &fhd60(), 600_000).unwrap().endpoint, 0);
    let mut m = Regs::default();
    audio::wall_dto_setup(&mut m, s.signal, s.otg, &s.crtc, s.dprefclk_khz);
    assert_eq!(m.writes(), vec![(s1(0xAB), 0x10), (s1(0xAF), 6_000_000), (s1(0xAE), 240_000), (s1(0xAB), 0x0010_0010)]);
    m.log.clear();
    audio::setup_audio_output(&mut m, &s);
    assert_eq!(m.writes(), vec![(d(4, 0x2085), 4), (d(4, 0x2075), 0x0F00)]);
    m.log.clear();
    audio::enable_audio_stream(&mut m, &s);
    assert_eq!(m.log, vec![
        Op::Az(4, 0x54, 0x8000_0001), Op::Az(4, 0x54, 0x8000_0000),
        Op::W(d(4, 0x20BA), 1),
        Op::W(d(4, 0x2147), 0x8000), Op::W(d(4, 0x214B), 1),
        Op::W(d(4, 0x2087), 1),
        Op::W(d(4, 0x2082), 1 << 26), Op::W(d(4, 0x2075), 0x0F00), Op::W(d(4, 0x2083), 1 << 7), Op::W(d(4, 0x2078), 0),
        Op::W(d(4, 0x2141), 0x10), Op::W(d(4, 0x2141), 0x1110), Op::W(d(4, 0x2141), 0x1111),
        Op::W(d(4, 0x2087), 1), Op::W(d(4, 0x2082), (1 << 26) | 1),
    ]);
    m.log.clear();
    audio::dp_audio_disable(&mut m, 4);
    assert_eq!(m.writes(), vec![(d(4, 0x2141), 0), (d(4, 0x20BA), 0)]);
    // Something else still sent (e.g. VSC): the secondary stream stays on.
    m.log.clear();
    m.r.insert(d(4, 0x2141), 0x1111 | 1 << 20);
    audio::dp_audio_disable(&mut m, 4);
    assert_eq!(m.writes(), vec![(d(4, 0x2141), 1 << 20), (d(4, 0x2141), 1 << 20 | 1), (d(4, 0x20BA), 0)]);
}

/// Where a modeset puts the audio: the DTO, encoder and endpoint before the
/// timing, the audio InfoFrame with the stream attributes, the endpoint and
/// samples on after the DIG is lit and before AVMUTE clears; nothing at all
/// without a stream, or with one for another head.
#[test]
fn modeset_order_with_audio() {
    use sex_gpu_amd::cmdtable::Bios;
    use sex_gpu_amd::dcn35::{otg, s1 as seg1};
    use sex_gpu_amd::modeset::{self, Clocks, Ctx, Head, Panel, Request};
    let head = Head { otg: 1, opps: [2, 0], opp_count: 1, dig: 1, phy: 1, hpd: Some(1), connector: 12, encoder_object: 0x1E, signal: Signal::Hdmi };
    let req = Request { head, timing: fhd60(), sync: Default::default(), clocks: Clocks { dprefclk_khz: 600_000 } };
    let light = |a: Option<&Stream>| {
        let mut dcn = Dcn::new();
        let mut sink = Sink::edp(Behaviour::Cooperative);
        let img = dcn35_rom(7);
        let (mut scratch, mut work) = ([0u32; 64], [0u32; 256]);
        let mut bios = Bios::new(interpreter(&img), &mut scratch, &mut work, 10_000);
        let r = {
            let mut ctx = Ctx::new(&mut dcn, &mut bios, &mut sink, Panel::DARK);
            modeset::enable_with_audio(&mut ctx, &req, None, None, a)
        };
        assert!(r.is_ok());
        dcn
    };
    let plain = light(None);
    let s = Stream::new(info(), Signal::Hdmi, 1, 1, &fhd60(), 600_000).unwrap();
    let with = light(Some(&s));
    let elsewhere = light(Some(&Stream::new(info(), Signal::Hdmi, 0, 0, &fhd60(), 600_000).unwrap()));
    assert_eq!(elsewhere.log, plain.log);
    // The audio writes are added; the video writes are the same, in order.
    let audio_regs = |o: u32| {
        (o >= s2(0x0386) && o <= s2(0x0386 + 6 * 6)) || [s2(0x040B), s2(0x040C), s2(0x040D), s2(0x61), s2(0x62)].contains(&o)
            || (o >= seg1(0xAB) && o <= seg1(0xAF)) || (o >= d(1, 0x2075) && o <= d(1, 0x20BA))
            || [d(1, dig::HDMI_INFOFRAME_CONTROL0), d(1, dig::HDMI_INFOFRAME_CONTROL1)].contains(&o)
    };
    let pos = |o: u32| with.log.iter().position(|w| w.0 == o).unwrap();
    let last = |o: u32| with.log.iter().rposition(|w| w.0 == o).unwrap();
    let timing = pos(otg::at(1, otg::H_TOTAL));
    // Before the timing: endpoint 0 init, the DTO, the encoder's audio, the endpoint.
    assert!(pos(s2(0x040B)) < pos(seg1(0xAD)) && pos(seg1(0xAD)) < pos(d(1, 0x20B3)) && pos(d(1, 0x20B3)) < pos(s2(0x0387 + 6)));
    assert!(last(s2(0x0387 + 6)) > timing, "the endpoint is enabled after the DIG");
    assert!(pos(s2(0x0387 + 6)) < timing);
    assert_eq!(with.get(seg1(0xAD)), 1_485_000);
    assert_eq!(with.get(seg1(0xAB)) & 0x77, 1);
    // The InfoFrame tail after the stream attributes (HDMI_CONTROL), before the TMDS output.
    let attrs = last(d(1, dig::HDMI_CONTROL));
    let tail = pos(d(1, dig::HDMI_INFOFRAME_CONTROL1));
    assert!(attrs < tail && tail < pos(TX_BASE * 4));
    assert_eq!(with.get(d(1, 0x2083)), 1 << 7);
    // Samples on (AFMT_AUDIO_SAMPLE_SEND) just before AV mute clears.
    let unmute = last(d(1, dig::HDMI_GC));
    let send = last(d(1, 0x2082));
    assert!(last(s2(0x0387 + 6)) < send && send < unmute);
    assert_eq!(with.get(d(1, 0x2082)) & 1, 1);
    assert_eq!(with.get(d(1, 0x20BA)), 1);
    assert_eq!(with.get(d(1, 0x2085)), 1);
    let video: Vec<_> = with.log.iter().filter(|w| !audio_regs(w.0)).collect();
    let video_plain: Vec<_> = plain.log.iter().filter(|w| !audio_regs(w.0)).collect();
    assert_eq!(video.iter().map(|w| w.0).collect::<Vec<_>>(), video_plain.iter().map(|w| w.0).collect::<Vec<_>>());
}
