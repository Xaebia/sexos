// SPDX-License-Identifier: GPL-3.0-only
//! Bell's HDMI/DisplayPort codec half: display pins, the monitor's ELD, the InfoFrame.
#[path="../servers/sexbell/src/hdmi.rs"]mod hdmi;
use hdmi::*;

/// An ELD as an Intel display codec returns it for an HDMI monitor named
/// "DELL U2720Q" listing LPCM 2 ch at 32/44.1/48 kHz and 8 ch at 48/96/192 kHz.
fn eld() -> Vec<u8> {
    let name = b"DELL U2720Q";
    let mut b = vec![0u8; 20];
    b[0] = 2 << 3;                       // ELD version 2
    b[4] = name.len() as u8;             // CEA EDID version 0, monitor name length
    b[5] = 2 << 4;                       // two SADs, connection type HDMI
    b.extend_from_slice(name);
    b.extend_from_slice(&[0x09, 0x07, 0x07]); // LPCM, 2 ch, 32/44.1/48, 16/20/24 bit
    b.extend_from_slice(&[0x0f, 0x54, 0x07]); // LPCM, 8 ch, 48/96/192
    b[2] = ((b.len() - 4 + 3) / 4) as u8;
    b.resize(4 + b[2] as usize * 4, 0);
    b
}

#[test] fn eld_names_the_monitor_and_its_pcm() {
    let e = parse_eld(&eld()).unwrap();
    assert_eq!(e.name(), b"DELL U2720Q");
    assert_eq!(e.pcm_channels, 8);
    assert_eq!(e.pcm_rates, 0x57);
    assert!(e.plays_48k() && !e.displayport);
}
#[test] fn displayport_and_bad_elds() {
    let mut b = eld(); b[5] |= 1 << 2;
    assert!(parse_eld(&b).unwrap().displayport);
    assert!(parse_eld(&b[..10]).is_none());
    let mut v = eld(); v[0] = 1 << 3; assert!(parse_eld(&v).is_none());
    let mut long = eld(); long[5] = 9 << 4; assert!(parse_eld(&long).is_none());
}
#[test] fn eld_without_sads_means_basic_stereo() {
    let mut b = vec![0u8; 24]; b[0] = 2 << 3; b[2] = 5;
    let e = parse_eld(&b).unwrap();
    assert_eq!((e.pcm_channels, e.plays_48k(), e.name_len), (2, true, 0));
}
#[test] fn infoframe_checksums_to_zero() {
    for ch in [2u8, 8] {
        let f = audio_infoframe(ch);
        assert_eq!((f[0], f[1], f[2], f[4]), (0x84, 1, 10, ch - 1));
        assert_eq!(f.iter().fold(0u8, |s, b| s.wrapping_add(*b)), 0);
    }
}
#[test] fn intel_codecs_are_told_apart() {
    assert!(is_intel_display_codec(0x8086_2812));
    assert!(!is_intel_display_codec(0x10ec_0295));
}

#[test] fn amd_display_codecs_take_no_dip_and_amd_rings_are_flushed() {
    // Radeon HDMI/DP audio codec (ATI R6xx HDMI 1002:aa01) and an Intel display codec.
    assert!(is_amd_display_codec(0x1002_aa01) && !takes_dip(0x1002_aa01));
    assert!(takes_dip(0x8086_2812) && takes_dip(0x10ec_0294) && !is_amd_display_codec(0x8086_2812));
    // Radeon HDMI audio 1002:1640 and Ryzen HD Audio 1022:15e3 skip the caches; Intel snoops.
    assert!(uncached_dma(0x1002) && uncached_dma(0x1022) && !uncached_dma(0x8086) && !uncached_dma(0x10de));
}

/// An AMD display codec's pin (`1002:aa01`): it keeps no ELD and answers vendor verbs
/// with what the display driver wrote into the audio endpoint. Logs every verb.
struct AtiPin { spkalloc: u32, sads: [u32; 15], info: [u32; 23], delay: u32, index: u32, coding: u32, log: Vec<(u32, u32)> }
impl AtiPin {
    fn dell() -> AtiPin {
        let mut info = [0u32; 23];
        info[0] = 0x10ac; info[1] = 0xa0c7; info[3] = 0x1122_3344; info[4] = 0x5566_7788;
        let name = b"DELL U2720Q";
        info[2] = name.len() as u32;
        for (i, &c) in name.iter().enumerate() { info[5 + i] = c as u32; }
        let mut sads = [0u32; 15];
        // LPCM: 8 ch, 32..192 kHz, 16/20/24 bit; two-channel rates 32/44.1/48 only.
        sads[1] = 0x0707_7f0f;
        // AC-3: 6 ch, 32/44.1/48 kHz, max bit rate byte 0x50.
        sads[2] = 0x0050_0715;
        AtiPin { spkalloc: 0x0100 | 0x01, sads, info, delay: 0x0b21, index: 0, coding: 0, log: vec![] }
    }
    fn verb(&mut self, v: u32, p: u32) -> Option<u32> {
        self.log.push((v, p));
        Some(match v {
            ATI_GET_SPEAKER_ALLOCATION => self.spkalloc,
            ATI_SET_SINK_INFO_INDEX => { self.index = p; 0 }
            ATI_GET_SINK_INFO_DATA => self.info.get(self.index as usize).copied().unwrap_or(0),
            ATI_SET_AUDIO_DESCRIPTOR => { self.coding = p >> 3; 0 }
            ATI_GET_AUDIO_DESCRIPTOR => self.sads[self.coding as usize],
            ATI_GET_AUDIO_VIDEO_DELAY => self.delay,
            _ => 0,
        })
    }
}

#[test] fn an_amd_codec_eld_is_built_from_vendor_verbs_as_linux_does() {
    let mut pin = AtiPin::dell();
    let mut buf = [0u8; ATI_ELD_BYTES];
    let n = ati_eld(true, |v, p| pin.verb(v, p), &mut buf).unwrap();
    // Linux get_eld_ati's order: speaker allocation; port id low/high, manufacturer,
    // product, name length, each name byte; descriptors 1..14 without SACD and DST;
    // the A/V delay.
    let mut want = vec![(0xf70, 0)];
    for i in [3, 4, 0, 1, 2] { want.push((0x780, i)); want.push((0xf81, 0)); }
    for i in 0..11 { want.push((0x780, 5 + i)); want.push((0xf81, 0)); }
    for c in (1..=14).filter(|c| *c != 9 && *c != 13) { want.push((0x776, c << 3)); want.push((0xf76, 0)); }
    want.push((0xf7b, 0));
    assert_eq!(pin.log, want);
    // Header: version 2, length 9 dwords, name length 11, three SADs on HDMI, video
    // ahead of audio by 0x21 - 0x0b, speakers FL/FR; port id, manufacturer, product.
    assert_eq!(n, 40);
    assert_eq!(&buf[..8], &[0x10, 0, 9, 0, 11, 0x30, 0x16, 0x01]);
    assert_eq!(&buf[8..20], &[0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55, 0xac, 0x10, 0xc7, 0xa0]);
    assert_eq!(&buf[20..31], b"DELL U2720Q");
    // LPCM as given, LPCM stereo from the extra byte, AC-3.
    assert_eq!(&buf[31..40], &[0x0f, 0x7f, 0x07, 0x09, 0x07, 0x07, 0x15, 0x07, 0x50]);
    let e = parse_eld(&buf[..n]).unwrap();
    assert_eq!((e.name(), e.pcm_channels, e.pcm_rates, e.displayport), (&b"DELL U2720Q"[..], 8, 0x7f, false));
}

#[test] fn older_amd_codecs_skip_sink_info_and_dp_is_marked() {
    let mut pin = AtiPin::dell();
    pin.spkalloc = 0x0200 | 0x0b;
    pin.sads[2] = 0;
    pin.sads[1] = 0x0000_0709; // LPCM 2 ch, 32/44.1/48; no separate stereo rates
    let mut buf = [0u8; ATI_ELD_BYTES];
    let n = ati_eld(false, |v, p| pin.verb(v, p), &mut buf).unwrap();
    assert!(pin.log.iter().all(|&(v, _)| v != 0x780 && v != 0xf81));
    assert_eq!(n, 24);
    assert_eq!(&buf[..8], &[0x10, 0, 5, 0, 0, 0x14, 0x16, 0x0b]);
    assert_eq!(&buf[20..23], &[0x09, 0x07, 0x00]);
    assert!(parse_eld(&buf[..n]).unwrap().displayport);
}

#[test] fn an_amd_codec_without_allocation_or_descriptors_has_no_eld() {
    let mut buf = [0u8; ATI_ELD_BYTES];
    let mut pin = AtiPin::dell();
    pin.spkalloc = 0;
    assert_eq!(ati_eld(true, |v, p| pin.verb(v, p), &mut buf), None);
    assert_eq!(pin.log, vec![(0xf70, 0)]);
    let mut pin = AtiPin::dell();
    pin.sads = [0; 15];
    assert_eq!(ati_eld(true, |v, p| pin.verb(v, p), &mut buf), None);
    // A codec that does not answer reads as -1: no allocation.
    assert_eq!(ati_eld(true, |_, _| None, &mut buf), None);
    assert!(ati_rev3_or_later(0x1002_aa01, 0x0300) && !ati_rev3_or_later(0x1002_aa01, 0x0200) && !ati_rev3_or_later(0x1002_aa02, 0x0300));
}

#[test] fn pin_sense_needs_presence_for_eld_valid() {
    assert_eq!(sensed(SENSE_PRESENT | SENSE_ELD_VALID), (true, true));
    assert_eq!(sensed(SENSE_ELD_VALID), (false, false));
    assert_eq!(sensed(SENSE_PRESENT), (true, false));
}
