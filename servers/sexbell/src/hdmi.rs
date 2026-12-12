// SPDX-License-Identifier: GPL-3.0-only
//! Sound to a monitor over HDMI or DisplayPort, the codec's half: which pins are
//! digital display outputs, what the monitor says it can play (its ELD), and the
//! audio InfoFrame the codec sends it. Pure, tested on the host (tests/bell_hdmi.rs).
//!
//! The display side (the GPU's transcoder turning audio on, and its power well)
//! belongs to the display driver; until it runs, a monitor can be found and named
//! here but may stay silent. On AMD (Radeon) the display driver also hands the
//! codec the monitor's ELD and builds the InfoFrame, so Bell only routes the stream.

/// Pin capability bits (HDA spec 7.3.4.9).
pub const PIN_CAP_OUT: u32 = 1 << 4;
pub const PIN_CAP_HDMI: u32 = 1 << 7;
pub const PIN_CAP_DP: u32 = 1 << 24;
/// Audio widget capability: digital converter (7.3.4.6).
pub const WIDGET_DIGITAL: u32 = 1 << 9;

/// Verbs for digital converters and display pins.
pub const SET_DIGI_CONVERT_1: u32 = 0x70d;
pub const SET_CVT_CHAN_COUNT: u32 = 0x72d;
pub const GET_HDMI_DIP_SIZE: u32 = 0xf2e;
pub const GET_HDMI_ELDD: u32 = 0xf2f;
pub const SET_HDMI_DIP_INDEX: u32 = 0x730;
pub const SET_HDMI_DIP_DATA: u32 = 0x731;
pub const SET_HDMI_DIP_XMIT: u32 = 0x732;
/// Pin sense: something is connected (bit 31), and its ELD is valid (bit 30).
pub const SENSE_PRESENT: u32 = 1 << 31;
pub const SENSE_ELD_VALID: u32 = 1 << 30;
/// DIGI_CONVERT_1: digital output on, no copyright or pre-emphasis bits.
pub const DIGITAL_ENABLE: u32 = 0x01;
/// Intel display codecs hide their display pins until bit 1 of vendor verb 0x781 on
/// the vendor node (0x08) is set ("all pins"); 0xf81 reads it.
pub const INTEL_VENDOR_NODE: u32 = 0x08;
pub const INTEL_GET_VENDOR: u32 = 0xf81;
pub const INTEL_SET_VENDOR: u32 = 0x781;
pub const INTEL_ALL_PINS: u32 = 1 << 1;
pub const fn is_intel_display_codec(vendor: u32) -> bool { vendor >> 16 == 0x8086 }

/// AMD (ATI) display codecs, `1002:aaxx` (Radeon HDMI/DP audio). They send the
/// audio InfoFrame the GPU builds from the display side, and take no DIP verbs.
pub const fn is_amd_display_codec(vendor: u32) -> bool { vendor >> 16 == 0x1002 }

/// Whether Bell loads the audio InfoFrame through the codec's DIP verbs.
pub const fn takes_dip(codec_vendor: u32) -> bool { !is_amd_display_codec(codec_vendor) }

/// AMD HD Audio controllers (Radeon HDMI/DP audio `1002:xxxx`, Ryzen platform audio
/// `1022:xxxx`) may fetch and write their rings without snooping the CPU caches,
/// so Bell flushes ring memory by hand for them.
pub const fn uncached_dma(pci_vendor: u16) -> bool { matches!(pci_vendor, 0x1002 | 0x1022) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Display { Hdmi, DisplayPort, HdmiOrDisplayPort }

/// A pin that sends sound to a monitor, when its capabilities and default
/// configuration say so and something is wired to it.
pub fn display_pin(pin_caps: u32, config: u32) -> Option<Display> {
    if pin_caps & PIN_CAP_OUT == 0 { return None; }
    if config >> 30 == 1 { return None; } // no connection
    if pin_caps & PIN_CAP_DP != 0 && pin_caps & PIN_CAP_HDMI != 0 { Some(Display::HdmiOrDisplayPort) }
    else if pin_caps & PIN_CAP_DP != 0 { Some(Display::DisplayPort) }
    else if pin_caps & PIN_CAP_HDMI != 0 { Some(Display::Hdmi) }
    else { None }
}

/// What a monitor's ELD (EDID-Like Data, HDA 7.3.3.34) says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Eld {
    pub version: u8,
    pub name: [u8; 16],
    pub name_len: usize,
    /// Most channels any PCM format plays (2 when the monitor lists none).
    pub pcm_channels: u8,
    /// PCM sample rates as the CEA short audio descriptor bits: 32, 44.1, 48, 88.2,
    /// 96, 176.4 and 192 kHz for bits 0..7.
    pub pcm_rates: u8,
    /// Whether it says it is DisplayPort (connection type 1) rather than HDMI (0).
    pub displayport: bool,
}
impl Eld {
    pub fn name(&self) -> &[u8] { &self.name[..self.name_len] }
    pub fn plays_48k(&self) -> bool { self.pcm_rates & 1 << 2 != 0 }
}

/// Reads an ELD buffer. None when it is too short or not version 2 (CEA-861).
pub fn parse_eld(b: &[u8]) -> Option<Eld> {
    // Header: byte 0 version in bits 3..7; byte 2 baseline length in 4-byte words.
    if b.len() < 20 { return None; }
    let version = b[0] >> 3;
    if version != 2 && version != 31 { return None; }
    let mnl = (b[4] & 0x1f) as usize; // monitor name length
    let sad_count = (b[5] >> 4) as usize;
    let displayport = (b[5] >> 2) & 3 == 1;
    let name_at = 20;
    if name_at + mnl + 3 * sad_count > b.len() { return None; }
    let mut name = [0u8; 16];
    let name_len = mnl.min(16);
    name[..name_len].copy_from_slice(&b[name_at..name_at + name_len]);
    let (mut pcm_channels, mut pcm_rates) = (0u8, 0u8);
    for k in 0..sad_count {
        let sad = &b[name_at + mnl + 3 * k..name_at + mnl + 3 * k + 3];
        // Format code 1 is linear PCM.
        if (sad[0] >> 3) & 0xf == 1 {
            pcm_channels = pcm_channels.max((sad[0] & 7) + 1);
            pcm_rates |= sad[1] & 0x7f;
        }
    }
    if pcm_channels == 0 { pcm_channels = 2; pcm_rates |= 0b111; }
    Some(Eld { version, name, name_len, pcm_channels, pcm_rates, displayport })
}

/// The CEA-861 audio InfoFrame for two-channel PCM, "refer to stream header" for
/// format, rate and size: type 0x84, version 1, length 10, then checksum and payload,
/// as the codec's DIP buffer takes it.
pub fn audio_infoframe(channels: u8) -> [u8; 14] {
    let mut f = [0u8; 14];
    f[0] = 0x84;
    f[1] = 0x01;
    f[2] = 10;
    // Data byte 1: coding type 0 (from stream), channel count - 1.
    f[4] = channels.saturating_sub(1) & 7;
    // Data byte 4: speaker allocation 0 (front left and right).
    let sum = f.iter().fold(0u8, |s, b| s.wrapping_add(*b));
    f[3] = 0u8.wrapping_sub(sum);
    f
}

/// What a display pin's sense says (Linux `hdmi_present_sense_via_verbs`): a monitor
/// is there, and its ELD is valid only while one is.
pub const fn sensed(pin_sense: u32) -> (bool, bool) {
    let present = pin_sense & SENSE_PRESENT != 0;
    (present, present && pin_sense & SENSE_ELD_VALID != 0)
}

// ── AMD (ATI) display codecs: the ELD built from vendor verbs ─────────
// These codecs keep no ELD buffer; the display driver writes the monitor's speaker
// allocation, audio descriptors and sink info into the audio endpoint, and the
// codec answers vendor verbs with them (Linux `sound/hda/codecs/hdmi/atihdmi.c`).
pub const ATI_SET_AUDIO_DESCRIPTOR: u32 = 0x776;
pub const ATI_SET_SINK_INFO_INDEX: u32 = 0x780;
pub const ATI_GET_SPEAKER_ALLOCATION: u32 = 0xf70;
pub const ATI_GET_AUDIO_DESCRIPTOR: u32 = 0xf76;
pub const ATI_GET_AUDIO_VIDEO_DELAY: u32 = 0xf7b;
pub const ATI_GET_SINK_INFO_DATA: u32 = 0xf81;
pub const ATI_SPKALLOC_SPKALLOC: u32 = 0x007f;
pub const ATI_SPKALLOC_TYPE_DISPLAYPORT: u32 = 0x0200;
pub const ATI_AUDIODESC_CHANNELS: u32 = 0x0000_0007;
pub const ATI_AUDIODESC_RATES: u32 = 0x0000_ff00;
pub const ATI_AUDIODESC_LPCM_STEREO_RATES: u32 = 0xff00_0000;
pub const ATI_DELAY_VIDEO_LATENCY: u32 = 0x0000_00ff;
pub const ATI_DELAY_AUDIO_LATENCY: u32 = 0x0000_ff00;
/// Sink info indices.
pub const ATI_INFO_MANUFACTURER_ID: u32 = 0;
pub const ATI_INFO_PRODUCT_ID: u32 = 1;
pub const ATI_INFO_SINK_DESC_LEN: u32 = 2;
pub const ATI_INFO_PORT_ID_LOW: u32 = 3;
pub const ATI_INFO_PORT_ID_HIGH: u32 = 4;
pub const ATI_INFO_SINK_DESC_FIRST: u32 = 5;
/// ELD sizes (`include/sound/hda_eld.h`): fixed header, longest name, most SADs.
pub const ELD_FIXED_BYTES: usize = 20;
pub const ELD_MAX_MNL: usize = 16;
pub const ELD_MAX_SAD: usize = 16;
pub const ATI_ELD_BYTES: usize = ELD_FIXED_BYTES + ELD_MAX_MNL + ELD_MAX_SAD * 3;
/// CEA audio coding types the codec is asked about: LPCM (1) to WMA Pro (14), but
/// not SACD (9) or DST (13).
pub const CODING_LPCM: u32 = 1;
pub const CODING_SACD: u32 = 9;
pub const CODING_DST: u32 = 13;
pub const CODING_WMAPRO: u32 = 14;

/// AMD codec revision 3 and later also report the sink's port id, manufacturer,
/// product and name (`is_amdhdmi_rev3_or_later`: vendor `1002:aa01`, revision id
/// bits 15:8 at least 3).
pub const fn ati_rev3_or_later(vendor: u32, revision: u32) -> bool { vendor == 0x1002_aa01 && revision & 0xff00 >= 0x0300 }

/// Builds the ELD of an AMD display pin from its vendor verbs, in Linux's order.
/// `verb(verb, payload)` sends one verb to the pin and returns the codec's answer
/// (None when it gave none; Linux reads that as -1). Returns the ELD's length in
/// `buf`, or None where Linux gives up (no speaker allocation, no descriptors).
pub fn ati_eld(rev3: bool, mut verb: impl FnMut(u32, u32) -> Option<u32>, buf: &mut [u8; ATI_ELD_BYTES]) -> Option<usize> {
    let mut read = |v: u32, p: u32| verb(v, p).map_or(-1, |x| x as i32);
    let spkalloc = read(ATI_GET_SPEAKER_ALLOCATION, 0);
    if spkalloc <= 0 { return None; }
    let spkalloc = spkalloc as u32;
    *buf = [0; ATI_ELD_BYTES];
    buf[0] = 2 << 3; // ELD version: CEA-861-D
    buf[7] = (spkalloc & ATI_SPKALLOC_SPKALLOC) as u8;
    if spkalloc & ATI_SPKALLOC_TYPE_DISPLAYPORT != 0 { buf[5] |= 0x04; }
    let mut pos = ELD_FIXED_BYTES;
    // Signed, as Linux keeps it: a failed read (-1) names no bytes but still marks byte 4.
    let mut desc_len = 0i32;
    if rev3 {
        let mut info = |index: u32| { let _ = read(ATI_SET_SINK_INFO_INDEX, index); read(ATI_GET_SINK_INFO_DATA, 0) as u32 };
        buf[8..12].copy_from_slice(&info(ATI_INFO_PORT_ID_LOW).to_le_bytes());
        buf[12..16].copy_from_slice(&info(ATI_INFO_PORT_ID_HIGH).to_le_bytes());
        buf[16..18].copy_from_slice(&(info(ATI_INFO_MANUFACTURER_ID) as u16).to_le_bytes());
        buf[18..20].copy_from_slice(&(info(ATI_INFO_PRODUCT_ID) as u16).to_le_bytes());
        desc_len = (info(ATI_INFO_SINK_DESC_LEN) as i32).min(ELD_MAX_MNL as i32);
        buf[4] |= desc_len as u8;
        for i in 0..desc_len.max(0) {
            buf[pos] = info(ATI_INFO_SINK_DESC_FIRST + i as u32) as u8;
            pos += 1;
        }
    }
    for coding in CODING_LPCM..=CODING_WMAPRO {
        if coding == CODING_SACD || coding == CODING_DST { continue; }
        let _ = read(ATI_SET_AUDIO_DESCRIPTOR, coding << 3);
        let sad = read(ATI_GET_AUDIO_DESCRIPTOR, 0);
        if sad <= 0 { continue; }
        let sad = sad as u32;
        if sad & ATI_AUDIODESC_RATES != 0 {
            buf[pos..pos + 3].copy_from_slice(&sad.to_le_bytes()[..3]);
            pos += 3;
        }
        let stereo = sad & ATI_AUDIODESC_LPCM_STEREO_RATES;
        if coding == CODING_LPCM && stereo != 0 && stereo >> 16 != sad & ATI_AUDIODESC_RATES {
            // PCM's own two-channel rates, as a second descriptor.
            buf[pos] = ((sad & 0xff) & !ATI_AUDIODESC_CHANNELS) as u8 | 0x1;
            buf[pos + 1] = (sad >> 24) as u8;
            buf[pos + 2] = (sad >> 16) as u8;
            pos += 3;
        }
    }
    if pos as i32 == ELD_FIXED_BYTES as i32 + desc_len { return None; }
    let synch = read(ATI_GET_AUDIO_VIDEO_DELAY, 0) as u32;
    if synch & ATI_DELAY_VIDEO_LATENCY != 0 && synch & ATI_DELAY_AUDIO_LATENCY != 0 {
        let video = synch & ATI_DELAY_VIDEO_LATENCY;
        let audio = (synch & ATI_DELAY_AUDIO_LATENCY) >> 8;
        if video <= 0xfb && audio <= 0xfb && video > audio { buf[6] = (video - audio) as u8; }
    }
    buf[5] |= (((pos as i32 - ELD_FIXED_BYTES as i32 - desc_len) / 3) as u8) << 4;
    let pos = pos.next_multiple_of(4);
    buf[2] = ((pos - 4) / 4) as u8;
    Some(pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn digital_pins_are_found() {
        assert_eq!(display_pin(PIN_CAP_OUT | PIN_CAP_HDMI, 0x1856_0010), Some(Display::Hdmi));
        assert_eq!(display_pin(PIN_CAP_OUT | PIN_CAP_HDMI | PIN_CAP_DP, 0x1856_0010), Some(Display::HdmiOrDisplayPort));
        assert_eq!(display_pin(PIN_CAP_OUT | PIN_CAP_HDMI, 0x4056_0010), None);
        assert_eq!(display_pin(PIN_CAP_OUT, 0x0101_0010), None);
        assert_eq!(display_pin(PIN_CAP_HDMI, 0x1856_0010), None);
    }
}
