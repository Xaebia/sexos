// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! HDMI sink capabilities from the CTA-861 extension, the AVI info frame and
//! the VPG/HDMI generic-packet programming that sends it (slice A5d).
//!
//! * Sink: what DRM's `drm_parse_cea_ext` hands amdgpu for an RGB stream: the
//!   HDMI Forum SCDS bits (`drm_parse_hdmi_forum_scds`: SCDC present,
//!   scrambling below 340 MHz), the VCDB quantisation bit (QS) and whether
//!   the sink is HDMI (an HDMI LLC VSDB) at all.
//! * VIC: `drm_match_cea_mode` over a subset of CTA-861 modes ([`CTA_MODES`]);
//!   timings outside it get VIC 0 (ledger: deviation).
//! * AVI: DC's `set_avi_info_frame` for RGB 4:4:4, no bars, underscan,
//!   no content type, aspect "no data" (DRM leaves a detailed timing's picture
//!   aspect at none).
//! * Packets: `enc3_stream_encoder_update_hdmi_info_packets` with only the AVI
//!   packet valid, through `vpg3_update_generic_info_packet`; `vpg31_poweron`
//!   before it as `link_set_dpms_on` does.

use crate::atom::Host;
use crate::dcn35::{set, update, vpg};
use crate::modeset::Timing;

/// What the CTA extension says about an HDMI sink.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HdmiSink {
    /// An HDMI Licensing VSDB (OUI 00-0C-03): DRM's `is_hdmi`.
    pub is_hdmi: bool,
    /// HF-SCDS: SCDC_Present.
    pub scdc_present: bool,
    /// HF-SCDS: LTE_340Mcsc_scramble.
    pub lte_340_scramble: bool,
    /// VCDB: QS (RGB quantisation range selectable).
    pub qs: bool,
    /// YCbCr 4:2:0 or SCDC: DRM's `is_hdmi2_sink`.
    pub hdmi2: bool,
}

/// Walk the data blocks of every CTA extension.
pub fn parse_cta(edid: &[u8]) -> HdmiSink {
    let mut s = HdmiSink::default();
    for ext in edid.chunks_exact(128).skip(1) {
        if ext[0] != 0x02 || ext[1] < 3 { continue; }
        let end = (ext[2] as usize).clamp(4, 127);
        let mut i = 4;
        while i < end {
            let tag = ext[i] >> 5;
            let len = (ext[i] & 0x1F) as usize;
            if i + 1 + len > end { break; }
            let db = &ext[i..i + 1 + len];
            match tag {
                3 if len >= 3 => {
                    let oui = (db[3] as u32) << 16 | (db[2] as u32) << 8 | db[1] as u32;
                    if oui == 0x000C03 { s.is_hdmi = true; }
                    if oui == 0xC45DD8 && len >= 6 {
                        s.scdc_present = db[6] & 0x80 != 0;
                        s.lte_340_scramble = db[6] & 0x08 != 0;
                    }
                }
                7 if len >= 2 => match db[1] {
                    0x00 => s.qs = db[2] & 0x40 != 0,            // VCDB
                    0x0E | 0x0F => s.hdmi2 = true,               // YCbCr 4:2:0 video / capability map
                    0x79 if len >= 7 => {                        // HF-SCDB: same layout as HF-SCDS after the tag
                        s.scdc_present = db[6] & 0x80 != 0;
                        s.lte_340_scramble = db[6] & 0x08 != 0;
                    }
                    _ => {}
                },
                _ => {}
            }
            i += 1 + len;
        }
    }
    s.hdmi2 |= s.scdc_present;
    s
}

/// A CTA-861 mode: VIC, active, totals, sync start and width, polarities,
/// and the nominal pixel clock (kHz).
#[derive(Clone, Copy, Debug)]
pub struct CtaMode { pub vic: u8, pub khz: u32, pub h: [u32; 4], pub v: [u32; 4], pub pos: bool }

/// h = [active, front, sync, back], v likewise (progressive modes only).
pub const CTA_MODES: [CtaMode; 15] = [
    CtaMode { vic: 1, khz: 25_175, h: [640, 16, 96, 48], v: [480, 10, 2, 33], pos: false },
    CtaMode { vic: 2, khz: 27_000, h: [720, 16, 62, 60], v: [480, 9, 6, 30], pos: false },
    CtaMode { vic: 4, khz: 74_250, h: [1280, 110, 40, 220], v: [720, 5, 5, 20], pos: true },
    CtaMode { vic: 16, khz: 148_500, h: [1920, 88, 44, 148], v: [1080, 4, 5, 36], pos: true },
    CtaMode { vic: 17, khz: 27_000, h: [720, 12, 64, 68], v: [576, 5, 5, 39], pos: false },
    CtaMode { vic: 19, khz: 74_250, h: [1280, 440, 40, 220], v: [720, 5, 5, 20], pos: true },
    CtaMode { vic: 31, khz: 148_500, h: [1920, 528, 44, 148], v: [1080, 4, 5, 36], pos: true },
    CtaMode { vic: 32, khz: 74_250, h: [1920, 638, 44, 148], v: [1080, 4, 5, 36], pos: true },
    CtaMode { vic: 33, khz: 74_250, h: [1920, 528, 44, 148], v: [1080, 4, 5, 36], pos: true },
    CtaMode { vic: 34, khz: 74_250, h: [1920, 88, 44, 148], v: [1080, 4, 5, 36], pos: true },
    CtaMode { vic: 47, khz: 148_500, h: [1280, 110, 40, 220], v: [720, 5, 5, 20], pos: true },
    CtaMode { vic: 63, khz: 297_000, h: [1920, 88, 44, 148], v: [1080, 4, 5, 36], pos: true },
    CtaMode { vic: 64, khz: 297_000, h: [1920, 528, 44, 148], v: [1080, 4, 5, 36], pos: true },
    CtaMode { vic: 96, khz: 594_000, h: [3840, 1056, 88, 296], v: [2160, 8, 10, 72], pos: true },
    CtaMode { vic: 97, khz: 594_000, h: [3840, 176, 88, 296], v: [2160, 8, 10, 72], pos: true },
];

/// `drm_match_cea_mode` (timings and sync flags; the clock equal in
/// picoseconds to the nominal one or, for refresh rates divisible by 6, to
/// its 1000/1001 variant), limited to [`CTA_MODES`]; VICs above 64 only for
/// an HDMI 2 sink (`drm_mode_cea_vic`).
pub fn vic(t: &Timing, sink: &HdmiSink) -> u8 {
    let picos = |khz: u32| if khz == 0 { 0 } else { 1_000_000_000 / khz };
    for c in CTA_MODES.iter() {
        if c.vic > 64 && !sink.hdmi2 { continue; }
        let same = [t.h_active, t.h_front, t.h_sync, t.h_back] == c.h && [t.v_active, t.v_front, t.v_sync, t.v_back] == c.v
            && t.hsync_positive == c.pos && t.vsync_positive == c.pos;
        if !same { continue; }
        let total = c.h.iter().sum::<u32>() * c.v.iter().sum::<u32>();
        let refresh = (c.khz * 1000 + total / 2) / total;
        let alt = if refresh % 6 == 0 { ((c.khz as u64 * 1000 + 500) / 1001) as u32 } else { c.khz };
        if picos(t.pixel_khz) == picos(c.khz) || picos(t.pixel_khz) == picos(alt) { return c.vic; }
    }
    0
}

/// amdgpu's `rgb_output_is_limited_range` for Broadcast RGB "automatic".
pub fn limited_range(sink: &HdmiSink, vic: u8) -> bool { sink.is_hdmi && vic > 1 }

/// A DC info packet: header bytes and 32 body bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packet { pub hb: [u8; 4], pub sb: [u8; 32] }

/// `set_avi_info_frame` for an RGB stream.
pub fn avi(t: &Timing, vic: u8, limited: bool, qs: bool) -> Packet {
    const LEN: u8 = 13;
    let version = if vic >= 128 { 3 } else { 2 };
    let mut sb = [0u8; 32];
    // Y=0 (RGB), A0=1, B=3 (both bars valid), S=2 (underscan)
    sb[1] = 2 | 3 << 2 | 1 << 4;
    // R=8 (same as picture), M=0 (aspect no data), C=0 (RGB: no data)
    sb[2] = 8;
    // ITC=1 (content type no data), EC=0, Q, SC=0
    let q = if qs { if limited { 1 } else { 2 } } else { 0 };
    sb[3] = 1 << 7 | q << 2;
    sb[4] = vic;
    // PR=0, CN=0, YQ=0 (limited)
    sb[5] = 0;
    let (top, bottom, left, right) = (0u16, (t.v_total() + 1) as u16, 0u16, (t.h_total() + 1) as u16);
    sb[6..8].copy_from_slice(&top.to_le_bytes());
    sb[8..10].copy_from_slice(&bottom.to_le_bytes());
    sb[10..12].copy_from_slice(&left.to_le_bytes());
    sb[12..14].copy_from_slice(&right.to_le_bytes());
    let mut sum = 0x82u8.wrapping_add(LEN).wrapping_add(version);
    for b in &sb[1..=LEN as usize] { sum = sum.wrapping_add(*b); }
    sb[0] = 0u8.wrapping_sub(sum);
    Packet { hb: [0x82, version, LEN, 0], sb }
}

/// `vpg31_poweron` (VPG memory low power is on in DCN 3.5.1's defaults).
pub fn vpg_poweron(m: &mut impl crate::Mmio, inst: u32) {
    let _ = m.read(vpg::at(inst, vpg::MEM_PWR));
    update(m, vpg::at(inst, vpg::MEM_PWR), &[(vpg::GSP_MEM_LIGHT_SLEEP_DIS, 1), (vpg::GSP_LIGHT_SLEEP_FORCE, 0)]);
}

/// `vpg3_update_generic_info_packet`, immediate update.
pub fn write_generic<H: Host>(m: &mut H, inst: u32, index: u32, p: &Packet) {
    let r = |reg| vpg::at(inst, reg);
    for _ in 0..50 {
        if m.read(r(vpg::GENERIC_STATUS)) & vpg::CONFLICT_OCCURED == 0 { break; }
        m.delay_us(10);
    }
    update(m, r(vpg::GENERIC_STATUS), &[(vpg::CONFLICT_CLR, 1)]);
    update(m, r(vpg::PACKET_ACCESS_CTRL), &[(vpg::DATA_INDEX, index * 9)]);
    set(m, r(vpg::PACKET_DATA), &[(0xFF, p.hb[0] as u32), (0xFF00, p.hb[1] as u32), (0xFF_0000, p.hb[2] as u32), (0xFF00_0000, p.hb[3] as u32)]);
    for w in p.sb.chunks_exact(4) { m.write(r(vpg::PACKET_DATA), u32::from_le_bytes([w[0], w[1], w[2], w[3]])); }
    update(m, r(vpg::GSP_IMMEDIATE_UPDATE_CTRL), &[(1 << index, 1)]);
}

/// `enc3_update_hdmi_info_packet` for one generic slot.
fn hdmi_packet<H: Host>(m: &mut H, dig: u32, index: u32, p: Option<&Packet>) {
    let (on, line) = match p {
        Some(p) => { write_generic(m, dig, index, p); (1, 2) }
        None => (0, 0),
    };
    update(m, vpg::at(dig, vpg::HDMI_GENERIC_PACKET_CONTROL0), &[(vpg::generic_cont(index), on), (vpg::generic_send(index), on)]);
    update(m, vpg::at(dig, vpg::generic_line_reg(index)), &[(vpg::generic_line(index), line)]);
}

/// `enc3_stream_encoder_update_hdmi_info_packets` with only the AVI frame
/// (the VPG instance is the DIG's: `dcn351_stream_encoder_create`).
pub fn update_hdmi_info_packets<H: Host>(m: &mut H, dig: u32, avi: &Packet) {
    update(m, vpg::at(dig, vpg::HDMI_DB_CONTROL), &[(vpg::HDMI_DB_DISABLE, 1)]);
    update(m, vpg::at(dig, vpg::AFMT_CNTL), &[(vpg::AFMT_AUDIO_CLOCK_EN, 1)]);
    // avi, hfvsif, gamut, vendor, spd, hdrsmd, vtem
    for (index, p) in [(0, Some(avi)), (5, None), (2, None), (1, None), (3, None), (4, None), (6, None)] {
        hdmi_packet(m, dig, index, p);
    }
}
