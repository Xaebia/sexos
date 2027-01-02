// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! EDID 1.3/1.4 with CTA-861 extensions: what a monitor says about itself.
//! Written from the VESA E-EDID and CTA-861 layouts; drivers read the bytes
//! (GMBUS, DP AUX, virtio-gpu GET_EDID) and hand them here.

use alloc::string::String;
use alloc::vec::Vec;
use crate::mode::{cvt_rb, cta_vic, Mode, ESTABLISHED, FLAG_HSYNC_POSITIVE, FLAG_INTERLACED, FLAG_PREFERRED, FLAG_VSYNC_POSITIVE};

pub const BLOCK: usize = 128;
pub const HEADER: [u8; 8] = [0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdidError { TooShort, BadHeader, BadChecksum }

/// Refresh and clock limits from the range descriptor (tag 0xFD).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Range { pub min_hz: u8, pub max_hz: u8, pub max_clock_khz: u32 }

/// Sink-advertised HDMI Forum capabilities. This is a read-only EDID receipt;
/// link training and source support must be established independently.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HdmiForumCaps {
    pub scdc: bool,
    pub scrambling: bool,
    pub scramble_low_rates: bool,
    /// Raw Max_FRL_Rate code from HF-VSDB/HF-SCDB, not a source capability.
    pub max_frl_rate_code: u8,
    pub allm: bool,
    pub vrr_min_hz: Option<u8>,
    pub vrr_max_hz: Option<u16>,
    pub vrr_supported: bool,
    /// Highest YCbCr 4:2:0 deep-colour depth advertised by HF-VSDB/HF-SCDB.
    pub y420_max_bpc: u8,
}

/// CTA HDR Static Metadata Data Block. Values are the source bytes; no output
/// EOTF, mastering metadata, colourspace, or infoframe is implied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HdrStaticMetadata {
    pub eotf_mask: u8,
    pub metadata_type_mask: u8,
    pub desired_content_max_luminance: Option<u8>,
    pub desired_content_max_frame_average_luminance: Option<u8>,
    pub desired_content_min_luminance: Option<u8>,
}

impl HdrStaticMetadata {
    pub fn pq(&self) -> bool { self.eotf_mask & (1 << 2) != 0 }
    pub fn hlg(&self) -> bool { self.eotf_mask & (1 << 3) != 0 }
    pub fn type1(&self) -> bool { self.metadata_type_mask & 1 != 0 }
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Edid {
    /// Three-letter PNP id, e.g. "SHP", "AUO", "DEL".
    pub vendor: [u8; 3],
    pub product: u16,
    pub serial: u32,
    pub year: u16,
    pub version: (u8, u8),
    pub digital: bool,
    /// Bits per colour from EDID 1.4 digital input, when stated.
    pub bpc: Option<u8>,
    pub width_mm: u16,
    pub height_mm: u16,
    pub name: String,
    pub range: Option<Range>,
    /// Every timing the monitor offers, preferred first, duplicates removed.
    pub modes: Vec<Mode>,
    pub hdmi: bool,
    /// Highest RGB and optional YCbCr 4:4:4 depth in the HDMI VSDB.
    pub hdmi_rgb_max_bpc: u8,
    pub hdmi_y444_max_bpc: u8,
    /// Maximum TMDS character rate advertised in CTA HDMI data, in kHz.
    pub max_tmds_clock_khz: Option<u32>,
    pub hdmi_forum: Option<HdmiForumCaps>,
    pub hdr_static_metadata: Option<HdrStaticMetadata>,
    pub audio: bool,
    /// Extension blocks the header announced.
    pub extensions: u8,
    /// Extension blocks skipped because their checksum failed.
    pub bad_extensions: u8,
}

/// Auto-vectorizable modulo-256 sum of an exact 128-byte EDID block
/// (compiles to NEON `add.16b`/`addv.16b` on ARM64 and SSE2 `paddb` on x86_64).
#[inline]
pub(crate) fn sum_mod256_block(block: &[u8; BLOCK]) -> u8 {
    block.iter().copied().fold(0u8, u8::wrapping_add)
}

/// Auto-vectorizable modulo-256 sum of an arbitrary slice (e.g., DisplayID).
#[inline]
pub(crate) fn sum_mod256_slice(bytes: &[u8]) -> u8 {
    bytes.iter().copied().fold(0u8, u8::wrapping_add)
}

#[inline]
pub fn checksum_ok(block: &[u8]) -> bool {
    let Some(arr) = block.get(..BLOCK).and_then(|s| <&[u8; BLOCK]>::try_from(s).ok()) else {
        return false;
    };
    sum_mod256_block(arr) == 0
}

/// Bytes a reader must fetch for the whole EDID, from the base block alone.
#[inline]
pub fn total_len(base: &[u8]) -> usize {
    if base.len() < BLOCK { BLOCK } else { BLOCK * (1 + base[126] as usize) }
}

#[inline]
fn mode_bloom_idx(m: &Mode) -> (usize, u64) {
    let h = (m.clock_khz as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ ((m.hdisplay as u64) << 16)
        ^ (m.vdisplay as u64);
    let idx = ((h ^ (h >> 27)) & 255) as usize;
    (idx >> 6, 1u64 << (idx & 63))
}

impl Edid {
    pub fn parse(bytes: &[u8]) -> Result<Edid, EdidError> {
        let Some(b) = bytes.get(..BLOCK).and_then(|s| <&[u8; BLOCK]>::try_from(s).ok()) else {
            return Err(EdidError::TooShort);
        };
        if b[..8] != HEADER { return Err(EdidError::BadHeader); }
        if sum_mod256_block(b) != 0 { return Err(EdidError::BadChecksum); }
        let id = u16::from_be_bytes([b[8], b[9]]);
        let letter = |s: u16| {
            let v = s & 0x1f;
            if (1..=26).contains(&v) { b'A' - 1 + v as u8 } else { b'?' }
        };
        let extensions = b[126];
        let mut e = Edid {
            vendor: [letter(id >> 10), letter(id >> 5), letter(id)],
            product: u16::from_le_bytes([b[10], b[11]]),
            serial: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            year: if b[17] == 0 { 0 } else { 1990 + b[17] as u16 },
            version: (b[18], b[19]),
            digital: b[20] & 0x80 != 0,
            width_mm: b[21] as u16 * 10,
            height_mm: b[22] as u16 * 10,
            modes: Vec::with_capacity(16 + (extensions as usize).min(4) * 16),
            extensions,
            ..Edid::default()
        };
        if e.digital && e.version >= (1, 4) {
            e.bpc = match (b[20] >> 4) & 7 { 1 => Some(6), 2 => Some(8), 3 => Some(10), 4 => Some(12), 5 => Some(14), 6 => Some(16), _ => None };
        }
        let mut mode_bloom = [0u64; 4];
        let mut sized = false;
        for (i, d) in b[54..126].chunks_exact(18).enumerate() {
            if let Some((mut m, wmm, hmm)) = detailed(d) {
                if i == 0 { m.flags |= FLAG_PREFERRED; }
                if !sized && wmm > 0 && hmm > 0 { e.width_mm = wmm; e.height_mm = hmm; sized = true; }
                e.push_dedup(m, &mut mode_bloom);
            } else if d[0] == 0 && d[1] == 0 && d[2] == 0 {
                match d[3] {
                    0xFC => e.name = text(&d[5..18]),
                    0xFD => e.range = Some(Range {
                        min_hz: d[5],
                        max_hz: d[6],
                        max_clock_khz: if d[9] == 0 || d[9] == 0xff { 0 } else { d[9] as u32 * 10_000 },
                    }),
                    _ => {}
                }
            }
        }
        let mut est = u16::from_be_bytes([b[35], b[36]]);
        while est != 0 {
            let bit = est.leading_zeros() as usize;
            est &= !(0x8000u16 >> bit);
            if let Some(m) = ESTABLISHED[bit] {
                e.push_dedup(m, &mut mode_bloom);
            }
        }
        for s in b[38..54].chunks_exact(2) {
            if (s[0] == 1 && s[1] == 1) || s[0] == 0 { continue; }
            let w = (s[0] as u16 + 31) * 8;
            let h = match s[1] >> 6 {
                0 => if e.version >= (1, 3) { w * 10 / 16 } else { w },
                1 => w * 3 / 4, 2 => w * 4 / 5, _ => w * 9 / 16,
            };
            if let Some(m) = cvt_rb(w, h, (s[1] & 0x3f) as u16 + 60) {
                e.push_dedup(m, &mut mode_bloom);
            }
        }
        let expected_blocks = 1 + e.extensions as usize;
        let blocks = (bytes.len() / BLOCK).min(expected_blocks);
        let missing = expected_blocks.saturating_sub(blocks);
        if missing > 0 {
            e.bad_extensions = e.bad_extensions.saturating_add(missing.min(u8::MAX as usize) as u8);
        }
        let mut forum_tmds_clock_khz = None;
        let mut seen_vics = [0u64; 4];
        for n in 1..blocks {
            let x = &bytes[n * BLOCK..(n + 1) * BLOCK];
            let Ok(x_arr) = <&[u8; BLOCK]>::try_from(x) else { continue; };
            if sum_mod256_block(x_arr) != 0 {
                e.bad_extensions = e.bad_extensions.saturating_add(1);
                continue;
            }
            match x_arr[0] {
                0x02 => e.cta(x_arr, &mut forum_tmds_clock_khz, &mut seen_vics, &mut mode_bloom),
                0x70 => e.displayid(x_arr, &mut mode_bloom),
                _ => {}
            }
        }
        e.max_tmds_clock_khz = forum_tmds_clock_khz.or(e.max_tmds_clock_khz);
        Ok(e)
    }

    #[inline]
    fn push_dedup(&mut self, m: Mode, bloom: &mut [u64; 4]) {
        let (word, bit) = mode_bloom_idx(&m);
        if (bloom[word] & bit) != 0 && self.modes.iter().any(|o| o.same_timing(&m)) {
            return;
        }
        bloom[word] |= bit;
        self.modes.push(m);
    }

    fn cta(
        &mut self,
        x: &[u8; BLOCK],
        forum_tmds_clock_khz: &mut Option<u32>,
        seen_vics: &mut [u64; 4],
        mode_bloom: &mut [u64; 4],
    ) {
        if x[2] > 127 { return; }
        let dtd = x[2] as usize;
        if x[1] >= 2 && x[3] & 0x40 != 0 { self.audio = true; }
        let mut i = 4usize;
        while i < dtd {
            let header = x[i];
            let tag = header >> 5;
            let len = (header & 0x1f) as usize;
            let end = i + 1 + len;
            if end > dtd { break; }
            let body = &x[i + 1..end];
            match tag {
                1 => if body.len() >= 3 { self.audio = true; },
                2 => for &v in body {
                    let vic = if (129..=192).contains(&v) { v & 0x7f } else { v };
                    let word = (vic >> 6) as usize;
                    let mask = 1u64 << (vic & 63);
                    if (seen_vics[word] & mask) != 0 { continue; }
                    seen_vics[word] |= mask;
                    if let Some(m) = cta_vic(vic) { self.push_dedup(m, mode_bloom); }
                },
                3 if body.len() >= 3 => {
                    let oui = body[0] as u32 | (body[1] as u32) << 8 | (body[2] as u32) << 16;
                    if oui == 0x000C03 {
                        self.hdmi = true;
                        self.hdmi_rgb_max_bpc = self.hdmi_rgb_max_bpc.max(8);
                        let deep = body.get(5).copied().unwrap_or(0);
                        for (bit, bpc) in [(4, 10), (5, 12), (6, 16)] {
                            if deep & (1 << bit) != 0 { self.hdmi_rgb_max_bpc = self.hdmi_rgb_max_bpc.max(bpc); }
                        }
                        if deep & (1 << 3) != 0 {
                            self.hdmi_y444_max_bpc = self.hdmi_y444_max_bpc.max(self.hdmi_rgb_max_bpc);
                        }
                        if let Some(&rate) = body.get(6).filter(|&&rate| rate != 0) {
                            self.max_tmds_clock_khz = Some(u32::from(rate) * 5_000);
                        }
                    } else if oui == 0xC45DD8 && body.len() >= 7 {
                        self.hdmi = true;
                        self.hdmi_forum = Some(forum_caps(body));
                        let rate = u32::from(body[4]) * 5_000;
                        if rate > 340_000 { *forum_tmds_clock_khz = Some(rate); }
                    }
                }
                7 if !body.is_empty() => {
                    match body[0] {
                        0x06 if body.len() >= 3 => {
                            self.hdr_static_metadata = Some(HdrStaticMetadata {
                                eotf_mask: body[1] & 0x0f,
                                metadata_type_mask: body[2] & 1,
                                desired_content_max_luminance: body.get(3).copied(),
                                desired_content_max_frame_average_luminance: body.get(4).copied(),
                                desired_content_min_luminance: body.get(5).copied(),
                            });
                        }
                        // HDMI Forum extended sink capability block (HF-SCDB) puts
                        // Max_TMDS_Character_Rate at the same payload offset as HF-VSDB.
                        0x79 if body.len() >= 7 => {
                            let rate = u32::from(body[4]) * 5_000;
                            if rate > 340_000 { *forum_tmds_clock_khz = Some(rate); }
                            self.hdmi = true;
                            self.hdmi_forum = Some(forum_caps(body));
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            i = end;
        }
        if dtd >= 4 {
            let mut o = dtd;
            while o + 18 <= 127 {
                let slot = &x[o..o + 18];
                if slot[0] == 0 && slot[1] == 0 { break; }
                if let Some((m, _, _)) = detailed(slot) { self.push_dedup(m, mode_bloom); }
                o += 18;
            }
        }
    }

    fn displayid(&mut self, x: &[u8; BLOCK], mode_bloom: &mut [u64; 4]) {
        let end = 5usize + x[2] as usize;
        if end >= 127 { return; }
        if sum_mod256_slice(&x[1..=end]) != 0 { return; }
        let mut i = 5usize;
        while i + 3 <= end {
            let tag = x[i];
            let len = x[i + 2] as usize;
            let body_end = i + 3 + len;
            if body_end > end { break; }
            if tag == 0x03 || tag == 0x22 {
                let clock_mul = if tag == 0x03 { 10u32 } else { 1u32 };
                for d in x[i + 3..body_end].chunks_exact(20) {
                    if let Some(m) = displayid_timing(d, clock_mul) {
                        self.push_dedup(m, mode_bloom);
                    }
                }
            }
            i = body_end;
        }
    }

    pub fn preferred(&self) -> Option<Mode> {
        self.modes.iter().copied().find(|m| m.preferred()).or_else(|| self.modes.first().copied())
    }
    pub fn vendor_str(&self) -> &str {
        if self.vendor.iter().all(|b| b.is_ascii_graphic()) {
            core::str::from_utf8(&self.vendor).unwrap_or("???")
        } else {
            "???"
        }
    }
}

fn forum_caps(body: &[u8]) -> HdmiForumCaps {
    // Linux DRM v7.4 drm_parse_hdmi_forum_scds(): body[4..] correspond to
    // hf_scds[5..] after the CTA data-block header. Short blocks advertise
    // only the fields actually present.
    let max_tmds = body.get(4).copied().unwrap_or(0);
    let flags = body.get(5).copied().unwrap_or(0);
    let scdc = flags & 0x80 != 0;
    let vrr_min = body.get(8).map(|byte| byte & 0x3f);
    let vrr_max = body.get(9).map(|low| u16::from(*low) | (u16::from(body[8] & 0xc0) << 2));
    HdmiForumCaps {
        scdc,
        scrambling: scdc && max_tmds != 0,
        scramble_low_rates: scdc && max_tmds != 0 && flags & 0x08 != 0,
        max_frl_rate_code: body.get(6).copied().unwrap_or(0) >> 4,
        allm: body.get(7).is_some_and(|byte| byte & 0x02 != 0),
        vrr_min_hz: vrr_min,
        vrr_max_hz: vrr_max,
        vrr_supported: vrr_min.is_some_and(|min| min > 0 && min <= 48)
            && vrr_max.is_none_or(|max| max == 0 || max >= 100),
        y420_max_bpc: if body.get(6).is_some_and(|byte| byte & 4 != 0) { 16 }
            else if body.get(6).is_some_and(|byte| byte & 2 != 0) { 12 }
            else if body.get(6).is_some_and(|byte| byte & 1 != 0) { 10 }
            else { 8 },
    }
}

/// A detailed timing descriptor: the mode and its image size in millimetres.
#[inline]
pub fn detailed(d: &[u8]) -> Option<(Mode, u16, u16)> {
    if d.len() < 18 { return None; }
    let clock = u16::from_le_bytes([d[0], d[1]]) as u32 * 10;
    if clock == 0 { return None; }
    let ha = d[2] as u16 | ((d[4] >> 4) as u16) << 8;
    let hb = d[3] as u16 | ((d[4] & 0xf) as u16) << 8;
    let va = d[5] as u16 | ((d[7] >> 4) as u16) << 8;
    let vb = d[6] as u16 | ((d[7] & 0xf) as u16) << 8;
    let hso = d[8] as u16 | (((d[11] >> 6) & 3) as u16) << 8;
    let hsw = d[9] as u16 | (((d[11] >> 4) & 3) as u16) << 8;
    let vso = (d[10] >> 4) as u16 | (((d[11] >> 2) & 3) as u16) << 4;
    let vsw = (d[10] & 0xf) as u16 | ((d[11] & 3) as u16) << 4;
    let wmm = d[12] as u16 | ((d[14] >> 4) as u16) << 8;
    let hmm = d[13] as u16 | ((d[14] & 0xf) as u16) << 8;
    let mut flags = 0;
    if d[17] & 0x80 != 0 { flags |= FLAG_INTERLACED; }
    if (d[17] >> 3) & 3 == 3 {
        if d[17] & 4 != 0 { flags |= FLAG_VSYNC_POSITIVE; }
        if d[17] & 2 != 0 { flags |= FLAG_HSYNC_POSITIVE; }
    }
    let hsync_start = ha.checked_add(hso)?;
    let hsync_end = hsync_start.checked_add(hsw)?;
    let htotal = ha.checked_add(hb)?;
    let vsync_start = va.checked_add(vso)?;
    let vsync_end = vsync_start.checked_add(vsw)?;
    let vtotal = va.checked_add(vb)?;
    let m = Mode::new(clock, [ha, hsync_start, hsync_end, htotal], [va, vsync_start, vsync_end, vtotal], flags);
    if !m.valid() { return None; }
    Some((m, wmm, hmm))
}

/// Decode a 20-byte DisplayID Type I (`clock_mul = 10`) or Type VII (`clock_mul = 1`)
/// detailed timing descriptor.
#[inline]
pub(crate) fn displayid_timing(d: &[u8], clock_mul: u32) -> Option<Mode> {
    if d.len() < 20 { return None; }
    let raw_clk = (d[0] as u32) | ((d[1] as u32) << 8) | ((d[2] as u32) << 16);
    let clock = raw_clk.checked_add(1)?.checked_mul(clock_mul)?;
    let ha = u32::from(u16::from_le_bytes([d[4], d[5]])) + 1;
    let hb = u32::from(u16::from_le_bytes([d[6], d[7]])) + 1;
    let hso = u32::from(u16::from_le_bytes([d[8], d[9]]) & 0x7fff) + 1;
    let hsw = u32::from(u16::from_le_bytes([d[10], d[11]])) + 1;
    let va = u32::from(u16::from_le_bytes([d[12], d[13]])) + 1;
    let vb = u32::from(u16::from_le_bytes([d[14], d[15]])) + 1;
    let vso = u32::from(u16::from_le_bytes([d[16], d[17]]) & 0x7fff) + 1;
    let vsw = u32::from(u16::from_le_bytes([d[18], d[19]])) + 1;
    if hso.checked_add(hsw)? > hb || vso.checked_add(vsw)? > vb { return None; }
    let htotal = u16::try_from(ha.checked_add(hb)?).ok()?;
    let vtotal = u16::try_from(va.checked_add(vb)?).ok()?;
    let mut flags = 0u8;
    if d[3] & 0x10 != 0 { flags |= FLAG_INTERLACED; }
    if d[3] & 0x80 != 0 { flags |= FLAG_PREFERRED; }
    if d[9] & 0x80 != 0 { flags |= FLAG_HSYNC_POSITIVE; }
    if d[17] & 0x80 != 0 { flags |= FLAG_VSYNC_POSITIVE; }
    let m = Mode::new(
        clock,
        [ha as u16, (ha + hso) as u16, (ha + hso + hsw) as u16, htotal],
        [va as u16, (va + vso) as u16, (va + vso + vsw) as u16, vtotal],
        flags,
    );
    m.valid().then_some(m)
}

#[inline]
pub(crate) fn parse_ascii_desc(b: &[u8]) -> String {
    // EDID text descriptors are 13 bytes; filter & trim on the stack so we allocate at most once.
    let mut buf = [0u8; 13];
    let mut n = 0usize;
    for &c in b.iter().take(13) {
        if c == 0x0a || c == 0 { break; }
        if (0x20..0x7f).contains(&c) {
            buf[n] = c;
            n += 1;
        }
    }
    while n > 0 && buf[n - 1] == b' ' {
        n -= 1;
    }
    if n == 0 {
        return String::new();
    }
    // All bytes in buf[..n] were verified to be ASCII 0x20..0x7f.
    String::from(core::str::from_utf8(&buf[..n]).unwrap_or(""))
}

#[inline]
fn text(b: &[u8]) -> String {
    parse_ascii_desc(b)
}
