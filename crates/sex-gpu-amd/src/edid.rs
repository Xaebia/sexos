// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The sink's preferred mode from its EDID, without a heap (slice A5c).
//!
//! amdgpu takes the mode it lights from DRM: `drm_edid.c` turns the EDID into
//! modes, marking the base block's first detailed timing preferred (always
//! from EDID 1.4, else when feature bit 1 says so) and every DisplayID
//! Type I / Type VII detailed timing whose flags have bit 7 set;
//! `amdgpu_dm_connector.c` then sorts the list with `drm_mode_sort`
//! (preferred first, then larger area, then higher refresh, then higher
//! clock) and takes the first preferred one as the native mode. A
//! 2560x1600 @ 165 Hz panel needs 738.71 MHz, past the 655.35 MHz a base-block
//! detailed timing can hold, so its EDID carries that mode in a DisplayID
//! extension, which is why the extension is read here too.
//!
//! `sex-kms` has a full EDID parser, but it needs `alloc` and this crate's
//! register code must build without one, so this module reads only the
//! detailed timings. The EDID comes from [`crate::aux::read_edid`] (eDP and DP,
//! I2C over AUX, base block plus one extension). HDMI's DDC through the DC_I2C
//! engine is not written yet.

use crate::cmdtable::Depth;
use crate::modeset::Timing;

pub const BLOCK: usize = 128;
pub const HEADER: [u8; 8] = [0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00];
/// Offsets of the four 18-byte descriptors in the base block.
pub const DESCRIPTORS: [usize; 4] = [0x36, 0x48, 0x5A, 0x6C];
/// DISPLAYID_EXT, DATA_BLOCK_TYPE_1_DETAILED_TIMING, DATA_BLOCK_2_TYPE_7_DETAILED_TIMING.
pub const DISPLAYID_EXT: u8 = 0x70;
pub const DISPLAYID_TYPE_1: u8 = 0x03;
pub const DISPLAYID_TYPE_7: u8 = 0x22;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdidError { Short, Header, Checksum, NoDetailedTiming, Interlaced }

/// Sum of the 128 bytes is 0 mod 256.
pub fn checksum_ok(block: &[u8]) -> bool {
    block.len() >= BLOCK && block[..BLOCK].iter().fold(0u8, |a, &b| a.wrapping_add(b)) == 0
}

/// Where a timing came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source { BaseBlock, DisplayIdType1, DisplayIdType7 }

/// A detailed timing, as the modeset wants it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Detailed {
    pub timing: Timing,
    pub interlaced: bool,
    pub preferred: bool,
    pub source: Source,
    pub width_mm: u16,
    pub height_mm: u16,
    /// The colour depth an EDID 1.4 digital input declares (6..16), if any.
    pub panel_bpc: Option<u8>,
}

/// The stream depth amdgpu uses: the connector's "max bpc" starts at 8
/// (`amdgpu_dm_connector_funcs_reset`), and DC lowers it to what the panel has.
fn stream_depth(panel_bpc: Option<u8>) -> Depth { if panel_bpc == Some(6) { Depth::Bpc6 } else { Depth::Bpc8 } }

/// Decode one 18-byte base-block descriptor (E-EDID 1.4 section 3.10.2);
/// None for a display descriptor (clock 0).
pub fn detailed(d: &[u8]) -> Option<Detailed> {
    if d.len() < 18 { return None; }
    let clock_10khz = u16::from_le_bytes([d[0], d[1]]) as u32;
    if clock_10khz == 0 { return None; }
    let hi = |b: u8, shift: u8, bits: u8| ((b >> shift) & ((1u8 << bits) - 1)) as u32;
    let h_active = d[2] as u32 | hi(d[4], 4, 4) << 8;
    let h_blank = d[3] as u32 | hi(d[4], 0, 4) << 8;
    let v_active = d[5] as u32 | hi(d[7], 4, 4) << 8;
    let v_blank = d[6] as u32 | hi(d[7], 0, 4) << 8;
    let h_front = d[8] as u32 | hi(d[11], 6, 2) << 8;
    let h_sync = d[9] as u32 | hi(d[11], 4, 2) << 8;
    let v_front = (d[10] >> 4) as u32 | hi(d[11], 2, 2) << 4;
    let v_sync = (d[10] & 0xF) as u32 | hi(d[11], 0, 2) << 4;
    let flags = d[17];
    // Digital separate sync (bits 4:3 = 11): bit 2 vsync +, bit 1 hsync +.
    let separate = (flags >> 3) & 3 == 3;
    let timing = Timing {
        pixel_khz: clock_10khz * 10,
        h_active, h_front, h_sync, h_back: h_blank.checked_sub(h_front + h_sync)?,
        v_active, v_front, v_sync, v_back: v_blank.checked_sub(v_front + v_sync)?,
        hsync_positive: separate && flags & 2 != 0,
        vsync_positive: separate && flags & 4 != 0,
        depth: Depth::Bpc8,
    };
    Some(Detailed { timing, interlaced: flags & 0x80 != 0, preferred: false, source: Source::BaseBlock,
        width_mm: (d[12] as u32 | hi(d[14], 4, 4) << 8) as u16, height_mm: (d[13] as u32 | hi(d[14], 0, 4) << 8) as u16,
        panel_bpc: None })
}

/// Decode one 20-byte DisplayID Type I / Type VII detailed timing
/// (`drm_mode_displayid_detailed`): every field is stored minus one, the
/// clock is in kHz for Type VII and 10 kHz for Type I, bit 15 of the sync
/// offsets is the polarity, flags bit 7 is "preferred".
pub fn displayid_detailed(t: &[u8], type7: bool) -> Option<Detailed> {
    if t.len() < 20 { return None; }
    let w = |i: usize| u16::from_le_bytes([t[i], t[i + 1]]) as u32;
    let clock = (t[0] as u32 | (t[1] as u32) << 8 | (t[2] as u32) << 16) + 1;
    let (h_active, h_blank, h_front, h_sync) = (w(4) + 1, w(6) + 1, (w(8) & 0x7FFF) + 1, w(10) + 1);
    let (v_active, v_blank, v_front, v_sync) = (w(12) + 1, w(14) + 1, (w(16) & 0x7FFF) + 1, w(18) + 1);
    let timing = Timing {
        pixel_khz: if type7 { clock } else { clock * 10 },
        h_active, h_front, h_sync, h_back: h_blank.checked_sub(h_front + h_sync)?,
        v_active, v_front, v_sync, v_back: v_blank.checked_sub(v_front + v_sync)?,
        hsync_positive: w(8) & 0x8000 != 0, vsync_positive: w(16) & 0x8000 != 0,
        depth: Depth::Bpc8,
    };
    Some(Detailed { timing, interlaced: false, preferred: t[3] & 0x80 != 0,
        source: if type7 { Source::DisplayIdType7 } else { Source::DisplayIdType1 }, width_mm: 0, height_mm: 0, panel_bpc: None })
}

/// `drm_mode_vrefresh`: clock x 1000 / (htotal x vtotal), rounded to nearest.
pub fn vrefresh(t: &Timing) -> u32 {
    let den = t.h_total() as u64 * t.v_total() as u64;
    if den == 0 { 0 } else { ((t.pixel_khz as u64 * 1000 + den / 2) / den) as u32 }
}

/// `drm_mode_compare` < 0: `a` sorts before `b`.
fn better(a: &Detailed, b: &Detailed) -> bool {
    let key = |d: &Detailed| (d.preferred, d.timing.h_active * d.timing.v_active, vrefresh(&d.timing), d.timing.pixel_khz);
    key(a) > key(b)
}

/// Every detailed timing, base block first, then DisplayID blocks, in EDID order.
pub fn for_each_detailed(edid: &[u8], mut f: impl FnMut(Detailed)) -> Result<(), EdidError> {
    if edid.len() < BLOCK { return Err(EdidError::Short); }
    if edid[..8] != HEADER { return Err(EdidError::Header); }
    if !checksum_ok(edid) { return Err(EdidError::Checksum); }
    let v14 = edid[0x12] == 1 && edid[0x13] >= 4;
    let first_preferred = v14 || edid[0x18] & 0x02 != 0;
    let panel_bpc = if v14 && edid[0x14] & 0x80 != 0 {
        match (edid[0x14] >> 4) & 7 { 1 => Some(6), 2 => Some(8), 3 => Some(10), 4 => Some(12), 5 => Some(14), 6 => Some(16), _ => None }
    } else { None };
    for (i, &o) in DESCRIPTORS.iter().enumerate() {
        if let Some(mut d) = detailed(&edid[o..o + 18]) {
            d.preferred = i == 0 && first_preferred;
            d.panel_bpc = panel_bpc;
            d.timing.depth = stream_depth(panel_bpc);
            f(d);
        }
    }
    // DisplayID sections in extension blocks (drm_displayid.c iteration).
    let count = (edid[0x7E] as usize).min(edid.len() / BLOCK - 1);
    for e in 1..=count {
        let ext = &edid[e * BLOCK..(e + 1) * BLOCK];
        if ext[0] != DISPLAYID_EXT || !checksum_ok(ext) { continue; }
        let end = 1 + 4 + ext[2] as usize;
        if end + 1 > BLOCK - 1 { continue; }
        if ext[1..=end].iter().fold(0u8, |a, &b| a.wrapping_add(b)) != 0 { continue; }
        let mut idx = 5;
        while idx + 3 <= end && idx + 3 + ext[idx + 2] as usize <= end {
            let (tag, len) = (ext[idx], ext[idx + 2] as usize);
            if tag == DISPLAYID_TYPE_1 || tag == DISPLAYID_TYPE_7 {
                for t in ext[idx + 3..idx + 3 + len].chunks_exact(20) {
                    if let Some(mut d) = displayid_detailed(t, tag == DISPLAYID_TYPE_7) {
                        d.panel_bpc = panel_bpc;
                        d.timing.depth = stream_depth(panel_bpc);
                        f(d);
                    }
                }
            }
            idx += 3 + len;
        }
    }
    Ok(())
}

/// The mode amdgpu would light: the first of the sorted detailed timings.
pub fn preferred(edid: &[u8]) -> Result<Detailed, EdidError> {
    let mut best: Option<Detailed> = None;
    for_each_detailed(edid, |d| if best.as_ref().is_none_or(|b| better(&d, b)) { best = Some(d) })?;
    let d = best.ok_or(EdidError::NoDetailedTiming)?;
    if d.interlaced { return Err(EdidError::Interlaced); }
    Ok(d)
}
