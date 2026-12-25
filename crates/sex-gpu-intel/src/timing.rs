// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Panel timings without a heap: EDID detailed timing descriptors (DTDs)
//! decoded into the same value-not-minus-one form the transcoder readout uses,
//! so Display (which has no allocator) can compare what the panel offers with
//! what the pipe runs.

/// One display mode's timings. `h`/`v` = [active, sync start, sync end, total].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Timing {
    pub clock_khz: u32,
    pub h: [u16; 4],
    pub v: [u16; 4],
    /// Bit 0 = positive hsync, bit 1 = positive vsync (as `readout` sets them).
    pub flags: u8,
}

/// Minimum and maximum supported Adaptive-Sync VRR refresh range (Hz).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrrRange {
    pub min_hz: u16,
    pub max_hz: u16,
}

impl VrrRange {
    pub const MIN_SUPPORTED_HZ: u16 = 20;
    pub const MAX_SUPPORTED_HZ: u16 = 1000;

    /// Returns `true` when `[min_hz, max_hz]` is a non-degenerate VRR range within display hardware bounds.
    pub const fn is_valid(&self) -> bool {
        self.min_hz >= Self::MIN_SUPPORTED_HZ
            && self.max_hz <= Self::MAX_SUPPORTED_HZ
            && self.min_hz < self.max_hz
    }

    /// Clamps `hz` into `[min_hz, max_hz]`.
    pub const fn clamp_hz(&self, hz: u16) -> u16 {
        if hz < self.min_hz {
            self.min_hz
        } else if hz > self.max_hz {
            self.max_hz
        } else {
            hz
        }
    }

    /// Clamps a refresh rate in millihertz into `[min_hz * 1000, max_hz * 1000]`.
    pub const fn clamp_mhz(&self, mhz: u32) -> u32 {
        let min = self.min_hz as u32 * 1_000;
        let max = self.max_hz as u32 * 1_000;
        if mhz < min {
            min
        } else if mhz > max {
            max
        } else {
            mhz
        }
    }
}

impl Timing {
    /// Refresh in millihertz.
    pub fn refresh_mhz(&self) -> u32 {
        let total = self.h[3] as u64 * self.v[3] as u64;
        if total == 0 { 0 } else { (self.clock_khz as u64 * 1_000_000 / total) as u32 }
    }
    /// Same raster: every horizontal and vertical count and the sync
    /// polarities match, only the pixel clock may differ. Moving between two
    /// such modes needs no modeset on a DisplayPort link, only new M/N values.
    pub fn same_raster(&self, other: &Timing) -> bool {
        self.h == other.h && self.v == other.v && self.flags == other.flags
    }

    /// Adaptive-Sync VRR total vertical lines (`v[3]`) needed to achieve `target_mhz`
    /// while holding pixel clock and `h[3]` constant. Validates against vsync end
    /// (`v[2]`) and the Gen12 13-bit `VTOTAL` register ceiling (`8191`).
    pub fn vtotal_for_refresh_mhz(&self, target_mhz: u32) -> Option<u16> {
        if self.clock_khz == 0 || self.h[3] == 0 || target_mhz == 0 {
            return None;
        }
        let denom = self.h[3] as u64 * target_mhz as u64;
        let numer = self.clock_khz as u64 * 1_000_000;
        let vtotal = (numer + denom / 2) / denom;
        if vtotal < self.v[2] as u64 || vtotal > 8191 {
            return None;
        }
        Some(vtotal as u16)
    }
}

/// Decodes EDID Display Range Limits (`0xFD`) from the base block's four
/// 18-byte descriptor slots, including EDID 1.4 >255 Hz vertical rate offsets (e.g. 360 Hz).
pub fn edid_vrr_range(edid: &[u8]) -> Option<VrrRange> {
    if edid.len() < 128 {
        return None;
    }
    // VESA E-EDID 1.4+ (version 1, revision >= 4) defines byte 4 rate-offset flags.
    let edid_14 = edid[18] == 1 && edid[19] >= 4;
    for d in edid[54..126].chunks(18) {
        if d.len() == 18 && d[0] == 0 && d[1] == 0 && d[2] == 0 && d[3] == 0xFD {
            // E-EDID 1.4 Section 3.10.3.3: byte 4 bits 1:0 = vertical rate offsets:
            // 00 = none, 01 = reserved, 10 = max +255 Hz, 11 = min & max +255 Hz.
            let (min_off, max_off) = if edid_14 {
                match d[4] & 0x03 {
                    0x00 => (0u16, 0u16),
                    0x01 => continue,
                    0x02 => (0u16, 255u16),
                    0x03 => (255u16, 255u16),
                    _ => unreachable!(),
                }
            } else {
                (0u16, 0u16)
            };
            let range = VrrRange {
                min_hz: d[5] as u16 + min_off,
                max_hz: d[6] as u16 + max_off,
            };
            if range.is_valid() {
                return Some(range);
            }
        }
    }
    None
}

/// Decode one 18-byte EDID detailed timing descriptor. None for the display
/// descriptors (clock 0) that share the slots, and for interlaced timings.
pub fn dtd(d: &[u8]) -> Option<Timing> {
    if d.len() < 18 { return None; }
    let clock = u16::from_le_bytes([d[0], d[1]]) as u32 * 10;
    if clock == 0 { return None; }
    if d[17] & 0x80 != 0 { return None; }
    let ha = d[2] as u16 | ((d[4] >> 4) as u16) << 8;
    let hb = d[3] as u16 | ((d[4] & 0xf) as u16) << 8;
    let va = d[5] as u16 | ((d[7] >> 4) as u16) << 8;
    let vb = d[6] as u16 | ((d[7] & 0xf) as u16) << 8;
    let hso = d[8] as u16 | (((d[11] >> 6) & 3) as u16) << 8;
    let hsw = d[9] as u16 | (((d[11] >> 4) & 3) as u16) << 8;
    let vso = (d[10] >> 4) as u16 | (((d[11] >> 2) & 3) as u16) << 4;
    let vsw = (d[10] & 0xf) as u16 | ((d[11] & 3) as u16) << 4;
    if ha == 0 || va == 0 || hb == 0 || vb == 0 { return None; }
    // Digital separate sync (bits 4:3 = 11) carries the polarities in bits 2 and 1.
    let mut flags = 0;
    if (d[17] >> 3) & 3 == 3 {
        if d[17] & 0x2 != 0 { flags |= 1; }
        if d[17] & 0x4 != 0 { flags |= 2; }
    }
    Some(Timing {
        clock_khz: clock,
        h: [ha, ha + hso, ha + hso + hsw, ha + hb],
        v: [va, va + vso, va + vso + vsw, va + vb],
        flags,
    })
}

/// Every detailed timing an EDID lists: the four base-block slots, then the
/// DTDs of each CTA-861 extension block. High-refresh laptop panels list the
/// fast mode and a 60 Hz mode here, usually on the same raster.
pub fn edid_timings(edid: &[u8], out: &mut [Timing]) -> usize {
    let mut n = 0;
    let mut push = |t: Timing, n: &mut usize| {
        if *n < out.len() && !out[..*n].contains(&t) { out[*n] = t; *n += 1; }
    };
    if edid.len() >= 128 {
        for d in edid[54..126].chunks(18) { if let Some(t) = dtd(d) { push(t, &mut n); } }
    }
    let mut block = 128;
    while block + 128 <= edid.len() {
        let b = &edid[block..block + 128];
        // CTA-861: byte 2 is where the DTDs start (4 = none, 0 = no data at all).
        if b[0] == 0x02 && b[2] >= 4 && (b[2] as usize) < 127 {
            let mut at = b[2] as usize;
            while at + 18 <= 127 {
                match dtd(&b[at..at + 18]) { Some(t) => push(t, &mut n), None => break }
                at += 18;
            }
        }
        block += 128;
    }
    n
}
