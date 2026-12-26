// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Display timings: one [`Mode`] is everything a CRTC needs to scan a picture out.

/// Sync polarity and scan flags.
pub const FLAG_HSYNC_POSITIVE: u8 = 1 << 0;
pub const FLAG_VSYNC_POSITIVE: u8 = 1 << 1;
pub const FLAG_INTERLACED: u8 = 1 << 2;
/// The monitor names this its preferred (native) mode.
pub const FLAG_PREFERRED: u8 = 1 << 3;

/// One video timing. Horizontal values in pixels, vertical in lines, clock in kHz.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Mode {
    pub clock_khz: u32,
    pub hdisplay: u16,
    pub hsync_start: u16,
    pub hsync_end: u16,
    pub htotal: u16,
    pub vdisplay: u16,
    pub vsync_start: u16,
    pub vsync_end: u16,
    pub vtotal: u16,
    pub flags: u8,
}

impl Mode {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(clock_khz: u32, h: [u16; 4], v: [u16; 4], flags: u8) -> Self {
        Self { clock_khz, hdisplay: h[0], hsync_start: h[1], hsync_end: h[2], htotal: h[3],
            vdisplay: v[0], vsync_start: v[1], vsync_end: v[2], vtotal: v[3], flags }
    }
    /// Timings are ordered and non-empty, so a CRTC can be programmed with them.
    pub fn valid(&self) -> bool {
        self.clock_khz > 0 && self.hdisplay > 0 && self.vdisplay > 0
            && self.hdisplay <= self.hsync_start && self.hsync_start < self.hsync_end && self.hsync_end <= self.htotal
            && self.vdisplay <= self.vsync_start && self.vsync_start < self.vsync_end && self.vsync_end <= self.vtotal
    }
    /// Refresh rate in millihertz (60 Hz = 60_000).
    pub fn refresh_mhz(&self) -> u32 {
        let frame = self.htotal as u64 * self.vtotal as u64;
        if frame == 0 { return 0; }
        let mut r = (self.clock_khz as u128 * 1_000_000) / frame as u128;
        if self.flags & FLAG_INTERLACED != 0 { r = r.saturating_mul(2); }
        r.min(u32::MAX as u128) as u32
    }
    /// Refresh rounded to whole hertz.
    pub fn refresh_hz(&self) -> u32 { ((self.refresh_mhz() as u64 + 500) / 1000) as u32 }
    /// One frame in microseconds: the vsync period a flip waits on.
    pub fn frame_us(&self) -> u32 {
        let r = self.refresh_mhz() as u64;
        if r == 0 { 0 } else { (1_000_000_000 / r) as u32 }
    }
    /// The vertical blanking interval in microseconds.
    pub fn vblank_us(&self) -> u32 {
        if self.clock_khz == 0 { return 0; }
        let lines = self.vtotal.saturating_sub(self.vdisplay) as u128;
        let us = (lines * self.htotal as u128 * 1000) / self.clock_khz as u128;
        us.min(u32::MAX as u128) as u32
    }
    /// Uncompressed pixel bandwidth in kilobits per second (`clock_khz * bpp`).
    pub fn pixel_bandwidth_kbps(&self, bits_per_pixel: u32) -> Option<u64> {
        if !self.valid() || bits_per_pixel == 0 { return None; }
        (self.clock_khz as u64).checked_mul(bits_per_pixel as u64)
    }
    /// Required HDMI TMDS character clock in kHz for RGB / YCbCr 4:4:4 at `bpc`
    /// (8, 10, 12, or 16), rounded up so link limits are never underestimated.
    pub fn hdmi_tmds_clock_khz(&self, bpc: u8) -> Option<u32> {
        if !self.valid() || !matches!(bpc, 8 | 10 | 12 | 16) { return None; }
        let tmds = ((self.clock_khz as u64) * (bpc as u64)).div_ceil(8);
        u32::try_from(tmds).ok()
    }
    /// Exact integer check that this timing fits within an HDMI TMDS clock cap
    /// (`max_tmds_khz`) at the given `bpc` (8, 10, 12, or 16) without rounding error.
    pub fn fits_hdmi_tmds(&self, max_tmds_khz: u32, bpc: u8) -> bool {
        if !self.valid() || max_tmds_khz == 0 || !matches!(bpc, 8 | 10 | 12 | 16) {
            return false;
        }
        (self.clock_khz as u128) * (bpc as u128) <= (max_tmds_khz as u128) * 8
    }
    /// Exact integer check that this timing fits over a DisplayPort 1.x 8b/10b
    /// link (`lanes` in 1, 2, or 4; `link_rate_khz` = 162_000 / 270_000 /
    /// 540_000 / 810_000 symbol kHz; `bpp` = bits per pixel, e.g. 24 or 30).
    pub fn fits_dp_8b10b(&self, lanes: u8, link_rate_khz: u32, bpp: u32) -> bool {
        if !self.valid() || !matches!(lanes, 1 | 2 | 4) || link_rate_khz == 0 || bpp == 0 {
            return false;
        }
        (self.clock_khz as u128) * (bpp as u128)
            <= (lanes as u128) * (link_rate_khz as u128) * 8
    }
    /// Exact integer check that this timing fits over a DisplayPort 2.0/2.1
    /// 128b/132b UHBR link (`lanes` in 1, 2, or 4; `lane_rate_mbps` = 10_000 /
    /// 13_500 / 20_000 Mbps gross per lane; `bpp` = bits per pixel).
    pub fn fits_dp_128b132b(&self, lanes: u8, lane_rate_mbps: u32, bpp: u32) -> bool {
        if !self.valid() || !matches!(lanes, 1 | 2 | 4) || lane_rate_mbps == 0 || bpp == 0 {
            return false;
        }
        (self.clock_khz as u128) * (bpp as u128) * 132
            <= (lanes as u128) * (lane_rate_mbps as u128) * 1_000 * 128
    }
    pub fn preferred(&self) -> bool { self.flags & FLAG_PREFERRED != 0 }
    /// Same picture timing; ignores the preferred flag.
    pub fn same_timing(&self, other: &Mode) -> bool {
        let mask = !FLAG_PREFERRED;
        Mode { flags: self.flags & mask, ..*self } == Mode { flags: other.flags & mask, ..*other }
    }
    /// Build a mode from a measured scanout: totals from the registers, refresh
    /// counted from the frame counter. Used when firmware already lit the panel
    /// and the PLL setup is not decoded.
    pub fn from_measured(h: [u16; 4], v: [u16; 4], flags: u8, refresh_mhz: u32) -> Self {
        let clock = (h[3] as u128 * v[3] as u128 * refresh_mhz as u128) / 1_000_000;
        Self::new(clock.min(u32::MAX as u128) as u32, h, v, flags)
    }
}

/// VESA CVT reduced-blanking (v1) timing for any size and refresh. Used for EDID
/// standard timings and for modes a monitor did not list in full.
pub fn cvt_rb(width: u16, height: u16, refresh_hz: u16) -> Option<Mode> {
    if width < 64 || height < 64 || refresh_hz == 0 { return None; }
    let w = width - width % 8;
    let vsync: u16 = aspect_vsync(w, height);
    let rate = refresh_hz as u64;
    // Picoseconds avoid floating point.
    let field_ps = 1_000_000_000_000u64 / rate;
    let min_vblank_ps = 460_000_000u64;
    if field_ps <= min_vblank_ps { return None; }
    let hperiod_ps = (field_ps - min_vblank_ps) / height as u64;
    if hperiod_ps == 0 { return None; }
    let vbi_u64 = (min_vblank_ps / hperiod_ps + 1).max(3 + vsync as u64 + 6);
    let vbi = u16::try_from(vbi_u64).ok()?;
    let vtotal = height.checked_add(vbi)?;
    let htotal = w.checked_add(160)?;
    let hz = (rate as u128) * (vtotal as u128) * (htotal as u128);
    let clock_khz = u32::try_from((hz / 1000) / 250 * 250).ok()?;
    let mode = Mode::new(
        clock_khz,
        [w, w + 48, w + 80, htotal],
        [height, height + 3, height + 3 + vsync, vtotal],
        FLAG_HSYNC_POSITIVE,
    );
    mode.valid().then_some(mode)
}

fn aspect_vsync(w: u16, h: u16) -> u16 {
    let (w, h) = (w as u32, h as u32);
    if w * 3 == h * 4 { 4 } else if w * 9 == h * 16 { 5 } else if w * 10 == h * 16 { 6 }
    else if w * 4 == h * 5 || w * 9 == h * 15 { 7 } else { 10 }
}

const P: u8 = FLAG_HSYNC_POSITIVE | FLAG_VSYNC_POSITIVE;

/// Established timings from EDID bytes 35..=36 (bit 7 of byte 35 first) that
/// SexOS knows the DMT numbers for. `None` slots are rare legacy modes.
pub const ESTABLISHED: [Option<Mode>; 16] = [
    None, None,
    Some(Mode::new(25_175, [640, 656, 752, 800], [480, 490, 492, 525], 0)),
    None,
    Some(Mode::new(31_500, [640, 664, 704, 832], [480, 489, 492, 520], 0)),
    Some(Mode::new(31_500, [640, 656, 720, 840], [480, 481, 484, 500], 0)),
    None,
    Some(Mode::new(40_000, [800, 840, 968, 1056], [600, 601, 605, 628], P)),
    Some(Mode::new(50_000, [800, 856, 976, 1040], [600, 637, 643, 666], P)),
    Some(Mode::new(49_500, [800, 816, 896, 1056], [600, 601, 604, 625], P)),
    None, None,
    Some(Mode::new(65_000, [1024, 1048, 1184, 1344], [768, 771, 777, 806], 0)),
    Some(Mode::new(75_000, [1024, 1048, 1184, 1328], [768, 771, 777, 806], 0)),
    Some(Mode::new(78_750, [1024, 1040, 1136, 1312], [768, 769, 772, 800], P)),
    Some(Mode::new(135_000, [1280, 1296, 1440, 1688], [1024, 1025, 1028, 1066], P)),
];

const PI: u8 = P | FLAG_INTERLACED;

/// CTA-861-G video identification codes for standard TV, monitor, ultrawide,
/// 4K UHD/DCI, 5K ultrawide, and 8K UHD formats.
pub fn cta_vic(vic: u8) -> Option<Mode> {
    Some(match vic {
        // SD (480p / 576p)
        1 => Mode::new(25_175, [640, 656, 752, 800], [480, 490, 492, 525], 0),
        2 | 3 => Mode::new(27_000, [720, 736, 798, 858], [480, 489, 495, 525], 0),
        17 | 18 => Mode::new(27_000, [720, 732, 796, 864], [576, 581, 586, 625], 0),
        // 720p (16:9 and 64:27)
        60 | 65 => Mode::new(59_400, [1280, 3040, 3080, 3300], [720, 725, 730, 750], P),
        61 | 66 => Mode::new(74_250, [1280, 3700, 3740, 3960], [720, 725, 730, 750], P),
        62 | 67 => Mode::new(74_250, [1280, 3040, 3080, 3300], [720, 725, 730, 750], P),
        108 | 109 => Mode::new(90_000, [1280, 2240, 2280, 2500], [720, 725, 730, 750], P),
        19 | 68 => Mode::new(74_250, [1280, 1720, 1760, 1980], [720, 725, 730, 750], P),
        4 | 69 => Mode::new(74_250, [1280, 1390, 1430, 1650], [720, 725, 730, 750], P),
        41 | 70 => Mode::new(148_500, [1280, 1720, 1760, 1980], [720, 725, 730, 750], P),
        47 | 71 => Mode::new(148_500, [1280, 1390, 1430, 1650], [720, 725, 730, 750], P),
        // 1080i / 1080p (16:9 and 64:27)
        5 => Mode::new(74_250, [1920, 2008, 2052, 2200], [1080, 1084, 1094, 1125], PI),
        20 => Mode::new(74_250, [1920, 2448, 2492, 2640], [1080, 1084, 1094, 1125], PI),
        32 | 72 => Mode::new(74_250, [1920, 2558, 2602, 2750], [1080, 1084, 1089, 1125], P),
        33 | 73 => Mode::new(74_250, [1920, 2448, 2492, 2640], [1080, 1084, 1089, 1125], P),
        34 | 74 => Mode::new(74_250, [1920, 2008, 2052, 2200], [1080, 1084, 1089, 1125], P),
        111 | 112 => Mode::new(148_500, [1920, 2558, 2602, 2750], [1080, 1084, 1089, 1125], P),
        31 | 75 => Mode::new(148_500, [1920, 2448, 2492, 2640], [1080, 1084, 1089, 1125], P),
        16 | 76 => Mode::new(148_500, [1920, 2008, 2052, 2200], [1080, 1084, 1089, 1125], P),
        64 | 77 => Mode::new(297_000, [1920, 2448, 2492, 2640], [1080, 1084, 1089, 1125], P),
        63 | 78 => Mode::new(297_000, [1920, 2008, 2052, 2200], [1080, 1084, 1089, 1125], P),
        // 2560x1080 Ultrawide (64:27)
        86 => Mode::new(99_000, [2560, 3558, 3602, 3750], [1080, 1084, 1089, 1100], P),
        87 => Mode::new(90_000, [2560, 3008, 3052, 3200], [1080, 1084, 1089, 1125], P),
        88 => Mode::new(118_800, [2560, 3328, 3372, 3520], [1080, 1084, 1089, 1125], P),
        113 => Mode::new(198_000, [2560, 3558, 3602, 3750], [1080, 1084, 1089, 1100], P),
        89 => Mode::new(185_625, [2560, 3108, 3152, 3300], [1080, 1084, 1089, 1125], P),
        90 => Mode::new(198_000, [2560, 2808, 2852, 3000], [1080, 1084, 1089, 1100], P),
        91 => Mode::new(371_250, [2560, 2778, 2822, 2970], [1080, 1084, 1089, 1250], P),
        92 => Mode::new(495_000, [2560, 3108, 3152, 3300], [1080, 1084, 1089, 1250], P),
        // 3840x2160 4K UHD (16:9 and 64:27)
        93 | 103 => Mode::new(297_000, [3840, 5116, 5204, 5500], [2160, 2168, 2178, 2250], P),
        94 | 104 => Mode::new(297_000, [3840, 4896, 4984, 5280], [2160, 2168, 2178, 2250], P),
        95 | 105 => Mode::new(297_000, [3840, 4016, 4104, 4400], [2160, 2168, 2178, 2250], P),
        114 | 116 => Mode::new(594_000, [3840, 5116, 5204, 5500], [2160, 2168, 2178, 2250], P),
        96 | 106 => Mode::new(594_000, [3840, 4896, 4984, 5280], [2160, 2168, 2178, 2250], P),
        97 | 107 => Mode::new(594_000, [3840, 4016, 4104, 4400], [2160, 2168, 2178, 2250], P),
        117 | 119 => Mode::new(1_188_000, [3840, 4896, 4984, 5280], [2160, 2168, 2178, 2250], P),
        118 | 120 => Mode::new(1_188_000, [3840, 4016, 4104, 4400], [2160, 2168, 2178, 2250], P),
        // 4096x2160 4K DCI (256:135)
        98 => Mode::new(297_000, [4096, 5116, 5204, 5500], [2160, 2168, 2178, 2250], P),
        99 => Mode::new(297_000, [4096, 5064, 5152, 5280], [2160, 2168, 2178, 2250], P),
        100 => Mode::new(297_000, [4096, 4184, 4272, 4400], [2160, 2168, 2178, 2250], P),
        115 => Mode::new(594_000, [4096, 5116, 5204, 5500], [2160, 2168, 2178, 2250], P),
        101 => Mode::new(594_000, [4096, 5064, 5152, 5280], [2160, 2168, 2178, 2250], P),
        102 => Mode::new(594_000, [4096, 4184, 4272, 4400], [2160, 2168, 2178, 2250], P),
        218 => Mode::new(1_188_000, [4096, 4896, 4984, 5280], [2160, 2168, 2178, 2250], P),
        219 => Mode::new(1_188_000, [4096, 4184, 4272, 4400], [2160, 2168, 2178, 2250], P),
        // 5120x2160 5K Ultrawide (64:27)
        121 => Mode::new(396_000, [5120, 7116, 7204, 7500], [2160, 2168, 2178, 2200], P),
        122 => Mode::new(396_000, [5120, 6816, 6904, 7200], [2160, 2168, 2178, 2200], P),
        123 => Mode::new(396_000, [5120, 5784, 5872, 6000], [2160, 2168, 2178, 2200], P),
        124 => Mode::new(742_500, [5120, 5866, 5954, 6250], [2160, 2168, 2178, 2475], P),
        125 => Mode::new(742_500, [5120, 6216, 6304, 6600], [2160, 2168, 2178, 2250], P),
        126 => Mode::new(742_500, [5120, 5284, 5372, 5500], [2160, 2168, 2178, 2250], P),
        127 => Mode::new(1_485_000, [5120, 6216, 6304, 6600], [2160, 2168, 2178, 2250], P),
        193 => Mode::new(1_485_000, [5120, 5284, 5372, 5500], [2160, 2168, 2178, 2250], P),
        // 7680x4320 8K UHD (16:9 and 64:27)
        194 | 202 => Mode::new(1_188_000, [7680, 10232, 10408, 11000], [4320, 4336, 4356, 4500], P),
        195 | 203 => Mode::new(1_188_000, [7680, 10032, 10208, 10800], [4320, 4336, 4356, 4400], P),
        196 | 204 => Mode::new(1_188_000, [7680, 8232, 8408, 9000], [4320, 4336, 4356, 4400], P),
        197 | 205 => Mode::new(2_376_000, [7680, 10232, 10408, 11000], [4320, 4336, 4356, 4500], P),
        198 | 206 => Mode::new(2_376_000, [7680, 10032, 10208, 10800], [4320, 4336, 4356, 4400], P),
        199 | 207 => Mode::new(2_376_000, [7680, 8232, 8408, 9000], [4320, 4336, 4356, 4400], P),
        200 | 208 => Mode::new(4_752_000, [7680, 9792, 9968, 10560], [4320, 4336, 4356, 4500], P),
        201 | 209 => Mode::new(4_752_000, [7680, 8032, 8208, 8800], [4320, 4336, 4356, 4500], P),
        _ => return None,
    })
}
