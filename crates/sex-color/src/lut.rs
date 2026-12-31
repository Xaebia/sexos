//! 1D and 3D `.cube` LUT parsing, Hald CLUT decoding (`sex_image`),
//! and trilinear / exact 6-tetrahedra tetrahedral interpolation.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use libm::roundf;
use sex_image::Image;

use crate::frame::{LinearFrame, RgbaF32};

const MAX_LUT_1D_SIZE: usize = 65_536;
const MAX_LUT_3D_SIZE: usize = 256;

/// 3D LUT interpolation algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InterpMode {
    /// Standard 8-corner trilinear interpolation.
    Trilinear,
    /// Exact 6-tetrahedra simplex interpolation (neutral-axis exact, ideal for skin tones & HDR).
    Tetrahedral,
}

/// Errors produced when parsing, validating, or converting LUTs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutError {
    /// Neither `LUT_1D_SIZE` nor `LUT_3D_SIZE` was found.
    MissingSize,
    /// Both `LUT_1D_SIZE` and `LUT_3D_SIZE` were specified in one file.
    ConflictingDimensions,
    /// LUT size is below 2 or exceeds supported bounds.
    InvalidSize,
    /// `DOMAIN_MIN` or `DOMAIN_MAX` is malformed or `min >= max`.
    InvalidDomain,
    /// Expected a 1D LUT but found 3D (or vice versa).
    WrongDimension,
    /// Data row count does not match `size` (1D) or `size^3` (3D).
    EntryCountMismatch,
    /// Failed to parse a header directive or float value, or encountered non-finite data.
    ParseError,
    /// Image dimensions are not a valid cubic Hald CLUT (`width == height == L^3`, `L >= 2`).
    InvalidHaldImage,
}

/// Parsed Adobe `.cube` LUT (either 1D or 3D).
#[derive(Clone, Debug, PartialEq)]
pub enum CubeLut {
    Lut1D(Lut1D),
    Lut3D(Lut3D),
}

impl CubeLut {
    /// Parses a standard Adobe `.cube` LUT (1D or 3D).
    pub fn parse(src: &str) -> Result<Self, LutError> {
        parse_cube_internal(src)
    }
}

#[inline(always)]
fn domain_scales(min: [f32; 3], max: [f32; 3], max_idx: f32) -> [f32; 3] {
    let s0 = max[0] - min[0];
    let s1 = max[1] - min[1];
    let s2 = max[2] - min[2];
    [
        if s0 > 1e-12 { max_idx / s0 } else { 0.0 },
        if s1 > 1e-12 { max_idx / s1 } else { 0.0 },
        if s2 > 1e-12 { max_idx / s2 } else { 0.0 },
    ]
}

#[inline(always)]
fn eval_1d_channel(
    v: f32,
    min: f32,
    scale: f32,
    max_idx: f32,
    last: usize,
    table: &[[f32; 3]],
    ch: usize,
) -> f32 {
    let x = if v.is_finite() { v } else { 0.0 };
    let pos = ((x - min) * scale).max(0.0).min(max_idx);
    let i0 = (pos as usize).min(last);
    let i1 = (i0 + 1).min(last);
    let f = pos - i0 as f32;
    let a = table[i0][ch];
    let b = table[i1][ch];
    a + (b - a) * f
}

/// 1D per-channel lookup table (`size` RGB triplets across `[domain_min, domain_max]`).
#[derive(Clone, Debug, PartialEq)]
pub struct Lut1D {
    pub title: Option<String>,
    pub size: usize,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub table: Vec<[f32; 3]>,
}

impl Lut1D {
    /// Creates an identity 1D LUT of `size` entries over `[0.0, 1.0]`.
    pub fn identity(size: usize) -> Result<Self, LutError> {
        if !(2..=MAX_LUT_1D_SIZE).contains(&size) {
            return Err(LutError::InvalidSize);
        }
        let denom = (size - 1) as f32;
        let mut table = Vec::with_capacity(size);
        for i in 0..size {
            let v = i as f32 / denom;
            table.push([v, v, v]);
        }
        Ok(Self {
            title: None,
            size,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
            table,
        })
    }

    /// Parses a 1D `.cube` LUT string.
    pub fn parse_cube(src: &str) -> Result<Self, LutError> {
        match parse_cube_internal(src)? {
            CubeLut::Lut1D(lut) => Ok(lut),
            CubeLut::Lut3D(_) => Err(LutError::WrongDimension),
        }
    }

    /// Evaluates the 1D LUT using piecewise linear interpolation per channel.
    #[inline]
    pub fn eval(&self, rgb: [f32; 3]) -> [f32; 3] {
        let last = self.size - 1;
        let max_idx = last as f32;
        let scale = domain_scales(self.domain_min, self.domain_max, max_idx);
        let table = &self.table[..self.size];
        [
            eval_1d_channel(rgb[0], self.domain_min[0], scale[0], max_idx, last, table, 0),
            eval_1d_channel(rgb[1], self.domain_min[1], scale[1], max_idx, last, table, 1),
            eval_1d_channel(rgb[2], self.domain_min[2], scale[2], max_idx, last, table, 2),
        ]
    }

    /// Applies this 1D LUT in place to every pixel in `frame` (preserving alpha).
    pub fn apply_frame(&self, frame: &mut LinearFrame) {
        if self.size < 2 || self.table.len() < self.size {
            return;
        }
        let last = self.size - 1;
        let max_idx = last as f32;
        let min0 = self.domain_min[0];
        let min1 = self.domain_min[1];
        let min2 = self.domain_min[2];
        let [s0, s1, s2] = domain_scales(self.domain_min, self.domain_max, max_idx);
        let table = &self.table[..self.size];

        for px in &mut frame.pixels {
            let r = eval_1d_channel(px.0[0], min0, s0, max_idx, last, table, 0);
            let g = eval_1d_channel(px.0[1], min1, s1, max_idx, last, table, 1);
            let b = eval_1d_channel(px.0[2], min2, s2, max_idx, last, table, 2);
            *px = RgbaF32::from_rgb([r, g, b], px.0[3]);
        }
    }

    /// Serializes this 1D LUT to Adobe `.cube` format.
    pub fn to_cube(&self) -> String {
        let mut out = String::new();
        if let Some(title) = &self.title {
            out.push_str(&format!("TITLE \"{title}\"\n"));
        }
        out.push_str(&format!("LUT_1D_SIZE {}\n", self.size));
        out.push_str(&format!(
            "DOMAIN_MIN {:.6} {:.6} {:.6}\n",
            self.domain_min[0], self.domain_min[1], self.domain_min[2]
        ));
        out.push_str(&format!(
            "DOMAIN_MAX {:.6} {:.6} {:.6}\n",
            self.domain_max[0], self.domain_max[1], self.domain_max[2]
        ));
        for &[r, g, b] in &self.table {
            out.push_str(&format!("{r:.6} {g:.6} {b:.6}\n"));
        }
        out
    }
}

#[derive(Clone, Copy)]
struct PreparedLut3D<'a> {
    table: &'a [[f32; 3]],
    stride_g: usize,
    stride_b: usize,
    cell_span: usize,
    off_c111: usize,
    max_lo: usize,
    max_idx: f32,
    min: [f32; 3],
    scale: [f32; 3],
}

impl<'a> PreparedLut3D<'a> {
    #[inline]
    fn new(lut: &'a Lut3D) -> Option<Self> {
        let size = lut.size;
        if size < 2 {
            return None;
        }
        let stride_g = size;
        let stride_b = size.checked_mul(size)?;
        let cube_len = stride_b.checked_mul(size)?;
        if lut.table.len() < cube_len {
            return None;
        }
        let max_idx = (size - 1) as f32;
        let off_c111 = stride_b + stride_g + 1;
        Some(Self {
            table: &lut.table[..cube_len],
            stride_g,
            stride_b,
            cell_span: off_c111 + 1,
            off_c111,
            max_lo: size - 2,
            max_idx,
            min: lut.domain_min,
            scale: domain_scales(lut.domain_min, lut.domain_max, max_idx),
        })
    }

    #[inline(always)]
    fn coords(&self, rgb: [f32; 3]) -> (usize, f32, f32, f32) {
        let r = if rgb[0].is_finite() { rgb[0] } else { 0.0 };
        let g = if rgb[1].is_finite() { rgb[1] } else { 0.0 };
        let b = if rgb[2].is_finite() { rgb[2] } else { 0.0 };

        let pr = ((r - self.min[0]) * self.scale[0]).max(0.0).min(self.max_idx);
        let pg = ((g - self.min[1]) * self.scale[1]).max(0.0).min(self.max_idx);
        let pb = ((b - self.min[2]) * self.scale[2]).max(0.0).min(self.max_idx);

        let r0 = (pr as usize).min(self.max_lo);
        let g0 = (pg as usize).min(self.max_lo);
        let b0 = (pb as usize).min(self.max_lo);

        let fr = pr - r0 as f32;
        let fg = pg - g0 as f32;
        let fb = pb - b0 as f32;

        let base = b0 * self.stride_b + g0 * self.stride_g + r0;
        (base, fr, fg, fb)
    }

    #[inline(always)]
    fn eval_trilinear(&self, rgb: [f32; 3]) -> [f32; 3] {
        let (base, fr, fg, fb) = self.coords(rgb);
        let sg = self.stride_g;
        let sb = self.stride_b;
        let cell = &self.table[base..base + self.cell_span];

        let c000 = cell[0];
        let c100 = cell[1];
        let c010 = cell[sg];
        let c110 = cell[sg + 1];
        let c001 = cell[sb];
        let c101 = cell[sb + 1];
        let c011 = cell[sb + sg];
        let c111 = cell[self.off_c111];

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let c00 = c000[c] + (c100[c] - c000[c]) * fr;
            let c10 = c010[c] + (c110[c] - c010[c]) * fr;
            let c01 = c001[c] + (c101[c] - c001[c]) * fr;
            let c11 = c011[c] + (c111[c] - c011[c]) * fr;
            let c0 = c00 + (c10 - c00) * fg;
            let c1 = c01 + (c11 - c01) * fg;
            out[c] = c0 + (c1 - c0) * fb;
        }
        out
    }

    #[inline(always)]
    fn eval_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        let (base, fr, fg, fb) = self.coords(rgb);
        let cell = &self.table[base..base + self.cell_span];
        let c000 = cell[0];
        let c111 = cell[self.off_c111];

        // Branchless 3-element sorting network over (frac, stride) pairs:
        // produces a >= b >= c with intermediate vertices at cell[da] and cell[da + db].
        let (mut a, mut da) = (fr, 1usize);
        let (mut b, mut db) = (fg, self.stride_g);
        let (mut c, mut dc) = (fb, self.stride_b);
        if a < b {
            core::mem::swap(&mut a, &mut b);
            core::mem::swap(&mut da, &mut db);
        }
        if b < c {
            core::mem::swap(&mut b, &mut c);
            core::mem::swap(&mut db, &mut dc);
        }
        if a < b {
            core::mem::swap(&mut a, &mut b);
            core::mem::swap(&mut da, &mut db);
        }

        let v1 = cell[da.min(self.off_c111)];
        let v2 = cell[(da + db).min(self.off_c111)];
        let w0 = 1.0 - a;
        let w1 = a - b;
        let w2 = b - c;
        let w3 = c;

        [
            w0 * c000[0] + w1 * v1[0] + w2 * v2[0] + w3 * c111[0],
            w0 * c000[1] + w1 * v1[1] + w2 * v2[1] + w3 * c111[1],
            w0 * c000[2] + w1 * v1[2] + w2 * v2[2] + w3 * c111[2],
        ]
    }
}

/// 3D RGB lookup table (`size^3` entries, R fastest, then G, then B slowest).
#[derive(Clone, Debug, PartialEq)]
pub struct Lut3D {
    pub title: Option<String>,
    pub size: usize,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub table: Vec<[f32; 3]>,
}

impl Lut3D {
    /// Creates an identity 3D LUT of `size x size x size` over `[0.0, 1.0]^3`.
    pub fn identity(size: usize) -> Result<Self, LutError> {
        if !(2..=MAX_LUT_3D_SIZE).contains(&size) {
            return Err(LutError::InvalidSize);
        }
        let denom = (size - 1) as f32;
        let mut table = Vec::with_capacity(size * size * size);
        for b in 0..size {
            let bf = b as f32 / denom;
            for g in 0..size {
                let gf = g as f32 / denom;
                for r in 0..size {
                    let rf = r as f32 / denom;
                    table.push([rf, gf, bf]);
                }
            }
        }
        Ok(Self {
            title: None,
            size,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
            table,
        })
    }

    /// Constructs a 3D LUT from an explicit `R`-fastest table of length `size^3`.
    pub fn from_table(
        size: usize,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        table: Vec<[f32; 3]>,
        title: Option<String>,
    ) -> Result<Self, LutError> {
        if !(2..=MAX_LUT_3D_SIZE).contains(&size) {
            return Err(LutError::InvalidSize);
        }
        if !domain_valid(domain_min, domain_max) {
            return Err(LutError::InvalidDomain);
        }
        let expected = size
            .checked_mul(size)
            .and_then(|s| s.checked_mul(size))
            .ok_or(LutError::InvalidSize)?;
        if table.len() != expected {
            return Err(LutError::EntryCountMismatch);
        }
        for &[r, g, b] in &table {
            if !r.is_finite() || !g.is_finite() || !b.is_finite() {
                return Err(LutError::ParseError);
            }
        }
        Ok(Self {
            title,
            size,
            domain_min,
            domain_max,
            table,
        })
    }

    /// Parses a 3D `.cube` LUT string.
    pub fn parse_cube(src: &str) -> Result<Self, LutError> {
        match parse_cube_internal(src)? {
            CubeLut::Lut3D(lut) => Ok(lut),
            CubeLut::Lut1D(_) => Err(LutError::WrongDimension),
        }
    }

    /// Parses a Hald CLUT image (`width == height == L^3`, `L >= 2`, cube size `N = L^2`)
    /// from [`sex_image::Image`].
    pub fn from_hald_image(image: &Image) -> Result<Self, LutError> {
        if image.width == 0 || image.width != image.height {
            return Err(LutError::InvalidHaldImage);
        }
        if image.pixels.len() != image.width.saturating_mul(image.height) {
            return Err(LutError::InvalidHaldImage);
        }
        let level = find_hald_level(image.width).ok_or(LutError::InvalidHaldImage)?;
        let size = level * level;
        if !(2..=MAX_LUT_3D_SIZE).contains(&size) {
            return Err(LutError::InvalidSize);
        }
        let mut table = Vec::with_capacity(image.pixels.len());
        for &px in &image.pixels {
            let r = ((px >> 16) & 0xFF) as f32 / 255.0;
            let g = ((px >> 8) & 0xFF) as f32 / 255.0;
            let b = (px & 0xFF) as f32 / 255.0;
            table.push([r, g, b]);
        }
        Ok(Self {
            title: None,
            size,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
            table,
        })
    }

    /// Exports this 3D LUT to a Hald CLUT [`sex_image::Image`] if `size` is a perfect square (`L^2`).
    pub fn to_hald_image(&self) -> Result<Image, LutError> {
        let level = find_int_sqrt(self.size).ok_or(LutError::InvalidHaldImage)?;
        if level < 2 {
            return Err(LutError::InvalidHaldImage);
        }
        let side = level * level * level;
        let mut pixels = Vec::with_capacity(self.table.len());
        for &[r, g, b] in &self.table {
            let ri = roundf(r.clamp(0.0, 1.0) * 255.0) as u32;
            let gi = roundf(g.clamp(0.0, 1.0) * 255.0) as u32;
            let bi = roundf(b.clamp(0.0, 1.0) * 255.0) as u32;
            pixels.push(0xFF00_0000 | (ri << 16) | (gi << 8) | bi);
        }
        Ok(Image {
            width: side,
            height: side,
            pixels,
        })
    }

    /// Evaluates the 3D LUT using [`InterpMode::Trilinear`] or [`InterpMode::Tetrahedral`].
    #[inline]
    pub fn eval(&self, rgb: [f32; 3], mode: InterpMode) -> [f32; 3] {
        match mode {
            InterpMode::Trilinear => self.eval_trilinear(rgb),
            InterpMode::Tetrahedral => self.eval_tetrahedral(rgb),
        }
    }

    /// Evaluates the 3D LUT with 8-corner trilinear interpolation.
    pub fn eval_trilinear(&self, rgb: [f32; 3]) -> [f32; 3] {
        match PreparedLut3D::new(self) {
            Some(prep) => prep.eval_trilinear(rgb),
            None => [0.0, 0.0, 0.0],
        }
    }

    /// Evaluates the 3D LUT with exact 6-tetrahedra simplex interpolation.
    ///
    /// Partitions each unit cube along the main `(0,0,0) -> (1,1,1)` neutral axis into
    /// 6 non-overlapping tetrahedra, preventing neutral-gray contamination from chromatic corners.
    pub fn eval_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        match PreparedLut3D::new(self) {
            Some(prep) => prep.eval_tetrahedral(rgb),
            None => [0.0, 0.0, 0.0],
        }
    }

    /// Applies this 3D LUT in place across every pixel in `frame` (preserving alpha).
    pub fn apply_frame(&self, frame: &mut LinearFrame, mode: InterpMode) {
        let Some(prep) = PreparedLut3D::new(self) else {
            return;
        };
        match mode {
            InterpMode::Trilinear => {
                for px in &mut frame.pixels {
                    let rgb = prep.eval_trilinear(px.rgb());
                    *px = RgbaF32::from_rgb(rgb, px.0[3]);
                }
            }
            InterpMode::Tetrahedral => {
                for px in &mut frame.pixels {
                    let rgb = prep.eval_tetrahedral(px.rgb());
                    *px = RgbaF32::from_rgb(rgb, px.0[3]);
                }
            }
        }
    }

    /// Serializes this 3D LUT to Adobe `.cube` format (`R` fastest, `B` slowest).
    pub fn to_cube(&self) -> String {
        let mut out = String::new();
        if let Some(title) = &self.title {
            out.push_str(&format!("TITLE \"{title}\"\n"));
        }
        out.push_str(&format!("LUT_3D_SIZE {}\n", self.size));
        out.push_str(&format!(
            "DOMAIN_MIN {:.6} {:.6} {:.6}\n",
            self.domain_min[0], self.domain_min[1], self.domain_min[2]
        ));
        out.push_str(&format!(
            "DOMAIN_MAX {:.6} {:.6} {:.6}\n",
            self.domain_max[0], self.domain_max[1], self.domain_max[2]
        ));
        for &[r, g, b] in &self.table {
            out.push_str(&format!("{r:.6} {g:.6} {b:.6}\n"));
        }
        out
    }
}

fn find_hald_level(side: usize) -> Option<usize> {
    let mut l = 2usize;
    while let Some(cube) = l.checked_mul(l).and_then(|sq| sq.checked_mul(l)) {
        if cube == side {
            return Some(l);
        }
        if cube > side {
            break;
        }
        l += 1;
    }
    None
}

fn find_int_sqrt(n: usize) -> Option<usize> {
    let mut k = 1usize;
    while let Some(sq) = k.checked_mul(k) {
        if sq == n {
            return Some(k);
        }
        if sq > n {
            break;
        }
        k += 1;
    }
    None
}

fn domain_valid(min: [f32; 3], max: [f32; 3]) -> bool {
    for i in 0..3 {
        if !min[i].is_finite() || !max[i].is_finite() || min[i] >= max[i] {
            return false;
        }
    }
    true
}

fn parse_three_floats(rest: &str) -> Result<[f32; 3], LutError> {
    let mut iter = rest.split_whitespace();
    let a = iter.next().ok_or(LutError::ParseError)?.parse::<f32>().map_err(|_| LutError::ParseError)?;
    let b = iter.next().ok_or(LutError::ParseError)?.parse::<f32>().map_err(|_| LutError::ParseError)?;
    let c = iter.next().ok_or(LutError::ParseError)?.parse::<f32>().map_err(|_| LutError::ParseError)?;
    if iter.next().is_some() || !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return Err(LutError::ParseError);
    }
    Ok([a, b, c])
}

fn parse_cube_internal(src: &str) -> Result<CubeLut, LutError> {
    let mut title: Option<String> = None;
    let mut size_1d: Option<usize> = None;
    let mut size_3d: Option<usize> = None;
    let mut domain_min = [0.0f32, 0.0, 0.0];
    let mut domain_max = [1.0f32, 1.0, 1.0];
    let mut table: Vec<[f32; 3]> = Vec::new();

    for raw_line in src.lines() {
        let no_comment = match raw_line.find('#') {
            Some(idx) => &raw_line[..idx],
            None => raw_line,
        };
        let line = no_comment.trim();
        if line.is_empty() {
            continue;
        }

        if let Some(rest) = strip_keyword(line, "TITLE") {
            let trimmed = rest.trim();
            let unquoted = if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
                &trimmed[1..trimmed.len() - 1]
            } else {
                trimmed
            };
            title = Some(unquoted.to_string());
        } else if let Some(rest) = strip_keyword(line, "LUT_1D_SIZE") {
            if size_3d.is_some() {
                return Err(LutError::ConflictingDimensions);
            }
            let n = rest.trim().parse::<usize>().map_err(|_| LutError::InvalidSize)?;
            if !(2..=MAX_LUT_1D_SIZE).contains(&n) {
                return Err(LutError::InvalidSize);
            }
            size_1d = Some(n);
            table.reserve(n);
        } else if let Some(rest) = strip_keyword(line, "LUT_3D_SIZE") {
            if size_1d.is_some() {
                return Err(LutError::ConflictingDimensions);
            }
            let n = rest.trim().parse::<usize>().map_err(|_| LutError::InvalidSize)?;
            if !(2..=MAX_LUT_3D_SIZE).contains(&n) {
                return Err(LutError::InvalidSize);
            }
            size_3d = Some(n);
            table.reserve(n * n * n);
        } else if let Some(rest) = strip_keyword(line, "DOMAIN_MIN") {
            domain_min = parse_three_floats(rest).map_err(|_| LutError::InvalidDomain)?;
        } else if let Some(rest) = strip_keyword(line, "DOMAIN_MAX") {
            domain_max = parse_three_floats(rest).map_err(|_| LutError::InvalidDomain)?;
        } else if let Some(rest) = strip_keyword(line, "LUT_1D_INPUT_RANGE")
            .or_else(|| strip_keyword(line, "LUT_3D_INPUT_RANGE"))
        {
            let mut it = rest.split_whitespace();
            let lo = it.next().ok_or(LutError::InvalidDomain)?.parse::<f32>().map_err(|_| LutError::InvalidDomain)?;
            let hi = it.next().ok_or(LutError::InvalidDomain)?.parse::<f32>().map_err(|_| LutError::InvalidDomain)?;
            if it.next().is_some() || !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(LutError::InvalidDomain);
            }
            domain_min = [lo, lo, lo];
            domain_max = [hi, hi, hi];
        } else {
            let triplet = parse_three_floats(line)?;
            table.push(triplet);
        }
    }

    if !domain_valid(domain_min, domain_max) {
        return Err(LutError::InvalidDomain);
    }

    match (size_1d, size_3d) {
        (Some(n), None) => {
            if table.len() != n {
                return Err(LutError::EntryCountMismatch);
            }
            Ok(CubeLut::Lut1D(Lut1D {
                title,
                size: n,
                domain_min,
                domain_max,
                table,
            }))
        }
        (None, Some(n)) => {
            let expected = n.checked_mul(n).and_then(|s| s.checked_mul(n)).ok_or(LutError::InvalidSize)?;
            if table.len() != expected {
                return Err(LutError::EntryCountMismatch);
            }
            Ok(CubeLut::Lut3D(Lut3D {
                title,
                size: n,
                domain_min,
                domain_max,
                table,
            }))
        }
        (Some(_), Some(_)) => Err(LutError::ConflictingDimensions),
        (None, None) => Err(LutError::MissingSize),
    }
}

fn strip_keyword<'a>(line: &'a str, kw: &str) -> Option<&'a str> {
    if !line.starts_with(kw) {
        return None;
    }
    let rest = &line[kw.len()..];
    if rest.is_empty() || rest.starts_with(char::is_whitespace) {
        Some(rest)
    } else {
        None
    }
}
