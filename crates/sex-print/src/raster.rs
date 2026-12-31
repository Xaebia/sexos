// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Raster pages for driverless printers: PWG Raster (PWG 5102.4, `image/pwg-raster`,
//! sync word `RaS2`) and Apple URF (`image/urf`, `UNIRAST`).
//!
//! Both compress a page the same way: each run of identical lines starts with a
//! line-repeat byte (count - 1), then the line as pixel runs. A control byte 0..=127
//! repeats the next pixel 1..=128 times; 129..=255 is followed by 257 - n literal
//! pixels (2..=128). (128, "white to the end of the line", is read but never written.)
use crate::caps;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    /// sgray_8: one byte per pixel, 255 is white.
    Gray8,
    /// srgb_8: three bytes per pixel.
    Rgb8,
}
impl Color {
    pub fn bytes_per_pixel(self) -> usize { match self { Color::Gray8 => 1, Color::Rgb8 => 3 } }
}

/// One page of pixels, rows top to bottom, at `dpi` in both directions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page {
    pub width: u32,
    pub height: u32,
    pub dpi: u32,
    pub color: Color,
    pub pixels: Vec<u8>,
}

pub const MAX_DECOMPRESS_BYTES: usize = 128 * 1024 * 1024;
pub const MAX_BPP: usize = 16;

impl Page {
    /// A white page, returning `None` if dimensions overflow or exceed [`MAX_DECOMPRESS_BYTES`].
    pub fn try_blank(width: u32, height: u32, dpi: u32, color: Color) -> Option<Self> {
        let bpp = color.bytes_per_pixel();
        let total = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(bpp)?;
        if total > MAX_DECOMPRESS_BYTES {
            return None;
        }
        Some(Page { width, height, dpi, color, pixels: alloc::vec![255; total] })
    }
    /// A white page.
    pub fn blank(width: u32, height: u32, dpi: u32, color: Color) -> Self {
        Self::try_blank(width, height, dpi, color)
            .expect("raster page dimensions overflow or exceed MAX_DECOMPRESS_BYTES")
    }
    /// A white page the size of a PWG media name, at `dpi`.
    pub fn for_media(media: &str, dpi: u32, color: Color) -> Option<Self> {
        if dpi == 0 { return None; }
        let (w, h) = caps::media_size(media)?;
        let pw = caps::hmm_to_pixels(w, dpi);
        let ph = caps::hmm_to_pixels(h, dpi);
        if pw == 0 || ph == 0 { return None; }
        Self::try_blank(pw, ph, dpi, color)
    }
    pub fn bytes_per_line(&self) -> usize { (self.width as usize).saturating_mul(self.color.bytes_per_pixel()) }
    pub fn line(&self, y: usize) -> &[u8] { let n = self.bytes_per_line(); &self.pixels[y * n..(y + 1) * n] }
}

/// The page's lines in the shared run-length form.
pub fn compress(page: &Page) -> Vec<u8> {
    let mut out = Vec::new();
    let bpp = page.color.bytes_per_pixel();
    let Some(line_len) = (page.width as usize).checked_mul(bpp) else { return out; };
    let h = page.height as usize;
    let Some(expected) = line_len.checked_mul(h) else { return out; };
    if line_len == 0 || h == 0 || page.pixels.len() < expected { return out; }
    let mut y = 0usize;
    while y < h {
        let line = page.line(y);
        let mut repeat = 1;
        while y + repeat < h && repeat < 256 && page.line(y + repeat) == line { repeat += 1; }
        out.push((repeat - 1) as u8);
        compress_line(line, bpp, &mut out);
        y += repeat;
    }
    out
}

/// Borrow-free 8-lane SWAR zero-byte detector (exact for all `0x00..=0xFF`).
#[inline(always)]
fn swar_zero_mask(x: u64) -> u64 {
    const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    !(((x & LO7).wrapping_add(LO7)) | x | LO7)
}

#[inline(always)]
fn load_u64_le(bytes: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap())
}

fn compress_line_gray8(line: &[u8], out: &mut Vec<u8>) {
    let n = line.len();
    let mut i = 0usize;
    while i < n {
        let b = line[i];
        let splat = u64::from_ne_bytes([b; 8]);
        let max_run = (n - i).min(128);
        let mut run = 1usize;
        while run + 8 <= max_run {
            let diff = load_u64_le(line, i + run) ^ splat;
            if diff != 0 {
                run += (diff.to_le().trailing_zeros() >> 3) as usize;
                break;
            }
            run += 8;
        }
        if run < max_run {
            while run < max_run && line[i + run] == b { run += 1; }
        }
        if run > 1 || i + 1 == n {
            out.extend_from_slice(&[(run - 1) as u8, b]);
            i += run;
            continue;
        }
        // Literal run: we already know `line[i] != line[i + 1]`.
        let start = i;
        let max_end = n.min(start + 128);
        i += 1;
        while i + 8 < max_end {
            let eq = swar_zero_mask(load_u64_le(line, i) ^ load_u64_le(line, i + 1));
            if eq != 0 {
                i += (eq.trailing_zeros() >> 3) as usize;
                break;
            }
            i += 8;
        }
        while i < max_end && !(i + 1 < n && line[i] == line[i + 1]) { i += 1; }
        let count = i - start;
        out.push(if count == 1 { 0 } else { (257 - count) as u8 });
        out.extend_from_slice(&line[start..i]);
    }
}

fn compress_line_rgb8(line: &[u8], out: &mut Vec<u8>) {
    let n = line.len() / 3;
    let mut i = 0usize;
    while i < n {
        let off = i * 3;
        let (r, g, b) = (line[off], line[off + 1], line[off + 2]);
        let max_run = (n - i).min(128);
        let mut run = 1usize;
        while run < max_run {
            let p = (i + run) * 3;
            if line[p] != r || line[p + 1] != g || line[p + 2] != b { break; }
            run += 1;
        }
        if run > 1 || i + 1 == n {
            out.extend_from_slice(&[(run - 1) as u8, r, g, b]);
            i += run;
            continue;
        }
        // Literal run: `px(i) != px(i + 1)` is already proven above.
        let start = i;
        let max_end = n.min(start + 128);
        i += 1;
        while i < max_end {
            if i + 1 < n {
                let p = i * 3;
                if line[p] == line[p + 3] && line[p + 1] == line[p + 4] && line[p + 2] == line[p + 5] {
                    break;
                }
            }
            i += 1;
        }
        let count = i - start;
        out.push(if count == 1 { 0 } else { (257 - count) as u8 });
        out.extend_from_slice(&line[start * 3..i * 3]);
    }
}

fn compress_line(line: &[u8], bpp: usize, out: &mut Vec<u8>) {
    match bpp {
        1 => compress_line_gray8(line, out),
        3 => compress_line_rgb8(line, out),
        _ => {
            let px = |i: usize| &line[i * bpp..(i + 1) * bpp];
            let n = line.len() / bpp;
            let mut i = 0;
            while i < n {
                let mut run = 1;
                while i + run < n && run < 128 && px(i + run) == px(i) { run += 1; }
                if run > 1 || i + 1 == n {
                    out.push((run - 1) as u8);
                    out.extend_from_slice(px(i));
                    i += run;
                    continue;
                }
                let start = i;
                while i < n && i - start < 128 && !(i + 1 < n && px(i) == px(i + 1)) { i += 1; }
                let count = i - start;
                out.push(if count == 1 { 0 } else { (257 - count) as u8 });
                out.extend_from_slice(&line[start * bpp..i * bpp]);
            }
        }
    }
}

/// Reverses [`compress`]: `height` lines of `bytes_per_line` (white is `white`).
///
/// Strictly bounds-checked: rejects `bpp == 0`, misaligned lines, dimension overflows,
/// outputs exceeding [`MAX_DECOMPRESS_BYTES`], truncated runs, and line/repeat overshoots.
pub fn decompress(mut data: &[u8], bytes_per_line: usize, bpp: usize, height: usize, white: u8) -> Option<Vec<u8>> {
    if bpp == 0 || bpp > MAX_BPP || bytes_per_line % bpp != 0 {
        return None;
    }
    let total = bytes_per_line.checked_mul(height)?;
    if total > MAX_DECOMPRESS_BYTES {
        return None;
    }
    if total == 0 {
        return Some(Vec::new());
    }
    // Never pre-allocate up to `total` blindly from an untrusted header.
    let init_cap = total.min(data.len().saturating_mul(16).min(64 * 1024));
    let mut out = Vec::with_capacity(init_cap);
    let mut line = Vec::with_capacity(bytes_per_line.min(64 * 1024));
    let mut lines_done = 0usize;
    while lines_done < height {
        let repeat = *data.first()? as usize + 1;
        data = &data[1..];
        if repeat > height - lines_done {
            return None;
        }
        line.clear();
        while line.len() < bytes_per_line {
            let c = *data.first()?;
            data = &data[1..];
            let rem = bytes_per_line - line.len();
            if c == 128 {
                line.resize(bytes_per_line, white);
            } else if c > 128 {
                let n = (257 - c as usize).checked_mul(bpp)?;
                if n > rem {
                    return None;
                }
                line.extend_from_slice(data.get(..n)?);
                data = &data[n..];
            } else {
                let count = c as usize + 1;
                let run_bytes = count.checked_mul(bpp)?;
                if run_bytes > rem {
                    return None;
                }
                let p = data.get(..bpp)?;
                if bpp == 1 {
                    line.resize(line.len() + count, p[0]);
                } else {
                    let start = line.len();
                    line.reserve(run_bytes);
                    line.extend_from_slice(p);
                    let mut filled = 1usize;
                    while filled < count {
                        let copy = filled.min(count - filled);
                        line.extend_from_within(start..start + copy * bpp);
                        filled += copy;
                    }
                }
                data = &data[bpp..];
            }
        }
        out.reserve(repeat.saturating_mul(bytes_per_line));
        for _ in 0..repeat {
            out.extend_from_slice(&line);
        }
        lines_done += repeat;
    }
    Some(out)
}

/// Job-wide settings that go into each PWG page header.
#[derive(Clone, Debug, Default)]
pub struct PwgOptions {
    /// PWG media name, e.g. `iso_a4_210x297mm` (also sets PageSize).
    pub media: String,
    pub duplex: bool,
    pub tumble: bool,
    /// print-quality: 3 draft, 4 normal, 5 high; 0 leaves it to the printer.
    pub quality: u32,
}

pub const PWG_HEADER_LEN: usize = 1796;

fn put_str(h: &mut [u8], at: usize, s: &str) {
    if at >= h.len() { return; }
    let b = s.as_bytes();
    let n = b.len().min(63).min(h.len() - at);
    h[at..at + n].copy_from_slice(&b[..n]);
}
fn put_u32(h: &mut [u8], at: usize, v: u32) { h[at..at + 4].copy_from_slice(&v.to_be_bytes()); }

/// The 1796-byte PWG page header (field offsets from PWG 5102.4 section 4.3).
pub fn pwg_header(page: &Page, o: &PwgOptions, total_pages: u32) -> [u8; PWG_HEADER_LEN] {
    let mut h = [0u8; PWG_HEADER_LEN];
    put_str(&mut h, 0, "PwgRaster");
    put_u32(&mut h, 272, o.duplex as u32);
    put_u32(&mut h, 276, page.dpi);
    put_u32(&mut h, 280, page.dpi);
    put_u32(&mut h, 340, 1); // NumCopies: copies are a job attribute, not repeated pages.
    let (wpt, hpt) = caps::media_size(&o.media)
        .map(|(w, hh)| (caps::hmm_to_points(w), caps::hmm_to_points(hh)))
        .unwrap_or_else(|| {
            if page.dpi == 0 {
                (0, 0)
            } else {
                let dpi = page.dpi as u64;
                let to_pt = |px: u32| -> u32 {
                    ((px as u64).saturating_mul(72).saturating_add(dpi / 2) / dpi).min(u32::MAX as u64) as u32
                };
                (to_pt(page.width), to_pt(page.height))
            }
        });
    put_u32(&mut h, 352, wpt);
    put_u32(&mut h, 356, hpt);
    put_u32(&mut h, 368, o.tumble as u32);
    put_u32(&mut h, 372, page.width);
    put_u32(&mut h, 376, page.height);
    let bpp = page.color.bytes_per_pixel() as u32;
    put_u32(&mut h, 384, 8); // BitsPerColor
    put_u32(&mut h, 388, 8 * bpp); // BitsPerPixel
    put_u32(&mut h, 392, page.width.saturating_mul(bpp)); // BytesPerLine
    put_u32(&mut h, 396, 0); // ColorOrder: chunky
    put_u32(&mut h, 400, match page.color { Color::Gray8 => 18, Color::Rgb8 => 19 }); // sGray / sRGB
    put_u32(&mut h, 420, bpp); // NumColors
    put_u32(&mut h, 452, total_pages);
    put_u32(&mut h, 456, 1); // CrossFeedTransform
    put_u32(&mut h, 460, 1); // FeedTransform
    put_u32(&mut h, 484, o.quality);
    put_str(&mut h, 1732, &o.media);
    h
}

/// A whole `image/pwg-raster` document.
pub fn pwg_document(pages: &[Page], o: &PwgOptions) -> Vec<u8> {
    let mut out = Vec::from(&b"RaS2"[..]);
    for p in pages {
        out.extend_from_slice(&pwg_header(p, o, pages.len() as u32));
        out.extend_from_slice(&compress(p));
    }
    out
}

/// A whole `image/urf` document (Apple raster, for AirPrint printers without PWG).
pub fn urf_document(pages: &[Page], duplex: bool, quality: u8) -> Vec<u8> {
    let mut out = Vec::from(&b"UNIRAST\0"[..]);
    out.extend_from_slice(&(pages.len() as u32).to_be_bytes());
    for p in pages {
        let mut h = [0u8; 32];
        h[0] = (8 * p.color.bytes_per_pixel()) as u8;
        h[1] = match p.color { Color::Gray8 => 0, Color::Rgb8 => 1 };
        h[2] = if duplex { 2 } else { 1 };
        h[3] = if quality == 0 { 4 } else { quality };
        h[12..16].copy_from_slice(&p.width.to_be_bytes());
        h[16..20].copy_from_slice(&p.height.to_be_bytes());
        h[20..24].copy_from_slice(&p.dpi.to_be_bytes());
        out.extend_from_slice(&h);
        out.extend_from_slice(&compress(p));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trip_noise() {
        let mut p = Page::blank(97, 31, 72, Color::Rgb8);
        let mut s = 0x1234_5678u32;
        for (i, b) in p.pixels.iter_mut().enumerate() {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            if (i / 291) % 3 != 0 { *b = (s % 4) as u8 * 60; }
        }
        let c = compress(&p);
        assert_eq!(decompress(&c, p.bytes_per_line(), 3, 31, 255).unwrap(), p.pixels);
    }
    #[test]
    fn gray8_rgb8_and_edge_runs_round_trip() {
        // Gray8 with runs of length 1, 2, 7, 8, 9, 127, 128, 129 and literal edges.
        let mut g = Page::blank(512, 16, 300, Color::Gray8);
        for (i, b) in g.pixels.iter_mut().enumerate() {
            let row = i / 512;
            let col = i % 512;
            *b = match row {
                0 => 0xFF,
                1 => (col as u8).wrapping_mul(37),
                2 => if col < 129 { 0x42 } else { (col & 0xFE) as u8 ^ ((col & 1) as u8) },
                3 => if col < 127 { 0x00 } else if col == 127 { 0x01 } else if col < 136 { 0x00 } else { col as u8 },
                _ => if (col / 17) % 2 == 0 { (row as u8).wrapping_mul(11) } else { (col as u8) ^ (row as u8) },
            };
        }
        let cg = compress(&g);
        assert_eq!(decompress(&cg, 512, 1, 16, 0xFF).unwrap(), g.pixels);

        // Multi-bpp (bpp=2, 4) doubling-fill decompress and truncation/overshoot rejection.
        let raw_bpp2 = [0x00, 0x7F, 0x11, 0x22, 0x80]; // repeat=1, 128 identical pixels, white fill
        let dec = decompress(&raw_bpp2, 260, 2, 1, 0xAA).unwrap();
        assert_eq!(dec.len(), 260);
        assert_eq!(&dec[0..256], &[0x11, 0x22].repeat(128)[..]);
        assert_eq!(&dec[256..260], &[0xAA; 4]);
        assert!(decompress(&[0, 127, 0x11, 0x22], 254, 2, 1, 0xFF).is_none()); // overshoot
        assert!(decompress(&[0, 0x80], 4, 0, 1, 0xFF).is_none()); // bpp=0
        assert!(decompress(&[0, 0x80], 5, 2, 1, 0xFF).is_none()); // misaligned

        // RGB8 varied rows (no vertical repeats) with literal + solid runs.
        let mut r = Page::blank(257, 19, 300, Color::Rgb8);
        for y in 0..19usize {
            for x in 0..257usize {
                let p = (y * 257 + x) * 3;
                if (x + y) % 19 < 7 {
                    r.pixels[p] = y as u8;
                    r.pixels[p + 1] = 0x55;
                    r.pixels[p + 2] = 0xAA;
                } else {
                    r.pixels[p] = (x as u8).wrapping_mul(13);
                    r.pixels[p + 1] = (y as u8).wrapping_mul(29);
                    r.pixels[p + 2] = (x ^ y) as u8;
                }
            }
        }
        let cr = compress(&r);
        assert_eq!(decompress(&cr, r.bytes_per_line(), 3, 19, 0xFF).unwrap(), r.pixels);
    }
}
