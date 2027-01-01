// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, malformed USB packet/descriptor safety, and BEFORE->AFTER
//! performance benchmarks for `sex-uvc`.

use std::collections::VecDeque;
use std::hint::black_box;
use std::time::Instant;

use sex_uvc::control::{ControlError, VideoProbeCommitControl};
use sex_uvc::descriptors::{parse_descriptors, DescriptorError};
use sex_uvc::fixture::{SyntheticUvcDevice, WireMessage};
use sex_uvc::isp_3a::{Isp3aConfig, Isp3aController, PrivacyShutterMode, WhiteBalanceGains};
use sex_uvc::photobooth::{
    apply_filter, compose_burst_contact_sheet, render_effects_grid, Filter, THERMAL_LUT,
};
use sex_uvc::pixel::{mjpeg_to_argb, nv12_to_argb, scale_argb_fit, yuv_to_argb, yuy2_to_argb, PixelError};
use sex_uvc::stream::{
    CompleteFrame, StreamError, UvcPayloadHeader, UvcStreamAssembler, HEADER_INFO_EOF,
    HEADER_INFO_ERR, HEADER_INFO_FID, HEADER_INFO_PTS,
};
use sex_uvc::uvc15_pipeline::{
    nv12_to_rgba8, yuv_to_rgba8, yuy2_to_rgba8, AssembledFrame, ColorMatrix, UvcFrameAssembler,
    UvcPacketHeader, UvcPipelineError, UvcPixelFormat, UvcScr, BFH_EOF, BFH_ERR, BFH_FID,
};
use sex_uvc::virtual_cam::{rgb_to_yuv, rgba_to_argb, rgba_to_nv12, rgba_to_yuy2};

// ============================================================================
// Verbatim BEFORE baselines (exact pre-optimization implementations)
// ============================================================================

#[inline(always)]
fn baseline_yuv_to_argb(y: u8, u: u8, v: u8) -> u32 {
    let y = y as i32;
    let u = u as i32 - 128;
    let v = v as i32 - 128;
    let c = (y - 16).max(0);
    let r = (298 * c + 409 * v + 128) >> 8;
    let g = (298 * c - 100 * u - 208 * v + 128) >> 8;
    let b = (298 * c + 516 * u + 128) >> 8;
    0xFF00_0000
        | ((r.clamp(0, 255) as u32) << 16)
        | ((g.clamp(0, 255) as u32) << 8)
        | (b.clamp(0, 255) as u32)
}

#[inline(never)]
fn baseline_yuy2_to_argb(yuy2: &[u8], width: usize, height: usize, out: &mut [u32]) {
    let pairs = (width * height) / 2;
    for i in 0..pairs {
        let src = i * 4;
        let y0 = yuy2[src];
        let u = yuy2[src + 1];
        let y1 = yuy2[src + 2];
        let v = yuy2[src + 3];
        let dst = i * 2;
        out[dst] = baseline_yuv_to_argb(y0, u, v);
        out[dst + 1] = baseline_yuv_to_argb(y1, u, v);
    }
}

#[inline(never)]
fn baseline_nv12_to_argb(nv12: &[u8], width: usize, height: usize, out: &mut [u32]) {
    let y_size = width * height;
    let uv_size = y_size / 2;
    let y_plane = &nv12[..y_size];
    let uv_plane = &nv12[y_size..y_size + uv_size];
    for row in 0..height {
        let uv_row = row / 2;
        let y_row_start = row * width;
        let uv_row_start = uv_row * width;
        for col in 0..width {
            let y_val = y_plane[y_row_start + col];
            let uv_col = col & !1;
            let u_val = uv_plane[uv_row_start + uv_col];
            let v_val = uv_plane[uv_row_start + uv_col + 1];
            out[y_row_start + col] = baseline_yuv_to_argb(y_val, u_val, v_val);
        }
    }
}

#[inline(never)]
fn baseline_yuy2_to_rgba8(
    yuy2: &[u8],
    width: usize,
    height: usize,
    matrix: ColorMatrix,
    out: &mut [u8],
) {
    let needed_in = width * height * 2;
    let needed_out = width * height * 4;
    for (src_chunk, dst_chunk) in yuy2[..needed_in]
        .chunks_exact(4)
        .zip(out[..needed_out].chunks_exact_mut(8))
    {
        let p0 = yuv_to_rgba8(src_chunk[0], src_chunk[1], src_chunk[3], matrix);
        let p1 = yuv_to_rgba8(src_chunk[2], src_chunk[1], src_chunk[3], matrix);
        dst_chunk[0..4].copy_from_slice(&p0);
        dst_chunk[4..8].copy_from_slice(&p1);
    }
}

#[inline(never)]
fn baseline_nv12_to_rgba8(
    nv12: &[u8],
    width: usize,
    height: usize,
    matrix: ColorMatrix,
    out: &mut [u8],
) {
    let y_size = width * height;
    let uv_size = y_size / 2;
    let y_plane = &nv12[..y_size];
    let uv_plane = &nv12[y_size..y_size + uv_size];
    let out_slice = &mut out[..y_size * 4];
    let row_bytes_out = width * 4;
    for row in 0..height {
        let y_row = &y_plane[row * width..(row + 1) * width];
        let uv_row = &uv_plane[(row / 2) * width..(row / 2 + 1) * width];
        let out_row = &mut out_slice[row * row_bytes_out..(row + 1) * row_bytes_out];
        for ((y_pair, uv_pair), dst_pair) in y_row
            .chunks_exact(2)
            .zip(uv_row.chunks_exact(2))
            .zip(out_row.chunks_exact_mut(8))
        {
            let p0 = yuv_to_rgba8(y_pair[0], uv_pair[0], uv_pair[1], matrix);
            let p1 = yuv_to_rgba8(y_pair[1], uv_pair[0], uv_pair[1], matrix);
            dst_pair[0..4].copy_from_slice(&p0);
            dst_pair[4..8].copy_from_slice(&p1);
        }
    }
}

#[inline(never)]
fn baseline_scale_argb_fit(
    src: &[u32],
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_w: usize,
    dst_h: usize,
) -> (usize, usize, usize, usize) {
    let lhs = (src_w as u128) * (dst_h as u128);
    let rhs = (src_h as u128) * (dst_w as u128);
    let (rw, rh) = if lhs >= rhs {
        let fitted_h = ((rhs / src_w as u128) as usize).clamp(1, dst_h);
        (dst_w, fitted_h)
    } else {
        let fitted_w = ((lhs / src_h as u128) as usize).clamp(1, dst_w);
        (fitted_w, dst_h)
    };
    let ox = (dst_w - rw) / 2;
    let oy = (dst_h - rh) / 2;
    for dy in 0..rh {
        let sy = ((dy as u128 * src_h as u128) / rh as u128) as usize;
        let src_row = sy * src_w;
        let dst_row = (oy + dy) * dst_w + ox;
        for dx in 0..rw {
            let sx = ((dx as u128 * src_w as u128) / rw as u128) as usize;
            dst[dst_row + dx] = src[src_row + sx];
        }
    }
    (ox, oy, rw, rh)
}

#[inline(always)]
fn baseline_rgb_to_y(r: u8, g: u8, b: u8) -> u8 {
    let y = ((66 * r as i32 + 129 * g as i32 + 25 * b as i32 + 128) >> 8) + 16;
    y.clamp(16, 235) as u8
}

#[inline(always)]
fn baseline_rgb_to_uv(r: i32, g: i32, b: i32) -> (u8, u8) {
    let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
    let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
    (u.clamp(16, 240) as u8, v.clamp(16, 240) as u8)
}

#[inline(never)]
fn baseline_rgba_to_yuy2(rgba: &[u8], width: usize, height: usize, out: &mut [u8]) {
    let pairs = (width * height) / 2;
    for i in 0..pairs {
        let s0 = i * 8;
        let (r0, g0, b0) = (rgba[s0], rgba[s0 + 1], rgba[s0 + 2]);
        let (r1, g1, b1) = (rgba[s0 + 4], rgba[s0 + 5], rgba[s0 + 6]);
        let y0 = baseline_rgb_to_y(r0, g0, b0);
        let y1 = baseline_rgb_to_y(r1, g1, b1);
        let (u, v) = baseline_rgb_to_uv(
            (r0 as i32 + r1 as i32 + 1) >> 1,
            (g0 as i32 + g1 as i32 + 1) >> 1,
            (b0 as i32 + b1 as i32 + 1) >> 1,
        );
        let dst = i * 4;
        out[dst] = y0;
        out[dst + 1] = u;
        out[dst + 2] = y1;
        out[dst + 3] = v;
    }
}

#[inline(never)]
fn baseline_rgba_to_nv12(rgba: &[u8], width: usize, height: usize, out: &mut [u8]) {
    let total_pixels = width * height;
    let uv_size = total_pixels / 2;
    let (y_plane, uv_rest) = out.split_at_mut(total_pixels);
    let uv_plane = &mut uv_rest[..uv_size];
    for idx in 0..total_pixels {
        let s = idx * 4;
        y_plane[idx] = baseline_rgb_to_y(rgba[s], rgba[s + 1], rgba[s + 2]);
    }
    let row_stride = width * 4;
    for uv_row in 0..(height / 2) {
        let r0_off = (uv_row * 2) * row_stride;
        let r1_off = r0_off + row_stride;
        let uv_row_off = uv_row * width;
        for uv_col in 0..(width / 2) {
            let p0 = r0_off + uv_col * 8;
            let p1 = r1_off + uv_col * 8;
            let r_avg =
                (rgba[p0] as i32 + rgba[p0 + 4] as i32 + rgba[p1] as i32 + rgba[p1 + 4] as i32 + 2)
                    >> 2;
            let g_avg = (rgba[p0 + 1] as i32
                + rgba[p0 + 5] as i32
                + rgba[p1 + 1] as i32
                + rgba[p1 + 5] as i32
                + 2)
                >> 2;
            let b_avg = (rgba[p0 + 2] as i32
                + rgba[p0 + 6] as i32
                + rgba[p1 + 2] as i32
                + rgba[p1 + 6] as i32
                + 2)
                >> 2;
            let (u, v) = baseline_rgb_to_uv(r_avg, g_avg, b_avg);
            let dst = uv_row_off + uv_col * 2;
            uv_plane[dst] = u;
            uv_plane[dst + 1] = v;
        }
    }
}

fn baseline_rgba_to_argb(rgba: &[u8], width: usize, height: usize, out: &mut [u32]) {
    let total_pixels = width * height;
    for i in 0..total_pixels {
        let s = i * 4;
        out[i] = 0xFF00_0000
            | ((rgba[s] as u32) << 16)
            | ((rgba[s + 1] as u32) << 8)
            | (rgba[s + 2] as u32);
    }
}

fn baseline_isqrt_u64(n: u64) -> u64 {
    let mut op = n;
    let mut res = 0u64;
    let mut one = 1u64 << 62;
    while one > op {
        one >>= 2;
    }
    while one != 0 {
        if op >= res + one {
            op -= res + one;
            res = (res >> 1) + one;
        } else {
            res >>= 1;
        }
        one >>= 2;
    }
    res
}

#[inline(never)]
fn baseline_apply_filter(filter: Filter, src: &[u32], dst: &mut [u32], width: usize, height: usize) {
    let total = width * height;
    match filter {
        Filter::Normal => dst[..total].copy_from_slice(&src[..total]),
        Filter::Sepia => {
            for (s, d) in src[..total].iter().zip(dst[..total].iter_mut()) {
                let p = *s;
                let (r, g, b) = ((p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF);
                let nr = ((402 * r + 787 * g + 194 * b) >> 10).min(255);
                let ng = ((357 * r + 702 * g + 172 * b) >> 10).min(255);
                let nb = ((279 * r + 547 * g + 134 * b) >> 10).min(255);
                *d = (nr << 16) | (ng << 8) | nb;
            }
        }
        Filter::Noir => {
            let cx = (width / 2) as i64;
            let cy = (height / 2) as i64;
            let max_dist_sq = cx
                .saturating_mul(cx)
                .saturating_add(cy.saturating_mul(cy))
                .max(1) as u128;
            for y in 0..height {
                let dy = y as i64 - cy;
                let dy_sq = (dy as i128 * dy as i128) as u128;
                let row = y * width;
                for x in 0..width {
                    let p = src[row + x];
                    let (r, g, b) = ((p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF);
                    let lum = (77 * r + 150 * g + 29 * b) >> 8;
                    let contrast = if lum < 128 {
                        (lum * lum) / 128
                    } else {
                        255 - ((255 - lum) * (255 - lum)) / 128
                    };
                    let dx = x as i64 - cx;
                    let dist_sq = ((dx as i128 * dx as i128) as u128).saturating_add(dy_sq);
                    let falloff = ((dist_sq.saturating_mul(96)) / max_dist_sq).min(96) as u32;
                    let vig = 256 - falloff;
                    let val = ((contrast * vig) >> 8).min(255);
                    dst[row + x] = (val << 16) | (val << 8) | val;
                }
            }
        }
        Filter::Thermal => {
            for (s, d) in src[..total].iter().zip(dst[..total].iter_mut()) {
                let p = *s;
                let (r, g, b) = ((p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF);
                let lum = ((77 * r + 150 * g + 29 * b) >> 8).min(255) as usize;
                *d = THERMAL_LUT[lum];
            }
        }
        Filter::XRay => {
            for (s, d) in src[..total].iter().zip(dst[..total].iter_mut()) {
                let p = *s;
                let (r, g, b) = ((p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF);
                let lum = (77 * r + 150 * g + 29 * b) >> 8;
                let inv = 255 - lum;
                let nr = (inv * 180) >> 8;
                let ng = (inv * 240) >> 8;
                *d = (nr << 16) | (ng << 8) | inv;
            }
        }
        Filter::PopArt => {
            let mid_x = width / 2;
            let mid_y = height / 2;
            for y in 0..height {
                let row = y * width;
                let top = y < mid_y;
                for x in 0..width {
                    let left = x < mid_x;
                    let p = src[row + x];
                    let (r, g, b) = ((p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF);
                    let lum = (77 * r + 150 * g + 29 * b) >> 8;
                    dst[row + x] = match (top, left) {
                        (true, true) => {
                            if lum < 85 { 0x00E02070 } else if lum < 170 { 0x0000C8D8 } else { 0x00FFF020 }
                        }
                        (true, false) => {
                            if lum < 85 { 0x00600070 } else if lum < 170 { 0x00FF007F } else { 0x00FFD700 }
                        }
                        (false, true) => {
                            if lum < 85 { 0x00300860 } else if lum < 170 { 0x0032CD32 } else { 0x00FF8C00 }
                        }
                        (false, false) => {
                            if lum < 85 { 0x000020A0 } else if lum < 170 { 0x00FF2040 } else { 0x0040FFB0 }
                        }
                    };
                }
            }
        }
        Filter::Mirror => {
            let mid_x = width / 2;
            for y in 0..height {
                let row = y * width;
                for x in 0..mid_x {
                    dst[row + x] = src[row + x];
                }
                for x in mid_x..width {
                    let src_x = width.saturating_sub(1).saturating_sub(x);
                    dst[row + x] = src[row + src_x];
                }
            }
        }
        Filter::Bulge => {
            let cx = (width / 2) as i64;
            let cy = (height / 2) as i64;
            let max_r = cx.min(cy).max(1);
            let max_r_sq = (max_r as u128) * (max_r as u128);
            let max_x = (width - 1) as i64;
            let max_y = (height - 1) as i64;
            for y in 0..height {
                let dy = y as i64 - cy;
                let dy_sq = (dy as i128 * dy as i128) as u128;
                let row = y * width;
                for x in 0..width {
                    let dx = x as i64 - cx;
                    let r_sq = ((dx as i128 * dx as i128) as u128).saturating_add(dy_sq);
                    if r_sq < max_r_sq && r_sq > 0 {
                        let r = baseline_isqrt_u64(r_sq.min(u64::MAX as u128) as u64).max(1) as i64;
                        let scale = ((r as i128 * r as i128) / max_r as i128) as i64;
                        let sx = (cx + ((dx as i128 * scale as i128) / r as i128) as i64)
                            .clamp(0, max_x) as usize;
                        let sy = (cy + ((dy as i128 * scale as i128) / r as i128) as i64)
                            .clamp(0, max_y) as usize;
                        dst[row + x] = src[sy * width + sx];
                    } else {
                        dst[row + x] = src[row + x];
                    }
                }
            }
        }
        Filter::Comic => {
            let w = width;
            let h = height;
            for y in 0..h {
                let row = y * w;
                let is_edge_y = y == 0 || y == h - 1;
                for x in 0..w {
                    let p = src[row + x];
                    let (r, g, b) = ((p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF);
                    let pr = ((r & 0xC0) | 0x20).min(255);
                    let pg = ((g & 0xC0) | 0x20).min(255);
                    let pb = ((b & 0xC0) | 0x20).min(255);
                    if is_edge_y || x == 0 || x == w - 1 {
                        dst[row + x] = (pr << 16) | (pg << 8) | pb;
                        continue;
                    }
                    let lum = |ox: usize, oy: usize| -> i32 {
                        let pix = src[oy * w + ox];
                        let pr = ((pix >> 16) & 0xFF) as i32;
                        let pg = ((pix >> 8) & 0xFF) as i32;
                        let pb = (pix & 0xFF) as i32;
                        (77 * pr + 150 * pg + 29 * pb) >> 8
                    };
                    let p00 = lum(x - 1, y - 1);
                    let p01 = lum(x, y - 1);
                    let p02 = lum(x + 1, y - 1);
                    let p10 = lum(x - 1, y);
                    let p12 = lum(x + 1, y);
                    let p20 = lum(x - 1, y + 1);
                    let p21 = lum(x, y + 1);
                    let p22 = lum(x + 1, y + 1);
                    let gx = -p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22;
                    let gy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;
                    if gx.abs() + gy.abs() > 110 {
                        dst[row + x] = 0x00050810;
                    } else {
                        dst[row + x] = (pr << 16) | (pg << 8) | pb;
                    }
                }
            }
        }
    }
}

#[inline(never)]
fn baseline_isp_meter_and_apply(frame: &mut [u8], rg: u16, gg: u16, bg: u16) -> (u64, u64, u64, u64) {
    let mut luma_sum = 0u64;
    for px in frame.chunks_exact(4) {
        luma_sum += (77u64 * px[0] as u64 + 150u64 * px[1] as u64 + 29u64 * px[2] as u64 + 128) >> 8;
    }
    let (mut r_sum, mut g_sum, mut b_sum) = (0u64, 0u64, 0u64);
    for px in frame.chunks_exact(4) {
        r_sum += px[0] as u64;
        g_sum += px[1] as u64;
        b_sum += px[2] as u64;
    }
    let (rg, gg, bg) = (rg as u32, gg as u32, bg as u32);
    for px in frame.chunks_exact_mut(4) {
        px[0] = ((px[0] as u32 * rg + 128) >> 8).min(255) as u8;
        px[1] = ((px[1] as u32 * gg + 128) >> 8).min(255) as u8;
        px[2] = ((px[2] as u32 * bg + 128) >> 8).min(255) as u8;
    }
    (luma_sum, r_sum, g_sum, b_sum)
}

/// Verbatim baseline assembler without `last_frame_len` pre-reservation or buffer recycling.
struct BaselineStreamAssembler {
    max_frame_bytes: usize,
    accumulating: Vec<u8>,
    current_fid: Option<bool>,
    current_pts: Option<u32>,
    current_still: bool,
    corrupted_current: bool,
    ready: VecDeque<CompleteFrame>,
    frames_received: u64,
    frames_corrupted: u64,
    packets_received: u64,
    bytes_received: u64,
}

impl BaselineStreamAssembler {
    fn new(max_frame_bytes: usize) -> Self {
        Self {
            max_frame_bytes,
            accumulating: Vec::new(),
            current_fid: None,
            current_pts: None,
            current_still: false,
            corrupted_current: false,
            ready: VecDeque::new(),
            frames_received: 0,
            frames_corrupted: 0,
            packets_received: 0,
            bytes_received: 0,
        }
    }

    fn push_packet(&mut self, packet: &[u8]) -> Result<Option<CompleteFrame>, StreamError> {
        self.packets_received = self.packets_received.wrapping_add(1);
        self.bytes_received = self.bytes_received.wrapping_add(packet.len() as u64);
        let header = UvcPayloadHeader::parse(packet)?;
        let payload = &packet[header.length as usize..];
        let fid_toggled = matches!(self.current_fid, Some(cur) if cur != header.fid);
        if fid_toggled {
            if !self.corrupted_current && !self.accumulating.is_empty() {
                self.frames_received = self.frames_received.wrapping_add(1);
                self.ready.push_back(CompleteFrame {
                    data: core::mem::take(&mut self.accumulating),
                    pts: self.current_pts,
                    fid: self.current_fid.unwrap_or(!header.fid),
                    still_image: self.current_still,
                });
            } else {
                self.accumulating.clear();
            }
            self.corrupted_current = false;
            self.current_pts = None;
            self.current_still = false;
            self.current_fid = Some(header.fid);
        } else if self.current_fid.is_none() {
            self.current_fid = Some(header.fid);
        }
        if header.error {
            if !self.corrupted_current {
                self.frames_corrupted = self.frames_corrupted.wrapping_add(1);
            }
            self.accumulating.clear();
            if header.eof {
                self.current_fid = None;
                self.corrupted_current = false;
            } else {
                self.corrupted_current = true;
            }
            return Err(StreamError::CorruptFrame);
        }
        if self.corrupted_current {
            if header.eof {
                self.current_fid = None;
                self.corrupted_current = false;
            }
            return Ok(self.ready.pop_front());
        }
        if header.pts.is_some() {
            self.current_pts = header.pts;
        }
        if header.still_image {
            self.current_still = true;
        }
        if !payload.is_empty() {
            let new_len = self.accumulating.len().checked_add(payload.len()).ok_or(StreamError::FrameTooLarge)?;
            if new_len > self.max_frame_bytes {
                self.frames_corrupted = self.frames_corrupted.wrapping_add(1);
                self.accumulating.clear();
                return Err(StreamError::FrameTooLarge);
            }
            self.accumulating.try_reserve(payload.len()).map_err(|_| StreamError::OutOfMemory)?;
            self.accumulating.extend_from_slice(payload);
        }
        if header.eof {
            if !self.accumulating.is_empty() {
                self.frames_received = self.frames_received.wrapping_add(1);
                self.ready.push_back(CompleteFrame {
                    data: core::mem::take(&mut self.accumulating),
                    pts: self.current_pts,
                    fid: header.fid,
                    still_image: self.current_still,
                });
            }
            self.accumulating.clear();
            self.current_fid = None;
            self.current_pts = None;
            self.current_still = false;
            self.corrupted_current = false;
        }
        Ok(self.ready.pop_front())
    }
}

fn make_prng_bytes(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        out.push((seed & 0xFF) as u8);
    }
    out
}

fn make_prng_u32(len: usize, mut seed: u64) -> Vec<u32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        out.push((seed as u32) | 0xFF00_0000);
    }
    out
}

// ============================================================================
// 1. Bit-exact (0-LSB) parity tests across ALL optimized paths
// ============================================================================

#[test]
fn bit_exact_yuy2_and_nv12_argb_and_rgba8() {
    // Exhaustive corner + random sweep across sizes including non-multiples of 8.
    for &(w, h) in &[(2, 2), (6, 4), (10, 6), (14, 8), (18, 12), (64, 48), (130, 74)] {
        let yuy2 = make_prng_bytes(w * h * 2, (w as u64) * 131 + h as u64 + 1);
        let nv12 = make_prng_bytes(w * h * 3 / 2, (w as u64) * 977 + h as u64 + 7);

        let mut got_argb = vec![0u32; w * h];
        let mut exp_argb = vec![0u32; w * h];

        yuy2_to_argb(&yuy2, w, h, &mut got_argb).unwrap();
        baseline_yuy2_to_argb(&yuy2, w, h, &mut exp_argb);
        assert_eq!(got_argb, exp_argb, "yuy2_to_argb mismatch at {w}x{h}");

        nv12_to_argb(&nv12, w, h, &mut got_argb).unwrap();
        baseline_nv12_to_argb(&nv12, w, h, &mut exp_argb);
        assert_eq!(got_argb, exp_argb, "nv12_to_argb mismatch at {w}x{h}");

        for matrix in [ColorMatrix::Bt601, ColorMatrix::Bt709] {
            let mut got_rgba = vec![0u8; w * h * 4];
            let mut exp_rgba = vec![0u8; w * h * 4];

            yuy2_to_rgba8(&yuy2, w, h, matrix, &mut got_rgba).unwrap();
            baseline_yuy2_to_rgba8(&yuy2, w, h, matrix, &mut exp_rgba);
            assert_eq!(got_rgba, exp_rgba, "yuy2_to_rgba8 {matrix:?} mismatch at {w}x{h}");

            nv12_to_rgba8(&nv12, w, h, matrix, &mut got_rgba).unwrap();
            baseline_nv12_to_rgba8(&nv12, w, h, matrix, &mut exp_rgba);
            assert_eq!(got_rgba, exp_rgba, "nv12_to_rgba8 {matrix:?} mismatch at {w}x{h}");
        }
    }

    // Extreme boundary values (0, 15, 16, 128, 235, 240, 255) for scalar yuv_to_argb.
    for y in [0u8, 1, 15, 16, 17, 128, 235, 254, 255] {
        for u in [0u8, 1, 16, 127, 128, 129, 240, 255] {
            for v in [0u8, 1, 16, 127, 128, 129, 240, 255] {
                assert_eq!(yuv_to_argb(y, u, v), baseline_yuv_to_argb(y, u, v));
            }
        }
    }
}

#[test]
fn bit_exact_rgba_to_yuv_virtual_cam_converters() {
    // Verify rgb_to_yuv clamp-free bounds across dense RGB lattice + all corners.
    for r in (0..=255u8).step_by(5).chain(core::iter::once(255)) {
        for g in (0..=255u8).step_by(5).chain(core::iter::once(255)) {
            for b in (0..=255u8).step_by(5).chain(core::iter::once(255)) {
                let (y, u, v) = rgb_to_yuv(r, g, b);
                let ey = baseline_rgb_to_y(r, g, b);
                let (eu, ev) = baseline_rgb_to_uv(r as i32, g as i32, b as i32);
                assert_eq!((y, u, v), (ey, eu, ev), "rgb_to_yuv mismatch for ({r},{g},{b})");
            }
        }
    }

    for &(w, h) in &[(2, 2), (6, 4), (10, 6), (14, 8), (64, 48), (130, 74)] {
        let rgba = make_prng_bytes(w * h * 4, (w as u64) * 313 + h as u64 + 19);

        let mut got_yuy2 = vec![0u8; w * h * 2];
        let mut exp_yuy2 = vec![0u8; w * h * 2];
        rgba_to_yuy2(&rgba, w, h, &mut got_yuy2).unwrap();
        baseline_rgba_to_yuy2(&rgba, w, h, &mut exp_yuy2);
        assert_eq!(got_yuy2, exp_yuy2, "rgba_to_yuy2 mismatch at {w}x{h}");

        let mut got_nv12 = vec![0u8; w * h * 3 / 2];
        let mut exp_nv12 = vec![0u8; w * h * 3 / 2];
        rgba_to_nv12(&rgba, w, h, &mut got_nv12).unwrap();
        baseline_rgba_to_nv12(&rgba, w, h, &mut exp_nv12);
        assert_eq!(got_nv12, exp_nv12, "rgba_to_nv12 mismatch at {w}x{h}");

        let mut got_argb = vec![0u32; w * h];
        let mut exp_argb = vec![0u32; w * h];
        rgba_to_argb(&rgba, w, h, &mut got_argb).unwrap();
        baseline_rgba_to_argb(&rgba, w, h, &mut exp_argb);
        assert_eq!(got_argb, exp_argb, "rgba_to_argb mismatch at {w}x{h}");
    }
}

#[test]
fn bit_exact_scale_argb_fit_and_photobooth_filters() {
    // scale_argb_fit across upscale, downscale, 1:1, odd, and prime ratios.
    for &(sw, sh, dw, dh) in &[
        (16, 9, 16, 12),
        (16, 9, 37, 29),
        (127, 73, 53, 41),
        (64, 48, 192, 108),
        (320, 240, 213, 160),
        (1, 1, 7, 5),
        (7, 5, 1, 1),
    ] {
        let src = make_prng_u32(sw * sh, (sw * 1009 + sh * 17) as u64 + 3);
        let mut got = vec![0xAA55_AA55u32; dw * dh];
        let mut exp = vec![0xAA55_AA55u32; dw * dh];
        let r_got = scale_argb_fit(&src, sw, sh, &mut got, dw, dh);
        let r_exp = baseline_scale_argb_fit(&src, sw, sh, &mut exp, dw, dh);
        assert_eq!(r_got, r_exp, "scale_argb_fit rect mismatch {sw}x{sh}->{dw}x{dh}");
        assert_eq!(got, exp, "scale_argb_fit pixels mismatch {sw}x{sh}->{dw}x{dh}");
    }

    // All 9 Photo Booth filters across odd, even, tiny, and wide dimensions.
    for &(w, h) in &[(1, 1), (2, 2), (3, 3), (7, 5), (16, 15), (63, 47), (128, 96)] {
        let src = make_prng_u32(w * h, (w * 7919 + h * 31) as u64 + 9);
        let mut got = vec![0u32; w * h];
        let mut exp = vec![0u32; w * h];
        for filter in Filter::ALL {
            got.fill(0xDEAD_BEEF);
            exp.fill(0xDEAD_BEEF);
            apply_filter(filter, &src, &mut got, w, h);
            baseline_apply_filter(filter, &src, &mut exp, w, h);
            assert_eq!(got, exp, "filter {filter:?} mismatch at {w}x{h}");
        }
    }

    // Effects grid & burst contact sheet determinism and sanity.
    let src = make_prng_u32(160 * 120, 0x5555_AAAA);
    let mut grid = vec![0u32; 321 * 242];
    render_effects_grid(&src, 160, 120, &mut grid, 321, 242);
    assert!(grid.iter().any(|&p| p != 0));
    let (cw, ch, sheet) = compose_burst_contact_sheet([&src, &src, &src, &src], 160, 120);
    assert_eq!(sheet.len(), cw * ch);
}

#[test]
fn bit_exact_isp3a_fused_pipeline_and_shutter_modes() {
    let w = 97;
    let h = 65;
    let orig = make_prng_bytes(w * h * 4, 0x1234_5678_9ABC_DEF0);

    // Compare Live fused path vs separate estimate_exposure + estimate_white_balance + apply_rgba8.
    let mut isp_fused = Isp3aController::new(Isp3aConfig::default());
    let mut isp_sep = Isp3aController::new(Isp3aConfig::default());

    let mut f_fused = orig.clone();
    let mut f_sep = orig.clone();

    let rep = isp_fused.process_rgba8(&mut f_fused, w, h).unwrap();
    let exp_ae = isp_sep.estimate_exposure(&f_sep, w, h);
    let exp_wb = isp_sep.estimate_white_balance(&f_sep, w, h);
    exp_wb.apply_rgba8(&mut f_sep);

    assert_eq!(rep.exposure, exp_ae);
    assert_eq!(rep.white_balance, exp_wb);
    assert_eq!(f_fused, f_sep, "fused ISP 3A output must be bit-exact");

    // Identity WB is a strict no-op.
    let mut id_buf = orig.clone();
    WhiteBalanceGains::IDENTITY.apply_rgba8(&mut id_buf);
    assert_eq!(id_buf, orig);

    // BlurredMask parity on non-multiple block dimensions (97x65 with block_size=11).
    let mut b_buf = orig.clone();
    let mut isp_blur = Isp3aController::new(Isp3aConfig::default());
    isp_blur.set_privacy_shutter(PrivacyShutterMode::BlurredMask {
        block_size: 11,
        tint: [17, 33, 55, 255],
        tint_alpha: 90,
    });
    let rep_blur = isp_blur.process_rgba8(&mut b_buf, w, h).unwrap();
    assert!(rep_blur.shutter_enforced);
    assert!(!rep_blur.collar_override);
    // Every pixel in top-left 11x11 block must match.
    let first = &b_buf[0..4];
    for y in 0..11 {
        for x in 0..11 {
            let off = (y * w + x) * 4;
            assert_eq!(&b_buf[off..off + 4], first);
        }
    }
}

#[test]
fn bit_exact_synthetic_device_and_wire_encoding() {
    for &(w, h, fnum) in &[(4u16, 2u16, 0u64), (16, 12, 7), (320, 240, 42), (322, 18, 999)] {
        let dev = SyntheticUvcDevice::new(w, h, 30);
        let got = dev.generate_raw_yuy2_frame(fnum);
        // Reference calculation verbatim from original
        let mut exp = vec![0u8; w as usize * h as usize * 2];
        let shift = fnum.wrapping_mul(8) as u8;
        let width = w as usize;
        let pairs_per_row = width / 2;
        for y in 0..h as usize {
            for x in 0..pairs_per_row {
                let idx = (y * width + x * 2) * 2;
                let color_idx = ((x * 8) / pairs_per_row.max(1)) as u8;
                let (yv, uv, vv): (u8, u8, u8) = match color_idx.wrapping_add(shift / 32) % 4 {
                    0 => (128, 90, 240),
                    1 => (180, 54, 34),
                    2 => (80, 240, 110),
                    _ => (220, 128, 128),
                };
                exp[idx] = yv.wrapping_add((y % 16) as u8);
                exp[idx + 1] = uv;
                exp[idx + 2] = yv.wrapping_add((y % 16) as u8);
                exp[idx + 3] = vv;
            }
        }
        assert_eq!(got, exp, "SyntheticUvcDevice frame mismatch at {w}x{h} #{fnum}");
    }

    // WireMessage roundtrip with UVC 1.0 and UVC 1.1 probe controls.
    let mut ctrl11 = VideoProbeCommitControl::default();
    ctrl11.dw_clock_frequency = Some(48_000_000);
    ctrl11.bm_framing_info = Some(0x03);
    ctrl11.b_prefered_version = Some(1);
    ctrl11.b_min_version = Some(1);
    ctrl11.b_max_version = Some(1);
    for msg in [
        WireMessage::ProbeReq(VideoProbeCommitControl::default()),
        WireMessage::ProbeResp(ctrl11),
        WireMessage::CommitReq(ctrl11),
        WireMessage::CommitAck(0),
        WireMessage::StartStream,
        WireMessage::StopStream,
        WireMessage::UvcPacket(vec![1, 2, 3, 4, 5]),
    ] {
        let enc = msg.try_encode().unwrap();
        assert_eq!(enc, msg.encode());
        let (dec, consumed) = WireMessage::decode_one(&enc).unwrap().unwrap();
        assert_eq!(consumed, enc.len());
        assert_eq!(dec, msg);
    }
}

// ============================================================================
// 2. Malformed / truncated USB packets, descriptors, and DoS safety tests
// ============================================================================

#[test]
fn malformed_usb_packets_descriptors_and_recycle_safety() {
    // 1. Truncated & malformed UVC payload headers (both legacy and UVC 1.5).
    for bad in [&[][..], &[2], &[0, 0], &[1, 0], &[12, 0x0C, 1, 2], &[4, HEADER_INFO_PTS, 1, 2]] {
        assert!(UvcPayloadHeader::parse(bad).is_err());
        assert!(UvcPacketHeader::parse(bad).is_err());
    }

    // 2. Oversize frame DoS & ERR bit taint recovery with buffer recycling active.
    let mut legacy = UvcStreamAssembler::new(64);
    let mut v15 = UvcFrameAssembler::new(UvcPixelFormat::Yuy2, 64);

    // Attempt to recycle an attacker-sized buffer (> 2*max_frame): must be silently dropped, not retained.
    legacy.recycle_buffer(Vec::with_capacity(4096));
    v15.recycle_buffer(Vec::with_capacity(4096));

    // Normal frame 0 -> recycle -> normal frame 1 reuses allocation.
    let mut p0 = vec![2u8, HEADER_INFO_EOF];
    p0.extend_from_slice(&[0xAA; 32]);
    let f0 = legacy.push_packet(&p0).unwrap().unwrap();
    assert_eq!(f0.data.len(), 32);
    let ptr0 = f0.data.as_ptr();
    legacy.recycle_buffer(f0.data);

    let mut p1 = vec![2u8, HEADER_INFO_FID | HEADER_INFO_EOF];
    p1.extend_from_slice(&[0xBB; 32]);
    let f1 = legacy.push_packet(&p1).unwrap().unwrap();
    assert_eq!(f1.data.len(), 32);
    assert_eq!(f1.data.as_ptr(), ptr0, "legacy assembler should reuse recycled buffer");

    // Same zero-alloc reuse verification on UvcFrameAssembler.
    let mut q0 = vec![2u8, BFH_EOF];
    q0.extend_from_slice(&[0xCC; 32]);
    let af0: AssembledFrame = v15.push_packet(&q0).unwrap().unwrap();
    let aptr0 = af0.data.as_ptr();
    v15.recycle_buffer(af0.data);

    let mut q1 = vec![2u8, BFH_FID | BFH_EOF];
    q1.extend_from_slice(&[0xDD; 32]);
    let af1 = v15.push_packet(&q1).unwrap().unwrap();
    assert_eq!(af1.data.as_ptr(), aptr0, "uvc15 assembler should reuse recycled buffer");

    // Oversize DoS packet rejected cleanly even after recycling.
    let mut huge_pkt = vec![2u8, 0];
    huge_pkt.extend_from_slice(&[0xEE; 65]);
    assert_eq!(legacy.push_packet(&huge_pkt), Err(StreamError::FrameTooLarge));
    assert_eq!(v15.push_packet(&huge_pkt), Err(UvcPipelineError::FrameTooLarge));

    // ERR bit packet rejected cleanly.
    assert_eq!(legacy.push_packet(&[2, HEADER_INFO_ERR, 1, 2]), Err(StreamError::CorruptFrame));
    assert_eq!(v15.push_packet(&[2, BFH_ERR, 1, 2]), Err(UvcPipelineError::CorruptPacketErrorBit));

    // 3. Truncated descriptor & control blocks rejected.
    let dev = SyntheticUvcDevice::new(640, 480, 30);
    let desc = dev.binary_descriptors();
    assert!(parse_descriptors(&desc).is_ok());
    assert!(matches!(parse_descriptors(&desc[..15]), Err(DescriptorError::Truncated | DescriptorError::InvalidLength | DescriptorError::MissingVideoStreaming)));
    assert_eq!(VideoProbeCommitControl::decode(&[0u8; 29]), Err(ControlError::BufferTooShort));

    // 4. Pixel bounds / overflow / non-JPEG safety checks preserved.
    let mut out32 = [0u32; 4];
    let mut out8 = [0u8; 16];
    assert_eq!(yuy2_to_argb(&[0; 8], 3, 2, &mut out32), Err(PixelError::InvalidDimensions));
    assert_eq!(nv12_to_argb(&[0; 6], 2, 3, &mut out32), Err(PixelError::InvalidDimensions));
    assert_eq!(yuy2_to_argb(&[0; 2], 2, 2, &mut out32), Err(PixelError::BufferTooShort));
    assert_eq!(nv12_to_argb(&[0; 6], 2, 2, &mut out32[..2]), Err(PixelError::BufferTooSmall));
    assert_eq!(
        yuy2_to_rgba8(&[0; 4], 2, 2, ColorMatrix::Bt709, &mut out8),
        Err(UvcPipelineError::InputBufferTooShort)
    );
    assert_eq!(
        nv12_to_rgba8(&[0; 6], 2, 2, ColorMatrix::Bt601, &mut out8[..8]),
        Err(UvcPipelineError::OutputBufferTooSmall)
    );
    assert_eq!(mjpeg_to_argb(b"\x89PNG\r\n\x1a\n\x00\x00", &mut out32), Err(PixelError::MjpegDecodeFailed));
    let in32 = [0u32; 4];
    assert_eq!(scale_argb_fit(&in32, usize::MAX, 2, &mut out32, 2, 2), (0, 0, 0, 0));

    // Valid UVC 1.5 SCR field extraction sanity.
    let scr_hdr = UvcPacketHeader {
        header_len: 12,
        info_bits: 0,
        fid: true,
        eof: false,
        pts: Some(12345),
        scr: Some(UvcScr { stc: 99, sof_token: 7, raw_sof_field: 0x8007 }),
        still_image: false,
        error: false,
        end_of_header: true,
    };
    let parsed = UvcPacketHeader::parse(&scr_hdr.encode()).unwrap();
    assert_eq!(parsed.scr.unwrap().sof_token, 7);
}

// ============================================================================
// 3. Release-mode BEFORE -> AFTER benchmarks (black_box)
// ============================================================================

fn measure_bench<F1: FnMut(), F2: FnMut()>(
    name: &str,
    iters: usize,
    mut before_fn: F1,
    mut after_fn: F2,
) {
    // Warmup
    before_fn();
    after_fn();

    let rounds = if cfg!(debug_assertions) { 1 } else { 3 };
    let mut b_samples = [0.0f64; 3];
    let mut a_samples = [0.0f64; 3];

    for r in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..iters {
            before_fn();
        }
        b_samples[r] = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            after_fn();
        }
        a_samples[r] = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
    }

    let (before_us, after_us) = if rounds == 3 {
        b_samples.sort_by(|a, b| a.total_cmp(b));
        a_samples.sort_by(|a, b| a.total_cmp(b));
        (b_samples[1], a_samples[1])
    } else {
        (b_samples[0], a_samples[0])
    };
    let speedup = before_us / after_us.max(1e-9);
    println!(
        "[BENCH] {name:<36} BEFORE={before_us:8.1} us  AFTER={after_us:8.1} us  SPEEDUP={speedup:6.2}x"
    );
}

#[test]
fn bench_uvc_before_after_speedups() {
    let w = 640usize;
    let h = 480usize;
    let yuy2 = make_prng_bytes(w * h * 2, 0xA11CE);
    let nv12 = make_prng_bytes(w * h * 3 / 2, 0xB0B0);
    let rgba = make_prng_bytes(w * h * 4, 0xC0FFEE);
    let argb_src = make_prng_u32(w * h, 0xFEED_FACE);

    let out_argb = vec![0u32; w * h];
    let out_rgba = vec![0u8; w * h * 4];
    let out_yuy2 = vec![0u8; w * h * 2];
    let out_nv12 = vec![0u8; w * h * 3 / 2];

    let iters = if cfg!(debug_assertions) { 2 } else { 40 };

    // 1. YUY2 -> ARGB (640x480)
    {
        let mut o1 = out_argb.clone();
        let mut o2 = out_argb.clone();
        measure_bench(
            "yuy2_to_argb (640x480)",
            iters,
            || {
                baseline_yuy2_to_argb(black_box(&yuy2), w, h, black_box(&mut o1));
            },
            || {
                yuy2_to_argb(black_box(&yuy2), w, h, black_box(&mut o2)).unwrap();
            },
        );
        assert_eq!(o1, o2);
    }

    // 2. NV12 -> ARGB (640x480)
    {
        let mut o1 = out_argb.clone();
        let mut o2 = out_argb.clone();
        measure_bench(
            "nv12_to_argb (640x480)",
            iters,
            || {
                baseline_nv12_to_argb(black_box(&nv12), w, h, black_box(&mut o1));
            },
            || {
                nv12_to_argb(black_box(&nv12), w, h, black_box(&mut o2)).unwrap();
            },
        );
        assert_eq!(o1, o2);
    }

    // 3. NV12 -> RGBA8 BT.709 (640x480)
    {
        let mut o1 = out_rgba.clone();
        let mut o2 = out_rgba.clone();
        measure_bench(
            "nv12_to_rgba8_bt709 (640x480)",
            iters,
            || {
                baseline_nv12_to_rgba8(black_box(&nv12), w, h, ColorMatrix::Bt709, black_box(&mut o1));
            },
            || {
                nv12_to_rgba8(black_box(&nv12), w, h, ColorMatrix::Bt709, black_box(&mut o2)).unwrap();
            },
        );
        assert_eq!(o1, o2);
    }

    // 4. YUY2 -> RGBA8 BT.709 (640x480)
    {
        let mut o1 = out_rgba.clone();
        let mut o2 = out_rgba.clone();
        measure_bench(
            "yuy2_to_rgba8_bt709 (640x480)",
            iters,
            || {
                baseline_yuy2_to_rgba8(black_box(&yuy2), w, h, ColorMatrix::Bt709, black_box(&mut o1));
            },
            || {
                yuy2_to_rgba8(black_box(&yuy2), w, h, ColorMatrix::Bt709, black_box(&mut o2)).unwrap();
            },
        );
        assert_eq!(o1, o2);
    }

    // 5. RGBA -> NV12 (640x480)
    {
        let mut o1 = out_nv12.clone();
        let mut o2 = out_nv12.clone();
        measure_bench(
            "rgba_to_nv12 (640x480)",
            iters,
            || {
                baseline_rgba_to_nv12(black_box(&rgba), w, h, black_box(&mut o1));
            },
            || {
                rgba_to_nv12(black_box(&rgba), w, h, black_box(&mut o2)).unwrap();
            },
        );
        assert_eq!(o1, o2);
    }

    // 6. RGBA -> YUY2 (640x480)
    {
        let mut o1 = out_yuy2.clone();
        let mut o2 = out_yuy2.clone();
        measure_bench(
            "rgba_to_yuy2 (640x480)",
            iters,
            || {
                baseline_rgba_to_yuy2(black_box(&rgba), w, h, black_box(&mut o1));
            },
            || {
                rgba_to_yuy2(black_box(&rgba), w, h, black_box(&mut o2)).unwrap();
            },
        );
        assert_eq!(o1, o2);
    }

    // 7. scale_argb_fit (640x480 -> 960x540)
    {
        let mut d1 = vec![0u32; 960 * 540];
        let mut d2 = vec![0u32; 960 * 540];
        measure_bench(
            "scale_argb_fit (640x480->960x540)",
            iters,
            || {
                black_box(baseline_scale_argb_fit(black_box(&argb_src), w, h, black_box(&mut d1), 960, 540));
            },
            || {
                black_box(scale_argb_fit(black_box(&argb_src), w, h, black_box(&mut d2), 960, 540));
            },
        );
        assert_eq!(d1, d2);
    }

    // 8. PhotoBooth Filter::Noir (640x480)
    {
        let mut d1 = vec![0u32; w * h];
        let mut d2 = vec![0u32; w * h];
        measure_bench(
            "photobooth::Noir (640x480)",
            iters,
            || {
                baseline_apply_filter(Filter::Noir, black_box(&argb_src), black_box(&mut d1), w, h);
            },
            || {
                apply_filter(Filter::Noir, black_box(&argb_src), black_box(&mut d2), w, h);
            },
        );
        assert_eq!(d1, d2);
    }

    // 9. PhotoBooth Filter::Bulge (640x480)
    {
        let mut d1 = vec![0u32; w * h];
        let mut d2 = vec![0u32; w * h];
        measure_bench(
            "photobooth::Bulge (640x480)",
            iters,
            || {
                baseline_apply_filter(Filter::Bulge, black_box(&argb_src), black_box(&mut d1), w, h);
            },
            || {
                apply_filter(Filter::Bulge, black_box(&argb_src), black_box(&mut d2), w, h);
            },
        );
        assert_eq!(d1, d2);
    }

    // 10. PhotoBooth Filter::Comic (640x480)
    {
        let mut d1 = vec![0u32; w * h];
        let mut d2 = vec![0u32; w * h];
        measure_bench(
            "photobooth::Comic (640x480)",
            iters,
            || {
                baseline_apply_filter(Filter::Comic, black_box(&argb_src), black_box(&mut d1), w, h);
            },
            || {
                apply_filter(Filter::Comic, black_box(&argb_src), black_box(&mut d2), w, h);
            },
        );
        assert_eq!(d1, d2);
    }

    // 11. ISP 3A Live pipeline (640x480)
    {
        let mut f1 = rgba.clone();
        let mut f2 = rgba.clone();
        let mut isp = Isp3aController::new(Isp3aConfig::default());
        measure_bench(
            "isp_3a::process_rgba8 (640x480)",
            iters,
            || {
                f1.copy_from_slice(&rgba);
                black_box(baseline_isp_meter_and_apply(black_box(&mut f1), 280, 256, 230));
            },
            || {
                f2.copy_from_slice(&rgba);
                black_box(isp.process_rgba8(black_box(&mut f2), w, h).unwrap());
            },
        );
    }

    // 12. UvcStreamAssembler reassembly (640x480 YUY2 = 614,400 B across 607 packets)
    {
        let mut dev = SyntheticUvcDevice::new(w as u16, h as u16, 30);
        let pkts_a = dev.next_frame_packets();
        let pkts_b = dev.next_frame_packets();
        let mut b_asm = BaselineStreamAssembler::new(2 * 1024 * 1024);
        let mut opt_asm = UvcStreamAssembler::new(2 * 1024 * 1024);
        let mut toggle_b = false;
        let mut toggle_o = false;

        measure_bench(
            "stream_reassembly (640x480 YUY2)",
            iters,
            || {
                let pkts = if toggle_b { &pkts_b } else { &pkts_a };
                toggle_b = !toggle_b;
                let mut frame = None;
                for p in pkts {
                    if let Some(f) = b_asm.push_packet(black_box(p)).unwrap() {
                        frame = Some(f);
                    }
                }
                black_box(frame.unwrap());
            },
            || {
                let pkts = if toggle_o { &pkts_b } else { &pkts_a };
                toggle_o = !toggle_o;
                let mut frame = None;
                for p in pkts {
                    if let Some(f) = opt_asm.push_packet(black_box(p)).unwrap() {
                        frame = Some(f);
                    }
                }
                let f = black_box(frame.unwrap());
                opt_asm.recycle_buffer(f.data);
            },
        );
    }

    // 13. render_effects_grid (320x240 -> 640x480, 9 filters + downsampling)
    {
        let grid_src = make_prng_u32(320 * 240, 0xCAFE_1234);
        let mut g_before = vec![0u32; 640 * 480];
        let mut g_after = vec![0u32; 640 * 480];
        let grid_iters = if cfg!(debug_assertions) { 1 } else { 10 };
        measure_bench(
            "photobooth::render_effects_grid",
            grid_iters,
            || {
                // Baseline: 9x u128-division downsamples + baseline_apply_filter per tile
                let (src_w, src_h, dst_w, dst_h) = (320usize, 240usize, 640usize, 480usize);
                let cell_w = dst_w / 3;
                let cell_h = dst_h / 3;
                let mut cell_buf = vec![0u32; (dst_w - 2 * cell_w) * (dst_h - 2 * cell_h)];
                let mut filt_buf = vec![0u32; cell_buf.len()];
                for row_idx in 0..3 {
                    for col_idx in 0..3 {
                        let filter = Filter::ALL[row_idx * 3 + col_idx];
                        let x0 = col_idx * cell_w;
                        let y0 = row_idx * cell_h;
                        let x1 = if col_idx == 2 { dst_w } else { (col_idx + 1) * cell_w };
                        let y1 = if row_idx == 2 { dst_h } else { (row_idx + 1) * cell_h };
                        let cur_w = x1 - x0;
                        let cur_h = y1 - y0;
                        for cy in 0..cur_h {
                            let sy = ((cy as u128 * src_h as u128) / cur_h as u128) as usize;
                            for cx in 0..cur_w {
                                let sx = ((cx as u128 * src_w as u128) / cur_w as u128) as usize;
                                cell_buf[cy * cur_w + cx] = grid_src[sy * src_w + sx];
                            }
                        }
                        baseline_apply_filter(filter, &cell_buf[..cur_w * cur_h], &mut filt_buf[..cur_w * cur_h], cur_w, cur_h);
                        for cy in 0..cur_h {
                            let dst_off = (y0 + cy) * dst_w + x0;
                            g_before[dst_off..dst_off + cur_w].copy_from_slice(&filt_buf[cy * cur_w..(cy + 1) * cur_w]);
                        }
                    }
                }
                black_box(&mut g_before);
            },
            || {
                render_effects_grid(black_box(&grid_src), 320, 240, black_box(&mut g_after), 640, 480);
            },
        );
    }

    // Keep out_argb/out_rgba/out_yuy2/out_nv12 referenced cleanly
    black_box((out_argb.len(), out_rgba.len(), out_yuy2.len(), out_nv12.len()));
}
