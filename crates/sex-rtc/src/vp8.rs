// SPDX-License-Identifier: GPL-3.0-only
//! A small VP8 encoder (RFC 6386) for sending the camera when no libvpx is built in.
//!
//! Key frames code every macroblock with 16x16 DC prediction. Inter frames keep a
//! macroblock that barely changed as a skipped ZEROMV copy of the last frame, and code
//! the others as ZEROMV plus residual or as DC prediction plus residual, whichever
//! predicts better. No loop filter, one token partition, default probabilities. That is
//! conditional replenishment with a real transform: fine for a talking head, and every
//! VP8 decoder plays it. The reconstruction here is the decoder's, bit for bit.
use crate::vp8_tables::*;
use alloc::vec;
use alloc::vec::Vec;

/// The boolean entropy coder (RFC 6386 section 7), as libvpx writes it.
pub struct BoolEncoder {
    out: Vec<u8>,
    low: u32,
    range: u32,
    count: i32,
}

impl Default for BoolEncoder {
    fn default() -> Self { Self::new() }
}

impl BoolEncoder {
    pub fn new() -> Self { BoolEncoder { out: Vec::new(), low: 0, range: 255, count: -24 } }
    pub fn with_capacity(cap: usize) -> Self { BoolEncoder { out: Vec::with_capacity(cap), low: 0, range: 255, count: -24 } }
    #[inline(always)]
    pub fn put(&mut self, bit: bool, prob: u8) {
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        if bit { self.low = self.low.wrapping_add(split); self.range -= split; } else { self.range = split; }
        let mut shift = self.range.leading_zeros() as i32 - 24;
        self.range <<= shift;
        self.count += shift;
        if self.count >= 0 {
            let offset = shift - self.count;
            if (self.low << (offset - 1)) & 0x8000_0000 != 0 {
                // Carry into what is already written.
                let mut x = self.out.len();
                while x > 0 && self.out[x - 1] == 0xff { self.out[x - 1] = 0; x -= 1; }
                if x > 0 { self.out[x - 1] += 1; }
            }
            self.out.push((self.low >> (24 - offset)) as u8);
            self.low = (self.low << offset) & 0xff_ffff;
            shift = self.count;
            self.count -= 8;
        }
        self.low <<= shift;
    }
    #[inline]
    pub fn literal(&mut self, v: u32, bits: u32) {
        for i in (0..bits).rev() { self.put((v >> i) & 1 != 0, 128); }
    }
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 { self.put(false, 128); }
        self.out
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode { Intra, Inter }

#[derive(Clone)]
struct Mb {
    mode: Mode,
    skip: bool,
    /// 0..16 Y, 16..20 U, 20..24 V, 24 Y2; quantized, raster order.
    coeffs: [[i16; 16]; 25],
}

impl Default for Mb {
    fn default() -> Self {
        Mb { mode: Mode::Intra, skip: true, coeffs: [[0; 16]; 25] }
    }
}

struct Quant {
    y_ac: i32, y2_dc: i32, y2_ac: i32, uv_dc: i32, uv_ac: i32,
    y_ac_inv: u64, y2_dc_inv: u64, y2_ac_inv: u64, uv_dc_inv: u64, uv_ac_inv: u64,
    y_ac_bias: i32, y2_dc_bias: i32, y2_ac_bias: i32, uv_dc_bias: i32, uv_ac_bias: i32,
}

#[inline(always)]
fn inv_u32(d: i32) -> u64 { ((1u64 << 32) + d as u64 - 1) / d as u64 }

fn quant(q: usize) -> Quant {
    let q = q.min(127);
    let y_ac = AC_QUANT[q];
    let y2_dc = DC_QUANT[q] * 2;
    let y2_ac = (AC_QUANT[q] * 155 / 100).max(8);
    let uv_dc = DC_QUANT[q].min(132);
    let uv_ac = AC_QUANT[q];
    Quant {
        y_ac, y2_dc, y2_ac, uv_dc, uv_ac,
        y_ac_inv: inv_u32(y_ac), y2_dc_inv: inv_u32(y2_dc), y2_ac_inv: inv_u32(y2_ac),
        uv_dc_inv: inv_u32(uv_dc), uv_ac_inv: inv_u32(uv_ac),
        y_ac_bias: y_ac / 3, y2_dc_bias: y2_dc / 2, y2_ac_bias: y2_ac / 3,
        uv_dc_bias: uv_dc / 2, uv_ac_bias: uv_ac / 3,
    }
}

/// A picture in 4:2:0, macroblock aligned.
#[derive(Clone)]
pub struct Planes { pub w: usize, pub h: usize, pub y: Vec<u8>, pub u: Vec<u8>, pub v: Vec<u8> }

impl Planes {
    pub fn new(w: usize, h: usize) -> Planes {
        Planes { w, h, y: vec![0; w * h], u: vec![0; w * h / 4], v: vec![0; w * h / 4] }
    }
}

/// ARGB (0xAARRGGBB) pixels of `w` x `h` into BT.601 4:2:0 planes of `pw` x `ph`
/// (at least as big; the edges repeat).
pub fn argb_to_planes(px: &[u32], w: usize, h: usize, out: &mut Planes) {
    let (pw, ph) = (out.w, out.h);
    if w == 0 || h == 0 || px.len() < w.saturating_mul(h) { return; }
    let cw = pw / 2;
    let w_even = w.min(pw) & !1;
    let h_even = h.min(ph) & !1;

    // Fast interior pass: single read of each 2x2 ARGB block produces 4 Y + 1 U + 1 V.
    for cy in 0..h_even / 2 {
        let y0 = cy * 2;
        let y1 = y0 + 1;
        let src0 = &px[y0 * w..y0 * w + w_even];
        let src1 = &px[y1 * w..y1 * w + w_even];
        let (y_top, y_bot) = out.y[y0 * pw..(y1 + 1) * pw].split_at_mut(pw);
        let dst_y0 = &mut y_top[..w_even];
        let dst_y1 = &mut y_bot[..w_even];
        let dst_u = &mut out.u[cy * cw..cy * cw + w_even / 2];
        let dst_v = &mut out.v[cy * cw..cy * cw + w_even / 2];
        for cx in 0..w_even / 2 {
            let x0 = cx * 2;
            let x1 = x0 + 1;
            let p00 = src0[x0];
            let p01 = src0[x1];
            let p10 = src1[x0];
            let p11 = src1[x1];
            let (r00, g00, b00) = (((p00 >> 16) & 255) as i32, ((p00 >> 8) & 255) as i32, (p00 & 255) as i32);
            let (r01, g01, b01) = (((p01 >> 16) & 255) as i32, ((p01 >> 8) & 255) as i32, (p01 & 255) as i32);
            let (r10, g10, b10) = (((p10 >> 16) & 255) as i32, ((p10 >> 8) & 255) as i32, (p10 & 255) as i32);
            let (r11, g11, b11) = (((p11 >> 16) & 255) as i32, ((p11 >> 8) & 255) as i32, (p11 & 255) as i32);
            dst_y0[x0] = (((66 * r00 + 129 * g00 + 25 * b00 + 128) >> 8) + 16) as u8;
            dst_y0[x1] = (((66 * r01 + 129 * g01 + 25 * b01 + 128) >> 8) + 16) as u8;
            dst_y1[x0] = (((66 * r10 + 129 * g10 + 25 * b10 + 128) >> 8) + 16) as u8;
            dst_y1[x1] = (((66 * r11 + 129 * g11 + 25 * b11 + 128) >> 8) + 16) as u8;
            let r = (r00 + r01 + r10 + r11) >> 2;
            let g = (g00 + g01 + g10 + g11) >> 2;
            let b = (b00 + b01 + b10 + b11) >> 2;
            dst_u[cx] = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
            dst_v[cx] = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
        }
    }

    // Right and bottom edge-repeat padding when pw > w_even or ph > h_even.
    if w_even < pw || h_even < ph {
        let at = |x: usize, y: usize| px[y.min(h - 1) * w + x.min(w - 1)];
        let rgb_y = |p: u32| -> u8 {
            let (r, g, b) = (((p >> 16) & 255) as i32, ((p >> 8) & 255) as i32, (p & 255) as i32);
            (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16) as u8
        };
        for y in 0..h_even {
            let row = &mut out.y[y * pw..y * pw + pw];
            for x in w_even..pw { row[x] = rgb_y(at(x, y)); }
        }
        for y in h_even..ph {
            let row = &mut out.y[y * pw..y * pw + pw];
            for x in 0..pw { row[x] = rgb_y(at(x, y)); }
        }
        let chroma_at = |cx: usize, cy: usize| -> (u8, u8) {
            let (mut r, mut g, mut b) = (0, 0, 0);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = at(2 * cx + dx, 2 * cy + dy);
                r += ((p >> 16) & 255) as i32;
                g += ((p >> 8) & 255) as i32;
                b += (p & 255) as i32;
            }
            let (r, g, b) = (r >> 2, g >> 2, b >> 2);
            (
                (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8,
                (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255) as u8,
            )
        };
        for cy in 0..h_even / 2 {
            for cx in w_even / 2..cw {
                let (u, v) = chroma_at(cx, cy);
                out.u[cy * cw + cx] = u;
                out.v[cy * cw + cx] = v;
            }
        }
        for cy in h_even / 2..ph / 2 {
            for cx in 0..cw {
                let (u, v) = chroma_at(cx, cy);
                out.u[cy * cw + cx] = u;
                out.v[cy * cw + cx] = v;
            }
        }
    }
}

/// 4:2:0 planes back to ARGB, `w` x `h` cut from the top left.
pub fn planes_to_argb(p: &Planes, w: usize, h: usize, out: &mut Vec<u32>) {
    out.resize(w * h, 0);
    let mw = w.min(p.w);
    let mh = h.min(p.h);
    let cw = p.w / 2;
    let mw_even = mw & !1;
    let mh_even = mh & !1;
    #[inline(always)]
    fn yuv_px(y: u8, dr: i32, dg: i32, db: i32) -> u32 {
        let c = 298 * (y as i32 - 16);
        let r = ((c + dr) >> 8).clamp(0, 255) as u32;
        let g = ((c + dg) >> 8).clamp(0, 255) as u32;
        let b = ((c + db) >> 8).clamp(0, 255) as u32;
        0xff00_0000 | (r << 16) | (g << 8) | b
    }
    for cy in 0..mh_even / 2 {
        let y0 = cy * 2;
        let y1 = y0 + 1;
        let py0 = &p.y[y0 * p.w..y0 * p.w + mw_even];
        let py1 = &p.y[y1 * p.w..y1 * p.w + mw_even];
        let pu = &p.u[cy * cw..cy * cw + mw_even / 2];
        let pv = &p.v[cy * cw..cy * cw + mw_even / 2];
        let (o_top, o_bot) = out[y0 * w..(y1 + 1) * w].split_at_mut(w);
        let out0 = &mut o_top[..mw_even];
        let out1 = &mut o_bot[..mw_even];
        for cx in 0..mw_even / 2 {
            let d = pu[cx] as i32 - 128;
            let e = pv[cx] as i32 - 128;
            let dr = 409 * e + 128;
            let dg = -100 * d - 208 * e + 128;
            let db = 516 * d + 128;
            let x0 = cx * 2;
            let x1 = x0 + 1;
            out0[x0] = yuv_px(py0[x0], dr, dg, db);
            out0[x1] = yuv_px(py0[x1], dr, dg, db);
            out1[x0] = yuv_px(py1[x0], dr, dg, db);
            out1[x1] = yuv_px(py1[x1], dr, dg, db);
        }
        if mw_even < mw {
            let x = mw_even;
            let d = p.u[cy * cw + x / 2] as i32 - 128;
            let e = p.v[cy * cw + x / 2] as i32 - 128;
            let dr = 409 * e + 128;
            let dg = -100 * d - 208 * e + 128;
            let db = 516 * d + 128;
            o_top[x] = yuv_px(p.y[y0 * p.w + x], dr, dg, db);
            o_bot[x] = yuv_px(p.y[y1 * p.w + x], dr, dg, db);
        }
    }
    if mh_even < mh {
        let y = mh_even;
        let cy = y / 2;
        for x in 0..mw {
            let d = p.u[cy * cw + x / 2] as i32 - 128;
            let e = p.v[cy * cw + x / 2] as i32 - 128;
            let dr = 409 * e + 128;
            let dg = -100 * d - 208 * e + 128;
            let db = 516 * d + 128;
            out[y * w + x] = yuv_px(p.y[y * p.w + x], dr, dg, db);
        }
    }
}

fn fdct(input: &[i32; 16], out: &mut [i32; 16]) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let ip = &input[i * 4..i * 4 + 4];
        let a1 = (ip[0] + ip[3]) * 8;
        let b1 = (ip[1] + ip[2]) * 8;
        let c1 = (ip[1] - ip[2]) * 8;
        let d1 = (ip[0] - ip[3]) * 8;
        t[i * 4] = a1 + b1;
        t[i * 4 + 2] = a1 - b1;
        t[i * 4 + 1] = (c1 * 2217 + d1 * 5352 + 14500) >> 12;
        t[i * 4 + 3] = (d1 * 2217 - c1 * 5352 + 7500) >> 12;
    }
    for i in 0..4 {
        let a1 = t[i] + t[12 + i];
        let b1 = t[4 + i] + t[8 + i];
        let c1 = t[4 + i] - t[8 + i];
        let d1 = t[i] - t[12 + i];
        out[i] = (a1 + b1 + 7) >> 4;
        out[8 + i] = (a1 - b1 + 7) >> 4;
        out[4 + i] = ((c1 * 2217 + d1 * 5352 + 12000) >> 16) + (d1 != 0) as i32;
        out[12 + i] = (d1 * 2217 - c1 * 5352 + 51000) >> 16;
    }
}

fn fwht(input: &[i32; 16], out: &mut [i32; 16]) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let ip = &input[i * 4..i * 4 + 4];
        let a1 = (ip[0] + ip[2]) * 4;
        let d1 = (ip[1] + ip[3]) * 4;
        let c1 = (ip[1] - ip[3]) * 4;
        let b1 = (ip[0] - ip[2]) * 4;
        t[i * 4] = a1 + d1 + (a1 != 0) as i32;
        t[i * 4 + 1] = b1 + c1;
        t[i * 4 + 2] = b1 - c1;
        t[i * 4 + 3] = a1 - d1;
    }
    for i in 0..4 {
        let a1 = t[i] + t[8 + i];
        let d1 = t[4 + i] + t[12 + i];
        let c1 = t[4 + i] - t[12 + i];
        let b1 = t[i] - t[8 + i];
        let mut v = [a1 + d1, b1 + c1, b1 - c1, a1 - d1];
        for x in v.iter_mut() { *x += (*x < 0) as i32; }
        out[i] = (v[0] + 3) >> 3;
        out[4 + i] = (v[1] + 3) >> 3;
        out[8 + i] = (v[2] + 3) >> 3;
        out[12 + i] = (v[3] + 3) >> 3;
    }
}

/// The decoder's inverse DCT (RFC 6386 14.3).
pub fn idct(b: &mut [i32; 16]) {
    const C1: i64 = 20091;
    const C2: i64 = 35468;
    for i in 0..4 {
        let f = |k: usize| b[k] as i64;
        let a1 = f(i) + f(8 + i);
        let b1 = f(i) - f(8 + i);
        let c1 = ((f(4 + i) * C2) >> 16) - (f(12 + i) + ((f(12 + i) * C1) >> 16));
        let d1 = (f(4 + i) + ((f(4 + i) * C1) >> 16)) + ((f(12 + i) * C2) >> 16);
        b[i] = (a1 + d1) as i32;
        b[4 + i] = (b1 + c1) as i32;
        b[12 + i] = (a1 - d1) as i32;
        b[8 + i] = (b1 - c1) as i32;
    }
    for i in 0..4 {
        let f = |k: usize| b[4 * i + k] as i64;
        let a1 = f(0) + f(2);
        let b1 = f(0) - f(2);
        let c1 = ((f(1) * C2) >> 16) - (f(3) + ((f(3) * C1) >> 16));
        let d1 = (f(1) + ((f(1) * C1) >> 16)) + ((f(3) * C2) >> 16);
        b[4 * i] = ((a1 + d1 + 4) >> 3) as i32;
        b[4 * i + 3] = ((a1 - d1 + 4) >> 3) as i32;
        b[4 * i + 1] = ((b1 + c1 + 4) >> 3) as i32;
        b[4 * i + 2] = ((b1 - c1 + 4) >> 3) as i32;
    }
}

/// The decoder's inverse Walsh-Hadamard transform (14.3).
pub fn iwht(b: &mut [i32; 16]) {
    for i in 0..4 {
        let a1 = b[i] + b[12 + i];
        let b1 = b[4 + i] + b[8 + i];
        let c1 = b[4 + i] - b[8 + i];
        let d1 = b[i] - b[12 + i];
        b[i] = a1 + b1;
        b[4 + i] = c1 + d1;
        b[8 + i] = a1 - b1;
        b[12 + i] = d1 - c1;
    }
    for r in b.chunks_exact_mut(4) {
        let a1 = r[0] + r[3];
        let b1 = r[1] + r[2];
        let c1 = r[1] - r[2];
        let d1 = r[0] - r[3];
        r[0] = (a1 + b1 + 3) >> 3;
        r[1] = (c1 + d1 + 3) >> 3;
        r[2] = (a1 - b1 + 3) >> 3;
        r[3] = (d1 - c1 + 3) >> 3;
    }
}

#[inline(always)]
fn quantize_fast(c: i32, inv: u64, bias: i32) -> i16 {
    let a = c.unsigned_abs() as i32;
    let q = ((((a + bias) as u64 * inv) >> 32) as i32).min(2048);
    (if c < 0 { -q } else { q }) as i16
}

pub struct Encoded { pub data: Vec<u8>, pub keyframe: bool }

pub struct Encoder {
    /// The picture size coded in the stream.
    pub width: usize,
    pub height: usize,
    mbw: usize,
    mbh: usize,
    src: Planes,
    reference: Planes,
    cur: Planes,
    mbs: Vec<Mb>,
    above: Vec<[bool; 9]>,
    have_reference: bool,
    /// Quantizer index 0..=127 (lower is better and bigger).
    pub q: usize,
    pub frames: u64,
    pub keyframe_interval: u64,
    since_key: u64,
    want_key: bool,
    target_bps: u32,
    fps: u32,
}

impl Encoder {
    pub fn new(width: usize, height: usize) -> Encoder {
        let (width, height) = (width.clamp(16, 16383) & !1, height.clamp(16, 16383) & !1);
        let (mbw, mbh) = (width.div_ceil(16), height.div_ceil(16));
        let p = Planes::new(mbw * 16, mbh * 16);
        Encoder {
            width, height, mbw, mbh, src: p.clone(), reference: p.clone(), cur: p,
            mbs: vec![Mb::default(); mbw * mbh], above: vec![[false; 9]; mbw],
            have_reference: false, q: 40, frames: 0,
            keyframe_interval: 600, since_key: 0, want_key: true, target_bps: 600_000, fps: 15,
        }
    }
    /// The next frame is a key frame (a PLI or FIR came).
    pub fn request_keyframe(&mut self) { self.want_key = true; }
    /// Rate control aims each frame at `bps / fps`.
    pub fn set_rate(&mut self, bps: u32, fps: u32) { self.target_bps = bps.max(30_000); self.fps = fps.clamp(1, 60); }
    /// What the decoder will show for the last frame (macroblock aligned).
    pub fn reconstruction(&self) -> &Planes { &self.reference }

    pub fn encode_argb(&mut self, px: &[u32], w: usize, h: usize) -> Encoded {
        let mut src = core::mem::replace(&mut self.src, Planes::new(0, 0));
        argb_to_planes(px, w, h, &mut src);
        let e = self.encode_planes(&src);
        self.src = src;
        e
    }

    /// One picture, already macroblock-aligned 4:2:0 of this encoder's padded size.
    pub fn encode_planes(&mut self, src: &Planes) -> Encoded {
        let key = self.want_key || !self.have_reference || self.since_key >= self.keyframe_interval;
        let qi = self.q;
        let qt = quant(qi);
        let total_mbs = self.mbw * self.mbh;
        if self.mbs.len() != total_mbs {
            self.mbs.resize_with(total_mbs, Mb::default);
        }
        let mut idx = 0usize;
        for my in 0..self.mbh {
            for mx in 0..self.mbw {
                self.code_mb_into(src, mx, my, key, &qt, idx);
                idx += 1;
            }
        }
        let data = self.write_frame(key, qi);
        core::mem::swap(&mut self.reference, &mut self.cur);
        self.have_reference = true;
        self.frames += 1;
        if key { self.since_key = 0; self.want_key = false; } else { self.since_key += 1; }
        // Rate control: inter frames steer the quantizer toward the per-frame budget.
        let budget = (self.target_bps / self.fps) as usize / 8;
        if !key {
            if data.len() > budget + budget / 4 { self.q = (self.q + 1 + data.len() / budget.max(1)).min(127); }
            else if data.len() < budget * 2 / 3 && self.q > 4 { self.q -= 1; }
        } else if data.len() > budget * 4 { self.q = (self.q + 4).min(127); }
        Encoded { data, keyframe: key }
    }

    fn code_mb_into(&mut self, src: &Planes, mx: usize, my: usize, key: bool, qt: &Quant, mb_idx: usize) {
        let yw = self.mbw * 16;
        let cw = self.mbw * 8;
        let y_off = my * 16 * yw + mx * 16;
        let c_off = my * 8 * cw + mx * 8;

        // Scalar DC predictors from this frame's already-reconstructed neighbors.
        let (up, left) = (my > 0, mx > 0);
        let dc_y_val: u8 = if up || left {
            let mut sum = 0u32;
            if up {
                let top = &self.cur.y[(my * 16 - 1) * yw + mx * 16..(my * 16 - 1) * yw + mx * 16 + 16];
                for &v in top { sum += v as u32; }
            }
            if left {
                let base = y_off - 1;
                for y in 0..16 { sum += self.cur.y[base + y * yw] as u32; }
            }
            let shift = 3 + up as u32 + left as u32;
            ((sum + (1 << (shift - 1))) >> shift) as u8
        } else { 128 };
        let mut dc_c_val = [128u8; 2];
        if up || left {
            let shift = 2 + up as u32 + left as u32;
            let round = 1u32 << (shift - 1);
            for (pi, plane) in [&self.cur.u, &self.cur.v].into_iter().enumerate() {
                let mut sum = 0u32;
                if up {
                    let top = &plane[(my * 8 - 1) * cw + mx * 8..(my * 8 - 1) * cw + mx * 8 + 8];
                    for &v in top { sum += v as u32; }
                }
                if left {
                    let base = c_off - 1;
                    for y in 0..8 { sum += plane[base + y * cw] as u32; }
                }
                dc_c_val[pi] = ((sum + round) >> shift) as u8;
            }
        }

        // Direct row-slice SADs (zero dynamic dispatch, auto-vectorizable).
        let r = &self.reference;
        let mut intra_sad = 0u32;
        let mut inter_sad = if key { u32::MAX } else { 0u32 };
        if key {
            for y in 0..16 {
                let srow = &src.y[y_off + y * yw..y_off + y * yw + 16];
                for &sv in srow { intra_sad += sv.abs_diff(dc_y_val) as u32; }
            }
            for y in 0..8 {
                let su = &src.u[c_off + y * cw..c_off + y * cw + 8];
                let sv = &src.v[c_off + y * cw..c_off + y * cw + 8];
                for i in 0..8 {
                    intra_sad += su[i].abs_diff(dc_c_val[0]) as u32 + sv[i].abs_diff(dc_c_val[1]) as u32;
                }
            }
        } else {
            for y in 0..16 {
                let off = y_off + y * yw;
                let srow = &src.y[off..off + 16];
                let rrow = &r.y[off..off + 16];
                for i in 0..16 {
                    let s = srow[i];
                    intra_sad += s.abs_diff(dc_y_val) as u32;
                    inter_sad += s.abs_diff(rrow[i]) as u32;
                }
            }
            for y in 0..8 {
                let off = c_off + y * cw;
                let su = &src.u[off..off + 8];
                let sv = &src.v[off..off + 8];
                let ru = &r.u[off..off + 8];
                let rv = &r.v[off..off + 8];
                for i in 0..8 {
                    intra_sad += su[i].abs_diff(dc_c_val[0]) as u32 + sv[i].abs_diff(dc_c_val[1]) as u32;
                    inter_sad += su[i].abs_diff(ru[i]) as u32 + sv[i].abs_diff(rv[i]) as u32;
                }
            }
        }

        let mode = if inter_sad <= intra_sad { Mode::Inter } else { Mode::Intra };
        let still = mode == Mode::Inter && inter_sad < 384 + qt.y_ac as u32 * 2;

        // Fast path for skipped inter macroblocks: verbatim copy from reference, skip all transforms.
        if still {
            for y in 0..16 {
                let off = y_off + y * yw;
                self.cur.y[off..off + 16].copy_from_slice(&self.reference.y[off..off + 16]);
            }
            for y in 0..8 {
                let off = c_off + y * cw;
                self.cur.u[off..off + 8].copy_from_slice(&self.reference.u[off..off + 8]);
                self.cur.v[off..off + 8].copy_from_slice(&self.reference.v[off..off + 8]);
            }
            let mb = &mut self.mbs[mb_idx];
            mb.mode = Mode::Inter;
            mb.skip = true;
            return;
        }

        let mut pred_y = [dc_y_val; 256];
        let mut pred_c = [[dc_c_val[0]; 64], [dc_c_val[1]; 64]];
        if mode == Mode::Inter {
            for y in 0..16 {
                let off = y_off + y * yw;
                pred_y[y * 16..y * 16 + 16].copy_from_slice(&self.reference.y[off..off + 16]);
            }
            for y in 0..8 {
                let off = c_off + y * cw;
                pred_c[0][y * 8..y * 8 + 8].copy_from_slice(&self.reference.u[off..off + 8]);
                pred_c[1][y * 8..y * 8 + 8].copy_from_slice(&self.reference.v[off..off + 8]);
            }
        }

        let mb = &mut self.mbs[mb_idx];
        mb.mode = mode;

        // Luma: 16 blocks, their DCs through the second-order transform.
        let mut dcs = [0i32; 16];
        let mut y_ac_nz = 0u16;
        for b in 0..16 {
            let (bx, by) = (b & 3, b >> 2);
            let mut d = [0i32; 16];
            for y in 0..4 {
                let py = by * 4 + y;
                let srow = &src.y[y_off + py * yw + bx * 4..y_off + py * yw + bx * 4 + 4];
                let prow = &pred_y[py * 16 + bx * 4..py * 16 + bx * 4 + 4];
                d[y * 4] = srow[0] as i32 - prow[0] as i32;
                d[y * 4 + 1] = srow[1] as i32 - prow[1] as i32;
                d[y * 4 + 2] = srow[2] as i32 - prow[2] as i32;
                d[y * 4 + 3] = srow[3] as i32 - prow[3] as i32;
            }
            let mut c = [0i32; 16];
            fdct(&d, &mut c);
            dcs[b] = c[0];
            mb.coeffs[b][0] = 0;
            let mut any_ac = 0i16;
            for i in 1..16 {
                let q = quantize_fast(c[i], qt.y_ac_inv, qt.y_ac_bias);
                mb.coeffs[b][i] = q;
                any_ac |= q;
            }
            if any_ac != 0 { y_ac_nz |= 1u16 << b; }
        }
        let mut y2 = [0i32; 16];
        fwht(&dcs, &mut y2);
        let q0 = quantize_fast(y2[0], qt.y2_dc_inv, qt.y2_dc_bias);
        mb.coeffs[24][0] = q0;
        let mut y2_any = q0;
        for i in 1..16 {
            let q = quantize_fast(y2[i], qt.y2_ac_inv, qt.y2_ac_bias);
            mb.coeffs[24][i] = q;
            y2_any |= q;
        }
        let mut uv_dc_nz = 0u8;
        let mut uv_ac_nz = 0u8;
        for p in 0..2 {
            let plane = if p == 0 { &src.u } else { &src.v };
            for b in 0..4 {
                let (bx, by) = (b & 1, b >> 1);
                let mut d = [0i32; 16];
                for y in 0..4 {
                    let py = by * 4 + y;
                    let srow = &plane[c_off + py * cw + bx * 4..c_off + py * cw + bx * 4 + 4];
                    let prow = &pred_c[p][py * 8 + bx * 4..py * 8 + bx * 4 + 4];
                    d[y * 4] = srow[0] as i32 - prow[0] as i32;
                    d[y * 4 + 1] = srow[1] as i32 - prow[1] as i32;
                    d[y * 4 + 2] = srow[2] as i32 - prow[2] as i32;
                    d[y * 4 + 3] = srow[3] as i32 - prow[3] as i32;
                }
                let mut c = [0i32; 16];
                fdct(&d, &mut c);
                let bi = p * 4 + b;
                let qdc = quantize_fast(c[0], qt.uv_dc_inv, qt.uv_dc_bias);
                mb.coeffs[16 + bi][0] = qdc;
                if qdc != 0 { uv_dc_nz |= 1u8 << bi; }
                let mut any_ac = 0i16;
                for i in 1..16 {
                    let q = quantize_fast(c[i], qt.uv_ac_inv, qt.uv_ac_bias);
                    mb.coeffs[16 + bi][i] = q;
                    any_ac |= q;
                }
                if any_ac != 0 { uv_ac_nz |= 1u8 << bi; }
            }
        }

        mb.skip = y_ac_nz == 0 && y2_any == 0 && uv_dc_nz == 0 && uv_ac_nz == 0;
        if mb.skip {
            for y in 0..16 {
                let off = y_off + y * yw;
                self.cur.y[off..off + 16].copy_from_slice(&pred_y[y * 16..y * 16 + 16]);
            }
            for y in 0..8 {
                let off = c_off + y * cw;
                self.cur.u[off..off + 8].copy_from_slice(&pred_c[0][y * 8..y * 8 + 8]);
                self.cur.v[off..off + 8].copy_from_slice(&pred_c[1][y * 8..y * 8 + 8]);
            }
            return;
        }

        // Reconstruct bit-for-bit as the decoder will, using DC-only / zero-block fast paths.
        let mut dc = [0i32; 16];
        if y2_any != 0 {
            dc[0] = mb.coeffs[24][0] as i32 * qt.y2_dc;
            for i in 1..16 { dc[i] = mb.coeffs[24][i] as i32 * qt.y2_ac; }
            iwht(&mut dc);
        }
        for b in 0..16 {
            let (bx, by) = (b & 3, b >> 2);
            if (y_ac_nz & (1u16 << b)) != 0 {
                let mut c = [0i32; 16];
                c[0] = dc[b];
                for i in 1..16 { c[i] = mb.coeffs[b][i] as i32 * qt.y_ac; }
                idct(&mut c);
                for y in 0..4 {
                    let py = by * 4 + y;
                    let dst = &mut self.cur.y[y_off + py * yw + bx * 4..y_off + py * yw + bx * 4 + 4];
                    let prow = &pred_y[py * 16 + bx * 4..py * 16 + bx * 4 + 4];
                    for x in 0..4 { dst[x] = (prow[x] as i32 + c[y * 4 + x]).clamp(0, 255) as u8; }
                }
            } else if dc[b] != 0 {
                let delta = (dc[b] + 4) >> 3;
                for y in 0..4 {
                    let py = by * 4 + y;
                    let dst = &mut self.cur.y[y_off + py * yw + bx * 4..y_off + py * yw + bx * 4 + 4];
                    let prow = &pred_y[py * 16 + bx * 4..py * 16 + bx * 4 + 4];
                    for x in 0..4 { dst[x] = (prow[x] as i32 + delta).clamp(0, 255) as u8; }
                }
            } else {
                for y in 0..4 {
                    let py = by * 4 + y;
                    let dst = &mut self.cur.y[y_off + py * yw + bx * 4..y_off + py * yw + bx * 4 + 4];
                    dst.copy_from_slice(&pred_y[py * 16 + bx * 4..py * 16 + bx * 4 + 4]);
                }
            }
        }
        for p in 0..2 {
            let plane = if p == 0 { &mut self.cur.u } else { &mut self.cur.v };
            for b in 0..4 {
                let (bx, by) = (b & 1, b >> 1);
                let bi = p * 4 + b;
                if (uv_ac_nz & (1u8 << bi)) != 0 {
                    let mut c = [0i32; 16];
                    c[0] = mb.coeffs[16 + bi][0] as i32 * qt.uv_dc;
                    for i in 1..16 { c[i] = mb.coeffs[16 + bi][i] as i32 * qt.uv_ac; }
                    idct(&mut c);
                    for y in 0..4 {
                        let py = by * 4 + y;
                        let dst = &mut plane[c_off + py * cw + bx * 4..c_off + py * cw + bx * 4 + 4];
                        let prow = &pred_c[p][py * 8 + bx * 4..py * 8 + bx * 4 + 4];
                        for x in 0..4 { dst[x] = (prow[x] as i32 + c[y * 4 + x]).clamp(0, 255) as u8; }
                    }
                } else if (uv_dc_nz & (1u8 << bi)) != 0 {
                    let delta = (mb.coeffs[16 + bi][0] as i32 * qt.uv_dc + 4) >> 3;
                    for y in 0..4 {
                        let py = by * 4 + y;
                        let dst = &mut plane[c_off + py * cw + bx * 4..c_off + py * cw + bx * 4 + 4];
                        let prow = &pred_c[p][py * 8 + bx * 4..py * 8 + bx * 4 + 4];
                        for x in 0..4 { dst[x] = (prow[x] as i32 + delta).clamp(0, 255) as u8; }
                    }
                } else {
                    for y in 0..4 {
                        let py = by * 4 + y;
                        let dst = &mut plane[c_off + py * cw + bx * 4..c_off + py * cw + bx * 4 + 4];
                        dst.copy_from_slice(&pred_c[p][py * 8 + bx * 4..py * 8 + bx * 4 + 4]);
                    }
                }
            }
        }
    }

    fn write_frame(&mut self, key: bool, qi: usize) -> Vec<u8> {
        let mbs = &self.mbs;
        let total = mbs.len().max(1);
        let mut coded = 0usize;
        let mut intra = 0usize;
        for m in mbs {
            if !m.skip { coded += 1; }
            if m.mode == Mode::Intra { intra += 1; }
        }
        let p = |n: usize| ((n * 256 / total).clamp(1, 255)) as u8;
        let prob_skip_false = p(coded);
        let prob_intra = p(intra);
        let mut h = BoolEncoder::with_capacity(mbs.len() + 256);
        if key { h.literal(0, 1); h.literal(0, 1); }
        h.literal(0, 1); // no segmentation
        h.literal(0, 1); // filter type
        h.literal(0, 6); // loop filter level 0: none
        h.literal(0, 3); // sharpness
        h.literal(0, 1); // no loop filter deltas
        h.literal(0, 2); // one token partition
        h.literal(qi as u32, 7);
        h.literal(0, 5); // no quantizer deltas
        if key {
            h.literal(1, 1); // refresh entropy probs
        } else {
            h.literal(0, 1); // refresh golden
            h.literal(0, 1); // refresh altref
            h.literal(0, 2); // copy to golden: none
            h.literal(0, 2); // copy to altref: none
            h.literal(0, 1); // sign bias golden
            h.literal(0, 1); // sign bias altref
            h.literal(1, 1); // refresh entropy probs
            h.literal(1, 1); // refresh last
        }
        for i in 0..4 { for j in 0..8 { for k in 0..3 { for l in 0..11 { h.put(false, COEFF_UPDATE_PROBS[i][j][k][l]); } } } }
        h.literal(1, 1); // macroblocks may skip
        h.literal(prob_skip_false as u32, 8);
        if !key {
            h.literal(prob_intra as u32, 8);
            h.literal(255, 8); // prob_last: always the last frame
            h.literal(128, 8); // prob_gf
            h.literal(0, 1); // keep the 16x16 mode probabilities
            h.literal(0, 1); // and the chroma ones
            for i in 0..2 { for j in 0..19 { h.put(false, MV_UPDATE_PROBS[i][j]); } }
        }
        let mut t = BoolEncoder::with_capacity(coded * 24 + 256);
        if self.above.len() != self.mbw {
            self.above.resize(self.mbw, [false; 9]);
        } else {
            self.above.fill([false; 9]);
        }
        for my in 0..self.mbh {
            let mut left = [false; 9];
            for mx in 0..self.mbw {
                let mb = &mbs[my * self.mbw + mx];
                h.put(mb.skip, prob_skip_false);
                if key {
                    h.put(true, 145); h.put(false, 156); h.put(false, 163); // DC_PRED
                    h.put(false, 142); // chroma DC_PRED
                } else {
                    let inter = |x: usize, y: usize| mbs[y * self.mbw + x].mode == Mode::Inter;
                    h.put(mb.mode == Mode::Inter, prob_intra);
                    if mb.mode == Mode::Inter {
                        h.put(false, 255); // the last frame
                        // Every motion vector is zero, so only the zero count matters.
                        let mut cnt = 0;
                        if my > 0 && inter(mx, my - 1) { cnt += 2; }
                        if mx > 0 && inter(mx - 1, my) { cnt += 2; }
                        if my > 0 && mx > 0 && inter(mx - 1, my - 1) { cnt += 1; }
                        h.put(false, MODE_CONTEXTS[cnt][0]); // ZEROMV
                    } else {
                        h.put(false, 112); // DC_PRED
                        h.put(false, 162); // chroma DC_PRED
                    }
                }
                let a = &mut self.above[mx];
                if mb.skip {
                    *a = [false; 9];
                    left = [false; 9];
                    continue;
                }
                // Context slots: 0..4 luma, 4..6 U, 6..8 V, 8 Y2.
                let nz = put_block(&mut t, &COEFF_PROBS[1], &mb.coeffs[24], 0, a[8] as usize + left[8] as usize);
                a[8] = nz; left[8] = nz;
                for b in 0..16 {
                    let (bx, by) = (b & 3, b >> 2);
                    let nz = put_block(&mut t, &COEFF_PROBS[0], &mb.coeffs[b], 1, a[bx] as usize + left[by] as usize);
                    a[bx] = nz; left[by] = nz;
                }
                for p in 0..2 {
                    for b in 0..4 {
                        let (bx, by) = (b & 1, b >> 1);
                        let (ai, li) = (4 + p * 2 + bx, 4 + p * 2 + by);
                        let nz = put_block(&mut t, &COEFF_PROBS[2], &mb.coeffs[16 + p * 4 + b], 0, a[ai] as usize + left[li] as usize);
                        a[ai] = nz; left[li] = nz;
                    }
                }
            }
        }
        let first = h.finish();
        let tokens = t.finish();
        let mut out = Vec::with_capacity(10 + first.len() + tokens.len());
        let tag = (!key) as u32 | (1 << 4) | ((first.len() as u32) << 5);
        out.extend_from_slice(&tag.to_le_bytes()[..3]);
        if key {
            out.extend_from_slice(&[0x9d, 0x01, 0x2a]);
            out.extend_from_slice(&(self.width as u16).to_le_bytes());
            out.extend_from_slice(&(self.height as u16).to_le_bytes());
        }
        out.extend_from_slice(&first);
        out.extend_from_slice(&tokens);
        out
    }
}

/// One block's tokens (RFC 6386 section 13). Returns whether it had any.
#[inline]
fn put_block(e: &mut BoolEncoder, probs: &[[[u8; 11]; 3]; 8], raster: &[i16; 16], first: usize, ctx: usize) -> bool {
    const CAT_BITS: [usize; 6] = [1, 2, 3, 4, 5, 11];
    let mut last = 16usize;
    for i in (first..16).rev() {
        if raster[ZIGZAG[i]] != 0 {
            last = i;
            break;
        }
    }
    if last == 16 {
        e.put(false, probs[COEFF_BANDS[first]][ctx][0]);
        return false;
    }
    let mut ctx = ctx;
    let mut after_zero = false;
    for i in first..=last {
        let p = &probs[COEFF_BANDS[i]][ctx];
        if !after_zero { e.put(true, p[0]); }
        let v = raster[ZIGZAG[i]] as i32;
        let a = v.unsigned_abs();
        if a == 0 { e.put(false, p[1]); ctx = 0; after_zero = true; continue; }
        e.put(true, p[1]);
        if a == 1 {
            e.put(false, p[2]);
        } else {
            e.put(true, p[2]);
            if a <= 4 {
                e.put(false, p[3]);
                if a == 2 { e.put(false, p[4]); } else { e.put(true, p[4]); e.put(a == 4, p[5]); }
            } else {
                e.put(true, p[3]);
                let (cat, base) = if a <= 6 { (0, 5) } else if a <= 10 { (1, 7) } else if a <= 18 { (2, 11) } else if a <= 34 { (3, 19) } else if a <= 66 { (4, 35) } else { (5, 67) };
                if cat < 2 { e.put(false, p[6]); e.put(cat == 1, p[7]); }
                else { e.put(true, p[6]); if cat < 4 { e.put(false, p[8]); e.put(cat == 3, p[9]); } else { e.put(true, p[8]); e.put(cat == 5, p[10]); } }
                let probs = &PROB_DCT_CAT[cat];
                let bits = CAT_BITS[cat];
                let extra = a - base;
                for (k, &pp) in probs[..bits].iter().enumerate() { e.put((extra >> (bits - 1 - k)) & 1 != 0, pp); }
            }
        }
        e.put(v < 0, 128);
        ctx = if a == 1 { 1 } else { 2 };
        after_zero = false;
    }
    if last < 15 { e.put(false, probs[COEFF_BANDS[last + 1]][ctx][0]); }
    true
}
