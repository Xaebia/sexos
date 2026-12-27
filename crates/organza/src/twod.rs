// SPDX-License-Identifier: GPL-3.0-only
//! The 2D engine (class `0x902D`, `cl902d.h`): surfaces, blits, solid fills.
//!
//! [`TwoD`] remembers the engine state it last sent (source, destination,
//! operation, blend factor) so a frame of many layers carries each setting
//! once. Start every pushbuffer with [`TwoD::init`]: a fresh stream cannot
//! assume what an earlier one left in the engine.

use crate::push::Push;

/// The class number of the Fermi+ 2D engine.
pub const CLASS: u32 = 0x902d;
/// Mesa NVK's subchannel for the 2D engine (`SUBC_NV902D`); the channel's
/// object is bound there by [`TwoD::init`].
pub const SUBCHANNEL: u32 = 3;

/// Method offsets from `cl902d.h`.
pub mod m {
    pub const SET_OBJECT: u32 = 0x0000;
    pub const WAIT_FOR_IDLE: u32 = 0x0110;
    pub const SET_DST_FORMAT: u32 = 0x0200;
    pub const SET_DST_MEMORY_LAYOUT: u32 = 0x0204;
    pub const SET_DST_PITCH: u32 = 0x0214;
    pub const FLUSH_AND_INVALIDATE_ROP_MINI_CACHE: u32 = 0x0228;
    pub const SET_SRC_FORMAT: u32 = 0x0230;
    pub const SET_SRC_MEMORY_LAYOUT: u32 = 0x0234;
    pub const TWOD_INVALIDATE_TEXTURE_DATA_CACHE: u32 = 0x0240;
    pub const SET_SRC_PITCH: u32 = 0x0244;
    pub const SET_NUM_PROCESSING_CLUSTERS: u32 = 0x0260;
    pub const SET_RENDER_ENABLE_C: u32 = 0x026c;
    pub const SET_CLIP_ENABLE: u32 = 0x0290;
    pub const SET_COLOR_KEY_ENABLE: u32 = 0x029c;
    pub const SET_BETA4: u32 = 0x02a8;
    pub const SET_OPERATION: u32 = 0x02ac;
    pub const SET_DST_COLOR_RENDER_TO_ZETA_SURFACE: u32 = 0x02b8;
    pub const SET_COMPRESSION: u32 = 0x02d4;
    pub const SET_RENDER_ENABLE_OVERRIDE: u32 = 0x02dc;
    pub const SET_PIXELS_FROM_MEMORY_DIRECTION: u32 = 0x02e0;
    pub const RENDER_SOLID_PRIM_MODE: u32 = 0x0580;
    pub const SET_RENDER_SOLID_PRIM_COLOR_FORMAT: u32 = 0x0584;
    pub const SET_RENDER_SOLID_PRIM_COLOR: u32 = 0x0588;
    /// `RENDER_SOLID_PRIM_POINT_SET_X(j)` = 0x600 + 8j, `_Y(j)` = 0x604 + 8j.
    /// Writing the Y of the last vertex draws.
    pub const RENDER_SOLID_PRIM_POINT: u32 = 0x0600;
    pub const SET_PIXELS_FROM_MEMORY_BLOCK_SHAPE: u32 = 0x0880;
    pub const SET_PIXELS_FROM_MEMORY_CORRAL_SIZE: u32 = 0x0884;
    pub const SET_PIXELS_FROM_MEMORY_SAFE_OVERLAP: u32 = 0x0888;
    pub const SET_PIXELS_FROM_MEMORY_SAMPLE_MODE: u32 = 0x088c;
    /// DST_X0, DST_Y0, DST_WIDTH, DST_HEIGHT.
    pub const SET_PIXELS_FROM_MEMORY_DST_X0: u32 = 0x08b0;
    /// DU_DX_FRAC, DU_DX_INT, DV_DY_FRAC, DV_DY_INT.
    pub const SET_PIXELS_FROM_MEMORY_DU_DX_FRAC: u32 = 0x08c0;
    /// SRC_X0_FRAC, SRC_X0_INT, SRC_Y0_FRAC, then PIXELS_FROM_MEMORY_SRC_Y0_INT,
    /// whose write starts the blit.
    pub const SET_PIXELS_FROM_MEMORY_SRC_X0_FRAC: u32 = 0x08d0;
}

/// `SET_OPERATION` values.
pub mod operation {
    pub const SRCCOPY_AND: u32 = 0;
    pub const ROP_AND: u32 = 1;
    pub const BLEND_AND: u32 = 2;
    pub const SRCCOPY: u32 = 3;
    pub const ROP: u32 = 4;
    pub const SRCCOPY_PREMULT: u32 = 5;
    pub const BLEND_PREMULT: u32 = 6;
}

const LAYOUT_PITCH: u32 = 1;
const RENDER_ENABLE_TRUE: u32 = 1;
const PRIM_MODE_RECTS: u32 = 4;
/// Sample mode: ORIGIN_CORNER (bit 0) and FILTER_POINT (bit 4 clear): a 1:1
/// blit moves whole pixels with no filtering.
const SAMPLE_CORNER_POINT: u32 = 1;
/// Sample mode: ORIGIN_CENTER, FILTER_BILINEAR, for scaled layers.
const SAMPLE_CENTER_BILINEAR: u32 = 1 << 4;
/// `TWOD_INVALIDATE_TEXTURE_DATA_CACHE_V_L1_AND_L2`.
const INVALIDATE_L1_AND_L2: u32 = 2;
/// Every processing cluster (`SET_NUM_PROCESSING_CLUSTERS_V_ALL`).
const CLUSTERS_ALL: u32 = 0;

/// Pixel formats Organza uses (`SET_DST_FORMAT_V_*` = `SET_SRC_FORMAT_V_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Format {
    /// Premultiplied ARGB: windows, cursor, SilkBar.
    Argb8888 = 0xcf,
    /// Opaque: wallpaper; alpha reads as 255.
    Xrgb8888 = 0xe6,
}

/// A pitch-linear image in the GPU address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Surface {
    pub va: u64,
    /// Bytes per row: a multiple of 64 (what NVIDIA pitch surfaces and the
    /// Intel scanout both accept).
    pub pitch: u32,
    pub width: u32,
    pub height: u32,
    pub format: Format,
}

impl Surface {
    pub const fn packed(va: u64, width: u32, height: u32, format: Format) -> Self {
        Self { va, pitch: (width * 4 + 63) & !63, width, height, format }
    }
    pub const fn bytes(&self) -> u64 { self.pitch as u64 * self.height as u64 }
    pub fn valid(&self) -> bool {
        self.pitch % 64 == 0 && self.width != 0 && self.height != 0 && self.pitch >= self.width * 4
            && self.width < 1 << 15 && self.height < 1 << 15 && self.va % 256 == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect { pub x: i32, pub y: i32, pub w: i32, pub h: i32 }

impl Rect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self { Self { x, y, w, h } }
    pub const fn is_empty(&self) -> bool { self.w <= 0 || self.h <= 0 }
    pub fn intersect(&self, o: &Rect) -> Rect {
        let x0 = self.x.max(o.x);
        let y0 = self.y.max(o.y);
        let x1 = (self.x + self.w).min(o.x + o.w);
        let y1 = (self.y + self.h).min(o.y + o.h);
        Rect { x: x0, y: y0, w: (x1 - x0).max(0), h: (y1 - y0).max(0) }
    }
    pub const fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.x && y >= self.y && x < self.x + self.w && y < self.y + self.h
    }
}

/// How a layer meets what is under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Replace: `dst = src * alpha`.
    Copy,
    /// Premultiplied over: `dst = src * alpha + dst * (1 - src.a * alpha)`.
    Over,
}

impl Op {
    const fn operation(self, alpha: u8) -> u32 {
        match self {
            Op::Copy if alpha == 255 => operation::SRCCOPY,
            Op::Copy => operation::SRCCOPY_PREMULT,
            Op::Over => operation::BLEND_PREMULT,
        }
    }
}

/// BETA4 for a uniform opacity: every channel scaled alike, as premultiplied
/// colour needs.
pub const fn beta4(alpha: u8) -> u32 {
    let a = alpha as u32;
    a << 24 | a << 16 | a << 8 | a
}

/// The 2D engine encoder with its remembered state.
#[derive(Clone, Copy, Debug, Default)]
pub struct TwoD {
    dst: Option<Surface>,
    src: Option<Surface>,
    operation: Option<u32>,
    beta: Option<u32>,
    sample: Option<u32>,
    fill_format: Option<Format>,
}

fn hi(va: u64) -> u32 { (va >> 32) as u32 }
fn lo(va: u64) -> u32 { va as u32 }

impl TwoD {
    pub const fn new() -> Self {
        Self { dst: None, src: None, operation: None, beta: None, sample: None, fill_format: None }
    }

    /// Binds the 2D object and sets what Organza never changes (as Nouveau's
    /// `nvc0_screen` 2D setup): all clusters, no clip, no colour key, plain
    /// render, the copy-ordering defaults. Forgets remembered state.
    pub fn init(&mut self, p: &mut Push) {
        *self = Self::new();
        let s = SUBCHANNEL;
        p.mthd(s, m::SET_OBJECT, &[CLASS]);
        p.mthd(s, m::SET_NUM_PROCESSING_CLUSTERS, &[CLUSTERS_ALL]);
        p.mthd(s, m::SET_RENDER_ENABLE_C, &[RENDER_ENABLE_TRUE]);
        p.mthd(s, m::SET_CLIP_ENABLE, &[0]);
        p.mthd(s, m::SET_COLOR_KEY_ENABLE, &[0]);
        p.mthd(s, m::SET_DST_COLOR_RENDER_TO_ZETA_SURFACE, &[0]);
        p.mthd(s, m::SET_COMPRESSION, &[0]);
        p.mthd(s, m::SET_RENDER_ENABLE_OVERRIDE, &[0]);
        p.mthd(s, m::SET_PIXELS_FROM_MEMORY_DIRECTION, &[0]);
        p.mthd(s, m::SET_PIXELS_FROM_MEMORY_BLOCK_SHAPE, &[0]);
        p.mthd(s, m::SET_PIXELS_FROM_MEMORY_CORRAL_SIZE, &[0x3f]);
        p.mthd(s, m::SET_PIXELS_FROM_MEMORY_SAFE_OVERLAP, &[1]);
    }

    pub fn dst(&mut self, p: &mut Push, s: &Surface) {
        if self.dst == Some(*s) { return; }
        p.mthd(SUBCHANNEL, m::SET_DST_FORMAT, &[s.format as u32, LAYOUT_PITCH]);
        p.mthd(SUBCHANNEL, m::SET_DST_PITCH, &[s.pitch, s.width, s.height, hi(s.va), lo(s.va)]);
        self.dst = Some(*s);
    }

    pub fn src(&mut self, p: &mut Push, s: &Surface) {
        if self.src == Some(*s) { return; }
        p.mthd(SUBCHANNEL, m::SET_SRC_FORMAT, &[s.format as u32, LAYOUT_PITCH]);
        p.mthd(SUBCHANNEL, m::SET_SRC_PITCH, &[s.pitch, s.width, s.height, hi(s.va), lo(s.va)]);
        self.src = Some(*s);
    }

    fn op(&mut self, p: &mut Push, op: Op, alpha: u8) {
        let operation = op.operation(alpha);
        if self.operation != Some(operation) {
            p.mthd(SUBCHANNEL, m::SET_OPERATION, &[operation]);
            self.operation = Some(operation);
        }
        if operation != operation::SRCCOPY {
            let beta = beta4(alpha);
            if self.beta != Some(beta) {
                p.mthd(SUBCHANNEL, m::SET_BETA4, &[beta]);
                self.beta = Some(beta);
            }
        }
    }

    fn sample(&mut self, p: &mut Push, mode: u32) {
        if self.sample != Some(mode) {
            p.mthd(SUBCHANNEL, m::SET_PIXELS_FROM_MEMORY_SAMPLE_MODE, &[mode]);
            self.sample = Some(mode);
        }
    }

    /// Copies or blends `dst.w` x `dst.h` source pixels from (`sx`, `sy`) of
    /// the current source to `dst` of the current destination, 1:1. The
    /// caller clips both rectangles to their surfaces.
    pub fn blit(&mut self, p: &mut Push, dst: Rect, sx: i32, sy: i32, op: Op, alpha: u8) {
        if dst.is_empty() { return; }
        self.op(p, op, alpha);
        self.sample(p, SAMPLE_CORNER_POINT);
        p.mthd(SUBCHANNEL, m::SET_PIXELS_FROM_MEMORY_DST_X0, &[dst.x as u32, dst.y as u32, dst.w as u32, dst.h as u32]);
        p.mthd(SUBCHANNEL, m::SET_PIXELS_FROM_MEMORY_DU_DX_FRAC, &[0, 1, 0, 1]);
        p.mthd(SUBCHANNEL, m::SET_PIXELS_FROM_MEMORY_SRC_X0_FRAC, &[0, sx as u32, 0, sy as u32]);
    }

    /// Scales the source rectangle `src` onto `dst` with bilinear filtering
    /// (window open/close and Spaces animations). 32.32 fixed-point steps.
    pub fn blit_scaled(&mut self, p: &mut Push, dst: Rect, src: Rect, op: Op, alpha: u8) {
        if dst.is_empty() || src.is_empty() { return; }
        self.op(p, op, alpha);
        self.sample(p, SAMPLE_CENTER_BILINEAR);
        let du = ((src.w as u64) << 32) / dst.w as u64;
        let dv = ((src.h as u64) << 32) / dst.h as u64;
        p.mthd(SUBCHANNEL, m::SET_PIXELS_FROM_MEMORY_DST_X0, &[dst.x as u32, dst.y as u32, dst.w as u32, dst.h as u32]);
        p.mthd(SUBCHANNEL, m::SET_PIXELS_FROM_MEMORY_DU_DX_FRAC, &[du as u32, (du >> 32) as u32, dv as u32, (dv >> 32) as u32]);
        p.mthd(SUBCHANNEL, m::SET_PIXELS_FROM_MEMORY_SRC_X0_FRAC, &[0, src.x as u32, 0, src.y as u32]);
    }

    /// Scales onto `dst` from 32.32 fixed-point source coordinates: `x0`/`y0`
    /// is where `dst`'s top-left pixel samples, `du`/`dv` the source step per
    /// destination pixel. Bilinear. UNPROVEN on hardware: whether the engine
    /// adds half a texel to `x0` itself in centre mode (Nouveau's nv50 blit
    /// passes the plain corner; we do the same).
    pub fn blit_scaled_fixed(&mut self, p: &mut Push, dst: Rect, x0: u64, y0: u64, du: u64, dv: u64, op: Op, alpha: u8) {
        if dst.is_empty() || du == 0 || dv == 0 { return; }
        self.op(p, op, alpha);
        self.sample(p, SAMPLE_CENTER_BILINEAR);
        p.mthd(SUBCHANNEL, m::SET_PIXELS_FROM_MEMORY_DST_X0, &[dst.x as u32, dst.y as u32, dst.w as u32, dst.h as u32]);
        p.mthd(SUBCHANNEL, m::SET_PIXELS_FROM_MEMORY_DU_DX_FRAC, &[du as u32, (du >> 32) as u32, dv as u32, (dv >> 32) as u32]);
        p.mthd(SUBCHANNEL, m::SET_PIXELS_FROM_MEMORY_SRC_X0_FRAC, &[x0 as u32, (x0 >> 32) as u32, y0 as u32, (y0 >> 32) as u32]);
    }

    /// Fills `r` of the destination with one colour (replace, no blending).
    pub fn fill(&mut self, p: &mut Push, r: Rect, color: u32) {
        if r.is_empty() { return; }
        // Solid primitives obey SET_OPERATION too: plain copy.
        if self.operation != Some(operation::SRCCOPY) {
            p.mthd(SUBCHANNEL, m::SET_OPERATION, &[operation::SRCCOPY]);
            self.operation = Some(operation::SRCCOPY);
        }
        if self.fill_format != Some(Format::Argb8888) {
            p.mthd(SUBCHANNEL, m::SET_RENDER_SOLID_PRIM_COLOR_FORMAT, &[Format::Argb8888 as u32]);
            p.mthd(SUBCHANNEL, m::RENDER_SOLID_PRIM_MODE, &[PRIM_MODE_RECTS]);
            self.fill_format = Some(Format::Argb8888);
        }
        p.mthd(SUBCHANNEL, m::SET_RENDER_SOLID_PRIM_COLOR, &[color]);
        p.mthd(SUBCHANNEL, m::RENDER_SOLID_PRIM_POINT,
            &[r.x as u32, r.y as u32, (r.x + r.w) as u32, (r.y + r.h) as u32]);
    }

    /// Before another engine, the CPU or a later blit reads what the 2D engine
    /// wrote, and after the CPU changed memory the engine will read: write
    /// back the ROP cache, wait for the engine, drop its texture caches.
    pub fn barrier(&mut self, p: &mut Push) {
        p.mthd(SUBCHANNEL, m::FLUSH_AND_INVALIDATE_ROP_MINI_CACHE, &[0]);
        p.mthd(SUBCHANNEL, m::WAIT_FOR_IDLE, &[0]);
        p.mthd(SUBCHANNEL, m::TWOD_INVALIDATE_TEXTURE_DATA_CACHE, &[INVALIDATE_L1_AND_L2]);
    }
}
