// SPDX-License-Identifier: GPL-3.0-only
//! Tiled triangle rasterization shared by the Workbench (Solid) and EEVEE
//! style engines and their shadow maps.
//!
//! - **Layout**: frame buffers are stored tile-major ([`TILE`] x [`TILE`]
//!   pixels per tile, tiles row by row), so every tile is one contiguous
//!   slice that one worker owns while rasterizing (a per-tile z-buffer that
//!   stays in cache), and later passes read any pixel through
//!   [`Layout::index`].
//! - **Setup** ([`Piece::push`]): projected triangles get integer edge
//!   functions in 24.8 fixed point (exact, with the top-left fill rule, so
//!   shared edges are filled exactly once whatever the order), a guard band
//!   (triangles reaching far off screen are clipped to it in 2D), and affine
//!   screen-space planes for the depth key, `1/w` and the perspective-correct
//!   barycentrics of the *source* triangle (near-clipped pieces carry their
//!   corners' source barycentrics, so a pixel always maps back to the
//!   original triangle).
//! - **Binning**: each setup piece bins its triangles by the tiles their
//!   bounds touch. A tile visits the pieces in order and each piece's
//!   triangles in order, so the result never depends on how the work was
//!   split or on the thread count.
//! - **Raster** ([`raster_tile`]): per tile, edge functions stepped with
//!   integer adds (vectorizable, no float compares), whole-tile rejection
//!   against each edge, and a caller-supplied fragment closure (depth test
//!   and ID write for the visibility buffer, depth only for shadow maps, or
//!   blending for transparency and X-ray).
use super::parallel_for_each;
use super::viewport::ViewCamera;
use crate::math::{Mat4, Vec3};
use crate::scene::Camera;

/// Tile size in pixels (each side).
pub(crate) const TILE: usize = 32;
/// Pixels per tile.
pub(crate) const TILE_PX: usize = TILE * TILE;
const SUB_BITS: u32 = 8;
const SUB: f32 = (1 << SUB_BITS) as f32;
/// Screen positions are clipped to +-GUARD pixels before going fixed point.
const GUARD: f32 = (1 << 19) as f32;
/// Triangle ids: piece index in the top bits.
const LOCAL_BITS: u32 = 24;
pub(crate) const NO_ID: u32 = u32::MAX;

/// A projected vertex: pixel position (y down), depth key (larger is
/// closer, affine in screen space) and 1/w (1 for orthographic).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SVert {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub iw: f32,
}

/// `floor` without a libm call (baseline x86-64 has no SSE4.1 rounding,
/// so `f32::floor` is a function call in the hot loops). Saturates at
/// +-1e9; NaN gives 0.
#[inline(always)]
pub(crate) fn ffloor(x: f32) -> f32 {
    let c = x.clamp(-1e9, 1e9);
    let i = c as i64 as f32;
    if i > c { i - 1.0 } else { i }
}

#[inline(always)]
pub(crate) fn fceil(x: f32) -> f32 {
    -ffloor(-x)
}

/// Round half away from zero (like `f32::round`) to an integer.
#[inline(always)]
fn fround(x: f32) -> i64 {
    (x + if x >= 0.0 { 0.5 } else { -0.5 }) as i64
}

/// A pinhole (perspective or orthographic) camera mapping world space to
/// pixels of a `width` x `height` frame: the 3D view's orbit camera or a
/// scene camera, optionally with a sub-pixel jitter (anti-aliasing).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterCamera {
    pub eye: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    /// Unit vector from the scene towards the camera (it looks along -back).
    pub back: Vec3,
    pub ortho: bool,
    /// Pixels per unit of x/(-z) (perspective) or per world unit (ortho).
    pub scale: f32,
    /// Pixel position of the view axis.
    pub cx: f32,
    pub cy: f32,
    /// Near clip distance (perspective).
    pub near: f32,
    pub width: u32,
    pub height: u32,
}

impl RasterCamera {
    /// The 3D view's orbit camera.
    pub fn from_view(v: &ViewCamera, w: u32, h: u32) -> RasterCamera {
        let t = (v.fov_y.clamp(1e-3, 3.0) * 0.5).tan();
        let half_h = h as f32 * 0.5;
        let scale = if v.ortho { half_h / (v.distance * t) } else { half_h / t };
        RasterCamera { eye: v.eye(), right: v.right(), up: v.up(), back: v.back(), ortho: v.ortho, scale, cx: w as f32 * 0.5, cy: half_h, near: (v.distance * 1e-3).max(1e-4), width: w, height: h }
    }

    /// A scene camera with world matrix `m` (it looks down its local -Z),
    /// with lens shift and orthographic scale; panoramic lenses fall back
    /// to perspective.
    pub fn from_camera(m: &Mat4, cam: &Camera, w: u32, h: u32) -> RasterCamera {
        let fin = |v: f32, d: f32| if v.is_finite() { v } else { d };
        let half_h = h as f32 * 0.5;
        let aspect = w as f32 / h.max(1) as f32;
        let big = aspect.max(1.0);
        let (ortho, scale) = match cam.ortho_scale.filter(|s| *s > 0.0 && cam.panorama.is_none()) {
            Some(s) => (true, half_h / (s * 0.5)),
            None => (false, half_h / (fin(cam.fov_y, 0.8).clamp(1e-4, 3.1) * 0.5).tan()),
        };
        RasterCamera {
            eye: m.transform_point(Vec3::ZERO),
            right: m.transform_vector(Vec3::X).normalize(),
            up: m.transform_vector(Vec3::Y).normalize(),
            back: m.transform_vector(Vec3::Z).normalize(),
            ortho,
            scale,
            cx: w as f32 * 0.5 - fin(cam.shift_x, 0.0) * big * h as f32,
            cy: half_h + fin(cam.shift_y, 0.0) * big * h as f32,
            near: fin(cam.near, 0.1).max(1e-4),
            width: w,
            height: h,
        }
    }

    /// Shifted by (`jx`, `jy`) pixels.
    pub fn jittered(mut self, jx: f32, jy: f32) -> RasterCamera {
        self.cx += jx;
        self.cy += jy;
        self
    }

    #[inline(always)]
    pub fn to_view(&self, p: Vec3) -> Vec3 {
        let d = p - self.eye;
        Vec3::new(d.dot(self.right), d.dot(self.up), d.dot(self.back))
    }
    #[inline(always)]
    pub fn rotate(&self, n: Vec3) -> Vec3 {
        Vec3::new(n.dot(self.right), n.dot(self.up), n.dot(self.back))
    }
    /// View space to world space.
    #[inline(always)]
    pub fn to_world(&self, v: Vec3) -> Vec3 {
        self.eye + self.right * v.x + self.up * v.y + self.back * v.z
    }
    /// View-space z of the near plane (negative); everything is in front in ortho.
    pub fn near_z(&self) -> f32 {
        if self.ortho { f32::INFINITY } else { -self.near }
    }
    /// Pixel position, depth key and 1/w of a view-space point in front.
    #[inline(always)]
    pub fn project(&self, v: Vec3) -> Option<(f32, f32, f32)> {
        if self.ortho {
            return Some((self.cx + v.x * self.scale, self.cy - v.y * self.scale, v.z));
        }
        if v.z > -self.near {
            return None;
        }
        let iw = -1.0 / v.z;
        Some((self.cx + v.x * iw * self.scale, self.cy - v.y * iw * self.scale, iw))
    }
    #[inline(always)]
    pub(crate) fn svert(&self, v: Vec3) -> SVert {
        if self.ortho {
            SVert { x: self.cx + v.x * self.scale, y: self.cy - v.y * self.scale, z: v.z, iw: 1.0 }
        } else if v.z <= -self.near {
            let iw = -1.0 / v.z;
            SVert { x: self.cx + v.x * iw * self.scale, y: self.cy - v.y * iw * self.scale, z: iw, iw }
        } else {
            SVert { x: 0.0, y: 0.0, z: 0.0, iw: -1.0 / v.z }
        }
    }
    /// 1/w for perspective-correct interpolation (1 in ortho).
    #[inline(always)]
    pub fn inv_w(&self, v: Vec3) -> f32 {
        if self.ortho { 1.0 } else { -1.0 / v.z }
    }
    /// The view-space point at the centre of pixel (`x`, `y`) with depth key `key`.
    #[inline(always)]
    pub fn unproject(&self, x: usize, y: usize, key: f32) -> Vec3 {
        let (px, py) = (x as f32 + 0.5 - self.cx, self.cy - (y as f32 + 0.5));
        if self.ortho {
            Vec3::new(px / self.scale, py / self.scale, key)
        } else {
            let k = 1.0 / (self.scale * key);
            Vec3::new(px * k, py * k, -1.0 / key)
        }
    }
    /// [`Self::unproject`] with a hoisted `inv_scale = 1.0 / self.scale`
    /// (one division instead of two per pixel in hot screen-space loops).
    #[inline(always)]
    pub(crate) fn unproject_fast(&self, x: usize, y: usize, key: f32, inv_scale: f32) -> Vec3 {
        let (px, py) = (x as f32 + 0.5 - self.cx, self.cy - (y as f32 + 0.5));
        if self.ortho {
            Vec3::new(px * inv_scale, py * inv_scale, key)
        } else {
            let inv_key = 1.0 / key;
            let k = inv_key * inv_scale;
            Vec3::new(px * k, py * k, -inv_key)
        }
    }
    /// Unit view-space direction from the eye through pixel (`x`, `y`)
    /// (the view axis in ortho).
    #[inline(always)]
    pub fn view_dir(&self, x: usize, y: usize) -> Vec3 {
        if self.ortho {
            return -Vec3::Z;
        }
        let (px, py) = (x as f32 + 0.5 - self.cx, self.cy - (y as f32 + 0.5));
        Vec3::new(px / self.scale, py / self.scale, -1.0).normalize()
    }
    /// Distance along the view axis for a depth key.
    #[inline(always)]
    pub fn depth_of(&self, key: f32) -> f32 {
        if self.ortho { -key } else { 1.0 / key }
    }
    /// Clip a view-space triangle against the near plane and hand the
    /// projected pieces to `emit` with their corners' source barycentrics.
    #[inline]
    pub(crate) fn clip_emit(&self, p: [Vec3; 3], mut emit: impl FnMut([SVert; 3], [[f32; 2]; 3])) {
        const B: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let near = self.near_z();
        let inside = p.map(|q| q.z <= near);
        if inside[0] && inside[1] && inside[2] {
            emit(p.map(|q| self.svert(q)), B);
            return;
        }
        if !(inside[0] || inside[1] || inside[2]) {
            return;
        }
        let mut poly = [(Vec3::ZERO, [0.0f32; 2]); 4];
        let mut n = 0;
        for k in 0..3 {
            let (a, b) = ((p[k], B[k]), (p[(k + 1) % 3], B[(k + 1) % 3]));
            let (ia, ib) = (inside[k], inside[(k + 1) % 3]);
            if ia {
                poly[n] = a;
                n += 1;
            }
            if ia != ib {
                let s = (near - a.0.z) / (b.0.z - a.0.z);
                // Exactly on the near plane (rounding must not put it in front).
                let mut q = a.0.lerp(b.0, s);
                q.z = near;
                poly[n] = (q, [a.1[0] + (b.1[0] - a.1[0]) * s, a.1[1] + (b.1[1] - a.1[1]) * s]);
                n += 1;
            }
        }
        for k in 1..n.saturating_sub(1) {
            let (a, b, c) = (poly[0], poly[k], poly[k + 1]);
            emit([self.svert(a.0), self.svert(b.0), self.svert(c.0)], [a.1, b.1, c.1]);
        }
    }
    /// Whether a world-space box can be seen (conservative frustum test).
    pub fn sees_box(&self, min: Vec3, max: Vec3) -> bool {
        let (w, h) = (self.width as f32, self.height as f32);
        if self.ortho {
            let mut mask = 0u8;
            for c in 0..8 {
                let v = self.to_view(Vec3::new(
                    if c & 1 == 0 { min.x } else { max.x },
                    if c & 2 == 0 { min.y } else { max.y },
                    if c & 4 == 0 { min.z } else { max.z },
                ));
                let sx = self.cx + v.x * self.scale;
                let sy = self.cy - v.y * self.scale;
                let mut m = 0u8;
                if sx < 0.0 {
                    m |= 1;
                }
                if sx > w {
                    m |= 2;
                }
                if sy < 0.0 {
                    m |= 4;
                }
                if sy > h {
                    m |= 8;
                }
                if c == 0 {
                    mask = m;
                } else {
                    mask &= m;
                }
                if mask == 0 {
                    return true;
                }
            }
            return mask == 0;
        }
        // x_pix = cx + x * scale / (-z): left of 0 when x * scale < -cx * (-z).
        let near = -self.near;
        let w_cx = w - self.cx;
        let h_cy = h - self.cy;
        let mut mask = 0u8;
        for c in 0..8 {
            let v = self.to_view(Vec3::new(
                if c & 1 == 0 { min.x } else { max.x },
                if c & 2 == 0 { min.y } else { max.y },
                if c & 4 == 0 { min.z } else { max.z },
            ));
            let neg_z = -v.z;
            let xs = v.x * self.scale;
            let nys = -v.y * self.scale;
            let mut m = 0u8;
            if v.z > near {
                m |= 1;
            }
            if xs < -self.cx * neg_z {
                m |= 2;
            }
            if xs > w_cx * neg_z {
                m |= 4;
            }
            if nys < -self.cy * neg_z {
                m |= 8;
            }
            if nys > h_cy * neg_z {
                m |= 16;
            }
            if c == 0 {
                mask = m;
            } else {
                mask &= m;
            }
            if mask == 0 {
                return true;
            }
        }
        mask == 0
    }
}

/// Tile-major frame layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Layout {
    pub w: usize,
    pub h: usize,
    pub tx: usize,
    pub ty: usize,
}

impl Layout {
    pub fn new(w: usize, h: usize) -> Layout {
        Layout { w, h, tx: w.div_ceil(TILE), ty: h.div_ceil(TILE) }
    }
    pub fn tiles(&self) -> usize {
        self.tx * self.ty
    }
    /// Length of a buffer in this layout (whole tiles).
    pub fn len(&self) -> usize {
        self.tiles() * TILE_PX
    }
    #[inline(always)]
    pub fn index(&self, x: usize, y: usize) -> usize {
        ((y / TILE) * self.tx + x / TILE) * TILE_PX + (y % TILE) * TILE + x % TILE
    }
    /// Pixel rectangle of tile `t`: x0, y0, x1, y1 (exclusive), inside the frame.
    pub fn tile_rect(&self, t: usize) -> (usize, usize, usize, usize) {
        let (x0, y0) = ((t % self.tx) * TILE, (t / self.tx) * TILE);
        (x0, y0, (x0 + TILE).min(self.w), (y0 + TILE).min(self.h))
    }
}

/// An affine function of the pixel position, evaluated at pixel centres:
/// `a * x + b * y + c` for integer pixel coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Plane {
    pub a: f32,
    pub b: f32,
    pub c: f32,
}

impl Plane {
    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.a * x as f32 + self.b * y as f32 + self.c
    }
    #[inline(always)]
    pub(crate) fn at_f32(&self, xf: f32, yf: f32) -> f32 {
        self.a * xf + self.b * yf + self.c
    }
    #[inline(always)]
    fn from_basis(f: [f32; 3], dx1: f32, dy1: f32, dx2: f32, dy2: f32, inv_det: f32, x0h: f32, y0h: f32) -> Plane {
        let (df1, df2) = (f[1] - f[0], f[2] - f[0]);
        let a = (df1 * dy2 - df2 * dy1) * inv_det;
        let b = (df2 * dx1 - df1 * dx2) * inv_det;
        let c = f[0] - a * x0h - b * y0h;
        Plane { a, b, c }
    }
}

/// A triangle ready to rasterize.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SetupTri {
    /// Edge functions at the centre of pixel (bx0, by0), with the fill-rule bias.
    e0: [i64; 3],
    /// Steps per pixel in x and y.
    dx: [i64; 3],
    dy: [i64; 3],
    /// Inclusive pixel bounds.
    bx0: i32,
    by0: i32,
    bx1: i32,
    by1: i32,
    /// Depth key.
    pub z: Plane,
    /// Sum of `l_k / w_k` (perspective-correct interpolation denominator).
    pub w: Plane,
    /// Numerators of the source triangle's barycentrics 1 and 2.
    pub u: Plane,
    pub v: Plane,
}

impl SetupTri {
    /// Perspective-correct source barycentrics (b0, b1, b2) at a pixel.
    #[inline(always)]
    pub fn bary(&self, x: usize, y: usize) -> [f32; 3] {
        let (xf, yf) = (x as f32, y as f32);
        let w = self.w.at_f32(xf, yf);
        let inv = if w != 0.0 { 1.0 / w } else { 0.0 };
        let (b1, b2) = (self.u.at_f32(xf, yf) * inv, self.v.at_f32(xf, yf) * inv);
        [1.0 - b1 - b2, b1, b2]
    }
}

/// Which screen winding to keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Facing {
    Both,
    /// Positive signed area in pixel space (y down), i.e. clockwise on screen.
    Positive,
    Negative,
}

/// One setup worker's output: triangles, their payloads and per-tile bins.
#[derive(Debug)]
pub(crate) struct Piece<P> {
    pub tris: Vec<SetupTri>,
    pub data: Vec<P>,
    bins: Vec<Vec<u32>>,
    layout: Layout,
}

impl<P> Default for Piece<P> {
    fn default() -> Self {
        Piece { tris: Vec::new(), data: Vec::new(), bins: Vec::new(), layout: Layout::default() }
    }
}

impl<P: Copy> Piece<P> {
    fn reset(&mut self, layout: Layout) {
        self.tris.clear();
        self.data.clear();
        self.layout = layout;
        self.bins.resize_with(layout.tiles(), Vec::new);
        for b in &mut self.bins {
            b.clear();
        }
    }

    /// Add a triangle of the source triangle (corners with their source
    /// barycentrics). Returns false when it covers no pixel centre.
    pub fn push(&mut self, v: [SVert; 3], bary: [[f32; 2]; 3], facing: Facing, data: P) -> bool {
        let area = (v[1].x - v[0].x) * (v[2].y - v[0].y) - (v[2].x - v[0].x) * (v[1].y - v[0].y);
        if !(area.abs() > 1e-12) {
            return false;
        }
        match facing {
            Facing::Positive if area < 0.0 => return false,
            Facing::Negative if area > 0.0 => return false,
            _ => {}
        }
        let (xmin, xmax) = (v[0].x.min(v[1].x).min(v[2].x), v[0].x.max(v[1].x).max(v[2].x));
        let (ymin, ymax) = (v[0].y.min(v[1].y).min(v[2].y), v[0].y.max(v[1].y).max(v[2].y));
        let (w, h) = (self.layout.w as f32, self.layout.h as f32);
        if !(xmax >= 0.0 && ymax >= 0.0 && xmin <= w && ymin <= h) {
            return false;
        }
        // Pixels whose centres the bounds can contain.
        let x0 = fceil(xmin - 0.5).max(0.0);
        let x1 = ffloor(xmax - 0.5).min(w - 1.0);
        let y0 = fceil(ymin - 0.5).max(0.0);
        let y1 = ffloor(ymax - 0.5).min(h - 1.0);
        if x1 < x0 || y1 < y0 {
            return false;
        }
        let bounds = [x0 as i32, y0 as i32, x1 as i32, y1 as i32];
        let build_planes = || {
            let inv_det = 1.0 / area;
            let dx1 = v[1].x - v[0].x;
            let dy1 = v[1].y - v[0].y;
            let dx2 = v[2].x - v[0].x;
            let dy2 = v[2].y - v[0].y;
            let x0h = v[0].x - 0.5;
            let y0h = v[0].y - 0.5;
            let z = Plane::from_basis([v[0].z, v[1].z, v[2].z], dx1, dy1, dx2, dy2, inv_det, x0h, y0h);
            let wp = Plane::from_basis([v[0].iw, v[1].iw, v[2].iw], dx1, dy1, dx2, dy2, inv_det, x0h, y0h);
            let u = Plane::from_basis(
                [v[0].iw * bary[0][0], v[1].iw * bary[1][0], v[2].iw * bary[2][0]],
                dx1,
                dy1,
                dx2,
                dy2,
                inv_det,
                x0h,
                y0h,
            );
            let vp = Plane::from_basis(
                [v[0].iw * bary[0][1], v[1].iw * bary[1][1], v[2].iw * bary[2][1]],
                dx1,
                dy1,
                dx2,
                dy2,
                inv_det,
                x0h,
                y0h,
            );
            (z, wp, u, vp)
        };
        if xmin >= -GUARD && ymin >= -GUARD && xmax <= GUARD && ymax <= GUARD {
            // Snap to 24.8 fixed point first so sub-pixel / degenerate
            // triangles return before paying for the four plane setups.
            let fx = [fround(v[0].x * SUB), fround(v[1].x * SUB), fround(v[2].x * SUB)];
            let fy = [fround(v[0].y * SUB), fround(v[1].y * SUB), fround(v[2].y * SUB)];
            let farea = (fx[1] - fx[0]) * (fy[2] - fy[0]) - (fx[2] - fx[0]) * (fy[1] - fy[0]);
            if farea == 0 {
                return false;
            }
            let (z, wp, u, vp) = build_planes();
            return self.add_fixed(fx, fy, farea, bounds, z, wp, u, vp, data);
        }
        // Clip to the guard band in 2D on the stack (at most 7 vertices;
        // the planes stay the whole triangle's).
        let (z, wp, u, vp) = build_planes();
        let mut buf_a = [(0.0f32, 0.0f32); 8];
        let mut buf_b = [(0.0f32, 0.0f32); 8];
        buf_a[0] = (v[0].x, v[0].y);
        buf_a[1] = (v[1].x, v[1].y);
        buf_a[2] = (v[2].x, v[2].y);
        let mut n = 3usize;
        for (axis, lim, keep_below) in [(0, GUARD, true), (0, -GUARD, false), (1, GUARD, true), (1, -GUARD, false)] {
            let get = |p: (f32, f32)| if axis == 0 { p.0 } else { p.1 };
            let inside = |p: (f32, f32)| if keep_below { get(p) <= lim } else { get(p) >= lim };
            let mut m = 0usize;
            for i in 0..n {
                let a = buf_a[i];
                let b = buf_a[if i + 1 == n { 0 } else { i + 1 }];
                let ia = inside(a);
                let ib = inside(b);
                if ia && m < 8 {
                    buf_b[m] = a;
                    m += 1;
                }
                if ia != ib && m < 8 {
                    let t = (lim - get(a)) / (get(b) - get(a));
                    buf_b[m] = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
                    m += 1;
                }
            }
            if m < 3 {
                return false;
            }
            buf_a[..m].copy_from_slice(&buf_b[..m]);
            n = m;
        }
        let mut any = false;
        for k in 1..n - 1 {
            let p = [buf_a[0], buf_a[k], buf_a[k + 1]];
            let fx = [fround(p[0].0 * SUB), fround(p[1].0 * SUB), fround(p[2].0 * SUB)];
            let fy = [fround(p[0].1 * SUB), fround(p[1].1 * SUB), fround(p[2].1 * SUB)];
            let farea = (fx[1] - fx[0]) * (fy[2] - fy[0]) - (fx[2] - fx[0]) * (fy[1] - fy[0]);
            if farea != 0 {
                any |= self.add_fixed(fx, fy, farea, bounds, z, wp, u, vp, data);
            }
        }
        any
    }

    #[allow(clippy::too_many_arguments)]
    fn add_fixed(
        &mut self,
        fx: [i64; 3],
        fy: [i64; 3],
        area: i64,
        bounds: [i32; 4],
        z: Plane,
        w: Plane,
        u: Plane,
        v: Plane,
        data: P,
    ) -> bool {
        // Positive orientation; edge k runs from corner k+1 to k+2.
        let (fx, fy) = if area > 0 { (fx, fy) } else { ([fx[0], fx[2], fx[1]], [fy[0], fy[2], fy[1]]) };
        // Bounds of this (possibly guard-clipped) part.
        let half = (SUB as i64) / 2;
        let px = |f: i64| f >> SUB_BITS;
        let xmin = fx[0].min(fx[1]).min(fx[2]);
        let xmax = fx[0].max(fx[1]).max(fx[2]);
        let ymin = fy[0].min(fy[1]).min(fy[2]);
        let ymax = fy[0].max(fy[1]).max(fy[2]);
        let bx0 = (px(xmin - half + (1 << SUB_BITS) - 1) as i32).max(bounds[0]);
        let bx1 = (px(xmax - half) as i32).min(bounds[2]);
        let by0 = (px(ymin - half + (1 << SUB_BITS) - 1) as i32).max(bounds[1]);
        let by1 = (px(ymax - half) as i32).min(bounds[3]);
        if bx1 < bx0 || by1 < by0 {
            return false;
        }
        let (cx, cy) = (bx0 as i64 * (1 << SUB_BITS) + half, by0 as i64 * (1 << SUB_BITS) + half);
        let mut e0 = [0i64; 3];
        let mut dx = [0i64; 3];
        let mut dy = [0i64; 3];
        for k in 0..3 {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            let (ex, ey) = (fx[j] - fx[i], fy[j] - fy[i]);
            // E(P) = ex * (Py - Yi) - ey * (Px - Xi): >= 0 inside.
            let top_left = (ey == 0 && ex > 0) || ey < 0;
            let bias = if top_left { 0 } else { -1 };
            e0[k] = ex * (cy - fy[i]) - ey * (cx - fx[i]) + bias;
            dx[k] = -ey << SUB_BITS;
            dy[k] = ex << SUB_BITS;
        }
        let local = self.tris.len() as u32;
        if local >= 1 << LOCAL_BITS {
            return false;
        }
        let l = self.layout;
        let tx0 = bx0 as usize / TILE;
        let tx1 = bx1 as usize / TILE;
        let ty0 = by0 as usize / TILE;
        let ty1 = by1 as usize / TILE;
        if tx0 == tx1 && ty0 == ty1 {
            // Single-tile fast path (most triangles in dense meshes).
            let nx = (bx1 - bx0) as i64;
            let ny = (by1 - by0) as i64;
            let m0 = e0[0] + dx[0].max(0) * nx + dy[0].max(0) * ny;
            let m1 = e0[1] + dx[1].max(0) * nx + dy[1].max(0) * ny;
            let m2 = e0[2] + dx[2].max(0) * nx + dy[2].max(0) * ny;
            if (m0 | m1 | m2) < 0 {
                return false;
            }
            self.tris.push(SetupTri { e0, dx, dy, bx0, by0, bx1, by1, z, w, u, v });
            self.data.push(data);
            self.bins[ty0 * l.tx + tx0].push(local);
            return true;
        }
        self.tris.push(SetupTri { e0, dx, dy, bx0, by0, bx1, by1, z, w, u, v });
        self.data.push(data);
        if tx0 == tx1 || ty0 == ty1 {
            for ty in ty0..=ty1 {
                let row_base = ty * l.tx;
                for tx in tx0..=tx1 {
                    self.bins[row_base + tx].push(local);
                }
            }
        } else {
            // Multi-tile 2D block: reject tiles completely outside any edge
            // during binning so empty tiles never visit this triangle.
            let dx_pos = [dx[0].max(0), dx[1].max(0), dx[2].max(0)];
            let dy_pos = [dy[0].max(0), dy[1].max(0), dy[2].max(0)];
            for ty in ty0..=ty1 {
                let ry0 = by0.max((ty * TILE) as i32) as i64;
                let ry1 = by1.min(((ty + 1) * TILE - 1) as i32) as i64;
                let oy = ry0 - by0 as i64;
                let ny = ry1 - ry0;
                let base0 = e0[0] + dy[0] * oy + dy_pos[0] * ny;
                let base1 = e0[1] + dy[1] * oy + dy_pos[1] * ny;
                let base2 = e0[2] + dy[2] * oy + dy_pos[2] * ny;
                let row_base = ty * l.tx;
                for tx in tx0..=tx1 {
                    let rx0 = bx0.max((tx * TILE) as i32) as i64;
                    let rx1 = bx1.min(((tx + 1) * TILE - 1) as i32) as i64;
                    let ox = rx0 - bx0 as i64;
                    let nx = rx1 - rx0;
                    let m0 = base0 + dx[0] * ox + dx_pos[0] * nx;
                    let m1 = base1 + dx[1] * ox + dx_pos[1] * nx;
                    let m2 = base2 + dx[2] * ox + dx_pos[2] * nx;
                    if (m0 | m1 | m2) >= 0 {
                        self.bins[row_base + tx].push(local);
                    }
                }
            }
        }
        true
    }
}

/// Setup output of all pieces for one frame (keeps capacity between frames).
#[derive(Debug)]
pub(crate) struct Bins<P> {
    pub pieces: Vec<Piece<P>>,
    pub layout: Layout,
}

impl<P> Default for Bins<P> {
    fn default() -> Self {
        Bins { pieces: Vec::new(), layout: Layout::default() }
    }
}

impl<P: Copy + Send + Sync> Bins<P> {
    /// Empty for a frame of `layout` with `pieces` setup pieces.
    pub fn begin(&mut self, layout: Layout, pieces: usize) {
        self.layout = layout;
        self.pieces.resize_with(pieces.clamp(1, 255), Piece::default);
        for p in &mut self.pieces {
            p.reset(layout);
        }
    }

    /// Fill piece `k` with `f(k, piece)` for every piece, in parallel.
    pub fn setup(&mut self, threads: usize, f: impl Fn(usize, &mut Piece<P>) + Sync) {
        parallel_for_each(self.pieces.iter_mut().enumerate(), threads, |(k, p)| f(k, p));
    }

    #[inline(always)]
    pub fn get(&self, id: u32) -> (&SetupTri, &P) {
        let p = &self.pieces[(id >> LOCAL_BITS) as usize];
        let l = (id & ((1 << LOCAL_BITS) - 1)) as usize;
        (&p.tris[l], &p.data[l])
    }

    /// Visit the triangles binned to tile `t`, in order: (id, triangle).
    #[inline]
    pub fn for_tile(&self, t: usize, mut f: impl FnMut(u32, &SetupTri, &P)) {
        for (k, p) in self.pieces.iter().enumerate() {
            for &l in &p.bins[t] {
                f(((k as u32) << LOCAL_BITS) | l, &p.tris[l as usize], &p.data[l as usize]);
            }
        }
    }

    #[allow(dead_code)]
    pub fn count(&self) -> usize {
        self.pieces.iter().map(|p| p.tris.len()).sum()
    }

    /// Depth test and write the nearest triangle id per pixel (larger depth
    /// keys win; ties keep the first). Buffers are resized and cleared.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn visibility(&self, depth: &mut Vec<f32>, ids: &mut Vec<u32>, threads: usize) {
        let l = self.layout;
        depth.resize(l.len(), 0.0);
        ids.resize(l.len(), 0);
        parallel_for_each(depth.chunks_mut(TILE_PX).zip(ids.chunks_mut(TILE_PX)).enumerate(), threads, |(t, (d, id))| {
            d.fill(f32::NEG_INFINITY);
            id.fill(NO_ID);
            let rect = l.tile_rect(t);
            self.for_tile(t, |tid, tri, _| {
                raster_tile_visibility(tri, rect, tid, d, id);
            });
        });
    }

    /// Depth only (shadow maps): nearest depth key per pixel.
    pub fn depth_only(&self, depth: &mut Vec<f32>, threads: usize) {
        let l = self.layout;
        depth.resize(l.len(), 0.0);
        parallel_for_each(depth.chunks_mut(TILE_PX).enumerate(), threads, |(t, d)| {
            d.fill(f32::NEG_INFINITY);
            let rect = l.tile_rect(t);
            self.for_tile(t, |_, tri, _| {
                raster_tile_depth(tri, rect, d);
            });
        });
    }
}

/// Narrow `[lo, hi]` (inclusive x-offsets from `x0`) to the exact integer
/// sub-interval where `r + dx * i >= 0`. Returns false when empty.
#[inline(always)]
fn clip_span_edge(r: i64, dx: i64, lo: &mut i64, hi: &mut i64) -> bool {
    if dx > 0 {
        if r + dx * *lo >= 0 {
            return true;
        }
        if r + dx * *hi < 0 {
            return false;
        }
        // Edge strictly crosses [lo, hi], so r < 0 and need <= hi.
        *lo = (-r + dx - 1) / dx;
        *lo <= *hi
    } else if dx < 0 {
        if r + dx * *hi >= 0 {
            return true;
        }
        if r + dx * *lo < 0 {
            return false;
        }
        // Edge strictly crosses [lo, hi], so r >= 0 and lim >= lo.
        *hi = r / (-dx);
        *lo <= *hi
    } else {
        r >= 0
    }
}

/// Call `span(row_off, lx0, lx1, sx0, y)` for every non-empty horizontal
/// scanline span of tile `rect` (x0, y0, x1, y1 exclusive) covered by `t`,
/// where every pixel in `row_off + lx0..=row_off + lx1` is guaranteed inside
/// the triangle (`sx0` is the screen x of `lx0`).
#[inline(always)]
fn raster_tile_spans(
    t: &SetupTri,
    rect: (usize, usize, usize, usize),
    mut span: impl FnMut(usize, usize, usize, usize, usize),
) {
    let x0 = t.bx0.max(rect.0 as i32);
    let x1 = t.bx1.min(rect.2 as i32 - 1);
    let y0 = t.by0.max(rect.1 as i32);
    let y1 = t.by1.min(rect.3 as i32 - 1);
    if x1 < x0 || y1 < y0 {
        return;
    }
    let x0 = x0 as usize;
    let x1 = x1 as usize;
    let y0 = y0 as usize;
    let y1 = y1 as usize;
    let ox = x0 as i64 - t.bx0 as i64;
    let oy = y0 as i64 - t.by0 as i64;
    let (dx0, dx1, dx2) = (t.dx[0], t.dx[1], t.dx[2]);
    let (dy0, dy1, dy2) = (t.dy[0], t.dy[1], t.dy[2]);
    let mut r0 = t.e0[0] + dx0 * ox + dy0 * oy;
    let mut r1 = t.e0[1] + dx1 * ox + dy1 * oy;
    let mut r2 = t.e0[2] + dx2 * ox + dy2 * oy;
    let nx = (x1 - x0) as i64;
    let ny = (y1 - y0) as i64;
    // Whole-block trivial reject: any edge negative at its maximum corner.
    let max0 = r0 + dx0.max(0) * nx + dy0.max(0) * ny;
    let max1 = r1 + dx1.max(0) * nx + dy1.max(0) * ny;
    let max2 = r2 + dx2.max(0) * nx + dy2.max(0) * ny;
    if (max0 | max1 | max2) < 0 {
        return;
    }
    // Whole-block trivial accept: all three edges >= 0 at their minimum corner.
    let min0 = r0 + dx0.min(0) * nx + dy0.min(0) * ny;
    let min1 = r1 + dx1.min(0) * nx + dy1.min(0) * ny;
    let min2 = r2 + dx2.min(0) * nx + dy2.min(0) * ny;
    let base_lx = x0 & (TILE - 1);
    if (min0 | min1 | min2) >= 0 {
        let lx1 = x1 & (TILE - 1);
        for y in y0..=y1 {
            span((y & (TILE - 1)) * TILE, base_lx, lx1, x0, y);
        }
        return;
    }
    // Partial coverage: compute the exact covered x-span on each scanline so
    // zero outside-triangle pixels are ever tested or shaded.
    for y in y0..=y1 {
        let mut lo = 0i64;
        let mut hi = nx;
        if clip_span_edge(r0, dx0, &mut lo, &mut hi)
            && clip_span_edge(r1, dx1, &mut lo, &mut hi)
            && clip_span_edge(r2, dx2, &mut lo, &mut hi)
        {
            let lo_u = lo as usize;
            let hi_u = hi as usize;
            span((y & (TILE - 1)) * TILE, base_lx + lo_u, base_lx + hi_u, x0 + lo_u, y);
        }
        r0 += dy0;
        r1 += dy1;
        r2 += dy2;
    }
}

/// Depth-only tile rasterizer (shadow maps): steps depth across exact
/// covered scanline spans with contiguous tile-slice writes.
#[inline(always)]
pub(crate) fn raster_tile_depth(t: &SetupTri, rect: (usize, usize, usize, usize), depth: &mut [f32]) {
    let z_a = t.z.a;
    let z_b = t.z.b;
    let z_c = t.z.c;
    raster_tile_spans(t, rect, |row_off, lx0, lx1, sx0, y| {
        let z_by = z_b * y as f32;
        let mut xf = sx0 as f32;
        for dz in &mut depth[row_off + lx0..=row_off + lx1] {
            let z = (z_a * xf + z_by) + z_c;
            if z > *dz {
                *dz = z;
            }
            xf += 1.0;
        }
    });
}

/// Opaque visibility-buffer tile rasterizer: early-Z across exact covered
/// scanline spans with contiguous tile-slice writes.
#[inline(always)]
pub(crate) fn raster_tile_visibility(
    t: &SetupTri,
    rect: (usize, usize, usize, usize),
    tid: u32,
    depth: &mut [f32],
    ids: &mut [u32],
) {
    let z_a = t.z.a;
    let z_b = t.z.b;
    let z_c = t.z.c;
    raster_tile_spans(t, rect, |row_off, lx0, lx1, sx0, y| {
        let z_by = z_b * y as f32;
        let mut xf = sx0 as f32;
        let start = row_off + lx0;
        let end = row_off + lx1;
        for (dz, idz) in depth[start..=end].iter_mut().zip(&mut ids[start..=end]) {
            let z = (z_a * xf + z_by) + z_c;
            if z > *dz {
                *dz = z;
                *idz = tid;
            }
            xf += 1.0;
        }
    });
}

/// Call `f(local index in the tile, x, y)` for every pixel centre of tile
/// `rect` (x0, y0, x1, y1 exclusive) covered by `t`.
#[inline(always)]
pub(crate) fn raster_tile(t: &SetupTri, rect: (usize, usize, usize, usize), mut f: impl FnMut(usize, usize, usize)) {
    raster_tile_spans(t, rect, |row_off, lx0, lx1, sx0, y| {
        let mut x = sx0;
        for k in row_off + lx0..=row_off + lx1 {
            f(k, x, y);
            x += 1;
        }
    });
}

/// Split `ranges` (half-open index ranges, in order) into `pieces` runs of
/// about equal total length. Returns, per piece, its sub-ranges.
pub(crate) fn split_ranges(ranges: &[(usize, usize)], pieces: usize) -> Vec<Vec<(usize, usize)>> {
    let total: usize = ranges.iter().map(|r| r.1 - r.0).sum();
    let pieces = pieces.max(1);
    let per = total.div_ceil(pieces).max(1);
    let mut out = vec![Vec::new(); pieces];
    let (mut k, mut filled) = (0, 0);
    for &(mut a, b) in ranges {
        while a < b {
            let take = (per - filled).min(b - a);
            out[k].push((a, a + take));
            a += take;
            filled += take;
            if filled == per && k + 1 < pieces {
                k += 1;
                filled = 0;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sv(x: f32, y: f32) -> SVert {
        SVert { x, y, z: 1.0, iw: 1.0 }
    }

    fn coverage(bins: &Bins<u32>, w: usize, h: usize) -> Vec<u32> {
        let (mut d, mut ids) = (Vec::new(), Vec::new());
        bins.visibility(&mut d, &mut ids, 3);
        let l = bins.layout;
        (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| ids[l.index(x, y)]).collect()
    }

    #[test]
    fn shared_edges_fill_each_pixel_once() {
        // A fan of triangles around a centre: every covered pixel belongs to
        // exactly one triangle (top-left rule), whatever the winding.
        let (w, h) = (70, 50);
        let l = Layout::new(w, h);
        let c = sv(33.3, 24.7);
        let n = 13;
        let mut counts = vec![0u32; w * h];
        for k in 0..n {
            let a0 = k as f32 / n as f32 * core::f32::consts::TAU;
            let a1 = (k + 1) as f32 / n as f32 * core::f32::consts::TAU;
            let p0 = sv(33.3 + 20.0 * a0.cos(), 24.7 + 20.0 * a0.sin());
            let p1 = sv(33.3 + 20.0 * a1.cos(), 24.7 + 20.0 * a1.sin());
            let mut bins = Bins::<u32>::default();
            bins.begin(l, 1);
            let tri = if k % 2 == 0 { [c, p0, p1] } else { [c, p1, p0] };
            bins.pieces[0].push(tri, [[0.0; 2]; 3], Facing::Both, 0);
            for (i, id) in coverage(&bins, w, h).into_iter().enumerate() {
                counts[i] += (id != NO_ID) as u32;
            }
        }
        assert!(counts.iter().all(|&c| c <= 1));
        let filled = counts.iter().filter(|&&c| c == 1).count();
        // Area of the 13-gon of radius 20.
        let area = 0.5 * n as f32 * 400.0 * (core::f32::consts::TAU / n as f32).sin();
        assert!((filled as f32 - area).abs() < area * 0.03, "{filled} vs {area}");
    }

    #[test]
    fn guard_band_and_planes() {
        let (w, h) = (40, 30);
        let l = Layout::new(w, h);
        let mut bins = Bins::<u32>::default();
        bins.begin(l, 1);
        // Huge triangle covering the whole frame.
        let v = [SVert { x: -1e7, y: -1e7, z: 0.5, iw: 1.0 }, SVert { x: 1e7, y: -1e7, z: 0.5, iw: 1.0 }, SVert { x: 0.0, y: 1e7, z: 0.5, iw: 1.0 }];
        assert!(bins.pieces[0].push(v, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], Facing::Both, 7));
        let ids = coverage(&bins, w, h);
        assert!(ids.iter().all(|&i| i != NO_ID));
        let (t, d) = bins.get(ids[0]);
        assert_eq!(*d, 7);
        let b = t.bary(20, 15);
        assert!((b[0] + b[1] + b[2] - 1.0).abs() < 1e-4);
        // Off-screen and back-facing triangles are dropped.
        assert!(!bins.pieces[0].push([sv(-10.0, -10.0), sv(-5.0, -10.0), sv(-5.0, -5.0)], [[0.0; 2]; 3], Facing::Both, 0));
        let cw = [sv(1.0, 1.0), sv(10.0, 1.0), sv(1.0, 10.0)];
        assert!(bins.pieces[0].push(cw, [[0.0; 2]; 3], Facing::Positive, 0));
        assert!(!bins.pieces[0].push(cw, [[0.0; 2]; 3], Facing::Negative, 0));
    }

    #[test]
    fn split_ranges_covers_everything_in_order() {
        let r = [(0, 10), (20, 23), (30, 31)];
        let s = split_ranges(&r, 4);
        let flat: Vec<usize> = s.iter().flatten().flat_map(|&(a, b)| a..b).collect();
        let want: Vec<usize> = r.iter().flat_map(|&(a, b)| a..b).collect();
        assert_eq!(flat, want);
        assert!(s.iter().all(|p| p.iter().map(|r| r.1 - r.0).sum::<usize>() <= 4));
    }

    /// Verbatim reference edge-function rasterizer matching `origin/master`,
    /// used to verify exact pixel-for-pixel coverage and depth parity.
    fn ref_raster_tile(t: &SetupTri, rect: (usize, usize, usize, usize), mut f: impl FnMut(usize, usize, usize)) {
        let x0 = (t.bx0.max(rect.0 as i32)) as usize;
        let x1 = (t.bx1.min(rect.2 as i32 - 1)) as i64;
        let y0 = (t.by0.max(rect.1 as i32)) as usize;
        let y1 = (t.by1.min(rect.3 as i32 - 1)) as i64;
        if (x1 as i32) < x0 as i32 || (y1 as i32) < y0 as i32 {
            return;
        }
        let (ox, oy) = ((x0 as i64 - t.bx0 as i64), (y0 as i64 - t.by0 as i64));
        let mut row = [0i64; 3];
        for k in 0..3 {
            row[k] = t.e0[k] + t.dx[k] * ox + t.dy[k] * oy;
        }
        for y in y0..=y1 as usize {
            let base = (y % TILE) * TILE;
            let (mut a, mut b, mut c) = (row[0], row[1], row[2]);
            for x in x0..=x1 as usize {
                if (a | b | c) >= 0 {
                    f(base + x % TILE, x, y);
                }
                a += t.dx[0];
                b += t.dx[1];
                c += t.dx[2];
            }
            row[0] += t.dy[0];
            row[1] += t.dy[1];
            row[2] += t.dy[2];
        }
    }

    #[test]
    fn span_raster_and_binning_match_reference_pixel_for_pixel() {
        let (w, h) = (137, 99);
        let l = Layout::new(w, h);
        let mut bins = Bins::<u32>::default();
        bins.begin(l, 1);
        let mut state = 0x1234_5678u32;
        let mut next_f = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 * (1.0 / 16_777_216.0)
        };
        // Mix of small, medium, large multi-tile, horizontal/vertical-edge,
        // slivers, negative-area, and guard-band clipped triangles.
        for i in 0..200u32 {
            let tri = if i == 0 {
                [
                    SVert { x: -1e6, y: -1e6, z: 0.2, iw: 0.5 },
                    SVert { x: 1e6, y: -1e6, z: 0.3, iw: 0.5 },
                    SVert { x: 0.0, y: 1e6, z: 0.4, iw: 0.5 },
                ]
            } else if i == 1 {
                // Exact horizontal & vertical edges
                [
                    SVert { x: 10.0, y: 10.0, z: 0.8, iw: 1.0 },
                    SVert { x: 95.0, y: 10.0, z: 0.8, iw: 1.0 },
                    SVert { x: 10.0, y: 75.0, z: 0.8, iw: 1.0 },
                ]
            } else {
                let scale = if i % 4 == 0 { 160.0 } else if i % 4 == 1 { 40.0 } else { 8.0 };
                let cx = next_f() * w as f32;
                let cy = next_f() * h as f32;
                let mut v = [SVert::default(); 3];
                for p in &mut v {
                    p.x = cx + (next_f() - 0.5) * scale;
                    p.y = cy + (next_f() - 0.5) * scale;
                    p.z = 0.1 + next_f() * 0.9;
                    p.iw = 0.5 + next_f();
                }
                v
            };
            bins.pieces[0].push(tri, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], Facing::Both, i);
        }
        // Check exact pixel-for-pixel coverage & depth against reference across ALL tiles.
        let mut opt_d = Vec::new();
        let mut opt_ids = Vec::new();
        bins.visibility(&mut opt_d, &mut opt_ids, 2);
        let mut opt_depth_only = Vec::new();
        bins.depth_only(&mut opt_depth_only, 2);

        let mut ref_d = vec![f32::NEG_INFINITY; l.len()];
        let mut ref_ids = vec![NO_ID; l.len()];
        for t in 0..l.tiles() {
            let rect = l.tile_rect(t);
            let d = &mut ref_d[t * TILE_PX..(t + 1) * TILE_PX];
            let id = &mut ref_ids[t * TILE_PX..(t + 1) * TILE_PX];
            for (local, tri) in bins.pieces[0].tris.iter().enumerate() {
                ref_raster_tile(tri, rect, |k, x, y| {
                    let z = tri.z.at(x, y);
                    if z > d[k] {
                        d[k] = z;
                        id[k] = local as u32;
                    }
                });
            }
        }
        assert_eq!(opt_ids, ref_ids, "visibility IDs must match reference pixel-for-pixel");
        for (idx, ((&a, &b), &c)) in opt_d.iter().zip(&ref_d).zip(&opt_depth_only).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "bit-exact depth mismatch at {idx}: {a} vs {b}");
            assert_eq!(a.to_bits(), c.to_bits(), "depth_only must match visibility depth at {idx}");
        }
    }
}
