// SPDX-License-Identifier: GPL-3.0-only
//! The CPU reference: the same items, the same rules, one pixel at a time.
//! It is what the x17 checks compare GPU frames against and the fallback
//! composer when there is no GPU.

use crate::scene::Item;
use crate::twod::{Format, Op, Rect, Surface};

/// `a * b / 255`, rounded to nearest.
pub const fn mul255(a: u32, b: u32) -> u32 {
    let t = a * b + 128;
    (t + (t >> 8)) >> 8
}

/// Every channel of a premultiplied pixel times `alpha / 255`.
pub const fn scale(px: u32, alpha: u8) -> u32 {
    if alpha == 255 { return px; }
    let a = alpha as u32;
    mul255(px >> 24, a) << 24 | mul255(px >> 16 & 0xff, a) << 16 | mul255(px >> 8 & 0xff, a) << 8 | mul255(px & 0xff, a)
}

/// Premultiplied source over destination.
pub const fn over(dst: u32, src: u32) -> u32 {
    let keep = 255 - (src >> 24);
    let mut out = 0;
    let mut shift = 0;
    while shift < 32 {
        let v = (src >> shift & 0xff) + mul255(dst >> shift & 0xff, keep);
        out |= (if v > 255 { 255 } else { v }) << shift;
        shift += 8;
    }
    out
}

/// A source pixel as the engine reads it: XRGB reads alpha as opaque.
pub const fn read(format: Format, px: u32) -> u32 {
    match format {
        Format::Xrgb8888 => px | 0xff00_0000,
        Format::Argb8888 => px,
    }
}

/// One layer step: what `op` at `alpha` makes of `dst` under `src`.
pub const fn apply(dst: u32, src: u32, op: Op, alpha: u8) -> u32 {
    let s = scale(src, alpha);
    match op {
        Op::Copy => s,
        Op::Over => over(dst, s),
    }
}

/// The finished pixel at (`x`, `y`) of a frame whose previous content there
/// was `under`. `fetch(surface, sx, sy)` reads a source pixel.
pub fn compose_pixel(items: &[Item], bounds: &Rect, x: i32, y: i32, under: u32,
    mut fetch: impl FnMut(&Surface, i32, i32) -> u32) -> u32 {
    let mut px = under;
    if !bounds.contains(x, y) { return px; }
    for item in items {
        match *item {
            Item::Fill { rect, color } => if rect.contains(x, y) { px = color; },
            Item::Layer(l) => {
                if let Some((r, sx, sy)) = l.placed(bounds) {
                    if r.contains(x, y) {
                        let s = read(l.src.format, fetch(&l.src, sx + (x - r.x), sy + (y - r.y)));
                        px = apply(px, s, l.op, l.alpha);
                    }
                }
            }
            Item::Scaled(sc) => {
                if let Some((r, ox, oy)) = sc.placed(bounds) {
                    if r.contains(x, y) {
                        // Nearest source pixel under the destination pixel's
                        // centre; the engine filters bilinearly, so checks
                        // compare scaled items within a tolerance.
                        let (du, dv) = sc.steps();
                        let u = ((2 * (ox + x - r.x) as u64 + 1) * du / 2) >> 32;
                        let v = ((2 * (oy + y - r.y) as u64 + 1) * dv / 2) >> 32;
                        let s = read(sc.src.format, fetch(&sc.src, u as i32, v as i32));
                        px = apply(px, s, sc.op, sc.alpha);
                    }
                }
            }
        }
    }
    px
}

/// Largest per-channel difference between two pixels.
pub const fn channel_diff(a: u32, b: u32) -> u32 {
    let mut worst = 0;
    let mut shift = 0;
    while shift < 32 {
        let x = a >> shift & 0xff;
        let y = b >> shift & 0xff;
        let d = if x > y { x - y } else { y - x };
        if d > worst { worst = d; }
        shift += 8;
    }
    worst
}
