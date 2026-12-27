// SPDX-License-Identifier: GPL-3.0-only
//! A frame as Display describes it: items back to front, clipped and encoded
//! for the 2D engine.

use crate::push::Push;
use crate::twod::{Op, Rect, Surface, TwoD};

/// One image placed on the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub src: Surface,
    /// The part of `src` shown; its size is the size drawn (1:1).
    pub from: Rect,
    /// Where `from`'s top-left lands on the frame.
    pub x: i32,
    pub y: i32,
    pub op: Op,
    /// Whole-layer opacity (fades), 255 = as is.
    pub alpha: u8,
}

/// A whole image stretched to `shown_w` x `shown_h` (a game rendering at a
/// lower size than its window: the scaling rides on the copy the desktop
/// makes anyway). Only `dst` of the stretched image is drawn; (`ox`, `oy`) is
/// where `dst`'s top-left lies in the stretched image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scaled {
    pub src: Surface,
    pub shown_w: u32,
    pub shown_h: u32,
    pub dst: Rect,
    pub ox: i32,
    pub oy: i32,
    pub op: Op,
    pub alpha: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    /// Replace `rect` with a premultiplied colour.
    Fill { rect: Rect, color: u32 },
    Layer(Layer),
    Scaled(Scaled),
}

impl Scaled {
    /// 32.32 source steps per destination pixel.
    pub fn steps(&self) -> (u64, u64) {
        if self.shown_w == 0 || self.shown_h == 0 { return (0, 0); }
        (((self.src.width as u64) << 32) / self.shown_w as u64, ((self.src.height as u64) << 32) / self.shown_h as u64)
    }

    /// The frame rectangle drawn and the stretched-image position of its
    /// top-left, clipped to the stretched image and `bounds`.
    pub fn placed(&self, bounds: &Rect) -> Option<(Rect, i32, i32)> {
        let image = Rect::new(self.dst.x - self.ox, self.dst.y - self.oy, self.shown_w as i32, self.shown_h as i32);
        let r = self.dst.intersect(&image).intersect(bounds);
        if r.is_empty() || self.shown_w == 0 || self.shown_h == 0 || self.alpha == 0 && self.op == Op::Over { return None; }
        Some((r, self.ox + (r.x - self.dst.x), self.oy + (r.y - self.dst.y)))
    }
}

impl Layer {
    /// The frame rectangle drawn and the matching source corner, clipped to
    /// the source image, `from` and `bounds`. None when nothing is drawn.
    pub fn placed(&self, bounds: &Rect) -> Option<(Rect, i32, i32)> {
        let from = self.from.intersect(&Rect::new(0, 0, self.src.width as i32, self.src.height as i32));
        let dx = self.x - self.from.x;
        let dy = self.y - self.from.y;
        let on_frame = Rect::new(from.x + dx, from.y + dy, from.w, from.h).intersect(bounds);
        if on_frame.is_empty() || self.alpha == 0 && self.op == Op::Over { return None; }
        Some((on_frame, on_frame.x - dx, on_frame.y - dy))
    }
}

/// Encodes `items` onto `target`, clipped to `clip` (the damage; the whole
/// target for a full frame). Bind and init the engine first (`TwoD::init`);
/// add [`TwoD::barrier`] before anything reads the result.
pub fn encode(e: &mut TwoD, p: &mut Push, target: &Surface, clip: Rect, items: &[Item]) {
    let bounds = clip.intersect(&Rect::new(0, 0, target.width as i32, target.height as i32));
    if bounds.is_empty() { return; }
    e.dst(p, target);
    for item in items {
        match *item {
            Item::Fill { rect, color } => e.fill(p, rect.intersect(&bounds), color),
            Item::Layer(l) => {
                if let Some((r, sx, sy)) = l.placed(&bounds) {
                    e.src(p, &l.src);
                    e.blit(p, r, sx, sy, l.op, l.alpha);
                }
            }
            Item::Scaled(sc) => {
                if let Some((r, ox, oy)) = sc.placed(&bounds) {
                    let (du, dv) = sc.steps();
                    e.src(p, &sc.src);
                    e.blit_scaled_fixed(p, r, ox as u64 * du, oy as u64 * dv, du, dv, sc.op, sc.alpha);
                }
            }
        }
    }
}
