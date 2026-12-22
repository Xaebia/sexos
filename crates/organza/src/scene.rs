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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    /// Replace `rect` with a premultiplied colour.
    Fill { rect: Rect, color: u32 },
    Layer(Layer),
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
        }
    }
}
