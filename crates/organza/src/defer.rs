// SPDX-License-Identifier: GPL-3.0-only
//! Deferred content copies: Display's side of handing window content to the GPU.
//!
//! While Display rasters a frame, each visible run of a program's pixels
//! (one row, `x0..x1`, from a source page at `sx, sy`) is recorded here
//! instead of being copied by the CPU. Anything that later needs those pixels
//! on the CPU in the same frame (a shadow or corner arc blended over them)
//! first [`Deferred::take`]s that part back and copies it itself. At the end
//! of the body pass the runs left become rectangles ([`Deferred::pieces`])
//! that the GPU copies in one go; if the GPU can't, Display copies every run
//! on the CPU ([`Deferred::runs`]) and the frame is the same.
//!
//! Runs must be recorded in non-decreasing row order: [`Deferred::push`]
//! refuses one that goes back up (the caller then copies it at once), so all
//! runs of a row sit together and `take` finds them without a full scan.

use crate::twod::Rect;

/// One recorded row run: frame row `y`, columns `x0..x1`, read from source
/// `source` starting at (`sx`, `sy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run { pub y: u16, pub x0: u16, pub x1: u16, pub source: u8, pub sx: u16, pub sy: u16 }

impl Run {
    pub const EMPTY: Run = Run { y: 0, x0: 0, x1: 0, source: 0, sx: 0, sy: 0 };
    pub const fn width(&self) -> usize { (self.x1 - self.x0) as usize }
}

/// A rectangle the GPU copies: `dst` in the frame from (`sx`, `sy`) of `source`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece { pub source: u8, pub dst: Rect, pub sx: i32, pub sy: i32 }

impl Piece {
    pub const EMPTY: Piece = Piece { source: 0, dst: Rect::new(0, 0, 0, 0), sx: 0, sy: 0 };
}

/// How many recent rectangles [`Deferred::pieces`] tries to extend.
const LOOK_BACK: usize = 32;

pub struct Deferred<const N: usize> { runs: [Run; N], len: usize }

impl<const N: usize> Deferred<N> {
    pub const fn new() -> Self { Self { runs: [Run::EMPTY; N], len: 0 } }
    pub fn clear(&mut self) { self.len = 0; }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn runs(&self) -> &[Run] { &self.runs[..self.len] }

    /// Records a run; false (nothing recorded) when full, empty, or above
    /// the last recorded row. The caller copies a refused run itself.
    pub fn push(&mut self, run: Run) -> bool {
        if run.x1 <= run.x0 || self.len == N { return false; }
        if self.len > 0 && run.y < self.runs[self.len - 1].y { return false; }
        self.runs[self.len] = run;
        self.len += 1;
        true
    }

    /// Hands back columns `a..b` of row `y`: `copy` gets each recorded part
    /// that overlaps (already cut to the overlap), and those parts are no
    /// longer deferred. Returns how many parts were handed back.
    pub fn take(&mut self, y: u16, a: u16, b: u16, mut copy: impl FnMut(&Run)) -> usize {
        if a >= b { return 0; }
        let mut taken = 0;
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            let r = self.runs[i];
            if r.y > y { continue; }
            if r.y < y { break; }
            let (lo, hi) = (r.x0.max(a), r.x1.min(b));
            if lo >= hi { continue; }
            copy(&Run { x0: lo, x1: hi, sx: r.sx + (lo - r.x0), ..r });
            taken += 1;
            let left = Run { x1: lo, ..r };
            let right = Run { x0: hi, sx: r.sx + (hi - r.x0), ..r };
            match (left.x1 > left.x0, right.x1 > right.x0) {
                (true, true) => {
                    self.runs[i] = left;
                    if self.len < N {
                        // Keep the row together: slide the later runs up one.
                        self.runs.copy_within(i + 1..self.len, i + 2);
                        self.runs[i + 1] = right;
                        self.len += 1;
                    } else {
                        // No room for the right part: hand it back too.
                        copy(&right);
                        taken += 1;
                    }
                }
                (true, false) => self.runs[i] = left,
                (false, true) => self.runs[i] = right,
                (false, false) => {
                    self.runs.copy_within(i + 1..self.len, i);
                    self.len -= 1;
                }
            }
        }
        taken
    }

    /// Joins the runs into rectangles: a run continues a rectangle when it
    /// has the same source and columns and sits right under it in both the
    /// frame and the source. None when they don't fit in `out`.
    pub fn pieces(&self, out: &mut [Piece]) -> Option<usize> {
        let mut n: usize = 0;
        for r in self.runs() {
            // Only recent rectangles can still grow: look back a little way
            // (missing one only costs an extra rectangle, never a wrong pixel).
            let mut joined = false;
            for p in out[n.saturating_sub(LOOK_BACK)..n].iter_mut().rev() {
                if p.source == r.source && p.dst.x == r.x0 as i32 && p.dst.w == r.width() as i32
                    && p.dst.y + p.dst.h == r.y as i32 && p.sx == r.sx as i32 && p.sy + p.dst.h == r.sy as i32 {
                    p.dst.h += 1;
                    joined = true;
                    break;
                }
            }
            if joined { continue; }
            if n == out.len() { return None; }
            out[n] = Piece { source: r.source, dst: Rect::new(r.x0 as i32, r.y as i32, r.width() as i32, 1),
                sx: r.sx as i32, sy: r.sy as i32 };
            n += 1;
        }
        Some(n)
    }
}

impl<const N: usize> Default for Deferred<N> { fn default() -> Self { Self::new() } }
