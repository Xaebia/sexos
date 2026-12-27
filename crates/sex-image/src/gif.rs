// SPDX-License-Identifier: GPL-3.0-only
//! GIF (87a and 89a): frames, transparency, interlacing, disposal and loop count.
//! Frames are found once when the file is opened and drawn one at a time onto a
//! canvas, so a long animation costs one canvas, not one picture per frame.

use alloc::vec::Vec;

use crate::{reserve_pixels, Error, Limits};

/// One frame's place in the file.
#[derive(Clone, Copy, Debug)]
struct FrameAt {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
    interlaced: bool,
    /// Offset and entries of its colour table (the file's own when it has none).
    palette: (usize, usize),
    transparent: Option<u8>,
    disposal: u8,
    delay_ms: u32,
    /// Offset of the LZW minimum code size byte.
    data: usize,
}

pub(crate) struct Gif {
    pub width: usize,
    pub height: usize,
    frames: Vec<FrameAt>,
    pub loops: Option<u32>,
    next: usize,
    /// What disposal 3 puts back.
    saved: Vec<u32>,
    /// The disposal the last drawn frame asked for.
    pending: Option<FrameAt>,
}

fn u16_at(b: &[u8], at: usize) -> Result<usize, Error> {
    Ok(u16::from_le_bytes([*b.get(at).ok_or(Error::Gif)?, *b.get(at + 1).ok_or(Error::Gif)?]) as usize)
}

/// Offset just after a run of sub-blocks starting at `at`.
fn skip_blocks(b: &[u8], mut at: usize) -> Result<usize, Error> {
    loop {
        let n = *b.get(at).ok_or(Error::Gif)? as usize;
        at += 1 + n;
        if n == 0 {
            return Ok(at);
        }
    }
}

pub(crate) fn dimensions(b: &[u8]) -> Result<(usize, usize), Error> {
    if b.len() < 13 || !(b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a")) {
        return Err(Error::Gif);
    }
    Ok((u16_at(b, 6)?, u16_at(b, 8)?))
}

impl Gif {
    pub(crate) fn open(b: &[u8], limits: &Limits) -> Result<Self, Error> {
        let (width, height) = dimensions(b)?;
        limits.admit(width, height)?;
        let flags = b[10];
        let mut at = 13;
        let global = if flags & 0x80 != 0 {
            let n = 2usize << (flags & 7);
            let p = (at, n);
            at += 3 * n;
            Some(p)
        } else {
            None
        };
        let (mut transparent, mut disposal, mut delay_ms) = (None, 0, 0);
        let mut frames = Vec::new();
        let mut loops = None;
        loop {
            match *b.get(at).ok_or(Error::Gif)? {
                0x3B => break,
                0x21 => {
                    let label = *b.get(at + 1).ok_or(Error::Gif)?;
                    let block = at + 2;
                    if label == 0xF9 && b.get(block) == Some(&4) {
                        let f = *b.get(block + 1).ok_or(Error::Gif)?;
                        disposal = (f >> 2) & 7;
                        let cs = u16_at(b, block + 2)? as u32;
                        // As browsers do: a delay of 0 or 10 ms plays at 100 ms.
                        delay_ms = if cs <= 1 { 100 } else { cs * 10 };
                        transparent = if f & 1 != 0 { Some(*b.get(block + 4).ok_or(Error::Gif)?) } else { None };
                    } else if label == 0xFF && b.get(block) == Some(&11) && b.get(block + 1..block + 12) == Some(b"NETSCAPE2.0") {
                        let sub = block + 12;
                        if b.get(sub) == Some(&3) && b.get(sub + 1) == Some(&1) {
                            loops = Some(u16_at(b, sub + 2)? as u32);
                        }
                    }
                    at = skip_blocks(b, block)?;
                }
                0x2C => {
                    let (left, top) = (u16_at(b, at + 1)?, u16_at(b, at + 3)?);
                    let (w, h) = (u16_at(b, at + 5)?, u16_at(b, at + 7)?);
                    let f = *b.get(at + 9).ok_or(Error::Gif)?;
                    at += 10;
                    let palette = if f & 0x80 != 0 {
                        let n = 2usize << (f & 7);
                        let p = (at, n);
                        at += 3 * n;
                        p
                    } else {
                        global.unwrap_or((0, 0))
                    };
                    let data = at;
                    at = skip_blocks(b, at + 1)?;
                    if frames.try_reserve(1).is_err() {
                        return Err(Error::OutOfMemory);
                    }
                    frames.push(FrameAt { left, top, width: w, height: h, interlaced: f & 0x40 != 0, palette, transparent, disposal, delay_ms, data });
                    (transparent, disposal, delay_ms) = (None, 0, 0);
                }
                _ => return Err(Error::Gif),
            }
        }
        if frames.is_empty() {
            return Err(Error::Gif);
        }
        if b.len() < frames.iter().map(|f| f.palette.0 + 3 * f.palette.1).max().unwrap_or(0) {
            return Err(Error::Gif);
        }
        Ok(Gif { width, height, frames, loops, next: 0, saved: Vec::new(), pending: None })
    }

    pub(crate) fn frames(&self) -> usize { self.frames.len() }

    /// Draws the next frame onto `canvas` (width * height, starting cleared) and
    /// returns how long it shows. After the last frame comes the first again.
    pub(crate) fn next(&mut self, bytes: &[u8], canvas: &mut [u32]) -> Result<u32, Error> {
        if self.next == 0 {
            canvas.fill(0);
            self.pending = None;
        }
        if let Some(prev) = self.pending.take() {
            match prev.disposal {
                2 => self.rect(prev, |row| row.fill(0), canvas),
                3 if self.saved.len() == canvas.len() => canvas.copy_from_slice(&self.saved),
                _ => {}
            }
        }
        let f = self.frames[self.next];
        if f.disposal == 3 {
            if self.saved.len() != canvas.len() {
                self.saved = reserve_pixels(canvas.len())?;
            }
            self.saved.copy_from_slice(canvas);
        }
        self.draw(bytes, f, canvas)?;
        self.pending = Some(f);
        self.next = (self.next + 1) % self.frames.len();
        Ok(f.delay_ms)
    }

    /// Runs `op` on each canvas row the frame covers, clipped to the canvas.
    fn rect(&self, f: FrameAt, op: impl Fn(&mut [u32]), canvas: &mut [u32]) {
        let x1 = (f.left + f.width).min(self.width);
        let y1 = (f.top + f.height).min(self.height);
        if f.left >= x1 {
            return;
        }
        for y in f.top..y1 {
            op(&mut canvas[y * self.width + f.left..y * self.width + x1]);
        }
    }

    fn draw(&self, b: &[u8], f: FrameAt, canvas: &mut [u32]) -> Result<(), Error> {
        let mut colours = [0u32; 256];
        for (i, c) in colours.iter_mut().enumerate().take(f.palette.1) {
            let p = f.palette.0 + 3 * i;
            *c = 0xFF00_0000 | (b[p] as u32) << 16 | (b[p + 1] as u32) << 8 | b[p + 2] as u32;
        }
        if let Some(t) = f.transparent {
            colours[t as usize] = 0;
        }
        let mut blitter = FrameBlitter::new(canvas, self.width, self.height, f, &colours);
        lzw(b, f.data, f.width * f.height, &mut blitter)
    }
}

/// Fast row-oriented pixel blitter for GIF frames (non-interlaced & interlaced,
/// with hoisted transparency and canvas-bounds clipping).
struct FrameBlitter<'a> {
    canvas: &'a mut [u32],
    cw: usize,
    ch: usize,
    left: usize,
    top: usize,
    fw: usize,
    fh: usize,
    visible_w: usize,
    interlaced: bool,
    transparent: Option<u8>,
    colours: &'a [u32; 256],
    x: usize,
    y: usize,
    row_base: usize,
    row_visible: bool,
    pass: usize,
    remaining: usize,
}

impl<'a> FrameBlitter<'a> {
    fn new(
        canvas: &'a mut [u32],
        cw: usize,
        ch: usize,
        f: FrameAt,
        colours: &'a [u32; 256],
    ) -> Self {
        let visible_w = (f.left + f.width).min(cw).saturating_sub(f.left);
        let row_visible = f.top < ch && visible_w > 0;
        let row_base = if row_visible { f.top * cw + f.left } else { 0 };
        Self {
            canvas,
            cw,
            ch,
            left: f.left,
            top: f.top,
            fw: f.width,
            fh: f.height,
            visible_w,
            interlaced: f.interlaced,
            transparent: f.transparent,
            colours,
            x: 0,
            y: 0,
            row_base,
            row_visible,
            pass: 0,
            remaining: f.width * f.height,
        }
    }

    #[inline(always)]
    fn advance_row(&mut self) {
        self.x = 0;
        if self.interlaced {
            const START: [usize; 4] = [0, 4, 2, 1];
            const STEP: [usize; 4] = [8, 8, 4, 2];
            self.y += STEP[self.pass];
            while self.y >= self.fh && self.pass < 3 {
                self.pass += 1;
                self.y = START[self.pass];
            }
        } else {
            self.y += 1;
        }
        let cy = self.top + self.y;
        self.row_visible = cy < self.ch && self.visible_w > 0;
        if self.row_visible {
            self.row_base = cy * self.cw + self.left;
        }
    }

    #[inline(always)]
    fn put_one(&mut self, idx: u8) {
        if self.remaining == 0 {
            return;
        }
        if self.row_visible && self.x < self.visible_w && self.transparent != Some(idx) {
            self.canvas[self.row_base + self.x] = self.colours[idx as usize];
        }
        self.remaining -= 1;
        self.x += 1;
        if self.x == self.fw {
            self.advance_row();
        }
    }

    #[inline(always)]
    fn put_run(&mut self, mut run: &[u8]) {
        if run.len() > self.remaining {
            run = &run[..self.remaining];
        }
        if run.is_empty() {
            return;
        }
        self.remaining -= run.len();
        while !run.is_empty() {
            let room = self.fw - self.x;
            let take = run.len().min(room);
            let seg = &run[..take];
            if self.row_visible && self.x < self.visible_w {
                let draw_n = take.min(self.visible_w - self.x);
                let row_off = self.row_base + self.x;
                let dst = &mut self.canvas[row_off..row_off + draw_n];
                let src = &seg[..draw_n];
                match self.transparent {
                    None => {
                        for (d, &idx) in dst.iter_mut().zip(src) {
                            *d = self.colours[idx as usize];
                        }
                    }
                    Some(t) => {
                        for (d, &idx) in dst.iter_mut().zip(src) {
                            if idx != t {
                                *d = self.colours[idx as usize];
                            }
                        }
                    }
                }
            }
            run = &run[take..];
            self.x += take;
            if self.x == self.fw {
                self.advance_row();
            }
        }
    }
}

/// Decodes the LZW image data at `at` (code size byte, then sub-blocks),
/// writing decoded palette-index runs into `blitter`, at most `limit` pixels.
/// A file that ends early leaves the rest of the frame as it was, as browsers do.
fn lzw(b: &[u8], at: usize, limit: usize, blitter: &mut FrameBlitter<'_>) -> Result<(), Error> {
    let min = *b.get(at).ok_or(Error::Gif)? as u32;
    if !(1..=11).contains(&min) {
        return Err(Error::Gif);
    }
    const MAX: usize = 4096;
    let mut prefix = [0u16; MAX];
    let mut suffix = [0u8; MAX];
    let mut first = [0u8; MAX];
    let mut stack = [0u8; MAX];
    let clear = 1u32 << min;
    let end = clear + 1;
    for i in 0..clear as usize {
        suffix[i] = i as u8;
        first[i] = i as u8;
    }
    let mut size = min + 1;
    let mut mask = (1u64 << size) - 1;
    let mut next = end + 1;
    let mut old: Option<u32> = None;
    let (mut acc, mut bits) = (0u64, 0u32);
    let mut out = 0usize;
    let mut pos = at + 1;
    let mut left = 0usize;
    loop {
        if bits < size {
            if left >= 8 && pos + 8 <= b.len() {
                // Fast multi-byte refill: pull 6 or 7 whole bytes in one LE u64 load,
                // keeping all upper bits above `bits` strictly zero.
                let k = ((63 - bits) >> 3) as usize;
                let byte_mask = (1u64 << (k * 8)) - 1;
                let chunk = u64::from_le_bytes([
                    b[pos],
                    b[pos + 1],
                    b[pos + 2],
                    b[pos + 3],
                    b[pos + 4],
                    b[pos + 5],
                    b[pos + 6],
                    b[pos + 7],
                ]) & byte_mask;
                acc |= chunk << bits;
                pos += k;
                left -= k;
                bits += (k as u32) * 8;
            } else {
                while bits < size {
                    if left == 0 {
                        left = match b.get(pos) {
                            Some(&n) => n as usize,
                            None => return Ok(()),
                        };
                        pos += 1;
                        if left == 0 {
                            return Ok(());
                        }
                    }
                    acc |= (*b.get(pos).ok_or(Error::Gif)? as u64) << bits;
                    pos += 1;
                    left -= 1;
                    bits += 8;
                }
            }
        }
        let code = (acc & mask) as u32;
        acc >>= size;
        bits -= size;
        if code == clear {
            size = min + 1;
            mask = (1u64 << size) - 1;
            next = end + 1;
            old = None;
            continue;
        }
        if code == end {
            return Ok(());
        }
        let Some(prev) = old else {
            if code >= clear {
                return Err(Error::Gif);
            }
            blitter.put_one(code as u8);
            out += 1;
            old = Some(code);
            continue;
        };
        let head = if code < clear {
            // Single-pixel literal fast-path: skip stack unwind & slice dispatch.
            blitter.put_one(code as u8);
            out += 1;
            code as u8
        } else {
            let (mut c, mut sp) = (code, MAX);
            if code >= next {
                if code > next {
                    return Err(Error::Gif);
                }
                // The KwKwK case: the new code is prev + first(prev).
                sp -= 1;
                stack[sp] = first[(prev as usize) & 0xFFF];
                c = prev;
            }
            while c > end {
                let ci = (c as usize) & 0xFFF;
                sp -= 1;
                stack[sp] = suffix[ci];
                c = prefix[ci] as u32;
            }
            sp -= 1;
            stack[sp] = c as u8;
            let run = &stack[sp..MAX];
            blitter.put_run(run);
            out += run.len();
            c as u8
        };
        if (next as usize) < MAX {
            let ni = (next as usize) & 0xFFF;
            prefix[ni] = prev as u16;
            suffix[ni] = head;
            first[ni] = first[(prev as usize) & 0xFFF];
            next += 1;
            if next == 1 << size && size < 12 {
                size += 1;
                mask = (1u64 << size) - 1;
            }
        }
        old = Some(code);
        if out >= limit {
            return Ok(());
        }
    }
}
