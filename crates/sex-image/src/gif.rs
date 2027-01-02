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

/// Decodes the first frame of a GIF into a freshly allocated buffer with zero
/// `Vec<FrameAt>` heap allocation and zero double-zeroing, preserving all
/// validation and frame-bomb DoS guards of [`Gif::open`].
pub(crate) fn decode_first(b: &[u8], limits: &Limits) -> Result<(usize, usize, Vec<u32>), Error> {
    let (width, height) = dimensions(b)?;
    let count = limits.admit(width, height)?;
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
    let mut first: Option<FrameAt> = None;
    let mut max_pal_end = 0usize;
    loop {
        match *b.get(at).ok_or(Error::Gif)? {
            0x3B => break,
            0x21 => {
                let label = *b.get(at + 1).ok_or(Error::Gif)?;
                let block = at + 2;
                if first.is_none() && label == 0xF9 && b.get(block) == Some(&4) {
                    let f = *b.get(block + 1).ok_or(Error::Gif)?;
                    disposal = (f >> 2) & 7;
                    let cs = u16_at(b, block + 2)? as u32;
                    delay_ms = if cs <= 1 { 100 } else { cs * 10 };
                    transparent = if f & 1 != 0 { Some(*b.get(block + 4).ok_or(Error::Gif)?) } else { None };
                }
                at = skip_blocks(b, block)?;
            }
            0x2C => {
                let (left, top) = (u16_at(b, at + 1)?, u16_at(b, at + 3)?);
                let (w, h) = (u16_at(b, at + 5)?, u16_at(b, at + 7)?);
                if w > limits.max_width
                    || h > limits.max_height
                    || w.checked_mul(h).map_or(true, |p| p > limits.max_pixels)
                {
                    return Err(Error::TooLarge);
                }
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
                max_pal_end = max_pal_end.max(palette.0 + 3 * palette.1);
                let data = at;
                at = skip_blocks(b, at + 1)?;
                if first.is_none() {
                    first = Some(FrameAt {
                        left,
                        top,
                        width: w,
                        height: h,
                        interlaced: f & 0x40 != 0,
                        palette,
                        transparent,
                        disposal,
                        delay_ms,
                        data,
                    });
                }
                (transparent, disposal, delay_ms) = (None, 0, 0);
            }
            _ => return Err(Error::Gif),
        }
    }
    let frame = first.ok_or(Error::Gif)?;
    if b.len() < max_pal_end {
        return Err(Error::Gif);
    }
    let mut canvas = reserve_pixels(count)?;
    draw_frame(b, width, height, frame, &mut canvas)?;
    Ok((width, height, canvas))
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
                    // Reject frame-level LZW decompression bombs (e.g. 1x1 logical screen
                    // hiding a 65535x65535 frame descriptor). 0x0 frames remain admitted.
                    if w > limits.max_width
                        || h > limits.max_height
                        || w.checked_mul(h).map_or(true, |p| p > limits.max_pixels)
                    {
                        return Err(Error::TooLarge);
                    }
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
        draw_frame(b, self.width, self.height, f, canvas)
    }
}

fn draw_frame(
    b: &[u8],
    cw: usize,
    ch: usize,
    f: FrameAt,
    canvas: &mut [u32],
) -> Result<(), Error> {
    let mut colours = [0u32; 256];
    let pal_bytes = &b[f.palette.0..f.palette.0 + 3 * f.palette.1];
    for (c, rgb) in colours.iter_mut().zip(pal_bytes.chunks_exact(3)) {
        *c = 0xFF00_0000 | ((rgb[0] as u32) << 16) | ((rgb[1] as u32) << 8) | (rgb[2] as u32);
    }
    if let Some(t) = f.transparent {
        colours[t as usize] = 0;
    }
    let limit = f.width * f.height;
    if limit == 0 {
        return Ok(());
    }
    if !f.interlaced && f.left == 0 && f.width == cw && f.top < ch {
        let vis_h = (f.top + f.height).min(ch) - f.top;
        let start = f.top * cw;
        let dst = &mut canvas[start..start + vis_h * cw];
        if f.transparent.is_none() && dst.len() == limit {
            return lzw_direct_opaque(b, f.data, dst, &colours);
        }
        return lzw_direct(b, f.data, limit, dst, &colours, f.transparent);
    }
    let mut blitter = FrameBlitter::new(canvas, cw, ch, f, &colours);
    lzw_blitter(b, f.data, limit, &mut blitter)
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

/// Packed LZW entry format (`u32`):
/// - bits `0..8`:   `suffix` byte
/// - bits `8..20`:  `prefix` code (`0..4095`)
/// - bits `20..32`: `len - 1` (`0..4095`, string length minus one)
#[inline(always)]
const fn pack_lzw(prefix: u32, suffix: u8, len_minus_1: u32) -> u32 {
    (len_minus_1 << 20) | ((prefix & 0xFFF) << 8) | (suffix as u32)
}

/// Refills the 64-bit LSB-first LZW bit accumulator from GIF sub-blocks.
/// Returns `Ok(true)` if at least `size` bits are available, `Ok(false)` on clean
/// sub-block terminator or EOF (leaving remaining pixels untouched, as browsers do).
#[inline(always)]
fn refill_bits(
    b: &[u8],
    pos: &mut usize,
    block_end: &mut usize,
    acc: &mut u64,
    bits: &mut u32,
    size: u32,
) -> Result<bool, Error> {
    if *pos + 8 <= *block_end {
        let p = *pos;
        let k = ((63 - *bits) >> 3) as usize;
        let byte_mask = (1u64 << (k * 8)) - 1;
        let chunk = u64::from_le_bytes([
            b[p],
            b[p + 1],
            b[p + 2],
            b[p + 3],
            b[p + 4],
            b[p + 5],
            b[p + 6],
            b[p + 7],
        ]) & byte_mask;
        *acc |= chunk << *bits;
        *pos = p + k;
        *bits += (k as u32) * 8;
        return Ok(true);
    }
    while *bits < size {
        if *pos >= *block_end {
            let n = match b.get(*pos) {
                Some(&n) => n as usize,
                None => return Ok(false),
            };
            *pos += 1;
            if n == 0 {
                return Ok(false);
            }
            *block_end = (*pos + n).min(b.len());
            if *pos >= *block_end {
                return Err(Error::Gif);
            }
        }
        *acc |= (*b.get(*pos).ok_or(Error::Gif)? as u64) << *bits;
        *pos += 1;
        *bits += 8;
    }
    Ok(true)
}

/// Ultra-fast direct-to-canvas opaque LZW decoder (`!interlaced`, full-width,
/// no transparency, `dst.len() == limit`): keeps bit-buffer state in registers,
/// eliminates transparency & clipping branches, and writes directly to `dst`.
fn lzw_direct_opaque(
    b: &[u8],
    at: usize,
    dst: &mut [u32],
    colours: &[u32; 256],
) -> Result<(), Error> {
    let min = *b.get(at).ok_or(Error::Gif)? as u32;
    if !(1..=11).contains(&min) {
        return Err(Error::Gif);
    }
    const MAX: usize = 4096;
    let mut table = [0u32; MAX];
    let mut first = [0u8; MAX];
    let clear = 1u32 << min;
    let end = clear + 1;
    for i in 0..clear as usize {
        table[i] = (i & 0xFF) as u32;
        first[i] = i as u8;
    }
    let (mut acc, mut bits) = (0u64, 0u32);
    let mut out = 0usize;
    let limit = dst.len();
    let mut pos = at + 1;
    let mut block_end = pos;

    // Outer loop runs once per CLEAR code (eliminates `prev == u32::MAX` check
    // from the inner hot loop).
    'reset: loop {
        let mut size = min + 1;
        let mut mask = (1u64 << size) - 1;
        let mut bump = if size < 12 { 1u32 << size } else { u32::MAX };
        let mut next = end + 1;

        // Read first non-clear code after reset.
        let mut prev;
        let mut prev_first: u8;
        let mut prev_len_m1: u32;
        loop {
            if bits < size {
                if pos + 8 <= block_end {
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
                    bits += (k as u32) * 8;
                } else if !refill_bits(b, &mut pos, &mut block_end, &mut acc, &mut bits, size)? {
                    return Ok(());
                }
            }
            let code = (acc & mask) as u32;
            acc >>= size;
            bits -= size;
            if code == clear {
                continue;
            }
            if code == end {
                return Ok(());
            }
            if code >= clear {
                return Err(Error::Gif);
            }
            let idx = (code & 0xFF) as usize;
            dst[out] = colours[idx];
            out += 1;
            if out >= limit {
                return Ok(());
            }
            prev = code;
            prev_first = idx as u8;
            prev_len_m1 = 0;
            break;
        }

        // Inner hot loop: `prev`, `prev_first`, `prev_len_m1` are always valid in registers.
        loop {
            if bits < size {
                if pos + 8 <= block_end {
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
                    bits += (k as u32) * 8;
                } else if !refill_bits(b, &mut pos, &mut block_end, &mut acc, &mut bits, size)? {
                    return Ok(());
                }
            }
            let code = (acc & mask) as u32;
            acc >>= size;
            bits -= size;

            let (head, cur_first, cur_len_m1) = if code < clear {
                let idx = (code & 0xFF) as usize;
                dst[out] = colours[idx];
                out += 1;
                (idx as u8, idx as u8, 0u32)
            } else if code < next {
                if code <= end {
                    if code == clear {
                        continue 'reset;
                    }
                    return Ok(());
                }
                let e = table[(code as usize) & 0xFFF];
                let len_m1 = e >> 20;
                let run_len = (len_m1 as usize) + 1;
                let head_byte = first[(code as usize) & 0xFFF];
                let end_out = out + run_len;
                if end_out <= limit {
                    if run_len == 2 {
                        dst[out] = colours[head_byte as usize];
                        dst[out + 1] = colours[(e & 0xFF) as usize];
                    } else if run_len == 3 {
                        let e1 = table[((e >> 8) & 0xFFF) as usize];
                        dst[out] = colours[head_byte as usize];
                        dst[out + 1] = colours[(e1 & 0xFF) as usize];
                        dst[out + 2] = colours[(e & 0xFF) as usize];
                    } else {
                        let seg = &mut dst[out..end_out];
                        let mut k = run_len;
                        let mut cur = e;
                        while k > 1 {
                            k -= 1;
                            seg[k] = colours[(cur & 0xFF) as usize];
                            cur = table[((cur >> 8) & 0xFFF) as usize];
                        }
                        seg[0] = colours[head_byte as usize];
                    }
                } else {
                    let mut k = run_len;
                    let mut cur = e;
                    while k > 1 {
                        k -= 1;
                        if out + k < limit {
                            dst[out + k] = colours[(cur & 0xFF) as usize];
                        }
                        cur = table[((cur >> 8) & 0xFFF) as usize];
                    }
                    dst[out] = colours[head_byte as usize];
                }
                out = end_out;
                (head_byte, head_byte, len_m1)
            } else if code == next {
                let len_m1 = prev_len_m1 + 1;
                let run_len = (len_m1 as usize) + 1;
                let f0 = prev_first;
                let pe = table[(prev as usize) & 0xFFF];
                let end_out = out + run_len;
                if end_out <= limit {
                    let seg = &mut dst[out..end_out];
                    let mut k = run_len - 1;
                    seg[k] = colours[f0 as usize];
                    let mut cur = pe;
                    while k > 1 {
                        k -= 1;
                        seg[k] = colours[(cur & 0xFF) as usize];
                        cur = table[((cur >> 8) & 0xFFF) as usize];
                    }
                    seg[0] = colours[f0 as usize];
                } else {
                    let mut k = run_len - 1;
                    if out + k < limit {
                        dst[out + k] = colours[f0 as usize];
                    }
                    let mut cur = pe;
                    while k > 1 {
                        k -= 1;
                        if out + k < limit {
                            dst[out + k] = colours[(cur & 0xFF) as usize];
                        }
                        cur = table[((cur >> 8) & 0xFFF) as usize];
                    }
                    dst[out] = colours[f0 as usize];
                }
                out = end_out;
                (f0, f0, len_m1)
            } else {
                return Err(Error::Gif);
            };

            if (next as usize) < MAX {
                let ni = (next as usize) & 0xFFF;
                table[ni] = pack_lzw(prev, head, prev_len_m1 + 1);
                first[ni] = prev_first;
                next += 1;
                if next == bump {
                    size += 1;
                    mask = (1u64 << size) - 1;
                    bump = if size < 12 { 1u32 << size } else { u32::MAX };
                }
            }
            prev = code;
            prev_first = cur_first;
            prev_len_m1 = cur_len_m1;
            if out >= limit {
                return Ok(());
            }
        }
    }
}

/// Direct-to-canvas LZW decoder for full-width non-interlaced frames.
/// Writes decoded `0xAARRGGBB` pixels directly into `dst` backwards from each
/// code's known string length, eliminating intermediate stack copies.
fn lzw_direct(
    b: &[u8],
    at: usize,
    limit: usize,
    dst: &mut [u32],
    colours: &[u32; 256],
    transparent: Option<u8>,
) -> Result<(), Error> {
    let min = *b.get(at).ok_or(Error::Gif)? as u32;
    if !(1..=11).contains(&min) {
        return Err(Error::Gif);
    }
    const MAX: usize = 4096;
    let mut table = [0u32; MAX];
    let mut first = [0u8; MAX];
    let clear = 1u32 << min;
    let end = clear + 1;
    for i in 0..clear as usize {
        table[i] = (i & 0xFF) as u32;
        first[i] = i as u8;
    }
    let mut size = min + 1;
    let mut mask = (1u64 << size) - 1;
    let mut next = end + 1;
    let mut old: Option<u32> = None;
    let (mut acc, mut bits) = (0u64, 0u32);
    let mut out = 0usize;
    let mut pos = at + 1;
    let mut block_end = pos;
    let vis_limit = dst.len().min(limit);

    loop {
        if bits < size && !refill_bits(b, &mut pos, &mut block_end, &mut acc, &mut bits, size)? {
            return Ok(());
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
            let idx = code as u8;
            if out < vis_limit && transparent != Some(idx) {
                dst[out] = colours[idx as usize];
            }
            out += 1;
            old = Some(code);
            if out >= limit {
                return Ok(());
            }
            continue;
        };

        let head = if code < clear {
            let idx = code as u8;
            if out < vis_limit && transparent != Some(idx) {
                dst[out] = colours[idx as usize];
            }
            out += 1;
            idx
        } else {
            let (entry, kwkwk, run_len) = if code < next {
                let e = table[code as usize];
                (e, false, ((e >> 20) as usize) + 1)
            } else if code == next {
                let pe = table[prev as usize];
                (pe, true, ((pe >> 20) as usize) + 2)
            } else {
                return Err(Error::Gif);
            };

            let f0 = first[prev as usize];
            let head_byte = if kwkwk { f0 } else { first[code as usize] };

            if out + run_len <= vis_limit {
                match transparent {
                    None => {
                        if !kwkwk && run_len == 2 {
                            let p = ((entry >> 8) & 0xFF) as usize;
                            dst[out] = colours[p];
                            dst[out + 1] = colours[(entry & 0xFF) as usize];
                        } else {
                            let seg = &mut dst[out..out + run_len];
                            let mut k = run_len;
                            if kwkwk {
                                k -= 1;
                                seg[k] = colours[f0 as usize];
                            }
                            let mut cur = entry;
                            while k > 1 {
                                k -= 1;
                                seg[k] = colours[(cur & 0xFF) as usize];
                                cur = table[((cur >> 8) & 0xFFF) as usize];
                            }
                            seg[0] = colours[(cur & 0xFF) as usize];
                        }
                    }
                    Some(t) => {
                        let seg = &mut dst[out..out + run_len];
                        let mut k = run_len;
                        if kwkwk {
                            k -= 1;
                            if f0 != t {
                                seg[k] = colours[f0 as usize];
                            }
                        }
                        let mut cur = entry;
                        while k > 1 {
                            k -= 1;
                            let s = (cur & 0xFF) as u8;
                            if s != t {
                                seg[k] = colours[s as usize];
                            }
                            cur = table[((cur >> 8) & 0xFFF) as usize];
                        }
                        let s0 = (cur & 0xFF) as u8;
                        if s0 != t {
                            seg[0] = colours[s0 as usize];
                        }
                    }
                }
            } else if out < vis_limit {
                // Clipped final run: only write indices `< vis_limit`.
                let mut k = run_len;
                if kwkwk {
                    k -= 1;
                    let idx = out + k;
                    if idx < vis_limit && transparent != Some(f0) {
                        dst[idx] = colours[f0 as usize];
                    }
                }
                let mut cur = entry;
                while k > 1 {
                    k -= 1;
                    let idx = out + k;
                    let s = (cur & 0xFF) as u8;
                    if idx < vis_limit && transparent != Some(s) {
                        dst[idx] = colours[s as usize];
                    }
                    cur = table[((cur >> 8) & 0xFFF) as usize];
                }
                let s0 = (cur & 0xFF) as u8;
                if transparent != Some(s0) {
                    dst[out] = colours[s0 as usize];
                }
            }
            out += run_len;
            head_byte
        };

        if (next as usize) < MAX {
            let ni = (next as usize) & 0xFFF;
            let prev_len_m1 = table[(prev as usize) & 0xFFF] >> 20;
            table[ni] = pack_lzw(prev, head, prev_len_m1 + 1);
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

/// Decodes LZW image data through `FrameBlitter` for interlaced or sub-rect frames.
fn lzw_blitter(b: &[u8], at: usize, limit: usize, blitter: &mut FrameBlitter<'_>) -> Result<(), Error> {
    let min = *b.get(at).ok_or(Error::Gif)? as u32;
    if !(1..=11).contains(&min) {
        return Err(Error::Gif);
    }
    const MAX: usize = 4096;
    let mut table = [0u32; MAX];
    let mut first = [0u8; MAX];
    let mut stack = [0u8; MAX];
    let clear = 1u32 << min;
    let end = clear + 1;
    for i in 0..clear as usize {
        table[i] = (i & 0xFF) as u32;
        first[i] = i as u8;
    }
    let mut size = min + 1;
    let mut mask = (1u64 << size) - 1;
    let mut next = end + 1;
    let mut old: Option<u32> = None;
    let (mut acc, mut bits) = (0u64, 0u32);
    let mut out = 0usize;
    let mut pos = at + 1;
    let mut block_end = pos;
    loop {
        if bits < size && !refill_bits(b, &mut pos, &mut block_end, &mut acc, &mut bits, size)? {
            return Ok(());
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
            if out >= limit {
                return Ok(());
            }
            continue;
        };
        let head = if code < clear {
            blitter.put_one(code as u8);
            out += 1;
            code as u8
        } else {
            let (mut c, mut sp) = (code, MAX);
            if code >= next {
                if code > next {
                    return Err(Error::Gif);
                }
                sp -= 1;
                stack[sp] = first[(prev as usize) & 0xFFF];
                c = prev;
            }
            while c > end {
                let e = table[(c as usize) & 0xFFF];
                sp -= 1;
                stack[sp] = (e & 0xFF) as u8;
                c = (e >> 8) & 0xFFF;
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
            let prev_len_m1 = table[(prev as usize) & 0xFFF] >> 20;
            table[ni] = pack_lzw(prev, head, prev_len_m1 + 1);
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
