// SPDX-License-Identifier: GPL-3.0-only
//! RFB, the remote framebuffer protocol VNC speaks (RFC 6143, version 3.8, with 3.3 and
//! 3.7 servers understood). No I/O here: [`client::Client`] is a state machine fed the
//! bytes that arrive and drained of the bytes to send, so Lurk drives it over a SexOS
//! TCP flow and the host tests drive it over byte strings. [`server`] has the server's
//! message encoders and a parser for what clients send, for Lurk's server half.
//!
//! Pixels are always 32 bits, `0x00RRGGBB` little-endian ([`PixelFormat::RGB32`]): the
//! client asks for it right after ServerInit, which is also the layout of a SexOS
//! window's pixels.
#![no_std]

extern crate alloc;

pub mod client;
pub mod des;
pub mod keysym;
pub mod server;
pub mod sxrd;
pub mod target;
mod zrle;

use alloc::vec::Vec;

/// Encoding numbers (RFC 6143 section 7.7 and the IANA registry).
pub mod encoding {
    pub const RAW: i32 = 0;
    pub const COPY_RECT: i32 = 1;
    pub const RRE: i32 = 2;
    pub const HEXTILE: i32 = 5;
    pub const ZRLE: i32 = 16;
    pub const CURSOR: i32 = -239;
    pub const DESKTOP_SIZE: i32 = -223;
}

/// Security types.
pub mod security {
    pub const NONE: u8 = 1;
    pub const VNC_AUTH: u8 = 2;
}

/// The largest framebuffer accepted, so a hostile server can't ask for all memory.
pub const MAX_SIDE: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelFormat {
    pub bits_per_pixel: u8,
    pub depth: u8,
    pub big_endian: bool,
    pub true_colour: bool,
    pub red_max: u16,
    pub green_max: u16,
    pub blue_max: u16,
    pub red_shift: u8,
    pub green_shift: u8,
    pub blue_shift: u8,
}

impl PixelFormat {
    /// 32 bits, depth 24, little-endian, red in bits 16..24: `0x00RRGGBB`.
    pub const RGB32: PixelFormat = PixelFormat { bits_per_pixel: 32, depth: 24, big_endian: false, true_colour: true, red_max: 255, green_max: 255, blue_max: 255, red_shift: 16, green_shift: 8, blue_shift: 0 };

    pub fn to_bytes(&self) -> [u8; 16] {
        let [rh, rl] = self.red_max.to_be_bytes();
        let [gh, gl] = self.green_max.to_be_bytes();
        let [bh, bl] = self.blue_max.to_be_bytes();
        [self.bits_per_pixel, self.depth, self.big_endian as u8, self.true_colour as u8, rh, rl, gh, gl, bh, bl, self.red_shift, self.green_shift, self.blue_shift, 0, 0, 0]
    }
    pub fn from_bytes(b: &[u8; 16]) -> PixelFormat {
        PixelFormat {
            bits_per_pixel: b[0], depth: b[1], big_endian: b[2] != 0, true_colour: b[3] != 0,
            red_max: u16::from_be_bytes([b[4], b[5]]), green_max: u16::from_be_bytes([b[6], b[7]]), blue_max: u16::from_be_bytes([b[8], b[9]]),
            red_shift: b[10], green_shift: b[11], blue_shift: b[12],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The other side broke the protocol; the text says where.
    Protocol(&'static str),
    /// The server refused the connection and said why.
    Refused(Vec<u8>),
    /// The server wants a password and none was given.
    NeedPassword,
    /// The password was wrong (the server's reason, if it gave one).
    AuthFailed(Vec<u8>),
    /// No security type both sides know.
    NoSecurity,
    /// The server used an encoding the client did not ask for.
    Encoding(i32),
    /// The framebuffer would be larger than [`MAX_SIDE`] on a side.
    TooLarge,
}

/// A remote screen: `width` by `height` pixels, `0x00RRGGBB`, row-major.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Framebuffer {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u32>,
}

impl Framebuffer {
    pub fn new(width: usize, height: usize) -> Framebuffer {
        Framebuffer { width, height, pixels: alloc::vec![0; width * height] }
    }
    pub fn fill(&mut self, x: usize, y: usize, w: usize, h: usize, colour: u32) {
        if w == 0 || h == 0 {
            return;
        }
        if x == 0 && w == self.width {
            let start = y * self.width;
            self.pixels[start..start + h * self.width].fill(colour);
            return;
        }
        let mut off = y * self.width + x;
        for _ in 0..h {
            self.pixels[off..off + w].fill(colour);
            off += self.width;
        }
    }
    /// Copies the `w` by `h` block at `(sx, sy)` to `(x, y)`; the two may overlap.
    pub fn copy(&mut self, sx: usize, sy: usize, x: usize, y: usize, w: usize, h: usize) {
        if w == 0 || h == 0 || (sx == x && sy == y) {
            return;
        }
        if sx == 0 && x == 0 && w == self.width {
            let from = sy * self.width;
            let len = h * self.width;
            self.pixels.copy_within(from..from + len, y * self.width);
            return;
        }
        if sy < y {
            for r in (0..h).rev() {
                let from = (sy + r) * self.width + sx;
                self.pixels.copy_within(from..from + w, (y + r) * self.width + x);
            }
        } else {
            for r in 0..h {
                let from = (sy + r) * self.width + sx;
                self.pixels.copy_within(from..from + w, (y + r) * self.width + x);
            }
        }
    }
    #[inline]
    pub fn contains(&self, x: usize, y: usize, w: usize, h: usize) -> bool {
        x.checked_add(w).is_some_and(|xe| xe <= self.width)
            && y.checked_add(h).is_some_and(|ye| ye <= self.height)
    }
}

/// Bulk converts little-endian RGB32 wire pixels (`[B, G, R, X]`) to `0x00RRGGBB`.
#[inline]
pub(crate) fn decode_rgb32_row(src: &[u8], dst: &mut [u32]) {
    debug_assert_eq!(src.len(), dst.len() * 4);
    let mut s_chunks = src.chunks_exact(16);
    let mut d_chunks = dst.chunks_exact_mut(4);
    for (s, d) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
        d[0] = u32::from_le_bytes([s[0], s[1], s[2], s[3]]) & 0x00FF_FFFF;
        d[1] = u32::from_le_bytes([s[4], s[5], s[6], s[7]]) & 0x00FF_FFFF;
        d[2] = u32::from_le_bytes([s[8], s[9], s[10], s[11]]) & 0x00FF_FFFF;
        d[3] = u32::from_le_bytes([s[12], s[13], s[14], s[15]]) & 0x00FF_FFFF;
    }
    for (s, d) in s_chunks
        .remainder()
        .chunks_exact(4)
        .zip(d_chunks.into_remainder().iter_mut())
    {
        *d = u32::from_le_bytes([s[0], s[1], s[2], s[3]]) & 0x00FF_FFFF;
    }
}

/// Bulk converts `0x00RRGGBB` pixels to little-endian RGB32 wire bytes (`[B, G, R, 0]`).
#[inline]
pub(crate) fn encode_rgb32_row(src: &[u32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), src.len() * 4);
    let mut s_chunks = src.chunks_exact(4);
    let mut d_chunks = dst.chunks_exact_mut(16);
    for (s, d) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
        d[0..4].copy_from_slice(&(s[0] & 0x00FF_FFFF).to_le_bytes());
        d[4..8].copy_from_slice(&(s[1] & 0x00FF_FFFF).to_le_bytes());
        d[8..12].copy_from_slice(&(s[2] & 0x00FF_FFFF).to_le_bytes());
        d[12..16].copy_from_slice(&(s[3] & 0x00FF_FFFF).to_le_bytes());
    }
    for (&s, d) in s_chunks
        .remainder()
        .iter()
        .zip(d_chunks.into_remainder().chunks_exact_mut(4))
    {
        d.copy_from_slice(&(s & 0x00FF_FFFF).to_le_bytes());
    }
}

/// A rectangle of the screen, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect { pub x: u16, pub y: u16, pub w: u16, pub h: u16 }

impl Rect {
    /// The smallest rectangle holding both.
    pub fn union(self, o: Rect) -> Rect {
        let (x0, y0) = (self.x.min(o.x), self.y.min(o.y));
        let (x1, y1) = ((self.x + self.w).max(o.x + o.w), (self.y + self.h).max(o.y + o.h));
        Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 }
    }
}

/// A forward-only reader over bytes that may not all have arrived: `None` means wait.
pub(crate) struct Reader<'a> { pub buf: &'a [u8], pub at: usize }
impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self { Reader { buf, at: 0 } }
    pub fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.buf.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    pub fn u8(&mut self) -> Option<u8> { self.bytes(1).map(|b| b[0]) }
    pub fn u16(&mut self) -> Option<u16> { self.bytes(2).map(|b| u16::from_be_bytes([b[0], b[1]])) }
    pub fn u32(&mut self) -> Option<u32> { self.bytes(4).map(|b| u32::from_be_bytes(b.try_into().unwrap())) }
    /// A pixel in [`PixelFormat::RGB32`].
    pub fn pixel(&mut self) -> Option<u32> { self.bytes(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) & 0x00FF_FFFF) }
}

#[cfg(test)]
mod tests;
