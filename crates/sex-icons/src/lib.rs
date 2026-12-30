// SPDX-License-Identifier: GPL-3.0-only
//! The SexOS icon set, drawn at run time from its one source, `assets/icons/icons.txt`.
//!
//! Three kinds share one line style (2-unit strokes, round caps and joins, a
//! 24-unit grid): `line` icons in one ink for interface chrome (Weft, SilkBar),
//! `app` icons with a pale glyph on a tile in the app's own colour (launcher), and
//! `file` icons with the glyph on a sheet or as a folder (Files). Line and file
//! colours are the lips brand's, each app tile its app's own (docs/BRAND.md);
//! `scripts/brand/icons.py` writes the same icons as SVG and PNG with the same
//! colours, so every form matches.
//!
//! No heap, no floating-point hardware assumptions beyond `f32` arithmetic: paths
//! are flattened and stroked into polygons and scan-converted by `sex_font::raster`.
//! The caller lends the buffers.
#![no_std]

use sex_font::raster::{scratch_len, Raster, FX};

pub mod maya;

/// Every icon, as text: `KIND NAME PATH` per line.
pub static SOURCE: &str = include_str!("../../../assets/icons/icons.txt");

/// App `name`'s own colour (`0xRRGGBB`) from its `tint NAME RRGGBB` line in
/// icons.txt. The same data `sex_theme::app_accent` reads; parsed here so this
/// crate stays below sex-theme (sex-theme's `chrome` feature draws with us).
pub fn app_tint(name: &str) -> Option<u32> {
    SOURCE.lines().find_map(|l| {
        let mut w = l.split_whitespace();
        if w.next()? != "tint" || w.next()? != name { return None; }
        u32::from_str_radix(w.next()?, 16).ok().filter(|c| *c <= 0xFF_FFFF)
    })
}

/// Exact sRGB `[0..=255]` -> linear light LUT (bit-identical to `libm::powf`).
const SRGB_TO_LIN: [f32; 256] = [
    f32::from_bits(0x00000000), f32::from_bits(0x399f22b4), f32::from_bits(0x3a1f22b4), f32::from_bits(0x3a6eb40e), f32::from_bits(0x3a9f22b4), f32::from_bits(0x3ac6eb61), f32::from_bits(0x3aeeb40e), f32::from_bits(0x3b0b3e5d),
    f32::from_bits(0x3b1f22b4), f32::from_bits(0x3b33070b), f32::from_bits(0x3b46eb61), f32::from_bits(0x3b5b518d), f32::from_bits(0x3b70f18d), f32::from_bits(0x3b83e1c6), f32::from_bits(0x3b8fe616), f32::from_bits(0x3b9c87fd),
    f32::from_bits(0x3ba9c9b7), f32::from_bits(0x3bb7ad6e), f32::from_bits(0x3bc63549), f32::from_bits(0x3bd56361), f32::from_bits(0x3be539c1), f32::from_bits(0x3bf5ba70), f32::from_bits(0x3c0373b5), f32::from_bits(0x3c0c6152),
    f32::from_bits(0x3c15a703), f32::from_bits(0x3c1f45be), f32::from_bits(0x3c293e6b), f32::from_bits(0x3c3391f7), f32::from_bits(0x3c3e4148), f32::from_bits(0x3c494d43), f32::from_bits(0x3c54b6c7), f32::from_bits(0x3c607eb1),
    f32::from_bits(0x3c6ca5df), f32::from_bits(0x3c792d22), f32::from_bits(0x3c830aa8), f32::from_bits(0x3c89af9e), f32::from_bits(0x3c9085db), f32::from_bits(0x3c978dc5), f32::from_bits(0x3c9ec7c2), f32::from_bits(0x3ca63434),
    f32::from_bits(0x3cadd37d), f32::from_bits(0x3cb5a601), f32::from_bits(0x3cbdac20), f32::from_bits(0x3cc5e639), f32::from_bits(0x3cce54ab), f32::from_bits(0x3cd6f7d5), f32::from_bits(0x3cdfd010), f32::from_bits(0x3ce8ddb9),
    f32::from_bits(0x3cf2212c), f32::from_bits(0x3cfb9ac1), f32::from_bits(0x3d02a569), f32::from_bits(0x3d0798dc), f32::from_bits(0x3d0ca7e6), f32::from_bits(0x3d11d2af), f32::from_bits(0x3d171963), f32::from_bits(0x3d1c7c2e),
    f32::from_bits(0x3d21fb3c), f32::from_bits(0x3d2796b2), f32::from_bits(0x3d2d4ebb), f32::from_bits(0x3d332380), f32::from_bits(0x3d39152b), f32::from_bits(0x3d3f23e3), f32::from_bits(0x3d454fd1), f32::from_bits(0x3d4b991c),
    f32::from_bits(0x3d51ffee), f32::from_bits(0x3d58846a), f32::from_bits(0x3d5f26b8), f32::from_bits(0x3d65e6fe), f32::from_bits(0x3d6cc564), f32::from_bits(0x3d73c20f), f32::from_bits(0x3d7add29), f32::from_bits(0x3d810b68),
    f32::from_bits(0x3d84b795), f32::from_bits(0x3d887330), f32::from_bits(0x3d8c3e4a), f32::from_bits(0x3d9018f6), f32::from_bits(0x3d940345), f32::from_bits(0x3d97fd4a), f32::from_bits(0x3d9c0716), f32::from_bits(0x3da020bb),
    f32::from_bits(0x3da44a4b), f32::from_bits(0x3da883d7), f32::from_bits(0x3daccd70), f32::from_bits(0x3db12728), f32::from_bits(0x3db59112), f32::from_bits(0x3dba0b3a), f32::from_bits(0x3dbe95b5), f32::from_bits(0x3dc33092),
    f32::from_bits(0x3dc7dbe2), f32::from_bits(0x3dcc97b6), f32::from_bits(0x3dd1641f), f32::from_bits(0x3dd6412c), f32::from_bits(0x3ddb2eef), f32::from_bits(0x3de02d77), f32::from_bits(0x3de53cd5), f32::from_bits(0x3dea5d19),
    f32::from_bits(0x3def8e52), f32::from_bits(0x3df4d091), f32::from_bits(0x3dfa23e8), f32::from_bits(0x3dff8861), f32::from_bits(0x3e027f07), f32::from_bits(0x3e054280), f32::from_bits(0x3e080ea3), f32::from_bits(0x3e0ae378),
    f32::from_bits(0x3e0dc105), f32::from_bits(0x3e10a754), f32::from_bits(0x3e13966b), f32::from_bits(0x3e168e52), f32::from_bits(0x3e198f10), f32::from_bits(0x3e1c98ad), f32::from_bits(0x3e1fab30), f32::from_bits(0x3e22c6a3),
    f32::from_bits(0x3e25eb09), f32::from_bits(0x3e29186c), f32::from_bits(0x3e2c4ed0), f32::from_bits(0x3e2f8e41), f32::from_bits(0x3e32d6c4), f32::from_bits(0x3e362861), f32::from_bits(0x3e39831e), f32::from_bits(0x3e3ce702),
    f32::from_bits(0x3e405416), f32::from_bits(0x3e43ca5e), f32::from_bits(0x3e4749e4), f32::from_bits(0x3e4ad2ae), f32::from_bits(0x3e4e64c2), f32::from_bits(0x3e520028), f32::from_bits(0x3e55a4e6), f32::from_bits(0x3e595303),
    f32::from_bits(0x3e5d0a8b), f32::from_bits(0x3e60cb7c), f32::from_bits(0x3e6495e0), f32::from_bits(0x3e6869bf), f32::from_bits(0x3e6c4720), f32::from_bits(0x3e702e0c), f32::from_bits(0x3e741e84), f32::from_bits(0x3e781890),
    f32::from_bits(0x3e7c1c38), f32::from_bits(0x3e8014c2), f32::from_bits(0x3e82203c), f32::from_bits(0x3e84308d), f32::from_bits(0x3e8645ba), f32::from_bits(0x3e885fc5), f32::from_bits(0x3e8a7eb2), f32::from_bits(0x3e8ca283),
    f32::from_bits(0x3e8ecb3d), f32::from_bits(0x3e90f8e1), f32::from_bits(0x3e932b74), f32::from_bits(0x3e9562f8), f32::from_bits(0x3e979f71), f32::from_bits(0x3e99e0e2), f32::from_bits(0x3e9c274e), f32::from_bits(0x3e9e72b8),
    f32::from_bits(0x3ea0c322), f32::from_bits(0x3ea31892), f32::from_bits(0x3ea57308), f32::from_bits(0x3ea7d289), f32::from_bits(0x3eaa3718), f32::from_bits(0x3eaca0b7), f32::from_bits(0x3eaf0f69), f32::from_bits(0x3eb18332),
    f32::from_bits(0x3eb3fc18), f32::from_bits(0x3eb67a18), f32::from_bits(0x3eb8fd37), f32::from_bits(0x3ebb8579), f32::from_bits(0x3ebe12e0), f32::from_bits(0x3ec0a571), f32::from_bits(0x3ec33d2d), f32::from_bits(0x3ec5da17),
    f32::from_bits(0x3ec87c33), f32::from_bits(0x3ecb2383), f32::from_bits(0x3ecdd00b), f32::from_bits(0x3ed081cc), f32::from_bits(0x3ed338cc), f32::from_bits(0x3ed5f50b), f32::from_bits(0x3ed8b68c), f32::from_bits(0x3edb7d54),
    f32::from_bits(0x3ede4965), f32::from_bits(0x3ee11ac1), f32::from_bits(0x3ee3f16b), f32::from_bits(0x3ee6cd67), f32::from_bits(0x3ee9aeb6), f32::from_bits(0x3eec955d), f32::from_bits(0x3eef815d), f32::from_bits(0x3ef272ba),
    f32::from_bits(0x3ef56976), f32::from_bits(0x3ef86594), f32::from_bits(0x3efb6717), f32::from_bits(0x3efe6e02), f32::from_bits(0x3f00bd2d), f32::from_bits(0x3f02460e), f32::from_bits(0x3f03d1a7), f32::from_bits(0x3f055ff9),
    f32::from_bits(0x3f06f106), f32::from_bits(0x3f0884cf), f32::from_bits(0x3f0a1b56), f32::from_bits(0x3f0bb49b), f32::from_bits(0x3f0d50a0), f32::from_bits(0x3f0eef67), f32::from_bits(0x3f1090f1), f32::from_bits(0x3f12353e),
    f32::from_bits(0x3f13dc51), f32::from_bits(0x3f15862b), f32::from_bits(0x3f1732cd), f32::from_bits(0x3f18e239), f32::from_bits(0x3f1a946f), f32::from_bits(0x3f1c4971), f32::from_bits(0x3f1e0141), f32::from_bits(0x3f1fbbe0),
    f32::from_bits(0x3f21794e), f32::from_bits(0x3f23398e), f32::from_bits(0x3f24fca0), f32::from_bits(0x3f26c286), f32::from_bits(0x3f288b42), f32::from_bits(0x3f2a56d3), f32::from_bits(0x3f2c253d), f32::from_bits(0x3f2df680),
    f32::from_bits(0x3f2fca9e), f32::from_bits(0x3f31a197), f32::from_bits(0x3f337b6c), f32::from_bits(0x3f355820), f32::from_bits(0x3f3737b3), f32::from_bits(0x3f391a26), f32::from_bits(0x3f3aff7c), f32::from_bits(0x3f3ce7b4),
    f32::from_bits(0x3f3ed2d2), f32::from_bits(0x3f40c0d4), f32::from_bits(0x3f42b1be), f32::from_bits(0x3f44a590), f32::from_bits(0x3f469c4b), f32::from_bits(0x3f4895f0), f32::from_bits(0x3f4a9282), f32::from_bits(0x3f4c9201),
    f32::from_bits(0x3f4e946e), f32::from_bits(0x3f5099ca), f32::from_bits(0x3f52a218), f32::from_bits(0x3f54ad57), f32::from_bits(0x3f56bb8a), f32::from_bits(0x3f58ccb0), f32::from_bits(0x3f5ae0cd), f32::from_bits(0x3f5cf7e0),
    f32::from_bits(0x3f5f11ec), f32::from_bits(0x3f612eee), f32::from_bits(0x3f634eef), f32::from_bits(0x3f6571ea), f32::from_bits(0x3f6797e3), f32::from_bits(0x3f69c0d6), f32::from_bits(0x3f6beccd), f32::from_bits(0x3f6e1bbf),
    f32::from_bits(0x3f704db8), f32::from_bits(0x3f7282af), f32::from_bits(0x3f74baae), f32::from_bits(0x3f76f5ae), f32::from_bits(0x3f7933b8), f32::from_bits(0x3f7b74c6), f32::from_bits(0x3f7db8e0), f32::from_bits(0x3f800000),
];

/// Relative luminance (WCAG), 0..1.
#[doc(hidden)]
#[inline]
pub fn luminance(c: u32) -> f32 {
    0.2126 * SRGB_TO_LIN[((c >> 16) & 0xFF) as usize]
        + 0.7152 * SRGB_TO_LIN[((c >> 8) & 0xFF) as usize]
        + 0.0722 * SRGB_TO_LIN[(c & 0xFF) as usize]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Line, App, File }

/// Every icon: (kind, name, path data).
pub fn all() -> impl Iterator<Item = (Kind, &'static str, &'static str)> {
    SOURCE.lines().filter_map(|l| {
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') { return None; }
        let (kind, rest) = l.split_once(' ')?;
        let (name, data) = rest.split_once(' ')?;
        let kind = match kind { "line" => Kind::Line, "app" => Kind::App, "file" => Kind::File, _ => return None };
        Some((kind, name, data))
    })
}

/// The path data of icon `name` of `kind`.
pub fn find(kind: Kind, name: &str) -> Option<&'static str> {
    all().find(|(k, n, _)| *k == kind && *n == name).map(|(_, _, d)| d)
}

/// The app icon for a program name or one of its aliases (`files` is Loom,
/// `term` is Spindle...), `None` for a program without one.
pub fn app_for(program: &str) -> Option<&'static str> {
    let name = match program {
        "files" => "loom", "term" | "terminal" => "spindle", "settings" => "tatami", "monitor" => "mesh",
        "web" | "browser" => "kaleidoscope", "play" | "music" => "qupid", "sex-calc" | "calc" => "abacus",
        "calendar" | "dreamroot" => "date", "pdf" => "vellum", "view" => "gaze", "store" | "sex-shop" | "patchwork" => "sexshop",
        "search" => "voyeur", "shapes" => "gestalt", "talk" => "flirt", other => other,
    };
    all().find(|(k, n, _)| *k == Kind::App && *n == name).map(|(_, n, _)| n)
}

/// The file icon for a name: by extension, or `folder`.
pub fn file_for(name: &[u8], dir: bool) -> &'static str {
    if dir { return "folder"; }
    let Some(dot) = name.iter().rposition(|b| *b == b'.') else { return "file" };
    let ext = &name[dot + 1..];
    let mut e = [0u8; 5];
    if ext.len() > e.len() { return "file"; }
    for (o, b) in e.iter_mut().zip(ext) { *o = b.to_ascii_lowercase(); }
    match &e[..ext.len()] {
        b"png" | b"jpg" | b"jpeg" | b"gif" | b"webp" | b"bmp" | b"qoi" | b"svg" => "image",
        b"pdf" => "pdf",
        b"dng" | b"cr2" | b"cr3" | b"nef" | b"arw" | b"orf" | b"rw2" | b"pef" | b"raf" => "raw",
        b"mp4" | b"webm" | b"mkv" | b"mov" | b"avi" | b"m4v" => "video",
        b"mp3" | b"ogg" | b"opus" | b"flac" | b"wav" | b"m4a" => "audio",
        b"txt" | b"md" | b"rs" | b"toml" | b"json" | b"csv" | b"log" | b"html" | b"css" | b"js" => "text",
        b"zip" | b"tar" | b"gz" | b"xz" | b"zst" => "archive",
        _ => "file",
    }
}

// ---- Path data -------------------------------------------------------------

/// What a path walk reports, in grid units.
pub trait Sink {
    /// A subpath starts; `fill` when an `F` came before its `M`.
    fn begin(&mut self, x: f32, y: f32, fill: bool);
    fn line_to(&mut self, x: f32, y: f32);
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32);
    fn cubic_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32);
    fn close(&mut self);
    /// `O` (stroked) or `D` (filled) circle.
    fn circle(&mut self, cx: f32, cy: f32, r: f32, filled: bool);
}

/// Walks path data into `sink`. `false` if it does not parse (the sink may have
/// seen part of it).
pub fn walk(data: &str, sink: &mut impl Sink) -> bool {
    let b = data.as_bytes();
    let mut i = 0;
    let mut cmd = 0u8;
    let (mut x, mut y, mut sx, mut sy) = (0f32, 0f32, 0f32, 0f32);
    let mut fill_next = false;
    let mut first_of_m = false;
    let skip = |i: &mut usize| while *i < b.len() && (b[*i] == b' ' || b[*i] == b',') { *i += 1 };
    let mut nums = [0f32; 6];
    loop {
        skip(&mut i);
        if i >= b.len() { return true; }
        if b[i].is_ascii_alphabetic() {
            cmd = b[i];
            i += 1;
            match cmd {
                b'F' => { fill_next = true; continue; }
                b'Z' | b'z' => { sink.close(); x = sx; y = sy; continue; }
                b'M' | b'm' => first_of_m = true,
                _ => {}
            }
        }
        let arity = match cmd.to_ascii_uppercase() {
            b'M' | b'L' => 2, b'H' | b'V' => 1, b'Q' => 4, b'C' => 6, b'O' | b'D' => 3, _ => return false,
        };
        for n in nums.iter_mut().take(arity) {
            skip(&mut i);
            let start = i;
            let neg = i < b.len() && b[i] == b'-';
            if neg { i += 1; }
            let mut acc = 0u32;
            let mut digits = 0u32;
            let mut frac = 0u32;
            let mut dot = false;
            let mut simple = true;
            while i < b.len() {
                let ch = b[i];
                if ch.is_ascii_digit() {
                    if digits < 7 {
                        acc = acc * 10 + (ch - b'0') as u32;
                        digits += 1;
                        if dot { frac += 1; }
                    } else {
                        simple = false;
                    }
                    i += 1;
                } else if ch == b'.' {
                    if dot { simple = false; }
                    dot = true;
                    i += 1;
                } else {
                    break;
                }
            }
            if simple && digits > 0 {
                const POW10: [f32; 8] = [1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0, 10_000_000.0];
                let v = if frac == 0 { acc as f32 } else { acc as f32 / POW10[frac as usize] };
                *n = if neg { -v } else { v };
            } else {
                let Some(v) = core::str::from_utf8(&b[start..i]).ok().and_then(|s| s.parse().ok()) else { return false };
                *n = v;
            }
        }
        let rel = cmd.is_ascii_lowercase();
        let (bx, by) = if rel { (x, y) } else { (0.0, 0.0) };
        match cmd.to_ascii_uppercase() {
            b'M' if first_of_m => {
                (x, y) = (bx + nums[0], by + nums[1]);
                (sx, sy) = (x, y);
                sink.begin(x, y, fill_next);
                fill_next = false;
                first_of_m = false;
            }
            b'M' | b'L' => { (x, y) = (bx + nums[0], by + nums[1]); sink.line_to(x, y); }
            b'H' => { x = if rel { x + nums[0] } else { nums[0] }; sink.line_to(x, y); }
            b'V' => { y = if rel { y + nums[0] } else { nums[0] }; sink.line_to(x, y); }
            b'Q' => { sink.quad_to(bx + nums[0], by + nums[1], bx + nums[2], by + nums[3]); (x, y) = (bx + nums[2], by + nums[3]); }
            b'C' => {
                sink.cubic_to(bx + nums[0], by + nums[1], bx + nums[2], by + nums[3], bx + nums[4], by + nums[5]);
                (x, y) = (bx + nums[4], by + nums[5]);
            }
            b'O' | b'D' => sink.circle(nums[0], nums[1], nums[2], cmd.to_ascii_uppercase() == b'D'),
            _ => return false,
        }
    }
}

// ---- Rasterising -----------------------------------------------------------

/// Grid units to device pixels: `device = offset + grid * scale`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place { pub scale: f32, pub x: f32, pub y: f32 }

impl Place {
    /// The 24-unit grid filling a `side` pixel square.
    pub fn square(side: usize) -> Place { Place { scale: side as f32 / 24.0, x: 0.0, y: 0.0 } }
    /// Scaled by `k` about the grid's centre (an app glyph inside its badge).
    pub fn inner(self, k: f32) -> Place {
        Place { scale: self.scale * k, x: self.x + self.scale * 12.0 * (1.0 - k), y: self.y + self.scale * 12.0 * (1.0 - k) }
    }
}

const MAX_POINTS: usize = 400;

/// Turns a path into filled polygons on a raster: fills directly, strokes as a
/// quad per segment and a disc at every point. All polygons are wound the same
/// way, so where they overlap the coverage simply saturates.
struct Stroker<'r, 'a> {
    raster: &'r mut Raster<'a>,
    place: Place,
    half: f32,
    pts: [(f32, f32); MAX_POINTS],
    n: usize,
    fill: bool,
    closed: bool,
}

/// A unit circle, 32 points.
const CIRCLE: [(f32, f32); 32] = {
    // cos and sin of k * 11.25 degrees, from the first octant mirrored.
    const C: [f32; 9] = [1.0, 0.980_785_3, 0.923_879_5, 0.831_469_6, 0.707_106_8, 0.555_570_2, 0.382_683_4, 0.195_090_3, 0.0];
    let mut out = [(0.0, 0.0); 32];
    let mut k = 0;
    while k < 32 {
        let q = k / 8;
        let j = k % 8;
        let (c, s) = (C[j], C[8 - j]);
        out[k] = match q { 0 => (c, s), 1 => (-s, c), 2 => (-c, -s), _ => (s, -c) };
        k += 1;
    }
    out
};

/// Converts grid coordinates to `FX` fixed-point device coordinates using
/// precomputed `(scale * FX, x * FX, y * FX)`.
#[inline(always)]
fn dev_fx(scale_fx: f32, off_x: f32, off_y: f32, x: f32, y: f32) -> (i32, i32) {
    let rx = off_x + x * scale_fx;
    let ry = off_y + y * scale_fx;
    (
        (if rx < 0.0 { rx - 0.5 } else { rx + 0.5 }) as i32,
        (if ry < 0.0 { ry - 0.5 } else { ry + 0.5 }) as i32,
    )
}

/// Emits a polygon in grid units, wound so its signed area is positive, calling
/// `dev_fx` once per vertex.
fn emit_polygon(raster: &mut Raster<'_>, scale_fx: f32, off_x: f32, off_y: f32, pts: &[(f32, f32)]) {
    let n = pts.len();
    if n < 3 { return; }
    let mut area = 0.0;
    let mut prev = pts[n - 1];
    for &cur in pts {
        area += prev.0 * cur.1 - cur.0 * prev.1;
        prev = cur;
    }
    if area >= 0.0 {
        let first = dev_fx(scale_fx, off_x, off_y, pts[0].0, pts[0].1);
        let mut p0 = first;
        for &pt in &pts[1..] {
            let p1 = dev_fx(scale_fx, off_x, off_y, pt.0, pt.1);
            raster.line(p0.0, p0.1, p1.0, p1.1);
            p0 = p1;
        }
        raster.line(p0.0, p0.1, first.0, first.1);
    } else {
        let first = dev_fx(scale_fx, off_x, off_y, pts[n - 1].0, pts[n - 1].1);
        let mut p0 = first;
        for &pt in pts[..n - 1].iter().rev() {
            let p1 = dev_fx(scale_fx, off_x, off_y, pt.0, pt.1);
            raster.line(p0.0, p0.1, p1.0, p1.1);
            p0 = p1;
        }
        raster.line(p0.0, p0.1, first.0, first.1);
    }
}

/// Emits a positively wound 32-gon circle polygon (no signed-area pass;
/// `dev_fx` once per vertex).
#[inline]
fn emit_disc(raster: &mut Raster<'_>, scale_fx: f32, off_x: f32, off_y: f32, cx: f32, cy: f32, r: f32) {
    if r == 0.0 { return; }
    let (c0, s0) = CIRCLE[0];
    let first = dev_fx(scale_fx, off_x, off_y, cx + c0 * r, cy + s0 * r);
    let mut prev = first;
    for &(c, s) in &CIRCLE[1..] {
        let cur = dev_fx(scale_fx, off_x, off_y, cx + c * r, cy + s * r);
        raster.line(prev.0, prev.1, cur.0, cur.1);
        prev = cur;
    }
    raster.line(prev.0, prev.1, first.0, first.1);
}

#[inline(always)]
fn round_fx(v: f32) -> i32 {
    (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i32
}

/// Emits a positively wound 32-gon disc centered at device-FX `(cx_fx, cy_fx)`
/// using precomputed `(dx, dy)` radius offsets in device-FX units.
#[inline]
fn emit_disc_fx(raster: &mut Raster<'_>, cx_fx: f32, cy_fx: f32, ring: &[(f32, f32); 32]) {
    let first = (round_fx(cx_fx + ring[0].0), round_fx(cy_fx + ring[0].1));
    let mut prev = first;
    for &(dx, dy) in &ring[1..] {
        let cur = (round_fx(cx_fx + dx), round_fx(cy_fx + dy));
        raster.line(prev.0, prev.1, cur.0, cur.1);
        prev = cur;
    }
    raster.line(prev.0, prev.1, first.0, first.1);
}

/// Precomputes the 32 device-FX offsets `(cos * r_fx, sin * r_fx)` for a disc.
#[inline]
fn disc_ring(r_fx: f32) -> [(f32, f32); 32] {
    let mut ring = [(0.0f32, 0.0f32); 32];
    let mut k = 0;
    while k < 32 {
        ring[k] = (CIRCLE[k].0 * r_fx, CIRCLE[k].1 * r_fx);
        k += 1;
    }
    ring
}

/// Emits a positively wound stroked segment quad directly in device-FX units
/// (zero signed-area computation, zero redundant scaling).
#[inline]
fn emit_quad_fx(
    raster: &mut Raster<'_>,
    ax_fx: f32,
    ay_fx: f32,
    bx_fx: f32,
    by_fx: f32,
    nx_fx: f32,
    ny_fx: f32,
) {
    let p0 = (round_fx(ax_fx - nx_fx), round_fx(ay_fx - ny_fx));
    let p1 = (round_fx(bx_fx - nx_fx), round_fx(by_fx - ny_fx));
    let p2 = (round_fx(bx_fx + nx_fx), round_fx(by_fx + ny_fx));
    let p3 = (round_fx(ax_fx + nx_fx), round_fx(ay_fx + ny_fx));
    raster.line(p0.0, p0.1, p1.0, p1.1);
    raster.line(p1.0, p1.1, p2.0, p2.1);
    raster.line(p2.0, p2.1, p3.0, p3.1);
    raster.line(p3.0, p3.1, p0.0, p0.1);
}

/// Midpoint unit normals for each of the 32 chords of `CIRCLE` (normal to
/// `CIRCLE[(k+1)%32] - CIRCLE[k]`), exact for stroking `O cx cy r` with zero `sqrt`.
const CIRCLE_SEG_NORM: [(f32, f32); 32] = {
    // Normal direction is rotated +90 deg from chord `b - a`: `(-dy/len, dx/len)`.
    // Chord length for 32-gon is `2 * sin(pi / 32) = 0.19603428`.
    const INV_CHORD: f32 = 1.0 / 0.196_034_28;
    let mut out = [(0.0, 0.0); 32];
    let mut k = 0;
    while k < 32 {
        let a = CIRCLE[k];
        let b = CIRCLE[(k + 1) % 32];
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        out[k] = (-dy * INV_CHORD, dx * INV_CHORD);
        k += 1;
    }
    out
};

impl Stroker<'_, '_> {
    #[inline(always)]
    fn push(&mut self, p: (f32, f32)) {
        if self.n > 0 && self.pts[self.n - 1] == p { return; }
        if self.n < MAX_POINTS { self.pts[self.n] = p; self.n += 1; }
    }

    /// Draws the gathered subpath and forgets it (zero stack copy of `pts`,
    /// precomputed disc ring, single `dev_fx` scaling per vertex).
    fn flush(&mut self) {
        let n = core::mem::take(&mut self.n);
        if n == 0 { return; }
        let scale_fx = self.place.scale * FX as f32;
        let off_x = self.place.x * FX as f32;
        let off_y = self.place.y * FX as f32;
        let pts = &self.pts[..n];
        if self.fill {
            emit_polygon(self.raster, scale_fx, off_x, off_y, pts);
            return;
        }
        let half = self.half;
        let r_fx = half * scale_fx;
        let ring = disc_ring(r_fx);
        let segs = if self.closed { n } else { n - 1 };
        let mut a = pts[0];
        let mut ax_fx = off_x + a.0 * scale_fx;
        let mut ay_fx = off_y + a.1 * scale_fx;
        let first_fx = (ax_fx, ay_fx);
        for i in 0..segs {
            let (b, bx_fx, by_fx) = if i + 1 < n {
                let nb = pts[i + 1];
                (nb, off_x + nb.0 * scale_fx, off_y + nb.1 * scale_fx)
            } else {
                (pts[0], first_fx.0, first_fx.1)
            };
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len_sq = dx * dx + dy * dy;
            if len_sq >= 1e-8 {
                let inv_len = r_fx / libm::sqrtf(len_sq);
                let (nx_fx, ny_fx) = (-dy * inv_len, dx * inv_len);
                emit_quad_fx(self.raster, ax_fx, ay_fx, bx_fx, by_fx, nx_fx, ny_fx);
            }
            emit_disc_fx(self.raster, ax_fx, ay_fx, &ring);
            a = b;
            ax_fx = bx_fx;
            ay_fx = by_fx;
        }
        if !self.closed {
            emit_disc_fx(self.raster, ax_fx, ay_fx, &ring);
        }
    }

    #[inline(always)]
    fn last(&self) -> (f32, f32) { if self.n > 0 { self.pts[self.n - 1] } else { (0.0, 0.0) } }

    /// Segments for a curve of this many grid units at this scale: about one per 1.5 device pixels.
    #[inline(always)]
    fn steps(&self, len: f32) -> usize { ((len * self.place.scale / 1.5) as usize).clamp(4, 32) }
}

impl Sink for Stroker<'_, '_> {
    fn begin(&mut self, x: f32, y: f32, fill: bool) {
        self.flush();
        self.fill = fill;
        self.closed = false;
        self.push((x, y));
    }
    fn line_to(&mut self, x: f32, y: f32) { self.push((x, y)); }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let p0 = self.last();
        let len = ((x1 - p0.0).abs() + (y1 - p0.1).abs() + (x - x1).abs() + (y - y1).abs()).max(1.0);
        let n = self.steps(len);
        // Forward differencing on B(t) = a*t^2 + b*t + p0.
        let dt = 1.0 / n as f32;
        let dt2 = dt * dt;
        let ax = p0.0 - 2.0 * x1 + x;
        let ay = p0.1 - 2.0 * y1 + y;
        let bx = 2.0 * (x1 - p0.0);
        let by = 2.0 * (y1 - p0.1);
        let mut dx = bx * dt + ax * dt2;
        let mut dy = by * dt + ay * dt2;
        let ddx = 2.0 * ax * dt2;
        let ddy = 2.0 * ay * dt2;
        let (mut px, mut py) = p0;
        for _ in 1..n {
            px += dx;
            py += dy;
            dx += ddx;
            dy += ddy;
            self.push((px, py));
        }
        self.push((x, y));
    }
    fn cubic_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let p0 = self.last();
        let len = ((x1 - p0.0).abs() + (y1 - p0.1).abs() + (x2 - x1).abs() + (y2 - y1).abs()
            + (x - x2).abs() + (y - y2).abs()).max(1.0);
        let n = self.steps(len);
        // Forward differencing on B(t) = a*t^3 + b*t^2 + c*t + p0.
        let dt = 1.0 / n as f32;
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let cx = 3.0 * (x1 - p0.0);
        let cy = 3.0 * (y1 - p0.1);
        let bx = 3.0 * (p0.0 - 2.0 * x1 + x2);
        let by = 3.0 * (p0.1 - 2.0 * y1 + y2);
        let ax = x - p0.0 + 3.0 * (x1 - x2);
        let ay = y - p0.1 + 3.0 * (y1 - y2);
        let mut d1x = ax * dt3 + bx * dt2 + cx * dt;
        let mut d1y = ay * dt3 + by * dt2 + cy * dt;
        let mut d2x = 6.0 * ax * dt3 + 2.0 * bx * dt2;
        let mut d2y = 6.0 * ay * dt3 + 2.0 * by * dt2;
        let d3x = 6.0 * ax * dt3;
        let d3y = 6.0 * ay * dt3;
        let (mut px, mut py) = p0;
        for _ in 1..n {
            px += d1x;
            py += d1y;
            d1x += d2x;
            d1y += d2y;
            d2x += d3x;
            d2y += d3y;
            self.push((px, py));
        }
        self.push((x, y));
    }
    fn close(&mut self) {
        if self.n > 1 && self.pts[0] == self.pts[self.n - 1] { self.n -= 1; }
        self.closed = true;
        self.flush();
    }
    fn circle(&mut self, cx: f32, cy: f32, r: f32, filled: bool) {
        self.flush();
        let scale_fx = self.place.scale * FX as f32;
        let off_x = self.place.x * FX as f32;
        let off_y = self.place.y * FX as f32;
        if filled {
            emit_disc(self.raster, scale_fx, off_x, off_y, cx, cy, r);
            return;
        }
        self.fill = false;
        self.closed = true;
        let cx_fx = off_x + cx * scale_fx;
        let cy_fx = off_y + cy * scale_fx;
        let r_fx = r * scale_fx;
        let h_fx = self.half * scale_fx;
        let ring = disc_ring(h_fx);
        let seg_len = r.abs() * 0.196_034_28;
        let mut ax_fx = cx_fx + CIRCLE[0].0 * r_fx;
        let mut ay_fx = cy_fx + CIRCLE[0].1 * r_fx;
        let first_fx = (ax_fx, ay_fx);
        if r == 0.0 {
            emit_disc_fx(self.raster, cx_fx, cy_fx, &ring);
        } else if seg_len >= 1e-4 {
            let n_scale = if r >= 0.0 { h_fx } else { -h_fx };
            for k in 0..32 {
                let (bx_fx, by_fx) = if k + 1 < 32 {
                    (cx_fx + CIRCLE[k + 1].0 * r_fx, cy_fx + CIRCLE[k + 1].1 * r_fx)
                } else {
                    first_fx
                };
                let (nx, ny) = CIRCLE_SEG_NORM[k];
                emit_quad_fx(self.raster, ax_fx, ay_fx, bx_fx, by_fx, nx * n_scale, ny * n_scale);
                emit_disc_fx(self.raster, ax_fx, ay_fx, &ring);
                ax_fx = bx_fx;
                ay_fx = by_fx;
            }
        } else {
            for k in 0..32 {
                emit_disc_fx(self.raster, cx_fx + CIRCLE[k].0 * r_fx, cy_fx + CIRCLE[k].1 * r_fx, &ring);
            }
        }
    }
}

/// Coverage of `data` stroked `width` grid units wide, placed by `place`, into a
/// `w` x `h` mask. `acc` needs `sex_font::raster::scratch_len(w, h)` cells.
#[allow(clippy::too_many_arguments)]
pub fn coverage(data: &str, place: Place, width: f32, w: usize, h: usize, acc: &mut [i32], out: &mut [u8]) -> bool {
    if out.len() < w * h { return false; }
    let Some(mut raster) = Raster::new(w, h, acc) else { return false };
    let mut s = Stroker { raster: &mut raster, place, half: width / 2.0, pts: [(0.0, 0.0); MAX_POINTS], n: 0, fill: false, closed: false };
    let ok = walk(data, &mut s);
    s.flush();
    raster.finish(&mut out[..w * h]);
    ok
}

// ---- Colour ----------------------------------------------------------------

/// The colours icons are drawn in, `0xRRGGBB`. Must match scripts/brand/icons.py.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    /// Line icons.
    pub ink: u32,
    pub badge_top: u32,
    pub badge_bottom: u32,
    pub rim: u32,
    /// The rose-gold sweep, left to right.
    pub glyph: [u32; 3],
    pub sheet_top: u32,
    pub sheet_bottom: u32,
    pub folder: [u32; 3],
    /// App artwork tones (`art` lines): light, shade, deep, cut.
    pub art: [u32; 4],
}

/// How app icons look (docs/BRAND.md, App icons): the theme picks one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// Light theme: a tile in the app's colour, artwork in ivory.
    Tile,
    /// Dark theme: a charcoal tile, artwork in the app's colour.
    Charcoal,
}

static DARK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Follows the theme: `true` (dark) draws app icons on charcoal from now on.
pub fn set_dark(dark: bool) { DARK.store(dark, core::sync::atomic::Ordering::Relaxed); }

/// The app icon style for the current theme.
pub fn style() -> Style { if DARK.load(core::sync::atomic::Ordering::Relaxed) { Style::Charcoal } else { Style::Tile } }

impl Palette {
    /// The lips brand (docs/BRAND.md): charcoal badges, the bright rose-gold sweep.
    pub const BRAND: Palette = Palette {
        ink: 0xe2a084,
        badge_top: 0x3d3637, badge_bottom: 0x221e1f, rim: 0xffc4a6,
        glyph: [0xb07a66, 0xe2a084, 0xffcaae],
        sheet_top: 0x423b3c, sheet_bottom: 0x2e2a2b,
        folder: [0x9c6e5e, 0xe2a084, 0xf5aa8d],
        art: [0xffcaae, 0xe2a084, 0x9c6e5e, 0x2e2a2b],
    };
    /// The brand palette with line icons in `ink` (a theme's text colour).
    pub const fn with_ink(ink: u32) -> Palette { Palette { ink, ..Palette::BRAND } }

    /// App `name`'s icon colours in the current theme's [`style`].
    pub fn app(name: &str) -> Palette { Palette::app_in(name, style()) }

    /// App `name`'s icon colours (docs/BRAND.md, App icons) in `style`, from its
    /// own colour (`app_tint`, a `tint` line in icons.txt). A program
    /// without a tint keeps the charcoal brand badge. Must match scripts/brand/icons.py.
    pub fn app_in(name: &str, style: Style) -> Palette {
        let Some(c) = app_tint(app_for(name).unwrap_or(name)) else { return Palette::BRAND };
        match style {
            Style::Tile => {
                let (top, bottom) = (lerp(c, 0xffffff, 36), lerp(c, 0x000000, 36));
                let light = if luminance(c) > 0.355 { GLYPH_INK } else { GLYPH_IVORY };
                let shade = if light == GLYPH_INK { 0x4a4644 } else { ART_SHADE };
                Palette { badge_top: top, badge_bottom: bottom, rim: 0xffffff, glyph: [light; 3],
                          art: [light, shade, lerp(c, 0x000000, 90), lerp(top, bottom, 128)], ..Palette::BRAND }
            }
            Style::Charcoal => {
                // Very dark app colours are lifted so they read on charcoal.
                let base = if luminance(c) < 0.08 { lerp(c, 0xffffff, 77) } else { c };
                let light = lerp(base, 0xffffff, 90);
                Palette { badge_top: CHARCOAL_TOP, badge_bottom: CHARCOAL_BOTTOM, rim: light, glyph: [light; 3],
                          art: [light, base, lerp(base, 0x000000, 64), CHARCOAL_CUT], ..Palette::BRAND }
            }
        }
    }
}

/// Charcoal tiles (dark theme).
pub const CHARCOAL_TOP: u32 = 0x3a3536;
pub const CHARCOAL_BOTTOM: u32 = 0x1f1c1d;
pub const CHARCOAL_CUT: u32 = 0x2b2728;
/// Ink (near-black) artwork on a coloured tile.
pub const ART_INK: u32 = 0x1c1b1b;
/// The shade tone of ivory artwork.
pub const ART_SHADE: u32 = 0xd8d2c6;

/// App glyphs on coloured tiles: ivory, or this ink on light tiles.
pub const GLYPH_IVORY: u32 = 0xf4f1ea;
pub const GLYPH_INK: u32 = 0x1b1a1a;

impl Palette {
    /// Shorthand: [`Palette::app`] for app icons, [`Palette::BRAND`] otherwise.
    pub fn for_icon(kind: Kind, name: &str) -> Palette { if kind == Kind::App { Palette::app(name) } else { Palette::BRAND } }
}

fn lerp(a: u32, b: u32, t: u32) -> u32 {
    let ch = |s: u32| { let (x, y) = ((a >> s) & 0xff, (b >> s) & 0xff); ((x * (256 - t) + y * t) >> 8) << s };
    ch(16) | ch(8) | ch(0)
}

/// A three-stop sweep at `t` of 256 (stops at 0, 128 and 256).
fn sweep(stops: [u32; 3], t: i32) -> u32 {
    let t = t.clamp(0, 256) as u32;
    if t < 128 { lerp(stops[0], stops[1], t * 2) } else { lerp(stops[1], stops[2], (t - 128) * 2) }
}

/// Exact division-free `n / 255` for all `0 <= n <= 65_025`.
#[inline(always)]
const fn div255(n: u32) -> u32 {
    (n + 1 + (n >> 8)) >> 8
}

/// Exact reciprocals `ceil(2^40 / (oa * 255))` for `oa in 1..=255`.
/// Exact for floor division `n / (oa * 255)` for all `0 <= n <= 255 * (oa * 255 + 254)`.
const RECIP_OA_255: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut oa = 1u64;
    while oa < 256 {
        let d = oa * 255;
        table[oa as usize] = ((1u64 << 40) + d - 1) / d;
        oa += 1;
    }
    table
};

/// `color` at `alpha` (of 255) over the non-premultiplied `0xAARRGGBB` pixel `dst`.
#[inline]
fn over(dst: u32, color: u32, alpha: u32) -> u32 {
    if alpha == 0 { return dst; }
    if alpha == 255 { return 0xFF00_0000 | (color & 0x00FF_FFFF); }
    let da = dst >> 24;
    if da == 0 { return (alpha << 24) | (color & 0x00FF_FFFF); }
    let inv_a = 255 - alpha;
    if da == 255 {
        let c_rb = color & 0x00FF_00FF;
        let d_rb = dst & 0x00FF_00FF;
        let rb = c_rb * alpha + d_rb * inv_a;
        let rb = ((rb + 0x0001_0001 + ((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
        let g = div255(((color >> 8) & 0xFF) * alpha + ((dst >> 8) & 0xFF) * inv_a);
        return 0xFF00_0000 | rb | (g << 8);
    }
    let oa = alpha + div255(da * inv_a);
    if oa == 0 { return 0; }
    let w_src = alpha * 255;
    let w_dst = da * inv_a;
    let mul = RECIP_OA_255[oa as usize];
    let ch = |s: u32| {
        let num = ((color >> s) & 0xff) * w_src + ((dst >> s) & 0xff) * w_dst;
        (((num as u64 * mul) >> 40).min(255) as u32) << s
    };
    (oa << 24) | ch(16) | ch(8) | ch(0)
}

/// How a layer is coloured across the icon (in grid units).
enum Fill { Solid(u32, u32), Vertical(u32, u32, f32, f32), Sweep([u32; 3], f32, f32) }

/// Writes `color` at mask coverage onto a freshly cleared (`0`) buffer,
/// skipping 8 zero mask bytes at a time and bulk-filling runs of 8 opaque pixels.
#[inline]
fn write_solid_opaque(out: &mut [u32], mask: &[u8], color: u32) {
    let rgb = color & 0x00FF_FFFF;
    let opaque = 0xFF00_0000 | rgb;
    let mut oc = out.chunks_exact_mut(8);
    let mut mc = mask.chunks_exact(8);
    for (o, m) in oc.by_ref().zip(mc.by_ref()) {
        let w = u64::from_ne_bytes([m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]]);
        if w == 0 {
            continue;
        }
        if w == u64::MAX {
            o.fill(opaque);
            continue;
        }
        for (dst, &a) in o.iter_mut().zip(m.iter()) {
            if a != 0 {
                *dst = ((a as u32) << 24) | rgb;
            }
        }
    }
    for (dst, &a) in oc.into_remainder().iter_mut().zip(mc.remainder().iter()) {
        if a != 0 {
            *dst = ((a as u32) << 24) | rgb;
        }
    }
}

/// Writes `color` at `mask * al / 255` onto a freshly cleared (`0`) buffer.
#[inline]
fn write_solid_alpha(out: &mut [u32], mask: &[u8], color: u32, al: u32) {
    if al == 0 {
        return;
    }
    if al == 255 {
        write_solid_opaque(out, mask, color);
        return;
    }
    let rgb = color & 0x00FF_FFFF;
    let mut oc = out.chunks_exact_mut(8);
    let mut mc = mask.chunks_exact(8);
    for (o, m) in oc.by_ref().zip(mc.by_ref()) {
        let w = u64::from_ne_bytes([m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]]);
        if w == 0 {
            continue;
        }
        for (dst, &a) in o.iter_mut().zip(m.iter()) {
            if a != 0 {
                let ea = div255(a as u32 * al);
                if ea != 0 {
                    *dst = (ea << 24) | rgb;
                }
            }
        }
    }
    for (dst, &a) in oc.into_remainder().iter_mut().zip(mc.remainder().iter()) {
        if a != 0 {
            let ea = div255(a as u32 * al);
            if ea != 0 {
                *dst = (ea << 24) | rgb;
            }
        }
    }
}

/// Composites `color` at mask coverage over `out`, skipping 8 zero mask bytes
/// at a time and bulk-filling runs of 8 fully opaque pixels.
#[inline]
fn blend_solid_opaque(out: &mut [u32], mask: &[u8], color: u32) {
    let opaque = 0xFF00_0000 | (color & 0x00FF_FFFF);
    let mut oc = out.chunks_exact_mut(8);
    let mut mc = mask.chunks_exact(8);
    for (o, m) in oc.by_ref().zip(mc.by_ref()) {
        let w = u64::from_ne_bytes([m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]]);
        if w == 0 {
            continue;
        }
        if w == u64::MAX {
            o.fill(opaque);
            continue;
        }
        for (dst, &a) in o.iter_mut().zip(m.iter()) {
            if a == 255 {
                *dst = opaque;
            } else if a != 0 {
                *dst = over(*dst, color, a as u32);
            }
        }
    }
    for (dst, &a) in oc.into_remainder().iter_mut().zip(mc.remainder().iter()) {
        if a == 255 {
            *dst = opaque;
        } else if a != 0 {
            *dst = over(*dst, color, a as u32);
        }
    }
}

/// Composites `color` at `mask * al / 255` over `out`, skipping 8 zero mask bytes at a time.
#[inline]
fn blend_solid_alpha(out: &mut [u32], mask: &[u8], color: u32, al: u32) {
    if al == 0 {
        return;
    }
    if al == 255 {
        blend_solid_opaque(out, mask, color);
        return;
    }
    let mut oc = out.chunks_exact_mut(8);
    let mut mc = mask.chunks_exact(8);
    for (o, m) in oc.by_ref().zip(mc.by_ref()) {
        let w = u64::from_ne_bytes([m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]]);
        if w == 0 {
            continue;
        }
        for (dst, &a) in o.iter_mut().zip(m.iter()) {
            if a != 0 {
                let ea = div255(a as u32 * al);
                if ea != 0 {
                    *dst = over(*dst, color, ea);
                }
            }
        }
    }
    for (dst, &a) in oc.into_remainder().iter_mut().zip(mc.remainder().iter()) {
        if a != 0 {
            let ea = div255(a as u32 * al);
            if ea != 0 {
                *dst = over(*dst, color, ea);
            }
        }
    }
}

/// Draws a layer directly onto a freshly cleared (`0`) output buffer, skipping
/// all destination alpha reads and blending arithmetic.
fn layer_first(data: &str, place: Place, width: f32, side: usize, fill: Fill, acc: &mut [i32], mask: &mut [u8], out: &mut [u32]) -> bool {
    if !coverage(data, place, width, side, side, acc, mask) { return false; }
    let n = side * side;
    match fill {
        Fill::Solid(c, al) => write_solid_alpha(&mut out[..n], &mask[..n], c, al),
        Fill::Vertical(top, bottom, y0, y1) => {
            let inv_scale = 1.0 / place.scale;
            let inv_span = 1.0 / (y1 - y0);
            for y in 0..side {
                let row = y * side;
                let gy = (y as f32 + 0.5 - place.y) * inv_scale;
                let c = lerp(top, bottom, (((gy - y0) * inv_span).clamp(0.0, 1.0) * 256.0) as u32);
                write_solid_opaque(&mut out[row..row + side], &mask[row..row + side], c);
            }
        }
        Fill::Sweep(stops, x0, x1) => {
            let inv_scale = 1.0 / place.scale;
            let inv_span = 1.0 / (x1 - x0);
            if side <= 256 {
                let mut cols = [0u32; 256];
                for x in 0..side {
                    let gx = (x as f32 + 0.5 - place.x) * inv_scale;
                    cols[x] = sweep(stops, ((gx - x0) * inv_span * 256.0) as i32) & 0x00FF_FFFF;
                }
                for y in 0..side {
                    let row = y * side;
                    let mut oc = out[row..row + side].chunks_exact_mut(8);
                    let mut mc = mask[row..row + side].chunks_exact(8);
                    let mut cc = cols[..side].chunks_exact(8);
                    for ((o, m), c) in oc.by_ref().zip(mc.by_ref()).zip(cc.by_ref()) {
                        let w = u64::from_ne_bytes([m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]]);
                        if w == 0 {
                            continue;
                        }
                        for ((dst, &a), &rgb) in o.iter_mut().zip(m.iter()).zip(c.iter()) {
                            if a != 0 { *dst = ((a as u32) << 24) | rgb; }
                        }
                    }
                    for ((dst, &a), &rgb) in oc.into_remainder().iter_mut().zip(mc.remainder().iter()).zip(cc.remainder().iter()) {
                        if a != 0 { *dst = ((a as u32) << 24) | rgb; }
                    }
                }
            } else {
                for y in 0..side {
                    let row = y * side;
                    for x in 0..side {
                        let a = mask[row + x] as u32;
                        if a == 0 { continue; }
                        let gx = (x as f32 + 0.5 - place.x) * inv_scale;
                        let rgb = sweep(stops, ((gx - x0) * inv_span * 256.0) as i32) & 0x00FF_FFFF;
                        out[row + x] = (a << 24) | rgb;
                    }
                }
            }
        }
    }
    true
}

fn layer(data: &str, place: Place, width: f32, side: usize, fill: Fill, acc: &mut [i32], mask: &mut [u8], out: &mut [u32]) -> bool {
    if !coverage(data, place, width, side, side, acc, mask) { return false; }
    let n = side * side;
    match fill {
        Fill::Solid(c, al) => blend_solid_alpha(&mut out[..n], &mask[..n], c, al),
        Fill::Vertical(top, bottom, y0, y1) => {
            let inv_scale = 1.0 / place.scale;
            let inv_span = 1.0 / (y1 - y0);
            for y in 0..side {
                let row = y * side;
                let gy = (y as f32 + 0.5 - place.y) * inv_scale;
                let c = lerp(top, bottom, (((gy - y0) * inv_span).clamp(0.0, 1.0) * 256.0) as u32);
                blend_solid_opaque(&mut out[row..row + side], &mask[row..row + side], c);
            }
        }
        Fill::Sweep(stops, x0, x1) => {
            let inv_scale = 1.0 / place.scale;
            let inv_span = 1.0 / (x1 - x0);
            if side <= 256 {
                let mut cols = [0u32; 256];
                for x in 0..side {
                    let gx = (x as f32 + 0.5 - place.x) * inv_scale;
                    cols[x] = sweep(stops, ((gx - x0) * inv_span * 256.0) as i32);
                }
                for y in 0..side {
                    let row = y * side;
                    let mut oc = out[row..row + side].chunks_exact_mut(8);
                    let mut mc = mask[row..row + side].chunks_exact(8);
                    let mut cc = cols[..side].chunks_exact(8);
                    for ((o, m), c) in oc.by_ref().zip(mc.by_ref()).zip(cc.by_ref()) {
                        let w = u64::from_ne_bytes([m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]]);
                        if w == 0 {
                            continue;
                        }
                        for ((dst, &a), &col) in o.iter_mut().zip(m.iter()).zip(c.iter()) {
                            if a == 255 {
                                *dst = 0xFF00_0000 | (col & 0x00FF_FFFF);
                            } else if a != 0 {
                                *dst = over(*dst, col, a as u32);
                            }
                        }
                    }
                    for ((dst, &a), &col) in oc.into_remainder().iter_mut().zip(mc.remainder().iter()).zip(cc.remainder().iter()) {
                        if a == 255 {
                            *dst = 0xFF00_0000 | (col & 0x00FF_FFFF);
                        } else if a != 0 {
                            *dst = over(*dst, col, a as u32);
                        }
                    }
                }
            } else {
                for y in 0..side {
                    let row = y * side;
                    for x in 0..side {
                        let a = mask[row + x] as u32;
                        if a == 0 { continue; }
                        let gx = (x as f32 + 0.5 - place.x) * inv_scale;
                        let c = sweep(stops, ((gx - x0) * inv_span * 256.0) as i32);
                        out[row + x] = over(out[row + x], c, a);
                    }
                }
            }
        }
    }
    true
}

const BADGE: &str = "F M6.5 1 H17.5 C20.54 1 23 3.46 23 6.5 V17.5 C23 20.54 20.54 23 17.5 23 H6.5 C3.46 23 1 20.54 1 17.5 V6.5 C1 3.46 3.46 1 6.5 1 Z";
const BADGE_RIM: &str = "M6.5 1.25 H17.5 C20.4 1.25 22.75 3.6 22.75 6.5 V17.5 C22.75 20.4 20.4 22.75 17.5 22.75 H6.5 C3.6 22.75 1.25 20.4 1.25 17.5 V6.5 C1.25 3.6 3.6 1.25 6.5 1.25 Z";
const FOLDER: &str = "F M2 6 Q2 4 4 4 H9.5 L11.5 6 H20 Q22 6 22 8 V18 Q22 20 20 20 H4 Q2 20 2 18 Z";
const SHEET: &str = "F M5 2 H15 L20 7 V22 H5 Z";
const SHEET_EDGE: &str = "M5 2 H15 L20 7 V22 H5 Z";
const SHEET_FOLD: &str = "M15 2 V7 H20";
/// The app glyph's share of its badge.
pub const APP_GLYPH_SCALE: f32 = 0.64;

/// App `name`'s artwork layers: (tone, stroke width or 0 for a fill, path).
pub fn art(name: &str) -> impl Iterator<Item = (&'static str, f32, &'static str)> + '_ {
    SOURCE.lines().filter_map(move |l| {
        let rest = l.strip_prefix("art ")?;
        let (n, rest) = rest.split_once(' ')?;
        if n != name { return None; }
        let (tone, path) = rest.split_once(' ')?;
        let (tone, w) = match tone.split_once('/') { Some((t, w)) => (t, w.parse().ok()?), None => (tone, 0.0) };
        Some((tone, w, path))
    })
}

/// True when app `name` is drawn from `art` layers.
pub fn has_art(name: &str) -> bool { art(name).next().is_some() }

fn tone(t: &str, palette: &Palette) -> Option<(u32, u32)> {
    Some(match t {
        "light" => (palette.art[0], 255), "shade" => (palette.art[1], 255),
        "deep" => (palette.art[2], 255), "cut" => (palette.art[3], 255),
        // Ink and paper: black on ivory on a coloured tile, swapped on charcoal.
        "ink" => (if palette.badge_top == CHARCOAL_TOP { GLYPH_IVORY } else { ART_INK }, 255),
        "paper" => (if palette.badge_top == CHARCOAL_TOP { CHARCOAL_CUT } else { GLYPH_IVORY }, 255),
        hex if hex.len() == 6 => (u32::from_str_radix(hex, 16).ok()?, 255),
        hex if hex.len() == 8 => { let v = u32::from_str_radix(hex, 16).ok()?; (v >> 8, v & 0xff) }
        _ => return None,
    })
}

/// Draws artwork layers for `name` if any exist: `Some(ok)` if at least one
/// layer matched, `None` if `name` has no `art` lines (single `SOURCE` scan).
fn draw_art_if_any(name: &str, place: Place, side: usize, palette: &Palette, acc: &mut [i32], mask: &mut [u8], out: &mut [u32]) -> Option<bool> {
    let mut found = false;
    let n = side * side;
    for (t, w, data) in art(name) {
        found = true;
        let Some((c, alpha)) = tone(t, palette) else { return Some(false) };
        if w > 0.0 {
            if !layer(data, place, w, side, Fill::Solid(c, alpha), acc, mask, out) { return Some(false); }
        } else {
            if !maya::coverage(data, place, side, side, acc, mask) { return Some(false); }
            blend_solid_alpha(&mut out[..n], &mask[..n], c, alpha);
        }
    }
    found.then_some(true)
}

/// A Maya day sign fills more of its grid than a line glyph, so it sits smaller.
pub const MAYA_GLYPH_SCALE: f32 = 0.74;

fn maya_glyph(seal: u8, place: Place, side: usize, palette: &Palette, acc: &mut [i32], mask: &mut [u8], out: &mut [u32]) -> bool {
    let Some((back, ink)) = maya::sign(seal) else { return false };
    let n = side * side;
    for (data, c) in [(back, palette.art[0]), (ink, palette.art[3])] {
        if !maya::coverage(data, place, side, side, acc, mask) { return false; }
        blend_solid_opaque(&mut out[..n], &mask[..n], c);
    }
    true
}

/// Bytes of scratch [`draw`] needs for a `side` pixel icon: (acc cells, mask bytes).
pub const fn scratch(side: usize) -> (usize, usize) { (scratch_len(side, side), side * side) }

/// Draws icon `name` of `kind` as a `side` x `side` image of non-premultiplied
/// `0xAARRGGBB` pixels into `out` (cleared first). `false` for an unknown icon or
/// buffers that are too small.
pub fn draw(kind: Kind, name: &str, side: usize, palette: &Palette, acc: &mut [i32], mask: &mut [u8], out: &mut [u32]) -> bool {
    let Some(data) = find(kind, name) else { return false };
    if out.len() < side * side || mask.len() < side * side { return false; }
    out[..side * side].fill(0);
    let place = Place::square(side);
    // Never thinner than a device pixel and a bit, so small sizes keep their lines.
    let stroke = |units: f32, p: Place| (units * p.scale).max(1.3) / p.scale;
    match kind {
        Kind::Line => layer_first(data, place, stroke(2.0, place), side, Fill::Solid(palette.ink, 255), acc, mask, out),
        Kind::App => {
            let glyph = place.inner(APP_GLYPH_SCALE);
            layer_first(BADGE, place, 0.0, side, Fill::Vertical(palette.badge_top, palette.badge_bottom, 1.0, 23.0), acc, mask, out)
                && layer(BADGE_RIM, place, stroke(0.5, place).min(1.0 / place.scale), side, Fill::Solid(palette.rim, 56), acc, mask, out)
                && match draw_art_if_any(name, place, side, palette, acc, mask, out) {
                    Some(ok) => ok,
                    None => match data.strip_prefix("@maya ").and_then(|n| n.trim().parse::<u8>().ok()) {
                        // A Maya day sign (Date is Cimi, the Worldbridger): the cartouche in
                        // the glyph colour, its drawing cut back to the tile colour.
                        Some(seal) => maya_glyph(seal, place.inner(MAYA_GLYPH_SCALE), side, palette, acc, mask, out),
                        None => layer(data, glyph, stroke(2.0, glyph), side, Fill::Sweep(palette.glyph, 2.0, 22.0), acc, mask, out),
                    },
                }
        }
        Kind::File if name == "folder" => {
            layer_first(FOLDER, place, 0.0, side, Fill::Sweep(palette.folder, 3.0, 21.0), acc, mask, out)
                && layer("M2 9.5 H22", place, 1.0, side, Fill::Solid(palette.badge_bottom, 90), acc, mask, out)
        }
        Kind::File => {
            layer_first(SHEET, place, 0.0, side, Fill::Vertical(palette.sheet_top, palette.sheet_bottom, 3.0, 21.0), acc, mask, out)
                && layer(SHEET_EDGE, place, stroke(0.6, place).min(1.0 / place.scale), side, Fill::Solid(palette.rim, 77), acc, mask, out)
                && layer(SHEET_FOLD, place, stroke(0.6, place).min(1.0 / place.scale), side, Fill::Solid(palette.rim, 128), acc, mask, out)
                && layer(data, place, stroke(1.6, place), side, Fill::Sweep(palette.glyph, 2.0, 22.0), acc, mask, out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn over_ref(dst: u32, color: u32, alpha: u32) -> u32 {
        if alpha == 0 { return dst; }
        let da = dst >> 24;
        let oa = alpha + da * (255 - alpha) / 255;
        if oa == 0 { return 0; }
        let ch = |s: u32| {
            let (c, d) = ((color >> s) & 0xff, (dst >> s) & 0xff);
            ((c * alpha * 255 + d * da * (255 - alpha)) / (oa * 255)).min(255) << s
        };
        oa << 24 | ch(16) | ch(8) | ch(0)
    }

    #[test]
    fn div255_exact_full_domain() {
        for n in 0..=65_025u32 {
            assert_eq!(div255(n), n / 255, "n={n}");
        }
    }

    #[test]
    fn over_exact_bit_parity() {
        let vals = [0u32, 1, 2, 17, 64, 127, 128, 200, 253, 254, 255];
        for &alpha in &vals {
            for &da in &vals {
                for &c in &[0u32, 1, 127, 128, 254, 255] {
                    for &d in &[0u32, 1, 127, 128, 254, 255] {
                        let color = (c << 16) | ((255 - c) << 8) | c;
                        let dst = (da << 24) | (d << 16) | ((255 - d) << 8) | d;
                        assert_eq!(over(dst, color, alpha), over_ref(dst, color, alpha), "alpha={alpha} da={da} c={c} d={d}");
                    }
                }
            }
        }
    }

    #[test]
    fn srgb_lut_exact_bit_parity() {
        for i in 0..=255u32 {
            let v = i as f32 / 255.0;
            let expected = if v <= 0.03928 { v / 12.92 } else { libm::powf((v + 0.055) / 1.055, 2.4) };
            assert_eq!(SRGB_TO_LIN[i as usize].to_bits(), expected.to_bits(), "i={i}");
        }
    }
}
