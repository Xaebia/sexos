#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Pixel, Glyph, and Editor Corpus Benchmark, Regression Gate & SVG Generator.

Compiles and runs lightweight Rust micro-benchmark harnesses directly against
the repository's live `crates/sex-image`, `crates/sex-font` (`raster.rs`), and
`crates/sex-textedit` crates inside an ephemeral `/tmp` directory (always
cleaned up in a `try/finally` block). Zero third-party Python dependencies
(pure Python 3 stdlib).

Metrics measured on deterministic corpora:
  - image_fit_opaque_us  : `sex_image::Image::fit_within(512, 384)` on a
                           deterministic 2048x1536 opaque RGBA image
  - image_fit_alpha_us   : `sex_image::Image::fit_within(512, 384)` on a
                           deterministic 2048x1536 varied-alpha RGBA image
  - font_raster_ascii_us : Zero-alloc `sex_font::raster` outline scan-convert
                           + `stem_darken_coverage` (95 glyphs x 24x24 px)
  - textedit_find_next_us: `sex_textedit::find::next` across a 2 MiB Rust-like
                           buffer (mix of near, mid, case-folded, and wrap hits)
  - textedit_find_all_us : `sex_textedit::find::all` across a 512 KiB buffer
  - textedit_highlight_us: `sex_textedit::highlight::line` across 2,000 realistic
                           Rust code lines
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any
from xml.sax.saxutils import escape as xml_escape

SCHEMA_VERSION = 1
DEFAULT_ITERS = 7
QUICK_ITERS = 3
DEFAULT_MAX_REGRESSION_PCT = 15.0

METRIC_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "image_fit_opaque_us",
        "label": "Image fit 2048x1536->512x384 (opaque)",
        "unit": "us",
        "direction": "lower_is_better",
    },
    {
        "key": "image_fit_alpha_us",
        "label": "Image fit 2048x1536->512x384 (alpha)",
        "unit": "us",
        "direction": "lower_is_better",
    },
    {
        "key": "font_raster_ascii_us",
        "label": "Font Raster+Darken (95x24px, 0-alloc)",
        "unit": "us",
        "direction": "lower_is_better",
    },
    {
        "key": "textedit_find_next_us",
        "label": "TextEdit find::next (2 MiB mix)",
        "unit": "us",
        "direction": "lower_is_better",
    },
    {
        "key": "textedit_find_all_us",
        "label": "TextEdit find::all (512 KiB, 4 modes)",
        "unit": "us",
        "direction": "lower_is_better",
    },
    {
        "key": "textedit_highlight_us",
        "label": "TextEdit highlight::line (2k Rust)",
        "unit": "us",
        "direction": "lower_is_better",
    },
)

METRIC_KEYS: tuple[str, ...] = tuple(spec["key"] for spec in METRIC_SPECS)
METRIC_BY_KEY: dict[str, dict[str, str]] = {spec["key"]: spec for spec in METRIC_SPECS}


RUST_TIMER_PRELUDE_RS = r"""
use core::hint::black_box;
use std::time::Instant;

#[cfg(all(any(target_os = "macos", target_os = "linux"), target_pointer_width = "64"))]
#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[cfg(all(any(target_os = "macos", target_os = "linux"), target_pointer_width = "64"))]
extern "C" {
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
    #[cfg(target_os = "macos")]
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

fn pin_high_qos() {
    #[cfg(all(target_os = "macos", target_pointer_width = "64"))]
    unsafe {
        // QOS_CLASS_USER_INTERACTIVE (0x21) keeps timing on Performance cores under load.
        let _ = pthread_set_qos_class_self_np(0x21, 0);
    }
    // Burn ~50 ms of deterministic compute so the OS scheduler finishes
    // promoting this thread from an efficiency core to a full-clock P-core
    // before iteration 0 is timed.
    let start = Instant::now();
    let mut acc: u64 = 0x9e37_79b9_7f4a_7c15;
    while start.elapsed().as_millis() < 50 {
        for _ in 0..4096 {
            acc = acc.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        }
        black_box(acc);
    }
}

fn thread_cpu_ns() -> Option<u64> {
    #[cfg(all(target_os = "macos", target_pointer_width = "64"))]
    const CLK: i32 = 16; // CLOCK_THREAD_CPUTIME_ID
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    const CLK: i32 = 3; // CLOCK_THREAD_CPUTIME_ID
    #[cfg(all(any(target_os = "macos", target_os = "linux"), target_pointer_width = "64"))]
    unsafe {
        let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
        if clock_gettime(CLK, &mut ts) == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0 {
            return Some(
                (ts.tv_sec as u64)
                    .saturating_mul(1_000_000_000)
                    .saturating_add(ts.tv_nsec as u64),
            );
        }
    }
    None
}

struct Timer {
    cpu_start: Option<u64>,
    wall_start: Instant,
}

impl Timer {
    fn start() -> Self {
        Self {
            cpu_start: thread_cpu_ns(),
            wall_start: Instant::now(),
        }
    }

    fn elapsed_ns(&self) -> f64 {
        if let (Some(s), Some(e)) = (self.cpu_start, thread_cpu_ns()) {
            if e >= s {
                return ((e - s) as f64).max(1.0);
            }
        }
        (self.wall_start.elapsed().as_nanos() as f64).max(1.0)
    }
}

fn summarize(samples: &[f64]) -> (f64, f64, f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let min = sorted[0];
    let mean = sorted.iter().sum::<f64>() / (n as f64);
    let p50 = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) * 0.5
    };
    let idx99 = (((n as f64) * 0.99).ceil() as usize).saturating_sub(1).min(n - 1);
    let p99 = sorted[idx99];
    (min, mean, p50, p99)
}

fn fmt_samples(samples: &[f64]) -> String {
    let parts: Vec<String> = samples.iter().map(|v| format!("{v:.3}")).collect();
    format!("[{}]", parts.join(","))
}
"""


IMG_HARNESS_RS = (
    RUST_TIMER_PRELUDE_RS
    + r"""
use sex_image::Image;

const IMG_W: usize = 2048;
const IMG_H: usize = 1536;
const FIT_W: usize = 512;
const FIT_H: usize = 384;

fn build_opaque_pixels(w: usize, h: usize) -> Vec<u32> {
    let mut pixels = Vec::with_capacity(w * h);
    let mut state: u32 = 0x9e37_79b9;
    for y in 0..h {
        let gy = ((y * 255) / h) as u32;
        for x in 0..w {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let gx = ((x * 255) / w) as u32;
            let r = (gx ^ ((state >> 24) & 0x3f)) & 0xff;
            let g = (gy ^ ((state >> 16) & 0x3f)) & 0xff;
            let b = (((x + y) & 0xff) as u32 ^ ((state >> 8) & 0x3f)) & 0xff;
            pixels.push(0xff00_0000 | (r << 16) | (g << 8) | b);
        }
    }
    pixels
}

fn build_alpha_pixels(w: usize, h: usize) -> (Vec<u32>, usize) {
    let mut pixels = Vec::with_capacity(w * h);
    let mut transparent = 0usize;
    let mut state: u32 = 0x85eb_ca6b;
    for y in 0..h {
        let gy = ((y * 255) / h) as u32;
        for x in 0..w {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let a = if ((x >> 2) + (y >> 2)) % 13 == 0 {
                transparent += 1;
                0u32
            } else {
                match state & 7 {
                    0 => {
                        transparent += 1;
                        0u32
                    }
                    1 | 2 => 0xff,
                    _ => 1 + ((state >> 24) % 254),
                }
            };
            let r = (((x * 255) / w) as u32 ^ ((state >> 16) & 0x3f)) & 0xff;
            let g = (gy ^ ((state >> 8) & 0x3f)) & 0xff;
            let b = ((x ^ y) & 0xff) as u32;
            pixels.push((a << 24) | (r << 16) | (g << 8) | b);
        }
    }
    (pixels, transparent)
}

fn main() {
    pin_high_qos();
    let clock_source = if thread_cpu_ns().is_some() {
        "thread_cputime_ns"
    } else {
        "wall_instant_ns"
    };
    let iters: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(7);

    let opaque_src = build_opaque_pixels(IMG_W, IMG_H);
    let (alpha_src, alpha_transparent_pixels) = build_alpha_pixels(IMG_W, IMG_H);

    // 1. image_fit_opaque_us (2 warmups + `iters` measured)
    let mut opaque_out_pixels = 0usize;
    for _ in 0..2 {
        let warm_opaque = Image {
            width: IMG_W,
            height: IMG_H,
            pixels: opaque_src.clone(),
        }
        .fit_within(FIT_W, FIT_H)
        .expect("opaque fit_within failed");
        assert_eq!((warm_opaque.width, warm_opaque.height), (FIT_W, FIT_H));
        opaque_out_pixels = warm_opaque.pixels.len();
        black_box(&warm_opaque.pixels);
    }

    let mut opaque_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let img = Image {
            width: IMG_W,
            height: IMG_H,
            pixels: opaque_src.clone(),
        };
        let t0 = Timer::start();
        let out = black_box(img)
            .fit_within(black_box(FIT_W), black_box(FIT_H))
            .expect("opaque fit_within failed");
        let us = t0.elapsed_ns() / 1_000.0;
        black_box((out.width, out.height, out.pixels[0], out.pixels[out.pixels.len() - 1]));
        opaque_samples.push(us);
    }

    // 2. image_fit_alpha_us (2 warmups + `iters` measured)
    let mut alpha_zero_out_pixels = 0usize;
    for _ in 0..2 {
        let warm_alpha = Image {
            width: IMG_W,
            height: IMG_H,
            pixels: alpha_src.clone(),
        }
        .fit_within(FIT_W, FIT_H)
        .expect("alpha fit_within failed");
        assert_eq!((warm_alpha.width, warm_alpha.height), (FIT_W, FIT_H));
        alpha_zero_out_pixels = warm_alpha.pixels.iter().filter(|&&p| p == 0).count();
        black_box(&warm_alpha.pixels);
    }

    let mut alpha_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let img = Image {
            width: IMG_W,
            height: IMG_H,
            pixels: alpha_src.clone(),
        };
        let t0 = Timer::start();
        let out = black_box(img)
            .fit_within(black_box(FIT_W), black_box(FIT_H))
            .expect("alpha fit_within failed");
        let us = t0.elapsed_ns() / 1_000.0;
        black_box((out.width, out.height, out.pixels[0], out.pixels[out.pixels.len() - 1]));
        alpha_samples.push(us);
    }

    let metrics = [
        ("image_fit_opaque_us", "us", &opaque_samples),
        ("image_fit_alpha_us", "us", &alpha_samples),
    ];

    println!("{{");
    println!("  \"clock_source\": \"{clock_source}\",");
    println!("  \"corpus\": {{");
    println!("    \"image_src\": \"{IMG_W}x{IMG_H}\",");
    println!("    \"image_fit\": \"{FIT_W}x{FIT_H}\",");
    println!("    \"image_src_pixels\": {},", IMG_W * IMG_H);
    println!("    \"image_out_pixels\": {opaque_out_pixels},");
    println!("    \"alpha_src_transparent_pixels\": {alpha_transparent_pixels},");
    println!("    \"alpha_out_zero_pixels\": {alpha_zero_out_pixels}");
    println!("  }},");
    println!("  \"metrics\": {{");
    for (idx, (name, unit, samples)) in metrics.iter().enumerate() {
        let (min, mean, p50, p99) = summarize(samples);
        let comma = if idx + 1 < metrics.len() { "," } else { "" };
        println!(
            "    \"{name}\": {{\"unit\": \"{unit}\", \"iters\": {iters}, \"min\": {min:.3}, \"mean\": {mean:.3}, \"p50\": {p50:.3}, \"p99\": {p99:.3}, \"samples\": {}}}{comma}",
            fmt_samples(samples)
        );
    }
    println!("  }}");
    println!("}}");
}
"""
)


FONT_TEXT_HARNESS_RS = (
    RUST_TIMER_PRELUDE_RS
    + r"""
use sex_font_raster::{scratch_len, stem_darken_coverage, Raster, FX};
use sex_textedit::find::{self, Options};
use sex_textedit::highlight::{self, Lang, State};

const GLYPH_COUNT: usize = 95;
const GLYPH_W: usize = 24;
const GLYPH_H: usize = 24;
const FIND_NEXT_BYTES: usize = 2 * 1024 * 1024;
const FIND_ALL_BYTES: usize = 512 * 1024;
const HIGHLIGHT_LINES: usize = 2000;

#[inline]
fn rasterize_glyph_outline(g: usize, r: &mut Raster<'_>) {
    let sx = ((g * 37) % (FX as usize)) as i32;
    let sy = ((g * 53) % (FX as usize)) as i32;
    let inset = ((g % 3) as i32) * (FX / 2);

    let x0 = 2 * FX + sx / 2 + inset;
    let x1 = 22 * FX - sx / 2 - inset;
    let y0 = 2 * FX + sy / 2;
    let y1 = 22 * FX - sy / 2;
    let xm = (x0 + x1) / 2;
    let ym = (y0 + y1) / 2;
    let stem = 2 * FX + ((g as i32 & 3) * (FX / 4));

    match g % 4 {
        0 => {
            // Outer rounded bowl (4 quadratic Beziers) + inner counter hole + serif bar.
            r.quad((xm, y0), (x1, y0), (x1, ym));
            r.quad((x1, ym), (x1, y1), (xm, y1));
            r.quad((xm, y1), (x0, y1), (x0, ym));
            r.quad((x0, ym), (x0, y0), (xm, y0));

            let ix0 = x0 + stem;
            let ix1 = x1 - stem;
            let iy0 = y0 + stem;
            let iy1 = y1 - stem;
            r.quad((xm, iy0), (ix0, iy0), (ix0, ym));
            r.quad((ix0, ym), (ix0, iy1), (xm, iy1));
            r.quad((xm, iy1), (ix1, iy1), (ix1, ym));
            r.quad((ix1, ym), (ix1, iy0), (xm, iy0));

            // Diagonal tail/serif accent.
            r.line(xm, ym, x1, y1);
            r.line(x1, y1, x1 - stem, y1);
            r.line(x1 - stem, y1, xm - stem / 2, ym + stem / 2);
            r.line(xm - stem / 2, ym + stem / 2, xm, ym);
        }
        1 => {
            // Stem + cubic shoulder bowl + horizontal crossbar.
            r.line(x0, y0, x0 + stem, y0);
            r.line(x0 + stem, y0, x0 + stem, y1);
            r.line(x0 + stem, y1, x0, y1);
            r.line(x0, y1, x0, y0);

            r.cubic((x0 + stem, y0), (x1, y0), (x1, ym), (x0 + stem, ym));
            r.cubic((x0 + stem, ym), (x1, ym), (x1, y1), (x0 + stem, y1));
            r.line(x0 + stem, y1, x0 + stem, y0);

            let bar_t = ym - FX / 2;
            let bar_b = ym + FX / 2;
            r.line(x0 + stem, bar_t, x1 - stem / 2, bar_t);
            r.line(x1 - stem / 2, bar_t, x1 - stem / 2, bar_b);
            r.line(x1 - stem / 2, bar_b, x0 + stem, bar_b);
            r.line(x0 + stem, bar_b, x0 + stem, bar_t);
        }
        2 => {
            // Double-arc S/g contour combining cubics, quads, and closing lines.
            r.cubic((x1, y0 + FX), (x1, y0), (x0, y0), (x0, ym - FX));
            r.cubic((x0, ym - FX), (x0, ym + FX), (x1, ym - FX), (x1, y1 - FX));
            r.quad((x1, y1 - FX), (x1, y1), (xm, y1));
            r.quad((xm, y1), (x0, y1), (x0, y1 - stem));
            r.line(x0, y1 - stem, x0 + stem, y1 - stem);
            r.quad((x0 + stem, y1 - stem), (x1 - stem, y1 - stem), (x1 - stem, ym + FX));
            r.cubic((x1 - stem, ym + FX), (x1 - stem, ym - FX), (x0 + stem, ym + FX), (x0 + stem, y0 + stem));
            r.quad((x0 + stem, y0 + stem), (x1 - stem, y0 + stem), (x1, y0 + FX));
        }
        _ => {
            // Angular diagonal glyph (A/M/W/K style) with inner counter triangle.
            r.line(xm, y0, x1, y1);
            r.line(x1, y1, x1 - stem, y1);
            r.line(x1 - stem, y1, xm, y0 + stem * 2);
            r.line(xm, y0 + stem * 2, x0 + stem, y1);
            r.line(x0 + stem, y1, x0, y1);
            r.line(x0, y1, xm, y0);

            let cy = ym + FX;
            r.line(x0 + stem, cy, x1 - stem, cy);
            r.line(x1 - stem, cy, x1 - stem, cy + stem / 2);
            r.line(x1 - stem, cy + stem / 2, x0 + stem, cy + stem / 2);
            r.line(x0 + stem, cy + stem / 2, x0 + stem, cy);

            r.quad((x0, y0 + FX), (xm, y0), (x1, y0 + FX));
            r.quad((x1, y0 + FX), (xm, y0 + stem), (x0, y0 + FX));
        }
    }
}

fn raster_ascii_sweep(acc: &mut [i32], out: &mut [u8]) -> u64 {
    let mut checksum: u64 = 0;
    for g in 0..GLYPH_COUNT {
        let mut r = Raster::new(GLYPH_W, GLYPH_H, acc).expect("scratch too small");
        rasterize_glyph_outline(g, &mut r);
        r.finish(out);
        stem_darken_coverage(GLYPH_W, GLYPH_H, out, 18);
        let probe = (g * 29 + 13) % out.len();
        checksum = checksum.wrapping_add(out[probe] as u64 + out[out.len() / 2] as u64);
    }
    checksum
}

fn build_rust_buffer(target_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(target_bytes + 512);
    let mut idx = 0usize;
    let mut placed_early = false;
    let mut placed_late = false;
    let mut next_anchor = 256 * 1024usize;

    while buf.len() < target_bytes {
        if !placed_early && buf.len() >= 16 * 1024 {
            buf.extend_from_slice(
                b"// Early boot marker for wrap-forward test\npub fn bootstrap_kernel_entry_early(seed: u64) -> Result<u64, Error> { Ok(seed ^ 0x55aa) }\n",
            );
            placed_early = true;
        }
        if buf.len() >= next_anchor {
            buf.extend_from_slice(
                format!(
                    "let dispatch_frame_anchor = compute_checksum_token({idx}); // anchor @{next_anchor}\n"
                )
                .as_bytes(),
            );
            next_anchor += 256 * 1024;
        }
        if !placed_late && buf.len() >= target_bytes.saturating_sub(24 * 1024) {
            buf.extend_from_slice(
                b"// Late tail marker for wrap-backward test\npub fn finalize_shutdown_tail_marker(code: usize) -> bool { code == 0 }\n",
            );
            placed_late = true;
        }

        let block = match idx % 6 {
            0 => format!(
                "#[inline]\npub fn process_tile_{idx}(dst: &mut [u32], src: &[u32], width: usize) -> Result<usize, Error> {{\n    if width == 0 {{ return Err(Error::TooLarge); }}\n    let mut acc = 0u64;\n    for &px in src.iter().take(width) {{ acc = acc.wrapping_add((px >> 24) as u64); }}\n    dst[0] = (acc & 0xffff_ffff) as u32;\n    Ok(width)\n}}\n"
            ),
            1 => format!(
                "/// Glyph cache entry #{idx} storing packed coverage and advance width.\n#[derive(Clone, Copy, Debug, PartialEq, Eq)]\npub struct GlyphSlot{idx} {{\n    pub glyph_id: u16,\n    pub advance_px: i16,\n    pub coverage_len: usize,\n}}\n"
            ),
            2 => format!(
                "fn blend_scanline_{idx}(row: &mut [u8], alpha: u8, bias: u32) -> u32 {{\n    let mut sum = bias;\n    for px in row.iter_mut() {{\n        let v = (*px as u32 * alpha as u32 + 127) / 255;\n        *px = v as u8;\n        sum = sum.wrapping_add(v);\n    }}\n    sum\n}}\n"
            ),
            3 => format!(
                "/* Nested /* block comment */ for lexer stress #{idx} */\nfn format_status_{idx}(tag: &str) -> &'static str {{\n    match tag {{\n        \"ready\" | \"warm\" => \"ok: \\\"pixel-glyph\\\"\",\n        _ => \"idle\",\n    }}\n}}\n"
            ),
            4 => format!(
                "fn search_window_{idx}(hay: &[u8], cursor: usize) -> Option<(usize, usize)> {{\n    let limit = hay.len().min(cursor + 128);\n    if limit <= cursor {{ return None; }}\n    Some((cursor, limit))\n}}\n"
            ),
            _ => format!(
                "const LUT_SCALE_{idx}: [u16; 8] = [0, 36, 73, 109, 146, 182, 219, 255];\n// Line comment with numbers 0xdead_beef 3.14159 and 'x' lifetime 'a\nfn apply_gamma_{idx}<'a>(data: &'a [u8]) -> usize {{ data.len() }}\n"
            ),
        };
        buf.extend_from_slice(block.as_bytes());
        idx += 1;
    }
    buf.truncate(target_bytes);
    buf
}

fn build_highlight_lines(count: usize) -> Vec<Vec<u8>> {
    let mut lines = Vec::with_capacity(count);
    for i in 0..count {
        let line = match i % 16 {
            0 => format!("#[derive(Clone, Copy, Debug, PartialEq, Eq)] // attr #{i}"),
            1 => format!("pub struct AtlasBucket{i}<'a> {{ pub data: &'a [u8], pub count: usize, pub active: bool }}"),
            2 => format!("impl<'a> AtlasBucket{i}<'a> {{"),
            3 => format!("    pub fn render_glyph(&self, size: u32, gamma: f64) -> Result<Vec<u8>, Option<usize>> {{"),
            4 => format!("        let mut acc: u64 = 0xcbf29ce484222325u64 + {i}; // FNV-1a seed"),
            5 => format!("        let ratio: f64 = 3.14159 * (size as f64) / 256.0;"),
            6 => format!("        let label = \"glyph \\\"#{i}\\\" path\\\\cache\\\\slot\";"),
            7 => format!("        let ch: char = if size > 16 {{ 'A' }} else {{ '\\n' }};"),
            8 => format!("        /* multi-line block comment start for line {i}"),
            9 => format!("           nested /* inner comment {i} */ still inside block comment"),
            10 => format!("           closing block comment */ let done = true;"),
            11 => format!("        if !self.active || self.data.is_empty() {{ return Err(None); }}"),
            12 => format!("        let msg = format!(\"bucket={{}} ch={{}} ratio={{:.2}}\", {i}, ch, ratio);"),
            13 => format!("        match self.count {{ 0 => Ok(Vec::new()), n if n >= 64 => Ok(msg.into_bytes()), _ => Err(Some(n)) }}"),
            14 => format!("    }} // end render_glyph {i}"),
            _ => format!("}} // end impl AtlasBucket{i}"),
        };
        lines.push(line.into_bytes());
    }
    lines
}

fn main() {
    pin_high_qos();
    let clock_source = if thread_cpu_ns().is_some() {
        "thread_cputime_ns"
    } else {
        "wall_instant_ns"
    };
    let iters: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(7);

    // Build shared deterministic Rust-like buffer (2 MiB) & 512 KiB prefix
    let buf_2m = build_rust_buffer(FIND_NEXT_BYTES);
    let buf_512k = &buf_2m[..FIND_ALL_BYTES];

    let exact = Options { ignore_case: false, whole_word: false };
    let whole = Options { ignore_case: false, whole_word: true };
    let icase = Options { ignore_case: true, whole_word: false };

    // 4. textedit_find_next_us (mix of near, mid, case-insensitive, and wrap hits)
    let next_queries: &[(&[u8], usize, bool, Options)] = &[
        (b"return Err", 4_096, false, exact),
        (b"pub fn ", 1_048_576, true, exact),
        (b"dispatch_frame_anchor", 200_000, false, exact),
        (b"Result", 750_000, false, whole),
        (b"COMPUTE_CHECKSUM_TOKEN", 500_000, false, icase),
        (b"DISPATCH_FRAME_ANCHOR", 1_500_000, true, icase),
        (b"bootstrap_kernel_entry_early", 1_900_000, false, exact),
        (b"finalize_shutdown_tail_marker", 1_024, true, whole),
    ];
    let mut find_next_hits = 0usize;
    for &(needle, from, back, opts) in next_queries {
        let hit = find::next(&buf_2m, needle, from, back, opts);
        assert!(hit.is_some(), "expected find::next hit for {:?}", core::str::from_utf8(needle));
        find_next_hits += 1;
    }
    black_box(find_next_hits);

    let mut find_next_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Timer::start();
        let mut acc_pos = 0usize;
        for &(needle, from, back, opts) in next_queries {
            if let Some((a, b)) = find::next(
                black_box(buf_2m.as_slice()),
                black_box(needle),
                black_box(from),
                black_box(back),
                black_box(opts),
            ) {
                acc_pos = acc_pos.wrapping_add(a ^ b);
            }
        }
        let us = t0.elapsed_ns() / 1_000.0;
        black_box(acc_pos);
        find_next_samples.push(us);
    }

    // 5. textedit_find_all_us (512 KiB buffer across 4 realistic modes)
    let all_queries: &[(&[u8], Options)] = &[
        (b"pub fn ", exact),
        (b"Result", whole),
        (b"COMPUTE_CHECKSUM", icase),
        (b"dispatch_frame_anchor", exact),
    ];
    let mut find_all_hits = 0usize;
    for &(needle, opts) in all_queries {
        find_all_hits += find::all(buf_512k, needle, opts).len();
    }
    assert!(find_all_hits > 100, "expected substantial find::all matches");
    black_box(find_all_hits);

    let mut find_all_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Timer::start();
        let mut total = 0usize;
        for &(needle, opts) in all_queries {
            let hits = find::all(black_box(buf_512k), black_box(needle), black_box(opts));
            total += hits.len();
        }
        let us = t0.elapsed_ns() / 1_000.0;
        black_box(total);
        find_all_samples.push(us);
    }

    // 6. textedit_highlight_us (2,000 realistic Rust code lines)
    let hl_lines = build_highlight_lines(HIGHLIGHT_LINES);
    let mut highlight_spans = 0usize;
    {
        let mut st = State::default();
        for line in &hl_lines {
            let (spans, next_st) = highlight::line(Lang::Rust, line, st);
            highlight_spans += spans.len();
            st = next_st;
        }
        black_box(st);
    }
    assert!(highlight_spans > 10_000, "expected rich syntax highlighting spans");

    let mut hl_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Timer::start();
        let mut st = State::default();
        let mut span_total = 0usize;
        for line in &hl_lines {
            let (spans, next_st) = highlight::line(Lang::Rust, black_box(line.as_slice()), st);
            span_total += spans.len();
            st = next_st;
        }
        let us = t0.elapsed_ns() / 1_000.0;
        black_box((span_total, st));
        hl_samples.push(us);
    }

    // 3. font_raster_ascii_us (zero-alloc stack scratch + output; run after the
    //    textedit workloads once the thread is fully promoted to a P-core, with
    //    8 sweeps/iter divided back to per-sweep us for sub-ms timer stability).
    const FONT_SWEEPS: usize = 8;
    let mut acc = [0i32; scratch_len(GLYPH_W, GLYPH_H)];
    let mut out = [0u8; GLYPH_W * GLYPH_H];
    let mut warm_raster = 0u64;
    for _ in 0..4 {
        warm_raster = raster_ascii_sweep(&mut acc, &mut out);
        black_box(warm_raster);
    }
    assert!(warm_raster > 0, "font raster sweep produced zero coverage");

    let mut font_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Timer::start();
        let mut sum = 0u64;
        for _ in 0..FONT_SWEEPS {
            sum = sum.wrapping_add(raster_ascii_sweep(black_box(&mut acc), black_box(&mut out)));
        }
        let us = t0.elapsed_ns() / ((FONT_SWEEPS as f64) * 1_000.0);
        black_box(sum);
        font_samples.push(us);
    }

    let metrics = [
        ("font_raster_ascii_us", "us", &font_samples),
        ("textedit_find_next_us", "us", &find_next_samples),
        ("textedit_find_all_us", "us", &find_all_samples),
        ("textedit_highlight_us", "us", &hl_samples),
    ];

    println!("{{");
    println!("  \"clock_source\": \"{clock_source}\",");
    println!("  \"corpus\": {{");
    println!("    \"font_glyphs\": {GLYPH_COUNT},");
    println!("    \"font_glyph_size\": \"{GLYPH_W}x{GLYPH_H}\",");
    println!("    \"font_coverage_checksum\": {warm_raster},");
    println!("    \"find_next_bytes\": {},", buf_2m.len());
    println!("    \"find_next_queries\": {},", next_queries.len());
    println!("    \"find_next_hits\": {find_next_hits},");
    println!("    \"find_all_bytes\": {},", buf_512k.len());
    println!("    \"find_all_queries\": {},", all_queries.len());
    println!("    \"find_all_hits\": {find_all_hits},");
    println!("    \"highlight_lines\": {},", hl_lines.len());
    println!("    \"highlight_spans\": {highlight_spans}");
    println!("  }},");
    println!("  \"metrics\": {{");
    for (idx, (name, unit, samples)) in metrics.iter().enumerate() {
        let (min, mean, p50, p99) = summarize(samples);
        let comma = if idx + 1 < metrics.len() { "," } else { "" };
        println!(
            "    \"{name}\": {{\"unit\": \"{unit}\", \"iters\": {iters}, \"min\": {min:.3}, \"mean\": {mean:.3}, \"p50\": {p50:.3}, \"p99\": {p99:.3}, \"samples\": {}}}{comma}",
            fmt_samples(samples)
        );
    }
    println!("  }}");
    println!("}}");
}
"""
)


class BenchError(RuntimeError):
    """Raised on fail-closed validation, compilation, or runtime benchmark errors."""


def normalized_arch() -> str:
    m = platform.machine().lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    if m in ("x86_64", "amd64", "x64"):
        return "x86_64"
    return m or "unknown"


def host_caveat() -> str:
    return f"host-{normalized_arch()}, not bare-metal x17"


def detect_repo_root(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_dir():
            raise BenchError(f"--repo path does not exist or is not a directory: {p}")
        return p
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return Path(out).resolve()
    except (OSError, subprocess.CalledProcessError):
        pass
    return Path(__file__).resolve().parents[1]


def git_info(repo: Path) -> dict[str, Any]:
    def _git(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo), *args],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    commit = _git("rev-parse", "--short=12", "HEAD") or "unknown"
    branch = _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    dirty = bool(_git("status", "--porcelain"))
    return {
        "path": str(repo),
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
    }


def rustc_version() -> str:
    try:
        return subprocess.check_output(
            ["rustc", "--version"],
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise BenchError(f"rustc is not available on PATH: {exc}") from exc


def _run_tool(cmd: list[str], label: str, *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    except OSError as exc:
        raise BenchError(f"Failed invoking {label}: {exc}") from exc
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise BenchError(f"{label} failed (exit {proc.returncode}):\n{msg}")
    return proc


def _compile_sex_image_harness(repo: Path, tmp: Path) -> Path:
    sex_image_dir = repo / "crates" / "sex-image"
    if not (sex_image_dir / "Cargo.toml").is_file():
        raise BenchError(f"Missing sex-image crate manifest: {sex_image_dir / 'Cargo.toml'}")

    crate_dir = tmp / "img_harness"
    src_dir = crate_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    # Optimize sex-image and the benchmark binary at opt-level = 3 while keeping
    # unused image-codec dependencies (zune-*, image-webp) at opt-level = 0 for
    # fast clean builds without skipping real crate compilation.
    cargo_toml = (
        '[package]\n'
        'name = "pgv-img-harness"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n\n'
        '[dependencies]\n'
        f'sex-image = {{ path = {json.dumps(str(sex_image_dir))} }}\n\n'
        '[profile.release]\n'
        'opt-level = 3\n'
        'debug = false\n\n'
        '[profile.release.package."*"]\n'
        'opt-level = 0\n\n'
        '[profile.release.package.sex-image]\n'
        'opt-level = 3\n'
    )
    (crate_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    (src_dir / "main.rs").write_text(IMG_HARNESS_RS, encoding="utf-8")

    lockfile = repo / "Cargo.lock"
    if lockfile.is_file():
        shutil.copy2(lockfile, crate_dir / "Cargo.lock")

    target_dir = tmp / "cargo_target"
    env = dict(os.environ)
    env["CARGO_INCREMENTAL"] = "0"
    _run_tool(
        [
            "cargo",
            "build",
            "--release",
            "--offline",
            "--quiet",
            "--manifest-path",
            str(crate_dir / "Cargo.toml"),
            "--target-dir",
            str(target_dir),
        ],
        "cargo build (sex-image harness)",
        env=env,
    )
    bin_name = "pgv-img-harness.exe" if os.name == "nt" else "pgv-img-harness"
    bin_path = target_dir / "release" / bin_name
    if not bin_path.is_file():
        raise BenchError(f"Expected compiled sex-image harness binary missing: {bin_path}")
    return bin_path


def _compile_sex_font_raster(repo: Path, tmp: Path) -> Path:
    src = repo / "crates" / "sex-font" / "src" / "raster.rs"
    if not src.is_file():
        raise BenchError(f"Missing sex-font raster source: {src}")
    out = tmp / "libsex_font_raster.rlib"
    _run_tool(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "-A",
            "warnings",
            "--crate-type=lib",
            "--crate-name=sex_font_raster",
            str(src),
            "-o",
            str(out),
        ],
        "rustc (sex_font_raster)",
    )
    return out


def _compile_sex_textedit(repo: Path, tmp: Path) -> Path:
    spell_src = repo / "crates" / "sex-spell" / "src" / "lib.rs"
    text_src = repo / "crates" / "sex-textedit" / "src" / "lib.rs"
    if not spell_src.is_file():
        raise BenchError(f"Missing sex-spell crate entry point: {spell_src}")
    if not text_src.is_file():
        raise BenchError(f"Missing sex-textedit crate entry point: {text_src}")

    spell_rlib = tmp / "libsex_spell.rlib"
    # find::* and highlight::* never invoke sex_spell; opt-level=0 avoids spending
    # ~7s optimizing the static dictionary while keeping sex_textedit at full -O.
    _run_tool(
        [
            "rustc",
            "--edition=2021",
            "-C",
            "opt-level=0",
            "-A",
            "warnings",
            "--crate-type=lib",
            "--crate-name=sex_spell",
            str(spell_src),
            "-o",
            str(spell_rlib),
        ],
        "rustc (sex_spell)",
    )

    text_rlib = tmp / "libsex_textedit.rlib"
    _run_tool(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "-A",
            "warnings",
            "--crate-type=lib",
            "--crate-name=sex_textedit",
            "--extern",
            f"sex_spell={spell_rlib}",
            "-L",
            f"dependency={tmp}",
            str(text_src),
            "-o",
            str(text_rlib),
        ],
        "rustc (sex_textedit)",
    )
    return text_rlib


def _compile_font_text_harness(repo: Path, tmp: Path) -> Path:
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_font = pool.submit(_compile_sex_font_raster, repo, tmp)
        f_text = pool.submit(_compile_sex_textedit, repo, tmp)
        font_rlib = f_font.result()
        text_rlib = f_text.result()

    src = tmp / "font_text_harness.rs"
    bin_path = tmp / "font_text_harness"
    src.write_text(FONT_TEXT_HARNESS_RS, encoding="utf-8")
    _run_tool(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "-A",
            "warnings",
            "--extern",
            f"sex_font_raster={font_rlib}",
            "--extern",
            f"sex_textedit={text_rlib}",
            "-L",
            f"dependency={tmp}",
            str(src),
            "-o",
            str(bin_path),
        ],
        "rustc (font_text_harness)",
    )
    return bin_path


def _parse_harness_json(stdout: str, label: str) -> dict[str, Any]:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise BenchError(f"{label} emitted invalid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("metrics"), dict):
        raise BenchError(f"{label} output missing 'metrics' object")
    return data


def run_benchmark(repo: Path, iters: int) -> dict[str, Any]:
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise BenchError(f"--iters must be an integer >= 1, got {iters!r}")

    rustc_ver = rustc_version()
    caveat = host_caveat()
    repo_meta = git_info(repo)

    tmp_dir = Path(tempfile.mkdtemp(prefix="pixel-glyph-bench-"))
    try:
        # Compile sex-image harness and font+textedit harness concurrently.
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_img = pool.submit(_compile_sex_image_harness, repo, tmp_dir)
            f_ft = pool.submit(_compile_font_text_harness, repo, tmp_dir)
            img_bin = f_img.result()
            ft_bin = f_ft.result()

        # Execute sequentially to avoid cross-process CPU/cache contention.
        img_proc = _run_tool([str(img_bin), str(iters)], "pgv-img-harness")
        ft_proc = _run_tool([str(ft_bin), str(iters)], "font_text_harness")

        img_raw = _parse_harness_json(img_proc.stdout, "pgv-img-harness")
        ft_raw = _parse_harness_json(ft_proc.stdout, "font_text_harness")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    merged_metrics: dict[str, Any] = {}
    merged_metrics.update(img_raw["metrics"])
    merged_metrics.update(ft_raw["metrics"])

    merged_corpus: dict[str, Any] = {}
    if isinstance(img_raw.get("corpus"), dict):
        merged_corpus.update(img_raw["corpus"])
    if isinstance(ft_raw.get("corpus"), dict):
        merged_corpus.update(ft_raw["corpus"])

    metrics_out: dict[str, Any] = {}
    for spec in METRIC_SPECS:
        key = spec["key"]
        entry = merged_metrics.get(key)
        if not isinstance(entry, dict):
            raise BenchError(f"Benchmark harness output missing metric '{key}'")
        metrics_out[key] = {
            "unit": spec["unit"],
            "direction": spec["direction"],
            "iters": int(entry["iters"]),
            "min": round(float(entry["min"]), 3),
            "mean": round(float(entry["mean"]), 3),
            "p50": round(float(entry["p50"]), 3),
            "p99": round(float(entry["p99"]), 3),
            "samples": [round(float(x), 3) for x in entry.get("samples", [])],
            "host_caveat": caveat,
        }

    clock_img = img_raw.get("clock_source", "wall_instant_ns")
    clock_ft = ft_raw.get("clock_source", "wall_instant_ns")
    clock_source = clock_img if clock_img == clock_ft else f"{clock_img}/{clock_ft}"

    report = {
        "schema_version": SCHEMA_VERSION,
        "tool": "pixel_glyph_bench",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo": repo_meta,
        "environment": {
            "arch": normalized_arch(),
            "os": platform.system(),
            "host_caveat": caveat,
            "clock_source": clock_source,
            "rustc_version": rustc_ver,
        },
        "corpus": merged_corpus,
        "metrics": metrics_out,
    }
    validate_report(report)
    return report


def _is_valid_positive_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    f = float(val)
    return math.isfinite(f) and f > 0.0


def validate_report(payload: Any, label: str = "report") -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise BenchError(f"Malformed {label}: top-level JSON value must be an object")
    sv = payload.get("schema_version")
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        raise BenchError(
            f"Malformed {label}: unsupported or missing schema_version "
            f"(expected {SCHEMA_VERSION}, got {sv!r})"
        )
    for section in ("repo", "environment", "corpus"):
        if section in payload and not isinstance(payload[section], dict):
            raise BenchError(
                f"Malformed {label}: '{section}' must be an object, got {type(payload[section]).__name__}"
            )
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise BenchError(f"Malformed {label}: missing 'metrics' object")

    for key in METRIC_KEYS:
        m = metrics.get(key)
        if not isinstance(m, dict):
            raise BenchError(f"Malformed {label}: missing required metric '{key}'")
        for stat in ("min", "p50", "p99"):
            if not _is_valid_positive_number(m.get(stat)):
                raise BenchError(
                    f"Malformed {label}: metric '{key}.{stat}' must be a finite positive number, "
                    f"got {m.get(stat)!r}"
                )
        v_min, v_p50, v_p99 = float(m["min"]), float(m["p50"]), float(m["p99"])
        if v_min > v_p50 or v_p50 > v_p99:
            raise BenchError(
                f"Malformed {label}: metric '{key}' violates min <= p50 <= p99 "
                f"({v_min} / {v_p50} / {v_p99})"
            )
        iters = m.get("iters")
        if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
            raise BenchError(
                f"Malformed {label}: metric '{key}.iters' must be an int >= 1, got {iters!r}"
            )
        caveat = m.get("host_caveat")
        if not isinstance(caveat, str) or not caveat.strip():
            raise BenchError(f"Malformed {label}: metric '{key}.host_caveat' must be a non-empty string")
    return payload


def load_report(path: Path, label: str = "baseline") -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BenchError(f"Unable to read {label} file '{path}': {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BenchError(f"Invalid JSON in {label} file '{path}': {exc}") from exc
    return validate_report(data, label=label)


def compare_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
) -> dict[str, Any]:
    validate_report(baseline, label="baseline")
    validate_report(current, label="current")
    if isinstance(max_regression_pct, bool) or not isinstance(max_regression_pct, (int, float)):
        raise BenchError(f"--max-regression-pct must be a number >= 0, got {max_regression_pct!r}")
    if not math.isfinite(max_regression_pct) or max_regression_pct < 0.0:
        raise BenchError(f"--max-regression-pct must be finite and >= 0, got {max_regression_pct}")

    rows: list[dict[str, Any]] = []
    regressed: list[str] = []
    raw_speedups: list[float] = []

    for spec in METRIC_SPECS:
        key = spec["key"]
        b = baseline["metrics"][key]
        c = current["metrics"][key]
        before_p50 = float(b["p50"])
        after_p50 = float(c["p50"])
        before_min = float(b["min"])
        after_min = float(c["min"])
        before_p99 = float(b["p99"])
        after_p99 = float(c["p99"])

        # All metrics are lower_is_better latency values.
        delta_pct = ((after_p50 - before_p50) / before_p50) * 100.0
        speedup = before_p50 / after_p50
        raw_speedups.append(speedup)

        if delta_pct > max_regression_pct:
            status = "REGRESSION"
            regressed.append(key)
        elif delta_pct <= -5.0:
            status = "FASTER"
        else:
            status = "OK"

        rows.append(
            {
                "metric": key,
                "label": spec["label"],
                "unit": spec["unit"],
                "before_p50": round(before_p50, 3),
                "after_p50": round(after_p50, 3),
                "before_min": round(before_min, 3),
                "after_min": round(after_min, 3),
                "before_p99": round(before_p99, 3),
                "after_p99": round(after_p99, 3),
                "delta_pct": round(delta_pct, 2),
                "speedup": round(speedup, 3),
                "status": status,
            }
        )

    geomean_speedup = math.exp(
        sum(math.log(s) for s in raw_speedups) / float(len(raw_speedups))
    )

    return {
        "passed": len(regressed) == 0,
        "max_regression_pct": float(max_regression_pct),
        "regressed_metrics": regressed,
        "geomean_speedup": round(geomean_speedup, 3),
        "baseline_repo": baseline.get("repo", {}),
        "current_repo": current.get("repo", {}),
        "host_caveat": current.get("environment", {}).get("host_caveat", host_caveat()),
        "rows": rows,
    }


def _fmt_val(val: float, unit: str) -> str:
    if unit == "us" and val >= 1000.0:
        return f"{val:,.1f} us ({val / 1000.0:.2f} ms)"
    if val >= 100.0:
        return f"{val:,.1f} {unit}"
    return f"{val:.2f} {unit}"


def format_single_table(report: dict[str, Any]) -> str:
    repo = report.get("repo", {})
    env = report.get("environment", {})
    corpus = report.get("corpus", {})
    lines = [
        f"Pixel, Glyph & Editor Corpus Benchmark ({env.get('host_caveat', host_caveat())})",
        f"Repo: {repo.get('git_branch', 'unknown')} @ {repo.get('git_commit', 'unknown')} "
        f"| Corpus: {corpus.get('image_src', '?')}->{corpus.get('image_fit', '?')} image, "
        f"{corpus.get('font_glyphs', '?')} glyphs ({corpus.get('font_glyph_size', '?')}), "
        f"{corpus.get('find_next_bytes', '?')}B find::next, {corpus.get('highlight_lines', '?')} Rust lines",
        "",
        "| Metric | Min | p50 (Median) | p99 | Iters |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for spec in METRIC_SPECS:
        key = spec["key"]
        m = report["metrics"][key]
        u = spec["unit"]
        lines.append(
            f"| `{key}` | {_fmt_val(m['min'], u)} | {_fmt_val(m['p50'], u)} | "
            f"{_fmt_val(m['p99'], u)} | {m['iters']} |"
        )
    return "\n".join(lines)


def format_comparison_table(comp: dict[str, Any]) -> str:
    b_repo = comp.get("baseline_repo", {})
    c_repo = comp.get("current_repo", {})
    lines = [
        f"Pixel, Glyph & Editor Comparison ({comp['host_caveat']})",
        f"Baseline: {b_repo.get('git_branch', '?')} @ {b_repo.get('git_commit', '?')} "
        f"-> Current: {c_repo.get('git_branch', '?')} @ {c_repo.get('git_commit', '?')} "
        f"| Gate: max regression <= +{comp['max_regression_pct']:.1f}%",
        "",
        "| Metric | Before (p50) | After (p50) | Delta | Speedup | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in comp["rows"]:
        u = r["unit"]
        sign = "+" if r["delta_pct"] > 0 else ""
        lines.append(
            f"| `{r['metric']}` | {_fmt_val(r['before_p50'], u)} | {_fmt_val(r['after_p50'], u)} | "
            f"{sign}{r['delta_pct']:.1f}% | {r['speedup']:.2f}x | {r['status']} |"
        )
    verdict = "PASS" if comp["passed"] else f"FAIL ({', '.join(comp['regressed_metrics'])})"
    lines.append("")
    lines.append(
        f"Summary: geometric mean speedup = {comp['geomean_speedup']:.2f}x | Regression gate: {verdict}"
    )
    return "\n".join(lines)


def _xe(text: Any) -> str:
    """XML-escape text and quotes for safe SVG element & attribute interpolation."""
    return xml_escape(str(text), {'"': "&quot;", "'": "&apos;"})


def render_svg(
    current: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    comparison: dict[str, Any] | None = None,
) -> str:
    """Render a self-contained dark-theme horizontal bar/delta SVG chart."""
    validate_report(current, label="current")
    if baseline is not None and comparison is None:
        comparison = compare_reports(baseline, current)

    width = 980
    header_h = 84
    row_h = 74 if comparison is not None else 58
    footer_h = 46
    height = header_h + row_h * len(METRIC_SPECS) + footer_h

    bar_x = 320
    bar_max_w = 430
    label_x = 24
    right_col_x = bar_x + bar_max_w + 18

    c_repo = current.get("repo", {})
    caveat = current.get("environment", {}).get("host_caveat", host_caveat())
    corpus = current.get("corpus", {})

    if comparison is not None:
        b_repo = comparison.get("baseline_repo", {})
        title = "Pixel, Glyph & Editor Benchmark: Baseline vs Current"
        subtitle = (
            f"{b_repo.get('git_branch', 'baseline')}@{b_repo.get('git_commit', '?')} -> "
            f"{c_repo.get('git_branch', 'current')}@{c_repo.get('git_commit', '?')} "
            f"| Geomean: {comparison['geomean_speedup']:.2f}x "
            f"| Gate: {'PASS' if comparison['passed'] else 'FAIL'}"
        )
    else:
        title = "Pixel, Glyph & Editor Benchmark Baseline"
        subtitle = (
            f"{c_repo.get('git_branch', 'repo')} @ {c_repo.get('git_commit', 'unknown')} "
            f"| {corpus.get('image_src', '?')}->{corpus.get('image_fit', '?')}, "
            f"{corpus.get('font_glyphs', '?')} glyphs, {corpus.get('highlight_lines', '?')} Rust lines"
        )

    parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{_xe(title)}">'
        ),
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#0d1117"/>',
        '      <stop offset="100%" stop-color="#111827"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="url(#bgGrad)" stroke="#30363d" stroke-width="1"/>',
        f'  <text x="{label_x}" y="34" fill="#f0f6fc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="18" font-weight="700">{_xe(title)}</text>',
        f'  <text x="{label_x}" y="56" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">{_xe(subtitle)}</text>',
    ]

    if comparison is not None:
        parts.extend(
            [
                f'  <rect x="{width - 300}" y="22" width="12" height="10" rx="2" fill="#484f58"/>',
                f'  <text x="{width - 282}" y="31" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">Baseline p50</text>',
                f'  <rect x="{width - 175}" y="22" width="12" height="10" rx="2" fill="#3fb950"/>',
                f'  <text x="{width - 157}" y="31" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">Current (faster/ok)</text>',
            ]
        )
    else:
        parts.extend(
            [
                f'  <rect x="{width - 185}" y="22" width="12" height="10" rx="2" fill="#58a6ff"/>',
                f'  <text x="{width - 167}" y="31" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">p50 Latency (lower=better)</text>',
            ]
        )

    parts.append(
        f'  <line x1="{label_x}" y1="{header_h - 10}" x2="{width - label_x}" y2="{header_h - 10}" stroke="#21262d" stroke-width="1"/>'
    )

    if comparison is not None:
        for idx, row in enumerate(comparison["rows"]):
            y = header_h + idx * row_h
            before = row["before_p50"]
            after = row["after_p50"]
            denom = max(before, after, 1e-9)
            bw = max(4.0, (before / denom) * bar_max_w)
            aw = max(4.0, (after / denom) * bar_max_w)

            if row["status"] == "REGRESSION":
                bar_color = "#f85149"
                badge_bg = "#3d1619"
                badge_fg = "#ff7b72"
            elif row["status"] == "FASTER":
                bar_color = "#3fb950"
                badge_bg = "#122b1d"
                badge_fg = "#56d364"
            else:
                bar_color = "#58a6ff"
                badge_bg = "#13233a"
                badge_fg = "#79c0ff"

            u = row["unit"]
            sign = "+" if row["delta_pct"] > 0 else ""
            delta_txt = f"{row['speedup']:.2f}x ({sign}{row['delta_pct']:.1f}%)"
            before_txt = _fmt_val(before, u)
            after_txt = _fmt_val(after, u)

            # High-contrast short-bar placement: move label outside to the right
            # in light ink when the bar is too narrow to hold the text cleanly.
            before_needed_w = max(140.0, len(before_txt) * 6.5 + 14.0)
            after_needed_w = max(140.0, len(after_txt) * 6.5 + 14.0)
            before_lbl_x = bar_x + bw + 6.0 if bw < before_needed_w else bar_x + 6.0
            if aw < after_needed_w:
                after_lbl_x = bar_x + aw + 6.0
                after_lbl_fill = "#e6edf3"
            else:
                after_lbl_x = bar_x + 6.0
                after_lbl_fill = "#0d1117"

            parts.extend(
                [
                    f'  <rect x="16" y="{y}" width="{width - 32}" height="{row_h - 8}" rx="8" fill="#161b22" stroke="#21262d" stroke-width="1"/>',
                    f'  <text x="{label_x + 4}" y="{y + 24}" fill="#f0f6fc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="13" font-weight="700">{_xe(row["metric"])}</text>',
                    f'  <text x="{label_x + 4}" y="{y + 44}" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">{_xe(row["label"])}</text>',
                    f'  <rect x="{bar_x}" y="{y + 13}" width="{bw:.1f}" height="15" rx="3" fill="#484f58"/>',
                    f'  <text x="{before_lbl_x:.1f}" y="{y + 24}" fill="#e6edf3" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">{_xe(before_txt)}</text>',
                    f'  <rect x="{bar_x}" y="{y + 34}" width="{aw:.1f}" height="17" rx="3" fill="{bar_color}"/>',
                    f'  <text x="{after_lbl_x:.1f}" y="{y + 46}" fill="{after_lbl_fill}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10" font-weight="700">{_xe(after_txt)}</text>',
                    f'  <rect x="{right_col_x}" y="{y + 16}" width="184" height="30" rx="6" fill="{badge_bg}" stroke="{bar_color}" stroke-width="1"/>',
                    f'  <text x="{right_col_x + 92}" y="{y + 35}" text-anchor="middle" fill="{badge_fg}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12" font-weight="700">{_xe(delta_txt)}</text>',
                ]
            )
    else:
        for idx, spec in enumerate(METRIC_SPECS):
            key = spec["key"]
            m = current["metrics"][key]
            u = spec["unit"]
            y = header_h + idx * row_h
            denom = max(float(m["p99"]), float(m["p50"]), 1e-9)
            p50_w = max(8.0, min(float(bar_max_w), (float(m["p50"]) / denom) * bar_max_w))
            min_x = bar_x + max(2.0, min(float(bar_max_w), (float(m["min"]) / denom) * bar_max_w))

            parts.extend(
                [
                    f'  <rect x="16" y="{y}" width="{width - 32}" height="{row_h - 8}" rx="8" fill="#161b22" stroke="#21262d" stroke-width="1"/>',
                    f'  <text x="{label_x + 4}" y="{y + 21}" fill="#f0f6fc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="13" font-weight="700">{_xe(key)}</text>',
                    f'  <text x="{label_x + 4}" y="{y + 39}" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">{_xe(spec["label"])}</text>',
                    f'  <rect x="{bar_x}" y="{y + 15}" width="{bar_max_w}" height="18" rx="4" fill="#21262d"/>',
                    f'  <rect x="{bar_x}" y="{y + 15}" width="{p50_w:.1f}" height="18" rx="4" fill="#58a6ff"/>',
                    f'  <line x1="{min_x:.1f}" y1="{y + 13}" x2="{min_x:.1f}" y2="{y + 35}" stroke="#3fb950" stroke-width="2"/>',
                    f'  <text x="{right_col_x}" y="{y + 22}" fill="#e6edf3" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12" font-weight="700">p50: {_xe(_fmt_val(m["p50"], u))}</text>',
                    f'  <text x="{right_col_x}" y="{y + 38}" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">min {_xe(_fmt_val(m["min"], u))} | p99 {_xe(_fmt_val(m["p99"], u))}</text>',
                ]
            )

    footer_y = height - 16
    footer_txt = (
        f"Caveat: {caveat} | Generated {current.get('generated_utc', '')} | "
        f"rustc: {current.get('environment', {}).get('rustc_version', '')}"
    )
    parts.append(
        f'  <text x="{label_x}" y="{footer_y}" fill="#6e7681" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">{_xe(footer_txt)}</text>'
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pixel_glyph_bench.py",
        description="Pixel, glyph, and editor corpus benchmark, regression gate, and SVG generator.",
    )
    p.add_argument(
        "--repo",
        default=None,
        help="Path to SexOS repository or worktree (default: auto-detected git root).",
    )
    p.add_argument(
        "--iters",
        type=int,
        default=None,
        help=f"Measured iterations per metric (default: {DEFAULT_ITERS}; --quick sets {QUICK_ITERS}).",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help=f"Fast smoke mode ({QUICK_ITERS} iterations per metric).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report to stdout.",
    )
    p.add_argument(
        "--out",
        default=None,
        help="Write structured JSON report to this path.",
    )
    p.add_argument(
        "--write-baseline",
        default=None,
        help="Write canonical baseline JSON to this path.",
    )
    p.add_argument(
        "--compare",
        default=None,
        help="Compare against baseline JSON; exits non-zero if any metric regresses past --max-regression-pct.",
    )
    p.add_argument(
        "--max-regression-pct",
        type=float,
        default=DEFAULT_MAX_REGRESSION_PCT,
        help=f"Fail-closed regression threshold percentage (default: {DEFAULT_MAX_REGRESSION_PCT}).",
    )
    p.add_argument(
        "--svg",
        default=None,
        help="Render dark-theme horizontal bar/delta SVG chart to this path.",
    )
    p.add_argument(
        "--from-json",
        default=None,
        help="Load an existing benchmark JSON instead of compiling & running the Rust harnesses.",
    )
    return p


def _write_text(path: Path, content: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise BenchError(f"Unable to write '{path}': {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2

    try:
        if args.iters is not None:
            iters = args.iters
        elif args.quick:
            iters = QUICK_ITERS
        else:
            iters = DEFAULT_ITERS

        if iters < 1:
            raise BenchError(f"--iters must be >= 1, got {iters}")

        if not math.isfinite(args.max_regression_pct) or args.max_regression_pct < 0.0:
            raise BenchError(
                f"--max-regression-pct must be finite and >= 0, got {args.max_regression_pct}"
            )

        baseline: dict[str, Any] | None = None
        if args.compare:
            baseline = load_report(Path(args.compare), label="baseline")

        if args.from_json:
            report = load_report(Path(args.from_json), label="input report")
        else:
            repo = detect_repo_root(args.repo)
            report = run_benchmark(repo=repo, iters=iters)

        comparison: dict[str, Any] | None = None
        if baseline is not None:
            comparison = compare_reports(
                baseline=baseline,
                current=report,
                max_regression_pct=args.max_regression_pct,
            )

        payload_out: dict[str, Any] = dict(report)
        if comparison is not None:
            payload_out["comparison"] = comparison

        if args.write_baseline:
            _write_text(
                Path(args.write_baseline),
                json.dumps(report, indent=2) + "\n",
            )

        if args.out:
            _write_text(
                Path(args.out),
                json.dumps(payload_out, indent=2) + "\n",
            )

        if args.svg:
            svg_xml = render_svg(
                current=report,
                baseline=baseline,
                comparison=comparison,
            )
            _write_text(Path(args.svg), svg_xml)

        if args.json:
            print(json.dumps(payload_out, indent=2))
        elif comparison is not None:
            print(format_comparison_table(comparison))
        else:
            print(format_single_table(report))

        if comparison is not None and not comparison["passed"]:
            return 1
        return 0
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
