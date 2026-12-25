// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive arithmetic proofs, bit-exact rasterization regression tests,
//! and paired `--release` performance benchmarks for `sex-font`.

use std::hint::black_box;
use std::time::Instant;

use sex_font::raster::{div_round, scratch_len, stem_darken_coverage, Raster, FX};

/// Exact reference implementation of `stem_darken_coverage` (original division form).
fn ref_stem_darken_coverage(w: usize, h: usize, out: &mut [u8], strength: u8) {
    if strength == 0 || w == 0 || h == 0 || out.len() < w * h {
        return;
    }
    let s = strength as u32;
    for y in 0..h {
        let row = &mut out[y * w..(y + 1) * w];
        let mut prev_left = 0u8;
        for x in 0..w {
            let v = row[x];
            if v > 0 && v < 255 {
                let right = if x + 1 < w { row[x + 1] } else { 0 };
                let max_h = prev_left.max(right);
                let edge_boost = if max_h > v {
                    ((max_h - v) as u32 * s + 127) / 255
                } else {
                    0
                };
                let core_boost = ((v as u32 * (255 - v as u32) * s) + 32512) / 65025;
                let boost = edge_boost.max(core_boost);
                row[x] = v.saturating_add(boost.min(255) as u8);
            }
            prev_left = v;
        }
    }
}

/// Exact reference implementation of `Raster` (original per-scanline division form).
struct RefRaster<'a> {
    w: usize,
    h: usize,
    acc: &'a mut [i32],
}

impl<'a> RefRaster<'a> {
    const ONE: i32 = 1 << 16;

    fn new(w: usize, h: usize, acc: &'a mut [i32]) -> Option<Self> {
        let acc = acc.get_mut(..scratch_len(w, h))?;
        acc.fill(0);
        Some(Self { w, h, acc })
    }

    fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        if y0 == y1 {
            return;
        }
        let (dir, x0, y0, x1, y1) = if y0 < y1 {
            (1, x0, y0, x1, y1)
        } else {
            (-1, x1, y1, x0, y0)
        };
        let (top, bottom) = (y0.max(0), y1.min(self.h as i32 * FX));
        if top >= bottom {
            return;
        }
        let x_at = |y: i32| x0 + ((x1 - x0) as i64 * (y - y0) as i64 / (y1 - y0) as i64) as i32;
        let mut row = top / FX;
        while row * FX < bottom {
            let (ya, yb) = (top.max(row * FX), bottom.min(row * FX + FX));
            if yb > ya {
                self.clipped_span(row as usize, x_at(ya), x_at(yb), yb - ya, dir);
            }
            row += 1;
        }
    }

    fn clipped_span(&mut self, row: usize, xa: i32, xb: i32, dy: i32, dir: i32) {
        let right_edge = self.w as i32 * FX;
        let sides = if xa <= xb {
            [0, right_edge]
        } else {
            [right_edge, 0]
        };
        let (mut from, mut left) = (xa, dy);
        for side in sides {
            if (from < side && side < xb) || (xb < side && side < from) {
                let h = (left as i64 * (side - from) as i64 / (xb - from) as i64) as i32;
                self.span(row, from, side, h, dir);
                (from, left) = (side, left - h);
            }
        }
        self.span(row, from, xb, left, dir);
    }

    fn span(&mut self, row: usize, xa: i32, xb: i32, dy: i32, dir: i32) {
        let right_edge = self.w as i32 * FX;
        let (xa, xb) = (xa.clamp(0, right_edge), xb.clamp(0, right_edge));
        let (lo, hi) = if xa <= xb { (xa, xb) } else { (xb, xa) };
        let base = row * (self.w + 2);
        let first = lo / FX;
        let last = if hi > lo { (hi - 1) / FX } else { first };
        let mut deposit = |col: i32, l: i32, r: i32, height: i32| {
            let d = dir * height * (Self::ONE / FX);
            let mid = (l + r) / 2 - col * FX;
            let right = d * mid / FX;
            self.acc[base + col as usize] += d - right;
            self.acc[base + col as usize + 1] += right;
        };
        if first == last {
            deposit(first, lo, hi, dy);
            return;
        }
        let (width, mut used) = ((hi - lo) as i64, 0);
        for col in first..=last {
            let (l, r) = (lo.max(col * FX), hi.min(col * FX + FX));
            let height = if col == last {
                dy - used
            } else {
                (dy as i64 * (r - l) as i64 / width) as i32
            };
            used += height;
            deposit(col, l, r, height);
        }
    }

    fn quad(&mut self, p0: (i32, i32), p1: (i32, i32), p2: (i32, i32)) {
        let dd = (
            (p0.0 - 2 * p1.0 + p2.0) as i64,
            (p0.1 - 2 * p1.1 + p2.1) as i64,
        );
        let n = ref_segments(dd.0 * dd.0 + dd.1 * dd.1);
        let mut prev = p0;
        for i in 1..=n {
            let (a, b) = ((n - i) as i64, i as i64);
            let nn = (n as i64) * (n as i64);
            let at = |v0: i32, v1: i32, v2: i32| {
                div_round(
                    a * a * v0 as i64 + 2 * a * b * v1 as i64 + b * b * v2 as i64,
                    nn,
                ) as i32
            };
            let next = (at(p0.0, p1.0, p2.0), at(p0.1, p1.1, p2.1));
            self.line(prev.0, prev.1, next.0, next.1);
            prev = next;
        }
    }

    fn cubic(&mut self, p0: (i32, i32), p1: (i32, i32), p2: (i32, i32), p3: (i32, i32)) {
        let d = |a: (i32, i32), b: (i32, i32), c: (i32, i32)| {
            let (x, y) = ((a.0 - 2 * b.0 + c.0) as i64, (a.1 - 2 * b.1 + c.1) as i64);
            x * x + y * y
        };
        let n = ref_segments(d(p0, p1, p2).max(d(p1, p2, p3)) * 9 / 4);
        let mut prev = p0;
        let n3 = (n as i64).pow(3);
        for i in 1..=n {
            let (a, b) = ((n - i) as i64, i as i64);
            let at = |v0: i32, v1: i32, v2: i32, v3: i32| {
                div_round(
                    a * a * a * v0 as i64
                        + 3 * a * a * b * v1 as i64
                        + 3 * a * b * b * v2 as i64
                        + b * b * b * v3 as i64,
                    n3,
                ) as i32
            };
            let next = (at(p0.0, p1.0, p2.0, p3.0), at(p0.1, p1.1, p2.1, p3.1));
            self.line(prev.0, prev.1, next.0, next.1);
            prev = next;
        }
    }

    fn finish(&self, out: &mut [u8]) {
        for y in 0..self.h {
            let mut sum = 0i32;
            let row = &self.acc[y * (self.w + 2)..];
            for x in 0..self.w {
                sum += row[x];
                let cover = sum.unsigned_abs().min(Self::ONE as u32);
                out[y * self.w + x] =
                    ((cover * 255 + Self::ONE as u32 / 2) / Self::ONE as u32) as u8;
            }
        }
    }
}

fn ref_segments(devsq: i64) -> i32 {
    let px2 = devsq / (FX as i64 * FX as i64);
    (1 + ref_isqrt(ref_isqrt(3 * px2))).min(64) as i32
}

fn ref_isqrt(v: i64) -> i64 {
    if v <= 0 {
        return 0;
    }
    let mut x = v;
    let mut y = (x + 1) / 2;
    while y < x {
        x = y;
        y = (x + v / x) / 2;
    }
    x
}

#[test]
fn exhaustive_div255_and_div65025_zero_mismatches() {
    let mut mismatches_255 = 0u64;
    for n in 0u32..=65_025 {
        let ref_v = (n + 127) / 255;
        let t = n + 128;
        let fast_v = (t + (t >> 8)) >> 8;
        if ref_v != fast_v {
            mismatches_255 += 1;
        }
    }
    assert_eq!(mismatches_255, 0, "div_255 must have 0/65,026 mismatches");

    let mut mismatches_65025 = 0u64;
    for v in 0u32..=255 {
        let vp = v * (255 - v);
        for s in 0u32..=255 {
            let t = vp * s + 32_512;
            let ref_v = t / 65_025;
            let fast_v = ((t as u64 * 0x0102_0305u64) >> 40) as u32;
            if ref_v != fast_v {
                mismatches_65025 += 1;
            }
        }
    }
    assert_eq!(
        mismatches_65025, 0,
        "div_65025 must have 0/65,536 mismatches"
    );
}

#[test]
fn stem_darken_bit_exact_against_reference() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed & 0xFF) as u8
    };
    for &(w, h) in &[(1, 1), (5, 2), (16, 16), (37, 29)] {
        let mut a = vec![0u8; w * h];
        for b in &mut a {
            *b = next_u8();
        }
        for strength in [0u8, 1, 14, 18, 20, 64, 128, 255] {
            let mut got = a.clone();
            let mut expected = a.clone();
            stem_darken_coverage(w, h, &mut got, strength);
            ref_stem_darken_coverage(w, h, &mut expected, strength);
            assert_eq!(got, expected, "w={w} h={h} strength={strength}");
        }
    }
}

#[test]
fn synthetic_raster_lines_quads_cubics_bit_exact() {
    let mut seed = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut next_coord = |bound: i32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((seed >> 32) as i32).rem_euclid(bound * 2) - bound / 2;
        v
    };

    for &(w, h) in &[(16usize, 16usize), (48, 48), (72, 72)] {
        let bound = (w.max(h) as i32) * FX;
        let mut acc_fast = vec![0i32; scratch_len(w, h)];
        let mut acc_ref = vec![0i32; scratch_len(w, h)];
        let mut out_fast = vec![0u8; w * h];
        let mut out_ref = vec![0u8; w * h];

        {
            let mut rf = Raster::new(w, h, &mut acc_fast).unwrap();
            let mut rr = RefRaster::new(w, h, &mut acc_ref).unwrap();

            // Closed triangles, vertical edges, horizontal edges, clipped edges
            for _ in 0..40 {
                let p0 = (next_coord(bound), next_coord(bound));
                let p1 = (next_coord(bound), next_coord(bound));
                let p2 = (next_coord(bound), next_coord(bound));
                rf.line(p0.0, p0.1, p1.0, p1.1);
                rf.line(p1.0, p1.1, p2.0, p2.1);
                rf.line(p2.0, p2.1, p0.0, p0.1);
                rr.line(p0.0, p0.1, p1.0, p1.1);
                rr.line(p1.0, p1.1, p2.0, p2.1);
                rr.line(p2.0, p2.1, p0.0, p0.1);
            }
            // Quadratic curves
            for _ in 0..30 {
                let p0 = (next_coord(bound), next_coord(bound));
                let p1 = (next_coord(bound), next_coord(bound));
                let p2 = (next_coord(bound), next_coord(bound));
                rf.quad(p0, p1, p2);
                rf.line(p2.0, p2.1, p0.0, p0.1);
                rr.quad(p0, p1, p2);
                rr.line(p2.0, p2.1, p0.0, p0.1);
            }
            // Cubic curves
            for _ in 0..20 {
                let p0 = (next_coord(bound), next_coord(bound));
                let p1 = (next_coord(bound), next_coord(bound));
                let p2 = (next_coord(bound), next_coord(bound));
                let p3 = (next_coord(bound), next_coord(bound));
                rf.cubic(p0, p1, p2, p3);
                rf.line(p3.0, p3.1, p0.0, p0.1);
                rr.cubic(p0, p1, p2, p3);
                rr.line(p3.0, p3.1, p0.0, p0.1);
            }
            rf.finish(&mut out_fast);
            rr.finish(&mut out_ref);
        }
        assert_eq!(acc_fast, acc_ref, "acc mismatch for {w}x{h}");
        assert_eq!(out_fast, out_ref, "bitmap mismatch for {w}x{h}");
    }
}

/// Returns the minimum per-iteration duration (in seconds) over `rounds` short
/// runs so transient OS scheduler preemption never skews paired timings.
fn bench_min_secs<F: FnMut() -> u64>(rounds: usize, mut f: F) -> f64 {
    // Warmup
    black_box(f());
    let mut best = f64::MAX;
    for _ in 0..rounds {
        let t0 = Instant::now();
        let acc = f();
        let dt = t0.elapsed().as_secs_f64();
        black_box(acc);
        if dt < best {
            best = dt;
        }
    }
    best
}

#[test]
fn bench_paired_raster_and_stem_darken_before_vs_after() {
    // Paired BEFORE (RefRaster / ref_stem_darken_coverage) vs AFTER (Raster / stem_darken_coverage)
    // in the same binary with interleaved min-of-9 rounds.
    let mut seed = 0x1357_9BDF_2468_ACE0u64;
    let mut next_coord = |bound: i32| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 32) as i32).rem_euclid(bound)
    };

    // Build 64 realistic glyph-like quadratic contours in 32x32 box.
    let (w, h) = (32usize, 32usize);
    let bound = (w as i32) * FX;
    let mut quads = Vec::with_capacity(64);
    for _ in 0..64 {
        quads.push((
            (next_coord(bound), next_coord(bound)),
            (next_coord(bound), next_coord(bound)),
            (next_coord(bound), next_coord(bound)),
        ));
    }

    let mut acc = vec![0i32; scratch_len(w, h)];
    let mut out = vec![0u8; w * h];
    let rounds = if cfg!(debug_assertions) { 1 } else { 9 };
    let iters = if cfg!(debug_assertions) { 2usize } else { 200usize };

    let before_raster = bench_min_secs(rounds, || {
        let mut sum = 0u64;
        for _ in 0..iters {
            let mut r = RefRaster::new(w, h, &mut acc).unwrap();
            for &(p0, p1, p2) in &quads {
                r.quad(black_box(p0), black_box(p1), black_box(p2));
                r.line(p2.0, p2.1, p0.0, p0.1);
            }
            r.finish(&mut out);
            sum = sum.wrapping_add(out[512] as u64);
        }
        sum
    });
    let after_raster = bench_min_secs(rounds, || {
        let mut sum = 0u64;
        for _ in 0..iters {
            let mut r = Raster::new(w, h, &mut acc).unwrap();
            for &(p0, p1, p2) in &quads {
                r.quad(black_box(p0), black_box(p1), black_box(p2));
                r.line(p2.0, p2.1, p0.0, p0.1);
            }
            r.finish(&mut out);
            sum = sum.wrapping_add(out[512] as u64);
        }
        sum
    });
    eprintln!(
        "[PAIRED] raster_64_quads_32x32: BEFORE {:.2} us -> AFTER {:.2} us ({:.2}x)",
        before_raster * 1e6 / iters as f64,
        after_raster * 1e6 / iters as f64,
        before_raster / after_raster
    );

    // Paired stem_darken_coverage (32x32 realistic glyph coverage density)
    let mut bmp = vec![0u8; 32 * 32];
    for (i, b) in bmp.iter_mut().enumerate() {
        *b = match i % 8 {
            0 | 1 | 2 => 0,
            3 | 4 => 255,
            _ => ((i * 37) % 254 + 1) as u8,
        };
    }
    let mut copy = vec![0u8; 32 * 32];
    let sd_iters = if cfg!(debug_assertions) { 10usize } else { 5_000usize };
    let before_sd = bench_min_secs(rounds, || {
        let mut sum = 0u64;
        for _ in 0..sd_iters {
            copy.copy_from_slice(&bmp);
            ref_stem_darken_coverage(32, 32, black_box(&mut copy), black_box(18));
            sum = sum.wrapping_add(copy[512] as u64);
        }
        sum
    });
    let after_sd = bench_min_secs(rounds, || {
        let mut sum = 0u64;
        for _ in 0..sd_iters {
            copy.copy_from_slice(&bmp);
            stem_darken_coverage(32, 32, black_box(&mut copy), black_box(18));
            sum = sum.wrapping_add(copy[512] as u64);
        }
        sum
    });
    eprintln!(
        "[PAIRED] stem_darken_32x32: BEFORE {:.2} ns -> AFTER {:.2} ns ({:.2}x)",
        before_sd * 1e9 / sd_iters as f64,
        after_sd * 1e9 / sd_iters as f64,
        before_sd / after_sd
    );
}

#[cfg(feature = "bundled-fonts")]
#[test]
fn bench_font_raster_and_stem_darken() {
    use sex_font::{Font, Render, Synthetic, GEIST_MONO, GEIST_SANS, JETBRAINS_MONO};

    let sans = Font::new(GEIST_SANS).unwrap();
    let mono = Font::new(GEIST_MONO).unwrap();
    let jb = Font::new(JETBRAINS_MONO).unwrap();
    let ascii: Vec<char> = (0x20u8..=0x7Eu8).map(|b| b as char).collect();
    let rounds = if cfg!(debug_assertions) { 1 } else { 7 };

    for &(px, iters) in &[
        (16u32, if cfg!(debug_assertions) { 1usize } else { 40usize }),
        (32u32, if cfg!(debug_assertions) { 1usize } else { 20usize }),
    ] {
        let (w, h) = (px as usize * 2, px as usize * 2);
        let mut acc = vec![0i32; scratch_len(w, h)];
        let mut out = vec![0u8; w * h];
        let base = (px as i32 * 3 / 2) * FX;

        let dt_plain = bench_min_secs(rounds, || {
            let mut checksum = 0u64;
            for _ in 0..iters {
                for &ch in &ascii {
                    if let Some(g) = sans.glyph(ch as u32) {
                        sans.draw(
                            black_box(g),
                            black_box(px * 64),
                            4 * FX,
                            base,
                            w,
                            h,
                            &mut acc,
                            &mut out,
                        );
                        checksum = checksum.wrapping_add(out[w * h / 2] as u64);
                    }
                }
            }
            checksum
        });

        let dt_human = bench_min_secs(rounds, || {
            let mut checksum2 = 0u64;
            for _ in 0..iters {
                for &ch in &ascii {
                    if let Some(g) = sans.glyph(ch as u32) {
                        sans.draw_humanized(
                            black_box(g),
                            black_box(px * 64),
                            4 * FX,
                            base,
                            w,
                            h,
                            &mut acc,
                            &mut out,
                            Synthetic::NONE,
                            32 * 64,
                        );
                        checksum2 = checksum2.wrapping_add(out[w * h / 2] as u64);
                    }
                }
            }
            checksum2
        });

        let glyphs_total = (iters * ascii.len()) as f64;
        eprintln!(
            "[BENCH] raster_plain_{px}px: {:.2} us/95-ascii ({:.2} ns/glyph)",
            dt_plain * 1e6 / iters as f64,
            dt_plain * 1e9 / glyphs_total
        );
        eprintln!(
            "[BENCH] raster_humanized_{px}px: {:.2} us/95-ascii ({:.2} ns/glyph)",
            dt_human * 1e6 / iters as f64,
            dt_human * 1e9 / glyphs_total
        );
    }

    // Quick sanity on mono + jb
    let mut acc = vec![0i32; scratch_len(64, 64)];
    let mut out = vec![0u8; 64 * 64];
    for f in [&mono, &jb] {
        let g = f.glyph('A' as u32).unwrap();
        assert!(f.draw_rendered(g, 16 * 64, 4 * FX, 24 * FX, 64, 64, &mut acc, &mut out, Synthetic::NONE, Render::UI));
    }
}

#[cfg(feature = "alloc")]
#[test]
fn bench_shaper_fast_and_glyph_atlas() {
    use sex_font::{AtlasKey, GlyphAtlas, ShaperFast, WrapMode};

    let shaper = ShaperFast::proportional_default(16);
    let para = "The quick brown fox jumps over the lazy dog. AVATAR To We fi fl WA TY LT PA FA! \
                In systems typography, shaping and line-wrapping throughput determines frame pacing \
                for editors, terminals, and web pages alike. -> => != == <= >= :: 0123456789.";

    let rounds = if cfg!(debug_assertions) { 1 } else { 9 };
    let shape_iters = if cfg!(debug_assertions) { 5usize } else { 2_000usize };
    let dt_shape = bench_min_secs(rounds, || {
        let mut sink = 0u64;
        for _ in 0..shape_iters {
            let g = shaper.shape(black_box(para));
            sink = sink.wrapping_add(g.len() as u64);
        }
        sink
    });

    let wrap_iters = if cfg!(debug_assertions) { 5usize } else { 2_000usize };
    let dt_wrap = bench_min_secs(rounds, || {
        let mut sink = 0u64;
        for _ in 0..wrap_iters {
            let w = shaper.wrap(black_box(para), black_box(420 * FX), WrapMode::WordBoundary);
            sink = sink.wrapping_add(w.lines.len() as u64);
        }
        sink
    });

    eprintln!(
        "[BENCH] shaper_fast_shape: {:.2} us/para",
        dt_shape * 1e6 / shape_iters as f64
    );
    eprintln!(
        "[BENCH] shaper_fast_wrap: {:.2} us/para",
        dt_wrap * 1e6 / wrap_iters as f64
    );

    // GlyphAtlas lookup + miss benchmark
    let mut atlas = GlyphAtlas::new(1024, 1024);
    let bmp = vec![128u8; 16 * 16];
    for gid in 0u16..512 {
        atlas
            .insert(AtlasKey::new(1, gid, 16 * 64, 0), 16, 16, &bmp)
            .unwrap();
    }

    let lookup_iters = if cfg!(debug_assertions) { 2usize } else { 1_000usize };
    let dt_hit = bench_min_secs(rounds, || {
        let mut hit_sum = 0u64;
        for _ in 0..lookup_iters {
            for gid in 0u16..512 {
                if let Some(r) = atlas.get(black_box(AtlasKey::new(1, gid, 16 * 64, 0))) {
                    hit_sum = hit_sum.wrapping_add(r.x as u64);
                }
            }
        }
        hit_sum
    });

    // Miss + rasterize benchmark (evicting small atlas)
    let mut small = GlyphAtlas::new(256, 256);
    let miss_iters = if cfg!(debug_assertions) { 50usize } else { 2_000usize };
    let dt_miss = bench_min_secs(rounds, || {
        let mut miss_sum = 0u64;
        for i in 0..miss_iters {
            let k = AtlasKey::new(1, (i % 400) as u16, 16 * 64, 0);
            let r = small
                .get_or_insert_with(black_box(k), 14, 16, |buf| {
                    buf.fill(200);
                })
                .unwrap();
            miss_sum = miss_sum.wrapping_add(r.x as u64);
        }
        miss_sum
    });

    eprintln!(
        "[BENCH] glyph_atlas_hit: {:.2} ns/lookup",
        dt_hit * 1e9 / (lookup_iters * 512) as f64
    );
    eprintln!(
        "[BENCH] glyph_atlas_get_or_insert: {:.2} ns/op",
        dt_miss * 1e9 / miss_iters as f64
    );
}

#[cfg(feature = "bundled-fonts")]
#[test]
fn golden_font_raster_bit_exact_regression() {
    use sex_font::{Font, Render, Synthetic, GEIST_MONO, GEIST_SANS, JETBRAINS_MONO};
    use std::path::Path;

    fn fnv_update(mut h: u64, data: &[u8]) -> u64 {
        for &b in data {
            h ^= b as u64;
            h = h.wrapping_mul(0x1000_0000_01B3);
        }
        h
    }

    let fonts: [(&str, Font); 3] = [
        ("GeistSans", Font::new(GEIST_SANS).unwrap()),
        ("GeistMono", Font::new(GEIST_MONO).unwrap()),
        ("JetBrainsMono", Font::new(JETBRAINS_MONO).unwrap()),
    ];

    // ASCII + Latin-1 accented + symbols
    let chars: Vec<char> = (0x20u8..=0x7Eu8)
        .map(|b| b as char)
        .chain(['é', 'ñ', 'ü', 'ß', 'Æ', 'Ø', '—', '…', '→', '≠'])
        .collect();

    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    let mut rendered_count = 0usize;

    for (name, font) in &fonts {
        for &px in &[10u32, 12, 13, 16, 20, 32, 48, 72] {
            let (w, h) = ((px as usize * 3 / 2).max(16), (px as usize * 3 / 2).max(16));
            let mut acc = vec![0i32; scratch_len(w, h)];
            let mut out = vec![0u8; w * h];
            let base = (px as i32 * 5 / 4) * FX + 77;
            // Sample subset for 48/72 to keep test snappy, full set for <=32px
            let step = if px >= 48 { 5 } else { 1 };
            for &ch in chars.iter().step_by(step) {
                let Some(g) = font.glyph(ch as u32) else {
                    continue;
                };
                assert!(font.draw(g, px * 64, 300, base, w, h, &mut acc, &mut out));
                hash = fnv_update(hash, &out);
                rendered_count += 1;

                if px <= 32 && (ch as u32) % 7 == 0 {
                    assert!(font.draw_rendered(
                        g,
                        px * 64,
                        300,
                        base,
                        w,
                        h,
                        &mut acc,
                        &mut out,
                        Synthetic::NONE,
                        Render::UI,
                    ));
                    hash = fnv_update(hash, &out);
                    assert!(font.draw_humanized(
                        g,
                        px * 64,
                        300,
                        base,
                        w,
                        h,
                        &mut acc,
                        &mut out,
                        Synthetic::NONE,
                        32 * 64,
                    ));
                    hash = fnv_update(hash, &out);
                    assert!(font.draw_synthetic(
                        g,
                        px * 64,
                        300,
                        base,
                        w,
                        h,
                        &mut acc,
                        &mut out,
                        Synthetic {
                            slant: 218,
                            embolden: 32,
                        },
                    ));
                    hash = fnv_update(hash, &out);
                }
            }
        }
        let _ = name;
    }

    // Also verify CJK (Noto CJK UI cut — exercises CFF cubic Béziers too!)
    let noto_cjk = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/fonts/noto/NotoSansCJK-SC-UI.otf");
    let mut cjk_hash = 0xCBF2_9CE4_8422_2325u64;
    let mut cjk_count = 0usize;
    if let Ok(bytes) = std::fs::read(&noto_cjk) {
        if let Some(cjk) = Font::new(&bytes) {
            let cjk_chars = ['中', '文', '系', '统', '字', '体', '设', '置', '打', '开', '关', '闭', '搜', '索', '保', '存'];
            for &px in &[10u32, 12, 16, 24, 32, 48, 72] {
                let (w, h) = (px as usize * 2, px as usize * 2);
                let mut acc = vec![0i32; scratch_len(w, h)];
                let mut out = vec![0u8; w * h];
                let base = (px as i32 * 3 / 2) * FX;
                for &ch in &cjk_chars {
                    if let Some(g) = cjk.glyph(ch as u32) {
                        assert!(cjk.draw(g, px * 64, 256, base, w, h, &mut acc, &mut out));
                        cjk_hash = fnv_update(cjk_hash, &out);
                        cjk_count += 1;
                    }
                }
            }
        }
    }

    eprintln!(
        "[GOLDEN] latin_glyphs={rendered_count} hash=0x{hash:016X} cjk_glyphs={cjk_count} cjk_hash=0x{cjk_hash:016X}"
    );
    assert_eq!(rendered_count, 2016);
    assert_eq!(
        hash, 0x6C4C_81BF_C45F_3E4B,
        "bit-exact Latin/Geist/JetBrainsMono raster regression detected!"
    );
    if cjk_count > 0 {
        assert_eq!(cjk_count, 112);
        assert_eq!(
            cjk_hash, 0x82E4_6BA3_4494_7D47,
            "bit-exact CJK CFF cubic raster regression detected!"
        );
    }
}

#[cfg(feature = "alloc")]
#[test]
fn shaper_fast_wrap_rollback_and_kern_table_edge_cases() {
    use sex_font::{KernTable, ShaperFast, WrapMode};

    // 1. KernTable insert / update / backward-shift remove / PartialEq stress.
    let mut kt1 = KernTable::new();
    let mut kt2 = KernTable::new();
    assert_eq!(kt1, kt2);
    for l in 1u16..=40 {
        for r in 1u16..=40 {
            let v = -((l as i32 * 7 + r as i32 * 13) % 120 + 1);
            kt1.set(l, r, v);
            kt2.set(l, r, v);
        }
    }
    assert_eq!(kt1.len(), 1600);
    assert_eq!(kt1, kt2);
    // Delete half the pairs and verify remaining entries are all intact.
    for l in 1u16..=40 {
        for r in (1u16..=40).step_by(2) {
            kt1.set(l, r, 0);
        }
    }
    assert_eq!(kt1.len(), 800);
    for l in 1u16..=40 {
        for r in 1u16..=40 {
            let expected = if r % 2 == 1 {
                0
            } else {
                -((l as i32 * 7 + r as i32 * 13) % 120 + 1)
            };
            assert_eq!(kt1.get(l, r), expected, "pair ({l}, {r})");
        }
    }

    // 2. Single-pass wrap rollback must preserve exact per-line shaping (including
    // restoring the unkerned x_advance of the last glyph before a space break!).
    let mut kt = KernTable::default_latin(16);
    // Add explicit non-zero kern between 'o' and ' ' to stress rollback restoration!
    kt.set(b'o' as u16, b' ' as u16, -64);
    kt.set(b'd' as u16, b' ' as u16, -48);
    let shaper = ShaperFast::proportional_default(16)
        .with_kern_table(kt)
        .with_ligatures(true);

    let cases = [
        "hello world foo bar",
        "AVATAR   To   We   fi fl -> => != ==",
        "   leading spaces and trailing   ",
        "hello   ",
        "one\n\ntwo\nthree   four   five\n",
        "supercalifragilisticexpialidocious next",
        "a\tb\tc\td",
        "café naïve résumé -> => != world",
    ];
    for text in cases {
        for mode in [WrapMode::WordBoundary, WrapMode::Greedy] {
            for &limit_px in &[24i32, 48, 80, 120, 240] {
                let wrapped = shaper.wrap(text, limit_px * FX, mode);
                for line in &wrapped.lines {
                    let seg = &text[line.byte_start..line.byte_end];
                    let expected_glyphs = shaper.shape(seg);
                    let got_glyphs = &wrapped.glyphs[line.glyph_start..line.glyph_end];
                    assert_eq!(
                        got_glyphs.len(),
                        expected_glyphs.len(),
                        "glyph count mismatch for seg={seg:?} mode={mode:?} limit={limit_px}"
                    );
                    for (g, mut exp) in got_glyphs.iter().zip(expected_glyphs.into_iter()) {
                        exp.cluster += line.byte_start as u32;
                        assert_eq!(
                            *g, exp,
                            "glyph mismatch for seg={seg:?} mode={mode:?} limit={limit_px}"
                        );
                    }
                    assert_eq!(
                        line.width_fx,
                        shaper.measure_width(seg),
                        "line width mismatch for seg={seg:?}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn glyph_atlas_hash_eviction_and_zero_alloc_miss_integrity() {
    use sex_font::{AtlasKey, GlyphAtlas};

    // Heavy churn with shelf evictions + repacks + overwrite-in-place.
    let mut atlas = GlyphAtlas::new(128, 128);
    for round in 0u32..5 {
        for gid in 0u16..200 {
            let h = 10 + (gid % 3) as u32 * 4;
            let w = 8 + (gid % 5) as u32 * 2;
            let val = ((gid as u8).wrapping_add(round as u8)).max(1);
            let k = AtlasKey::new(round % 2, gid, h * 64, (gid % 4) as u8);
            let r = atlas
                .get_or_insert_with(k, w, h, |buf| {
                    assert!(buf.iter().all(|&b| b == 0), "scratch must be zeroed");
                    buf.fill(val);
                })
                .unwrap();
            assert_eq!(r.w, w);
            assert_eq!(r.h, h);
            let mut rb = vec![0u8; (w * h) as usize];
            assert!(atlas.copy_region(r, &mut rb));
            // If it was a hit from an earlier round, val may be from that round; either way uniform non-zero.
            assert!(rb[0] != 0 && rb.iter().all(|&b| b == rb[0]));
        }
    }
    let stats = atlas.telemetry();
    assert!(stats.shelf_evictions > 0);
    assert!(stats.evictions > 0);
    assert!(stats.entry_count > 0);
}

#[test]
fn extreme_coord_line_and_curves_no_overflow() {
    // Regression for P1-1: i32 subtraction overflow in Raster::line() & clipped_span()
    // when |y1 - y0| or |x1 - x0| exceeds i32::MAX (must neither panic in debug nor wrap in release).
    let (w, h) = (8usize, 4usize);
    let mut acc = vec![0i32; scratch_len(w, h)];
    let mut out = vec![0u8; w * h];
    {
        let mut r = Raster::new(w, h, &mut acc).unwrap();
        r.line(0, -1_500_000_000, 2048, 1_500_000_000);
        r.finish(&mut out);
    }
    // At y = 0..4*256, x = 1024 = 4 px exactly: columns 0..4 uncovered, columns 4..8 covered.
    for row in 0..h {
        assert_eq!(
            &out[row * w..(row + 1) * w],
            &[0, 0, 0, 0, 255, 255, 255, 255],
            "row {row} mismatch for extreme positive-slope vertical crossing"
        );
    }

    // Single-row fast path 2 with extreme coordinates (h = 1).
    let mut acc1 = vec![0i32; scratch_len(8, 1)];
    let mut out1 = vec![0u8; 8];
    {
        let mut r = Raster::new(8, 1, &mut acc1).unwrap();
        r.line(0, -1_500_000_000, 2048, 1_500_000_000);
        r.finish(&mut out1);
    }
    assert_eq!(out1, [0, 0, 0, 0, 255, 255, 255, 255]);

    // Negative slope extreme crossing: at y=0, x = 2048 - 1024 = 1024 = 4 px.
    let mut acc_neg = vec![0i32; scratch_len(w, h)];
    let mut out_neg = vec![0u8; w * h];
    {
        let mut r = Raster::new(w, h, &mut acc_neg).unwrap();
        r.line(2048, -1_500_000_000, 0, 1_500_000_000);
        r.finish(&mut out_neg);
    }
    for row in 0..h {
        assert_eq!(
            &out_neg[row * w..(row + 1) * w],
            &[0, 0, 0, 0, 255, 255, 255, 255],
            "row {row} mismatch for extreme negative-slope crossing"
        );
    }

    // Extreme horizontal crossing exercising clipped_span (|xb - from| > i32::MAX) + extreme quad/cubic.
    let mut acc_clip = vec![0i32; scratch_len(8, 4)];
    let mut out_clip = vec![0u8; 32];
    {
        let mut r = Raster::new(8, 4, &mut acc_clip).unwrap();
        r.line(-1_500_000_000, 0, 1_500_000_000, 256);
        r.quad((-1_500_000_000, 0), (1_500_000_000, 512), (-1_500_000_000, 1024));
        r.cubic(
            (-1_500_000_000, 0),
            (1_500_000_000, 256),
            (-1_500_000_000, 768),
            (1_500_000_000, 1024),
        );
        r.finish(&mut out_clip);
    }
}

#[cfg(feature = "alloc")]
#[test]
fn shaper_fast_alpha_and_non_ascii_ligatures() {
    use sex_font::{LigatureRule, ShaperFast, WrapMode};

    let cell = 10 * FX;
    let mut shaper = ShaperFast::monospace(cell, 20 * FX).with_ligatures(true);
    shaper.add_ligature(LigatureRule {
        sequence: "fi",
        glyph_id: 0xF201,
        advance_fx: None,
    });
    shaper.add_ligature(LigatureRule {
        sequence: "fl",
        glyph_id: 0xF202,
        advance_fx: None,
    });
    shaper.add_ligature(LigatureRule {
        sequence: "→>",
        glyph_id: 0xF203,
        advance_fx: None,
    });

    // Alphabetic ASCII ligatures ("fi", "fl").
    let shaped = shaper.shape("office waffle");
    let ligs: Vec<(u16, u32, u8, i32)> = shaped
        .iter()
        .filter(|g| g.is_ligature)
        .map(|g| (g.glyph_id, g.cluster, g.cluster_len, g.x_advance))
        .collect();
    assert_eq!(
        ligs,
        vec![(0xF201, 2, 2, 2 * cell), (0xF202, 10, 2, 2 * cell)]
    );
    assert_eq!(shaper.measure_width("office waffle"), 13 * cell);

    // Non-ASCII ligature ("→>" = 3-byte '→' + 1-byte '>' = 4 UTF-8 bytes, 2 chars).
    let non_ascii = shaper.shape("a →> b");
    let na_ligs: Vec<(u16, u32, u8, i32)> = non_ascii
        .iter()
        .filter(|g| g.is_ligature)
        .map(|g| (g.glyph_id, g.cluster, g.cluster_len, g.x_advance))
        .collect();
    assert_eq!(na_ligs, vec![(0xF203, 2, 4, 2 * cell)]);
    assert_eq!(shaper.measure_width("a →> b"), 6 * cell);

    // Space-prefixed custom ligature must not be misclassified as a word-wrap break opportunity.
    shaper.add_ligature(LigatureRule {
        sequence: " ->",
        glyph_id: 0xF204,
        advance_fx: None,
    });
    let wrapped = shaper.wrap("abc ->def", 6 * cell, WrapMode::WordBoundary);
    let has_sp_lig = wrapped
        .glyphs
        .iter()
        .any(|g| g.is_ligature && g.glyph_id == 0xF204);
    assert!(has_sp_lig, "space-prefixed ligature should remain intact");
}
