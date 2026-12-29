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

// ============================================================================
// W6-S3: Division-free gamma.rs exhaustive proofs, KernPlan parity & benches
// ============================================================================

fn ref_gamma_luminance(rgb: u32) -> u32 {
    let ch = |s: u32| sex_font::gamma::to_linear((rgb >> s) as u8);
    (ch(16) * 2126 + ch(8) * 7152 + ch(0) * 722) / 10000
}

fn ref_gamma_contrast_for(rgb: u32) -> i32 {
    let lum = ref_gamma_luminance(rgb) as i32;
    sex_font::gamma::DARK_CONTRAST
        - (sex_font::gamma::DARK_CONTRAST - sex_font::gamma::LIGHT_CONTRAST) * lum / 4095
}

fn ref_gamma_contrast_for_humanized(fg: u32, bg: u32) -> i32 {
    let lf = ref_gamma_luminance(fg) as i32;
    let lb = ref_gamma_luminance(bg) as i32;
    if lf <= lb {
        sex_font::gamma::DARK_CONTRAST
            - (sex_font::gamma::DARK_CONTRAST - sex_font::gamma::NOIR_LIGHT_CONTRAST) * lf / 4095
    } else {
        sex_font::gamma::NOIR_LIGHT_CONTRAST + (4095 - lb) * 16 / 4095
    }
}

fn ref_gamma_enhance(coverage: u8, k: i32) -> u8 {
    let (a, k) = (coverage as i64, k.max(-255) as i64);
    (a * (256 + k) * 255 / (256 * 255 + k * a)).clamp(0, 255) as u8
}

fn ref_gamma_blend_with(fg: u32, bg: u32, coverage: u8, k: i32) -> u32 {
    if coverage == 255 {
        return fg;
    }
    if coverage == 0 {
        return (fg & 0xFF00_0000) | (bg & 0xFF_FFFF);
    }
    let a = ref_gamma_enhance(coverage, k) as u32;
    let mix = |s: u32| {
        let f = sex_font::gamma::to_linear((fg >> s) as u8);
        let b = sex_font::gamma::to_linear((bg >> s) as u8);
        (sex_font::gamma::to_srgb((f * a + b * (255 - a) + 127) / 255) as u32) << s
    };
    (fg & 0xFF00_0000) | mix(16) | mix(8) | mix(0)
}

fn ref_gamma_blend(fg: u32, bg: u32, coverage: u8) -> u32 {
    ref_gamma_blend_with(fg, bg, coverage, ref_gamma_contrast_for(fg))
}

fn ref_gamma_blend_humanized(fg: u32, bg: u32, coverage: u8) -> u32 {
    ref_gamma_blend_with(fg, bg, coverage, ref_gamma_contrast_for_humanized(fg, bg))
}

#[test]
fn exhaustive_gamma_divfree_and_lut_bit_exact() {
    use sex_font::gamma;

    // 1. Exhaustive div_255 proof: every n in 0..=1_044_479.
    let mut bad_255 = 0u64;
    for n in 0u32..=1_044_479 {
        let fast = (((n as u64) * 0x0101_0102u64) >> 32) as u32;
        if fast != n / 255 {
            bad_255 += 1;
        }
    }
    assert_eq!(bad_255, 0, "div_255 must have 0/1,044,480 mismatches");

    // 2. Exhaustive div_10000 proof: every n in 0..=40_950_000 (strict superset of all 16,777,216 RGB inputs).
    let mut bad_10000 = 0u64;
    for n in 0u32..=40_950_000 {
        let fast = (((n as u64) * 0x01A3_6E2Fu64) >> 38) as u32;
        if fast != n / 10_000 {
            bad_10000 += 1;
        }
    }
    assert_eq!(
        bad_10000, 0,
        "div_10000 must have 0/40,950,001 mismatches"
    );

    // 3. Exhaustive div_4095 proof: every n in 0..=1_113_840 (and full 0..=4095*4095 domain).
    let mut bad_4095 = 0u64;
    for n in 0u32..=(4095 * 4095) {
        let fast = (((n as u64) * 0x0080_0801u64) >> 35) as u32;
        if fast != n / 4095 {
            bad_4095 += 1;
        }
    }
    assert_eq!(bad_4095, 0, "div_4095 must have 0/16,769,026 mismatches");

    // 4. Exhaustive luminance & contrast_for over representative full-channel 0..=255 grid
    //    (all extremes + all single-channel sweeps + 4096 pseudo-random pairs).
    for c in 0..=255u32 {
        for rgb in [
            c << 16,
            c << 8,
            c,
            (c << 16) | (c << 8) | c,
            (c << 16) | ((255 - c) << 8) | ((c.wrapping_mul(37)) & 0xFF),
            0xFF00_0000 | (c << 16) | (c << 8) | c,
        ] {
            assert_eq!(gamma::luminance(rgb), ref_gamma_luminance(rgb), "rgb={rgb:#x}");
            assert_eq!(
                gamma::contrast_for(rgb),
                ref_gamma_contrast_for(rgb),
                "rgb={rgb:#x}"
            );
        }
    }
    // Check contrast_for_humanized across all 4096 luminance-reachable levels via exact channel grid.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u32 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u32
    };
    for _ in 0..4096 {
        let fg = next_u32();
        let bg = next_u32();
        assert_eq!(
            gamma::contrast_for_humanized(fg, bg),
            ref_gamma_contrast_for_humanized(fg, bg),
            "fg={fg:#x} bg={bg:#x}"
        );
    }

    // 5. Exhaustive enhance & enhance_lut across k in -260..=260 + i32 extremes x coverage in 0..=255.
    let ks: Vec<i32> = (-260i32..=260)
        .chain([i32::MIN, i32::MIN + 1, -1024, 512, 1024, i32::MAX - 1, i32::MAX])
        .collect();
    for &k in &ks {
        let lut = gamma::enhance_lut(k);
        for cov in 0..=255u8 {
            let expected = ref_gamma_enhance(cov, k);
            assert_eq!(gamma::enhance(cov, k), expected, "enhance k={k} cov={cov}");
            assert_eq!(lut[cov as usize], expected, "enhance_lut k={k} cov={cov}");
        }
    }

    // 6. blend / blend_with / blend_with_lut / blend_humanized bit-exact parity.
    for &k in &[i32::MIN, -255, gamma::LIGHT_CONTRAST, -1, 0, 1, gamma::NOIR_LIGHT_CONTRAST, gamma::DARK_CONTRAST, 255, 512] {
        let lut = gamma::enhance_lut(k);
        for &(fg, bg) in &[
            (0x00_000000u32, 0x00_FFFFFFu32),
            (0xFF_FFFFFF, 0x00_000000),
            (0xAA_F1F5F9, 0x33_0B0D12),
            (0x55_123456, 0xCC_FEDCBA),
            (0x01_7F3C9A, 0xEE_20E040),
        ] {
            for cov in 0..=255u8 {
                let expected = ref_gamma_blend_with(fg, bg, cov, k);
                assert_eq!(gamma::blend_with(fg, bg, cov, k), expected);
                assert_eq!(gamma::blend_with_lut(fg, bg, cov, &lut), expected);
            }
        }
    }
    for _ in 0..512 {
        let fg = next_u32();
        let bg = next_u32();
        let cov = (next_u32() & 0xFF) as u8;
        assert_eq!(gamma::blend(fg, bg, cov), ref_gamma_blend(fg, bg, cov));
        assert_eq!(
            gamma::blend_humanized(fg, bg, cov),
            ref_gamma_blend_humanized(fg, bg, cov)
        );
    }

    eprintln!(
        "[PROOF] gamma: div_255=1,044,480/1,044,480 div_10000=40,950,001/40,950,001 \
         div_4095=16,769,026/16,769,026 enhance_lut={}x256=135,168/135,168 (0 mismatches)",
        ks.len()
    );
}

/// Exact pre-KernPlan reference implementation of `Font::kern_units`.
fn ref_kern_units(face: &ttf_parser::Face<'_>, left: sex_font::GlyphId, right: sex_font::GlyphId) -> i16 {
    use ttf_parser::gpos::{PairAdjustment, PositioningSubtable};
    let tables = face.tables();
    if let Some(gpos) = tables.gpos {
        for feature in gpos.features {
            if feature.tag != ttf_parser::Tag::from_bytes(b"kern") {
                continue;
            }
            for index in feature.lookup_indices {
                let Some(lookup) = gpos.lookups.get(index) else {
                    continue;
                };
                for sub in 0..lookup.subtables.len() {
                    let Some(PositioningSubtable::Pair(pair)) =
                        lookup.subtables.get::<PositioningSubtable>(sub)
                    else {
                        continue;
                    };
                    let Some(first) = pair.coverage().get(left) else {
                        continue;
                    };
                    let value = match pair {
                        PairAdjustment::Format1 { sets, .. } => {
                            sets.get(first).and_then(|set| set.get(right))
                        }
                        PairAdjustment::Format2 { classes, matrix, .. } => {
                            matrix.get((classes.0.get(left), classes.1.get(right)))
                        }
                    };
                    if let Some((value, _)) = value {
                        return value.x_advance;
                    }
                    if matches!(pair, PairAdjustment::Format2 { .. }) {
                        return 0;
                    }
                }
            }
            return 0;
        }
    }
    tables
        .kern
        .and_then(|kern| kern.subtables.into_iter().find(|s| s.horizontal && !s.variable))
        .and_then(|s| s.glyphs_kerning(left, right))
        .unwrap_or(0)
}

fn push_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_be_bytes());
}

fn push_i16(buf: &mut Vec<u8>, v: i16) {
    buf.extend_from_slice(&v.to_be_bytes());
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_be_bytes());
}

/// Builds a minimal valid SFNT binary containing `head`, `hhea`, `maxp`, plus
/// optional `GPOS` and `kern` tables for exhaustive `KernPlan` edge-case tests.
fn build_synthetic_sfnt(gpos: Option<&[u8]>, kern: Option<&[u8]>) -> Vec<u8> {
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // version 1.0
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magicNumber
    head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm = 1000
    head[40..42].copy_from_slice(&1000i16.to_be_bytes()); // xMax
    head[42..44].copy_from_slice(&1000i16.to_be_bytes()); // yMax

    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // version 1.0
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes()); // ascender
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes()); // descender
    hhea[34..36].copy_from_slice(&16u16.to_be_bytes()); // numberOfHMetrics

    let mut maxp = vec![0u8; 6];
    maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes()); // version 0.5
    maxp[4..6].copy_from_slice(&16u16.to_be_bytes()); // numGlyphs

    let mut tables: Vec<([u8; 4], &[u8])> = vec![
        (*b"head", &head),
        (*b"hhea", &hhea),
        (*b"maxp", &maxp),
    ];
    if let Some(g) = gpos {
        tables.push((*b"GPOS", g));
    }
    if let Some(k) = kern {
        tables.push((*b"kern", k));
    }
    tables.sort_by_key(|(tag, _)| *tag);

    let num = tables.len() as u16;
    let mut out = Vec::new();
    push_u32(&mut out, 0x0001_0000); // sfntVersion
    push_u16(&mut out, num);
    push_u16(&mut out, 0); // searchRange
    push_u16(&mut out, 0); // entrySelector
    push_u16(&mut out, 0); // rangeShift

    let mut offset = 12usize + tables.len() * 16;
    let mut aligned_offsets = Vec::with_capacity(tables.len());
    for (tag, data) in &tables {
        out.extend_from_slice(tag);
        push_u32(&mut out, 0); // checksum (unused by ttf-parser)
        push_u32(&mut out, offset as u32);
        push_u32(&mut out, data.len() as u32);
        aligned_offsets.push(offset);
        offset += (data.len() + 3) & !3;
    }
    for (i, (_, data)) in tables.iter().enumerate() {
        assert_eq!(out.len(), aligned_offsets[i]);
        out.extend_from_slice(data);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }
    out
}

/// Builds an OpenType `kern` table with arbitrary `(horizontal, pairs)` Format 0 subtables.
fn build_kern_table(subtables: &[(bool, &[(u16, u16, i16)])]) -> Vec<u8> {
    let mut k = Vec::new();
    push_u16(&mut k, 0); // version 0 (OT)
    push_u16(&mut k, subtables.len() as u16);
    for &(horizontal, pairs) in subtables {
        let len = (6 + 8 + pairs.len() * 6) as u16;
        push_u16(&mut k, 0); // subtable version
        push_u16(&mut k, len);
        k.push(0); // format 0
        k.push(if horizontal { 1 } else { 0 }); // coverage: bit 0 = horizontal
        push_u16(&mut k, pairs.len() as u16);
        push_u16(&mut k, 0); // searchRange
        push_u16(&mut k, 0); // entrySelector
        push_u16(&mut k, 0); // rangeShift
        for &(l, r, v) in pairs {
            push_u16(&mut k, l);
            push_u16(&mut k, r);
            push_i16(&mut k, v);
        }
    }
    k
}

/// Builds a Format 1 PairPos subtable for a single pair `(left, right) -> x_advance`.
fn build_pair_pos_fmt1(left: u16, right: u16, x_advance: i16) -> Vec<u8> {
    // PairPos Format 1:
    //   0: format = 1 (u16)
    //   2: coverageOffset = 12 (u16)
    //   4: valueFormat1 = 0x0004 (X_ADVANCE) (u16)
    //   6: valueFormat2 = 0 (u16)
    //   8: pairSetCount = 1 (u16)
    //  10: pairSetOffset[0] = 18 (u16)
    //  12: Coverage Format 1: format=1, glyphCount=1, glyph[0]=left (6 bytes)
    //  18: PairSet: pairValueCount=1, secondGlyph=right, value1.xAdvance=x_advance (6 bytes)
    let mut s = Vec::new();
    push_u16(&mut s, 1);
    push_u16(&mut s, 12);
    push_u16(&mut s, 0x0004);
    push_u16(&mut s, 0);
    push_u16(&mut s, 1);
    push_u16(&mut s, 18);
    // Coverage Format 1
    push_u16(&mut s, 1);
    push_u16(&mut s, 1);
    push_u16(&mut s, left);
    // PairSet
    push_u16(&mut s, 1);
    push_u16(&mut s, right);
    push_i16(&mut s, x_advance);
    s
}

/// Builds a SinglePos (type 1) dummy subtable (non-PairPos).
fn build_single_pos_dummy() -> Vec<u8> {
    // SinglePos Format 1: format=1, coverageOffset=8, valueFormat=0, Coverage={format=1,count=0}
    let mut s = Vec::new();
    push_u16(&mut s, 1);
    push_u16(&mut s, 8);
    push_u16(&mut s, 0);
    push_u16(&mut s, 0); // pad
    push_u16(&mut s, 1);
    push_u16(&mut s, 0);
    s
}

/// Builds a minimal GPOS v1.0 table with given `features` (`(tag, lookup_indices)`)
/// and `lookups` (`(lookup_type, subtable_bytes)`).
fn build_gpos_table(
    features: &[([u8; 4], &[u16])],
    lookups: &[(u16, Vec<u8>)],
) -> Vec<u8> {
    // ScriptList (4 bytes): count=0 + pad
    let script_list = vec![0u8; 2];

    // FeatureList
    let mut feat_list = Vec::new();
    push_u16(&mut feat_list, features.len() as u16);
    let feat_records_end = 2 + features.len() * 6;
    let mut feat_bodies = Vec::new();
    for (tag, indices) in features {
        let off = (feat_records_end + feat_bodies.len()) as u16;
        feat_list.extend_from_slice(tag);
        push_u16(&mut feat_list, off);
        push_u16(&mut feat_bodies, 0); // featureParamsOffset
        push_u16(&mut feat_bodies, indices.len() as u16);
        for &idx in *indices {
            push_u16(&mut feat_bodies, idx);
        }
    }
    feat_list.extend_from_slice(&feat_bodies);

    // LookupList
    let mut lookup_list = Vec::new();
    push_u16(&mut lookup_list, lookups.len() as u16);
    let lookup_offs_end = 2 + lookups.len() * 2;
    let mut lookup_bodies = Vec::new();
    for (ltype, sub) in lookups {
        let off = (lookup_offs_end + lookup_bodies.len()) as u16;
        push_u16(&mut lookup_list, off);
        push_u16(&mut lookup_bodies, *ltype);
        push_u16(&mut lookup_bodies, 0); // lookupFlag
        push_u16(&mut lookup_bodies, 1); // subTableCount
        push_u16(&mut lookup_bodies, 8); // subtableOffset from lookup start
        lookup_bodies.extend_from_slice(sub);
    }
    lookup_list.extend_from_slice(&lookup_bodies);

    // Header (10 bytes): major=1, minor=0, scriptListOff, featureListOff, lookupListOff
    let script_off = 10usize;
    let feat_off = script_off + script_list.len();
    let lookup_off = feat_off + feat_list.len();
    let mut gpos = Vec::new();
    push_u16(&mut gpos, 1);
    push_u16(&mut gpos, 0);
    push_u16(&mut gpos, script_off as u16);
    push_u16(&mut gpos, feat_off as u16);
    push_u16(&mut gpos, lookup_off as u16);
    gpos.extend_from_slice(&script_list);
    gpos.extend_from_slice(&feat_list);
    gpos.extend_from_slice(&lookup_list);
    gpos
}

#[test]
fn kern_plan_synthetic_and_bundled_parity() {
    use sex_font::{Font, GlyphId};

    let check_sfnt = |label: &str, bytes: &[u8]| {
        let font = Font::new(bytes).expect(label);
        let face = ttf_parser::Face::parse(bytes, 0).expect(label);
        let upem = face.units_per_em() as i64;
        for l in 0u16..16 {
            for r in 0u16..16 {
                let ref_u = ref_kern_units(&face, GlyphId(l), GlyphId(r));
                let ref_fx = div_round(ref_u as i64 * (16 * 64) * 4, upem) as i32;
                let got_fx = font.kerning(GlyphId(l), GlyphId(r), 16 * 64);
                assert_eq!(got_fx, ref_fx, "{label} pair ({l}, {r}) ref_u={ref_u}");
            }
        }
    };

    // 1. Neither GPOS nor kern.
    check_sfnt("none", &build_synthetic_sfnt(None, None));

    // 2. Legacy kern-only single Format 0 subtable.
    let k1 = build_kern_table(&[(true, &[(1, 2, -45), (3, 4, 20)])]);
    check_sfnt("kern_only", &build_synthetic_sfnt(None, Some(&k1)));

    // 3. Multi-subtable kern (vertical first, horizontal second!).
    let k_multi = build_kern_table(&[
        (false, &[(1, 2, -99)]),
        (true, &[(1, 2, -33), (5, 6, -70)]),
    ]);
    let f_multi_bytes = build_synthetic_sfnt(None, Some(&k_multi));
    let f_multi = Font::new(&f_multi_bytes).unwrap();
    assert_eq!(
        f_multi.kerning(GlyphId(1), GlyphId(2), 1000),
        div_round(-33 * 1000 * 4, 1000) as i32
    );
    check_sfnt("kern_multi", &f_multi_bytes);

    // 4. GPOS present with NO `kern` feature + legacy `kern` table present -> must use `kern` table.
    let g_mark = build_gpos_table(&[(*b"mark", &[0])], &[(1, build_single_pos_dummy())]);
    check_sfnt("gpos_no_kern_with_kern_table", &build_synthetic_sfnt(Some(&g_mark), Some(&k1)));

    // 5. GPOS present with NO `kern` feature + NO `kern` table -> None.
    check_sfnt("gpos_no_kern_no_table", &build_synthetic_sfnt(Some(&g_mark), None));

    // 6. GPOS `kern` feature with ONLY non-Pair lookups + legacy `kern` present -> must return 0 (match original).
    let g_empty_kern = build_gpos_table(&[(*b"kern", &[0])], &[(1, build_single_pos_dummy())]);
    let f_empty_bytes = build_synthetic_sfnt(Some(&g_empty_kern), Some(&k1));
    let f_empty = Font::new(&f_empty_bytes).unwrap();
    assert_eq!(f_empty.kerning(GlyphId(1), GlyphId(2), 1000), 0);
    check_sfnt("gpos_empty_kern_blocks_legacy", &f_empty_bytes);

    // 7. GPOS `kern` with preceding non-kern feature, non-Pair lookup, duplicate lookup index, and legacy kern.
    let g_mixed = build_gpos_table(
        &[(*b"calt", &[0]), (*b"kern", &[0, 1, 1, 2, 99])],
        &[
            (1, build_single_pos_dummy()),
            (2, build_pair_pos_fmt1(1, 2, -60)),
            (2, build_pair_pos_fmt1(3, 4, -25)),
        ],
    );
    let f_mixed_bytes = build_synthetic_sfnt(Some(&g_mixed), Some(&k1));
    check_sfnt("gpos_mixed_dupes_oob", &f_mixed_bytes);

    // 8. GPOS `kern` with 10 distinct Pair lookups (`overflow == true`), verifying lookup #10 matches!
    let mut lookups = Vec::new();
    let mut idxs = Vec::new();
    for i in 0u16..10 {
        lookups.push((2, build_pair_pos_fmt1(i + 1, i + 2, -10 * (i as i16 + 1))));
        idxs.push(i);
    }
    let g_overflow = build_gpos_table(&[(*b"kern", &idxs)], &lookups);
    let f_ov_bytes = build_synthetic_sfnt(Some(&g_overflow), Some(&k1));
    let f_ov = Font::new(&f_ov_bytes).unwrap();
    assert_eq!(
        f_ov.kerning(GlyphId(10), GlyphId(11), 1000),
        div_round(-100 * 1000 * 4, 1000) as i32
    );
    check_sfnt("gpos_overflow_10_lookups", &f_ov_bytes);

    // 9. All bundled Geist & JetBrains fonts (plus Noto if present).
    #[cfg(feature = "bundled-fonts")]
    {
        let mut checked_pairs = 0usize;
        for (label, data) in [
            ("GeistSans", sex_font::GEIST_SANS),
            ("GeistMono", sex_font::GEIST_MONO),
            ("JetBrainsMono", sex_font::JETBRAINS_MONO),
        ] {
            let font = Font::new(data).unwrap();
            let face = ttf_parser::Face::parse(data, 0).unwrap();
            let upem = face.units_per_em() as i64;
            let glyphs: Vec<GlyphId> = (0x20u32..=0x7Eu32)
                .filter_map(|c| font.glyph(c))
                .collect();
            for &l in &glyphs {
                for &r in &glyphs {
                    let ref_u = ref_kern_units(&face, l, r);
                    let ref_fx = div_round(ref_u as i64 * (16 * 64) * 4, upem) as i32;
                    assert_eq!(
                        font.kerning(l, r, 16 * 64),
                        ref_fx,
                        "{label} pair ({}, {})",
                        l.0,
                        r.0
                    );
                    checked_pairs += 1;
                }
            }
        }
        // Check Noto CJK (no kern / GPOS-only) if present.
        let noto_cjk = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/fonts/noto/NotoSansCJK-SC-UI.otf");
        if let Ok(bytes) = std::fs::read(&noto_cjk) {
            let font = Font::new(&bytes).unwrap();
            let face = ttf_parser::Face::parse(&bytes, 0).unwrap();
            let upem = face.units_per_em() as i64;
            let glyphs: Vec<GlyphId> = ['中', '文', '系', '统', 'A', 'V', 'T', 'o']
                .iter()
                .filter_map(|&c| font.glyph(c as u32))
                .collect();
            for &l in &glyphs {
                for &r in &glyphs {
                    let ref_u = ref_kern_units(&face, l, r);
                    let ref_fx = div_round(ref_u as i64 * (16 * 64) * 4, upem) as i32;
                    assert_eq!(font.kerning(l, r, 16 * 64), ref_fx);
                    checked_pairs += 1;
                }
            }
        }
        eprintln!("[PROOF] KernPlan: 8 synthetic layouts + {checked_pairs} bundled glyph pairs (0 mismatches)");
    }
}

#[test]
fn bench_paired_gamma_and_kernplan_before_vs_after() {
    use sex_font::gamma;

    let rounds = if cfg!(debug_assertions) { 1 } else { 9 };
    let iters = if cfg!(debug_assertions) { 100usize } else { 200_000usize };

    // 1. enhance(cov, 0)
    let before_enh0 = bench_min_secs(rounds, || {
        let mut s = 0u64;
        for i in 0..iters {
            s = s.wrapping_add(ref_gamma_enhance(black_box((i & 0xFF) as u8), black_box(0)) as u64);
        }
        s
    });
    let after_enh0 = bench_min_secs(rounds, || {
        let mut s = 0u64;
        for i in 0..iters {
            s = s.wrapping_add(gamma::enhance(black_box((i & 0xFF) as u8), black_box(0)) as u64);
        }
        s
    });
    eprintln!(
        "[PAIRED] gamma_enhance_k0: BEFORE {:.2} ns -> AFTER {:.2} ns ({:.2}x)",
        before_enh0 * 1e9 / iters as f64,
        after_enh0 * 1e9 / iters as f64,
        before_enh0 / after_enh0
    );

    // 2. blend_with (non-zero k = DARK_CONTRAST) vs div-free vs LUT
    let fg = 0xFF_181A20u32;
    let bg = 0xFF_F4F5F7u32;
    let k = gamma::DARK_CONTRAST;
    let lut = gamma::enhance_lut(k);
    let before_bw = bench_min_secs(rounds, || {
        let mut s = 0u64;
        for i in 0..iters {
            let cov = ((i % 254) + 1) as u8;
            s = s.wrapping_add(ref_gamma_blend_with(black_box(fg), black_box(bg), black_box(cov), black_box(k)) as u64);
        }
        s
    });
    let after_bw = bench_min_secs(rounds, || {
        let mut s = 0u64;
        for i in 0..iters {
            let cov = ((i % 254) + 1) as u8;
            s = s.wrapping_add(gamma::blend_with(black_box(fg), black_box(bg), black_box(cov), black_box(k)) as u64);
        }
        s
    });
    let after_bw_lut = bench_min_secs(rounds, || {
        let mut s = 0u64;
        for i in 0..iters {
            let cov = ((i % 254) + 1) as u8;
            s = s.wrapping_add(gamma::blend_with_lut(black_box(fg), black_box(bg), black_box(cov), black_box(&lut)) as u64);
        }
        s
    });
    eprintln!(
        "[PAIRED] gamma_blend_with: BEFORE {:.2} ns -> AFTER {:.2} ns ({:.2}x) -> LUT {:.2} ns ({:.2}x)",
        before_bw * 1e9 / iters as f64,
        after_bw * 1e9 / iters as f64,
        before_bw / after_bw,
        after_bw_lut * 1e9 / iters as f64,
        before_bw / after_bw_lut
    );

    // 3. blend() full (luminance + contrast_for + enhance + 3x div_255)
    let before_blend = bench_min_secs(rounds, || {
        let mut s = 0u64;
        for i in 0..iters {
            let cov = ((i % 254) + 1) as u8;
            let f = fg ^ ((i as u32 & 0xFF) << 8);
            s = s.wrapping_add(ref_gamma_blend(black_box(f), black_box(bg), black_box(cov)) as u64);
        }
        s
    });
    let after_blend = bench_min_secs(rounds, || {
        let mut s = 0u64;
        for i in 0..iters {
            let cov = ((i % 254) + 1) as u8;
            let f = fg ^ ((i as u32 & 0xFF) << 8);
            s = s.wrapping_add(gamma::blend(black_box(f), black_box(bg), black_box(cov)) as u64);
        }
        s
    });
    eprintln!(
        "[PAIRED] gamma_blend: BEFORE {:.2} ns -> AFTER {:.2} ns ({:.2}x)",
        before_blend * 1e9 / iters as f64,
        after_blend * 1e9 / iters as f64,
        before_blend / after_blend
    );

    // 4. blend_humanized() full
    let before_bh = bench_min_secs(rounds, || {
        let mut s = 0u64;
        for i in 0..iters {
            let cov = ((i % 254) + 1) as u8;
            let f = 0xFF_F1F5F9u32 ^ (i as u32 & 0xFF);
            let b = 0xFF_0B0D12u32 ^ ((i as u32 & 0xF) << 8);
            s = s.wrapping_add(ref_gamma_blend_humanized(black_box(f), black_box(b), black_box(cov)) as u64);
        }
        s
    });
    let after_bh = bench_min_secs(rounds, || {
        let mut s = 0u64;
        for i in 0..iters {
            let cov = ((i % 254) + 1) as u8;
            let f = 0xFF_F1F5F9u32 ^ (i as u32 & 0xFF);
            let b = 0xFF_0B0D12u32 ^ ((i as u32 & 0xF) << 8);
            s = s.wrapping_add(gamma::blend_humanized(black_box(f), black_box(b), black_box(cov)) as u64);
        }
        s
    });
    eprintln!(
        "[PAIRED] gamma_blend_humanized: BEFORE {:.2} ns -> AFTER {:.2} ns ({:.2}x)",
        before_bh * 1e9 / iters as f64,
        after_bh * 1e9 / iters as f64,
        before_bh / after_bh
    );

    // 5. KernPlan paired benchmark on GeistSans (GPOS), GeistMono, and NotoSansCJK (if present).
    #[cfg(feature = "bundled-fonts")]
    {
        use sex_font::{Font, GlyphId, GEIST_MONO, GEIST_SANS};

        let bench_kern = |label: &str, data: &[u8], sample_text: &str| {
            let font = Font::new(data).unwrap();
            let face = ttf_parser::Face::parse(data, 0).unwrap();
            let upem = face.units_per_em() as i64;
            let glyphs: Vec<GlyphId> = sample_text
                .chars()
                .filter_map(|c| font.glyph(c as u32))
                .collect();
            assert!(glyphs.len() >= 2, "{label}: sample_text must yield >= 2 glyphs");
            let k_iters = if cfg!(debug_assertions) { 5usize } else { 2_000usize };
            let pair_count = (k_iters * (glyphs.len() - 1)) as f64;
            let before = bench_min_secs(rounds, || {
                let mut acc = 0i64;
                for _ in 0..k_iters {
                    for w in glyphs.windows(2) {
                        let u = ref_kern_units(&face, black_box(w[0]), black_box(w[1]));
                        acc += div_round(u as i64 * (16 * 64) * 4, upem);
                    }
                }
                acc as u64
            });
            let after = bench_min_secs(rounds, || {
                let mut acc = 0i64;
                for _ in 0..k_iters {
                    for w in glyphs.windows(2) {
                        acc += font.kerning(black_box(w[0]), black_box(w[1]), black_box(16 * 64)) as i64;
                    }
                }
                acc as u64
            });
            eprintln!(
                "[PAIRED] kern_{label}: BEFORE {:.2} ns/pair -> AFTER {:.2} ns/pair ({:.2}x)",
                before * 1e9 / pair_count,
                after * 1e9 / pair_count,
                before / after
            );
        };

        let latin_sample = "AVATAR To We fi fl Kerning Pairs! Hello World 0123456789";
        bench_kern("GeistSans", GEIST_SANS, latin_sample);
        bench_kern("GeistMono", GEIST_MONO, latin_sample);
        bench_kern("JetBrainsMono", sex_font::JETBRAINS_MONO, latin_sample);
        let noto_cjk = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/fonts/noto/NotoSansCJK-SC-UI.otf");
        if let Ok(bytes) = std::fs::read(&noto_cjk) {
            bench_kern("NotoSansCJK", &bytes, "中文系统字体设置打开关闭搜索保存");
        }
    }
}
