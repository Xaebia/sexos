// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity tests and `--release` microbenchmarks for `sex_image::view`.

use sex_image::view::{clamp_pan, rotate_into, scaled, view_into};
use std::hint::black_box;
use std::time::Instant;

/// Reference scalar `rotate_into` (exact original algorithm).
fn ref_rotate_into(
    src: &[u32],
    (w, h): (usize, usize),
    turns: u8,
    dst: &mut [u32],
) -> (usize, usize) {
    let turns = turns % 4;
    let (ow, oh) = if turns % 2 == 1 { (h, w) } else { (w, h) };
    for y in 0..h {
        for x in 0..w {
            let (nx, ny) = match turns {
                0 => (x, y),
                1 => (h - 1 - y, x),
                2 => (w - 1 - x, h - 1 - y),
                _ => (y, w - 1 - x),
            };
            dst[ny * ow + nx] = src[y * w + x];
        }
    }
    (ow, oh)
}

/// Reference scalar `view_into` (exact original algorithm).
fn ref_view_into(
    src: &[u32],
    (w, h): (usize, usize),
    pct: u32,
    pan: (usize, usize),
    out: &mut [u32],
    (aw, ah): (usize, usize),
) -> (usize, usize) {
    let (sw, sh) = scaled((w, h), pct);
    let (ow, oh) = (sw.min(aw), sh.min(ah));
    for oy in 0..oh {
        let sy = ((pan.1 + oy) * h / sh).min(h - 1);
        let row = &src[sy * w..sy * w + w];
        for ox in 0..ow {
            let sx = ((pan.0 + ox) * w / sw).min(w - 1);
            out[oy * ow + ox] = row[sx];
        }
    }
    (ow, oh)
}

/// Deterministic synthetic pixel buffer where every `(x, y)` has a distinct `0xAARRGGBB` value.
fn make_image(w: usize, h: usize) -> Vec<u32> {
    let mut buf = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let v = ((x as u32).wrapping_mul(2654435761))
                ^ ((y as u32).wrapping_mul(2246822519))
                ^ 0xFF00_0000;
            buf.push(v);
        }
    }
    buf
}

#[test]
fn rotate_into_bit_exact_all_turns_and_dimensions() {
    let dims: &[(usize, usize)] = &[
        (0, 0),
        (0, 5),
        (5, 0),
        (1, 1),
        (1, 17),
        (17, 1),
        (3, 2),
        (7, 13),
        (15, 17),
        (16, 16),
        (17, 16),
        (16, 17),
        (31, 33),
        (32, 32),
        (65, 33),
        (257, 193),
    ];

    const SENTINEL: u32 = 0xDEAD_BEEF;

    for &(w, h) in dims {
        let src = make_image(w, h);
        let len = w * h;
        for turns in [0u8, 1, 2, 3, 4, 5, 6, 7, 255] {
            // Extra tail guards ensure we never write past `w * h`.
            let mut got = vec![SENTINEL; len + 17];
            let mut expected = vec![SENTINEL; len + 17];

            let got_dim = rotate_into(&src, (w, h), turns, &mut got);
            let exp_dim = ref_rotate_into(&src, (w, h), turns, &mut expected);

            assert_eq!(got_dim, exp_dim, "dim mismatch for ({w}x{h}) turns={turns}");
            assert_eq!(
                got, expected,
                "pixel mismatch for ({w}x{h}) turns={turns}"
            );
        }
    }
}

#[test]
fn view_into_bit_exact_zooms_pans_and_bounds() {
    let dims: &[(usize, usize)] = &[
        (1, 1),
        (3, 2),
        (7, 13),
        (65, 33),
        (257, 193),
    ];
    let pcts: &[u32] = &[10, 25, 33, 50, 67, 75, 100, 125, 150, 200, 300, 400, 800];
    let areas: &[(usize, usize)] = &[
        (0, 0),
        (0, 10),
        (10, 0),
        (1, 1),
        (5, 7),
        (32, 24),
        (120, 90),
        (300, 250),
    ];

    const BG_SENTINEL: u32 = 0x1234_5678;

    for &(w, h) in dims {
        let src = make_image(w, h);
        for &pct in pcts {
            let (sw, sh) = scaled((w, h), pct);
            for &(aw, ah) in areas {
                let clamped_pans = [
                    clamp_pan((-50, -30), (sw, sh), (aw, ah)),
                    clamp_pan((0, 0), (sw, sh), (aw, ah)),
                    clamp_pan(((sw / 3) as isize, (sh / 3) as isize), (sw, sh), (aw, ah)),
                    clamp_pan((sw as isize + 100, sh as isize + 100), (sw, sh), (aw, ah)),
                ];
                // Also test raw unclamped pans (beyond scaled edge) to verify clamping parity.
                let extra_pans = [
                    (sw.saturating_add(5), 0),
                    (0, sh.saturating_add(5)),
                    (sw / 2 + 7, sh / 2 + 3),
                ];

                for pan in clamped_pans.into_iter().chain(extra_pans) {
                    let (ow, oh) = (sw.min(aw), sh.min(ah));
                    let buf_len = (aw.max(ow) * ah.max(oh)).max(ow * oh) + 19;
                    let mut got = vec![BG_SENTINEL; buf_len];
                    let mut expected = vec![BG_SENTINEL; buf_len];

                    let got_dim = view_into(&src, (w, h), pct, pan, &mut got, (aw, ah));
                    let exp_dim = ref_view_into(&src, (w, h), pct, pan, &mut expected, (aw, ah));

                    assert_eq!(
                        got_dim, exp_dim,
                        "dim mismatch src=({w}x{h}) pct={pct} area=({aw}x{ah}) pan={pan:?}"
                    );
                    assert_eq!(
                        got, expected,
                        "pixel mismatch src=({w}x{h}) pct={pct} area=({aw}x{ah}) pan={pan:?}"
                    );
                    // Background tail past `ow * oh` must remain untouched.
                    assert!(
                        got[ow * oh..].iter().all(|&p| p == BG_SENTINEL),
                        "out-of-bounds background fill corrupted for ({w}x{h}) pct={pct} area=({aw}x{ah})"
                    );
                }
            }
        }
    }
}

#[test]
fn view_into_bit_exact_wide_multi_strip() {
    // Exercise output widths > 2048 so strip-tiled X-LUT is exhaustively verified.
    let (w, h) = (3840, 17);
    let src = make_image(w, h);
    for (pct, aw, ah, raw_pan) in [
        (75u32, 2560usize, 13usize, (123isize, 2isize)),
        (100, 3000, 17, (500, 0)),
        (150, 4103, 19, (999, 5)),
        (200, 4096, 11, (-10, 4)),
    ] {
        let (sw, sh) = scaled((w, h), pct);
        let pan = clamp_pan(raw_pan, (sw, sh), (aw, ah));
        let (ow, oh) = (sw.min(aw), sh.min(ah));
        let mut got = vec![0xCAFE_BABE; ow * oh + 13];
        let mut expected = vec![0xCAFE_BABE; ow * oh + 13];

        let gd = view_into(&src, (w, h), pct, pan, &mut got, (aw, ah));
        let ed = ref_view_into(&src, (w, h), pct, pan, &mut expected, (aw, ah));
        assert_eq!(gd, ed);
        assert_eq!(got, expected);
    }
}

fn measure_us<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> (f64, f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos() as f64 / 1_000.0);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let min = samples[0];
    let p50 = samples[samples.len() / 2];
    let p99 = samples[((samples.len() - 1) * 99) / 100];
    (min, p50, p99)
}

#[test]
fn bench_view_and_rotate() {
    // Keep debug test runs fast while collecting full statistics in `--release`.
    let (warmup, iters) = if cfg!(debug_assertions) { (1, 3) } else { (5, 40) };

    // 1. view_into: 4K (3840x2160) -> 1080p (1920x1080) zoomed pan/scroll
    let (vw, vh) = (3840, 2160);
    let src_4k = make_image(vw, vh);
    let mut out_ref = vec![0u32; 1920 * 1080];
    let mut out_opt = vec![0u32; 1920 * 1080];

    for (label, pct, raw_pan) in [
        ("view_into 4K->1080p pct=75 (zoom<1 pan)", 75u32, (417isize, 233isize)),
        ("view_into 4K->1080p pct=100 (1:1 pan)", 100u32, (960isize, 540isize)),
        ("view_into 4K->1080p pct=150 (zoom>1 pan)", 150u32, (1337isize, 777isize)),
    ] {
        let pan = clamp_pan(raw_pan, scaled((vw, vh), pct), (1920, 1080));
        let (bmin, bp50, bp99) = measure_us(warmup, iters, || {
            let dim = ref_view_into(
                black_box(&src_4k),
                black_box((vw, vh)),
                black_box(pct),
                black_box(pan),
                black_box(&mut out_ref),
                black_box((1920, 1080)),
            );
            black_box(dim);
            black_box(out_ref[0]);
        });
        let (amin, ap50, ap99) = measure_us(warmup, iters, || {
            let dim = view_into(
                black_box(&src_4k),
                black_box((vw, vh)),
                black_box(pct),
                black_box(pan),
                black_box(&mut out_opt),
                black_box((1920, 1080)),
            );
            black_box(dim);
            black_box(out_opt[0]);
        });
        assert_eq!(out_opt, out_ref, "benchmark parity mismatch for {label}");
        eprintln!(
            "[BENCH] {label}:\n  BEFORE min={bmin:.1}us p50={bp50:.1}us p99={bp99:.1}us\n  AFTER  min={amin:.1}us p50={ap50:.1}us p99={ap99:.1}us  (min {:.2}x, p50 {:.2}x)",
            bmin / amin,
            bp50 / ap50
        );
    }

    // 2. rotate_into: 2048x1536 for 90 deg, 270 deg (and 0/180 deg)
    let (rw, rh) = (2048, 1536);
    let src_rot = make_image(rw, rh);
    let mut dst_ref = vec![0u32; rw * rh];
    let mut dst_opt = vec![0u32; rw * rh];

    for (label, turns) in [
        ("rotate_into 2048x1536 90deg", 1u8),
        ("rotate_into 2048x1536 270deg", 3u8),
        ("rotate_into 2048x1536 180deg", 2u8),
        ("rotate_into 2048x1536 0deg", 0u8),
    ] {
        let (bmin, bp50, bp99) = measure_us(warmup, iters, || {
            let dim = ref_rotate_into(
                black_box(&src_rot),
                black_box((rw, rh)),
                black_box(turns),
                black_box(&mut dst_ref),
            );
            black_box(dim);
            black_box(dst_ref[0]);
        });
        let (amin, ap50, ap99) = measure_us(warmup, iters, || {
            let dim = rotate_into(
                black_box(&src_rot),
                black_box((rw, rh)),
                black_box(turns),
                black_box(&mut dst_opt),
            );
            black_box(dim);
            black_box(dst_opt[0]);
        });
        assert_eq!(dst_opt, dst_ref, "benchmark parity mismatch for {label}");
        eprintln!(
            "[BENCH] {label}:\n  BEFORE min={bmin:.1}us p50={bp50:.1}us p99={bp99:.1}us\n  AFTER  min={amin:.1}us p50={ap50:.1}us p99={ap99:.1}us  (min {:.2}x, p50 {:.2}x)",
            bmin / amin,
            bp50 / ap50
        );
    }
}
