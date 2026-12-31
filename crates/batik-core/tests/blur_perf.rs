// SPDX-License-Identifier: GPL-3.0-only
//! Correctness, edge-case, and numerical invariant tests for `box_blur` and `gaussian_blur`.

use batik_core::blend::{pack_argb, split_argb};
use batik_core::filters::{box_blur, gaussian_blur};

fn reference_box_blur(pixels: &[u32], width: usize, height: usize, radius: usize) -> Vec<u32> {
    if radius == 0 || width == 0 || height == 0 || pixels.len() < width * height {
        return pixels.to_vec();
    }
    let window_size = (2 * radius + 1) as u128;
    let mut temp = vec![0u32; width * height];
    let mut out = vec![0u32; width * height];

    for y in 0..height {
        for x in 0..width {
            let (mut sa, mut sr, mut sg, mut sb) = (0u128, 0u128, 0u128, 0u128);
            for d in -(radius as isize)..=(radius as isize) {
                let sx = (x as isize + d).clamp(0, width as isize - 1) as usize;
                let (a, r, g, b) = split_argb(pixels[y * width + sx]);
                sa += a as u128;
                sr += r as u128;
                sg += g as u128;
                sb += b as u128;
            }
            temp[y * width + x] = pack_argb(
                (sa / window_size) as u8,
                (sr / window_size) as u8,
                (sg / window_size) as u8,
                (sb / window_size) as u8,
            );
        }
    }

    for y in 0..height {
        for x in 0..width {
            let (mut sa, mut sr, mut sg, mut sb) = (0u128, 0u128, 0u128, 0u128);
            for d in -(radius as isize)..=(radius as isize) {
                let sy = (y as isize + d).clamp(0, height as isize - 1) as usize;
                let (a, r, g, b) = split_argb(temp[sy * width + x]);
                sa += a as u128;
                sr += r as u128;
                sg += g as u128;
                sb += b as u128;
            }
            out[y * width + x] = pack_argb(
                (sa / window_size) as u8,
                (sr / window_size) as u8,
                (sg / window_size) as u8,
                (sb / window_size) as u8,
            );
        }
    }

    out
}

fn lcg_image(w: usize, h: usize, mut seed: u64) -> Vec<u32> {
    let mut img = Vec::with_capacity(w * h);
    for _ in 0..w * h {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        img.push((seed >> 32) as u32);
    }
    img
}

#[test]
fn box_blur_bit_exact_across_shapes_and_radii() {
    let shapes = [(1, 1), (1, 13), (13, 1), (2, 3), (7, 5), (17, 19), (33, 29)];
    let radii = [0, 1, 2, 3, 7, 8, 9, 16, 17, 33, 64];
    for (w, h) in shapes {
        let img = lcg_image(w, h, (w * 100 + h) as u64 ^ 0xA55A);
        for r in radii {
            let got = box_blur(&img, w, h, r);
            let want = reference_box_blur(&img, w, h, r);
            assert_eq!(got, want, "box_blur mismatch for {w}x{h} r={r}");
        }
    }
}

#[test]
fn box_blur_and_gaussian_edge_cases() {
    assert_eq!(box_blur(&[], 0, 0, 3), Vec::<u32>::new());
    assert_eq!(box_blur(&[0xFF112233], 0, 1, 3), vec![0xFF112233]);
    assert_eq!(box_blur(&[0xFF112233], 1, 0, 3), vec![0xFF112233]);
    assert_eq!(box_blur(&[0xFF112233, 0xFF445566], 3, 3, 2), vec![0xFF112233, 0xFF445566]);

    // Huge radius exceeding u32 accumulator range must not panic or wrap.
    let tiny = vec![0xFF000000, 0xFFFFFFFF];
    let blurred_huge = box_blur(&tiny, 2, 1, 10_000_000);
    assert_eq!(blurred_huge.len(), 2);
    assert_eq!(split_argb(blurred_huge[0]).1, 127);

    // Gaussian non-finite, zero, negative, and huge sigma edge cases.
    let sample = lcg_image(9, 7, 0xC0FFEE);
    for bad in [0.0f32, -1.0, 0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(gaussian_blur(&sample, 9, 7, bad), sample);
    }
    assert_eq!(gaussian_blur(&[], 0, 5, 2.0), Vec::<u32>::new());
    assert_eq!(gaussian_blur(&[0xFF112233], 1, 1, 10.0), vec![0xFF112233]);
    assert_eq!(gaussian_blur(&sample[..10], 9, 7, 2.0), sample[..10].to_vec());

    let extreme = gaussian_blur(&sample, 9, 7, f32::MAX);
    assert_eq!(extreme.len(), sample.len());
}

#[test]
fn gaussian_constant_color_preserved_for_small_and_large_sigma() {
    let color = 0x7F3A9BC4u32;
    for (w, h) in [(1, 1), (1, 17), (17, 1), (25, 19)] {
        let flat = vec![color; w * h];
        for sigma in [0.2f32, 0.5, 1.0, 2.0, 4.0, 4.1, 6.0, 10.0, 40.0, 85.0, 200.0] {
            let out = gaussian_blur(&flat, w, h, sigma);
            assert!(
                out.iter().all(|&p| p == color),
                "flat color drift on {w}x{h} sigma={sigma}"
            );
        }
    }
}

#[test]
fn gaussian_impulse_symmetry_and_monotonic_spread() {
    let (w, h) = (65usize, 65usize);
    let c = 32usize;
    let mut img = vec![0x00000000u32; w * h];
    img[c * w + c] = 0xFFFFFFFF;

    let mut prev_peak = 255u8;
    for sigma in [0.8f32, 1.5, 3.0, 4.0, 6.0, 12.0] {
        let out = gaussian_blur(&img, w, h, sigma);
        let peak = split_argb(out[c * w + c]).1;
        assert!(peak <= prev_peak, "peak should decrease with sigma={sigma}");
        prev_peak = peak;

        // 4-way symmetry around the center impulse across all ARGB channels.
        for d in 1..16 {
            let right = out[c * w + (c + d)];
            let left = out[c * w + (c - d)];
            let down = out[(c + d) * w + c];
            let up = out[(c - d) * w + c];
            assert_eq!(left, right, "horizontal asymmetry at sigma={sigma} d={d}");
            assert_eq!(up, down, "vertical asymmetry at sigma={sigma} d={d}");
            // Intermediate u8 rounding between separable passes can introduce <= 1 LSB between X and Y.
            let (_, lr, _, _) = split_argb(left);
            let (_, ur, _, _) = split_argb(up);
            assert!(
                lr.abs_diff(ur) <= 1,
                "isotropic asymmetry > 1 LSB at sigma={sigma} d={d}: horiz={lr} vert={ur}"
            );
            let (a, r, g, b) = split_argb(right);
            assert_eq!((a, r, g, b), (r, r, r, r), "channel mismatch at sigma={sigma} d={d}");
        }
    }
}
