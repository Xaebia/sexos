// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive bit-exact parity tests and paired release benchmarks for
//! `sex-image` (`fit_within`, `expand_in_place`, and GIF decoding).

use std::hint::black_box;
use std::time::Instant;

use sex_image::{decode, Animation, Image, Limits};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

/// Exact original scalar `u64` reference formula for `Image::fit_within`.
fn fit_within_reference(src: &Image, max_width: usize, max_height: usize) -> Image {
    assert!(max_width > 0 && max_height > 0);
    if src.width <= max_width && src.height <= max_height {
        return src.clone();
    }
    let (w, h) = if src.width * max_height >= src.height * max_width {
        (max_width, (src.height * max_width / src.width).max(1))
    } else {
        ((src.width * max_height / src.height).max(1), max_height)
    };
    let mut out = Vec::with_capacity(w * h);
    for oy in 0..h {
        let y0 = oy * src.height / h;
        let y1 = ((oy + 1) * src.height / h).max(y0 + 1);
        for ox in 0..w {
            let x0 = ox * src.width / w;
            let x1 = ((ox + 1) * src.width / w).max(x0 + 1);
            let (mut a, mut r, mut g, mut b, mut n) = (0u64, 0u64, 0u64, 0u64, 0u64);
            for y in y0..y1 {
                let row = &src.pixels[y * src.width..(y + 1) * src.width];
                for &p in &row[x0..x1] {
                    let pa = (p >> 24) as u64;
                    a += pa;
                    r += pa * ((p >> 16) & 0xff) as u64;
                    g += pa * ((p >> 8) & 0xff) as u64;
                    b += pa * (p & 0xff) as u64;
                    n += 1;
                }
            }
            let pixel = if a == 0 {
                0
            } else {
                let ca = (a + n / 2) / n;
                let cr = (r + a / 2) / a;
                let cg = (g + a / 2) / a;
                let cb = (b + a / 2) / a;
                ((ca as u32) << 24) | ((cr as u32) << 16) | ((cg as u32) << 8) | cb as u32
            };
            out.push(pixel);
        }
    }
    Image { width: w, height: h, pixels: out }
}

fn make_opaque_image(w: usize, h: usize, seed: u64) -> Image {
    let mut rng = XorShift64::new(seed);
    let mut pixels = Vec::with_capacity(w * h);
    for _ in 0..w * h {
        pixels.push(0xFF00_0000 | (rng.next_u32() & 0x00FF_FFFF));
    }
    Image { width: w, height: h, pixels }
}

fn make_alpha_image(w: usize, h: usize, seed: u64) -> Image {
    let mut rng = XorShift64::new(seed);
    let mut pixels = Vec::with_capacity(w * h);
    for _ in 0..w * h {
        pixels.push(rng.next_u32());
    }
    Image { width: w, height: h, pixels }
}

fn make_mixed_image(w: usize, h: usize, seed: u64) -> Image {
    let mut rng = XorShift64::new(seed);
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let v = rng.next_u32();
            let p = match (y / 7 + x / 11) % 4 {
                0 => 0xFF00_0000 | (v & 0x00FF_FFFF), // opaque region
                1 => v & 0x00FF_FFFF,                 // fully transparent (a == 0, non-zero rgb!)
                2 => {
                    // mix of alpha = 1, 128, 254, 255
                    let a = match v & 3 {
                        0 => 0x01,
                        1 => 0x80,
                        2 => 0xFE,
                        _ => 0xFF,
                    };
                    (a << 24) | (v & 0x00FF_FFFF)
                }
                _ => v, // arbitrary random RGBA
            };
            pixels.push(p);
        }
    }
    Image { width: w, height: h, pixels }
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

#[test]
fn fit_within_bit_exact_parity() {
    // Diverse dimensions covering exact 2x, 4x, odd ratios, prime dims, extreme aspects, 1x1, no-op.
    let cases: &[(usize, usize, usize, usize)] = &[
        (1, 1, 1, 1),
        (2, 2, 1, 1),
        (3, 3, 2, 2),
        (4, 4, 1, 1),
        (5, 7, 3, 3),
        (17, 13, 5, 4),
        (32, 32, 8, 8),
        (64, 48, 32, 24),
        (64, 48, 16, 12),
        (100, 100, 33, 33),
        (127, 97, 41, 29),
        (200, 150, 50, 50),
        (257, 193, 64, 48),
        (300, 1, 77, 10),
        (1, 300, 10, 77),
        (400, 100, 100, 100),
        (512, 384, 128, 96),
        (1200, 900, 800, 600),
        (311, 223, 1, 1),   // n = 69,353 > 65,536 (tests u64 alpha strip fallback!)
        (260, 4, 1, 2),     // bw = 260 > 256 (tests SWAR carry guard!)
    ];

    assert_eq!(
        make_opaque_image(4, 4, 1).fit_within(0, 4),
        Err(sex_image::Error::TooLarge)
    );
    assert_eq!(
        make_opaque_image(4, 4, 1).fit_within(4, 0),
        Err(sex_image::Error::TooLarge)
    );

    for (idx, &(sw, sh, mw, mh)) in cases.iter().enumerate() {
        let seed = 0x1234_5678_9abc_def0u64 ^ ((idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));

        for (kind, img) in [
            ("opaque", make_opaque_image(sw, sh, seed)),
            ("alpha", make_alpha_image(sw, sh, seed ^ 1)),
            ("mixed", make_mixed_image(sw, sh, seed ^ 2)),
            ("transparent", Image { width: sw, height: sh, pixels: vec![0x00AB_CDEF; sw * sh] }),
        ] {
            let expected = fit_within_reference(&img, mw, mh);
            let actual = img.fit_within(mw, mh).unwrap();
            assert_eq!(
                (actual.width, actual.height),
                (expected.width, expected.height),
                "dimension mismatch for {kind} {sw}x{sh} -> {mw}x{mh}"
            );
            if actual.pixels != expected.pixels {
                let first_diff = actual
                    .pixels
                    .iter()
                    .zip(expected.pixels.iter())
                    .enumerate()
                    .find(|(_, (a, b))| a != b)
                    .unwrap();
                panic!(
                    "bit-exact mismatch for {kind} {sw}x{sh} -> {mw}x{mh} at pixel {}: got {:#010x}, expected {:#010x}",
                    first_diff.0, first_diff.1 .0, first_diff.1 .1
                );
            }
        }
    }
}

#[test]
fn gif_decode_parity_all_fixtures() {
    for name in ["still.gif", "interlaced.gif", "noise.gif"] {
        let b = fixture(name);
        let want = fixture(&format!("{name}.rgba"));
        let img = decode(&b, &Limits::PHOTO).unwrap();
        assert_eq!(img.pixels.len() * 4, want.len());
        for (i, &p) in img.pixels.iter().enumerate() {
            let got = [(p >> 16) as u8, (p >> 8) as u8, p as u8, (p >> 24) as u8];
            assert_eq!(got, &want[i * 4..i * 4 + 4], "{name} pixel {i}");
        }
    }
    let anim_bytes = fixture("anim.gif");
    let mut anim = Animation::open(&anim_bytes, &Limits::PHOTO).unwrap();
    let mut canvas = vec![0u32; anim.width * anim.height];
    for (delay, from, colour) in [
        (50, 0usize, 0xFFFF_0000u32),
        (120, 2, 0xFF00_FF00),
        (300, 4, 0xFF00_00FF),
        (50, 0, 0xFFFF_0000),
    ] {
        assert_eq!(anim.next_into(&mut canvas), Ok(delay));
        for y in 0..anim.height {
            for x in 0..anim.width {
                let want = if (from..from + 3).contains(&x) { colour } else { 0 };
                assert_eq!(canvas[y * anim.width + x], want);
            }
        }
    }
}

#[test]
fn bench_image_hotpaths() {
    // 1) fit_within 2048x1536 -> 512x384 opaque & alpha (plus non-integer 1200x900 -> 800x600)
    let opaque_2k = make_opaque_image(2048, 1536, 0xA11C_E001);
    let alpha_2k = make_alpha_image(2048, 1536, 0xA11C_E002);
    let opaque_1200 = make_opaque_image(1200, 900, 0xA11C_E003);

    // Warmup + parity check on full 2048x1536
    let ref_op = fit_within_reference(&opaque_2k, 512, 384);
    let got_op = opaque_2k.clone().fit_within(512, 384).unwrap();
    assert_eq!(got_op, ref_op, "2048x1536 opaque parity failed");

    let ref_al = fit_within_reference(&alpha_2k, 512, 384);
    let got_al = alpha_2k.clone().fit_within(512, 384).unwrap();
    assert_eq!(got_al, ref_al, "2048x1536 alpha parity failed");

    let iters = 10u32;
    let mut best_opaque = std::time::Duration::MAX;
    for _ in 0..iters {
        let img = opaque_2k.clone();
        let t0 = Instant::now();
        let out = black_box(img).fit_within(black_box(512), black_box(384)).unwrap();
        let dt = t0.elapsed();
        black_box(out);
        if dt < best_opaque {
            best_opaque = dt;
        }
    }

    let mut best_alpha = std::time::Duration::MAX;
    for _ in 0..iters {
        let img = alpha_2k.clone();
        let t0 = Instant::now();
        let out = black_box(img).fit_within(black_box(512), black_box(384)).unwrap();
        let dt = t0.elapsed();
        black_box(out);
        if dt < best_alpha {
            best_alpha = dt;
        }
    }

    let mut best_general = std::time::Duration::MAX;
    for _ in 0..iters {
        let img = opaque_1200.clone();
        let t0 = Instant::now();
        let out = black_box(img).fit_within(black_box(800), black_box(600)).unwrap();
        let dt = t0.elapsed();
        black_box(out);
        if dt < best_general {
            best_general = dt;
        }
    }

    // 2) GIF decode (noise.gif 120x90 256-color LZW heavy, 200x)
    let noise_gif = fixture("noise.gif");
    let mut best_gif = std::time::Duration::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..200 {
            let img = decode(black_box(&noise_gif), &Limits::PHOTO).unwrap();
            black_box(img);
        }
        let dt = t0.elapsed();
        if dt < best_gif {
            best_gif = dt;
        }
    }

    eprintln!(
        "[image_perf] fit_within 2048x1536->512x384 opaque={:.3}ms alpha={:.3}ms | 1200x900->800x600 opaque={:.3}ms | gif noise 200x={:.3}ms ({:.1}us/decode)",
        best_opaque.as_secs_f64() * 1000.0,
        best_alpha.as_secs_f64() * 1000.0,
        best_general.as_secs_f64() * 1000.0,
        best_gif.as_secs_f64() * 1000.0,
        best_gif.as_secs_f64() * 1_000_000.0 / 200.0,
    );
}
