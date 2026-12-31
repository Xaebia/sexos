// SPDX-License-Identifier: GPL-3.0-only
//! Falsification micro-benchmark and pixel-parity test suite for `sex-web` painting:
//! 1. Dense text + alpha-blended boxes across `1280x800` (opaque & semi-transparent,
//!    plus `premul: true` surface exercising `blend`, `blend_premul`, `Target::coverage`).
//! 2. `400x400` CSS-rotated (`transform: rotate(23deg)`) box (`paint_turned`).
//! 3. Scaled `640x360 -> 1280x720` bilinear image paint (`paint_image_as`, opaque & alpha),
//!    plus 1:1 `1280x720` blit and `1280x720 -> 640x360` downscale.

use core::hint::black_box;
use sex_web::sex_html::layout::{FontKey, Item, Page};
use sex_web::{paint, paint_image, Fonts, Image, Target};
use std::time::Instant;

fn fnv1a64(pixels: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &p in pixels {
        for b in p.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn percentile(sorted: &[u128], p: f64) -> u128 {
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn bench_ns(warmup: usize, iters: usize, mut f: impl FnMut()) -> (u128, u128, u128) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos());
    }
    samples.sort_unstable();
    (
        samples[0],
        percentile(&samples, 0.50),
        percentile(&samples, 0.99),
    )
}

fn blank_page(w: i32, h: i32, bg: u32) -> Page {
    Page {
        width: w,
        height: h,
        background: bg,
        title: String::new(),
        items: Vec::new(),
        links: Vec::new(),
        anchors: Vec::new(),
        boxes: Vec::new(),
        layers: Vec::new(),
        clips: Vec::new(),
        item_clips: Vec::new(),
        stickies: Vec::new(),
        item_sticky: Vec::new(),
        transforms: Vec::new(),
        item_transform: Vec::new(),
        a11y: Default::default(),
    }
}

fn build_dense_text_and_alpha_page(w: i32, h: i32) -> Page {
    let mut page = blank_page(w, h, 0xFFF4_F6F9);

    // Layer 1: semi-transparent overlapping boxes (flat + rounded corners).
    let alphas = [0x80u32, 0x4Cu32, 0xB3u32, 0x66u32, 0xCCu32, 0x33u32];
    let colors = [
        0x001E_66F5u32,
        0x00D2_0F39,
        0x0040_A02B,
        0x00DF_8E1D,
        0x0088_39EF,
        0x0017_9299,
    ];
    for i in 0..18 {
        let col = i % 3;
        let row = i / 3;
        let x = 24 + col * 410 + (row % 2) * 20;
        let y = 16 + row * 126;
        let color = (alphas[i as usize % alphas.len()] << 24) | colors[i as usize % colors.len()];
        let radius = if i % 2 == 0 { 0 } else { 14 };
        page.items.push(Item::Rect {
            x,
            y,
            w: 380,
            h: 112,
            color,
            radius,
        });
    }

    // Layer 2: dense text runs (opaque regular, bold, italic, mono + semi-transparent).
    let line = "The quick brown fox jumps over 1234567890 lazy dogs — SWAR alpha paint benchmark!";
    let fonts = [
        FontKey { size: 16, bold: false, italic: false, mono: false, face: 0 },
        FontKey { size: 16, bold: true, italic: false, mono: false, face: 0 },
        FontKey { size: 15, bold: false, italic: true, mono: false, face: 0 },
        FontKey { size: 14, bold: false, italic: false, mono: true, face: 0 },
    ];
    for row in 0..36 {
        let baseline = 26 + row * 21;
        let font = fonts[row as usize % fonts.len()];
        let color = match row % 5 {
            0 | 1 | 2 => 0xFF1A_1F2B, // opaque text (common case)
            3 => 0x9920_3A68,         // 60% alpha text
            _ => 0x66A8_2244,         // 40% alpha text
        };
        page.items.push(Item::Text {
            x: 32,
            baseline,
            font,
            color,
            text: String::from(line),
            underline: false,
            strike: false,
        });
        page.items.push(Item::Text {
            x: 660,
            baseline,
            font,
            color,
            text: String::from(line),
            underline: false,
            strike: false,
        });
    }
    page
}

fn build_rotated_page(fonts: &Fonts) -> Page {
    let html = r#"
    <body style="margin:0;background:#eef2f7">
      <div style="margin:180px 0 0 180px;width:400px;height:400px;background:#1e3a5f;border-radius:16px;transform:rotate(23deg);padding:16px;color:#ffffff">
        <div style="width:360px;height:84px;background:rgba(240,98,146,0.75);border-radius:10px;padding:10px;font-size:20px">
          <b>Rotated 400x400 Header Panel</b>
        </div>
        <div style="margin-top:14px;width:360px;height:120px;background:rgba(79,195,247,0.65);border-radius:8px;padding:10px;font-size:15px;color:#0f172a">
          Bilinear affine rotated layer sampling across dense text and translucent nested blocks at 23 degrees.
        </div>
        <div style="margin-top:14px;width:360px;height:110px;background:rgba(129,199,132,0.85);padding:10px;font-size:14px;color:#111827">
          Incremental 32.16 fixed-point stepping eliminates per-pixel floorf and floating-point inverse transforms.
        </div>
      </div>
    </body>
    "#;
    sex_web::sex_html::render(html, 800, 800, fonts)
}

fn make_test_image(w: usize, h: usize, opaque: bool) -> Image {
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 255 / w.max(1)) ^ ((y & 31) * 7)) as u32 & 0xFF;
            let g = ((y * 255 / h.max(1)) + ((x & 15) * 9)) as u32 & 0xFF;
            let b = (((x + y) * 3) ^ (x.wrapping_mul(17) >> 3)) as u32 & 0xFF;
            let a = if opaque {
                0xFFu32
            } else {
                match (x + y) % 8 {
                    0 => 0,
                    1 | 2 => 0xFF,
                    m => (m as u32 * 31 + 20) & 0xFF,
                }
            };
            pixels.push((a << 24) | (r << 16) | (g << 8) | b);
        }
    }
    Image { width: w, height: h, pixels }
}

#[test]
fn bench_paint_swar_workloads() {
    let (warmup, iters) = if cfg!(debug_assertions) {
        (1, 2)
    } else {
        (4, 25)
    };

    let mut fonts = Fonts::new().expect("bundled fonts");

    // --- 1A. Dense text + alpha-blended boxes across 1280x800 (opaque target) ---
    let page_dense = build_dense_text_and_alpha_page(1280, 800);
    let mut px_dense = vec![0u32; 1280 * 800];
    // Pre-warm glyph cache before timing paint.
    {
        let mut t = Target {
            pixels: &mut px_dense,
            width: 1280,
            height: 800,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 1280,
        };
        paint(&page_dense, &mut fonts, &mut t, None);
    }
    let digest_dense = fnv1a64(&px_dense);
    let (d_min, d_p50, d_p99) = bench_ns(warmup, iters, || {
        let mut t = Target {
            pixels: &mut px_dense,
            width: 1280,
            height: 800,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 1280,
        };
        paint(&page_dense, &mut fonts, &mut t, None);
        black_box(t.pixels[0]);
        black_box(t.pixels[t.pixels.len() - 1]);
    });

    // --- 1B. Dense text + alpha-blended boxes on premul target (640x400) ---
    let page_premul = build_dense_text_and_alpha_page(640, 400);
    let mut px_premul = vec![0u32; 640 * 400];
    {
        let mut t = Target {
            pixels: &mut px_premul,
            width: 640,
            height: 400,
            scroll: 0,
            top: 0,
            premul: true,
            clip: None,
            stride: 640,
        };
        paint(&page_premul, &mut fonts, &mut t, None);
    }
    let digest_premul = fnv1a64(&px_premul);
    let (p_min, p_p50, p_p99) = bench_ns(warmup, iters, || {
        let mut t = Target {
            pixels: &mut px_premul,
            width: 640,
            height: 400,
            scroll: 0,
            top: 0,
            premul: true,
            clip: None,
            stride: 640,
        };
        paint(&page_premul, &mut fonts, &mut t, None);
        black_box(t.pixels[0]);
        black_box(t.pixels[t.pixels.len() - 1]);
    });

    // --- 2. 400x400 CSS-rotated (23deg) box (`paint_turned`) ---
    let page_rot = build_rotated_page(&fonts);
    let mut px_rot = vec![0u32; 800 * 800];
    {
        let mut t = Target {
            pixels: &mut px_rot,
            width: 800,
            height: 800,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 800,
        };
        paint(&page_rot, &mut fonts, &mut t, None);
    }
    let digest_rot = fnv1a64(&px_rot);
    let (r_min, r_p50, r_p99) = bench_ns(warmup, iters, || {
        let mut t = Target {
            pixels: &mut px_rot,
            width: 800,
            height: 800,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 800,
        };
        paint(&page_rot, &mut fonts, &mut t, None);
        black_box(t.pixels[400 * 800 + 400]);
    });

    // --- 3A. Scaled 640x360 -> 1280x720 bilinear opaque image (`paint_image_as`) ---
    let img_opaque = make_test_image(640, 360, true);
    let mut px_img = vec![0x0022_3344u32; 1280 * 720];
    {
        let mut t = Target {
            pixels: &mut px_img,
            width: 1280,
            height: 720,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 1280,
        };
        paint_image(&mut t, &img_opaque, 0, 0, 1280, 720);
    }
    let digest_img_opaque = fnv1a64(&px_img);
    let (io_min, io_p50, io_p99) = bench_ns(warmup, iters, || {
        let mut t = Target {
            pixels: &mut px_img,
            width: 1280,
            height: 720,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 1280,
        };
        paint_image(&mut t, &img_opaque, 0, 0, 1280, 720);
        black_box(t.pixels[0]);
        black_box(t.pixels[t.pixels.len() - 1]);
    });

    // --- 3B. Scaled 640x360 -> 1280x720 bilinear alpha image (`paint_image_as`) ---
    let img_alpha = make_test_image(640, 360, false);
    px_img.fill(0x0022_3344u32);
    {
        let mut t = Target {
            pixels: &mut px_img,
            width: 1280,
            height: 720,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 1280,
        };
        paint_image(&mut t, &img_alpha, 0, 0, 1280, 720);
    }
    let digest_img_alpha = fnv1a64(&px_img);
    let (ia_min, ia_p50, ia_p99) = bench_ns(warmup, iters, || {
        px_img.fill(0x0022_3344u32);
        let mut t = Target {
            pixels: &mut px_img,
            width: 1280,
            height: 720,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 1280,
        };
        paint_image(&mut t, &img_alpha, 0, 0, 1280, 720);
        black_box(t.pixels[0]);
        black_box(t.pixels[t.pixels.len() - 1]);
    });

    // --- 3C. 1:1 1280x720 opaque image blit ---
    let img_1to1 = make_test_image(1280, 720, true);
    px_img.fill(0);
    {
        let mut t = Target {
            pixels: &mut px_img,
            width: 1280,
            height: 720,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 1280,
        };
        paint_image(&mut t, &img_1to1, 0, 0, 1280, 720);
    }
    let digest_img_1to1 = fnv1a64(&px_img);
    let (i1_min, i1_p50, i1_p99) = bench_ns(warmup, iters, || {
        let mut t = Target {
            pixels: &mut px_img,
            width: 1280,
            height: 720,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 1280,
        };
        paint_image(&mut t, &img_1to1, 0, 0, 1280, 720);
        black_box(t.pixels[0]);
        black_box(t.pixels[t.pixels.len() - 1]);
    });

    eprintln!("BENCH_DENSE_TEXT_ALPHA_1280x800_ns:   min={d_min} p50={d_p50} p99={d_p99} fnv1a64=0x{digest_dense:016x}");
    eprintln!("BENCH_PREMUL_TEXT_ALPHA_640x400_ns:   min={p_min} p50={p_p50} p99={p_p99} fnv1a64=0x{digest_premul:016x}");
    eprintln!("BENCH_ROTATED_400x400_23DEG_ns:       min={r_min} p50={r_p50} p99={r_p99} fnv1a64=0x{digest_rot:016x}");
    eprintln!("BENCH_IMG_640x360_TO_1280x720_OPQ_ns: min={io_min} p50={io_p50} p99={io_p99} fnv1a64=0x{digest_img_opaque:016x}");
    eprintln!("BENCH_IMG_640x360_TO_1280x720_ALP_ns: min={ia_min} p50={ia_p50} p99={ia_p99} fnv1a64=0x{digest_img_alpha:016x}");
    eprintln!("BENCH_IMG_1280x720_1TO1_OPQ_ns:       min={i1_min} p50={i1_p50} p99={i1_p99} fnv1a64=0x{digest_img_1to1:016x}");

    // --- Component breakdown for 1A (alpha boxes vs text runs) ---
    let mut page_boxes = blank_page(1280, 800, 0xFFF4_F6F9);
    let mut page_text = blank_page(1280, 800, 0xFFF4_F6F9);
    for item in &page_dense.items {
        match item {
            Item::Rect { .. } => page_boxes.items.push(item.clone()),
            Item::Text { .. } => page_text.items.push(item.clone()),
            _ => {}
        }
    }
    let (bx_min, bx_p50, _) = bench_ns(warmup, iters, || {
        let mut t = Target {
            pixels: &mut px_dense,
            width: 1280,
            height: 800,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 1280,
        };
        paint(&page_boxes, &mut fonts, &mut t, None);
        black_box(t.pixels[0]);
    });
    let (tx_min, tx_p50, _) = bench_ns(warmup, iters, || {
        let mut t = Target {
            pixels: &mut px_dense,
            width: 1280,
            height: 800,
            scroll: 0,
            top: 0,
            premul: false,
            clip: None,
            stride: 1280,
        };
        paint(&page_text, &mut fonts, &mut t, None);
        black_box(t.pixels[0]);
    });
    eprintln!("BREAKDOWN_ALPHA_BOXES_ONLY_ns:        min={bx_min} p50={bx_p50}");
    eprintln!("BREAKDOWN_DENSE_TEXT_ONLY_ns:         min={tx_min} p50={tx_p50}");

    // Pin exact 0-LSB digests for bit-exact paths (dense text+alpha, premul, 1:1 blit).
    assert_eq!(digest_dense, 0x60718df15335c475, "dense text+alpha digest drifted from 0-LSB baseline");
    assert_eq!(digest_premul, 0x40ed1b6832934ef7, "premul text+alpha digest drifted from 0-LSB baseline");
    assert_eq!(digest_img_1to1, 0x30316877f271d951, "1:1 opaque image blit digest drifted from 0-LSB baseline");
}

#[test]
fn paint_turned_extreme_transform_never_panics_or_overflows() {
    let mut fonts = Fonts::new().expect("bundled fonts");
    let mut page = blank_page(400, 400, 0xFFFF_FFFF);
    // Extreme scale/translation matrices that would overflow naive 16.16 fixed point.
    page.transforms = vec![
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [1e-4, 0.0, 0.0, 1e-4, 0.0, 0.0],          // huge inverse scale (~1e4)
        [0.001, 0.0005, -0.0005, 0.001, 1e8, -1e8], // huge translation
        [1e-9, 0.0, 0.0, 1e-9, 0.0, 0.0],          // degenerate near-zero det
    ];
    for k in 1..page.transforms.len() {
        page.items.push(Item::Rect {
            x: 10,
            y: 10,
            w: 40,
            h: 40,
            color: 0xCCFF_2244,
            radius: 4,
        });
        page.item_transform.push(k as u16);
    }
    let mut pixels = vec![0u32; 400 * 400];
    let mut t = Target {
        pixels: &mut pixels,
        width: 400,
        height: 400,
        scroll: 0,
        top: 0,
        premul: false,
        clip: None,
        stride: 400,
    };
    paint(&page, &mut fonts, &mut t, None);
}
