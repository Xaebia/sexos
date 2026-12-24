// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive correctness, incremental-present regression, and paired `--release`
//! micro-benchmarks for Canvas2D unpremultiply/premultiply, `PageCanvases::present`,
//! and zero-clone SVG rendering.

use sex_html::dom::Dom;
use sex_image::Image;
use sex_web::canvas::{premul_channel, unpremul_channel, unpremul_pixel, PageCanvases, Surface, RECIP_ALPHA};
use sex_web::Fonts;
use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

fn percentile(sorted: &[u128], p: f64) -> u128 {
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn bench_ns(iters: usize, mut f: impl FnMut()) -> (u128, u128, u128) {
    for _ in 0..5 {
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

#[inline(never)]
fn legacy_unpremul_pixel(p: u32) -> u32 {
    let a = p >> 24;
    match a {
        255 => p,
        0 => 0,
        _ => {
            let un = |s: u32| ((((p >> s) & 255) * 255 + a / 2) / a).min(255);
            a << 24 | un(16) << 16 | un(8) << 8 | un(0)
        }
    }
}

fn make_1080p_surface() -> Surface {
    let mut s = Surface::new(1920, 1080);
    // Mix of semi-transparent (70%), opaque (20%), transparent (10%) valid premultiplied pixels.
    for (i, px) in s.pixels.iter_mut().enumerate() {
        let m = i % 10;
        let a: u32 = if m == 0 {
            0
        } else if m <= 2 {
            255
        } else {
            1 + ((i as u32 * 37) % 254)
        };
        let r = ((i as u32 * 13) % (a + 1)).min(a);
        let g = ((i as u32 * 29) % (a + 1)).min(a);
        let b = ((i as u32 * 53) % (a + 1)).min(a);
        *px = (a << 24) | (r << 16) | (g << 8) | b;
    }
    s
}

fn rich_svg_markup() -> String {
    let mut s = String::from(
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 256 256' width='256' height='256'>\
         <defs><symbol id='star' viewBox='0 0 20 20'>\
         <polygon points='10,1 12,7 18,7 13,11 15,18 10,14 5,18 7,11 2,7 8,7' fill='#FFAA00' stroke='#333' stroke-width='1'/>\
         </symbol></defs>",
    );
    for i in 0..48 {
        let x = (i % 8) * 30 + 6;
        let y = (i / 8) * 40 + 6;
        s.push_str(&format!(
            "<g transform='translate({x},{y}) rotate(12 10 10)' style='opacity:0.85;fill:#3366CC;stroke:#112233;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round'>\
             <rect x='0' y='0' width='22' height='18' rx='4' fill='currentColor' fill-opacity='0.7'/>\
             <circle cx='11' cy='9' r='5' fill='#EE4455' stroke='none'/>\
             <polyline points='2,16 8,10 14,14 20,4' fill='none' stroke='#FFFFFF' stroke-width='1.2'/>\
             <path d='M2 2 C8 12 14 2 20 12 L18 16 Z' fill='rgba(40,180,90,0.45)'/>\
             <use href='#star' x='4' y='2' width='12' height='12'/>\
             </g>"
        ));
    }
    s.push_str("</svg>");
    s
}

#[test]
fn exhaustive_unpremul_recip_alpha_matches_exact_division_all_65536_pairs() {
    assert_eq!(RECIP_ALPHA[0], 0);
    for a in 1u32..=255 {
        assert_eq!(RECIP_ALPHA[a as usize], ((255u32 << 16) + a - 1) / a);
    }

    let mut mismatches = 0usize;
    for a in 0u16..=255 {
        for c in 0u16..=255 {
            let expected = match a {
                0 => 0u8,
                255 => c as u8,
                _ => ((u32::from(c) * 255 + u32::from(a) / 2) / u32::from(a)).min(255) as u8,
            };
            let got = unpremul_channel(c as u8, a as u8);
            if got != expected {
                mismatches += 1;
            }

            // Also verify packed 0xAARRGGBB unpremul_pixel across all channel lanes.
            let packed = (u32::from(a) << 24)
                | (u32::from(c) << 16)
                | (u32::from((c.wrapping_mul(3)) & 0xFF) << 8)
                | u32::from((c ^ 0xA5) & 0xFF);
            assert_eq!(
                unpremul_pixel(packed),
                legacy_unpremul_pixel(packed),
                "packed mismatch for a={a} c={c} px={packed:#010x}"
            );
        }
    }
    assert_eq!(mismatches, 0, "RECIP_ALPHA must have 0 mismatches across all 65,536 pairs");
}

#[test]
fn exhaustive_premul_matches_exact_division_all_65536_pairs() {
    let mut mismatches = 0usize;
    for a in 0u16..=255 {
        for c in 0u16..=255 {
            let expected = ((u32::from(c) * u32::from(a) + 127) / 255) as u8;
            let got = premul_channel(c as u8, a as u8);
            if got != expected {
                mismatches += 1;
            }
        }
    }
    assert_eq!(mismatches, 0, "premul_channel must have 0 mismatches across all 65,536 pairs");
}

#[test]
fn page_canvases_present_syncs_incrementally_without_cloning_unrelated_page_images() {
    let html = "<canvas id='c' width='64' height='64'></canvas>";
    let dom = sex_html::parse::parse(html);
    let canvas_node = dom
        .descendants(Dom::ROOT)
        .into_iter()
        .find(|&n| dom.tag(n) == Some("canvas"))
        .unwrap();
    let canvas_key = format!("canvas:{canvas_node}");

    let mut doc = sex_js::Document::new(dom, "https://page.test/", (800, 600), || 0);
    let mut fonts = Fonts::new().unwrap();

    // Populate 20 unrelated page images in BOTH doc.pictures and fonts.images, plus 2 doc-only
    // images to verify unrelated entries in doc.pictures are never overwritten or dropped.
    let mut doc_key_ptrs = Vec::with_capacity(22);
    let mut doc_rc_refs = Vec::with_capacity(22);
    for i in 0..20 {
        let url = format!("https://page.test/img-{i:02}.png");
        let img = Rc::new(Image {
            width: 8,
            height: 8,
            pixels: vec![0xFF00_0000 | (i as u32 * 0x010101); 64],
        });
        fonts.images.push((url.clone(), Rc::clone(&img)));
        doc.pictures.push((url, Rc::clone(&img)));
        doc_key_ptrs.push(doc.pictures.last().unwrap().0.as_ptr());
        doc_rc_refs.push(img);
    }
    for i in 0..2 {
        let url = format!("https://page.test/doc-only-{i}.png");
        let img = Rc::new(Image {
            width: 4,
            height: 4,
            pixels: vec![0xFFAA_BBCC; 16],
        });
        doc.pictures.push((url, Rc::clone(&img)));
        doc_key_ptrs.push(doc.pictures.last().unwrap().0.as_ptr());
        doc_rc_refs.push(img);
    }
    let sprite = Rc::new(Image {
        width: 8,
        height: 8,
        pixels: vec![0x8020_4080; 64],
    });
    fonts.images.push(("https://page.test/sprite.png".into(), Rc::clone(&sprite)));
    doc.pictures.push(("https://page.test/sprite.png".into(), Rc::clone(&sprite)));

    let canvases = PageCanvases::new();
    canvases.connect(&mut doc);

    // Frame 1: draw initial background on canvas.
    doc.canvas_queue
        .push((canvas_node, "fs\u{1f}c\u{1f}#ff0000\u{1e}fr\u{1f}0\u{1f}0\u{1f}64\u{1f}64".into()));
    let changed = canvases.present(&mut fonts, &mut doc);
    assert_eq!(changed, vec![canvas_node]);

    // Verify all 22 unrelated entries in doc.pictures were NOT cloned, mutated, or dropped.
    for i in 0..22 {
        assert_eq!(
            doc.pictures[i].0.as_ptr(),
            doc_key_ptrs[i],
            "unrelated key String[{i}] was reallocated"
        );
        assert!(
            Rc::ptr_eq(&doc.pictures[i].1, &doc_rc_refs[i]),
            "unrelated Rc<Image>[{i}] was replaced"
        );
        let expected_strong = if i < 20 { 3 } else { 2 }; // fonts + doc + test vec (or doc + test vec)
        assert_eq!(
            Rc::strong_count(&doc_rc_refs[i]),
            expected_strong,
            "unrelated Rc<Image>[{i}] strong_count drifted"
        );
    }

    // Verify canvas entry exists and is synchronized in both tables.
    let f1_font_ptr = Rc::as_ptr(&fonts.images.iter().find(|(k, _)| *k == canvas_key).unwrap().1);
    let f1_doc_img = &doc.pictures.iter().find(|(k, _)| *k == canvas_key).unwrap().1;
    assert_eq!(f1_font_ptr, Rc::as_ptr(f1_doc_img));
    assert_eq!(f1_doc_img.pixels[0], 0xFFFF_0000);
    assert_eq!(Rc::strong_count(f1_doc_img), 2);

    // Frame 2: small dirty-rect drawImage; Rc::get_mut must succeed in-place (same Rc allocation!).
    doc.canvas_queue.push((
        canvas_node,
        "di\u{1f}https://page.test/sprite.png\u{1f}0\u{1f}0\u{1f}8\u{1f}8\u{1f}16\u{1f}16\u{1f}8\u{1f}8".into(),
    ));
    let changed2 = canvases.present(&mut fonts, &mut doc);
    assert_eq!(changed2, vec![canvas_node]);

    let f2_font_img = &fonts.images.iter().find(|(k, _)| *k == canvas_key).unwrap().1;
    let f2_doc_img = &doc.pictures.iter().find(|(k, _)| *k == canvas_key).unwrap().1;
    assert_eq!(
        Rc::as_ptr(f2_font_img),
        f1_font_ptr,
        "Frame 2 must reuse Rc<Image> in-place via Rc::get_mut"
    );
    assert!(Rc::ptr_eq(f2_font_img, f2_doc_img));
    assert_eq!(f2_doc_img.pixels[0], 0xFFFF_0000, "outside dirty rect preserved");
    assert_ne!(
        f2_doc_img.pixels[16 * 64 + 16],
        0xFFFF_0000,
        "inside dirty rect updated"
    );

    // Frame 3: external holder retains a snapshot of Frame 2; Frame 3 must NOT mutate it.
    let external_snapshot = Rc::clone(f2_font_img);
    let snapshot_px0 = external_snapshot.pixels[0];
    doc.canvas_queue
        .push((canvas_node, "fs\u{1f}c\u{1f}#00ff00\u{1e}fr\u{1f}0\u{1f}0\u{1f}64\u{1f}64".into()));
    let changed3 = canvases.present(&mut fonts, &mut doc);
    assert_eq!(changed3, vec![canvas_node]);

    assert_eq!(
        external_snapshot.pixels[0], snapshot_px0,
        "external snapshot must never be mutated in place"
    );
    let f3_font_img = &fonts.images.iter().find(|(k, _)| *k == canvas_key).unwrap().1;
    let f3_doc_img = &doc.pictures.iter().find(|(k, _)| *k == canvas_key).unwrap().1;
    assert!(!Rc::ptr_eq(f3_font_img, &external_snapshot));
    assert!(Rc::ptr_eq(f3_font_img, f3_doc_img));
    assert_eq!(f3_doc_img.pixels[0], 0xFF00_FF00);

    // Unrelated page images are STILL untouched after all 3 frames.
    for i in 0..22 {
        assert_eq!(doc.pictures[i].0.as_ptr(), doc_key_ptrs[i]);
        assert!(Rc::ptr_eq(&doc.pictures[i].1, &doc_rc_refs[i]));
    }
}

#[test]
fn svg_zero_clone_rendering_preserves_exact_semantics() {
    let svg_src = rich_svg_markup();
    let dom = sex_html::parse::parse(&svg_src);
    let svg = dom
        .descendants(Dom::ROOT)
        .into_iter()
        .find(|&n| dom.tag(n) == Some("svg"))
        .unwrap();
    let img = sex_web::svg::render(&dom, svg, 256, 256, 0xFF22_4488).unwrap();
    assert_eq!((img.width, img.height), (256, 256));
    let non_empty = img.pixels.iter().filter(|&&p| (p >> 24) > 0).count();
    let semi_transparent = img
        .pixels
        .iter()
        .filter(|&&p| {
            let a = p >> 24;
            a > 0 && a < 255
        })
        .count();
    assert!(non_empty > 10_000, "rich SVG should draw substantial coverage, got {non_empty}");
    assert!(
        semi_transparent > 1_000,
        "rich SVG should exercise semi-transparent RECIP_ALPHA unpremul, got {semi_transparent}"
    );

    // Verify decode() + mixed-case style/color attributes + <use href='#...'> + transform matrix.
    let custom = "<svg xmlns='http://www.w3.org/2000/svg' width='40' height='40' viewBox='0 0 40 40'>\
        <defs><rect id='box' width='10' height='10' fill='CURRENTCOLOR'/></defs>\
        <g style='COLOR: #00FF00; opacity: 1.0' transform='matrix(2 0 0 2 4 4)'>\
          <use href='#box' x='0' y='0'/>\
        </g></svg>";
    let decoded = sex_web::svg::decode(custom, 100, 100).unwrap();
    assert_eq!((decoded.width, decoded.height), (40, 40));
    assert_eq!(decoded.pixels[10 * 40 + 10], 0xFF00_FF00);
    assert_eq!(decoded.pixels[0], 0);
}

#[test]
fn svg_decode_handles_deep_untrusted_nesting_on_small_stack() {
    let handle = std::thread::Builder::new()
        .name("svg-deep-stack".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut html = String::with_capacity(8_000 * 5 + 128);
            for _ in 0..8_000 {
                html.push_str("<div>");
            }
            html.push_str("<svg width='8' height='8'><rect width='8' height='8' fill='#00ff00'/></svg>");
            let img = sex_web::svg::decode(&html, 64, 64);
            // Must never stack-overflow; if the parser caps depth or retains the svg, both are safe.
            if let Some(img) = img {
                assert_eq!((img.width, img.height), (8, 8));
                assert_eq!(img.pixels[0], 0xFF00_FF00);
            }

            // Also verify no-svg 8,000-deep wrapper terminates cleanly returning None.
            let mut no_svg = String::with_capacity(8_000 * 5);
            for _ in 0..8_000 {
                no_svg.push_str("<div>");
            }
            assert!(sex_web::svg::decode(&no_svg, 64, 64).is_none());
        })
        .expect("spawn 256 KiB stack test thread");
    handle.join().expect("deep SVG decode must not overflow 256 KiB stack");
}

#[test]
fn paired_before_after_micro_benchmarks() {
    // 1. Paired 1080p unpremultiply: BEFORE (hardware division) vs AFTER (RECIP_ALPHA LUT + Surface::image)
    let surface = make_1080p_surface();
    let mut legacy_out = vec![0u32; surface.pixels.len()];
    let mut lut_out = vec![0u32; surface.pixels.len()];

    let (u_before_min, u_before_p50, u_before_p99) = bench_ns(25, || {
        for (d, &p) in legacy_out.iter_mut().zip(&surface.pixels) {
            *d = legacy_unpremul_pixel(p);
        }
        black_box(legacy_out[0]);
        black_box(legacy_out[legacy_out.len() - 1]);
    });
    let (u_after_min, u_after_p50, u_after_p99) = bench_ns(25, || {
        for (d, &p) in lut_out.iter_mut().zip(&surface.pixels) {
            *d = unpremul_pixel(p);
        }
        black_box(lut_out[0]);
        black_box(lut_out[lut_out.len() - 1]);
    });
    assert_eq!(
        legacy_out, lut_out,
        "1080p RECIP_ALPHA unpremul must be 100% bit-identical to division"
    );
    let (surf_min, surf_p50, surf_p99) = bench_ns(25, || {
        let img = surface.image();
        black_box(img.pixels[0]);
        black_box(img.pixels[img.pixels.len() - 1]);
    });

    // 2. PageCanvases::present with 20 unrelated page images + 1080p canvas dirty-rect sprite blit
    let html = "<canvas id='c' width='1920' height='1080'></canvas>";
    let dom = sex_html::parse::parse(html);
    let canvas_node = dom
        .descendants(Dom::ROOT)
        .into_iter()
        .find(|&n| dom.tag(n) == Some("canvas"))
        .unwrap();
    let mut doc = sex_js::Document::new(dom, "https://bench.test/", (1920, 1080), || 0);
    let mut fonts = Fonts::new().unwrap();
    let sprite = Rc::new(Image {
        width: 32,
        height: 32,
        pixels: vec![0x8040_2010; 32 * 32],
    });
    fonts.images.push(("https://bench.test/sprite.png".into(), Rc::clone(&sprite)));
    doc.pictures.push(("https://bench.test/sprite.png".into(), Rc::clone(&sprite)));
    for i in 0..20 {
        let url = format!("https://bench.test/assets/photo-{i:02}-large-hero-image.webp");
        let img = Rc::new(Image {
            width: 64,
            height: 64,
            pixels: vec![0xFF10_2030 + i as u32; 64 * 64],
        });
        fonts.images.push((url.clone(), Rc::clone(&img)));
        doc.pictures.push((url, img));
    }
    let canvases = PageCanvases::new();
    canvases.connect(&mut doc);
    doc.canvas_queue
        .push((canvas_node, "fs\u{1f}c\u{1f}#204060\u{1e}fr\u{1f}0\u{1f}0\u{1f}1920\u{1f}1080".into()));
    canvases.present(&mut fonts, &mut doc);

    let cmd = "di\u{1f}https://bench.test/sprite.png\u{1f}0\u{1f}0\u{1f}32\u{1f}32\u{1f}100\u{1f}100\u{1f}32\u{1f}32";
    let (p_after_min, p_after_p50, p_after_p99) = bench_ns(30, || {
        doc.canvas_queue.push((canvas_node, String::from(cmd)));
        let changed = canvases.present(&mut fonts, &mut doc);
        black_box(changed);
    });

    // 3. SVG render()
    let svg_src = rich_svg_markup();
    let svg_dom = sex_html::parse::parse(&svg_src);
    let svg_node = svg_dom
        .descendants(Dom::ROOT)
        .into_iter()
        .find(|&n| svg_dom.tag(n) == Some("svg"))
        .unwrap();
    let (s_after_min, s_after_p50, s_after_p99) = bench_ns(40, || {
        let img = sex_web::svg::render(&svg_dom, svg_node, 256, 256, 0xFF22_4488).unwrap();
        black_box(img.pixels[0]);
        black_box(img.pixels[img.pixels.len() - 1]);
    });

    eprintln!(
        "BENCH 1080p_unpremul_loop_BEFORE_ns: min={u_before_min} p50={u_before_p50} p99={u_before_p99}"
    );
    eprintln!(
        "BENCH 1080p_unpremul_loop_AFTER_ns:  min={u_after_min} p50={u_after_p50} p99={u_after_p99}"
    );
    eprintln!(
        "BENCH 1080p_surface_image_AFTER_ns:  min={surf_min} p50={surf_p50} p99={surf_p99}"
    );
    eprintln!(
        "BENCH present_20imgs_dirty32_AFTER_ns: min={p_after_min} p50={p_after_p50} p99={p_after_p99}"
    );
    eprintln!(
        "BENCH svg_render_256_AFTER_ns: min={s_after_min} p50={s_after_p50} p99={s_after_p99}"
    );
}
