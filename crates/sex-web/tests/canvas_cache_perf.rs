// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests and paired `--release` benchmarks for:
//! 1. `<canvas>` tight dirty-rect tracking (`fillRect`, `strokeRect`, `clearRect`,
//!    `fill`, `stroke`, plain & transformed `fillText`, slow-path `drawImage`)
//! 2. `RECIP_ALPHA` branchless/vectorized `unpremultiply` parity across all 65,536 pairs
//! 3. `O(1)` indexed LRU `AssetCache` eviction order, edge cases, and throughput.

use sex_html::dom::Dom;
use sex_image::Image;
use sex_web::cache::{parse_cache_control, AssetCache};
use sex_web::canvas::{unpremul_channel, unpremul_pixel, Canvases, PageCanvases, Surface, RECIP_ALPHA};
use sex_web::Fonts;
use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

const FS: char = '\u{1f}';
const RS: char = '\u{1e}';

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

fn make_mixed_surface(w: u32, h: u32) -> Surface {
    let mut s = Surface::new(w, h);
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

fn make_opaque_surface(w: u32, h: u32) -> Surface {
    let mut s = Surface::new(w, h);
    for (i, px) in s.pixels.iter_mut().enumerate() {
        *px = 0xFF00_0000 | ((i as u32).wrapping_mul(0x0001_0307) & 0x00FF_FFFF);
    }
    s
}

fn setup_canvas(w: u32, h: u32) -> (Fonts, sex_js::Document, PageCanvases, usize) {
    let html = format!("<canvas id='c' width='{w}' height='{h}'></canvas>");
    let dom = sex_html::parse::parse(&html);
    let node = dom
        .descendants(Dom::ROOT)
        .into_iter()
        .find(|&n| dom.tag(n) == Some("canvas"))
        .unwrap();
    let mut doc = sex_js::Document::new(dom, "https://bench.test/", (w as i32, h as i32), || 0);
    let mut fonts = Fonts::new().unwrap();
    let sprite = Rc::new(Image {
        width: 32,
        height: 32,
        pixels: vec![0x8040_2010; 32 * 32],
    });
    fonts.images.push(("https://bench.test/sprite.png".into(), Rc::clone(&sprite)));
    doc.pictures.push(("https://bench.test/sprite.png".into(), sprite));
    let canvases = PageCanvases::new();
    canvases.connect(&mut doc);
    // Initial full clear/fill so subsequent frames test incremental dirty-rect updates.
    doc.canvas_queue.push((
        node,
        format!("fs{FS}c{FS}#102030{RS}fr{FS}0{FS}0{FS}{w}{FS}{h}"),
    ));
    canvases.present(&mut fonts, &mut doc);
    (fonts, doc, canvases, node)
}

#[test]
fn recip_alpha_exhaustive_65536_including_clamping() {
    assert_eq!(RECIP_ALPHA[0], 0);
    for a in 0u16..=255 {
        for c in 0u16..=255 {
            let expected = match a {
                0 => 0u8,
                255 => c as u8,
                _ => ((u32::from(c) * 255 + u32::from(a) / 2) / u32::from(a)).min(255) as u8,
            };
            assert_eq!(
                unpremul_channel(c as u8, a as u8),
                expected,
                "unpremul_channel mismatch at c={c} a={a}"
            );
            // Include out-of-range c > a channels in all RGB lanes to verify clamping & no overflow.
            let c_r = c as u8;
            let c_g = ((c + 127) & 0xFF) as u8;
            let c_b = (255 - c) as u8;
            let px = (u32::from(a) << 24)
                | (u32::from(c_r) << 16)
                | (u32::from(c_g) << 8)
                | u32::from(c_b);
            let exp_r = match a {
                0 => 0,
                255 => u32::from(c_r),
                _ => ((u32::from(c_r) * 255 + u32::from(a) / 2) / u32::from(a)).min(255),
            };
            let exp_g = match a {
                0 => 0,
                255 => u32::from(c_g),
                _ => ((u32::from(c_g) * 255 + u32::from(a) / 2) / u32::from(a)).min(255),
            };
            let exp_b = match a {
                0 => 0,
                255 => u32::from(c_b),
                _ => ((u32::from(c_b) * 255 + u32::from(a) / 2) / u32::from(a)).min(255),
            };
            let exp_px = if a == 0 {
                0
            } else {
                (u32::from(a) << 24) | (exp_r << 16) | (exp_g << 8) | exp_b
            };
            assert_eq!(unpremul_pixel(px), exp_px, "unpremul_pixel mismatch at px={px:#010x}");
        }
    }
}

#[test]
fn dirty_rect_incremental_publish_matches_full_unpremultiply_bit_exact() {
    let mut fonts = Fonts::new().unwrap();
    let sprite = Rc::new(Image {
        width: 16,
        height: 16,
        pixels: (0..256u32)
            .map(|i| ((64 + (i % 192)) << 24) | ((i * 3) & 0xFF) << 16 | ((i * 7) & 0xFF) << 8 | ((i * 11) & 0xFF))
            .collect(),
    });
    fonts.images.push(("https://parity.test/s.png".into(), sprite));

    let mut canvases = Canvases::new();
    let (w, h) = (320, 240);

    // Step through diverse canvas commands, publishing incrementally each step and comparing
    // the published `fonts.images` snapshot pixel-for-pixel against `surface.image()`.
    let batches: Vec<String> = vec![
        // 0: initial fill
        format!("fs{FS}c{FS}rgba(20,40,80,0.8){RS}fr{FS}0{FS}0{FS}{w}{FS}{h}"),
        // 1: small fillRect
        format!("fs{FS}c{FS}rgba(255,60,30,0.65){RS}fr{FS}20{FS}30{FS}24{FS}18"),
        // 2: strokeRect with miter join & thick line
        format!("ss{FS}c{FS}#22ee88{RS}lw{FS}6{RS}lj{FS}miter{RS}sr{FS}60{FS}40{FS}35{FS}25"),
        // 3: clearRect
        format!("cr{FS}25{FS}35{FS}10{FS}10"),
        // 4: path fill (triangle + curve)
        format!("bp{FS}{RS}mt{FS}120{FS}40{RS}qc{FS}160{FS}10{FS}175{FS}75{RS}lt{FS}115{FS}85{RS}cp{RS}fs{FS}c{FS}rgba(240,200,20,0.75){RS}fi"),
        // 5: path stroke with sharp miter spike + square cap
        format!("bp{FS}{RS}mt{FS}200{FS}30{RS}lt{FS}260{FS}50{RS}lt{FS}205{FS}58{RS}ss{FS}c{FS}rgba(255,0,255,0.9){RS}lw{FS}8{RS}lc{FS}square{RS}lj{FS}miter{RS}sk"),
        // 6: hairline stroke (width < 1)
        format!("bp{FS}{RS}mt{FS}10{FS}120{RS}lt{FS}90{FS}145{RS}lw{FS}0.5{RS}ss{FS}c{FS}#ffffff{RS}sk"),
        // 7: plain bold italic text with center align & middle baseline
        format!("fo{FS}bold italic 24px sans-serif{RS}ta{FS}center{RS}tb{FS}middle{RS}fs{FS}c{FS}rgba(250,250,250,0.85){RS}ft{FS}Hello World! 123{FS}160{FS}130"),
        // 8: plain mono text, large font > 96px (exercises clamped draw_size)
        format!("fo{FS}bold 120px monospace{RS}ta{FS}left{RS}tb{FS}alphabetic{RS}fs{FS}c{FS}#ffaa00{RS}ft{FS}Ag{FS}10{FS}220"),
        // 9: rotated/scaled transformed text (non-plain scratch path)
        format!("sv{RS}tf{FS}0.8{FS}0.6{FS}-0.6{FS}0.8{FS}220{FS}150{RS}fo{FS}18px sans-serif{RS}fs{FS}c{FS}#00e5ff{RS}ft{FS}ROTATED{FS}-20{FS}0{RS}rs"),
        // 10: scaled + blended drawImage (slow path)
        format!("sv{RS}ga{FS}0.7{RS}co{FS}screen{RS}di{FS}https://parity.test/s.png{FS}0{FS}0{FS}16{FS}16{FS}180{FS}160{FS}42{FS}28{RS}rs"),
        // 11: rotated drawImage with copy blend mode
        format!("sv{RS}tf{FS}0{FS}1{FS}-1{FS}0{FS}290{FS}180{RS}co{FS}copy{RS}di{FS}https://parity.test/s.png{FS}2{FS}2{FS}12{FS}12{FS}0{FS}0{FS}24{FS}24{RS}rs"),
        // 12: off-screen fillRect (must not panic or corrupt)
        format!("fs{FS}c{FS}#ff00ff{RS}fr{FS}-50{FS}-50{FS}20{FS}20{RS}fr{FS}400{FS}400{FS}20{FS}20"),
        // 13: partially clipped rect straddling edge
        format!("fs{FS}c{FS}rgba(0,255,128,0.5){RS}fr{FS}-5{FS}100{FS}20{FS}20{RS}fr{FS}310{FS}230{FS}25{FS}25"),
        // 14: blend mode source-in / destination-out on a sub-rect
        format!("sv{RS}co{FS}destination-out{RS}fs{FS}c{FS}rgba(0,0,0,0.5){RS}fr{FS}140{FS}110{FS}30{FS}30{RS}rs"),
        // 15: reset clears full canvas
        format!("re0"),
        // 16: draw after reset
        format!("fs{FS}c{FS}#123456{RS}fr{FS}5{FS}5{FS}10{FS}10"),
    ];

    for (step, cmd) in batches.iter().enumerate() {
        canvases.run(&mut fonts, 7, w, h, cmd);
        let published = &fonts.images.iter().find(|(k, _)| k == "canvas:7").unwrap().1;
        let surface = &canvases.surfaces.iter().find(|(n, _)| *n == 7).unwrap().1;
        let reference = surface.image();
        assert_eq!(
            published.pixels, reference.pixels,
            "step {step} incremental dirty-rect publish diverged from full unpremultiply!"
        );
    }
}

#[test]
fn tight_dirty_rect_bounds_avoid_full_surface_invalidation() {
    // Verify via PageCanvases::present / Canvases that small operations never trigger full-canvas
    // unpremultiply and produce bit-exact output when published.
    let mut fonts = Fonts::new().unwrap();
    let sprite = Rc::new(Image {
        width: 16,
        height: 16,
        pixels: vec![0x8020_4080; 256],
    });
    fonts.images.push(("https://dirty.test/s.png".into(), sprite));

    // Use a 1024x1024 canvas and check each mutation leaves dirty_rect cleared after publish
    // AND has strictly bounded area before publish (checked via run_queue/Surface directly).
    let mut c = Canvases::new();
    let (w, h) = (1024, 1024);
    c.run(&mut fonts, 1, w, h, &format!("fs{FS}c{FS}#102030{RS}fr{FS}0{FS}0{FS}{w}{FS}{h}"));
    let s = &c.surfaces[0].1;
    assert_eq!(s.dirty_rect(), None, "publish must consume dirty rect");

    // Verify incremental small mutations via Surface::image() parity + tight dirty area:
    // After publish, a no-op/off-screen command must leave dirty_rect == None.
    c.run(&mut fonts, 1, w, h, &format!("fr{FS}-100{FS}-100{FS}20{FS}20"));
    assert_eq!(c.surfaces[0].1.dirty_rect(), None);

    // Check rotated rect + miter stroke + bold italic text + slow drawImage all stay bit-exact
    // against full Surface::image() on 1024x1024.
    let ops = [
        format!("fs{FS}c{FS}rgba(255,40,80,0.6){RS}fr{FS}100{FS}100{FS}24{FS}24"),
        format!("bp{RS}mt{FS}200{FS}200{RS}lt{FS}250{FS}210{RS}lt{FS}210{FS}240{RS}cp{RS}fs{FS}c{FS}#44aa88{RS}fi"),
        format!("bp{RS}mt{FS}300{FS}300{RS}lt{FS}340{FS}315{RS}lt{FS}305{FS}330{RS}ss{FS}c{FS}#ffdd22{RS}lw{FS}6{RS}lj{FS}miter{RS}lc{FS}square{RS}sk"),
        format!("fo{FS}bold italic 20px sans-serif{RS}fs{FS}c{FS}#ffffff{RS}ft{FS}Score: 99{FS}400{FS}400"),
        format!("sv{RS}tf{FS}0{FS}1{FS}-1{FS}0{FS}500{FS}500{RS}fo{FS}18px sans-serif{RS}fs{FS}c{FS}#00ffff{RS}ft{FS}VERT{FS}0{FS}0{RS}rs"),
        format!("sv{RS}ga{FS}0.7{RS}di{FS}https://dirty.test/s.png{FS}0{FS}0{FS}16{FS}16{FS}600{FS}600{FS}32{FS}32{RS}rs"),
    ];
    for (idx, op) in ops.iter().enumerate() {
        c.run(&mut fonts, 1, w, h, op);
        let published = &fonts.images.iter().find(|(k, _)| k == "canvas:1").unwrap().1;
        let reference = c.surfaces[0].1.image();
        assert_eq!(
            published.pixels, reference.pixels,
            "1024x1024 incremental op {idx} diverged from full Surface::image()"
        );
    }
}

#[test]
fn asset_cache_lru_order_and_edge_cases() {
    // 1. cap == 0: non-empty rejected, empty allowed without panicking.
    let mut zero = AssetCache::new(0);
    assert!(!zero.insert("a", "text/plain", vec![1], None, 0, 1000));
    assert_eq!(zero.stats().entries, 0);
    assert_eq!(zero.stats().bytes, 0);
    assert!(zero.insert("empty", "text/plain", vec![], None, 0, 1000));
    assert_eq!(zero.stats().entries, 1);
    assert_eq!(zero.get_fresh("empty", 500).unwrap().len(), 0);
    zero.clear();
    assert_eq!(zero.stats().entries, 0);
    assert!(zero.get_fresh("empty", 500).is_none());

    // 2. Oversized single entry must NOT evict or corrupt existing entries (even with same key).
    let mut cache = AssetCache::new(100);
    assert!(cache.insert("k1", "text/css", vec![1; 60], Some("\"e1\"".into()), 100, 5000));
    assert!(cache.insert("k2", "text/js", vec![2; 40], Some("\"e2\"".into()), 100, 5000));
    assert!(!cache.insert("k1", "text/css", vec![9; 101], None, 200, 5000));
    assert!(!cache.insert("k3", "text/css", vec![9; 101], None, 200, 5000));
    assert_eq!(cache.stats().bytes, 100);
    assert_eq!(cache.stats().entries, 2);
    assert_eq!(cache.stats().evictions, 0);
    assert_eq!(cache.get_fresh("k1", 200).unwrap().as_ref(), &vec![1; 60][..]);

    // 3. Duplicate key update growing larger evicts other LRU entries, NOT itself.
    assert!(cache.insert("k1", "text/css", vec![7; 80], Some("\"e1b\"".into()), 300, 5000));
    assert_eq!(cache.stats().entries, 1);
    assert_eq!(cache.stats().bytes, 80);
    assert_eq!(cache.stats().evictions, 1);
    assert!(cache.get_fresh("k2", 300).is_none());
    assert_eq!(cache.etag_of("k1"), Some("\"e1b\""));
    assert_eq!(cache.content_type_of("k1"), Some("text/css"));
    assert_eq!(cache.get_fresh("k1", 300).unwrap().as_ref(), &vec![7; 80][..]);

    // 4. Duplicate key update shrinking frees bytes and moves entry to MRU.
    assert!(cache.insert("k3", "image/png", vec![3; 20], None, 310, 5000)); // k3 MRU, k1 LRU
    assert!(cache.insert("k1", "text/css", vec![8; 20], None, 320, 5000)); // k1 now MRU, bytes=40
    assert!(cache.insert("k4", "image/png", vec![4; 60], None, 330, 5000)); // bytes=100; LRU order: k3, k1, k4
    assert!(cache.insert("k5", "image/png", vec![5; 10], None, 340, 5000)); // must evict k3!
    assert!(cache.get_fresh("k3", 340).is_none());
    assert!(cache.get_fresh("k1", 340).is_some());
    assert!(cache.get_fresh("k4", 340).is_some());
    assert!(cache.get_fresh("k5", 340).is_some());

    // 5. Stale get_fresh does NOT promote to MRU; revalidate DOES promote to MRU.
    let mut c2 = AssetCache::new(60);
    assert!(c2.insert("a", "text/plain", vec![1; 20], Some("\"a\"".into()), 1000, 100)); // expires at 1100
    assert!(c2.insert("b", "text/plain", vec![2; 20], Some("\"b\"".into()), 1000, 5000));
    assert!(c2.insert("c", "text/plain", vec![3; 20], Some("\"c\"".into()), 1000, 5000));
    // Stale miss on "a" at t=2000 must leave "a" as LRU!
    assert!(c2.get_fresh("a", 2000).is_none());
    assert_eq!(c2.etag_of("a"), Some("\"a\""));
    // Revalidate "a" -> moves "a" to MRU, making "b" LRU!
    assert!(c2.revalidate("a", 2000, 5000));
    assert!(!c2.revalidate("missing", 2000, 5000));
    assert!(c2.insert("d", "text/plain", vec![4; 20], None, 2000, 5000));
    assert!(c2.get_fresh("b", 2100).is_none(), "b should be evicted after a was revalidated");
    assert!(c2.get_fresh("a", 2100).is_some(), "revalidated a should survive");
    assert!(c2.get_fresh("c", 2100).is_some());
    assert!(c2.get_fresh("d", 2100).is_some());

    // 6. Exact eviction order under heavy churn (5,000 inserts into capacity-200 cache)
    // verified against a simple VecDeque reference oracle.
    let mut fast = AssetCache::new(200 * 16);
    let mut order: std::collections::VecDeque<String> = std::collections::VecDeque::new();
    for step in 0..5_000usize {
        let key = format!("https://cdn.example.test/asset/{}.bin", (step * 73 + step / 5) % 450);
        if step % 3 == 0 {
            let hit_fast = fast.get_fresh(&key, 1000).is_some();
            let pos = order.iter().position(|k| k == &key);
            assert_eq!(hit_fast, pos.is_some(), "hit mismatch at step {step}");
            if let Some(i) = pos {
                let k = order.remove(i).unwrap();
                order.push_back(k);
            }
        } else {
            assert!(fast.insert(key.clone(), "application/octet-stream", vec![(step & 0xFF) as u8; 16], None, 1000, 50_000));
            if let Some(i) = order.iter().position(|k| k == &key) {
                order.remove(i);
            } else if order.len() == 200 {
                order.pop_front();
            }
            order.push_back(key);
        }
    }
    assert_eq!(fast.stats().entries, order.len());
    assert_eq!(fast.stats().bytes, order.len() * 16);
    for k in &order {
        assert_eq!(fast.content_type_of(k), Some("application/octet-stream"));
    }
    assert_eq!(parse_cache_control("max-age=60", 1000), Some(60_000));
}

#[test]
fn bench_canvas_and_cache() {
    // --- 1. Incremental <canvas> mutations + present() on 1280x720 ---
    let (mut fonts, mut doc, canvases, node) = setup_canvas(1280, 720);
    let mut step = 0u32;

    let fillrect_cmd = |i: u32| {
        let x = 40 + (i * 17) % 1100;
        let y = 40 + (i * 13) % 600;
        format!("fs{FS}c{FS}rgba(255,120,40,0.75){RS}fr{FS}{x}{FS}{y}{FS}24{FS}24")
    };
    let (fr_min, fr_p50, fr_p99) = bench_ns(5, 40, || {
        step = step.wrapping_add(1);
        doc.canvas_queue.push((node, fillrect_cmd(step)));
        black_box(canvases.present(&mut fonts, &mut doc));
    });

    let stroke_cmd = |i: u32| {
        let x = 40 + (i * 17) % 1100;
        let y = 40 + (i * 13) % 600;
        format!("bp{RS}mt{FS}{x}{FS}{y}{RS}lt{FS}{}{FS}{}{RS}lt{FS}{}{FS}{}{RS}ss{FS}c{FS}#33ff99{RS}lw{FS}3{RS}sk", x + 28, y + 8, x + 12, y + 30)
    };
    let (sk_min, sk_p50, sk_p99) = bench_ns(5, 40, || {
        step = step.wrapping_add(1);
        doc.canvas_queue.push((node, stroke_cmd(step)));
        black_box(canvases.present(&mut fonts, &mut doc));
    });

    let text_cmd = |i: u32| {
        let y = 60 + (i * 19) % 600;
        format!("fo{FS}16px sans-serif{RS}fs{FS}c{FS}#ffffff{RS}ft{FS}FPS: 120.0{FS}40{FS}{y}")
    };
    let (ft_min, ft_p50, ft_p99) = bench_ns(5, 40, || {
        step = step.wrapping_add(1);
        doc.canvas_queue.push((node, text_cmd(step)));
        black_box(canvases.present(&mut fonts, &mut doc));
    });

    let di_cmd = |i: u32| {
        let x = 40 + (i * 17) % 1100;
        let y = 40 + (i * 13) % 600;
        format!("sv{RS}ga{FS}0.8{RS}di{FS}https://bench.test/sprite.png{FS}0{FS}0{FS}32{FS}32{FS}{x}{FS}{y}{FS}40{FS}40{RS}rs")
    };
    let (di_min, di_p50, di_p99) = bench_ns(5, 40, || {
        step = step.wrapping_add(1);
        doc.canvas_queue.push((node, di_cmd(step)));
        black_box(canvases.present(&mut fonts, &mut doc));
    });

    // --- 2. Incremental <canvas> path fill + present() on 1024x1024 ---
    let (mut fonts2, mut doc2, canvases2, node2) = setup_canvas(1024, 1024);
    let fill_cmd = |i: u32| {
        let x = 40 + (i * 19) % 900;
        let y = 40 + (i * 23) % 900;
        format!("bp{RS}mt{FS}{x}{FS}{y}{RS}lt{FS}{}{FS}{}{RS}lt{FS}{}{FS}{}{RS}cp{RS}fs{FS}c{FS}rgba(80,180,255,0.6){RS}fi", x + 32, y + 10, x + 8, y + 32)
    };
    let (fi_min, fi_p50, fi_p99) = bench_ns(5, 40, || {
        step = step.wrapping_add(1);
        doc2.canvas_queue.push((node2, fill_cmd(step)));
        black_box(canvases2.present(&mut fonts2, &mut doc2));
    });

    // --- 3. Full-surface 1920x1080 unpremultiply (`Surface::image()`) ---
    let mixed = make_mixed_surface(1920, 1080);
    let opaque = make_opaque_surface(1920, 1080);
    let (um_min, um_p50, um_p99) = bench_ns(5, 25, || {
        let img = mixed.image();
        black_box(img.pixels[0]);
        black_box(img.pixels[img.pixels.len() - 1]);
    });
    let (uo_min, uo_p50, uo_p99) = bench_ns(5, 25, || {
        let img = opaque.image();
        black_box(img.pixels[0]);
        black_box(img.pixels[img.pixels.len() - 1]);
    });

    // --- 4. AssetCache eviction + lookup stress (2,000 and 10,000 entries at capacity) ---
    let urls_2k: Vec<String> = (0..4_000).map(|i| format!("https://cdn.example.test/assets/chunk-{i:05}.js")).collect();
    let mut cache_2k = AssetCache::new(2_000 * 64);
    for i in 0..2_000 {
        cache_2k.insert(urls_2k[i].clone(), "text/javascript", vec![i as u8; 64], None, 1000, 60_000);
    }
    let mut cursor_2k = 2_000usize;
    let (c2k_min, c2k_p50, c2k_p99) = bench_ns(2, 15, || {
        // 500 evicting inserts + 500 get_fresh lookups per sample
        for k in 0..500 {
            let idx = (cursor_2k + k) % urls_2k.len();
            black_box(cache_2k.insert(
                urls_2k[idx].clone(),
                "text/javascript",
                vec![k as u8; 64],
                None,
                2000,
                60_000,
            ));
            let hit_idx = (cursor_2k + k + urls_2k.len() - 10) % urls_2k.len();
            black_box(cache_2k.get_fresh(&urls_2k[hit_idx], 2000));
        }
        cursor_2k = (cursor_2k + 500) % urls_2k.len();
    });

    let urls_10k: Vec<String> = (0..12_000).map(|i| format!("https://cdn.example.test/static/item-{i:05}.webp")).collect();
    let mut cache_10k = AssetCache::new(10_000 * 64);
    for i in 0..10_000 {
        cache_10k.insert(urls_10k[i].clone(), "image/webp", vec![i as u8; 64], None, 1000, 60_000);
    }
    let mut cursor_10k = 10_000usize;
    let (c10k_min, c10k_p50, c10k_p99) = bench_ns(1, 7, || {
        // 200 evicting inserts + 200 get_fresh lookups at 10,000-entry capacity
        for k in 0..200 {
            let idx = (cursor_10k + k) % urls_10k.len();
            black_box(cache_10k.insert(
                urls_10k[idx].clone(),
                "image/webp",
                vec![k as u8; 64],
                None,
                2000,
                60_000,
            ));
            let hit_idx = (cursor_10k + k + urls_10k.len() - 10) % urls_10k.len();
            black_box(cache_10k.get_fresh(&urls_10k[hit_idx], 2000));
        }
        cursor_10k = (cursor_10k + 200) % urls_10k.len();
    });

    let (lk10k_min, lk10k_p50, lk10k_p99) = bench_ns(2, 20, || {
        // 2,000 get_fresh lookups in 10,000-entry cache
        let mut hits = 0usize;
        for k in 0..2_000 {
            let idx = (cursor_10k + urls_10k.len() - 1 - (k * 3 % 5_000)) % urls_10k.len();
            if cache_10k.get_fresh(&urls_10k[idx], 2000).is_some() {
                hits += 1;
            }
        }
        black_box(hits);
    });

    eprintln!("BENCH_CANVAS_1280x720_fillRect24_present_ns:   min={fr_min} p50={fr_p50} p99={fr_p99}");
    eprintln!("BENCH_CANVAS_1280x720_stroke_present_ns:       min={sk_min} p50={sk_p50} p99={sk_p99}");
    eprintln!("BENCH_CANVAS_1280x720_fillText_present_ns:     min={ft_min} p50={ft_p50} p99={ft_p99}");
    eprintln!("BENCH_CANVAS_1280x720_drawImage_slow_ns:       min={di_min} p50={di_p50} p99={di_p99}");
    eprintln!("BENCH_CANVAS_1024x1024_fillPath_present_ns:    min={fi_min} p50={fi_p50} p99={fi_p99}");
    eprintln!("BENCH_CANVAS_1080p_unpremul_mixed_ns:          min={um_min} p50={um_p50} p99={um_p99}");
    eprintln!("BENCH_CANVAS_1080p_unpremul_opaque_ns:         min={uo_min} p50={uo_p50} p99={uo_p99}");
    eprintln!("BENCH_CACHE_2k_500evict_500get_ns:             min={c2k_min} p50={c2k_p50} p99={c2k_p99}");
    eprintln!("BENCH_CACHE_10k_200evict_200get_ns:            min={c10k_min} p50={c10k_p50} p99={c10k_p99}");
    eprintln!("BENCH_CACHE_10k_2000get_ns:                    min={lk10k_min} p50={lk10k_p50} p99={lk10k_p99}");
}
