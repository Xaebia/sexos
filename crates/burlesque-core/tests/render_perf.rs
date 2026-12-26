// SPDX-License-Identifier: GPL-3.0-only
//! Performance benchmark (`--release` with `core::hint::black_box`) and bit-exact
//! pixel-parity / integrity regression tests for `burlesque-core` rendering & arena publish.

use std::hint::black_box;
use std::time::Instant;

use burlesque_core::arena::{
    PixelEncoding, PresentationArena, PublishOutcome, SlidePublishMeta,
    DEFAULT_PRESENTATION_PKU_KEY,
};
use burlesque_core::deck::{AspectRatio, Deck, Slide};
use burlesque_core::elements::{
    Background, CodeBlock, Paragraph, Shape, SlideElement, StrokeStyle, TableCell, TableElement,
    TextBox, TextRun, Transition,
};
use burlesque_core::hash::{blake3_hash, blake3_hash_u32, fnv1a_64, fnv1a_64_u32, Blake3Hasher};
use burlesque_core::layout::SlideLayout;
use burlesque_core::live_source::{LivePresentationSource, PresentationOverlayMode};
use burlesque_core::render::{render_slide, render_transition_frame};
use burlesque_core::theme::Theme;
use sex_canvas::{Color, Rect};

fn make_text_heavy_deck() -> Deck {
    let mut deck = Deck::new(AspectRatio::Ratio16x9).with_theme(Theme::burlesque_velvet());

    let mut s0 = Slide::new(1, SlideLayout::TitleAndBody);
    s0.title = String::from("SexOS Presentation Engine Performance Architecture");
    s0.transition = Transition::Dissolve;
    s0.background_override = Some(Background::Gradient(
        Color::rgb(0x0B, 0x11, 0x20),
        Color::rgb(0x1E, 0x29, 0x3B),
    ));

    // Title box
    s0.add_element(SlideElement::TextBox(
        TextBox::new(Rect::new(80.0, 60.0, 1760.0, 120.0)).with_paragraph(Paragraph {
            runs: vec![
                TextRun::plain("Zero-Copy Live Presentation Pipeline ", 48.0).bold(),
                TextRun::plain("4K60", 48.0)
                    .italic()
                    .with_color(Color::rgb(0xF4, 0x3F, 0x5E)),
            ],
            bullet_level: 0,
            alignment: burlesque_core::elements::TextAlign::Left,
            line_spacing: 1.25,
        }),
    ));

    // Body bullets (many repeated characters across multiple runs/paragraphs)
    let mut body = TextBox::new(Rect::new(80.0, 200.0, 1000.0, 560.0));
    let bullets = [
        ("Glyph raster cache & scratch reuse: ", "eliminates per-call heap allocations and redundant outline scan-conversion across frames."),
        ("Double-buffered RO-sealed PKU arena: ", "zero-copy reader leases with atomic seqlock flips and generation-tagged revocation."),
        ("4-way vectorized pure-Rust BLAKE3: ", "SIMD-friendly Merkle chunk compression without unsafe code or std dependencies."),
        ("Authoritative generation tracking: ", "O(1) unchanged frame skip avoids re-rendering and re-hashing 33 MiB on static slides."),
        ("Exact SWAR alpha compositing: ", "bit-identical premultiplied coverage blending across 1080p and 4K viewports."),
    ];
    for (lead, rest) in bullets {
        body.paragraphs.push(Paragraph {
            runs: vec![
                TextRun::plain(lead, 24.0).bold(),
                TextRun::plain(rest, 22.0),
            ],
            bullet_level: 1,
            alignment: burlesque_core::elements::TextAlign::Left,
            line_spacing: 1.35,
        });
    }
    s0.add_element(SlideElement::TextBox(body));

    // Code block
    s0.add_element(SlideElement::Code(
        CodeBlock::new(
            Rect::new(1120.0, 200.0, 720.0, 340.0),
            "let outcome = source.publish_to_arena_if_changed(\n    &mut arena,\n    3840,\n    2160,\n    pts_us,\n)?;\nif let Some(lease) = arena.acquire_if_newer(last_epoch)? {\n    cabaret.composite_zero_copy(&lease);\n}",
        )
        .with_language("rust"),
    ));

    // Table
    let mut tbl = TableElement::new(Rect::new(1120.0, 580.0, 720.0, 260.0), 3, 3);
    tbl.set_cell(0, 0, TableCell::new("Stage").bold());
    tbl.set_cell(0, 1, TableCell::new("1080p").bold());
    tbl.set_cell(0, 2, TableCell::new("4K UHD").bold());
    tbl.set_cell(1, 0, TableCell::new("Text Raster"));
    tbl.set_cell(1, 1, TableCell::new("Cached"));
    tbl.set_cell(1, 2, TableCell::new("Cached"));
    tbl.set_cell(2, 0, TableCell::new("Arena Publish"));
    tbl.set_cell(2, 1, TableCell::new("Zero-Copy"));
    tbl.set_cell(2, 2, TableCell::new("Zero-Copy"));
    s0.add_element(SlideElement::Table(tbl));

    // Shape accent
    s0.add_element(SlideElement::Shape(Shape::rounded_rect(
        Rect::new(80.0, 880.0, 1760.0, 80.0),
        12.0,
        Some(Color::rgba(0x1E, 0x29, 0x3B, 220)),
        Some(StrokeStyle {
            color: Color::rgb(0x38, 0xBD, 0xF8),
            width: 2.0,
        }),
    )));

    deck.slides.push(s0);

    let mut s1 = Slide::new(2, SlideLayout::TitleSlide);
    s1.title = String::from("Slide Two: Transition Target");
    s1.add_element(SlideElement::TextBox(
        TextBox::new(Rect::new(120.0, 360.0, 1680.0, 160.0)).with_paragraph(Paragraph {
            runs: vec![TextRun::plain("Second Slide Content With Bold & Italic Text", 42.0).bold().italic()],
            bullet_level: 0,
            alignment: burlesque_core::elements::TextAlign::Center,
            line_spacing: 1.3,
        }),
    ));
    deck.slides.push(s1);

    deck
}

#[test]
fn test_pixel_parity_and_golden_hashes() {
    let deck = make_text_heavy_deck();
    let slide = &deck.slides[0];

    let mut buf_1080 = vec![0u32; 1920 * 1080];
    render_slide(slide, &deck.theme, deck.aspect_ratio, &mut buf_1080, 1920, 1080);
    let h_1080_b3 = blake3_hash_u32(&buf_1080);
    let h_1080_fnv = fnv1a_64_u32(&buf_1080);

    // Second render (warm cache) must be 100% bit-identical to first render
    let mut buf_1080_b = vec![0u32; 1920 * 1080];
    render_slide(slide, &deck.theme, deck.aspect_ratio, &mut buf_1080_b, 1920, 1080);
    assert_eq!(buf_1080, buf_1080_b, "1080p warm-cache render must be bit-identical");

    let mut buf_4k = vec![0u32; 3840 * 2160];
    render_slide(slide, &deck.theme, deck.aspect_ratio, &mut buf_4k, 3840, 2160);
    let h_4k_b3 = blake3_hash_u32(&buf_4k);
    let h_4k_fnv = fnv1a_64_u32(&buf_4k);

    let mut buf_4k_b = vec![0u32; 3840 * 2160];
    render_slide(slide, &deck.theme, deck.aspect_ratio, &mut buf_4k_b, 3840, 2160);
    assert_eq!(buf_4k, buf_4k_b, "4K warm-cache render must be bit-identical");

    assert_eq!(h_1080_fnv, 0xc466c78e3b2b05cd, "1080p FNV-1a must match baseline bit-exactly");
    assert_eq!(&h_1080_b3[..8], &[0x4a, 0x85, 0xe3, 0x15, 0xba, 0x31, 0xce, 0xcf], "1080p BLAKE3 must match baseline bit-exactly");
    assert_eq!(h_4k_fnv, 0xff83c1bb016d1300, "4K FNV-1a must match baseline bit-exactly");
    assert_eq!(&h_4k_b3[..8], &[0x2e, 0xac, 0xb7, 0x71, 0x8d, 0x95, 0x1e, 0x82], "4K BLAKE3 must match baseline bit-exactly");

    eprintln!(
        "GOLDEN_1080P fnv64={:#018x} b3={:02x?}",
        h_1080_fnv, &h_1080_b3[..8]
    );
    eprintln!(
        "GOLDEN_4K    fnv64={:#018x} b3={:02x?}",
        h_4k_fnv, &h_4k_b3[..8]
    );

    // Transition parity check
    let mut tr_from = vec![0u32; 1280 * 720];
    let mut tr_to = vec![0u32; 1280 * 720];
    let mut tr_out = vec![0u32; 1280 * 720];
    render_slide(&deck.slides[0], &deck.theme, deck.aspect_ratio, &mut tr_from, 1280, 720);
    render_slide(&deck.slides[1], &deck.theme, deck.aspect_ratio, &mut tr_to, 1280, 720);
    render_transition_frame(&tr_from, &tr_to, &mut tr_out, 1280, 720, Transition::Dissolve, 0.37);
    let h_dissolve = fnv1a_64_u32(&tr_out);
    render_transition_frame(&tr_from, &tr_to, &mut tr_out, 1280, 720, Transition::PushLeft, 0.37);
    let h_push_left = fnv1a_64_u32(&tr_out);
    render_transition_frame(&tr_from, &tr_to, &mut tr_out, 1280, 720, Transition::PushRight, 0.37);
    let h_push_right = fnv1a_64_u32(&tr_out);
    render_transition_frame(&tr_from, &tr_to, &mut tr_out, 1280, 720, Transition::WipeRight, 0.37);
    let h_wipe_right = fnv1a_64_u32(&tr_out);
    assert_eq!(h_dissolve, 0x884419ab4783c394, "Dissolve transition must match baseline bit-exactly");
    assert_eq!(h_push_left, 0x691c2db0289cc52b, "PushLeft transition must match baseline bit-exactly");
    assert_eq!(h_push_right, 0x0a5a5c2901f82a62, "PushRight transition must match baseline bit-exactly");
    assert_eq!(h_wipe_right, 0x549c143e7b2d8247, "WipeRight transition must match baseline bit-exactly");
    eprintln!(
        "GOLDEN_TRANSITION dissolve={:#018x} pushL={:#018x} pushR={:#018x} wipeR={:#018x}",
        h_dissolve, h_push_left, h_push_right, h_wipe_right
    );
}

#[test]
fn test_hash_streaming_and_u32_parity() {
    let mut data = vec![0u8; 65537];
    for (i, b) in data.iter_mut().enumerate() {
        *b = ((i * 131 + 17) ^ (i >> 5)) as u8;
    }
    let expected = blake3_hash(&data);
    let mut h = Blake3Hasher::new();
    h.update(&data[..13]);
    h.update(&data[13..1024]);
    h.update(&data[1024..1024 + 4096 + 77]);
    h.update(&data[1024 + 4096 + 77..]);
    assert_eq!(h.finalize(), expected);

    let words: Vec<u32> = data[..65536]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(blake3_hash_u32(&words), blake3_hash(&data[..65536]));
    assert_eq!(fnv1a_64_u32(&words), fnv1a_64(&data[..65536]));
}

#[test]
fn test_arena_mutation_never_returns_stale_unchanged() {
    let deck = make_text_heavy_deck();
    let mut source = LivePresentationSource::new(deck);
    let mut arena = PresentationArena::new(640, 360, DEFAULT_PRESENTATION_PKU_KEY).unwrap();

    let d0 = source.publish_to_arena(&mut arena, 640, 360, 1000).unwrap();
    assert_eq!(d0.epoch, 1);

    // Unchanged static frame -> Unchanged
    let out1 = source.publish_to_arena_if_changed(&mut arena, 640, 360, 2000).unwrap();
    assert!(matches!(out1, PublishOutcome::Unchanged(_)));

    // Mutate deck directly via deck_mut() -> MUST publish new frame!
    source.deck_mut().slides[0].elements.push(SlideElement::Shape(Shape::rect(
        Rect::new(10.0, 10.0, 200.0, 200.0),
        Some(Color::rgb(0xFF, 0x00, 0x80)),
        None,
    )));
    let out2 = source.publish_to_arena_if_changed(&mut arena, 640, 360, 3000).unwrap();
    assert!(out2.was_published(), "deck_mut pixel change must NEVER return stale Unchanged");

    // Mutate overlay mode -> MUST publish new frame!
    source.set_overlay_mode(PresentationOverlayMode::TransparentSlide);
    let out3 = source.publish_to_arena_if_changed(&mut arena, 640, 360, 4000).unwrap();
    assert!(out3.was_published(), "overlay mode change must publish");

    // Verify integrity of front lease
    let lease = arena.acquire_front().unwrap();
    assert!(lease.verify_integrity());
    drop(lease);

    // Mutate via publish_argb_with -> invalidates source cache
    let d_custom = arena
        .publish_argb_with(SlidePublishMeta::default(), 640, 360, 5000, |buf, _, _| {
            buf.fill(0xFF12_3456);
            true
        })
        .unwrap();
    assert_eq!(d_custom.epoch, 4);

    // Now calling publish_to_arena_if_changed with the source MUST detect mismatch and re-publish!
    let out4 = source.publish_to_arena_if_changed(&mut arena, 640, 360, 6000).unwrap();
    assert!(out4.was_published(), "publish_argb_with must invalidate live source skip cache");

    // Moving a previously published source through consuming builders `with_overlay_mode` and
    // `with_skip_hidden` must also bump mutation_gen so stale Unchanged is never returned.
    let source = source.with_overlay_mode(PresentationOverlayMode::LowerThird);
    let out5 = source.publish_to_arena_if_changed(&mut arena, 640, 360, 7000).unwrap();
    assert!(out5.was_published(), "with_overlay_mode must publish fresh pixels");
    assert_eq!(out5.descriptor().overlay(), Some(PresentationOverlayMode::LowerThird));

    let mut source = source.with_skip_hidden(false);
    source.deck_mut().slides[1].hidden = true;
    // With skip_hidden=false, advancing onto hidden slide 1 succeeds and publishes fresh pixels.
    assert!(source.next_step());
    let out6 = source.publish_to_arena_if_changed(&mut arena, 640, 360, 8000).unwrap();
    assert!(out6.was_published(), "with_skip_hidden(false) + next_step must publish hidden slide 1");

    // Verify `with_skip_hidden` alone bumps mutation_gen when changed (bypassing O(1) fast-skip).
    let mut arena2 = PresentationArena::new(320, 180, DEFAULT_PRESENTATION_PKU_KEY).unwrap();
    let mut src2 = LivePresentationSource::new(make_text_heavy_deck());
    src2.deck_mut().slides[0].hidden = true;
    src2.goto_slide(1);
    let d_init = src2.publish_to_arena(&mut arena2, 320, 180, 100).unwrap();
    assert_eq!(d_init.epoch, 1);
    let src2_moved = src2.with_skip_hidden(false);
    let out_skip = src2_moved.publish_to_arena_if_changed(&mut arena2, 320, 180, 200).unwrap();
    assert!(matches!(out_skip, PublishOutcome::Unchanged(_)));
    let src2_trans = src2_moved.with_overlay_mode(PresentationOverlayMode::TransparentSlide);
    let out_trans = src2_trans.publish_to_arena_if_changed(&mut arena2, 320, 180, 300).unwrap();
    assert!(out_trans.was_published(), "with_overlay_mode after publish must render fresh pixels");
    assert_eq!(out_trans.descriptor().overlay(), Some(PresentationOverlayMode::TransparentSlide));
}

#[test]
fn bench_render_and_publish_release() {
    if cfg!(debug_assertions) {
        // Keep debug CI fast; full 1080p/4K benchmark runs in `--release`.
        let deck = make_text_heavy_deck();
        let source = LivePresentationSource::new(deck);
        let mut arena = PresentationArena::new(320, 180, DEFAULT_PRESENTATION_PKU_KEY).unwrap();
        let d0 = source.publish_to_arena(&mut arena, 320, 180, 1).unwrap();
        let out = source.publish_to_arena_if_changed(&mut arena, 320, 180, 2).unwrap();
        assert_eq!(out, PublishOutcome::Unchanged(d0));
        return;
    }

    let deck = make_text_heavy_deck();
    let slide = &deck.slides[0];

    // 1. 1080p render_slide
    let mut buf_1080 = vec![0u32; 1920 * 1080];
    // Warmup
    render_slide(slide, &deck.theme, deck.aspect_ratio, &mut buf_1080, 1920, 1080);
    let iters_1080 = 20u32;
    let t0 = Instant::now();
    for _ in 0..iters_1080 {
        render_slide(
            black_box(slide),
            black_box(&deck.theme),
            deck.aspect_ratio,
            black_box(&mut buf_1080),
            1920,
            1080,
        );
    }
    let dt_1080 = t0.elapsed();

    // 2. 4K render_slide
    let mut buf_4k = vec![0u32; 3840 * 2160];
    render_slide(slide, &deck.theme, deck.aspect_ratio, &mut buf_4k, 3840, 2160);
    let iters_4k = 8u32;
    let t0 = Instant::now();
    for _ in 0..iters_4k {
        render_slide(
            black_box(slide),
            black_box(&deck.theme),
            deck.aspect_ratio,
            black_box(&mut buf_4k),
            3840,
            2160,
        );
    }
    let dt_4k = t0.elapsed();

    // 3. Hash microbenchmark (33.17 MB = 4K frame)
    let t0 = Instant::now();
    let mut acc_b3 = 0u8;
    for _ in 0..4 {
        let h3 = blake3_hash_u32(black_box(&buf_4k));
        acc_b3 ^= h3[0];
    }
    black_box(acc_b3);
    let dt_b3_4k = t0.elapsed() / 4;

    let t0 = Instant::now();
    let mut acc_fnv = 0u64;
    for _ in 0..4 {
        let f = fnv1a_64_u32(black_box(&buf_4k));
        acc_fnv ^= f;
    }
    black_box(acc_fnv);
    let dt_fnv_4k = t0.elapsed() / 4;
    let dt_hash_4k = dt_b3_4k + dt_fnv_4k;

    // 3b. Solid-bg 4K slide vs gradient-bg 4K slide
    let mut solid_slide = slide.clone();
    solid_slide.background_override = Some(Background::Solid(Color::rgb(0x0B, 0x11, 0x20)));
    render_slide(&solid_slide, &deck.theme, deck.aspect_ratio, &mut buf_4k, 3840, 2160);
    let t0 = Instant::now();
    for _ in 0..4 {
        render_slide(
            black_box(&solid_slide),
            black_box(&deck.theme),
            deck.aspect_ratio,
            black_box(&mut buf_4k),
            3840,
            2160,
        );
    }
    let dt_solid_4k = t0.elapsed() / 4;
    eprintln!(
        "SUB_PROFILE: blake3_4k={:?} fnv1a_4k={:?} solid_slide_4k={:?} grad_slide_4k={:?}",
        dt_b3_4k,
        dt_fnv_4k,
        dt_solid_4k,
        dt_4k / iters_4k
    );

    // 4. Arena publish_live_source (changed) & publish_live_source_if_changed (unchanged)
    let mut source = LivePresentationSource::new(deck.clone());
    let mut arena_1080 = PresentationArena::new(1920, 1080, DEFAULT_PRESENTATION_PKU_KEY).unwrap();
    source.publish_to_arena(&mut arena_1080, 1920, 1080, 1).unwrap();

    // Unchanged 1080p
    let iters_unch = 200u32;
    let t0 = Instant::now();
    for i in 0..iters_unch {
        let out = source
            .publish_to_arena_if_changed(black_box(&mut arena_1080), 1920, 1080, 1000 + i as u64)
            .unwrap();
        black_box(out);
    }
    let dt_pub_unch_1080 = t0.elapsed() / iters_unch;

    // Changed 1080p
    let iters_chg = 10u32;
    let t0 = Instant::now();
    for i in 0..iters_chg {
        source.goto_slide((i as usize) & 1);
        let desc = source
            .publish_to_arena(black_box(&mut arena_1080), 1920, 1080, 2000 + i as u64)
            .unwrap();
        black_box(desc);
    }
    let dt_pub_chg_1080 = t0.elapsed() / iters_chg;

    // 4K Arena
    let mut arena_4k = PresentationArena::with_encoding(
        3840,
        2160,
        DEFAULT_PRESENTATION_PKU_KEY,
        PixelEncoding::Rgba8888Straight,
    )
    .unwrap();
    source.publish_to_arena(&mut arena_4k, 3840, 2160, 1).unwrap();

    let t0 = Instant::now();
    for i in 0..50u32 {
        let out = source
            .publish_to_arena_if_changed(black_box(&mut arena_4k), 3840, 2160, 1000 + i as u64)
            .unwrap();
        black_box(out);
    }
    let dt_pub_unch_4k = t0.elapsed() / 50;

    let t0 = Instant::now();
    for i in 0..4u32 {
        source.goto_slide((i as usize) & 1);
        let desc = source
            .publish_to_arena(black_box(&mut arena_4k), 3840, 2160, 2000 + i as u64)
            .unwrap();
        black_box(desc);
    }
    let dt_pub_chg_4k = t0.elapsed() / 4;

    eprintln!(
        "BENCH_RESULTS: render_1080p={:?}/frame | render_4k={:?}/frame | hash_4k={:?}/frame | pub_unch_1080p={:?}/frame | pub_chg_1080p={:?}/frame | pub_unch_4k_rgba={:?}/frame | pub_chg_4k_rgba={:?}/frame",
        dt_1080 / iters_1080,
        dt_4k / iters_4k,
        dt_hash_4k,
        dt_pub_unch_1080,
        dt_pub_chg_1080,
        dt_pub_unch_4k,
        dt_pub_chg_4k,
    );
}
