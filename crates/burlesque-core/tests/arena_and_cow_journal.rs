// SPDX-License-Identifier: GPL-3.0-only
//! Host integration tests for Wave 2 Q2 De-POSIXified Burlesque primitives:
//! - BLAKE3-256 & FNV-1a-64 content hashing
//! - Zero-copy double-buffered RO-sealed PKU `PresentationArena`
//! - Reader-lease safety, backpressure protection, epoch wraparound & O(1) revocation
//! - Incremental Copy-on-Write `CoWSlideJournal` delta replay, rollback, staging,
//!   compaction, and crash-safe WAL torn-tail recovery

use burlesque_core::animation::{BuildEffect, BuildStep, BuildTrigger};
use burlesque_core::arena::{
    pkru_for_revoked, pkru_for_ro_seal, pkru_for_rw_owner, pkru_is_revoked, pkru_is_ro_sealed,
    ArenaControlBlock, ArenaError, PixelEncoding, PresentationArena, PublishOutcome,
    SlideFrameDescriptor, SlidePublishMeta, ARENA_MAGIC, CACHE_LINE_BYTES,
    DEFAULT_PRESENTATION_PKU_KEY, DESCRIPTOR_MAGIC,
};
use burlesque_core::cow_journal::{
    decode_slide, encode_slide, CoWSlideJournal, JournalError, SlideDeltaOp, WAL_MAGIC,
    WAL_VERSION,
};
use burlesque_core::deck::{AspectRatio, Deck, Metadata, Slide};
use burlesque_core::elements::{
    Background, CodeBlock, FitMode, ImageElement, Paragraph, Shape, SlideElement,
    StrokeStyle, TableCell, TableElement, TextAlign, TextBox, TextRun, Transition,
};
use burlesque_core::hash::{blake3_hash, fnv1a_64, Blake3Hasher, ContentDigest};
use burlesque_core::layout::SlideLayout;
use burlesque_core::live_source::{LivePresentationSource, PresentationOverlayMode};
use burlesque_core::morph::ElementMeta;
use burlesque_core::theme::Theme;
use sex_canvas::{Color, Rect};
use sex_image::Image;

fn hex_of(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use core::fmt::Write;
        let _ = write!(&mut s, "{:02x}", b);
    }
    s
}

fn make_rich_deck(slide_count: usize) -> Deck {
    let mut deck = Deck::new(AspectRatio::Ratio16x9).with_theme(Theme::midnight_slate());
    deck.metadata = Metadata {
        title: String::from("SexOS SASOS Keynote"),
        author: String::from("Burlesque Engine"),
        date: String::from("2026-12-11"),
        description: String::from("Zero-copy presentation arena + CoW delta journal"),
    };

    for i in 0..slide_count {
        let layout = match i % 4 {
            0 => SlideLayout::TitleSlide,
            1 => SlideLayout::TitleAndBody,
            2 => SlideLayout::TwoColumn,
            _ => SlideLayout::Blank,
        };
        let slide = deck.add_slide(layout);
        slide.title = format!("Slide {} — Zero-Copy Architecture", i + 1);
        slide.set_speaker_notes(format!("Speaker cue for slide {}", i + 1));
        slide.transition = if i % 2 == 0 {
            Transition::Morph
        } else {
            Transition::Dissolve
        };
        slide.transition_duration_ms = 450;

        let tb = TextBox::new(Rect::new(80.0, 90.0, 1100.0, 220.0))
            .with_paragraph(Paragraph {
                runs: vec![
                    TextRun::plain(format!("Heading {}", i + 1), 42.0)
                        .bold()
                        .with_color(Color::rgb(0x38, 0xBD, 0xF8)),
                    TextRun::plain(" — PKU RO-sealed", 26.0).italic(),
                ],
                bullet_level: 0,
                alignment: TextAlign::Left,
                line_spacing: 1.3,
            })
            .with_paragraph(Paragraph::bullet(
                format!("Point {} with 0 memcpy", i + 1),
                24.0,
                1,
            ))
            .with_magic_key(format!("title-{}", i));
        slide.add_element_with_meta(
            SlideElement::TextBox(tb),
            ElementMeta::new()
                .with_id(format!("el-tb-{}", i))
                .with_morph_key(format!("title-{}", i)),
        );

        let shape = Shape::rounded_rect(
            Rect::new(100.0, 360.0, 380.0, 180.0),
            16.0,
            Some(Color::rgb(0x1E, 0x29, 0x3B)),
            Some(StrokeStyle {
                color: Color::rgb(0x38, 0xBD, 0xF8),
                width: 2.5,
            }),
        );
        slide.add_element(SlideElement::Shape(shape));
        slide.add_build(
            BuildStep::new(1, BuildEffect::Fade)
                .with_duration(300)
                .with_trigger(BuildTrigger::OnClick),
        );
    }

    deck
}

// ============================================================================
// 1. BLAKE3-256 & FNV-1a-64 Test Vectors
// ============================================================================

#[test]
fn test_blake3_official_vectors_and_streaming() {
    // Official BLAKE3 test vectors:
    // empty input ""
    assert_eq!(
        hex_of(&blake3_hash(b"")),
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    // "abc"
    assert_eq!(
        hex_of(&blake3_hash(b"abc")),
        "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    );

    // Official BLAKE3 sequential byte pattern (b[i] = (i % 251) as u8):
    // length = 1024 (exact 1 chunk)
    let input_1024: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
    assert_eq!(
        hex_of(&blake3_hash(&input_1024)),
        "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"
    );

    // length = 1025 (1 chunk + 1 byte -> parent merge)
    let input_1025: Vec<u8> = (0..1025).map(|i| (i % 251) as u8).collect();
    assert_eq!(
        hex_of(&blake3_hash(&input_1025)),
        "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
    );

    // length = 2048 (exact 2 chunks -> 1 parent node)
    let input_2048: Vec<u8> = (0..2048).map(|i| (i % 251) as u8).collect();
    assert_eq!(
        hex_of(&blake3_hash(&input_2048)),
        "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"
    );

    // length = 2049 (2 chunks + 1 byte -> 2-level Merkle tree)
    let input_2049: Vec<u8> = (0..2049).map(|i| (i % 251) as u8).collect();
    assert_eq!(
        hex_of(&blake3_hash(&input_2049)),
        "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"
    );

    // Multi-chunk streaming equivalence across odd chunk sizes (5000 bytes = 5 chunks)
    let big: Vec<u8> = (0..5000).map(|i| (i % 251) as u8).collect();
    let oneshot = blake3_hash(&big);
    assert_eq!(
        hex_of(&oneshot),
        "ee78d92070de3df1c57c37002abf0a6b1a6589acdeef4d8ffac7cf3d9e8f2836"
    );
    let mut streamer = Blake3Hasher::new();
    for chunk in big.chunks(73) {
        streamer.update(chunk);
    }
    assert_eq!(streamer.finalize(), oneshot);

    // Standard FNV-1a-64 vectors
    assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);
}

// ============================================================================
// 2. 64B Cache-Line Descriptor Layout & PKU Bit Discipline
// ============================================================================

#[test]
fn test_descriptor_64b_alignment_wire_roundtrip_and_pku_bits() {
    assert_eq!(core::mem::size_of::<SlideFrameDescriptor>(), CACHE_LINE_BYTES);
    assert_eq!(core::mem::align_of::<SlideFrameDescriptor>(), CACHE_LINE_BYTES);
    assert_eq!(core::mem::size_of::<ArenaControlBlock>(), CACHE_LINE_BYTES);
    assert_eq!(core::mem::align_of::<ArenaControlBlock>(), CACHE_LINE_BYTES);

    // PKU bit invariants across all valid user keys 1..=15
    for key in 1..=15u8 {
        let ro = pkru_for_ro_seal(key);
        let rw = pkru_for_rw_owner(key);
        let rev = pkru_for_revoked(key);

        assert!(pkru_is_ro_sealed(ro, key), "key {} must be RO-sealed (WD=1, AD=0)", key);
        assert!(!pkru_is_revoked(ro, key));
        assert!(!pkru_is_ro_sealed(rw, key));
        assert!(!pkru_is_revoked(rw, key));
        assert!(pkru_is_revoked(rev, key));
        // Key 0 write-disable bit (bit 1) must ALWAYS stay set in all PKRU words.
        assert_eq!((ro >> 1) & 1, 1);
        assert_eq!((rw >> 1) & 1, 1);
        assert_eq!((rev >> 1) & 1, 1);
    }

    // Wire serialization roundtrip of 64-byte descriptor
    let desc = SlideFrameDescriptor {
        magic: DESCRIPTOR_MAGIC,
        slot_index: 1,
        pku_key: DEFAULT_PRESENTATION_PKU_KEY,
        pixel_encoding: PixelEncoding::Rgba8888Straight as u8,
        overlay_mode: 2, // LowerThird
        epoch: 42,
        width: 320,
        height: 180,
        stride_bytes: 320 * 4,
        byte_len: 320 * 180 * 4,
        slide_index: 3,
        total_slides: 12,
        step_index: 2,
        total_steps: 4,
        flags: 0b0111,
        content_hash_fnv64: 0xDEAD_BEEF_CAFE_BABE,
        timestamp_us: 1_234_567,
    };
    let wire = desc.to_bytes();
    assert_eq!(wire.len(), 64);
    let parsed = SlideFrameDescriptor::from_bytes(&wire).expect("valid descriptor");
    assert_eq!(parsed, desc);
    assert_eq!(parsed.encoding(), Some(PixelEncoding::Rgba8888Straight));
    assert_eq!(parsed.overlay(), Some(PresentationOverlayMode::LowerThird));
    assert!(parsed.is_ro_sealed());
    assert!(parsed.is_animating());
    assert!(parsed.has_transparency());
    assert!(pkru_is_ro_sealed(parsed.pkru_word(), DEFAULT_PRESENTATION_PKU_KEY));

    // Corrupt magic or bad stride must be rejected
    let mut bad = wire;
    bad[0] ^= 0xFF;
    assert_eq!(SlideFrameDescriptor::from_bytes(&bad), Err(ArenaError::InvalidDescriptor));

    let mut bad_stride = wire;
    bad_stride[24] ^= 1;
    assert_eq!(
        SlideFrameDescriptor::from_bytes(&bad_stride),
        Err(ArenaError::InvalidDescriptor)
    );
}

// ============================================================================
// 3. Zero-Copy LivePresentationSource Publication & Buffer Reuse
// ============================================================================

#[test]
fn test_presentation_arena_zero_copy_publication_argb_and_rgba() {
    let deck = make_rich_deck(4);
    let mut source = LivePresentationSource::new(deck);

    // Test ARGB8888 native SexOS arena
    let mut arena = PresentationArena::new(320, 180, DEFAULT_PRESENTATION_PKU_KEY)
        .expect("create ARGB arena");
    assert_eq!(arena.control_block().magic(), ARENA_MAGIC);
    assert_eq!(arena.acquire_front().unwrap_err(), ArenaError::Unpublished);

    let desc1 = source
        .publish_to_arena(&mut arena, 320, 180, 10_000)
        .expect("publish slide 0");
    assert_eq!(desc1.epoch, 1);
    assert_eq!(desc1.slot_index, 0);
    assert_eq!(desc1.slide_index, 0);
    assert_eq!(desc1.total_slides, 4);
    assert!(desc1.is_ro_sealed());

    // Two concurrent Cabaret readers acquire leases to the EXACT SAME backing memory (0 copies)
    let lease_a = arena.acquire_front().expect("reader A lease");
    let lease_b = arena.acquire_front().expect("reader B lease");
    assert_eq!(lease_a.buffer_ptr_addr(), lease_b.buffer_ptr_addr());
    assert_eq!(lease_a.argb_pixels().as_ptr(), lease_b.argb_pixels().as_ptr());
    assert!(lease_a.is_ro_sealed());
    assert!(lease_a.verify_integrity());
    assert!(pkru_is_ro_sealed(lease_a.pku_pkru_word(), DEFAULT_PRESENTATION_PKU_KEY));

    // Pixel-for-pixel equality against direct software render
    let mut expected = vec![0u32; 320 * 180];
    assert!(source.render_argb_u32(&mut expected, 320, 180));
    assert_eq!(lease_a.argb_pixels(), expected.as_slice());

    let stats = arena.stats();
    assert_eq!(stats.bytes_copied_to_readers, 0);
    assert_eq!(stats.zero_copy_acquires, 2);
    assert_eq!(stats.active_front_leases, 2);
    assert_eq!(stats.active_back_leases, 0);

    drop(lease_a);
    drop(lease_b);
    assert_eq!(arena.stats().active_front_leases, 0);

    // Steady-state double-buffer alternation reuses the EXACT SAME two buffer addresses
    let mut slot0_addr = None;
    let mut slot1_addr = None;
    for step in 0..6 {
        source.next_step();
        source.flush_animations();
        let d = source
            .publish_to_arena(&mut arena, 320, 180, 20_000 + step * 16_666)
            .expect("publish frame");
        let lease = arena.acquire_front().expect("lease");
        assert!(lease.verify_integrity());
        if d.slot_index == 0 {
            if let Some(prev) = slot0_addr {
                assert_eq!(lease.buffer_ptr_addr(), prev, "slot 0 buffer must be reused in place");
            }
            slot0_addr = Some(lease.buffer_ptr_addr());
        } else {
            if let Some(prev) = slot1_addr {
                assert_eq!(lease.buffer_ptr_addr(), prev, "slot 1 buffer must be reused in place");
            }
            slot1_addr = Some(lease.buffer_ptr_addr());
        }
        assert_ne!(slot0_addr, slot1_addr);
    }

    // Test RGBA8888Straight mode across FullSlide, TransparentSlide, and LowerThird
    let mut rgba_arena = PresentationArena::with_encoding(
        240,
        135,
        7,
        PixelEncoding::Rgba8888Straight,
    )
    .expect("create RGBA arena");

    for mode in [
        PresentationOverlayMode::FullSlide,
        PresentationOverlayMode::TransparentSlide,
        PresentationOverlayMode::LowerThird,
    ] {
        source.set_overlay_mode(mode);
        let d = source
            .publish_to_arena(&mut rgba_arena, 240, 135, 99_000)
            .expect("publish RGBA");
        assert_eq!(d.overlay(), Some(mode));
        assert_eq!(d.has_transparency(), mode != PresentationOverlayMode::FullSlide);

        let lease = rgba_arena.acquire_front().expect("lease RGBA");
        assert!(lease.verify_integrity());
        let expected_rgba = source.render_rgba(240, 135);
        assert_eq!(lease.rgba_bytes().expect("rgba slice"), expected_rgba.as_slice());
    }
}

// ============================================================================
// 4. Reader-Lease Safety, Content Dedup, Epoch Wraparound & O(1) Revocation
// ============================================================================

#[test]
fn test_reader_lease_safety_prevents_back_buffer_tearing() {
    let deck = make_rich_deck(4);
    let mut source = LivePresentationSource::new(deck);
    let mut arena = PresentationArena::new(160, 90, 4).expect("arena");

    // 1. Publish Slide 0 -> front = slot 0
    let d0 = source.publish_to_arena(&mut arena, 160, 90, 1_000).unwrap();
    assert_eq!(d0.slot_index, 0);

    // Slow reader holds 2 leases on slot 0 (Slide 0)
    let slow_reader_1 = arena.acquire_front().unwrap();
    let slow_reader_2 = arena.acquire_front().unwrap();
    let snapshot_slide0 = slow_reader_1.argb_pixels().to_vec();
    assert_eq!(arena.stats().active_front_leases, 2);

    // 2. Advance to Slide 1 and publish into back slot 1 -> MUST SUCCEED while slot 0 is leased!
    source.goto_slide(1);
    assert!(arena.can_publish_back());
    let d1 = source.publish_to_arena(&mut arena, 160, 90, 2_000).unwrap();
    assert_eq!(d1.slot_index, 1);
    assert_eq!(d1.epoch, 2);

    // Fast reader acquires new front slot 1 (Slide 1); slow readers still see untorn Slide 0
    let fast_reader = arena.acquire_front().unwrap();
    assert_eq!(fast_reader.slot_index(), 1);
    assert_eq!(slow_reader_1.argb_pixels(), snapshot_slide0.as_slice());
    assert!(slow_reader_1.verify_integrity());
    assert!(fast_reader.verify_integrity());
    assert_ne!(slow_reader_1.descriptor().content_hash_fnv64, fast_reader.descriptor().content_hash_fnv64);
    assert_eq!(arena.stats().active_front_leases, 1);
    assert_eq!(arena.stats().active_back_leases, 2);

    // 3. Producer tries to publish Slide 2 into back slot 0 while slow readers hold it -> MUST BLOCK/FAIL!
    source.goto_slide(2);
    assert!(!arena.can_publish_back());
    let err = source
        .publish_to_arena(&mut arena, 160, 90, 3_000)
        .unwrap_err();
    assert_eq!(
        err,
        ArenaError::BackBufferLeased {
            slot: 0,
            active_leases: 2
        }
    );
    assert_eq!(arena.stats().lease_conflicts, 1);
    // Slot 0 pixels remain completely intact!
    assert_eq!(slow_reader_1.argb_pixels(), snapshot_slide0.as_slice());
    assert!(slow_reader_1.verify_integrity());

    // Dropping only 1 of the 2 slow leases still protects slot 0
    drop(slow_reader_1);
    assert_eq!(
        source.publish_to_arena(&mut arena, 160, 90, 3_500).unwrap_err(),
        ArenaError::BackBufferLeased {
            slot: 0,
            active_leases: 1
        }
    );
    assert_eq!(slow_reader_2.argb_pixels(), snapshot_slide0.as_slice());

    // Dropping the last lease on slot 0 allows immediate zero-allocation reclamation!
    drop(slow_reader_2);
    assert!(arena.can_publish_back());
    let d2 = source.publish_to_arena(&mut arena, 160, 90, 4_000).unwrap();
    assert_eq!(d2.slot_index, 0);
    assert_eq!(d2.epoch, 3);
    assert_eq!(d2.slide_index, 2);

    // Fast reader holding slot 1 is still completely unaffected
    assert!(fast_reader.verify_integrity());
    drop(fast_reader);
}

#[test]
fn test_arena_dedup_acquire_if_newer_wraparound_and_o1_revocation() {
    let deck = make_rich_deck(3);
    let mut source = LivePresentationSource::new(deck);

    // Seed initial epoch right before u64::MAX to verify safe wraparound (u64::MAX -> 1, skipping 0)
    let mut arena = PresentationArena::new(128, 72, 9)
        .unwrap()
        .with_initial_epoch(u64::MAX - 1);

    let d1 = source.publish_to_arena(&mut arena, 128, 72, 100).unwrap();
    assert_eq!(d1.epoch, u64::MAX);

    // Unchanged static slide should be deduplicated by publish_to_arena_if_changed
    let outcome = source
        .publish_to_arena_if_changed(&mut arena, 128, 72, 200)
        .unwrap();
    assert_eq!(outcome, PublishOutcome::Unchanged(d1));
    assert_eq!(arena.stats().unchanged_skips, 1);

    // acquire_if_newer skips when last_seen_epoch matches
    assert!(arena.acquire_if_newer(u64::MAX).unwrap().is_none());
    let lease1 = arena.acquire_if_newer(0).unwrap().expect("newer frame");
    assert_eq!(lease1.epoch(), u64::MAX);
    drop(lease1);

    // Next publish wraps u64::MAX -> 1 (never 0)
    source.goto_slide(1);
    let outcome2 = source
        .publish_to_arena_if_changed(&mut arena, 128, 72, 300)
        .unwrap();
    assert!(outcome2.was_published());
    assert_eq!(outcome2.descriptor().epoch, 1);
    assert!(arena.acquire_if_newer(u64::MAX).unwrap().is_some());

    // O(1) Revocation
    let active_lease = arena.acquire_front().unwrap();
    assert!(active_lease.is_valid());
    arena.revoke();
    assert!(active_lease.is_revoked());
    assert!(!active_lease.is_valid());
    assert!(!active_lease.verify_integrity());
    assert!(pkru_is_revoked(active_lease.pku_pkru_word(), 9));
    assert_eq!(arena.acquire_front().unwrap_err(), ArenaError::Revoked);
    assert_eq!(
        source.publish_to_arena(&mut arena, 128, 72, 400).unwrap_err(),
        ArenaError::Revoked
    );

    // Cannot rearm while stale lease is held
    assert_eq!(
        arena.rearm().unwrap_err(),
        ArenaError::ActiveLeasesRemaining { total_leases: 1 }
    );
    drop(active_lease);

    // Once stale leases drop, rearm succeeds and starts a clean generation
    arena.rearm().expect("rearm after lease release");
    assert_eq!(arena.acquire_front().unwrap_err(), ArenaError::Unpublished);
    let d_new = source
        .publish_to_arena(&mut arena, 128, 72, 500)
        .expect("publish after rearm");
    assert_eq!(d_new.epoch, 1);
    let fresh_lease = arena.acquire_front().expect("acquire after rearm");
    assert!(fresh_lease.is_valid());
    assert!(fresh_lease.verify_integrity());

    // Validation bounds checks
    assert_eq!(PresentationArena::new(0, 100, 5).unwrap_err(), ArenaError::InvalidDimensions);
    assert_eq!(PresentationArena::new(100, 100, 0).unwrap_err(), ArenaError::InvalidPkuKey);
    assert_eq!(PresentationArena::new(100, 100, 16).unwrap_err(), ArenaError::InvalidPkuKey);
    assert!(matches!(
        arena.publish_argb_with(SlidePublishMeta::default(), 256, 72, 600, |_, _, _| true),
        Err(ArenaError::DimensionsExceedCapacity { .. })
    ));
}

// ============================================================================
// 5. CoWSlideJournal Canonical Roundtrip, Incremental Deltas & Dedup
// ============================================================================

#[test]
fn test_cow_slide_canonical_codec_all_element_types() {
    let mut slide = Slide::new(42, SlideLayout::TwoColumn);
    slide.title = String::from("Full Element Fidelity");
    slide.set_speaker_notes("Remember to highlight zero-copy PKU!");
    slide.transition = Transition::MagicMove;
    slide.transition_duration_ms = 650;
    slide.hidden = true;
    slide.background_override = Some(Background::Gradient(
        Color::rgb(0x0B, 0x11, 0x20),
        Color::rgb(0x1E, 0x29, 0x3B),
    ));
    slide.rehearsed_dwell_ms = Some(4200);

    // TextBox
    slide.add_element_with_meta(
        SlideElement::TextBox(
            TextBox::new(Rect::new(10.0, 20.0, 400.0, 120.0))
                .with_paragraph(Paragraph {
                    runs: vec![
                        TextRun::plain("Hello ", 28.0).bold().mono(),
                        TextRun::plain("SexOS", 28.0)
                            .italic()
                            .with_color(Color::rgb(0xF4, 0x3F, 0x5E)),
                    ],
                    bullet_level: 2,
                    alignment: TextAlign::Center,
                    line_spacing: 1.4,
                })
                .with_magic_key("hero-text"),
        ),
        ElementMeta::new()
            .with_id("tb-0")
            .with_morph_key("hero-text")
            .with_rotation(15.0)
            .with_opacity(0.85),
    );

    // Shape variants
    slide.add_element(SlideElement::Shape(Shape::rounded_rect(
        Rect::new(50.0, 160.0, 200.0, 100.0),
        12.0,
        Some(Color::rgb(0x25, 0x63, 0xEB)),
        Some(StrokeStyle {
            color: Color::WHITE,
            width: 3.0,
        }),
    )));
    slide.add_element(SlideElement::Shape(Shape::ellipse(
        Rect::new(280.0, 160.0, 120.0, 120.0),
        None,
        None,
    )));
    slide.add_element(SlideElement::Shape(Shape::arrow(
        10.0,
        10.0,
        210.0,
        90.0,
        StrokeStyle {
            color: Color::rgb(0xF5, 0x9E, 0x0B),
            width: 2.0,
        },
    )));

    // Image with raw + decoded pixels
    let img = Image {
        width: 2,
        height: 2,
        pixels: vec![0xFFFF_0000, 0xFF00_FF00, 0xFF00_00FF, 0xFFFF_FFFF],
    };
    let mut img_el = ImageElement::from_image(Rect::new(420.0, 160.0, 180.0, 180.0), img, FitMode::Cover)
        .with_magic_key("img-0");
    img_el.data = vec![0x89, 0x50, 0x4E, 0x47];
    slide.add_element(SlideElement::Image(img_el));

    // Table
    let mut tbl = TableElement::new(Rect::new(620.0, 160.0, 400.0, 200.0), 2, 2);
    tbl.set_cell(0, 0, TableCell::new("Metric").bold().align(TextAlign::Center));
    tbl.set_cell(0, 1, TableCell::new("Value").bold());
    tbl.set_cell(1, 0, TableCell::new("Copy Bytes"));
    tbl.set_cell(1, 1, TableCell::new("0 B"));
    slide.add_element(SlideElement::Table(tbl));

    // Code block
    slide.add_element(SlideElement::Code(
        CodeBlock::new(Rect::new(50.0, 400.0, 800.0, 180.0), "let lease = arena.acquire_front()?;")
            .with_language("rust")
            .with_magic_key("code-0"),
    ));

    // Builds + delays
    slide.add_build(
        BuildStep::new(0, BuildEffect::PopScale)
            .with_paragraph(0)
            .with_duration(350)
            .with_trigger(BuildTrigger::AfterPrevious { delay_ms: 150 }),
    );
    slide.add_build(
        BuildStep::new(1, BuildEffect::FadeOut)
            .with_duration(250)
            .with_trigger(BuildTrigger::WithPrevious),
    );
    slide.set_build_delay_ms(0, 150);

    let encoded = encode_slide(&slide);
    let decoded = decode_slide(&encoded).expect("decode full slide");
    assert_eq!(decoded, slide);
    assert_eq!(CoWSlideJournal::hash_slide(&decoded), CoWSlideJournal::hash_slide(&slide));
}

#[test]
fn test_cow_journal_incremental_delta_dedup_replay_and_rollback() {
    let mut deck = make_rich_deck(30);
    let mut journal = CoWSlideJournal::from_deck(&deck, 1_000).expect("baseline commit");
    assert_eq!(journal.head_tx_id(), 1);
    assert_eq!(journal.blob_count(), 30);
    let full_baseline_bytes = journal.append_record_wal_bytes(1).unwrap().len();
    let deck_v1 = deck.clone();

    // No-op commit must skip WAL append cleanly
    let noop = journal.commit_deck(&deck, 1_500).unwrap();
    assert!(noop.skipped_noop);
    assert_eq!(noop.delta_bytes, 0);
    assert_eq!(noop.tx_id, 1);
    assert_eq!(noop.deduplicated_slides, 30);

    // Edit ONLY slide #14 out of 30 slides
    deck.slides[14].title = String::from("Slide 15 — Edited via CoW Delta");
    deck.slides[14].set_speaker_notes("Updated presenter cue");
    let receipt_v2 = journal.commit_deck(&deck, 2_000).unwrap();
    assert!(!receipt_v2.skipped_noop);
    assert_eq!(receipt_v2.tx_id, 2);
    assert_eq!(receipt_v2.changed_slides, 1);
    assert_eq!(receipt_v2.deduplicated_slides, 29);
    // Incremental delta must be drastically smaller than rewriting all 30 slides!
    assert!(
        receipt_v2.delta_bytes * 8 < full_baseline_bytes,
        "expected incremental delta ({} B) to be < 1/8th of full deck ({} B)",
        receipt_v2.delta_bytes,
        full_baseline_bytes
    );
    assert_eq!(journal.commits()[1].ops.len(), 1);
    assert!(matches!(
        journal.commits()[1].ops[0],
        SlideDeltaOp::ReplaceSlide {
            encoded_slide: Some(_),
            ..
        }
    ));
    let deck_v2 = deck.clone();

    // Revert slide #14 back to its exact v1 content -> CoW dedup must emit encoded_slide: None!
    deck.slides[14] = deck_v1.slides[14].clone();
    let receipt_v3 = journal.commit_deck(&deck, 3_000).unwrap();
    assert_eq!(receipt_v3.tx_id, 3);
    assert_eq!(receipt_v3.changed_slides, 1);
    assert!(matches!(
        journal.commits()[2].ops[0],
        SlideDeltaOp::ReplaceSlide {
            encoded_slide: None,
            ..
        }
    ));
    assert!(journal.stats().dedup_hits >= 1);
    assert_eq!(receipt_v3.new_state_hash, journal.commits()[0].new_state_hash);
    let deck_v3 = deck.clone();

    // Reorder slides (move slide 0 to index 29) -> 0 slide payload bytes!
    assert!(deck.move_slide(0, 29));
    let receipt_v4 = journal.commit_deck(&deck, 4_000).unwrap();
    assert_eq!(receipt_v4.tx_id, 4);
    assert_eq!(receipt_v4.changed_slides, 0);
    assert_eq!(receipt_v4.deduplicated_slides, 30);
    assert_eq!(journal.commits()[3].ops.len(), 1);
    assert!(matches!(
        journal.commits()[3].ops[0],
        SlideDeltaOp::ReorderSlides { .. }
    ));
    let deck_v4 = deck.clone();

    // Delete slide #5 and update theme
    deck.remove_slide(5);
    deck.set_theme(Theme::cyber_prism());
    let receipt_v5 = journal.commit_deck(&deck, 5_000).unwrap();
    assert_eq!(receipt_v5.tx_id, 5);
    let deck_v5 = deck.clone();

    // Full replay & historical point-in-time checkout across all 5 commits
    assert_eq!(journal.replay_all().unwrap(), deck_v5);
    assert_eq!(journal.checkout_tx(1).unwrap(), deck_v1);
    assert_eq!(journal.checkout_tx(2).unwrap(), deck_v2);
    assert_eq!(journal.checkout_tx(3).unwrap(), deck_v3);
    assert_eq!(journal.checkout_tx(4).unwrap(), deck_v4);
    assert_eq!(journal.checkout_tx(5).unwrap(), deck_v5);
    assert_eq!(journal.checkout_tx(99).unwrap_err(), JournalError::UnknownTransaction(99));

    // Rollback to tx 2 restores exact deck_v2 and allows clean new commits from tx 2 -> tx 3'
    assert_eq!(journal.rollback_to(0).unwrap_err(), JournalError::InvalidRollbackTarget(0));
    let restored = journal.rollback_to(2).expect("rollback to tx 2");
    assert_eq!(restored, deck_v2);
    assert_eq!(journal.head_tx_id(), 2);
    assert_eq!(journal.replay_all().unwrap(), deck_v2);

    // Branch a new commit after rollback
    let mut branched = restored;
    branched.slides[0].title = String::from("Post-Rollback Branch Title");
    let receipt_branch = journal.commit_deck(&branched, 6_000).unwrap();
    assert_eq!(receipt_branch.tx_id, 3);
    assert_eq!(journal.replay_all().unwrap(), branched);
}

#[test]
fn test_cow_journal_staged_transactions_and_compaction() {
    let deck = make_rich_deck(6);
    let mut journal = CoWSlideJournal::from_deck(&deck, 1_000).unwrap();

    // Staged transaction aborted -> leaves journal untouched
    let mut staged_abort = journal.begin_tx().unwrap();
    staged_abort.deck_mut().slides[0].title = String::from("Never Committed");
    journal.abort_staged(staged_abort);
    assert_eq!(journal.head_tx_id(), 1);
    assert_eq!(journal.replay_all().unwrap(), deck);

    // Two concurrent staged transactions: first commits, second must fail as stale!
    let mut tx_a = journal.begin_tx().unwrap();
    let mut tx_b = journal.begin_tx().unwrap();
    tx_a.deck_mut().slides[1].title = String::from("Committed by A");
    tx_b.deck_mut().slides[2].title = String::from("Conflicting B");

    let r_a = journal.commit_staged(tx_a, 2_000).expect("tx_a commits");
    assert_eq!(r_a.tx_id, 2);
    assert_eq!(
        journal.commit_staged(tx_b, 2_500).unwrap_err(),
        JournalError::StaleTransaction {
            expected_parent: 1,
            actual_head: 2
        }
    );

    // Multiple edits then compact -> collapses history & prunes orphaned blobs
    let mut cur = journal.replay_all().unwrap();
    for round in 0..5 {
        cur.slides[0].title = format!("Transient edit {}", round);
        journal.commit_deck(&cur, 3_000 + round * 100).unwrap();
    }
    let pre_compact_hash = journal.head_state_hash();
    let pre_compact_blobs = journal.blob_count();
    let pre_compact_wal = journal.to_wal_bytes().len();
    assert!(pre_compact_blobs > 6);

    let compact_receipt = journal.compact(9_000).expect("compact");
    assert_eq!(compact_receipt.tx_id, 1);
    assert_eq!(compact_receipt.new_state_hash, pre_compact_hash);
    assert_eq!(journal.head_state_hash(), pre_compact_hash);
    assert_eq!(journal.blob_count(), 6, "superseded blobs must be pruned");
    assert_eq!(journal.commits().len(), 1);
    assert!(journal.to_wal_bytes().len() < pre_compact_wal);
    assert_eq!(journal.replay_all().unwrap(), cur);

    // Compacted WAL must replay cleanly under strict mode
    let replayed = CoWSlideJournal::replay_wal_strict(&journal.to_wal_bytes()).unwrap();
    assert_eq!(replayed.replay_all().unwrap(), cur);
    assert_eq!(replayed.head_state_hash(), pre_compact_hash);
}

// ============================================================================
// 6. Crash-Safe WAL Persistence, Incremental Append & Torn-Tail Recovery
// ============================================================================

#[test]
fn test_cow_journal_wal_incremental_append_and_crash_torn_tail_recovery() {
    let mut deck = make_rich_deck(8);
    let mut journal = CoWSlideJournal::from_deck(&deck, 10_000).unwrap();

    // Simulate append-only block log without rewriting full file
    let mut incremental_wal = Vec::new();
    incremental_wal.extend_from_slice(&WAL_MAGIC);
    incremental_wal.extend_from_slice(&WAL_VERSION.to_le_bytes());
    incremental_wal.extend_from_slice(&0u32.to_le_bytes());
    incremental_wal.extend_from_slice(journal.append_record_wal_bytes(1).unwrap());

    let mut checkpoints = vec![deck.clone()];
    let mut frame_boundaries = vec![incremental_wal.len()];

    for tx in 2..=5u64 {
        let idx = (tx as usize) % deck.slides.len();
        deck.slides[idx].title = format!("Crash-Safe Tx {}", tx);
        deck.slides[idx].set_speaker_notes(format!("Notes at tx {}", tx));
        let receipt = journal.commit_deck(&deck, tx * 10_000).unwrap();
        assert_eq!(receipt.tx_id, tx);
        incremental_wal.extend_from_slice(journal.append_record_wal_bytes(tx).unwrap());
        checkpoints.push(deck.clone());
        frame_boundaries.push(incremental_wal.len());
    }

    // Incremental append-only WAL must be byte-for-byte identical to full to_wal_bytes()
    assert_eq!(incremental_wal, journal.to_wal_bytes());

    // Strict replay of clean WAL succeeds completely
    let strict = CoWSlideJournal::replay_wal_strict(&incremental_wal).expect("strict replay");
    assert_eq!(strict.head_tx_id(), 5);
    assert_eq!(strict.head_state_hash(), journal.head_state_hash());
    assert_eq!(strict.replay_all().unwrap(), checkpoints[4]);

    // Simulate power-loss torn tail on tx 5 across multiple cut points:
    // 1. Mid-frame-header (5 bytes into tx 5)
    // 2. Mid-payload (halfway through tx 5)
    // 3. Mid-checksum / missing commit sentinel (2 bytes before EOF)
    let tx4_end = frame_boundaries[3];
    let tx5_end = frame_boundaries[4];
    let cut_points = [
        tx4_end + 5,
        tx4_end + (tx5_end - tx4_end) / 2,
        tx5_end - 12,
        tx5_end - 2,
    ];

    for cut in cut_points {
        let torn = &incremental_wal[..cut];
        // Strict mode must reject torn WAL
        assert!(CoWSlideJournal::replay_wal_strict(torn).is_err());

        // Crash-safe recovery must discard ONLY the torn tail and recover tx 1..=4 intact!
        let (recovered, report) =
            CoWSlideJournal::recover_from_wal(torn).expect("crash recovery should succeed");
        assert!(report.torn_tail_discarded);
        assert_eq!(report.recovered_tx_id, 4);
        assert_eq!(report.valid_records, 4);
        assert_eq!(report.truncated_tail_bytes, cut - tx4_end);
        assert_eq!(recovered.replay_all().unwrap(), checkpoints[3]);
    }

    // Flipped bit in the tail frame's payload (unflushed corrupt write at EOF) -> recovered cleanly to tx 4
    let mut corrupt_tail = incremental_wal.clone();
    corrupt_tail[tx4_end + 20] ^= 0x80;
    assert!(matches!(
        CoWSlideJournal::replay_wal_strict(&corrupt_tail),
        Err(JournalError::ChecksumMismatch { tx_id: 5 })
    ));
    let (recovered_tail, report_tail) =
        CoWSlideJournal::recover_from_wal(&corrupt_tail).expect("corrupt tail discarded");
    assert!(report_tail.torn_tail_discarded);
    assert_eq!(report_tail.recovered_tx_id, 4);
    assert_eq!(recovered_tail.replay_all().unwrap(), checkpoints[3]);

    // Mid-log bit flip in tx 2 (followed by valid tx 3..5) MUST be rejected even during recovery!
    let tx1_end = frame_boundaries[0];
    let mut corrupt_mid = incremental_wal.clone();
    corrupt_mid[tx1_end + 20] ^= 0x01;
    assert_eq!(
        CoWSlideJournal::recover_from_wal(&corrupt_mid).unwrap_err(),
        JournalError::ChecksumMismatch { tx_id: 2 }
    );

    // Invalid WAL header rejected
    let mut bad_hdr = incremental_wal.clone();
    bad_hdr[0] = b'X';
    assert_eq!(
        CoWSlideJournal::recover_from_wal(&bad_hdr).unwrap_err(),
        JournalError::InvalidWalHeader
    );
    assert_eq!(
        CoWSlideJournal::recover_from_wal(&[0u8; 4]).unwrap_err(),
        JournalError::InvalidWalHeader
    );
    assert_eq!(ContentDigest::ZERO.is_zero(), true);
}
