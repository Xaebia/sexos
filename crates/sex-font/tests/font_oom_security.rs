// SPDX-License-Identifier: GPL-3.0-only
//! Security & OOM-hardening regression tests for `sex-font`'s `COLR`/`CPAL`
//! color table parsers and `WOFF1`/`WOFF2` webfont container validators.
//!
//! Covers fail-before/pass-after cracks:
//! - Unbounded `Vec::with_capacity` on untrusted header counts (`CPAL`, `COLR`, `WOFF1`, `WOFF2`).
//! - WOFF2 `transformLength` / Brotli-stream OOM bombs, `loca` reconstruction bombs,
//!   unpaired `glyf`/`loca` transforms, and lying `total_sfnt_size` headers.
//! - Overlapping `CPAL`/`COLR` header-record offsets and `WOFF1`/`WOFF2` metadata/private blocks.
//! - Integer overflows (`checked_add`/`checked_mul`/`saturating_add`) and slice panics.
//! - Valid round-trips for `CPAL`, `COLR`, `WOFF1`, `WOFF2`, and `WebFontRegistry`.

#![cfg(feature = "alloc")]

use sex_font::emoji_color_table::{
    composite_color_layers, ColorTableError, ColrTable, CpalTable, EmojiClusterKind,
    EmojiSequenceResolver, ResolvedColorLayer, Rgba8, MAX_CPAL_PALETTES, PALETTE_FOREGROUND,
};
use sex_font::webfont_woff2::{
    decode_255_uint16, decode_uint_base128, FontFaceRule, FontWeightRange, RegistryConfig,
    SfntFlavor, WebFontError, WebFontRegistry, WoffContainer, WoffError, WoffFormat,
    MAX_SFNT_BYTES, MAX_WOFF2_LOCA_BYTES, MAX_WOFF_TABLES, SFNT_FLAVOR_CFF, SFNT_FLAVOR_TRUETYPE,
    WOFF1_HEADER_SIZE, WOFF1_MAGIC, WOFF1_TABLE_ENTRY_SIZE, WOFF2_HEADER_SIZE, WOFF2_MAGIC,
};

fn encode_uint_base128(mut val: u32) -> Vec<u8> {
    let mut chunks = Vec::new();
    chunks.push((val & 0x7F) as u8);
    val >>= 7;
    while val > 0 {
        chunks.push(((val & 0x7F) as u8) | 0x80);
        val >>= 7;
    }
    chunks.reverse();
    chunks
}

fn build_cpal_v0(
    num_palette_entries: u16,
    palette_starts: &[u16],
    colors: &[Rgba8],
) -> Vec<u8> {
    let color_records_offset = (12 + palette_starts.len() * 2) as u32;
    let mut buf = Vec::new();
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&num_palette_entries.to_be_bytes());
    buf.extend_from_slice(&(palette_starts.len() as u16).to_be_bytes());
    buf.extend_from_slice(&(colors.len() as u16).to_be_bytes());
    buf.extend_from_slice(&color_records_offset.to_be_bytes());
    for &start in palette_starts {
        buf.extend_from_slice(&start.to_be_bytes());
    }
    for c in colors {
        buf.push(c.b);
        buf.push(c.g);
        buf.push(c.r);
        buf.push(c.a);
    }
    buf
}

fn build_colr_v0(bases: &[(u16, u16, u16)], layers: &[(u16, u16)]) -> Vec<u8> {
    let base_offset = 14u32;
    let layer_offset = base_offset + (bases.len() * 6) as u32;
    let mut buf = Vec::new();
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&(bases.len() as u16).to_be_bytes());
    buf.extend_from_slice(&base_offset.to_be_bytes());
    buf.extend_from_slice(&layer_offset.to_be_bytes());
    buf.extend_from_slice(&(layers.len() as u16).to_be_bytes());
    for &(gid, first_layer, num_layers) in bases {
        buf.extend_from_slice(&gid.to_be_bytes());
        buf.extend_from_slice(&first_layer.to_be_bytes());
        buf.extend_from_slice(&num_layers.to_be_bytes());
    }
    for &(gid, palette_idx) in layers {
        buf.extend_from_slice(&gid.to_be_bytes());
        buf.extend_from_slice(&palette_idx.to_be_bytes());
    }
    buf
}

fn align4(v: u32) -> u32 {
    (v + 3) & !3
}

fn build_woff1_with_extras(
    flavor: u32,
    tables: &[([u8; 4], u32, u32)],
    meta: Option<(u32, &[u8])>,
    priv_data: Option<&[u8]>,
) -> Vec<u8> {
    let dir_end = WOFF1_HEADER_SIZE + tables.len() * WOFF1_TABLE_ENTRY_SIZE;
    let mut body = Vec::new();
    let mut entries = Vec::new();
    let mut total_sfnt_size: u32 = 12 + (tables.len() as u32) * 16;

    for &(tag, comp_len, orig_len) in tables {
        let offset = (dir_end + body.len()) as u32;
        body.resize(body.len() + comp_len as usize, 0xCC);
        while body.len() % 4 != 0 {
            body.push(0);
        }
        total_sfnt_size += align4(orig_len);
        entries.push((tag, offset, comp_len, orig_len, 0xDEAD_BEEFu32));
    }

    let (meta_offset, meta_length, meta_orig_length) = if let Some((orig_len, bytes)) = meta {
        let off = (dir_end + body.len()) as u32;
        body.extend_from_slice(bytes);
        while body.len() % 4 != 0 {
            body.push(0);
        }
        (off, bytes.len() as u32, orig_len)
    } else {
        (0, 0, 0)
    };

    let (priv_offset, priv_length) = if let Some(bytes) = priv_data {
        let off = (dir_end + body.len()) as u32;
        body.extend_from_slice(bytes);
        (off, bytes.len() as u32)
    } else {
        (0, 0)
    };

    let total_len = (dir_end + body.len()) as u32;
    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(&WOFF1_MAGIC.to_be_bytes());
    out.extend_from_slice(&flavor.to_be_bytes());
    out.extend_from_slice(&total_len.to_be_bytes());
    out.extend_from_slice(&(tables.len() as u16).to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&total_sfnt_size.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&meta_offset.to_be_bytes());
    out.extend_from_slice(&meta_length.to_be_bytes());
    out.extend_from_slice(&meta_orig_length.to_be_bytes());
    out.extend_from_slice(&priv_offset.to_be_bytes());
    out.extend_from_slice(&priv_length.to_be_bytes());

    for (tag, offset, comp_len, orig_len, checksum) in entries {
        out.extend_from_slice(&tag);
        out.extend_from_slice(&offset.to_be_bytes());
        out.extend_from_slice(&comp_len.to_be_bytes());
        out.extend_from_slice(&orig_len.to_be_bytes());
        out.extend_from_slice(&checksum.to_be_bytes());
    }
    out.extend_from_slice(&body);
    out
}

fn build_woff2_with_extras(
    flavor: u32,
    total_sfnt_size: u32,
    compressed_payload: &[u8],
    tables: &[(u8, u8, Option<[u8; 4]>, u32, Option<u32>)],
    meta: Option<(u32, &[u8])>,
    priv_data: Option<&[u8]>,
) -> Vec<u8> {
    let mut dir = Vec::new();
    for &(known_idx, xform_ver, custom_tag, orig_len, xform_len) in tables {
        let flags = (known_idx & 0x3F) | ((xform_ver & 0x03) << 6);
        dir.push(flags);
        if known_idx == 63 {
            dir.extend_from_slice(&custom_tag.expect("custom tag"));
        }
        dir.extend_from_slice(&encode_uint_base128(orig_len));
        if let Some(xl) = xform_len {
            dir.extend_from_slice(&encode_uint_base128(xl));
        }
    }

    let mut tail = Vec::new();
    tail.extend_from_slice(compressed_payload);
    while tail.len() % 4 != 0 {
        tail.push(0);
    }

    let (meta_offset, meta_length, meta_orig_length) = if let Some((orig_len, bytes)) = meta {
        let off = (WOFF2_HEADER_SIZE + dir.len() + tail.len()) as u32;
        tail.extend_from_slice(bytes);
        while tail.len() % 4 != 0 {
            tail.push(0);
        }
        (off, bytes.len() as u32, orig_len)
    } else {
        (0, 0, 0)
    };

    let (priv_offset, priv_length) = if let Some(bytes) = priv_data {
        let off = (WOFF2_HEADER_SIZE + dir.len() + tail.len()) as u32;
        tail.extend_from_slice(bytes);
        (off, bytes.len() as u32)
    } else {
        (0, 0)
    };

    let total_len = (WOFF2_HEADER_SIZE + dir.len() + tail.len()) as u32;
    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(&WOFF2_MAGIC.to_be_bytes());
    out.extend_from_slice(&flavor.to_be_bytes());
    out.extend_from_slice(&total_len.to_be_bytes());
    out.extend_from_slice(&(tables.len() as u16).to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&total_sfnt_size.to_be_bytes());
    out.extend_from_slice(&(compressed_payload.len() as u32).to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&meta_offset.to_be_bytes());
    out.extend_from_slice(&meta_length.to_be_bytes());
    out.extend_from_slice(&meta_orig_length.to_be_bytes());
    out.extend_from_slice(&priv_offset.to_be_bytes());
    out.extend_from_slice(&priv_length.to_be_bytes());
    out.extend_from_slice(&dir);
    out.extend_from_slice(&tail);
    out
}

// ============================================================================
// 1. CPAL OOM, Bounds & Overlap Hardening
// ============================================================================

#[test]
fn cpal_rejects_huge_counts_on_truncated_header_without_oom() {
    // 12-byte CPAL header claiming u16::MAX palettes and u16::MAX color records.
    let mut hdr = Vec::new();
    hdr.extend_from_slice(&0u16.to_be_bytes()); // version
    hdr.extend_from_slice(&1u16.to_be_bytes()); // num_palette_entries
    hdr.extend_from_slice(&u16::MAX.to_be_bytes()); // num_palettes
    hdr.extend_from_slice(&u16::MAX.to_be_bytes()); // num_color_records
    hdr.extend_from_slice(&12u32.to_be_bytes()); // color_records_offset
    assert_eq!(CpalTable::parse(&hdr), Err(ColorTableError::InvalidHeader));

    // At exact MAX_CPAL_PALETTES but truncated to header only -> Truncated, zero huge alloc.
    let mut hdr_cap = Vec::new();
    hdr_cap.extend_from_slice(&0u16.to_be_bytes());
    hdr_cap.extend_from_slice(&1u16.to_be_bytes());
    hdr_cap.extend_from_slice(&(MAX_CPAL_PALETTES as u16).to_be_bytes());
    hdr_cap.extend_from_slice(&u16::MAX.to_be_bytes());
    hdr_cap.extend_from_slice(&((12 + MAX_CPAL_PALETTES * 2) as u32).to_be_bytes());
    assert_eq!(CpalTable::parse(&hdr_cap), Err(ColorTableError::Truncated));
}

#[test]
fn cpal_rejects_palette_count_exceeding_cap_even_with_full_buffer() {
    let over_cap = MAX_CPAL_PALETTES + 1;
    let starts = vec![0u16; over_cap];
    let bytes = build_cpal_v0(1, &starts, &[Rgba8::WHITE]);
    assert_eq!(CpalTable::parse(&bytes), Err(ColorTableError::InvalidHeader));
}

#[test]
fn cpal_rejects_header_aliasing_offset_and_u32_max_overflow() {
    // color_records_offset = 0 aliases the 12-byte CPAL header as BGRA colors.
    let mut alias_hdr = build_cpal_v0(1, &[0], &[Rgba8::WHITE]);
    alias_hdr[8..12].copy_from_slice(&0u32.to_be_bytes());
    assert_eq!(
        CpalTable::parse(&alias_hdr),
        Err(ColorTableError::InvalidHeader)
    );

    // color_records_offset = 12 aliases colorRecordIndices.
    alias_hdr[8..12].copy_from_slice(&12u32.to_be_bytes());
    assert_eq!(
        CpalTable::parse(&alias_hdr),
        Err(ColorTableError::InvalidHeader)
    );

    // color_records_offset = u32::MAX must not overflow or panic.
    alias_hdr[8..12].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(CpalTable::parse(&alias_hdr).is_err());

    // num_color_records < num_palette_entries rejected early before allocation.
    let mut too_few = build_cpal_v0(4, &[0], &[Rgba8::BLACK, Rgba8::WHITE]);
    too_few[6..8].copy_from_slice(&2u16.to_be_bytes());
    assert_eq!(
        CpalTable::parse(&too_few),
        Err(ColorTableError::OutOfBoundsIndex)
    );

    // Palette start index u16 wraparound: start = 0xFFFF, entries = 2.
    let wrap = build_cpal_v0(2, &[u16::MAX], &[Rgba8::BLACK, Rgba8::WHITE]);
    assert_eq!(
        CpalTable::parse(&wrap),
        Err(ColorTableError::OutOfBoundsIndex)
    );
}

// ============================================================================
// 2. COLR OOM, Bounds, Overlap & Compositor Hardening
// ============================================================================

#[test]
fn colr_rejects_huge_counts_and_header_aliasing_offsets() {
    // 14-byte COLR header claiming u16::MAX base glyphs and u16::MAX layers.
    let mut hdr = Vec::new();
    hdr.extend_from_slice(&0u16.to_be_bytes());
    hdr.extend_from_slice(&u16::MAX.to_be_bytes());
    hdr.extend_from_slice(&14u32.to_be_bytes());
    hdr.extend_from_slice(&14u32.to_be_bytes());
    hdr.extend_from_slice(&u16::MAX.to_be_bytes());
    assert_eq!(ColrTable::parse(&hdr), Err(ColorTableError::Truncated));

    // base_glyphs_offset aliasing header (< 14) with non-zero count.
    let mut alias_base = build_colr_v0(&[(1, 0, 1)], &[(2, 0)]);
    alias_base[4..8].copy_from_slice(&2u32.to_be_bytes());
    assert_eq!(
        ColrTable::parse(&alias_base),
        Err(ColorTableError::InvalidHeader)
    );

    // layers_offset aliasing header (< 14) with non-zero count.
    let mut alias_layers = build_colr_v0(&[(1, 0, 1)], &[(2, 0)]);
    alias_layers[8..12].copy_from_slice(&4u32.to_be_bytes());
    assert_eq!(
        ColrTable::parse(&alias_layers),
        Err(ColorTableError::InvalidHeader)
    );

    // u32::MAX offsets do not overflow.
    let mut max_off = build_colr_v0(&[(1, 0, 1)], &[(2, 0)]);
    max_off[4..8].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(ColrTable::parse(&max_off).is_err());

    // first_layer_index + num_layers u16 wraparound.
    let wrap = build_colr_v0(&[(1, u16::MAX, 2)], &[(2, 0), (3, 0)]);
    assert_eq!(
        ColrTable::parse(&wrap),
        Err(ColorTableError::OutOfBoundsIndex)
    );

    // Empty COLR v0 table with zero offsets is spec-valid.
    let empty_colr = [0u8; 14];
    let parsed = ColrTable::parse(&empty_colr).expect("empty COLR v0");
    assert_eq!(parsed.num_base_glyphs(), 0);
    assert_eq!(parsed.num_layers(), 0);
}

#[test]
fn colr_cpal_valid_roundtrip_and_oob_palette_safety() {
    let c0 = Rgba8::new(250, 180, 20, 255);
    let c1 = Rgba8::new(20, 40, 90, 200);
    let c2 = Rgba8::new(10, 200, 120, 255);
    let fg = Rgba8::new(255, 255, 255, 255);

    // 2 palettes of 2 entries each sharing record 1.
    let cpal_bytes = build_cpal_v0(2, &[0, 1], &[c0, c1, c2]);
    let cpal = CpalTable::parse(&cpal_bytes).expect("valid multi-palette CPAL");
    assert_eq!(cpal.num_palettes(), 2);
    assert_eq!(cpal.palette(0), Some(&[c0, c1][..]));
    assert_eq!(cpal.palette(1), Some(&[c1, c2][..]));
    assert_eq!(cpal.palette(2), None);
    assert_eq!(cpal.color(0, u16::MAX), None);

    // Unsorted base glyph records + one glyph referencing an OOB palette entry (index 99).
    let colr_bytes = build_colr_v0(
        &[(50, 0, 2), (10, 2, 1)],
        &[(100, 1), (101, PALETTE_FOREGROUND), (102, 99)],
    );
    let colr = ColrTable::parse(&colr_bytes).expect("valid COLR");
    assert_eq!(
        colr.resolve_glyph(50, &cpal, 1, fg),
        Some(vec![
            ResolvedColorLayer {
                glyph_id: 100,
                color: c2,
            },
            ResolvedColorLayer {
                glyph_id: 101,
                color: fg,
            },
        ])
    );
    // Out-of-bounds palette entry returns None cleanly instead of panicking.
    assert_eq!(colr.resolve_glyph(10, &cpal, 0, fg), None);
    assert_eq!(colr.resolve_glyph(50, &cpal, 99, fg), None);
}

#[test]
fn compositor_overflow_and_emoji_deep_zwj_chain_no_panic() {
    let mut out = [0u8; 16];
    assert_eq!(
        composite_color_layers(usize::MAX, 2, &[], &mut out),
        Err(ColorTableError::BufferTooSmall)
    );
    assert_eq!(
        composite_color_layers(usize::MAX / 2, 1, &[], &mut out),
        Err(ColorTableError::BufferTooSmall)
    );

    // 2,000-emoji ZWJ chain: strictly iterative, zero recursion/stack overflow.
    let mut long_zwj = String::new();
    for i in 0..2_000 {
        if i > 0 {
            long_zwj.push('\u{200D}');
        }
        long_zwj.push('😀');
    }
    let clusters = EmojiSequenceResolver::resolve(&long_zwj);
    assert_eq!(clusters.len(), 1);
    assert_eq!(clusters[0].kind, EmojiClusterKind::ZwjSequence);
    assert_eq!(clusters[0].scalar_count, 3_999);
}

// ============================================================================
// 3. WOFF1 OOM, Overflow & Block-Overlap Hardening
// ============================================================================

#[test]
fn woff1_rejects_truncated_huge_table_dir_and_table_overflows() {
    // 44-byte WOFF1 header declaring MAX_WOFF_TABLES with zero directory bytes.
    let mut hdr = vec![0u8; WOFF1_HEADER_SIZE];
    hdr[0..4].copy_from_slice(&WOFF1_MAGIC.to_be_bytes());
    hdr[4..8].copy_from_slice(&SFNT_FLAVOR_TRUETYPE.to_be_bytes());
    hdr[8..12].copy_from_slice(&(WOFF1_HEADER_SIZE as u32).to_be_bytes());
    hdr[12..14].copy_from_slice(&MAX_WOFF_TABLES.to_be_bytes());
    hdr[16..20].copy_from_slice(&4096u32.to_be_bytes());
    assert_eq!(
        WoffContainer::parse(&hdr),
        Err(WoffError::TruncatedTableDirectory)
    );

    // num_tables = MAX_WOFF_TABLES + 1 -> TooManyTables.
    hdr[12..14].copy_from_slice(&(MAX_WOFF_TABLES + 1).to_be_bytes());
    assert_eq!(
        WoffContainer::parse(&hdr),
        Err(WoffError::TooManyTables(MAX_WOFF_TABLES + 1))
    );

    // Table entry with offset = u32::MAX, comp_length = 16 -> overflow/OOB, no panic.
    let mut bad_off = build_woff1_with_extras(SFNT_FLAVOR_CFF, &[(*b"CFF ", 16, 32)], None, None);
    bad_off[WOFF1_HEADER_SIZE + 4..WOFF1_HEADER_SIZE + 8]
        .copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(matches!(
        WoffContainer::parse(&bad_off),
        Err(WoffError::Overflow | WoffError::TableOutOfBounds { .. })
    ));
}

#[test]
fn woff1_rejects_overlapping_metadata_and_private_blocks_and_accepts_valid_roundtrip() {
    let valid = build_woff1_with_extras(
        SFNT_FLAVOR_CFF,
        &[(*b"CFF ", 32, 64), (*b"head", 54, 54)],
        Some((128, b"<metadata/>")),
        Some(b"private-bytes"),
    );
    let parsed = WoffContainer::parse(&valid).expect("valid WOFF1 with meta & priv");
    assert_eq!(parsed.format, WoffFormat::Woff1);
    assert_eq!(parsed.flavor, SfntFlavor::Cff);
    assert_eq!(parsed.num_tables, 2);
    assert_eq!(parsed.meta_orig_length, 128);
    assert_eq!(parsed.priv_length, 13);

    // Metadata offset pointing back into table data -> InvalidMetadataBounds.
    let mut meta_overlaps_table = valid.clone();
    let dir_end = (WOFF1_HEADER_SIZE + 2 * WOFF1_TABLE_ENTRY_SIZE) as u32;
    meta_overlaps_table[24..28].copy_from_slice(&dir_end.to_be_bytes());
    assert_eq!(
        WoffContainer::parse(&meta_overlaps_table),
        Err(WoffError::InvalidMetadataBounds)
    );

    // Private data overlapping metadata -> InvalidPrivateDataBounds.
    let mut priv_overlaps_meta = valid.clone();
    priv_overlaps_meta[36..40].copy_from_slice(&parsed.meta_offset.to_be_bytes());
    assert_eq!(
        WoffContainer::parse(&priv_overlaps_meta),
        Err(WoffError::InvalidPrivateDataBounds)
    );

    // Non-empty metadata with meta_orig_length == 0 -> InvalidMetadataBounds.
    let mut zero_meta_orig = valid.clone();
    zero_meta_orig[32..36].copy_from_slice(&0u32.to_be_bytes());
    assert_eq!(
        WoffContainer::parse(&zero_meta_orig),
        Err(WoffError::InvalidMetadataBounds)
    );

    // Metadata orig_length > MAX_SFNT_BYTES -> SfntBombDetected.
    let mut bomb_meta_orig = valid;
    bomb_meta_orig[32..36].copy_from_slice(&(MAX_SFNT_BYTES + 1).to_be_bytes());
    assert_eq!(
        WoffContainer::parse(&bomb_meta_orig),
        Err(WoffError::SfntBombDetected {
            total_sfnt_size: MAX_SFNT_BYTES + 1,
            max_allowed: MAX_SFNT_BYTES,
        })
    );
}

// ============================================================================
// 4. WOFF2 OOM, Transform Bomb & glyf/loca Reconstruction Hardening
// ============================================================================

#[test]
fn woff2_rejects_truncated_huge_table_dir_before_allocating() {
    // 48-byte WOFF2 header claiming MAX_WOFF_TABLES with zero directory bytes.
    let mut hdr = vec![0u8; WOFF2_HEADER_SIZE];
    hdr[0..4].copy_from_slice(&WOFF2_MAGIC.to_be_bytes());
    hdr[4..8].copy_from_slice(&SFNT_FLAVOR_TRUETYPE.to_be_bytes());
    hdr[8..12].copy_from_slice(&(WOFF2_HEADER_SIZE as u32).to_be_bytes());
    hdr[12..14].copy_from_slice(&MAX_WOFF_TABLES.to_be_bytes());
    hdr[16..20].copy_from_slice(&8192u32.to_be_bytes());
    hdr[20..24].copy_from_slice(&16u32.to_be_bytes());
    assert_eq!(
        WoffContainer::parse(&hdr),
        Err(WoffError::TruncatedTableDirectory)
    );

    // Truncated custom tag (known_idx == 63 with only 2 tag bytes).
    let mut trunc_custom = vec![0u8; WOFF2_HEADER_SIZE + 3];
    let len = trunc_custom.len() as u32;
    trunc_custom[0..4].copy_from_slice(&WOFF2_MAGIC.to_be_bytes());
    trunc_custom[4..8].copy_from_slice(&SFNT_FLAVOR_CFF.to_be_bytes());
    trunc_custom[8..12].copy_from_slice(&len.to_be_bytes());
    trunc_custom[12..14].copy_from_slice(&1u16.to_be_bytes());
    trunc_custom[16..20].copy_from_slice(&256u32.to_be_bytes());
    trunc_custom[20..24].copy_from_slice(&1u32.to_be_bytes());
    trunc_custom[WOFF2_HEADER_SIZE] = 63; // custom tag flag
    trunc_custom[WOFF2_HEADER_SIZE + 1] = b'A';
    trunc_custom[WOFF2_HEADER_SIZE + 2] = b'B';
    assert_eq!(
        WoffContainer::parse(&trunc_custom),
        Err(WoffError::TruncatedTableDirectory)
    );
}

#[test]
fn woff2_rejects_transform_length_oom_bomb_and_loca_reconstruction_bombs() {
    // 1. glyf transformLength = u32::MAX with tiny orig_length = 64 -> must be rejected!
    let glyf_xform_bomb = build_woff2_with_extras(
        SFNT_FLAVOR_TRUETYPE,
        1024,
        &[0xAA; 16],
        &[
            (10, 0, None, 64, Some(u32::MAX)),
            (11, 0, None, 16, Some(0)),
        ],
        None,
        None,
    );
    assert_eq!(
        WoffContainer::parse(&glyf_xform_bomb),
        Err(WoffError::SfntBombDetected {
            total_sfnt_size: u32::MAX,
            max_allowed: MAX_SFNT_BYTES,
        })
    );

    // 2. Cumulative transformLength bomb across two tables summing > MAX_SFNT_BYTES.
    let half_plus = MAX_SFNT_BYTES / 2 + 64;
    let cumulative_xform_bomb = build_woff2_with_extras(
        SFNT_FLAVOR_TRUETYPE,
        4096,
        &[0xBB; 16],
        &[
            (3, 1, None, 128, Some(half_plus)),  // transformed hmtx
            (10, 0, None, 128, Some(half_plus)), // transformed glyf
            (11, 0, None, 16, Some(0)),          // transformed loca
        ],
        None,
        None,
    );
    assert_eq!(
        WoffContainer::parse(&cumulative_xform_bomb),
        Err(WoffError::SfntBombDetected {
            total_sfnt_size: half_plus * 2,
            max_allowed: MAX_SFNT_BYTES,
        })
    );

    // 3. Transformed loca with non-zero transformLength violates WOFF2 §5.1.
    let nonzero_loca_xform = build_woff2_with_extras(
        SFNT_FLAVOR_TRUETYPE,
        1024,
        &[0xCC; 16],
        &[
            (10, 0, None, 128, Some(64)),
            (11, 0, None, 32, Some(1024)),
        ],
        None,
        None,
    );
    assert_eq!(
        WoffContainer::parse(&nonzero_loca_xform),
        Err(WoffError::InvalidCompressedSize)
    );

    // 4. loca orig_length exceeding spec maximum (262,144 bytes) -> SfntBombDetected.
    let huge_loca = build_woff2_with_extras(
        SFNT_FLAVOR_TRUETYPE,
        MAX_WOFF2_LOCA_BYTES + 1024,
        &[0xDD; 16],
        &[
            (10, 0, None, 128, Some(64)),
            (11, 0, None, MAX_WOFF2_LOCA_BYTES + 4, Some(0)),
        ],
        None,
        None,
    );
    assert_eq!(
        WoffContainer::parse(&huge_loca),
        Err(WoffError::SfntBombDetected {
            total_sfnt_size: MAX_WOFF2_LOCA_BYTES + 4,
            max_allowed: MAX_WOFF2_LOCA_BYTES,
        })
    );

    // 5. Unpaired transformed glyf (without loca) -> InvalidTransformVersion.
    let orphan_glyf = build_woff2_with_extras(
        SFNT_FLAVOR_TRUETYPE,
        1024,
        &[0xEE; 16],
        &[(10, 0, None, 128, Some(64))],
        None,
        None,
    );
    assert_eq!(
        WoffContainer::parse(&orphan_glyf),
        Err(WoffError::InvalidTransformVersion {
            tag: *b"glyf",
            version: 0,
        })
    );

    // 6. Unpaired transformed loca (without glyf) -> InvalidTransformVersion.
    let orphan_loca = build_woff2_with_extras(
        SFNT_FLAVOR_TRUETYPE,
        1024,
        &[0xEE; 16],
        &[(11, 0, None, 32, Some(0))],
        None,
        None,
    );
    assert_eq!(
        WoffContainer::parse(&orphan_loca),
        Err(WoffError::InvalidTransformVersion {
            tag: *b"loca",
            version: 0,
        })
    );
}

#[test]
fn woff2_rejects_lying_total_sfnt_size_and_alignment_overflow_over_cap() {
    // Lying total_sfnt_size = 64 when actual SFNT header + padded table = 12 + 16 + 4096 = 4124.
    let lying = build_woff2_with_extras(
        SFNT_FLAVOR_CFF,
        64,
        &[0x11; 16],
        &[(13, 0, None, 4096, None)],
        None,
        None,
    );
    assert_eq!(
        WoffContainer::parse(&lying),
        Err(WoffError::InvalidLength {
            declared: 64,
            actual: 12 + 16 + 4096,
        })
    );

    // Single table with orig_length = MAX_SFNT_BYTES: adding 12 + 16 SFNT header exceeds MAX_SFNT_BYTES.
    let edge_bomb = build_woff2_with_extras(
        SFNT_FLAVOR_CFF,
        MAX_SFNT_BYTES,
        &[0x22; 16],
        &[(13, 0, None, MAX_SFNT_BYTES, None)],
        None,
        None,
    );
    assert_eq!(
        WoffContainer::parse(&edge_bomb),
        Err(WoffError::SfntBombDetected {
            total_sfnt_size: MAX_SFNT_BYTES + 28,
            max_allowed: MAX_SFNT_BYTES,
        })
    );
}

#[test]
fn woff2_valid_roundtrip_and_registry_rejects_bomb_payload() {
    let valid_woff2 = build_woff2_with_extras(
        SFNT_FLAVOR_TRUETYPE,
        4096,
        &[0x42u8; 64],
        &[
            (0, 0, None, 320, None),
            (1, 0, None, 54, None),
            (2, 0, None, 36, None),
            (3, 0, None, 200, None),
            (4, 0, None, 32, None),
            (5, 0, None, 180, None),
            (6, 0, None, 96, None),
            (7, 0, None, 32, None),
            (10, 0, None, 1200, Some(600)),
            (11, 0, None, 160, Some(0)),
            (63, 0, Some(*b"COLR"), 64, None),
        ],
        Some((64, b"<meta/>")),
        Some(b"priv"),
    );

    let parsed = WoffContainer::parse(&valid_woff2).expect("valid WOFF2");
    assert_eq!(parsed.format, WoffFormat::Woff2);
    assert!(parsed.has_required_sfnt_tables());
    assert_eq!(parsed.find_table(b"COLR").unwrap().orig_length, 64);

    // Overlapping metadata & private data in WOFF2 is rejected.
    let mut overlap = valid_woff2.clone();
    overlap[40..44].copy_from_slice(&parsed.meta_offset.to_be_bytes());
    assert_eq!(
        WoffContainer::parse(&overlap),
        Err(WoffError::InvalidPrivateDataBounds)
    );

    // WebFontRegistry commits valid WOFF2 and rejects a transformLength bomb cleanly.
    let mut reg = WebFontRegistry::new(RegistryConfig {
        max_total_bytes: usize::MAX,
        max_origin_bytes: usize::MAX,
        max_single_font_bytes: usize::MAX,
    });
    let rule = FontFaceRule::parse_css(
        "@font-face { font-family: 'SafeSans'; src: url('/s.woff2') format('woff2'); }",
    )
    .unwrap();
    let id = reg.register_rule("https://safe.example", rule);
    let container = reg
        .commit_woff_payload(id, valid_woff2, 100)
        .expect("valid WOFF2 commits cleanly");
    assert_eq!(container.num_tables, 11);

    let bomb = build_woff2_with_extras(
        SFNT_FLAVOR_TRUETYPE,
        1024,
        &[0x99; 16],
        &[
            (10, 0, None, 64, Some(MAX_SFNT_BYTES + 1)),
            (11, 0, None, 16, Some(0)),
        ],
        None,
        None,
    );
    assert_eq!(
        reg.commit_woff_payload(id, bomb, 200),
        Err(WebFontError::ContainerInvalid(WoffError::SfntBombDetected {
            total_sfnt_size: MAX_SFNT_BYTES + 1,
            max_allowed: MAX_SFNT_BYTES,
        }))
    );
}

#[test]
fn css_weight_token_flood_and_varint_edge_cases_do_not_panic() {
    let flood = "400 ".repeat(10_000);
    assert_eq!(FontWeightRange::parse(&flood), None);
    assert_eq!(
        FontWeightRange::parse("100 900"),
        Some(FontWeightRange { min: 100, max: 900 })
    );

    // Empty and truncated varints return InvalidVarInt, never panic.
    assert_eq!(decode_uint_base128(&[]), Err(WoffError::InvalidVarInt));
    assert_eq!(
        decode_uint_base128(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF]),
        Err(WoffError::InvalidVarInt)
    );
    assert_eq!(decode_255_uint16(&[]), Err(WoffError::InvalidVarInt));
    assert_eq!(decode_255_uint16(&[253]), Err(WoffError::InvalidVarInt));
    assert_eq!(decode_255_uint16(&[254]), Err(WoffError::InvalidVarInt));
    assert_eq!(decode_255_uint16(&[255]), Err(WoffError::InvalidVarInt));
}
