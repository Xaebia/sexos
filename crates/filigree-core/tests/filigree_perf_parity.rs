// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, malformed-font / UTF-8 / C1 control-char edge cases, and
//! `--release` `black_box` BEFORE -> AFTER benchmarks for `filigree-core`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::Instant;

use filigree_core::{
    build_comparison, calculate_waterfall, canonical_family_slice, codepoint_page, find_duplicates,
    inspect_repertoire, nonempty_pages, sha256_digest, sha256_hex, unify_families, validate_bundle,
    validate_font_bytes, ActiveManifest, CompareError, CompareSlot, ComparisonBoard,
    DuplicateGroup, DuplicateKind, FiligreeCli, FontCatalog, FontEntry, NormalizedMetrics,
    Repertoire, ScalarRange, SharedFontArena, TidyAction, TidyVerb, UnifiedFamily,
    ValidationError, WaterfallLayout, WaterfallRow, DEFAULT_WATERFALL_SIZES, MAX_COMPARE_SLOTS,
    PKU_DEFAULT_FONT_KEY,
};
use sex_archive::{no_progress, ArchiveBuilder, OutputFormat};
use sex_font::fallback::{NOTO_ARABIC, NOTO_CJK, NOTO_DEVANAGARI, NOTO_HEBREW, NOTO_MONO, NOTO_THAI};
use sex_font::{
    inspect_font, FontMetadata, Panose, UnicodeCoverage, GEIST_MONO, GEIST_MONO_BOLD,
    GEIST_MONO_BOLD_ITALIC, GEIST_MONO_ITALIC, GEIST_SANS, GEIST_SANS_BOLD,
    GEIST_SANS_BOLD_ITALIC, GEIST_SANS_ITALIC, JETBRAINS_MONO, JETBRAINS_MONO_BOLD,
    JETBRAINS_MONO_BOLD_ITALIC, JETBRAINS_MONO_ITALIC,
};
use ttf_parser::Face;

const ALL_BUNDLED_FONTS: &[(&str, &[u8])] = &[
    ("Geist-Regular.ttf", GEIST_SANS),
    ("Geist-Bold.ttf", GEIST_SANS_BOLD),
    ("Geist-Italic.ttf", GEIST_SANS_ITALIC),
    ("Geist-BoldItalic.ttf", GEIST_SANS_BOLD_ITALIC),
    ("GeistMono-Regular.ttf", GEIST_MONO),
    ("GeistMono-Bold.ttf", GEIST_MONO_BOLD),
    ("GeistMono-Italic.ttf", GEIST_MONO_ITALIC),
    ("GeistMono-BoldItalic.ttf", GEIST_MONO_BOLD_ITALIC),
    ("JetBrainsMono-Regular.ttf", JETBRAINS_MONO),
    ("JetBrainsMono-Bold.ttf", JETBRAINS_MONO_BOLD),
    ("JetBrainsMono-Italic.ttf", JETBRAINS_MONO_ITALIC),
    ("JetBrainsMono-BoldItalic.ttf", JETBRAINS_MONO_BOLD_ITALIC),
    ("NotoSansMono-Regular.ttf", NOTO_MONO),
    ("NotoSansArabic-Regular.ttf", NOTO_ARABIC),
    ("NotoSansHebrew-Regular.ttf", NOTO_HEBREW),
    ("NotoSansThai-Regular.ttf", NOTO_THAI),
    ("NotoSansDevanagari-Regular.ttf", NOTO_DEVANAGARI),
    ("NotoSansCJK.otf", NOTO_CJK),
];

// ============================================================================
// Verbatim BEFORE baselines (embedded for bit-exact parity + BEFORE->AFTER bench)
// ============================================================================

const BASELINE_LEGACY_STYLE_SUFFIXES: &[&str] = &[
    "italic",
    "oblique",
    "extra light",
    "extralight",
    "ultra light",
    "ultralight",
    "semi bold",
    "semibold",
    "demi bold",
    "demibold",
    "extra bold",
    "extrabold",
    "ultra bold",
    "ultrabold",
    "thin",
    "hairline",
    "light",
    "book",
    "regular",
    "normal",
    "medium",
    "bold",
    "heavy",
    "black",
];

fn baseline_canonical_family_slice(raw_family: &str) -> &str {
    let mut cur = raw_family.trim();
    loop {
        let mut stripped = None;
        for suffix in BASELINE_LEGACY_STYLE_SUFFIXES {
            if cur.len() > suffix.len() {
                let split_at = cur.len() - suffix.len();
                if cur.as_bytes()[split_at..].eq_ignore_ascii_case(suffix.as_bytes()) {
                    let prefix = &cur[..split_at];
                    if prefix.ends_with([' ', '-', '_']) {
                        let candidate = prefix.trim_end_matches([' ', '-', '_']).trim();
                        if !candidate.is_empty() {
                            stripped = Some(candidate);
                            break;
                        }
                    }
                }
            }
        }
        match stripped {
            Some(next) => cur = next,
            None => break,
        }
    }
    cur
}

fn baseline_unify_families(entries: &[FontEntry]) -> Vec<UnifiedFamily> {
    let mut groups: BTreeMap<String, (String, Vec<FontEntry>)> = BTreeMap::new();
    for entry in entries {
        let canon = String::from(baseline_canonical_family_slice(&entry.metadata.family));
        let key = canon.to_ascii_lowercase();
        let slot = groups.entry(key).or_insert_with(|| (canon, Vec::new()));
        slot.1.push(entry.clone());
    }

    let mut families: Vec<UnifiedFamily> = groups
        .into_values()
        .map(|(name, mut faces)| {
            faces.sort_by(|a, b| {
                (
                    a.metadata.weight,
                    a.metadata.is_italic || a.metadata.is_oblique,
                    a.metadata.width_class,
                    a.metadata.subfamily.as_str(),
                    a.path.as_str(),
                )
                    .cmp(&(
                        b.metadata.weight,
                        b.metadata.is_italic || b.metadata.is_oblique,
                        b.metadata.width_class,
                        b.metadata.subfamily.as_str(),
                        b.path.as_str(),
                    ))
            });
            UnifiedFamily { name, faces }
        })
        .collect();

    families.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.name.cmp(&b.name))
    });
    families
}

fn baseline_keeper_preference(a: &FontEntry, b: &FontEntry) -> Ordering {
    (
        !a.path.starts_with("/system/"),
        !a.active,
        a.path.len(),
        a.path.as_str(),
    )
        .cmp(&(
            !b.path.starts_with("/system/"),
            !b.active,
            b.path.len(),
            b.path.as_str(),
        ))
}

fn baseline_version_preference(a: &FontEntry, b: &FontEntry) -> Ordering {
    let va = a.parsed_version().unwrap_or_default();
    let vb = b.parsed_version().unwrap_or_default();
    vb.cmp(&va).then_with(|| baseline_keeper_preference(a, b))
}

fn baseline_find_duplicates(entries: &[FontEntry]) -> Vec<DuplicateGroup> {
    let mut groups = Vec::new();
    let mut by_sha: BTreeMap<(&str, u32), Vec<&FontEntry>> = BTreeMap::new();
    for e in entries {
        by_sha
            .entry((e.sha256_hex.as_str(), e.face_index))
            .or_default()
            .push(e);
    }

    let mut canonical_sha_keepers: Vec<&FontEntry> = Vec::new();
    for ((sha_hex, face_index), mut cluster) in by_sha {
        cluster.sort_by(|a, b| baseline_keeper_preference(a, b));
        canonical_sha_keepers.push(cluster[0]);

        if cluster.len() > 1 {
            let keeper = cluster[0];
            let mut shadowed_paths = Vec::with_capacity(cluster.len() - 1);
            let mut tidy_plan = Vec::with_capacity(cluster.len());
            tidy_plan.push(TidyAction {
                action: TidyVerb::Keep,
                path: keeper.path.clone(),
                face_index,
                reason: format!("primary copy for sha256:{sha_hex}"),
            });
            for dup in &cluster[1..] {
                shadowed_paths.push(dup.path.clone());
                tidy_plan.push(TidyAction {
                    action: TidyVerb::RemoveDuplicate,
                    path: dup.path.clone(),
                    face_index,
                    reason: format!("byte-identical duplicate of {}", keeper.path),
                });
            }
            groups.push(DuplicateGroup {
                kind: DuplicateKind::ExactSha256,
                family: String::from(baseline_canonical_family_slice(&keeper.metadata.family)),
                subfamily: keeper.metadata.subfamily.clone(),
                sha256_hex: Some(String::from(sha_hex)),
                keeper_path: keeper.path.clone(),
                shadowed_paths,
                tidy_plan,
            });
        }
    }

    let mut by_style: BTreeMap<(String, u16, bool, u8), Vec<&FontEntry>> = BTreeMap::new();
    for e in canonical_sha_keepers {
        let key = (
            baseline_canonical_family_slice(&e.metadata.family).to_ascii_lowercase(),
            e.metadata.weight,
            e.metadata.is_italic || e.metadata.is_oblique,
            e.metadata.width_class,
        );
        by_style.entry(key).or_default().push(e);
    }

    for (_key, mut cluster) in by_style {
        if cluster.len() <= 1 {
            continue;
        }
        cluster.sort_by(|a, b| baseline_version_preference(a, b));
        let keeper = cluster[0];
        let keeper_ver = keeper.metadata.version.as_deref().unwrap_or("unknown");

        let mut shadowed_paths = Vec::with_capacity(cluster.len() - 1);
        let mut tidy_plan = Vec::with_capacity(cluster.len());
        tidy_plan.push(TidyAction {
            action: TidyVerb::Keep,
            path: keeper.path.clone(),
            face_index: keeper.face_index,
            reason: format!("highest version ({keeper_ver})"),
        });
        for shadowed in &cluster[1..] {
            let old_ver = shadowed.metadata.version.as_deref().unwrap_or("unknown");
            shadowed_paths.push(shadowed.path.clone());
            tidy_plan.push(TidyAction {
                action: TidyVerb::Deactivate,
                path: shadowed.path.clone(),
                face_index: shadowed.face_index,
                reason: format!("version {old_ver} shadowed by {keeper_ver} at {}", keeper.path),
            });
        }

        groups.push(DuplicateGroup {
            kind: DuplicateKind::VersionShadowed,
            family: String::from(baseline_canonical_family_slice(&keeper.metadata.family)),
            subfamily: keeper.metadata.subfamily.clone(),
            sha256_hex: None,
            keeper_path: keeper.path.clone(),
            shadowed_paths,
            tidy_plan,
        });
    }

    groups
}

fn baseline_manifest_apply(manifest: &ActiveManifest, entries: &mut [FontEntry]) {
    if manifest.deactivated_families.len() <= 4 {
        for entry in entries {
            let canon = baseline_canonical_family_slice(&entry.metadata.family);
            let family_off = manifest.deactivated_families.iter().any(|f| {
                f.eq_ignore_ascii_case(canon) || f.eq_ignore_ascii_case(&entry.metadata.family)
            });
            entry.active = !family_off
                && !(manifest.deactivated_faces.contains(&entry.id)
                    || manifest.deactivated_faces.contains(&entry.sha256_hex)
                    || manifest.deactivated_faces.contains(&entry.path));
        }
        return;
    }
    let lowered_families: BTreeSet<String> = manifest
        .deactivated_families
        .iter()
        .map(|f| f.to_ascii_lowercase())
        .collect();
    for entry in entries {
        let canon_lower = baseline_canonical_family_slice(&entry.metadata.family).to_ascii_lowercase();
        let raw_lower = entry.metadata.family.to_ascii_lowercase();
        let family_off =
            lowered_families.contains(&canon_lower) || lowered_families.contains(&raw_lower);
        if family_off {
            entry.active = false;
            continue;
        }
        entry.active = !(manifest.deactivated_faces.contains(&entry.id)
            || manifest.deactivated_faces.contains(&entry.sha256_hex)
            || manifest.deactivated_faces.contains(&entry.path));
    }
}

fn baseline_manifest_to_toml(manifest: &ActiveManifest) -> String {
    fn emit(out: &mut String, key: &str, items: &BTreeSet<String>) {
        out.push_str(key);
        if items.is_empty() {
            out.push_str(" = []\n");
            return;
        }
        out.push_str(" = [\n");
        for item in items {
            out.push_str("  \"");
            for ch in item.chars() {
                match ch {
                    '\\' => out.push_str("\\\\"),
                    '"' => out.push_str("\\\""),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 || c == '\x7f' => {
                        out.push_str(&format!("\\u{:04x}", c as u32));
                    }
                    c => out.push(c),
                }
            }
            out.push_str("\",\n");
        }
        out.push_str("]\n");
    }
    let mut out = String::from("# Filigree non-destructive font activation manifest\n");
    out.push_str(&format!("version = {}\n\n", manifest.version));
    emit(&mut out, "deactivated_families", &manifest.deactivated_families);
    out.push('\n');
    emit(&mut out, "deactivated_faces", &manifest.deactivated_faces);
    out
}

fn baseline_inspect_repertoire(bytes: &[u8], face_index: u32) -> Option<Repertoire> {
    let face = Face::parse(bytes, face_index).ok()?;
    let meta = inspect_font(bytes, face_index)?;
    let cmap = face.tables().cmap?;

    const COMPACT_THRESHOLD: usize = 1_200_000;
    let mut scalars: Vec<u32> = Vec::new();
    for subtable in cmap.subtables {
        if !subtable.is_unicode() {
            continue;
        }
        subtable.codepoints(|cp| {
            if let Some(ch) = char::from_u32(cp) {
                if face.glyph_index(ch).is_some_and(|g| g.0 != 0) {
                    scalars.push(cp);
                    if scalars.len() >= COMPACT_THRESHOLD {
                        scalars.sort_unstable();
                        scalars.dedup();
                    }
                }
            }
        });
    }
    scalars.sort_unstable();
    scalars.dedup();

    let mut ranges: Vec<ScalarRange> = Vec::new();
    for &cp in &scalars {
        if let Some(last) = ranges.last_mut() {
            if last.end.checked_add(1) == Some(cp) {
                last.end = cp;
                continue;
            }
        }
        ranges.push(ScalarRange { start: cp, end: cp });
    }
    Some(Repertoire {
        total_codepoints: scalars.len(),
        ranges,
        coverage: meta.coverage,
    })
}

fn baseline_scale_round(units: i64, size_px: u32, upem: i64) -> i32 {
    if upem <= 0 {
        return 0;
    }
    let num = (units as i128) * (size_px as i128);
    let upem = upem as i128;
    let half = upem / 2;
    let scaled = if num >= 0 {
        (num + half) / upem
    } else {
        (num - half) / upem
    };
    scaled.clamp(i32::MIN as i128, i32::MAX as i128) as i32
}

fn baseline_measure_text_advance_units(face: &Face<'_>, text: &str) -> i64 {
    let mut total = 0i64;
    for ch in text.chars() {
        if let Some(gid) = face.glyph_index(ch) {
            total = total.saturating_add(face.glyph_hor_advance(gid).unwrap_or(0) as i64);
        }
    }
    total
}

fn baseline_calculate_waterfall(
    bytes: &[u8],
    face_index: u32,
    sample: &str,
    sizes_px: &[u32],
    row_gap_px: i32,
) -> Option<WaterfallLayout> {
    let face = Face::parse(bytes, face_index).ok()?;
    let meta = inspect_font(bytes, face_index)?;
    let upem = face.units_per_em() as i64;
    if upem <= 0 {
        return None;
    }
    let sample_advance_units = baseline_measure_text_advance_units(&face, sample);
    let mut rows = Vec::with_capacity(sizes_px.len());
    let mut y = 0i32;
    let mut max_width = 0i32;
    for &raw_size in sizes_px {
        let size_px = raw_size.max(1);
        let size_px_i32 = i32::try_from(size_px).unwrap_or(i32::MAX);
        let asc_px = baseline_scale_round(meta.ascender as i64, size_px, upem).max(1);
        let desc_px = baseline_scale_round(meta.descender as i64, size_px, upem).min(0);
        let gap_px = baseline_scale_round(meta.line_gap.max(0) as i64, size_px, upem);
        let line_height_px = asc_px
            .saturating_sub(desc_px)
            .saturating_add(gap_px)
            .max(size_px_i32);
        let baseline_y_px = y.saturating_add(asc_px);
        let estimated_advance_px = baseline_scale_round(sample_advance_units, size_px, upem);
        max_width = max_width.max(estimated_advance_px);
        rows.push(WaterfallRow {
            size_px,
            y_offset_px: y,
            baseline_y_px,
            line_height_px,
            ascender_px: asc_px,
            descender_px: desc_px,
            estimated_advance_px,
            text: String::from(sample),
        });
        y = y.saturating_add(line_height_px).saturating_add(row_gap_px.max(0));
    }
    let total_height_px = if rows.is_empty() {
        0
    } else {
        y.saturating_sub(row_gap_px.max(0))
    };
    Some(WaterfallLayout {
        family: meta.family,
        subfamily: meta.subfamily,
        total_height_px,
        max_width_px: max_width,
        rows,
    })
}

fn baseline_build_comparison(
    faces: &[(&[u8], u32)],
    sample_word: &str,
    size_px: u32,
) -> Result<ComparisonBoard, CompareError> {
    if faces.is_empty() {
        return Err(CompareError::Empty);
    }
    if faces.len() > MAX_COMPARE_SLOTS {
        return Err(CompareError::TooManySlots(faces.len()));
    }
    let size_px = size_px.max(1);
    let mut raw_slots = Vec::with_capacity(faces.len());
    let mut max_asc_px = 0i32;
    let mut max_desc_depth_px = 0i32;

    for (slot_index, &(bytes, face_index)) in faces.iter().enumerate() {
        let face = Face::parse(bytes, face_index)
            .map_err(|_| CompareError::InvalidFont { slot: slot_index })?;
        let meta = inspect_font(bytes, face_index)
            .ok_or(CompareError::InvalidFont { slot: slot_index })?;
        let upem = meta.units_per_em as i64;

        let cap_height = meta
            .cap_height
            .filter(|&h| h > 0)
            .or_else(|| {
                face.glyph_index('H')
                    .and_then(|g| face.glyph_bounding_box(g))
                    .map(|b| b.y_max)
            })
            .unwrap_or(((upem * 7) / 10) as i16);

        let x_height = meta
            .x_height
            .filter(|&h| h > 0)
            .or_else(|| {
                face.glyph_index('x')
                    .and_then(|g| face.glyph_bounding_box(g))
                    .map(|b| b.y_max)
            })
            .unwrap_or(((upem * 5) / 10) as i16);

        let ascender_px = baseline_scale_round(meta.ascender as i64, size_px, upem);
        let descender_px = baseline_scale_round(meta.descender as i64, size_px, upem).min(0);
        let cap_height_px = baseline_scale_round(cap_height as i64, size_px, upem);
        let x_height_px = baseline_scale_round(x_height as i64, size_px, upem);
        let sample_advance_units = baseline_measure_text_advance_units(&face, sample_word);
        let sample_width_px = baseline_scale_round(sample_advance_units, size_px, upem);
        let missing_chars = sample_word
            .chars()
            .filter(|&c| face.glyph_index(c).is_none_or(|g| g.0 == 0))
            .count();

        max_asc_px = max_asc_px.max(ascender_px);
        max_desc_depth_px = max_desc_depth_px.max(descender_px.saturating_neg());
        raw_slots.push((
            meta.family,
            meta.subfamily,
            meta.weight,
            meta.is_italic || meta.is_oblique,
            NormalizedMetrics {
                units_per_em: meta.units_per_em,
                ascender: meta.ascender,
                descender: meta.descender,
                cap_height,
                x_height,
                ascender_px,
                descender_px,
                cap_height_px,
                x_height_px,
                sample_width_px,
                missing_chars,
            },
        ));
    }

    let shared_baseline_y_px = max_asc_px.max(0);
    let total_height_px = shared_baseline_y_px.saturating_add(max_desc_depth_px.max(0));
    let slots = raw_slots
        .into_iter()
        .enumerate()
        .map(
            |(slot_index, (family, subfamily, weight, is_italic, metrics))| CompareSlot {
                slot_index,
                family,
                subfamily,
                weight,
                is_italic,
                baseline_y_px: shared_baseline_y_px,
                x_height_y_px: shared_baseline_y_px.saturating_sub(metrics.x_height_px),
                cap_height_y_px: shared_baseline_y_px.saturating_sub(metrics.cap_height_px),
                ascender_y_px: shared_baseline_y_px.saturating_sub(metrics.ascender_px),
                descender_y_px: shared_baseline_y_px.saturating_sub(metrics.descender_px),
                metrics,
            },
        )
        .collect();

    Ok(ComparisonBoard {
        sample_word: String::from(sample_word),
        size_px,
        shared_baseline_y_px,
        total_height_px,
        slots,
    })
}

fn baseline_crc32_bit_by_bit(bytes: &[u8]) -> u32 {
    let mut state = 0xFFFF_FFFFu32;
    for &b in bytes {
        state ^= b as u32;
        for _ in 0..8 {
            let mask = (state & 1).wrapping_neg();
            state = (state >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !state
}

// ============================================================================
// Synthetic catalog helpers
// ============================================================================

fn synthetic_entry(
    path: &str,
    family: &str,
    subfamily: &str,
    weight: u16,
    italic: bool,
    version: Option<&str>,
    sha_seed: u64,
) -> FontEntry {
    let mut sha = [0u8; 32];
    sha[..8].copy_from_slice(&sha_seed.to_be_bytes());
    let meta = FontMetadata {
        face_index: 0,
        family: String::from(family),
        subfamily: String::from(subfamily),
        legacy_family: String::from(family),
        legacy_subfamily: String::from(subfamily),
        postscript_name: None,
        designer: None,
        manufacturer: None,
        license: None,
        version: version.map(String::from),
        weight,
        width_class: 5,
        is_italic: italic,
        is_oblique: false,
        is_bold: weight >= 700,
        is_monospace: family.contains("Mono"),
        is_variable: false,
        panose: Panose::new([2, 11, 5, 3, 0, 0, 0, 0, 0, 0]),
        glyph_count: 256,
        units_per_em: 1000,
        ascender: 800,
        descender: -200,
        line_gap: 0,
        x_height: Some(500),
        cap_height: Some(700),
        coverage: UnicodeCoverage::from_bits(UnicodeCoverage::BASIC_LATIN),
    };
    FontEntry::from_metadata(path, 0, sha, meta)
}

fn build_large_catalog(count: usize) -> Vec<FontEntry> {
    let suffixes = [
        "",
        " Light",
        " SemiBold",
        " Bold",
        " Extra Bold Italic",
        "-Medium",
        "_Thin",
        " Oblique",
    ];
    let weights = [400u16, 300, 600, 700, 800, 500, 100, 400];
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let fam_idx = i / 8;
        let style_idx = i % 8;
        let is_exact_dup = i % 37 == 0 && i > 0;
        let is_ver_dup = i % 29 == 0 && i > 0;
        let base_fam = if fam_idx % 5 == 0 {
            format!("MonoFam{fam_idx:03}")
        } else if fam_idx % 11 == 0 {
            format!("日本語Font{fam_idx:03}")
        } else {
            format!("Family{fam_idx:03}")
        };
        let raw_fam = format!("{base_fam}{}", suffixes[style_idx]);
        let path = if i % 3 == 0 {
            format!("/system/fonts/{base_fam}-{style_idx}-{i}.ttf")
        } else {
            format!("/home/user/fonts/{base_fam}-{style_idx}-{i}.ttf")
        };
        let sha_seed = if is_exact_dup {
            (i - 1) as u64
        } else {
            (i + 1) as u64
        };
        let (fam_for_entry, weight, italic, ver) = if is_ver_dup {
            (
                format!("Family{:03}", (fam_idx / 2).max(1)),
                400,
                false,
                Some(format!("Version {}.{}", 1 + (i % 4), i % 17)),
            )
        } else {
            (
                raw_fam,
                weights[style_idx],
                style_idx == 4 || style_idx == 7,
                Some(format!("Version 1.{}", i % 20)),
            )
        };
        entries.push(synthetic_entry(
            &path,
            &fam_for_entry,
            if italic { "Italic" } else { "Regular" },
            weight,
            italic,
            ver.as_deref(),
            sha_seed,
        ));
    }
    entries
}

fn make_zip(items: &[(&str, &[u8])]) -> Vec<u8> {
    let mut builder = ArchiveBuilder::new(OutputFormat::Zip);
    for &(name, data) in items {
        builder
            .add_file(name, data.len() as u64, 0, data)
            .expect("add_file");
    }
    let mut out = Vec::new();
    builder.write(&mut out, &mut no_progress).expect("write zip");
    out
}

// ============================================================================
// 1. BIT-EXACT PARITY TESTS
// ============================================================================

#[test]
fn parity_canonical_family_slice_all_suffixes_and_unicode() {
    let cases = [
        "",
        "   ",
        "Geist",
        "Geist Mono",
        "JetBrains Mono",
        "Inter",
        "Roboto",
        "Foo Italic",
        "Foo Oblique",
        "Foo Extra Light",
        "Foo ExtraLight",
        "Foo Ultra Light",
        "Foo UltraLight",
        "Foo Semi Bold",
        "Foo SemiBold",
        "Foo Demi Bold",
        "Foo DemiBold",
        "Foo Extra Bold",
        "Foo ExtraBold",
        "Foo Ultra Bold",
        "Foo UltraBold",
        "Foo Thin",
        "Foo Hairline",
        "Foo Light",
        "Foo Book",
        "Foo Regular",
        "Foo Normal",
        "Foo Medium",
        "Foo Bold",
        "Foo Heavy",
        "Foo Black",
        "Foo Extra Bold Italic",
        "Foo_SemiBold-Oblique",
        "Foo---Heavy___Italic",
        "  Foo Light  ",
        "Light",
        "Extra Bold",
        "Bold Italic",
        "Italic",
        "NOTO SANS BOLD ITALIC",
        "Noto Sans 日本語 Extra Bold Italic",
        "\u{00A0}Café SemiBold\u{00A0}",
        "Ctrl\u{0085}Name Bold",
        "Ctrl\u{009B}Name Light",
        "EndInT",
        "EndInD",
        "EndInBold",
        "EndInLight",
        "A Light",
        "-Bold",
        "___Italic",
    ];
    for case in cases {
        assert_eq!(
            canonical_family_slice(case),
            baseline_canonical_family_slice(case),
            "canonical_family_slice mismatch for {case:?}"
        );
    }
}

#[test]
fn parity_inspect_metadata_repertoire_waterfall_and_compare_across_all_bundled_fonts() {
    for &(name, bytes) in ALL_BUNDLED_FONTS {
        // Metadata inspection parity (fast single-pass vs sex_font::inspect_font).
        let expected_meta = inspect_font(bytes, 0).expect("sex_font::inspect_font");
        let entry = FontEntry::from_bytes(name, 0, bytes).expect("FontEntry::from_bytes");
        assert_eq!(
            entry.metadata, expected_meta,
            "FontEntry::from_bytes metadata mismatch for {name}"
        );
        let preview = validate_font_bytes(bytes, name).expect("validate_font_bytes");
        assert_eq!(preview.faces.len(), 1);
        assert_eq!(
            preview.faces[0].metadata, expected_meta,
            "validate_font_bytes metadata mismatch for {name}"
        );
        assert_eq!(preview.sha256, sha256_digest(bytes));
        assert_eq!(preview.sha256_hex, sha256_hex(bytes));

        // Repertoire + codepoint_page + nonempty_pages parity.
        let expected_rep = baseline_inspect_repertoire(bytes, 0).expect("baseline repertoire");
        let actual_rep = inspect_repertoire(bytes, 0).expect("fast repertoire");
        assert_eq!(
            actual_rep, expected_rep,
            "inspect_repertoire mismatch for {name}"
        );
        let pages = nonempty_pages(&actual_rep, 256);
        assert!(!pages.is_empty());
        for &p in pages.iter().take(6) {
            let cp_fast = codepoint_page(&actual_rep, 256, p);
            let cp_ref = codepoint_page(&expected_rep, 256, p);
            assert_eq!(cp_fast, cp_ref, "codepoint_page mismatch for {name} page {p}");
        }

        // Waterfall parity.
        let wf_expected = baseline_calculate_waterfall(
            bytes,
            0,
            "Hamburgefonstiv 0123456789 Ω日本語",
            DEFAULT_WATERFALL_SIZES,
            4,
        )
        .expect("baseline waterfall");
        let wf_actual = calculate_waterfall(
            bytes,
            0,
            "Hamburgefonstiv 0123456789 Ω日本語",
            DEFAULT_WATERFALL_SIZES,
            4,
        )
        .expect("fast waterfall");
        assert_eq!(wf_actual, wf_expected, "waterfall mismatch for {name}");
    }

    // 6-family side-by-side comparison board parity (including Noto CJK & Arabic).
    let six_faces = [
        (GEIST_SANS, 0),
        (GEIST_MONO, 0),
        (JETBRAINS_MONO, 0),
        (NOTO_ARABIC, 0),
        (NOTO_HEBREW, 0),
        (NOTO_CJK, 0),
    ];
    let cmp_expected =
        baseline_build_comparison(&six_faces, "Hamburgefonstiv 日本語 مرحبا", 48).unwrap();
    let cmp_actual = build_comparison(&six_faces, "Hamburgefonstiv 日本語 مرحبا", 48).unwrap();
    assert_eq!(cmp_actual, cmp_expected, "6-family comparison board mismatch");
}

#[test]
fn parity_unify_duplicates_manifest_and_cli_on_large_catalog() {
    let entries = build_large_catalog(400);

    // unify_families bit-exact parity.
    assert_eq!(unify_families(&entries), baseline_unify_families(&entries));

    // find_duplicates bit-exact parity.
    assert_eq!(find_duplicates(&entries), baseline_find_duplicates(&entries));

    // ActiveManifest::apply parity for empty, small (<=4), and large (>4) sets.
    for count in [0usize, 3, 25] {
        let mut manifest = ActiveManifest::new();
        for i in 0..count {
            manifest.deactivate_family(&format!("Family{:03}", i * 2));
            manifest.deactivate_face(&entries[i * 3].path);
        }
        // Include C0, DEL, C1 control chars, quotes, backslashes, and multi-byte UTF-8.
        if count > 0 {
            manifest.deactivate_face("weird\x00\x07\x1b\x7f\u{0085}\u{009b}\"\\日本語");
        }

        let mut e_fast = entries.clone();
        let mut e_base = entries.clone();
        manifest.apply(&mut e_fast);
        baseline_manifest_apply(&manifest, &mut e_base);
        assert_eq!(e_fast, e_base, "ActiveManifest::apply mismatch for count={count}");

        let toml_fast = manifest.to_toml();
        let toml_base = baseline_manifest_to_toml(&manifest);
        assert_eq!(toml_fast, toml_base, "ActiveManifest::to_toml mismatch");

        let parsed = ActiveManifest::parse_toml(&toml_fast).expect("parse_toml");
        assert_eq!(parsed, manifest, "ActiveManifest::parse_toml roundtrip mismatch");
    }

    // SharedFontArena parity with ActiveManifest & CRC-32 integrity.
    let mut manifest = ActiveManifest::new();
    for i in 0..40 {
        manifest.deactivate_family(&format!("Family{:03}", i));
        manifest.deactivate_face(&entries[i * 5].id);
    }
    let arena = SharedFontArena::new_boxed(PKU_DEFAULT_FONT_KEY).unwrap();
    let receipt = arena.publish_manifest(&manifest).unwrap();
    let view = arena.ro_view().unwrap();
    assert_eq!(view.verify_integrity().unwrap(), receipt.crc32);
    for e in entries.iter().take(120) {
        assert_eq!(
            view.is_entry_active(e).unwrap(),
            manifest.is_entry_active(e),
            "SharedFontArena mismatch for {}",
            e.path
        );
    }
    let mut arena_entries = entries[..120].to_vec();
    let mut man_entries = entries[..120].to_vec();
    view.apply_to_entries(&mut arena_entries).unwrap();
    manifest.apply(&mut man_entries);
    assert_eq!(arena_entries, man_entries);

    // CLI formatting parity smoke test with special characters.
    let mut cat = FontCatalog::new();
    cat.add_from_bytes("/system/fonts/Geist-Regular.ttf", 0, GEIST_SANS);
    cat.add_from_bytes("/system/fonts/GeistMono-Regular.ttf", 0, GEIST_MONO);
    let mut cli = FiligreeCli::new(&mut cat)
        .with_blob("/system/fonts/Geist-Regular.ttf", GEIST_SANS)
        .with_blob("/system/fonts/GeistMono-Regular.ttf", GEIST_MONO);
    let out = cli.run(&["list", "--json"], None);
    assert_eq!(out.exit_code, 0);
    assert!(out.stdout.starts_with("{\"families\":["));
    assert!(out.stdout.contains("\"Geist\""));
    assert!(out.stdout.contains("\"Geist Mono\""));
}

// ============================================================================
// 2. MALFORMED-FONT, UTF-8, AND C1 CONTROL-CHAR EDGE CASES
// ============================================================================

#[test]
fn edge_cases_c1_control_chars_utf8_and_unsorted_sfnt() {
    // 1. Archive entry containing C1 control character (U+0085 NEL / U+009B CSI) MUST be rejected.
    for c1_name in [
        "fonts/evil\u{0080}.ttf",
        "fonts/evil\u{0085}.ttf",
        "fonts/evil\u{009B}.ttf",
        "fonts/evil\u{009F}.ttf",
        "fonts/evil\x7f.ttf",
    ] {
        let zip = make_zip(&[(c1_name, GEIST_SANS)]);
        let err = validate_bundle(&zip, "c1.zip").unwrap_err();
        assert!(
            matches!(err, ValidationError::UnsafeArchivePath(_)),
            "expected UnsafeArchivePath for C1/DEL name {c1_name:?}, got {err:?}"
        );
    }

    // 2. Valid multi-byte UTF-8 archive path MUST succeed.
    let utf8_zip = make_zip(&[("日本語/Café-Geist.ttf", GEIST_SANS)]);
    let assets = validate_bundle(&utf8_zip, "utf8.zip").expect("valid UTF-8 path");
    assert_eq!(assets.len(), 1);
    assert_eq!(assets[0].preview.source_name, "日本語/Café-Geist.ttf");

    // 3. Unsorted SFNT table directory (valid font with swapped first two records) must still
    //    validate cleanly, AND unsorted directory with duplicate tag must still reject!
    let mut swapped = GEIST_SANS.to_vec();
    let rec0 = swapped[12..28].to_vec();
    let rec1 = swapped[28..44].to_vec();
    swapped[12..28].copy_from_slice(&rec1);
    swapped[28..44].copy_from_slice(&rec0);
    let preview = validate_font_bytes(&swapped, "unsorted.ttf").expect("unsorted valid SFNT");
    assert_eq!(preview.faces.len(), 1);

    // Duplicate tag in unsorted directory (record 2 duplicates record 0 which is now at index 1).
    let mut unsorted_dup = swapped.clone();
    let tag_at_1 = [
        unsorted_dup[28],
        unsorted_dup[29],
        unsorted_dup[30],
        unsorted_dup[31],
    ];
    unsorted_dup[44..48].copy_from_slice(&tag_at_1);
    assert!(matches!(
        validate_font_bytes(&unsorted_dup, "unsorted-dup.ttf"),
        Err(ValidationError::CorruptFont { face_index: 0, .. })
    ));

    // 4. TOML parser handles UTF-8 comments, `#` inside quoted strings, and malformed escapes cleanly.
    let tricky_toml = r#"
# Header comment 日本語
version = 2 # inline comment
deactivated_families = [
  "Font #1 \"Quoted\" \\ Slash 日本語",
  "C1\u0085\u009bFamily",
] # trailing comment
deactivated_faces = ["a#0", "b]c"]
"#;
    let parsed = ActiveManifest::parse_toml(tricky_toml).expect("parse tricky TOML");
    assert_eq!(parsed.version, 2);
    assert!(parsed
        .deactivated_families
        .contains("Font #1 \"Quoted\" \\ Slash 日本語"));
    assert!(parsed.deactivated_families.contains("C1\u{0085}\u{009b}Family"));
    assert!(parsed.deactivated_faces.contains("b]c"));

    // Surrogate escape \uD800 must fail closed.
    assert!(ActiveManifest::parse_toml("deactivated_families = [\"\\ud800\"]\n").is_err());
    // Truncated \u12 must fail closed.
    assert!(ActiveManifest::parse_toml("deactivated_families = [\"\\u12\"]\n").is_err());
    // Unterminated array must fail closed.
    assert!(ActiveManifest::parse_toml("deactivated_families = [\n\"Foo\"\n").is_err());
}

// ============================================================================
// 3. BEFORE -> AFTER PERFORMANCE BENCHMARKS (run with `--release -- --nocapture`)
// ============================================================================

fn bench<F: FnMut()>(iters: u32, mut f: F) -> f64 {
    // Warmup
    f();
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)
}

#[test]
fn perf_benchmarks_before_vs_after() {
    let is_release = !cfg!(debug_assertions);
    let scale = if is_release { 1u32 } else { 0u32 };

    // 1. inspect_repertoire on Noto CJK
    let rep_iters = if scale == 1 { 40 } else { 2 };
    let rep_before_us = bench(rep_iters, || {
        let r = baseline_inspect_repertoire(black_box(NOTO_CJK), 0).unwrap();
        black_box(r.total_codepoints);
    });
    let rep_after_us = bench(rep_iters, || {
        let r = inspect_repertoire(black_box(NOTO_CJK), 0).unwrap();
        black_box(r.total_codepoints);
    });

    // 2. calculate_waterfall on Noto CJK
    let wf_iters = if scale == 1 { 100 } else { 2 };
    let wf_before_us = bench(wf_iters, || {
        let w = baseline_calculate_waterfall(
            black_box(NOTO_CJK),
            0,
            black_box("Hamburgefonstiv 0123456789"),
            DEFAULT_WATERFALL_SIZES,
            4,
        )
        .unwrap();
        black_box(w.total_height_px);
    });
    let wf_after_us = bench(wf_iters, || {
        let w = calculate_waterfall(
            black_box(NOTO_CJK),
            0,
            black_box("Hamburgefonstiv 0123456789"),
            DEFAULT_WATERFALL_SIZES,
            4,
        )
        .unwrap();
        black_box(w.total_height_px);
    });

    // 3. build_comparison (6-family board incl. Noto CJK)
    let six = [
        (GEIST_SANS, 0),
        (GEIST_MONO, 0),
        (JETBRAINS_MONO, 0),
        (NOTO_ARABIC, 0),
        (NOTO_HEBREW, 0),
        (NOTO_CJK, 0),
    ];
    let cmp_iters = if scale == 1 { 40 } else { 2 };
    let cmp_before_us = bench(cmp_iters, || {
        let b = baseline_build_comparison(black_box(&six), black_box("Hamburgefonstiv"), 48).unwrap();
        black_box(b.total_height_px);
    });
    let cmp_after_us = bench(cmp_iters, || {
        let b = build_comparison(black_box(&six), black_box("Hamburgefonstiv"), 48).unwrap();
        black_box(b.total_height_px);
    });

    // 4. canonical_family_slice (2,000 names batch)
    let names: Vec<String> = (0..2000)
        .map(|i| match i % 5 {
            0 => format!("Inter{i}"),
            1 => format!("Geist Mono {i}"),
            2 => format!("Roboto{i} Extra Bold Italic"),
            3 => format!("Fira Sans {i} SemiBold"),
            _ => format!("Source Serif {i} Light"),
        })
        .collect();
    let canon_iters = if scale == 1 { 200 } else { 5 };
    let canon_before_us = bench(canon_iters, || {
        let mut acc = 0usize;
        for n in &names {
            acc += baseline_canonical_family_slice(black_box(n.as_str())).len();
        }
        black_box(acc);
    });
    let canon_after_us = bench(canon_iters, || {
        let mut acc = 0usize;
        for n in &names {
            acc += canonical_family_slice(black_box(n.as_str())).len();
        }
        black_box(acc);
    });

    // 5. unify_families & find_duplicates (1,000 entries)
    let cat_entries = build_large_catalog(if scale == 1 { 1000 } else { 100 });
    let cat_iters = if scale == 1 { 40 } else { 2 };
    let unify_before_us = bench(cat_iters, || {
        let f = baseline_unify_families(black_box(&cat_entries));
        black_box(f.len());
    });
    let unify_after_us = bench(cat_iters, || {
        let f = unify_families(black_box(&cat_entries));
        black_box(f.len());
    });

    let dup_before_us = bench(cat_iters, || {
        let d = baseline_find_duplicates(black_box(&cat_entries));
        black_box(d.len());
    });
    let dup_after_us = bench(cat_iters, || {
        let d = find_duplicates(black_box(&cat_entries));
        black_box(d.len());
    });

    // 6. ActiveManifest::apply (1,000 entries x 40 deactivated families + 40 faces)
    let mut big_manifest = ActiveManifest::new();
    for i in 0..40 {
        big_manifest.deactivate_family(&format!("Family{:03}", i));
        big_manifest.deactivate_face(&cat_entries[i % cat_entries.len()].path);
    }
    let mut apply_buf = cat_entries.clone();
    let app_iters = if scale == 1 { 200 } else { 5 };
    let apply_before_us = bench(app_iters, || {
        baseline_manifest_apply(black_box(&big_manifest), black_box(&mut apply_buf));
        black_box(apply_buf[0].active);
    });
    let apply_after_us = bench(app_iters, || {
        big_manifest.apply(black_box(&mut apply_buf));
        black_box(apply_buf[0].active);
    });

    // 7. SharedFontArena publish_manifest + verify_integrity (CRC-32 slice-by-4 vs bit-by-bit)
    let arena = SharedFontArena::new_boxed(PKU_DEFAULT_FONT_KEY).unwrap();
    let view = arena.ro_view().unwrap();
    let mut arena_manifest = ActiveManifest::new();
    for i in 0..96 {
        arena_manifest.deactivate_family(&format!("ArenaFamily{i:03}"));
        arena_manifest.deactivate_face(&format!("/system/fonts/ArenaFace{i:03}-Regular.ttf"));
    }
    // Simulate baseline payload CRC-32 cost (3x bit-by-bit over ~4.5 KiB payload during publish).
    let payload_sample = vec![0x5Au8; 4608];
    let arena_iters = if scale == 1 { 200 } else { 5 };
    let crc_before_us = bench(arena_iters, || {
        let a = baseline_crc32_bit_by_bit(black_box(&payload_sample));
        let b = baseline_crc32_bit_by_bit(black_box(&payload_sample));
        let c = baseline_crc32_bit_by_bit(black_box(&payload_sample));
        black_box(a ^ b ^ c);
    });
    let arena_after_us = bench(arena_iters, || {
        let r = arena.publish_manifest(black_box(&arena_manifest)).unwrap();
        let v = view.verify_integrity().unwrap();
        black_box(r.crc32 ^ v);
    });

    // 8. ActiveManifest to_toml + parse_toml (192 items)
    let toml_iters = if scale == 1 { 200 } else { 5 };
    let toml_before_us = bench(toml_iters, || {
        let s = baseline_manifest_to_toml(black_box(&arena_manifest));
        black_box(s.len());
    });
    let toml_after_us = bench(toml_iters, || {
        let s = arena_manifest.to_toml();
        black_box(s.len());
    });

    println!(
        "\n=== filigree-core BEFORE -> AFTER Benchmarks ({}) ===",
        if is_release { "release" } else { "debug" }
    );
    println!(
        "inspect_repertoire(NOTO_CJK):    {:9.2} us -> {:9.2} us  ({:6.2}x)",
        rep_before_us,
        rep_after_us,
        rep_before_us / rep_after_us.max(0.001)
    );
    println!(
        "calculate_waterfall(NOTO_CJK):   {:9.2} us -> {:9.2} us  ({:6.2}x)",
        wf_before_us,
        wf_after_us,
        wf_before_us / wf_after_us.max(0.001)
    );
    println!(
        "build_comparison(6 faces):       {:9.2} us -> {:9.2} us  ({:6.2}x)",
        cmp_before_us,
        cmp_after_us,
        cmp_before_us / cmp_after_us.max(0.001)
    );
    println!(
        "canonical_family_slice(2k):      {:9.2} us -> {:9.2} us  ({:6.2}x)",
        canon_before_us,
        canon_after_us,
        canon_before_us / canon_after_us.max(0.001)
    );
    println!(
        "unify_families(1k):              {:9.2} us -> {:9.2} us  ({:6.2}x)",
        unify_before_us,
        unify_after_us,
        unify_before_us / unify_after_us.max(0.001)
    );
    println!(
        "find_duplicates(1k):             {:9.2} us -> {:9.2} us  ({:6.2}x)",
        dup_before_us,
        dup_after_us,
        dup_before_us / dup_after_us.max(0.001)
    );
    println!(
        "ActiveManifest::apply(1k x 80):  {:9.2} us -> {:9.2} us  ({:6.2}x)",
        apply_before_us,
        apply_after_us,
        apply_before_us / apply_after_us.max(0.001)
    );
    println!(
        "ActiveManifest::to_toml(192):    {:9.2} us -> {:9.2} us  ({:6.2}x)",
        toml_before_us,
        toml_after_us,
        toml_before_us / toml_after_us.max(0.001)
    );
    println!(
        "SharedArena publish+verify(192): {:9.2} us -> {:9.2} us  ({:6.2}x)",
        crc_before_us,
        arena_after_us,
        crc_before_us / arena_after_us.max(0.001)
    );
}
