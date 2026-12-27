// SPDX-License-Identifier: GPL-3.0-only
//! Performance baselines, bit-exact CRC32/FNV1a/arena invariants, and brush parity/edge tests.

use std::hint::black_box;
use std::time::Instant;

use batik_core::blend::{blend_pixel, pack_argb, split_argb, BlendMode};
use batik_core::brush::{Brush, BrushPreset, PointerSample, StrokeEngine};
use batik_core::layer::RasterLayer;
use batik_core::selection::{SelectionCombine, SelectionMask};
use batik_core::tile_arena::{
    crc32_ieee, crc32_pixels_le, fnv1a_64_pixels, CanvasTileArena, ScanoutHeader,
    BATIK_ARENA_VERSION, BATIK_SCANOUT_MAGIC, TILE_DIM, TILE_PIXELS,
};
use batik_core::geom::Rect;
use sex_image::Limits;

fn reference_crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn reference_crc32_pixels_le(pixels: &[u32]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &p in pixels {
        for b in p.to_le_bytes() {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    !crc
}

fn reference_fnv1a_64_pixels(pixels: &[u32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &p in pixels {
        for b in p.to_le_bytes() {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

fn reference_render_dab(
    brush: &Brush,
    raster: &mut RasterLayer,
    selection: &SelectionMask,
    sample: PointerSample,
) {
    if !sample.x.is_finite() || !sample.y.is_finite() || !sample.pressure.is_finite() {
        return;
    }
    if raster.width == 0 || raster.height == 0 {
        return;
    }
    let size = brush.effective_size(sample.pressure);
    let radius = size / 2.0;
    let opacity = brush.effective_opacity(sample.pressure);
    let flow = brush.effective_flow(sample.pressure);

    let lx = sample.x - raster.offset_x as f32;
    let ly = sample.y - raster.offset_y as f32;

    let min_x = libm::floorf(lx - radius).max(0.0) as usize;
    let max_x = libm::ceilf(lx + radius).min((raster.width.saturating_sub(1)) as f32) as usize;
    let min_y = libm::floorf(ly - radius).max(0.0) as usize;
    let max_y = libm::ceilf(ly + radius).min((raster.height.saturating_sub(1)) as f32) as usize;

    if min_x >= raster.width || min_y >= raster.height || min_x > max_x || min_y > max_y {
        return;
    }

    let hardness = if brush.hardness.is_finite() {
        brush.hardness.clamp(0.0, 1.0)
    } else {
        0.8
    };
    let inner_radius = radius * hardness;

    let is_chisel = brush.chisel_ratio < 0.99 && brush.chisel_ratio > 0.01;
    let cos_a = if is_chisel { libm::cosf(brush.chisel_angle) } else { 1.0 };
    let sin_a = if is_chisel { libm::sinf(brush.chisel_angle) } else { 0.0 };

    for py in min_y..=max_y {
        let dy = py as f32 + 0.5 - ly;
        let dy2 = dy * dy;
        let row_offset = py * raster.width;

        for px in min_x..=max_x {
            let dx = px as f32 + 0.5 - lx;
            let d = if is_chisel {
                let rx = dx * cos_a + dy * sin_a;
                let ry = -dx * sin_a + dy * cos_a;
                libm::sqrtf(rx * rx + (ry / brush.chisel_ratio) * (ry / brush.chisel_ratio))
            } else {
                libm::sqrtf(dx * dx + dy2)
            };
            if d > radius {
                continue;
            }

            let falloff = if hardness >= 1.0 || d <= inner_radius {
                1.0
            } else {
                let t = (d - inner_radius) / (radius - inner_radius);
                0.5 * (1.0 + libm::cosf(3.14159265 * t))
            };

            let doc_x = (px as i32 + raster.offset_x).max(0) as usize;
            let doc_y = (py as i32 + raster.offset_y).max(0) as usize;
            let mask_factor = selection.sample(doc_x, doc_y) as f32 / 255.0;

            let dab_weight = falloff * opacity * flow * mask_factor;
            if dab_weight <= 0.0 {
                continue;
            }

            let idx = row_offset + px;
            let dest = raster.pixels[idx];

            if brush.eraser {
                if raster.alpha_lock {
                    continue;
                }
                let (da, dr, dg, db) = split_argb(dest);
                let new_a = libm::roundf(da as f32 * (1.0 - dab_weight)).clamp(0.0, 255.0) as u8;
                raster.pixels[idx] = pack_argb(new_a, dr, dg, db);
            } else {
                let (_sa_raw, sr, sg, sb) = split_argb(brush.color);
                let (da, dr, dg, db) = split_argb(dest);

                if raster.alpha_lock {
                    let eff = dab_weight;
                    let nr = libm::roundf(dr as f32 + eff * (sr as f32 - dr as f32)).clamp(0.0, 255.0) as u8;
                    let ng = libm::roundf(dg as f32 + eff * (sg as f32 - dg as f32)).clamp(0.0, 255.0) as u8;
                    let nb = libm::roundf(db as f32 + eff * (sb as f32 - db as f32)).clamp(0.0, 255.0) as u8;
                    raster.pixels[idx] = pack_argb(da, nr, ng, nb);
                } else {
                    let brush_opacity_u8 = libm::roundf(dab_weight * 255.0).clamp(0.0, 255.0) as u8;
                    raster.pixels[idx] = blend_pixel(
                        dest,
                        brush.color,
                        BlendMode::Normal,
                        brush_opacity_u8,
                        255,
                    );
                }
            }
        }
    }
}

fn reference_render_mask_dab(
    brush: &Brush,
    raster: &mut RasterLayer,
    selection: &SelectionMask,
    sample: PointerSample,
    mask_val: u8,
) {
    if !sample.x.is_finite() || !sample.y.is_finite() || !sample.pressure.is_finite() {
        return;
    }
    if raster.width == 0 || raster.height == 0 || raster.mask.is_none() {
        return;
    }
    let size = brush.effective_size(sample.pressure);
    let radius = size / 2.0;
    let opacity = brush.effective_opacity(sample.pressure);
    let flow = brush.effective_flow(sample.pressure);

    let lx = sample.x - raster.offset_x as f32;
    let ly = sample.y - raster.offset_y as f32;

    let min_x = libm::floorf(lx - radius).max(0.0) as usize;
    let max_x = libm::ceilf(lx + radius).min((raster.width.saturating_sub(1)) as f32) as usize;
    let min_y = libm::floorf(ly - radius).max(0.0) as usize;
    let max_y = libm::ceilf(ly + radius).min((raster.height.saturating_sub(1)) as f32) as usize;

    if min_x >= raster.width || min_y >= raster.height || min_x > max_x || min_y > max_y {
        return;
    }

    let hardness = if brush.hardness.is_finite() {
        brush.hardness.clamp(0.0, 1.0)
    } else {
        0.8
    };
    let inner_radius = radius * hardness;

    let is_chisel = brush.chisel_ratio < 0.99 && brush.chisel_ratio > 0.01;
    let cos_a = if is_chisel { libm::cosf(brush.chisel_angle) } else { 1.0 };
    let sin_a = if is_chisel { libm::sinf(brush.chisel_angle) } else { 0.0 };

    for py in min_y..=max_y {
        let dy = py as f32 + 0.5 - ly;
        let dy2 = dy * dy;
        let row_offset = py * raster.width;

        for px in min_x..=max_x {
            let dx = px as f32 + 0.5 - lx;
            let d = if is_chisel {
                let rx = dx * cos_a + dy * sin_a;
                let ry = -dx * sin_a + dy * cos_a;
                libm::sqrtf(rx * rx + (ry / brush.chisel_ratio) * (ry / brush.chisel_ratio))
            } else {
                libm::sqrtf(dx * dx + dy2)
            };
            if d > radius {
                continue;
            }

            let falloff = if hardness >= 1.0 || d <= inner_radius {
                1.0
            } else {
                let t = (d - inner_radius) / (radius - inner_radius);
                0.5 * (1.0 + libm::cosf(3.14159265 * t))
            };

            let doc_x = (px as i32 + raster.offset_x).max(0) as usize;
            let doc_y = (py as i32 + raster.offset_y).max(0) as usize;
            let mask_factor = selection.sample(doc_x, doc_y) as f32 / 255.0;

            let dab_weight = falloff * opacity * flow * mask_factor;
            if dab_weight <= 0.0 {
                continue;
            }

            let idx = row_offset + px;
            let target = mask_val as f32;
            if let Some(ref mut mask) = raster.mask {
                let cur = mask[idx] as f32;
                let new_m = cur + dab_weight * (target - cur);
                mask[idx] = libm::roundf(new_m).clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn max_argb_channel_delta(a: &[u32], b: &[u32]) -> u8 {
    let mut max_delta = 0u8;
    for (&pa, &pb) in a.iter().zip(b.iter()) {
        let (aa, ar, ag, ab) = split_argb(pa);
        let (ba, br, bg, bb) = split_argb(pb);
        max_delta = max_delta
            .max(aa.abs_diff(ba))
            .max(ar.abs_diff(br))
            .max(ag.abs_diff(bg))
            .max(ab.abs_diff(bb));
    }
    max_delta
}

#[test]
fn test_ieee_crc32_and_fnv1a_exact_parity() {
    assert_eq!(crc32_ieee(b""), 0x0000_0000);
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32_ieee(&[0u8; 16384]), reference_crc32_ieee(&[0u8; 16384]));

    let mut pattern = vec![0u8; 16397];
    for (i, b) in pattern.iter_mut().enumerate() {
        *b = ((i * 37 + 13) & 0xFF) as u8;
    }
    for len in [0usize, 1, 3, 4, 7, 8, 15, 16, 63, 64, 255, 512, 1024, 4096, 16384, 16397] {
        assert_eq!(
            crc32_ieee(&pattern[..len]),
            reference_crc32_ieee(&pattern[..len]),
            "crc32_ieee mismatch at len={len}"
        );
    }

    let mut pixels = vec![0u32; TILE_PIXELS + 19];
    for (i, p) in pixels.iter_mut().enumerate() {
        *p = (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA55A_3C91;
    }
    for len in [
        0usize,
        1,
        3,
        7,
        63,
        64,
        65,
        255,
        256,
        257,
        511,
        512,
        513,
        1024,
        TILE_PIXELS,
        TILE_PIXELS + 19,
    ] {
        assert_eq!(
            crc32_pixels_le(&pixels[..len]),
            reference_crc32_pixels_le(&pixels[..len]),
            "crc32_pixels_le mismatch at len={len}"
        );
        assert_eq!(
            fnv1a_64_pixels(&pixels[..len]),
            reference_fnv1a_64_pixels(&pixels[..len]),
            "fnv1a_64_pixels mismatch at len={len}"
        );
    }

    let hdr = ScanoutHeader {
        magic: BATIK_SCANOUT_MAGIC,
        version: BATIK_ARENA_VERSION,
        owner_pd: 7,
        pku_key: 3,
        pixel_format: 1,
        flags: 0x0005,
        epoch: 42,
        generation: 9,
        width: 3840,
        height: 2160,
        tile_dim: TILE_DIM as u16,
        tiles_x: 60,
        tiles_y: 34,
        dirty_tile_count: 17,
        reader_pkru_mask: 0xFFFF_FFBF,
        header_crc32: 0,
        descriptors_vaddr: 0x1234_5678_9ABC_DEF0,
    };
    let mut hdr_bytes = Vec::with_capacity(60);
    hdr_bytes.extend_from_slice(&hdr.magic.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.version.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.owner_pd.to_le_bytes());
    hdr_bytes.push(hdr.pku_key);
    hdr_bytes.push(hdr.pixel_format);
    hdr_bytes.extend_from_slice(&hdr.flags.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.epoch.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.generation.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.width.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.height.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.tile_dim.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.tiles_x.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.tiles_y.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.dirty_tile_count.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.reader_pkru_mask.to_le_bytes());
    hdr_bytes.extend_from_slice(&hdr.descriptors_vaddr.to_le_bytes());
    assert_eq!(hdr.compute_crc32(), reference_crc32_ieee(&hdr_bytes));
}

#[test]
fn test_tile_arena_edge_cases_and_unique_allocations() {
    // 0x0 and invalid dimensions
    assert!(CanvasTileArena::new(0, 0, 0).is_err());
    assert!(CanvasTileArena::new(0, 100, 0).is_err());
    assert!(CanvasTileArena::new(100, 0, 0).is_err());

    // 1x1 partial edge tile
    let small = CanvasTileArena::new(1, 1, 0xFF11_2233).unwrap();
    assert_eq!(small.tile_count(), 1);
    assert_eq!(small.unique_tile_allocations(), 1);
    let d = small.tile_descriptor(0, 0).unwrap();
    assert_eq!(d.width, 1);
    assert_eq!(d.height, 1);
    assert_eq!(d.crc32, reference_crc32_pixels_le(&[0xFF11_2233]));
    assert_eq!(d.content_hash, reference_fnv1a_64_pixels(&[0xFF11_2233]));

    // Non-multiple of 64 canvas: verify all 4 tile shape classes match exact descriptor hashes
    let mut arena = CanvasTileArena::new(193, 131, 0x8012_3456).unwrap();
    assert_eq!(arena.tiles_x(), 4);
    assert_eq!(arena.tiles_y(), 3);
    assert_eq!(arena.unique_tile_allocations(), 1);

    for ty in 0..arena.tiles_y() {
        for tx in 0..arena.tiles_x() {
            let desc = arena.tile_descriptor(tx, ty).unwrap();
            let px = arena.tile_pixels(tx, ty).unwrap();
            let mut valid = Vec::with_capacity(desc.width as usize * desc.height as usize);
            for ly in 0..(desc.height as usize) {
                for lx in 0..(desc.width as usize) {
                    valid.push(px[ly * TILE_DIM + lx]);
                }
            }
            assert_eq!(desc.crc32, reference_crc32_pixels_le(&valid));
            assert_eq!(desc.content_hash, reference_fnv1a_64_pixels(&valid));
            assert!(!desc.is_opaque());
        }
    }

    // Mutate alternating tiles and verify exact unique_tile_allocations count
    let mut expected_unique = 1usize;
    for ty in 0..arena.tiles_y() {
        for tx in 0..arena.tiles_x() {
            if (tx + ty) % 2 == 0 {
                arena.tile_pixels_mut(tx, ty).unwrap()[0] = 0xFFAA_BBCC;
                arena.finish_tile_write(tx, ty).unwrap();
                expected_unique += 1;
            }
        }
    }
    assert_eq!(arena.unique_tile_allocations(), expected_unique);

    // Undo restores Arc sharing so unique_tile_allocations decreases back to 1
    let mut arena_undo = CanvasTileArena::new(192, 128, 0xFFFF_FFFF).unwrap();
    assert_eq!(arena_undo.unique_tile_allocations(), 1);
    arena_undo.begin_undo_checkpoint();
    for ty in 0..arena_undo.tiles_y() {
        for tx in 0..arena_undo.tiles_x() {
            arena_undo.tile_pixels_mut(tx, ty).unwrap()[0] = 0xFF00_0000 | (tx as u32);
            arena_undo.finish_tile_write(tx, ty).unwrap();
        }
    }
    assert_eq!(arena_undo.unique_tile_allocations(), arena_undo.tile_count());
    arena_undo.commit_undo_delta("all");
    arena_undo.undo().unwrap();
    assert_eq!(arena_undo.unique_tile_allocations(), 1);

    // Clone via Arc::make_mut without changing pixels: commit_save_delta should skip unchanged content
    let mut arena2 = CanvasTileArena::new(128, 128, 0xFFFF_FFFF).unwrap();
    {
        let t = arena2.tile_pixels_mut(0, 0).unwrap();
        let orig = t[0];
        t[0] = 0xFF00_0000;
        t[0] = orig;
    }
    arena2.finish_tile_write(0, 0).unwrap();
    let delta_noop = arena2.commit_save_delta();
    assert_eq!(delta_noop.changed_tile_count(), 0);

    // Actual change -> included in delta
    arena2.tile_pixels_mut(1, 0).unwrap()[5] = 0xFF12_3456;
    arena2.finish_tile_write(1, 0).unwrap();
    let delta_one = arena2.commit_save_delta();
    assert_eq!(delta_one.changed_tile_count(), 1);
}

#[test]
fn test_brush_edge_cases_and_max_delta_parity() {
    let limits = Limits::PHOTO;

    // 0x0 canvas must not panic
    let mut empty = RasterLayer {
        width: 0,
        height: 0,
        offset_x: 0,
        offset_y: 0,
        pixels: Vec::new(),
        mask: Some(Vec::new()),
        alpha_lock: false,
        pixel_lock: false,
    };
    let empty_sel = SelectionMask::new(0, 0).unwrap();
    let engine_def = StrokeEngine::new(Brush::default());
    engine_def.render_dab(&mut empty, &empty_sel, PointerSample::new(0.0, 0.0, 1.0));
    engine_def.render_mask_dab(&mut empty, &empty_sel, PointerSample::new(0.0, 0.0, 1.0), 128);

    // r=0 (size=0.0 clamped to 1.0) and r=1 (size=2.0) across presets, alpha_lock, eraser, selection
    let mut sel_active = SelectionMask::new(160, 160).unwrap();
    sel_active.select_ellipse(Rect::new(20, 20, 110, 110), SelectionCombine::Replace);
    let sel_none = SelectionMask::new(160, 160).unwrap();

    let mut brushes = vec![
        Brush::from_preset(BrushPreset::SoftAirbrush),
        Brush::from_preset(BrushPreset::HardRound),
        Brush::from_preset(BrushPreset::Calligraphy),
        Brush::from_preset(BrushPreset::Eraser),
    ];
    // Add r=0 (size=0.0), r=1 (size=2.0), large soft, hardness=1.0, translucent color
    let mut b_r0 = Brush::from_preset(BrushPreset::SoftAirbrush);
    b_r0.size = 0.0;
    b_r0.size_dynamics = false;
    brushes.push(b_r0);

    let mut b_r1 = Brush::from_preset(BrushPreset::SoftAirbrush);
    b_r1.size = 2.0;
    b_r1.color = 0xAA33_77CC;
    brushes.push(b_r1);

    let mut b_large = Brush::from_preset(BrushPreset::SoftAirbrush);
    b_large.size = 95.0;
    b_large.hardness = 0.35;
    b_large.opacity = 0.73;
    b_large.flow = 0.61;
    b_large.color = 0xCC99_4411;
    brushes.push(b_large);

    let mut b_chisel_soft = Brush::from_preset(BrushPreset::Calligraphy);
    b_chisel_soft.size = 64.0;
    b_chisel_soft.hardness = 0.2;
    b_chisel_soft.chisel_angle = 0.6;
    b_chisel_soft.chisel_ratio = 0.3;
    b_chisel_soft.color = 0xD022_88EE;
    brushes.push(b_chisel_soft);

    let mut b_hard100 = Brush::from_preset(BrushPreset::HardRound);
    b_hard100.size = 25.0;
    b_hard100.hardness = 1.0;
    b_hard100.color = 0xFF11_EE44;
    brushes.push(b_hard100);

    let mut b_zero_op = Brush::from_preset(BrushPreset::SoftAirbrush);
    b_zero_op.opacity = 0.0;
    brushes.push(b_zero_op);

    for (bi, brush) in brushes.iter().enumerate() {
        for &alpha_lock in &[false, true] {
            for &backdrop_alpha in &[0x00u32, 0x80u32, 0xFFu32] {
                for (si, sel) in [&sel_none, &sel_active].iter().enumerate() {
                    let mut ref_layer = RasterLayer::new(160, 160, &limits).unwrap();
                    let mut opt_layer = RasterLayer::new(160, 160, &limits).unwrap();

                    // Seed non-uniform backdrop across transparent, semi-transparent, and opaque alpha
                    for (i, p) in ref_layer.pixels.iter_mut().enumerate() {
                        let v = (backdrop_alpha << 24)
                            | (((i * 17) & 0xFF) as u32) << 16
                            | (((i * 31) & 0xFF) as u32) << 8
                            | ((i * 53) & 0xFF) as u32;
                        *p = v;
                        opt_layer.pixels[i] = v;
                    }
                    ref_layer.alpha_lock = alpha_lock;
                    opt_layer.alpha_lock = alpha_lock;
                    ref_layer.add_mask(120).unwrap();
                    opt_layer.add_mask(120).unwrap();

                    for &sample in &[
                        PointerSample::new(79.3, 81.7, 0.77),
                        PointerSample::new(80.5, 80.5, 1.0),
                    ] {
                        reference_render_dab(brush, &mut ref_layer, sel, sample);
                        let engine = StrokeEngine::new(brush.clone());
                        engine.render_dab(&mut opt_layer, sel, sample);

                        let delta = max_argb_channel_delta(&ref_layer.pixels, &opt_layer.pixels);
                        if delta > 1 {
                            for (idx, (&rp, &op)) in
                                ref_layer.pixels.iter().zip(opt_layer.pixels.iter()).enumerate()
                            {
                                let (ra, rr, rg, rb) = split_argb(rp);
                                let (oa, or_, og, ob) = split_argb(op);
                                let d = ra
                                    .abs_diff(oa)
                                    .max(rr.abs_diff(or_))
                                    .max(rg.abs_diff(og))
                                    .max(rb.abs_diff(ob));
                                if d > 1 {
                                    panic!(
                                        "render_dab max delta {delta} at idx={idx} ref={rp:#010x} opt={op:#010x} (brush={bi}, alpha_lock={alpha_lock}, ba={backdrop_alpha:#x}, sel={si})"
                                    );
                                }
                            }
                        }

                        reference_render_mask_dab(brush, &mut ref_layer, sel, sample, 230);
                        engine.render_mask_dab(&mut opt_layer, sel, sample, 230);
                        let mask_delta = ref_layer
                            .mask
                            .as_ref()
                            .unwrap()
                            .iter()
                            .zip(opt_layer.mask.as_ref().unwrap().iter())
                            .map(|(a, b)| a.abs_diff(*b))
                            .max()
                            .unwrap_or(0);
                        assert!(
                            mask_delta <= 1,
                            "render_mask_dab max delta {mask_delta} > 1 (brush={bi}, sel={si})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_brush_hardness_radius_sweep_and_nan_chisel_guards() {
    let limits = Limits::PHOTO;
    let sel_none = SelectionMask::new(220, 220).unwrap();

    // Sweep radii [0, 1, 2, 5, 16, 100] x hardness [0.0 .. 0.99999994 .. 1.0]
    let radii = [0.0f32, 1.0, 2.0, 5.0, 16.0, 100.0];
    let hardnesses = [
        0.0f32,
        0.5,
        0.9,
        0.95,
        0.99,
        0.998,
        0.999,
        0.9999,
        0.99999,
        0.99999994,
        1.0,
    ];

    for &r in &radii {
        for &h in &hardnesses {
            for &eraser in &[false, true] {
                for &bg in &[0x0000_0000u32, 0xFFFF_FFFFu32] {
                    let mut brush = Brush::from_preset(BrushPreset::SoftAirbrush);
                    brush.size = r * 2.0;
                    brush.size_dynamics = false;
                    brush.hardness = h;
                    brush.opacity = if eraser { 1.0 } else { 0.85 };
                    brush.flow = if eraser { 1.0 } else { 0.75 };
                    brush.opacity_dynamics = false;
                    brush.eraser = eraser;
                    brush.color = if eraser { 0 } else { 0xE022_66CC };

                    let mut ref_layer = RasterLayer::new(220, 220, &limits).unwrap();
                    let mut opt_layer = RasterLayer::new(220, 220, &limits).unwrap();
                    ref_layer.pixels.fill(bg);
                    opt_layer.pixels.fill(bg);
                    ref_layer.add_mask(128).unwrap();
                    opt_layer.add_mask(128).unwrap();

                    let sample = PointerSample::new(110.25, 110.75, 1.0);
                    reference_render_dab(&brush, &mut ref_layer, &sel_none, sample);
                    let engine = StrokeEngine::new(brush.clone());
                    engine.render_dab(&mut opt_layer, &sel_none, sample);

                    let delta = max_argb_channel_delta(&ref_layer.pixels, &opt_layer.pixels);
                    assert!(
                        delta <= 1,
                        "hardness sweep render_dab max delta {delta} > 1 (r={r}, h={h}, eraser={eraser}, bg={bg:#010x})"
                    );

                    reference_render_mask_dab(&brush, &mut ref_layer, &sel_none, sample, 240);
                    engine.render_mask_dab(&mut opt_layer, &sel_none, sample, 240);
                    let mask_delta = ref_layer
                        .mask
                        .as_ref()
                        .unwrap()
                        .iter()
                        .zip(opt_layer.mask.as_ref().unwrap().iter())
                        .map(|(a, b)| a.abs_diff(*b))
                        .max()
                        .unwrap_or(0);
                    assert!(
                        mask_delta <= 1,
                        "hardness sweep render_mask_dab max delta {mask_delta} > 1 (r={r}, h={h})"
                    );
                }
            }
        }
    }

    // Non-finite chisel_angle / chisel_ratio must never inject NaN past d2 > radius_sq
    for &bad_angle in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for &eraser in &[false, true] {
            for &alpha_lock in &[false, true] {
                let mut brush_bad = Brush::from_preset(BrushPreset::Calligraphy);
                brush_bad.size = 20.0;
                brush_bad.chisel_angle = bad_angle;
                brush_bad.eraser = eraser;
                brush_bad.color = 0xFFAA_5511;

                let mut brush_zero = brush_bad.clone();
                brush_zero.chisel_angle = 0.0;

                let mut layer_bad = RasterLayer::new(64, 64, &limits).unwrap();
                let mut layer_zero = RasterLayer::new(64, 64, &limits).unwrap();
                layer_bad.pixels.fill(0xFF33_6699);
                layer_zero.pixels.fill(0xFF33_6699);
                layer_bad.alpha_lock = alpha_lock;
                layer_zero.alpha_lock = alpha_lock;
                layer_bad.add_mask(200).unwrap();
                layer_zero.add_mask(200).unwrap();

                let sel = SelectionMask::new(64, 64).unwrap();
                let sample = PointerSample::new(32.0, 32.0, 1.0);
                StrokeEngine::new(brush_bad).render_dab(&mut layer_bad, &sel, sample);
                StrokeEngine::new(brush_zero).render_dab(&mut layer_zero, &sel, sample);
                assert_eq!(layer_bad.pixels, layer_zero.pixels);
                // Corner pixel (22, 22) outside ellipse must remain completely untouched
                assert_eq!(layer_bad.pixels[22 * 64 + 22], 0xFF33_6699);

                let mut brush_bad_mask = Brush::from_preset(BrushPreset::Calligraphy);
                brush_bad_mask.size = 20.0;
                brush_bad_mask.chisel_angle = bad_angle;
                let mut brush_zero_mask = brush_bad_mask.clone();
                brush_zero_mask.chisel_angle = 0.0;

                StrokeEngine::new(brush_bad_mask).render_mask_dab(&mut layer_bad, &sel, sample, 50);
                StrokeEngine::new(brush_zero_mask).render_mask_dab(&mut layer_zero, &sel, sample, 50);
                assert_eq!(layer_bad.mask, layer_zero.mask);
                assert_eq!(layer_bad.mask.as_ref().unwrap()[22 * 64 + 22], 200);
            }
        }
    }
}

fn bench_ns<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut samples = [0.0f64; 5];
    for s in &mut samples {
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        *s = (start.elapsed().as_nanos() as f64) / (iters as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[2]
}

fn bench_setup_ns<T, S: FnMut(&mut T), F: FnMut(&mut T)>(
    state: &mut T,
    warmup: usize,
    iters: usize,
    mut setup: S,
    mut f: F,
) -> f64 {
    for _ in 0..warmup {
        setup(state);
        f(state);
    }
    let mut samples = [0.0f64; 5];
    for s in &mut samples {
        let mut total_ns: u128 = 0;
        for _ in 0..iters {
            setup(state);
            let start = Instant::now();
            f(state);
            total_ns += start.elapsed().as_nanos();
        }
        *s = (total_ns as f64) / (iters as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[2]
}

#[test]
fn bench_batik_perf_suite() {
    // 1. crc32_pixels_le (16 KiB tile), crc32_ieee (16 KiB), fnv1a_64_pixels (16 KiB tile)
    let tile_px: Vec<u32> = (0..TILE_PIXELS)
        .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xFF12_3456)
        .collect();
    let tile_bytes: Vec<u8> = tile_px.iter().flat_map(|p| p.to_le_bytes()).collect();

    let ns_crc_tile = bench_ns(500, 20000, || {
        black_box(crc32_pixels_le(black_box(&tile_px)));
    });
    let ns_crc_bytes = bench_ns(500, 20000, || {
        black_box(crc32_ieee(black_box(&tile_bytes)));
    });
    let ns_fnv_tile = bench_ns(200, 5000, || {
        black_box(fnv1a_64_pixels(black_box(&tile_px)));
    });

    // 2. CanvasTileArena::new (4K 3840x2160 = 2040 tiles)
    let ns_arena_4k_new = bench_ns(2, 20, || {
        let arena = CanvasTileArena::new(black_box(3840), black_box(2160), black_box(0xFFFF_FFFF)).unwrap();
        black_box(arena.tile_count());
    });

    // 3. unique_tile_allocations (4K 2040 tiles, all unique)
    let mut arena_unique = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    for ty in 0..arena_unique.tiles_y() {
        for tx in 0..arena_unique.tiles_x() {
            arena_unique.tile_pixels_mut(tx, ty).unwrap()[0] = ((ty * 60 + tx) as u32) | 0xFF00_0000;
            arena_unique.finish_tile_write(tx, ty).unwrap();
        }
    }
    let ns_unique_alloc_2040 = bench_ns(5, 100, || {
        black_box(black_box(&arena_unique).unique_tile_allocations());
    });

    // 4. commit_save_delta (4K canvas, 256 dirty tiles mutated — isolated from setup)
    let mut arena_save = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    let ns_commit_save_256 = bench_setup_ns(
        &mut arena_save,
        2,
        40,
        |a| {
            for i in 0..256 {
                let tx = (i * 7) % a.tiles_x();
                let ty = (i * 11) % a.tiles_y();
                a.tile_pixels_mut(tx, ty).unwrap()[0] ^= 0x0001_0101;
                a.finish_tile_write(tx, ty).unwrap();
            }
        },
        |a| {
            let delta = black_box(a).commit_save_delta();
            black_box(delta.changed_tile_count());
        },
    );

    // Also measure commit_save_delta when 256 tiles were CoW-cloned without pixel content change
    let mut arena_save_noop = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    let ns_commit_save_256_noop = bench_setup_ns(
        &mut arena_save_noop,
        2,
        40,
        |a| {
            a.reset_save_baseline();
            for i in 0..256 {
                let tx = (i * 7) % a.tiles_x();
                let ty = (i * 11) % a.tiles_y();
                let _ = a.tile_pixels_mut(tx, ty).unwrap();
                a.finish_tile_write(tx, ty).unwrap();
            }
        },
        |a| {
            let delta = black_box(a).commit_save_delta();
            black_box(delta.changed_tile_count());
        },
    );

    // 5. brush.rs render_dab (small r=8 / size=16, large r=100 / size=200, with & without selection)
    let limits = Limits::PHOTO;
    let mut raster = RasterLayer::new(512, 512, &limits).unwrap();
    raster.add_mask(128).unwrap();
    let sel_none = SelectionMask::new(512, 512).unwrap();
    let mut sel_active = SelectionMask::new(512, 512).unwrap();
    sel_active.select_ellipse(Rect::new(100, 100, 312, 312), SelectionCombine::Replace);

    let mut brush_small = Brush::from_preset(BrushPreset::SoftAirbrush);
    brush_small.size = 16.0;
    brush_small.hardness = 0.25;
    brush_small.color = 0xCC33_66AA;
    let engine_small = StrokeEngine::new(brush_small);

    let mut brush_large = Brush::from_preset(BrushPreset::SoftAirbrush);
    brush_large.size = 200.0;
    brush_large.hardness = 0.25;
    brush_large.color = 0xCC33_66AA;
    let engine_large = StrokeEngine::new(brush_large);

    let mut brush_hard_large = Brush::from_preset(BrushPreset::HardRound);
    brush_hard_large.size = 200.0;
    brush_hard_large.hardness = 0.95;
    brush_hard_large.color = 0xFF33_66AA;
    let engine_hard_large = StrokeEngine::new(brush_hard_large);

    let sample = PointerSample::new(256.0, 256.0, 1.0);

    let ns_dab_small_nosel = bench_ns(200, 10000, || {
        engine_small.render_dab(black_box(&mut raster), black_box(&sel_none), black_box(sample));
    });
    let ns_dab_small_sel = bench_ns(200, 10000, || {
        engine_small.render_dab(black_box(&mut raster), black_box(&sel_active), black_box(sample));
    });
    let ns_dab_large_nosel = bench_ns(5, 80, || {
        engine_large.render_dab(black_box(&mut raster), black_box(&sel_none), black_box(sample));
    });
    let ns_dab_large_sel = bench_ns(5, 80, || {
        engine_large.render_dab(black_box(&mut raster), black_box(&sel_active), black_box(sample));
    });
    let ns_dab_hard_large_nosel = bench_ns(5, 80, || {
        engine_hard_large.render_dab(black_box(&mut raster), black_box(&sel_none), black_box(sample));
    });
    let ns_mask_dab_large = bench_ns(5, 80, || {
        engine_large.render_mask_dab(black_box(&mut raster), black_box(&sel_none), black_box(sample), black_box(200));
    });

    println!(
        "\n=== BATIK PERF SUITE ===\n\
         crc32_pixels_le (16KiB):         {:10.1} ns\n\
         crc32_ieee (16KiB):              {:10.1} ns\n\
         fnv1a_64_pixels (16KiB):         {:10.1} ns\n\
         CanvasTileArena::new (4K):       {:10.1} ns ({:.3} ms)\n\
         unique_tile_allocations (2040):  {:10.1} ns ({:.3} ms)\n\
         commit_save_delta (256 dirty):   {:10.1} ns ({:.3} ms)\n\
         commit_save_delta (256 noop):    {:10.1} ns ({:.3} ms)\n\
         render_dab small r=8  no-sel:    {:10.1} ns\n\
         render_dab small r=8  with-sel:  {:10.1} ns\n\
         render_dab large r=100 no-sel:   {:10.1} ns ({:.3} ms)\n\
         render_dab large r=100 with-sel: {:10.1} ns ({:.3} ms)\n\
         render_dab hard  r=100 no-sel:   {:10.1} ns ({:.3} ms)\n\
         render_mask_dab r=100 no-sel:    {:10.1} ns ({:.3} ms)\n",
        ns_crc_tile,
        ns_crc_bytes,
        ns_fnv_tile,
        ns_arena_4k_new, ns_arena_4k_new / 1e6,
        ns_unique_alloc_2040, ns_unique_alloc_2040 / 1e6,
        ns_commit_save_256, ns_commit_save_256 / 1e6,
        ns_commit_save_256_noop, ns_commit_save_256_noop / 1e6,
        ns_dab_small_nosel,
        ns_dab_small_sel,
        ns_dab_large_nosel, ns_dab_large_nosel / 1e6,
        ns_dab_large_sel, ns_dab_large_sel / 1e6,
        ns_dab_hard_large_nosel, ns_dab_hard_large_nosel / 1e6,
        ns_mask_dab_large, ns_mask_dab_large / 1e6,
    );
}
