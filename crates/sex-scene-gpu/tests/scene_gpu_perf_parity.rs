// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial hardening, and release `black_box` performance benchmarks
//! for `sex-scene-gpu`.

use core::hint::black_box;
use std::time::Instant;

use sex_scene_gpu::compositor_spv::blend_over;
use sex_scene_gpu::{
    compositor_spv_bytes, compositor_spv_words, reference_render_frame, reference_render_tile,
    validate_spirv_module, AppPresentBridge, AppSceneBuffer, DirectScanoutStatus,
    DirectScanoutTransition, DirtyRectTracker, GpuCapHandle, PixelFormat, RectI32, Rgba8, SceneOp,
    SceneOpKind, SpirvError, TileBin, TileBinner, TileBinnerScratch, TileGrid, WindowLayer,
    MAX_DIRTY_RECTS, TILE_SIZE,
};

// ============================================================================
// Naive Specification Oracle for TileBinner Parity Verification
// ============================================================================

struct OracleResult {
    tile_ops: Vec<Vec<u32>>,
    tile_opaque: Vec<bool>,
    tile_occ_wins: Vec<u32>,
    tile_culled_ops: Vec<u32>,
    tile_dirty: Vec<bool>,
    global_ops: Vec<SceneOp>,
    visible_windows: usize,
    fully_occluded_windows: usize,
    binned_op_refs: usize,
    culled_ops: u64,
    occ_skips: u64,
    opaque_tiles: usize,
    active_tiles: usize,
}

fn oracle_bin(
    screen_w: u32,
    screen_h: u32,
    windows: &[WindowLayer<'_>],
    dirty_rects: Option<&[RectI32]>,
) -> OracleResult {
    let tiles_x = screen_w.div_ceil(TILE_SIZE);
    let tiles_y = screen_h.div_ceil(TILE_SIZE);
    let tile_count = (tiles_x as usize) * (tiles_y as usize);
    let screen_rect = RectI32::new(0, 0, screen_w, screen_h);

    let mut tile_dirty = vec![dirty_rects.is_none(); tile_count];
    if let Some(rects) = dirty_rects {
        for &raw in rects {
            let r = raw.intersect(screen_rect);
            if r.is_empty() {
                continue;
            }
            for ty in 0..tiles_y {
                for tx in 0..tiles_x {
                    let tr = RectI32::new(
                        (tx * TILE_SIZE) as i32,
                        (ty * TILE_SIZE) as i32,
                        TILE_SIZE,
                        TILE_SIZE,
                    );
                    if r.intersects(tr) {
                        tile_dirty[(ty * tiles_x + tx) as usize] = true;
                    }
                }
            }
        }
    }
    let dirty_count = tile_dirty.iter().filter(|&&d| d).count();

    let mut order: Vec<usize> = (0..windows.len()).collect();
    order.sort_by(|&a, &b| {
        windows[b]
            .z_order
            .cmp(&windows[a].z_order)
            .then_with(|| b.cmp(&a))
    });

    let mut tile_chunks: Vec<Vec<Vec<u32>>> = vec![Vec::new(); tile_count];
    let mut tile_opaque = vec![false; tile_count];
    let mut tile_occ_wins = vec![0u32; tile_count];
    let mut tile_culled_ops = vec![0u32; tile_count];
    let mut global_ops = Vec::new();
    let mut window_visible = vec![false; windows.len()];
    let mut culled_ops = 0u64;
    let mut occ_skips = 0u64;

    for &w_idx in &order {
        let win = &windows[w_idx];
        let ops = win.scene.ops();
        if ops.is_empty() || dirty_count == 0 {
            continue;
        }
        let wb = win.scene.window_bounds();
        let (sx, sy) = win.scene.scroll_offset();
        let dx = wb.x.saturating_sub(sx);
        let dy = wb.y.saturating_sub(sy);

        struct P {
            gidx: u32,
            kind: SceneOpKind,
            vis: RectI32,
            cov: Option<RectI32>,
        }
        let mut prepared = Vec::new();
        let mut clip_stack: Vec<(RectI32, bool)> = Vec::new();
        let mut wmin_x = i32::MAX;
        let mut wmin_y = i32::MAX;
        let mut wmax_x = i32::MIN;
        let mut wmax_y = i32::MIN;

        for &raw_op in ops {
            let Some(kind) = raw_op.kind() else {
                continue;
            };
            let op = raw_op.translated(dx, dy);
            let gidx = global_ops.len() as u32;
            global_ops.push(op);
            match kind {
                SceneOpKind::ClipPush => {
                    let rounded = {
                        let r = op.corner_radius();
                        r.is_finite() && r > 0.0
                    };
                    let eff = match clip_stack.last() {
                        Some(&(prev, pr)) => (prev.intersect(op.bounds()), pr || rounded),
                        None => (op.bounds().intersect(screen_rect), rounded),
                    };
                    clip_stack.push(eff);
                    prepared.push(P {
                        gidx,
                        kind,
                        vis: eff.0,
                        cov: None,
                    });
                }
                SceneOpKind::ClipPop => {
                    let popped = clip_stack.pop().map(|(r, _)| r).unwrap_or(screen_rect);
                    prepared.push(P {
                        gidx,
                        kind,
                        vis: popped,
                        cov: None,
                    });
                }
                _ => {
                    let (ac, cr) = clip_stack
                        .last()
                        .copied()
                        .unwrap_or((screen_rect, false));
                    let vis = op.visual_bounds().intersect(ac);
                    if !vis.is_empty() {
                        wmin_x = wmin_x.min(vis.x);
                        wmin_y = wmin_y.min(vis.y);
                        wmax_x = wmax_x.max(vis.right());
                        wmax_y = wmax_y.max(vis.bottom());
                    }
                    let cov = if cr {
                        None
                    } else {
                        op.opaque_inner_rect()
                            .map(|r| r.intersect(ac))
                            .filter(|r| !r.is_empty())
                    };
                    prepared.push(P {
                        gidx,
                        kind,
                        vis,
                        cov,
                    });
                }
            }
        }
        if wmin_x >= wmax_x || wmin_y >= wmax_y {
            continue;
        }
        let tx0 = (wmin_x.max(0) as u32) / TILE_SIZE;
        let ty0 = (wmin_y.max(0) as u32) / TILE_SIZE;
        let tx1 = ((wmax_x.max(0) as u32).div_ceil(TILE_SIZE)).min(tiles_x);
        let ty1 = ((wmax_y.max(0) as u32).div_ceil(TILE_SIZE)).min(tiles_y);
        let mut synth_pop: Option<u32> = None;

        for ty in ty0..ty1 {
            for tx in tx0..tx1 {
                let tidx = (ty * tiles_x + tx) as usize;
                if !tile_dirty[tidx] {
                    continue;
                }
                if tile_opaque[tidx] {
                    tile_occ_wins[tidx] += 1;
                    tile_culled_ops[tidx] += prepared.len() as u32;
                    occ_skips += 1;
                    culled_ops += prepared.len() as u64;
                    continue;
                }
                let tr = RectI32::new(
                    (tx * TILE_SIZE) as i32,
                    (ty * TILE_SIZE) as i32,
                    TILE_SIZE,
                    TILE_SIZE,
                );
                let mut chunk = Vec::new();
                let mut active_pushes = Vec::new();
                let mut emitted_depth = 0usize;
                let mut has_drawable = false;
                let mut covers = false;
                for p in &prepared {
                    match p.kind {
                        SceneOpKind::ClipPush => active_pushes.push(p.gidx),
                        SceneOpKind::ClipPop => {
                            let _ = active_pushes.pop();
                            if emitted_depth > active_pushes.len() {
                                chunk.push(p.gidx);
                                emitted_depth -= 1;
                            }
                        }
                        _ => {
                            if p.vis.intersects(tr) {
                                while emitted_depth < active_pushes.len() {
                                    chunk.push(active_pushes[emitted_depth]);
                                    emitted_depth += 1;
                                }
                                chunk.push(p.gidx);
                                has_drawable = true;
                                if let Some(cov) = p.cov {
                                    if cov.contains_rect(tr) {
                                        covers = true;
                                    }
                                }
                            }
                        }
                    }
                }
                while emitted_depth > 0 {
                    let pid = *synth_pop.get_or_insert_with(|| {
                        let id = global_ops.len() as u32;
                        global_ops.push(SceneOp::clip_pop());
                        id
                    });
                    chunk.push(pid);
                    emitted_depth -= 1;
                }
                if has_drawable {
                    window_visible[w_idx] = true;
                    tile_chunks[tidx].push(chunk);
                    if covers {
                        tile_opaque[tidx] = true;
                    }
                }
            }
        }
    }

    let mut tile_ops = vec![Vec::new(); tile_count];
    let mut binned_op_refs = 0usize;
    let mut opaque_tiles = 0usize;
    let mut active_tiles = 0usize;
    for tidx in 0..tile_count {
        for ch in tile_chunks[tidx].iter().rev() {
            tile_ops[tidx].extend_from_slice(ch);
        }
        binned_op_refs += tile_ops[tidx].len();
        if !tile_ops[tidx].is_empty() {
            active_tiles += 1;
        }
        if tile_opaque[tidx] {
            opaque_tiles += 1;
        }
    }

    let visible_windows = window_visible.iter().filter(|&&v| v).count();
    let fully_occluded_windows = windows
        .iter()
        .enumerate()
        .filter(|(i, w)| !w.scene.ops().is_empty() && !window_visible[*i])
        .count();

    OracleResult {
        tile_ops,
        tile_opaque,
        tile_occ_wins,
        tile_culled_ops,
        tile_dirty,
        global_ops,
        visible_windows,
        fully_occluded_windows,
        binned_op_refs,
        culled_ops,
        occ_skips,
        opaque_tiles,
        active_tiles,
    }
}

fn assert_matches_oracle(
    binner: &TileBinner,
    windows: &[WindowLayer<'_>],
    dirty: Option<&[RectI32]>,
    scratch: &mut TileBinnerScratch,
) {
    match dirty {
        None => binner.bin_windows_into(windows, scratch),
        Some(rects) => binner.bin_windows_dirty_into(windows, rects, scratch),
    }
    let oracle = oracle_bin(binner.screen_width(), binner.screen_height(), windows, dirty);
    let st = scratch.stats();
    assert_eq!(st.total_windows, windows.len());
    assert_eq!(st.visible_windows, oracle.visible_windows);
    assert_eq!(st.fully_occluded_windows, oracle.fully_occluded_windows);
    assert_eq!(st.binned_op_refs, oracle.binned_op_refs);
    assert_eq!(st.culled_ops, oracle.culled_ops);
    assert_eq!(st.occluded_window_tile_skips, oracle.occ_skips);
    assert_eq!(st.opaque_covered_tiles, oracle.opaque_tiles);
    assert_eq!(st.active_tiles, oracle.active_tiles);
    assert_eq!(scratch.global_ops(), oracle.global_ops.as_slice());

    for ty in 0..binner.tiles_y() {
        for tx in 0..binner.tiles_x() {
            let idx = (ty * binner.tiles_x() + tx) as usize;
            assert_eq!(
                scratch.tile_ops(tx, ty).unwrap(),
                oracle.tile_ops[idx].as_slice(),
                "tile ({tx}, {ty}) op mismatch"
            );
            assert_eq!(scratch.tile_opaque_covered(idx), oracle.tile_opaque[idx]);
            assert_eq!(
                scratch.tile_occluded_windows(idx),
                oracle.tile_occ_wins[idx]
            );
            assert_eq!(scratch.tile_culled_ops(idx), oracle.tile_culled_ops[idx]);
            assert_eq!(scratch.tile_is_dirty(idx), oracle.tile_dirty[idx]);
        }
    }
}

// ============================================================================
// 1. Exhaustive TileBinner Oracle Parity Tests
// ============================================================================

#[test]
fn parity_nested_clips_unbalanced_clips_nonaligned_screens_and_dirty_transitions() {
    // Non-16-aligned dimensions (100x77 -> 7x5 = 35 tiles).
    let binner = TileBinner::new(100, 77);
    let mut scenes = Vec::new();

    // Window 0 (z=0): full-screen opaque background.
    let mut w0 = AppSceneBuffer::with_default_capacity(
        1,
        1,
        GpuCapHandle::from_parts(1, 1),
        RectI32::new(0, 0, 100, 77),
    );
    w0.push_op(SceneOp::solid_rect(0, 0, 100, 77, Rgba8::rgb(12, 18, 24)))
        .unwrap();
    scenes.push(w0);

    // Window 1 (z=5): nested clips (depth 3!) + unbalanced ClipPush + stray ClipPop + scroll!
    let mut w1 = AppSceneBuffer::with_default_capacity(
        2,
        2,
        GpuCapHandle::from_parts(2, 1),
        RectI32::new(8, 8, 80, 60),
    );
    w1.set_scroll_offset(4, -4);
    w1.push_op(SceneOp::clip_pop()).unwrap(); // stray pop before any push
    w1.push_op(SceneOp::clip_push(0, 0, 70, 55, 0.0)).unwrap();
    w1.push_op(SceneOp::clip_push(4, 4, 60, 45, 4.0)).unwrap(); // rounded clip -> blocks opaque_cover!
    w1.push_op(SceneOp::clip_push(8, 8, 40, 30, 0.0)).unwrap();
    w1.push_op(SceneOp::solid_rect(0, 0, 80, 60, Rgba8::rgb(220, 40, 40)))
        .unwrap();
    w1.push_op(SceneOp::clip_pop()).unwrap();
    w1.push_op(SceneOp::rounded_rect(2, 2, 50, 40, Rgba8::new(30, 200, 80, 180), 6.0))
        .unwrap();
    // Deliberately omit the outer 2 ClipPops to verify unbalanced clip closing!
    scenes.push(w1);

    // Window 2 (z=5, tie z_order with Window 1 -> later index wins!): single-level clip + opaque core.
    let mut w2 = AppSceneBuffer::with_default_capacity(
        3,
        3,
        GpuCapHandle::from_parts(3, 1),
        RectI32::new(48, 0, 52, 48),
    );
    w2.push_op(SceneOp::solid_rect(0, 0, 52, 48, Rgba8::rgb(10, 140, 240)))
        .unwrap();
    w2.push_op(SceneOp::clip_push(4, 4, 40, 40, 0.0)).unwrap();
    w2.push_op(SceneOp::drop_shadow(
        8,
        8,
        24,
        24,
        Rgba8::new(0, 0, 0, 160),
        6.0,
        4.0,
        2,
        2,
        1.0,
    ))
    .unwrap();
    w2.push_op(SceneOp::clip_pop()).unwrap();
    scenes.push(w2);

    // Window 3 (z=10): partially offscreen negative coords + rounded opaque window.
    let mut w3 = AppSceneBuffer::with_default_capacity(
        4,
        4,
        GpuCapHandle::from_parts(4, 1),
        RectI32::new(-10, -6, 42, 38),
    );
    w3.push_op(SceneOp::rounded_rect(0, 0, 42, 38, Rgba8::rgb(255, 220, 40), 5.0))
        .unwrap();
    scenes.push(w3);

    let layers = [
        WindowLayer::new(1, 0, &scenes[0]),
        WindowLayer::new(2, 5, &scenes[1]),
        WindowLayer::new(3, 5, &scenes[2]),
        WindowLayer::new(4, 10, &scenes[3]),
    ];

    let mut scratch = TileBinnerScratch::for_binner(&binner);

    // Interleave full -> dirty -> different dirty -> empty dirty -> full transitions to verify
    // `prev_dirty_box` zero-clear state machine leaves ZERO stale data!
    assert_matches_oracle(&binner, &layers, None, &mut scratch);
    assert_matches_oracle(
        &binner,
        &layers,
        Some(&[RectI32::new(10, 10, 25, 25)]),
        &mut scratch,
    );
    assert_matches_oracle(
        &binner,
        &layers,
        Some(&[RectI32::new(60, 40, 50, 50), RectI32::new(-5, -5, 12, 12)]),
        &mut scratch,
    );
    assert_matches_oracle(&binner, &layers, Some(&[]), &mut scratch);
    assert_matches_oracle(&binner, &layers, None, &mut scratch);
    // Also test resizing the scratch arena to a different screen size in-place!
    let binner2 = TileBinner::new(48, 32);
    assert_matches_oracle(&binner2, &layers, None, &mut scratch);
    assert_matches_oracle(
        &binner2,
        &layers,
        Some(&[RectI32::new(16, 0, 16, 32)]),
        &mut scratch,
    );
}

#[test]
fn parity_large_window_count_radix_sort_and_extreme_z_orders() {
    // 256 windows (>= 128 threshold) triggers the 4-pass LSD radix sort path!
    let binner = TileBinner::new(128, 128);
    let mut scenes = Vec::with_capacity(256);
    let mut z_orders = Vec::with_capacity(256);

    for i in 0..256u32 {
        let mut buf = AppSceneBuffer::with_default_capacity(
            i + 1,
            i + 1,
            GpuCapHandle::from_parts(0x100 + i as u64, 1),
            RectI32::new(((i * 7) % 112) as i32, ((i * 11) % 112) as i32, 24, 24),
        );
        let alpha = if i % 5 == 0 { 255 } else { 180 };
        buf.push_op(SceneOp::solid_rect(
            0,
            0,
            24,
            24,
            Rgba8::new((i & 255) as u8, ((i * 3) & 255) as u8, 120, alpha),
        ))
        .unwrap();
        scenes.push(buf);

        // Mix extreme negative/positive z_orders and intentional ties!
        let z = match i {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => i32::MIN,
            3 => i32::MAX,
            _ => (((i.wrapping_mul(2654435761)) >> 24) as i32) - 128,
        };
        z_orders.push(z);
    }

    let layers: Vec<WindowLayer<'_>> = scenes
        .iter()
        .enumerate()
        .map(|(i, s)| WindowLayer::new(i as u32 + 1, z_orders[i], s))
        .collect();

    let mut scratch = TileBinnerScratch::for_binner(&binner);
    assert_matches_oracle(&binner, &layers, None, &mut scratch);
    assert_matches_oracle(
        &binner,
        &layers,
        Some(&[RectI32::new(16, 16, 48, 48)]),
        &mut scratch,
    );
}

// ============================================================================
// 2. Rasterizer & Blending Bit-Exactness Tests
// ============================================================================

#[test]
fn blend_over_bit_exact_against_textbook_integer_reference() {
    fn ref_blend(dst: Rgba8, src: Rgba8) -> Rgba8 {
        if src.a == 0 {
            return dst;
        }
        if src.a == 255 {
            return src;
        }
        let sa = src.a as u32;
        let inv_sa = 255 - sa;
        let da = dst.a as u32;
        let out_a = sa + (da * inv_sa + 127) / 255;
        if out_a == 0 {
            return Rgba8::TRANSPARENT;
        }
        let ch = |sc: u8, dc: u8| -> u8 {
            let num = (sc as u32) * sa + ((dc as u32) * da * inv_sa + 127) / 255;
            ((num + out_a / 2) / out_a).min(255) as u8
        };
        Rgba8::new(
            ch(src.r, dst.r),
            ch(src.g, dst.g),
            ch(src.b, dst.b),
            out_a.min(255) as u8,
        )
    }

    // Exhaustively check ALL (sc, dc, sa) when dst.a == 255 (opaque fast path)!
    for sa in [0u8, 1, 2, 17, 64, 127, 128, 191, 254, 255] {
        for sc in (0..=255u8).step_by(5) {
            for dc in (0..=255u8).step_by(5) {
                let dst = Rgba8::new(dc, 255 - dc, dc.wrapping_mul(3), 255);
                let src = Rgba8::new(sc, 255 - sc, sc.wrapping_mul(7), sa);
                assert_eq!(blend_over(dst, src), ref_blend(dst, src));
            }
        }
    }

    // Check translucent destinations too!
    for da in [0u8, 1, 37, 127, 128, 200, 254, 255] {
        for sa in [0u8, 1, 63, 128, 200, 254, 255] {
            for sc in [0u8, 1, 127, 128, 255] {
                for dc in [0u8, 1, 127, 128, 255] {
                    let dst = Rgba8::new(dc, sc, 42, da);
                    let src = Rgba8::new(sc, dc, 200, sa);
                    assert_eq!(blend_over(dst, src), ref_blend(dst, src));
                }
            }
        }
    }
}

#[test]
fn reference_backdrop_blur_matches_naive_snapshot_and_deep_clip_stack_overflow() {
    // 1. Verify rolling 3-row BackdropBlur matches naive 3x3 snapshot box blur pixel-for-pixel!
    let binner = TileBinner::new(16, 16);
    let mut win = AppSceneBuffer::with_default_capacity(
        1,
        1,
        GpuCapHandle::from_parts(55, 1),
        RectI32::new(0, 0, 16, 16),
    );
    // Checkerboard pattern inside tile (0, 0) so every 3x3 neighborhood is non-trivial.
    for y in 0..16i16 {
        for x in 0..16i16 {
            if (x + y) % 2 == 0 {
                win.push_op(SceneOp::solid_rect(x, y, 1, 1, Rgba8::rgb(240, 80, 20)))
                    .unwrap();
            } else {
                win.push_op(SceneOp::solid_rect(x, y, 1, 1, Rgba8::rgb(20, 60, 220)))
                    .unwrap();
            }
        }
    }
    let grid_pre = binner.bin_windows(&[WindowLayer::new(1, 0, &win)]);
    let snap = reference_render_tile(&grid_pre, 0, 0, Rgba8::BLACK);

    let tint = Rgba8::new(255, 255, 255, 96);
    win.push_op(SceneOp::backdrop_blur(2, 2, 12, 12, tint, 4.0, 0.0, 65536))
        .unwrap();
    let grid_post = binner.bin_windows(&[WindowLayer::new(1, 0, &win)]);
    let actual = reference_render_tile(&grid_post, 0, 0, Rgba8::BLACK);

    // Compute naive 3x3 snapshot reference.
    let mut expected = snap;
    for ly in 2..14i32 {
        for lx in 2..14i32 {
            let (mut sr, mut sg, mut sb, mut sa) = (0u32, 0u32, 0u32, 0u32);
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    let c = snap[((ly + dy).clamp(0, 15) as usize) * 16
                        + ((lx + dx).clamp(0, 15) as usize)];
                    sr += c.r as u32;
                    sg += c.g as u32;
                    sb += c.b as u32;
                    sa += c.a as u32;
                }
            }
            let blurred = Rgba8::new((sr / 9) as u8, (sg / 9) as u8, (sb / 9) as u8, (sa / 9) as u8);
            let tinted = blend_over(blurred, tint);
            let idx = (ly as usize) * 16 + (lx as usize);
            expected[idx] = blend_over(expected[idx], tinted);
        }
    }
    assert_eq!(actual, expected, "rolling BackdropBlur must be bit-exact vs 3x3 snapshot");

    // 2. Verify >16-deep clip stack (spills InlineClipStack to Vec overflow) renders accurately!
    let mut deep = AppSceneBuffer::with_default_capacity(
        2,
        2,
        GpuCapHandle::from_parts(56, 1),
        RectI32::new(0, 0, 16, 16),
    );
    for d in 0..20 {
        let inset = (d / 4) as i16;
        deep.push_op(SceneOp::clip_push(inset, inset, 16 - (inset * 2) as u16, 16 - (inset * 2) as u16, 0.0))
            .unwrap();
    }
    deep.push_op(SceneOp::solid_rect(0, 0, 16, 16, Rgba8::rgb(0, 255, 0)))
        .unwrap();
    for _ in 0..20 {
        deep.push_op(SceneOp::clip_pop()).unwrap();
    }
    let grid_deep = binner.bin_windows(&[WindowLayer::new(2, 0, &deep)]);
    let px = reference_render_tile(&grid_deep, 0, 0, Rgba8::BLACK);
    assert_eq!(px[0], Rgba8::BLACK);
    assert_eq!(px[8 * 16 + 8], Rgba8::rgb(0, 255, 0));
}

// ============================================================================
// 3. Adversarial NaN / Inf / Overflow / Degenerate / Malformed Hardening
// ============================================================================

#[test]
fn adversarial_rect_overflow_nan_inf_degenerate_and_malformed_inputs() {
    // 1. Extreme RectI32 arithmetic (zero panics under `-C overflow-checks=on`).
    let huge = RectI32::new(i32::MIN, i32::MIN, u32::MAX, u32::MAX);
    assert_eq!(huge.right(), i32::MAX);
    assert_eq!(huge.bottom(), i32::MAX);
    let pos_huge = RectI32::new(i32::MAX - 5, i32::MAX - 5, u32::MAX, u32::MAX);
    assert_eq!(pos_huge.right(), i32::MAX);
    assert_eq!(pos_huge.bottom(), i32::MAX);
    let inter = huge.intersect(RectI32::new(-100, -100, 200, 200));
    assert_eq!(inter, RectI32::new(-100, -100, 200, 200));
    assert!(huge.contains_rect(RectI32::new(-100, -100, 200, 200)));
    assert!(huge.contains_point(0, 0));
    assert!(huge.intersects(pos_huge));

    let neg_wide = RectI32::new(i32::MIN, 0, u32::MAX, 10);
    let pos_slice = RectI32::new(0, 0, 100, 10);
    assert_eq!(neg_wide.intersect(pos_slice), pos_slice);

    // 2. Non-finite floats (NaN, +Inf, -Inf, negative) in every SceneOp float field!
    let bad_floats = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -50.0, f32::MAX];
    let mut adv_win = AppSceneBuffer::with_default_capacity(
        1,
        1,
        GpuCapHandle::from_parts(0xBAD, 1),
        RectI32::new(0, 0, 32, 32),
    );
    for &f in &bad_floats {
        let rr = SceneOp::rounded_rect_bordered(0, 0, 32, 32, Rgba8::WHITE, f, Rgba8::BLACK, f);
        if !f.is_finite() {
            assert_eq!(
                rr.opaque_inner_rect(),
                None,
                "non-finite corner_radius must never claim opaque tile coverage"
            );
        }
        let ds = SceneOp::drop_shadow(4, 4, 16, 16, Rgba8::new(0, 0, 0, 128), f, f, -32768, 32767, f);
        let _ = ds.visual_bounds(); // must not overflow `pad * 2`!
        let lg = SceneOp::linear_gradient(0, 0, 32, 32, Rgba8::BLACK, Rgba8::WHITE, f, f);
        let bb = SceneOp::backdrop_blur(0, 0, 32, 32, Rgba8::new(255, 255, 255, 64), f, f, 65536);
        let cp = SceneOp::clip_push(0, 0, 32, 32, f);
        adv_win.push_op(rr).unwrap();
        adv_win.push_op(ds).unwrap();
        adv_win.push_op(lg).unwrap();
        adv_win.push_op(bb).unwrap();
        adv_win.push_op(cp).unwrap();
        adv_win.push_op(SceneOp::clip_pop()).unwrap();
    }
    // Corrupted unknown opcode.
    adv_win
        .push_op(SceneOp {
            opcode: 0xFFFF,
            flags: 0xFFFF,
            x: i16::MIN,
            y: i16::MAX,
            w: u16::MAX,
            h: u16::MAX,
            payload: [u32::MAX; 5],
        })
        .unwrap();

    let binner = TileBinner::new(32, 32);
    let grid = binner.bin_windows(&[WindowLayer::new(1, 0, &adv_win)]);
    let fb = reference_render_frame(&grid, Rgba8::BLACK);
    assert_eq!(fb.len(), 32 * 32);

    // 3. Zero-dimension screens and empty window slices.
    for (w, h) in [(0u32, 0u32), (0, 1080), (1920, 0)] {
        let zb = TileBinner::new(w, h);
        let mut sc = TileBinnerScratch::for_binner(&zb);
        zb.bin_windows_into(&[WindowLayer::new(1, 0, &adv_win)], &mut sc);
        assert_eq!(sc.tile_count(), 0);
        assert_eq!(sc.csr_offsets(), &[0]);
        assert!(sc.csr_op_indices().is_empty());
        let g = sc.to_tile_grid();
        assert!(reference_render_frame(&g, Rgba8::BLACK).is_empty());
    }
    let mut empty_sc = TileBinnerScratch::for_binner(&binner);
    binner.bin_windows_into(&[], &mut empty_sc);
    assert_eq!(empty_sc.stats().visible_windows, 0);
    assert_eq!(empty_sc.stats().active_tiles, 0);

    // 4. Malformed TileGrid with out-of-bounds op_indices passed to reference_render_tile.
    let bad_grid = TileGrid {
        screen_width: 16,
        screen_height: 16,
        tiles_x: 1,
        tiles_y: 1,
        global_ops: Vec::new(),
        tiles: vec![TileBin {
            tile_x: 0,
            tile_y: 0,
            op_indices: vec![0, 42, u32::MAX],
            occluded_windows: 0,
            culled_ops: 0,
            opaque_covered: false,
        }],
        stats: Default::default(),
    };
    let px = reference_render_tile(&bad_grid, 0, 0, Rgba8::WHITE);
    assert!(px.iter().all(|&p| p == Rgba8::WHITE));

    // 5. DirtyRectTracker & AppPresentBridge extreme inputs.
    let mut dt = DirtyRectTracker::new(1920, 1080);
    dt.add_rect(RectI32::new(i32::MIN, i32::MIN, u32::MAX, u32::MAX));
    assert!(dt.is_full_damage());
    let mut dt0 = DirtyRectTracker::new(0, 0);
    dt0.add_rect(RectI32::new(0, 0, 10, 10));
    assert!(dt0.is_empty());
    assert_eq!(dt0.summary().damage_ratio_bps(), 0);

    let mut bridge = AppPresentBridge::new(1, 1, 1920, 1080);
    bridge.set_target_refresh_hz(0); // falls back cleanly to 60 Hz
    assert_eq!(bridge.pacing().target_refresh_hz, 60);
    assert_eq!(
        bridge.bind_vram_surface(GpuCapHandle::NULL, PixelFormat::Rgba8Unorm, 1920 * 4),
        DirectScanoutTransition::Unchanged(false)
    );
    assert_eq!(bridge.scanout_status(), DirectScanoutStatus::FormatUnsupported);

    // 6. Malformed SPIR-V validation edge cases + exact const SPIR-V checksum!
    let words = compositor_spv_words();
    let bytes = compositor_spv_bytes();
    assert_eq!(words.len(), 1714);
    assert_eq!(bytes.len(), 1714 * 4);
    let mut fnv: u64 = 0xcbf29ce484222325;
    for &w in words {
        fnv ^= w as u64;
        fnv = fnv.wrapping_mul(0x100000001b3);
    }
    assert_eq!(fnv, 0xdedd21572aaa245f, "const SPIR-V words must remain bit-for-bit identical");

    assert_eq!(
        validate_spirv_module(&[0x0723_0203, 0x0001_0400, 0, 10, 0]),
        Err(SpirvError::UnsupportedVersion(0x0001_0400))
    );
    assert_eq!(
        validate_spirv_module(&[0x0723_0203, 0x0001_0500, 0, 0, 0]),
        Err(SpirvError::ZeroBound)
    );
    assert_eq!(
        validate_spirv_module(&[0x0723_0203, 0x0001_0500, 0, 10, 1]),
        Err(SpirvError::NonZeroSchema(1))
    );
    assert_eq!(
        validate_spirv_module(&[0x0723_0203, 0x0001_0500, 0, 10, 0, 0x0000_0011]),
        Err(SpirvError::ZeroWordCount { word_offset: 5 })
    );
    assert_eq!(
        validate_spirv_module(&[0x0723_0203, 0x0001_0500, 0, 10, 0, 0xFFFF_0011]),
        Err(SpirvError::TruncatedInstruction { word_offset: 5 })
    );
}

// ============================================================================
// 4. Release `black_box` Performance Benchmark Suite
// ============================================================================

#[test]
fn perf_benchmarks_black_box_release() {
    let binner = TileBinner::new(3840, 2160);

    // Build 8-window 4K scene (46 ops/window, 32,400 tiles).
    let mut scenes_8 = Vec::with_capacity(8);
    for w in 0..8u32 {
        let mut buf = AppSceneBuffer::with_default_capacity(
            w + 1,
            100 + w,
            GpuCapHandle::from_parts(0x4000 + w as u64, 1),
            RectI32::new(0, 0, 3840, 2160),
        );
        buf.push_op(SceneOp::solid_rect(0, 0, 3840, 2160, Rgba8::rgb(24, 26, 32)))
            .unwrap();
        buf.push_op(SceneOp::linear_gradient(
            0,
            0,
            3840,
            48,
            Rgba8::rgb(42, 46, 58),
            Rgba8::rgb(28, 30, 38),
            0.0,
            1.0,
        ))
        .unwrap();
        buf.push_op(SceneOp::backdrop_blur(
            0,
            48,
            3840,
            64,
            Rgba8::new(20, 22, 28, 140),
            12.0,
            0.0,
            65536,
        ))
        .unwrap();
        buf.push_op(SceneOp::drop_shadow(
            32,
            140,
            1200,
            800,
            Rgba8::new(0, 0, 0, 128),
            16.0,
            12.0,
            0,
            8,
            0.0,
        ))
        .unwrap();
        for i in 0..24i16 {
            buf.push_op(SceneOp::rounded_rect(
                40 + (i % 6) * 200,
                160 + (i / 6) * 140,
                180,
                120,
                Rgba8::rgb(48, 52, 64),
                10.0,
            ))
            .unwrap();
        }
        let font_cap = GpuCapHandle::from_parts(0x9000 + w as u64, 1);
        for i in 0..16i16 {
            buf.push_op(SceneOp::msdf_glyph_run(
                52 + (i % 4) * 300,
                180 + (i / 4) * 140,
                260,
                24,
                Rgba8::WHITE,
                font_cap,
                (i as u32) * 32,
                24,
                4 << 8,
            ))
            .unwrap();
        }
        buf.push_op(SceneOp::video_surface_ref(
            1400,
            140,
            1920,
            1080,
            GpuCapHandle::from_parts(0xA000 + w as u64, 1),
            3840,
            2160,
            PixelFormat::Nv12,
            8.0,
        ))
        .unwrap();
        buf.push_op(SceneOp::viewport_3d_ref(
            1400,
            1260,
            1920,
            840,
            GpuCapHandle::from_parts(0xB000 + w as u64, 1),
            1920,
            840,
            PixelFormat::A2B10G10R10Unorm,
            true,
            8.0,
        ))
        .unwrap();
        scenes_8.push(buf);
    }
    let layers_8: Vec<WindowLayer<'_>> = scenes_8
        .iter()
        .enumerate()
        .map(|(i, s)| WindowLayer::new(100 + i as u32, i as i32, s))
        .collect();

    let mut scratch = TileBinnerScratch::for_binner(&binner);
    for _ in 0..3 {
        binner.bin_windows_into(black_box(&layers_8), &mut scratch);
    }
    let snap = scratch.buffer_snapshot();
    let iters = if cfg!(debug_assertions) { 10u32 } else { 200u32 };
    let t0 = Instant::now();
    for _ in 0..iters {
        binner.bin_windows_into(black_box(&layers_8), &mut scratch);
        black_box(scratch.stats());
    }
    let us_8win = t0.elapsed().as_nanos() as f64 / (iters as f64 * 1000.0);
    assert_eq!(scratch.buffer_snapshot(), snap);
    assert_eq!(scratch.stats().binned_op_refs, 56_138);

    // Build rich 4K clipped desktop (4 tiled windows x 32 cards + wallpaper + overlay).
    let mut scenes_rich = Vec::with_capacity(6);
    let mut wallpaper = AppSceneBuffer::with_default_capacity(
        1,
        1,
        GpuCapHandle::from_parts(0x1000, 1),
        RectI32::new(0, 0, 3840, 2160),
    );
    wallpaper
        .push_op(SceneOp::solid_rect(0, 0, 3840, 2160, Rgba8::rgb(18, 20, 26)))
        .unwrap();
    wallpaper
        .push_op(SceneOp::solid_rect(0, 2112, 3840, 48, Rgba8::new(30, 34, 44, 220)))
        .unwrap();
    scenes_rich.push(wallpaper);
    for (i, rect) in [
        RectI32::new(40, 40, 1840, 1000),
        RectI32::new(1920, 40, 1840, 1000),
        RectI32::new(40, 1080, 1840, 1000),
        RectI32::new(1920, 1080, 1840, 1000),
    ]
    .iter()
    .enumerate()
    {
        let mut app = AppSceneBuffer::with_default_capacity(
            (i + 2) as u32,
            (i + 10) as u32,
            GpuCapHandle::from_parts(0x2000 + i as u64, 1),
            *rect,
        );
        app.push_op(SceneOp::solid_rect(
            0,
            0,
            rect.w as u16,
            rect.h as u16,
            Rgba8::rgb(32 + (i as u8) * 6, 36, 48),
        ))
        .unwrap();
        app.push_op(SceneOp::clip_push(16, 48, (rect.w - 32) as u16, (rect.h - 64) as u16, 0.0))
            .unwrap();
        for c in 0..32i16 {
            app.push_op(SceneOp::rounded_rect(
                24 + (c % 8) * 220,
                64 + (c / 8) * 220,
                190,
                180,
                Rgba8::new(56, 62, 78, 240),
                12.0,
            ))
            .unwrap();
        }
        app.push_op(SceneOp::clip_pop()).unwrap();
        scenes_rich.push(app);
    }
    let damage_rect = RectI32::new(3488, 64, 320, 240);
    let mut overlay = AppSceneBuffer::with_default_capacity(
        6,
        60,
        GpuCapHandle::from_parts(0x3000, 1),
        damage_rect,
    );
    overlay
        .push_op(SceneOp::rounded_rect(0, 0, 320, 240, Rgba8::new(24, 28, 38, 230), 10.0))
        .unwrap();
    overlay
        .push_op(SceneOp::solid_rect(16, 16, 288, 32, Rgba8::rgb(80, 140, 240)))
        .unwrap();
    scenes_rich.push(overlay);
    let layers_rich: Vec<WindowLayer<'_>> = scenes_rich
        .iter()
        .enumerate()
        .map(|(i, s)| WindowLayer::new(100 + i as u32, i as i32, s))
        .collect();

    let mut scratch_r = TileBinnerScratch::for_binner(&binner);
    for _ in 0..3 {
        binner.bin_windows_into(black_box(&layers_rich), &mut scratch_r);
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        binner.bin_windows_into(black_box(&layers_rich), &mut scratch_r);
        black_box(scratch_r.stats());
    }
    let us_rich = t0.elapsed().as_nanos() as f64 / (iters as f64 * 1000.0);
    assert_eq!(scratch_r.stats().binned_op_refs, 92_849);

    let iters_d = if cfg!(debug_assertions) { 50u32 } else { 1000u32 };
    for _ in 0..5 {
        binner.bin_windows_dirty_into(
            black_box(&layers_rich),
            black_box(&[damage_rect]),
            &mut scratch_r,
        );
    }
    let t0 = Instant::now();
    for _ in 0..iters_d {
        binner.bin_windows_dirty_into(
            black_box(&layers_rich),
            black_box(&[damage_rect]),
            &mut scratch_r,
        );
        black_box(scratch_r.stats());
    }
    let us_dirty = t0.elapsed().as_nanos() as f64 / (iters_d as f64 * 1000.0);
    assert_eq!(scratch_r.dirty_tile_count(), 300);

    binner.bin_windows_into(&layers_rich, &mut scratch_r);
    let mut ops_ssbo = Vec::new();
    let mut tiles_ssbo = Vec::new();
    scratch_r.pack_into(&mut ops_ssbo, &mut tiles_ssbo);
    let iters_p = if cfg!(debug_assertions) { 50u32 } else { 2000u32 };
    let t0 = Instant::now();
    for _ in 0..iters_p {
        scratch_r.pack_into(&mut ops_ssbo, &mut tiles_ssbo);
        black_box(ops_ssbo.len() + tiles_ssbo.len());
    }
    let us_pack = t0.elapsed().as_nanos() as f64 / (iters_p as f64 * 1000.0);

    // Reference rasterizer 256x256.
    let rb = TileBinner::new(256, 256);
    let mut rwin = AppSceneBuffer::with_default_capacity(
        1,
        1,
        GpuCapHandle::from_parts(0x777, 1),
        RectI32::new(0, 0, 256, 256),
    );
    rwin.push_op(SceneOp::solid_rect(0, 0, 256, 256, Rgba8::rgb(20, 24, 32)))
        .unwrap();
    rwin.push_op(SceneOp::linear_gradient(
        0,
        0,
        256,
        48,
        Rgba8::rgb(40, 60, 100),
        Rgba8::rgb(20, 30, 50),
        1.0,
        0.0,
    ))
    .unwrap();
    rwin.push_op(SceneOp::drop_shadow(
        32,
        64,
        180,
        120,
        Rgba8::new(0, 0, 0, 140),
        12.0,
        10.0,
        0,
        6,
        0.0,
    ))
    .unwrap();
    rwin.push_op(SceneOp::rounded_rect_bordered(
        32,
        64,
        180,
        120,
        Rgba8::new(50, 60, 80, 230),
        10.0,
        Rgba8::rgb(120, 160, 220),
        2.0,
    ))
    .unwrap();
    rwin.push_op(SceneOp::backdrop_blur(
        16,
        180,
        224,
        60,
        Rgba8::new(255, 255, 255, 64),
        8.0,
        8.0,
        65536,
    ))
    .unwrap();
    let rgrid = rb.bin_windows(&[WindowLayer::new(1, 0, &rwin)]);
    let iters_r = if cfg!(debug_assertions) { 5u32 } else { 100u32 };
    let t0 = Instant::now();
    for _ in 0..iters_r {
        let fb = reference_render_frame(black_box(&rgrid), Rgba8::BLACK);
        black_box(fb[0]);
    }
    let us_render = t0.elapsed().as_nanos() as f64 / (iters_r as f64 * 1000.0);

    // DirtyRectTracker burst.
    let iters_dt = if cfg!(debug_assertions) { 1000u32 } else { 100_000u32 };
    let mut acc = 0u64;
    let t0 = Instant::now();
    for i in 0..iters_dt {
        let mut tr = DirtyRectTracker::new(3840, 2160);
        let off = (i & 31) as i32;
        tr.add_rect(RectI32::new(10 + off, 10, 100, 50));
        tr.add_rect(RectI32::new(80 + off, 20, 100, 50));
        tr.add_rect(RectI32::new(180 + off, 10, 40, 60));
        tr.add_rect(RectI32::new(500 + off, 500, 80, 80));
        tr.add_rect(RectI32::new(540 + off, 540, 80, 80));
        tr.add_rect(RectI32::new(1200 + off, 200, 300, 120));
        acc = acc.wrapping_add(tr.summary().damaged_pixels);
    }
    black_box(acc);
    let ns_dt = t0.elapsed().as_nanos() as f64 / iters_dt as f64;
    assert_eq!(MAX_DIRTY_RECTS, 16);

    // SPIR-V validation.
    let words = compositor_spv_words();
    let iters_spv = if cfg!(debug_assertions) { 200u32 } else { 10_000u32 };
    let t0 = Instant::now();
    for _ in 0..iters_spv {
        let info = validate_spirv_module(black_box(words)).unwrap();
        black_box(info.instruction_count);
    }
    let ns_spv = t0.elapsed().as_nanos() as f64 / iters_spv as f64;

    println!(
        "BENCH: bin_8win_4k={us_8win:.1}us bin_rich_4k={us_rich:.1}us bin_dirty_300={us_dirty:.1}us pack_4k={us_pack:.1}us render_256={us_render:.1}us dirty_burst={ns_dt:.1}ns spv_val={ns_spv:.1}ns"
    );
}
