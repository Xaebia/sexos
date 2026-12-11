// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for `sex-scene-gpu`:
//! - 32-byte GPU-aligned `SceneOp` primitives & `AppSceneBuffer`
//! - 8-window 4K 360 Hz bandwidth reduction (<16 KB ops vs ~265 MB/frame Wayland)
//! - 16×16 tile binning & front-to-back opaque occlusion culling
//! - Valid SPIR-V 1.5 `GLCompute` (`LocalSize 16 16 1`) module emission
//! - Pixel-exact software reference rasterizer (blending, rounded corners, clipping, occlusion)

use core::mem::{align_of, size_of};

use sex_scene_gpu::compositor_spv::blend_over;
use sex_scene_gpu::{
    compositor_spv_bytes, compositor_spv_words, emit_compositor_spv_bytes,
    emit_compositor_spv_bytes_into, emit_compositor_spv_into, emit_compositor_spv_words,
    reference_render_frame, reference_render_tile, validate_spirv_module, AppSceneBuffer,
    AppSceneHeader, GpuCapHandle, PixelFormat, RectI32, Rgba8, SceneError, SceneOp, SceneOpKind,
    SpirvError, TileBinner, TileBinnerScratch, WindowLayer, MAX_SCENE_BUFFER_BYTES,
    MIN_SCENE_BUFFER_BYTES, REFRESH_RATE_360HZ, SCENE_OP_SIZE, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};

#[test]
fn scene_op_layout_and_all_primitives() {
    assert_eq!(size_of::<SceneOp>(), 32);
    assert_eq!(align_of::<SceneOp>(), 32);
    assert_eq!(SCENE_OP_SIZE, 32);
    assert_eq!(size_of::<AppSceneHeader>(), 64);

    let nvdec_cap = GpuCapHandle::from_parts(0x1234_5678_9ABC, 7);
    assert!(nvdec_cap.is_valid());
    assert_eq!(nvdec_cap.capability_id(), 0x1234_5678_9ABC);
    assert_eq!(nvdec_cap.generation(), 7);

    let vk_cap = GpuCapHandle::from_parts(0xDEAD_BEEF_CAFE, 42);
    let font_cap = GpuCapHandle::from_parts(0x0000_F00D_1234, 3);

    let ops = [
        SceneOp::solid_rect(0, 0, 100, 50, Rgba8::rgb(10, 20, 30)),
        SceneOp::rounded_rect(10, 10, 80, 40, Rgba8::new(200, 100, 50, 255), 8.0),
        SceneOp::linear_gradient(
            0,
            0,
            200,
            40,
            Rgba8::rgb(0, 0, 0),
            Rgba8::rgb(255, 255, 255),
            1.0,
            0.0,
        ),
        SceneOp::msdf_glyph_run(12, 12, 120, 24, Rgba8::WHITE, font_cap, 64, 18, 4 << 8),
        SceneOp::drop_shadow(
            20,
            20,
            200,
            100,
            Rgba8::new(0, 0, 0, 160),
            12.0,
            8.0,
            0,
            6,
            2.0,
        ),
        SceneOp::backdrop_blur(0, 0, 300, 60, Rgba8::new(24, 24, 32, 120), 16.0, 12.0, 65536),
        SceneOp::video_surface_ref(0, 0, 1920, 1080, nvdec_cap, 3840, 2160, PixelFormat::Nv12, 0.0),
        SceneOp::viewport_3d_ref(
            0,
            0,
            1280,
            720,
            vk_cap,
            1280,
            720,
            PixelFormat::A2B10G10R10Unorm,
            true,
            4.0,
        ),
        SceneOp::clip_push(4, 4, 92, 42, 6.0),
        SceneOp::clip_pop(),
    ];

    let expected_kinds = [
        SceneOpKind::SolidRect,
        SceneOpKind::RoundedRect,
        SceneOpKind::LinearGradient,
        SceneOpKind::MsdfGlyphRun,
        SceneOpKind::DropShadow,
        SceneOpKind::BackdropBlur,
        SceneOpKind::VideoSurfaceRef,
        SceneOpKind::Viewport3dRef,
        SceneOpKind::ClipPush,
        SceneOpKind::ClipPop,
    ];

    for (op, expected) in ops.iter().zip(expected_kinds.iter()) {
        assert_eq!(op.kind(), Some(*expected));
        let words = op.to_words();
        assert_eq!(words[0] & 0xFFFF, *expected as u32);
    }

    assert_eq!(ops[3].gpu_cap_handle(), Some(font_cap));
    assert_eq!(ops[6].gpu_cap_handle(), Some(nvdec_cap));
    assert_eq!(ops[7].gpu_cap_handle(), Some(vk_cap));
    assert!(ops[0].is_opaque());
    assert!(ops[6].is_opaque());
    assert!(ops[7].is_opaque());
    assert!(!ops[4].is_opaque());
}

#[test]
fn app_scene_buffer_capacity_and_scroll_resize_delta() {
    let cap = GpuCapHandle::from_parts(0x1001, 1);
    let bounds = RectI32::new(0, 0, 1920, 1080);

    // Reject capacities outside [4 KiB, 64 KiB] or unaligned.
    assert_eq!(
        AppSceneBuffer::new(1, 1, cap, bounds, 2048).unwrap_err(),
        SceneError::InvalidCapacity {
            requested_bytes: 2048
        }
    );
    assert_eq!(
        AppSceneBuffer::new(1, 1, cap, bounds, MAX_SCENE_BUFFER_BYTES + 32).unwrap_err(),
        SceneError::InvalidCapacity {
            requested_bytes: MAX_SCENE_BUFFER_BYTES + 32
        }
    );
    assert_eq!(
        AppSceneBuffer::new(1, 1, cap, bounds, MIN_SCENE_BUFFER_BYTES + 1).unwrap_err(),
        SceneError::InvalidCapacity {
            requested_bytes: MIN_SCENE_BUFFER_BYTES + 1
        }
    );

    // 4 KiB buffer holds exactly 128 ops.
    let mut buf = AppSceneBuffer::new(1, 10, cap, bounds, MIN_SCENE_BUFFER_BYTES).unwrap();
    assert_eq!(buf.capacity_bytes(), 4096);
    for i in 0..128u16 {
        buf.push_op(SceneOp::solid_rect(i as i16, 0, 10, 10, Rgba8::WHITE))
            .unwrap();
    }
    assert_eq!(
        buf.push_op(SceneOp::solid_rect(0, 0, 10, 10, Rgba8::WHITE)),
        Err(SceneError::BufferFull { capacity_ops: 128 })
    );
    assert_eq!(buf.ops_byte_size(), 4096);

    // Move and scroll only dirty the 64-byte header (zero bitmap bandwidth).
    buf.mark_presented();
    assert_eq!(buf.dirty_bytes(), 0);
    let gen_before = buf.header().generation;

    buf.set_scroll_offset(0, 240);
    assert_eq!(buf.dirty_bytes(), 64);
    assert_eq!(buf.scroll_offset(), (0, 240));
    assert_eq!(buf.header().generation, gen_before + 1);

    buf.set_window_bounds(RectI32::new(120, 80, 2560, 1440));
    assert_eq!(buf.dirty_bytes(), 64);
    assert_eq!(buf.window_bounds(), RectI32::new(120, 80, 2560, 1440));
    assert_eq!(buf.header().generation, gen_before + 2);
}

#[test]
fn eight_window_4k_360hz_bandwidth_reduction() {
    // Verify 1080p and 4K tile grid dimensions.
    let binner_1080p = TileBinner::new(1920, 1080);
    assert_eq!((binner_1080p.tiles_x(), binner_1080p.tiles_y()), (120, 68));

    let binner_4k = TileBinner::new(3840, 2160);
    assert_eq!((binner_4k.tiles_x(), binner_4k.tiles_y()), (240, 135));
    assert_eq!(binner_4k.tile_count(), 32_400);

    // Construct an 8-window 4K desktop scene (each window rich with UI ops + zero-copy media/3D).
    let mut scenes = Vec::with_capacity(8);
    for w in 0..8u32 {
        let cap = GpuCapHandle::from_parts(0x4000 + w as u64, 1);
        let mut buf = AppSceneBuffer::with_default_capacity(
            w + 1,
            100 + w,
            cap,
            RectI32::new(0, 0, 3840, 2160),
        );

        // Background + titlebar gradient + frosted toolbar + drop shadow.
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

        // 24 UI cards / buttons + 16 MSDF text glyph runs + zero-copy NVDEC & Vulkan viewports.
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

        scenes.push(buf);
    }

    let layers: Vec<WindowLayer<'_>> = scenes
        .iter()
        .enumerate()
        .map(|(i, s)| WindowLayer::new(100 + i as u32, i as i32, s))
        .collect();

    let cmp = binner_4k.compare_bandwidth(&layers, REFRESH_RATE_360HZ, 1);

    // 8 windows * 46 ops * 32 bytes = 11,776 bytes (< 16 KB!).
    assert!(
        cmp.sexos_scene_ops_bytes < 16 * 1024,
        "8-window 4K scene ops must fit in <16 KB, got {} bytes",
        cmp.sexos_scene_ops_bytes
    );
    // 8 * 3840 * 2160 * 4 = 265,420,800 bytes/frame (> 264 MB/frame!).
    assert_eq!(cmp.wayland_bytes_per_frame, 8 * 3840 * 2160 * 4);
    assert!(cmp.wayland_bytes_per_frame > 264_000_000);
    // >16,000x full-scene reduction and >10,000x move/scroll reduction!
    assert!(
        cmp.scene_reduction_factor > 10_000.0,
        "expected >10,000x scene reduction, got {:.1}x",
        cmp.scene_reduction_factor
    );
    assert!(
        cmp.move_scroll_reduction_factor > 10_000.0,
        "expected >10,000x move/scroll reduction, got {:.1}x",
        cmp.move_scroll_reduction_factor
    );
    assert!(cmp.wayland_gb_per_sec > 90.0);
    assert!(cmp.sexos_move_scroll_gb_per_sec < 0.001);

    // Binning this 8-window 4K frame should occlude all 7 background windows completely!
    let grid = binner_4k.bin_windows(&layers);
    assert_eq!(grid.stats.total_windows, 8);
    assert_eq!(grid.stats.visible_windows, 1);
    assert_eq!(grid.stats.fully_occluded_windows, 7);
    assert_eq!(grid.stats.opaque_covered_tiles, 32_400);
    assert_eq!(grid.stats.occluded_window_tile_skips, 7 * 32_400);
}

#[test]
fn opaque_front_to_back_occlusion_culling_partial_and_transparent() {
    let binner = TileBinner::new(64, 32); // 4x2 = 8 tiles

    // Background window covers full 64x32 screen.
    let mut bg = AppSceneBuffer::with_default_capacity(
        1,
        1,
        GpuCapHandle::from_parts(1, 1),
        RectI32::new(0, 0, 64, 32),
    );
    bg.push_op(SceneOp::solid_rect(0, 0, 64, 32, Rgba8::rgb(10, 20, 200)))
        .unwrap();

    // Front opaque window covers only the left half (32x32 = tiles x=0,1).
    let mut front_opaque = AppSceneBuffer::with_default_capacity(
        2,
        2,
        GpuCapHandle::from_parts(2, 1),
        RectI32::new(0, 0, 32, 32),
    );
    front_opaque
        .push_op(SceneOp::solid_rect(0, 0, 32, 32, Rgba8::rgb(200, 30, 40)))
        .unwrap();

    let grid = binner.bin_windows(&[
        WindowLayer::new(1, 0, &bg),
        WindowLayer::new(2, 10, &front_opaque),
    ]);

    assert_eq!(grid.stats.visible_windows, 2);
    assert_eq!(grid.stats.fully_occluded_windows, 0);
    // Left 4 tiles are opaquely covered by front_opaque, culling bg on those 4 tiles.
    assert_eq!(grid.stats.occluded_window_tile_skips, 4);
    for ty in 0..2 {
        for tx in 0..2 {
            let t = grid.tile(tx, ty).unwrap();
            assert!(t.opaque_covered);
            assert_eq!(t.occluded_windows, 1);
            assert_eq!(t.op_indices.len(), 1);
            assert_eq!(
                grid.global_ops[t.op_indices[0] as usize].primary_color(),
                Rgba8::rgb(200, 30, 40)
            );
        }
        for tx in 2..4 {
            let t = grid.tile(tx, ty).unwrap();
            assert!(t.opaque_covered);
            assert_eq!(t.occluded_windows, 0);
            assert_eq!(t.op_indices.len(), 1);
            assert_eq!(
                grid.global_ops[t.op_indices[0] as usize].primary_color(),
                Rgba8::rgb(10, 20, 200)
            );
        }
    }

    // Semi-transparent front window must NOT occlude the background window.
    let mut front_alpha = AppSceneBuffer::with_default_capacity(
        3,
        3,
        GpuCapHandle::from_parts(3, 1),
        RectI32::new(0, 0, 64, 32),
    );
    front_alpha
        .push_op(SceneOp::solid_rect(0, 0, 64, 32, Rgba8::new(255, 0, 0, 128)))
        .unwrap();

    let grid_alpha = binner.bin_windows(&[
        WindowLayer::new(1, 0, &bg),
        WindowLayer::new(3, 10, &front_alpha),
    ]);
    assert_eq!(grid_alpha.stats.occluded_window_tile_skips, 0);
    assert_eq!(grid_alpha.stats.fully_occluded_windows, 0);
    // Painter's order: bg (index 0) before front_alpha (index 1).
    let t0 = grid_alpha.tile(0, 0).unwrap();
    assert_eq!(t0.op_indices.len(), 2);
    assert_eq!(
        grid_alpha.global_ops[t0.op_indices[0] as usize].primary_color(),
        Rgba8::rgb(10, 20, 200)
    );
    assert_eq!(
        grid_alpha.global_ops[t0.op_indices[1] as usize].primary_color(),
        Rgba8::new(255, 0, 0, 128)
    );
}

#[test]
fn spirv_1_5_compositor_shader_valid_module() {
    let words = emit_compositor_spv_words();
    let bytes = emit_compositor_spv_bytes();

    assert_eq!(words[0], SPIRV_MAGIC);
    assert_eq!(words[1], SPIRV_VERSION_1_5);
    assert_eq!(bytes.len(), words.len() * 4);
    // Little-endian SPIR-V magic bytes: 0x07230203 -> [0x03, 0x02, 0x23, 0x07].
    assert_eq!(&bytes[0..4], &[0x03, 0x02, 0x23, 0x07]);

    let info = validate_spirv_module(&words).expect("emitted SPIR-V 1.5 module must validate");
    assert_eq!(info.version_major, 1);
    assert_eq!(info.version_minor, 5);
    assert_eq!(info.entry_point_name, "main");
    assert_eq!(info.local_size, [16, 16, 1]);
    assert!(info.id_bound > 40);
    assert!(info.instruction_count > 60);

    // Negative validator checks.
    assert_eq!(
        validate_spirv_module(&[0xDEAD_BEEF, SPIRV_VERSION_1_5, 0, 10, 0]),
        Err(SpirvError::BadMagic(0xDEAD_BEEF))
    );
    assert_eq!(validate_spirv_module(&[SPIRV_MAGIC]), Err(SpirvError::TooShort));

    // Cached static accessors must return the exact same backing slice (zero rebuild / zero alloc).
    let cached_words_a = compositor_spv_words();
    let cached_words_b = compositor_spv_words();
    assert_eq!(cached_words_a.as_ptr(), cached_words_b.as_ptr());
    assert_eq!(cached_words_a, words.as_slice());

    let cached_bytes_a = compositor_spv_bytes();
    let cached_bytes_b = compositor_spv_bytes();
    assert_eq!(cached_bytes_a.as_ptr(), cached_bytes_b.as_ptr());
    assert_eq!(cached_bytes_a, bytes.as_slice());

    // Reusable buffer emitters must not reallocate after warmup.
    let mut words_buf = Vec::new();
    let mut bytes_buf = Vec::new();
    emit_compositor_spv_into(&mut words_buf);
    emit_compositor_spv_bytes_into(&mut bytes_buf);
    let words_ptr_cap = (words_buf.as_ptr() as usize, words_buf.capacity());
    let bytes_ptr_cap = (bytes_buf.as_ptr() as usize, bytes_buf.capacity());
    for _ in 0..4 {
        emit_compositor_spv_into(&mut words_buf);
        emit_compositor_spv_bytes_into(&mut bytes_buf);
        assert_eq!(words_buf.as_slice(), cached_words_a);
        assert_eq!(bytes_buf.as_slice(), cached_bytes_a);
        assert_eq!((words_buf.as_ptr() as usize, words_buf.capacity()), words_ptr_cap);
        assert_eq!((bytes_buf.as_ptr() as usize, bytes_buf.capacity()), bytes_ptr_cap);
    }
}

#[test]
fn reference_render_tile_pixel_exact_blending_and_occlusion_equivalence() {
    let binner = TileBinner::new(16, 16);
    let clear = Rgba8::rgb(0, 0, 0);

    let mut bg = AppSceneBuffer::with_default_capacity(
        1,
        1,
        GpuCapHandle::from_parts(1, 1),
        RectI32::new(0, 0, 16, 16),
    );
    let blue = Rgba8::rgb(0, 0, 200);
    bg.push_op(SceneOp::solid_rect(0, 0, 16, 16, blue)).unwrap();

    let mut overlay = AppSceneBuffer::with_default_capacity(
        2,
        2,
        GpuCapHandle::from_parts(2, 1),
        RectI32::new(0, 0, 16, 16),
    );
    let half_red = Rgba8::new(200, 0, 0, 128);
    overlay
        .push_op(SceneOp::solid_rect(4, 4, 8, 8, half_red))
        .unwrap();

    let grid = binner.bin_windows(&[
        WindowLayer::new(1, 0, &bg),
        WindowLayer::new(2, 5, &overlay),
    ]);

    let pixels = reference_render_tile(&grid, 0, 0, clear);
    let expected_blend = blend_over(blue, half_red);

    for y in 0..16usize {
        for x in 0..16usize {
            let p = pixels[y * 16 + x];
            if (4..12).contains(&x) && (4..12).contains(&y) {
                assert_eq!(p, expected_blend, "blended pixel mismatch at ({x}, {y})");
            } else {
                assert_eq!(p, blue, "background pixel mismatch at ({x}, {y})");
            }
        }
    }

    // Add a full-tile opaque front window on top -> occluded render must equal front-only render!
    let mut cover = AppSceneBuffer::with_default_capacity(
        3,
        3,
        GpuCapHandle::from_parts(3, 1),
        RectI32::new(0, 0, 16, 16),
    );
    let green = Rgba8::rgb(12, 180, 64);
    cover
        .push_op(SceneOp::solid_rect(0, 0, 16, 16, green))
        .unwrap();

    let grid_occluded = binner.bin_windows(&[
        WindowLayer::new(1, 0, &bg),
        WindowLayer::new(2, 5, &overlay),
        WindowLayer::new(3, 10, &cover),
    ]);
    assert_eq!(grid_occluded.stats.fully_occluded_windows, 2);
    let pixels_occluded = reference_render_tile(&grid_occluded, 0, 0, clear);
    assert!(pixels_occluded.iter().all(|&p| p == green));
}

#[test]
fn reference_render_tile_rounded_corners_and_clipping() {
    let binner = TileBinner::new(16, 16);
    let clear = Rgba8::rgb(10, 10, 10);

    // 1. RoundedRect SDF verification.
    let mut win_round = AppSceneBuffer::with_default_capacity(
        1,
        1,
        GpuCapHandle::from_parts(10, 1),
        RectI32::new(0, 0, 16, 16),
    );
    let fill = Rgba8::rgb(240, 200, 40);
    win_round
        .push_op(SceneOp::rounded_rect(0, 0, 16, 16, fill, 6.0))
        .unwrap();

    let grid_round = binner.bin_windows(&[WindowLayer::new(1, 0, &win_round)]);
    let px_round = reference_render_tile(&grid_round, 0, 0, clear);

    // Corner pixel (0, 0) is strictly outside r=6 circle -> remains clear color.
    assert_eq!(px_round[0], clear);
    assert_eq!(px_round[15], clear);
    assert_eq!(px_round[15 * 16], clear);
    assert_eq!(px_round[15 * 16 + 15], clear);
    // Center pixel (8, 8) is strictly inside -> 100% fill color.
    assert_eq!(px_round[8 * 16 + 8], fill);
    // Corner arc pixels (1, 1) and (1, 2) lie on the r=6 SDF transition -> anti-aliased blend.
    let edge_outer = px_round[1 * 16 + 1];
    assert!(
        edge_outer.r > clear.r && edge_outer.r < fill.r,
        "expected AA corner blend at (1, 1), got {edge_outer:?}"
    );
    let edge_inner = px_round[2 * 16 + 1];
    assert!(
        edge_inner.r > edge_outer.r && edge_inner.r < fill.r,
        "expected stronger AA coverage at (1, 2), got {edge_inner:?}"
    );

    // 2. ClipPush / ClipPop verification.
    let mut win_clip = AppSceneBuffer::with_default_capacity(
        2,
        2,
        GpuCapHandle::from_parts(11, 1),
        RectI32::new(0, 0, 16, 16),
    );
    let red = Rgba8::rgb(255, 0, 0);
    let cyan = Rgba8::rgb(0, 220, 220);
    win_clip.push_op(SceneOp::clip_push(4, 4, 8, 8, 0.0)).unwrap();
    win_clip
        .push_op(SceneOp::solid_rect(0, 0, 16, 16, red))
        .unwrap();
    win_clip.push_op(SceneOp::clip_pop()).unwrap();
    // After ClipPop, draw a pixel at (0, 0) outside the old clip.
    win_clip
        .push_op(SceneOp::solid_rect(0, 0, 2, 2, cyan))
        .unwrap();

    let grid_clip = binner.bin_windows(&[WindowLayer::new(2, 0, &win_clip)]);
    let px_clip = reference_render_tile(&grid_clip, 0, 0, clear);

    assert_eq!(px_clip[0], cyan); // (0, 0) drawn after ClipPop
    assert_eq!(px_clip[3 * 16 + 3], clear); // (3, 3) clipped out of red rect
    assert_eq!(px_clip[4 * 16 + 4], red); // (4, 4) inside clip
    assert_eq!(px_clip[11 * 16 + 11], red); // (11, 11) inside clip
    assert_eq!(px_clip[12 * 16 + 12], clear); // (12, 12) outside clip
}

#[test]
fn reference_render_gradient_shadow_blur_and_zero_copy_ssbo_packing() {
    let binner = TileBinner::new(32, 16); // 2x1 tiles
    let clear = Rgba8::rgb(0, 0, 0);

    let mut win = AppSceneBuffer::with_default_capacity(
        1,
        1,
        GpuCapHandle::from_parts(99, 2),
        RectI32::new(0, 0, 32, 16),
    );
    // Left tile: horizontal linear gradient black -> white.
    win.push_op(SceneOp::linear_gradient(
        0,
        0,
        16,
        16,
        Rgba8::rgb(0, 0, 0),
        Rgba8::rgb(255, 255, 255),
        1.0,
        0.0,
    ))
    .unwrap();
    // Right tile: zero-copy NVDEC video surface + backdrop blur strip.
    let nvdec = GpuCapHandle::from_parts(0x55AA_1234, 9);
    win.push_op(SceneOp::video_surface_ref(
        16,
        0,
        16,
        16,
        nvdec,
        1920,
        1080,
        PixelFormat::Nv12,
        0.0,
    ))
    .unwrap();
    win.push_op(SceneOp::backdrop_blur(
        16,
        8,
        16,
        8,
        Rgba8::new(255, 255, 255, 80),
        4.0,
        0.0,
        65536,
    ))
    .unwrap();

    let grid = binner.bin_windows(&[WindowLayer::new(1, 0, &win)]);
    let fb = reference_render_frame(&grid, clear);
    assert_eq!(fb.len(), 32 * 16);

    // Gradient increases monotonically from x=0 to x=15.
    assert_eq!(fb[0], Rgba8::rgb(0, 0, 0));
    assert!(fb[15].r > fb[8].r && fb[8].r > fb[0].r);

    // Right tile top half is pure deterministic NVDEC surface; bottom half is lightened by backdrop blur tint.
    let top_nvdec = fb[2 * 32 + 20];
    let bot_blurred = fb[12 * 32 + 20];
    assert_ne!(top_nvdec, clear);
    assert!(bot_blurred.r >= top_nvdec.r);

    // Verify GPU SSBO packing consistency.
    let ops_words = grid.pack_ops_buffer();
    assert_eq!(ops_words.len(), grid.global_ops.len() * 8);
    let tile_words = grid.pack_tile_buffer();
    // 2 tiles => 4 header words + op index counts.
    let t0_off = tile_words[0] as usize;
    let t0_cnt = tile_words[1] as usize;
    let t1_off = tile_words[2] as usize;
    let t1_cnt = tile_words[3] as usize;
    assert_eq!(t0_off, 4);
    assert_eq!(t0_cnt, 1);
    assert_eq!(t1_off, 5);
    assert_eq!(t1_cnt, 2);
}

#[test]
fn gate_4k_zero_alloc_steady_state_binning() {
    let binner = TileBinner::new(3840, 2160);
    assert_eq!((binner.tiles_x(), binner.tiles_y()), (240, 135));
    assert_eq!(binner.tile_count(), 32_400);

    // Build a realistic multi-window 4K desktop scene:
    // - Window 0 (z=0): full-screen wallpaper + taskbar
    // - Window 1..4 (z=1..4): tiled app windows with cards, rounded corners, and clips
    // - Window 5 (z=10): small floating notification/dialog overlay (320x240)
    let mut scenes = Vec::with_capacity(6);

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
    scenes.push(wallpaper);

    let app_rects = [
        RectI32::new(40, 40, 1840, 1000),
        RectI32::new(1920, 40, 1840, 1000),
        RectI32::new(40, 1080, 1840, 1000),
        RectI32::new(1920, 1080, 1840, 1000),
    ];
    for (i, &rect) in app_rects.iter().enumerate() {
        let mut app = AppSceneBuffer::with_default_capacity(
            (i + 2) as u32,
            (i + 10) as u32,
            GpuCapHandle::from_parts(0x2000 + i as u64, 1),
            rect,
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
        for c in 0..8i16 {
            app.push_op(SceneOp::rounded_rect(
                24 + (c % 4) * 420,
                64 + (c / 4) * 420,
                380,
                360,
                Rgba8::new(56, 62, 78, 240),
                12.0,
            ))
            .unwrap();
        }
        app.push_op(SceneOp::clip_pop()).unwrap();
        scenes.push(app);
    }

    let damage_rect = RectI32::new(3488, 64, 320, 240); // 20x15 = 300 tiles (<1% of 32,400)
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
    scenes.push(overlay);

    let layers: Vec<WindowLayer<'_>> = scenes
        .iter()
        .enumerate()
        .map(|(i, s)| WindowLayer::new(100 + i as u32, i as i32, s))
        .collect();

    let mut scratch = TileBinnerScratch::for_binner(&binner);
    let mut ops_ssbo = Vec::new();
    let mut tiles_ssbo = Vec::new();

    // 1. Warmup frame at 4K (3840x2160).
    binner.bin_windows_into(&layers, &mut scratch);
    scratch.pack_into(&mut ops_ssbo, &mut tiles_ssbo);

    let baseline_scratch = scratch.buffer_snapshot();
    let baseline_ops_ssbo = (ops_ssbo.as_ptr() as usize, ops_ssbo.capacity());
    let baseline_tiles_ssbo = (tiles_ssbo.as_ptr() as usize, tiles_ssbo.capacity());
    let baseline_stats = scratch.stats();
    let full_tile_sample_ops = scratch.tile_ops(220, 5).unwrap().to_vec();
    assert!(!full_tile_sample_ops.is_empty());

    // 2. Steady-state multi-frame full 4K binning: zero capacity growth & zero reallocations.
    for frame in 0..6 {
        binner.bin_windows_into(&layers, &mut scratch);
        scratch.pack_into(&mut ops_ssbo, &mut tiles_ssbo);

        assert_eq!(scratch.stats(), baseline_stats, "frame {frame} stats drifted");
        assert_eq!(
            scratch.buffer_snapshot(),
            baseline_scratch,
            "frame {frame} triggered CSR/chunk reallocation at 4K"
        );
        assert_eq!(
            (ops_ssbo.as_ptr() as usize, ops_ssbo.capacity()),
            baseline_ops_ssbo,
            "frame {frame} triggered ops SSBO reallocation"
        );
        assert_eq!(
            (tiles_ssbo.as_ptr() as usize, tiles_ssbo.capacity()),
            baseline_tiles_ssbo,
            "frame {frame} triggered tiles SSBO reallocation"
        );
    }

    // 3. Single-window damage dirty-tile culling: zero reallocations & >95% tiles skipped.
    binner.bin_windows_dirty_into(&layers, &[damage_rect], &mut scratch);
    scratch.pack_into(&mut ops_ssbo, &mut tiles_ssbo);

    assert_eq!(
        scratch.buffer_snapshot(),
        baseline_scratch,
        "dirty-rect 4K pass must not reallocate any CSR/chunk buffer"
    );
    assert_eq!(
        (ops_ssbo.as_ptr() as usize, ops_ssbo.capacity()),
        baseline_ops_ssbo,
        "dirty-rect 4K pass must not reallocate ops SSBO"
    );
    assert_eq!(
        (tiles_ssbo.as_ptr() as usize, tiles_ssbo.capacity()),
        baseline_tiles_ssbo,
        "dirty-rect 4K pass must not reallocate tiles SSBO"
    );

    let total_tiles = binner.tile_count();
    let dirty_tiles = scratch.dirty_tile_count();
    let skipped_tiles = total_tiles - dirty_tiles;
    let skipped_pct = (skipped_tiles as f64) * 100.0 / (total_tiles as f64);
    assert_eq!(dirty_tiles, (320 / 16) * (240 / 16)); // 20 * 15 = 300 tiles
    assert!(
        skipped_pct > 95.0,
        "single-window 4K damage must skip >95% of tiles, skipped {skipped_pct:.2}% ({skipped_tiles}/{total_tiles})"
    );
    assert_eq!(scratch.stats().active_tiles, dirty_tiles);

    // Dirty tile inside damage_rect must match full-frame binned ops; clean tile (0, 0) must be empty.
    assert_eq!(scratch.tile_ops(220, 5).unwrap(), full_tile_sample_ops.as_slice());
    assert!(scratch.tile_ops(0, 0).unwrap().is_empty());
    assert!(!scratch.tile_is_dirty(0));
}
