// SPDX-License-Identifier: GPL-3.0-only
//! **Beyond Wayland**: Capability-Shared VRAM Retained Scene Graph & Single-Pass
//! 360 Hz Tile-Binned GPU Desktop Compositor (`sex-scene-gpu`).
//!
//! Instead of applications rasterizing 8.3–33 MB RGBA bitmaps per frame into
//! shared memory (Wayland / DWM), each application writes a compact 4–64 KiB
//! retained list of 32-byte GPU-aligned [`SceneOp`] primitives into
//! capability-shared VRAM ([`AppSceneBuffer`]).
//!
//! The compositor bins all visible windows into 16×16 pixel screen tiles
//! ([`TileBinner`]), performs front-to-back opaque occlusion culling to skip
//! hidden windows completely, and executes a single-pass SPIR-V 1.5 compute
//! shader (`LocalSize 16 16 1`, ready for Mesa 25.0.3 NAK → GA104 SM 86 SASS)
//! directly into the scanout buffer.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod app_bridge;
pub mod compositor_spv;
pub mod scene;
pub mod tiler;

pub use app_bridge::{
    AppPresentBridge, DamageSummary, DirectScanoutStatus, DirectScanoutTransition,
    DirtyRectTracker, FramePacing, OverlayState, PresentPacket, SurfaceBacking, MAX_DIRTY_RECTS,
    PRESENT_FLAG_DIRECT_SCANOUT, PRESENT_FLAG_FULLSCREEN, PRESENT_FLAG_FULL_DAMAGE,
    PRESENT_FLAG_HAS_VRAM_CAP, PRESENT_FLAG_OPAQUE, PRESENT_FLAG_VSYNC_TEAR_FREE,
    PRESENT_PACKET_MAGIC, PRESENT_PACKET_VERSION,
};

pub use compositor_spv::{
    compositor_spv_bytes, compositor_spv_words, emit_compositor_spv_bytes,
    emit_compositor_spv_bytes_into, emit_compositor_spv_into, emit_compositor_spv_words,
    reference_render_frame, reference_render_tile, validate_spirv_module, SpirvError,
    SpirvModuleInfo, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};
pub use scene::{
    AppSceneBuffer, AppSceneHeader, GpuCapHandle, PixelFormat, RectI32, Rgba8, SceneError,
    SceneOp, SceneOpKind, MAX_SCENE_BUFFER_BYTES, MIN_SCENE_BUFFER_BYTES, OP_FLAG_OPAQUE,
    SCENE_OP_SIZE,
};
pub use tiler::{
    BandwidthComparison, BinningStats, ScratchBufferSnapshot, TileBin, TileBinner,
    TileBinnerScratch, TileGrid, WindowLayer, FRAME_BUDGET_NS_360HZ, REFRESH_RATE_360HZ, TILE_SIZE,
};
