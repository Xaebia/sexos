// SPDX-License-Identifier: GPL-3.0-only
//! 16×16 Tile-Binned Single-Pass 360 Hz Compositor (`TileBinner`).
//!
//! Bins all visible windows and [`SceneOp`] primitives into `16×16` pixel screen
//! tiles (1080p = `120×68`, 4K = `240×135`), performs front-to-back opaque
//! occlusion culling to skip hidden windows completely, and computes exact
//! memory bandwidth savings versus Wayland/DWM full-bitmap compositing.

use alloc::vec;
use alloc::vec::Vec;

use crate::scene::{AppSceneBuffer, AppSceneHeader, RectI32, SceneOp, SceneOpKind};

/// Tile edge length in pixels (`16×16` pixels = 256 threads per compute workgroup).
pub const TILE_SIZE: u32 = 16;

/// Target desktop compositor refresh rate (360 Hz).
pub const REFRESH_RATE_360HZ: u32 = 360;

/// Frame time budget at 360 Hz in nanoseconds (~2.778 ms).
pub const FRAME_BUDGET_NS_360HZ: u64 = 1_000_000_000 / REFRESH_RATE_360HZ as u64;

/// A desktop window submitted to the tile binner.
#[derive(Clone, Copy, Debug)]
pub struct WindowLayer<'a> {
    pub window_id: u32,
    /// Stacking order: higher `z_order` is closer to the viewer (frontmost).
    pub z_order: i32,
    /// Retained scene buffer living in capability-shared VRAM.
    pub scene: &'a AppSceneBuffer,
}

impl<'a> WindowLayer<'a> {
    #[inline]
    pub const fn new(window_id: u32, z_order: i32, scene: &'a AppSceneBuffer) -> Self {
        Self {
            window_id,
            z_order,
            scene,
        }
    }
}

/// A single `16×16` screen tile's binned command list.
#[derive(Clone, Debug, Default)]
pub struct TileBin {
    pub tile_x: u16,
    pub tile_y: u16,
    /// Indices into [`TileGrid::global_ops`], ordered back-to-front (painter's order)
    /// with all occluded behind-windows already pruned.
    pub op_indices: Vec<u32>,
    /// Number of windows completely skipped for this tile due to front-to-back occlusion.
    pub occluded_windows: u32,
    /// Number of ops skipped for this tile due to front-to-back occlusion.
    pub culled_ops: u32,
    /// `true` if an opaque primitive completely covers this `16×16` tile.
    pub opaque_covered: bool,
}

impl TileBin {
    /// Pixel-space bounding rectangle of this tile.
    #[inline]
    pub const fn pixel_rect(&self) -> RectI32 {
        RectI32 {
            x: (self.tile_x as i32) * (TILE_SIZE as i32),
            y: (self.tile_y as i32) * (TILE_SIZE as i32),
            w: TILE_SIZE,
            h: TILE_SIZE,
        }
    }
}

/// Summary statistics from a [`TileBinner::bin_windows`] pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinningStats {
    pub total_windows: usize,
    pub visible_windows: usize,
    pub fully_occluded_windows: usize,
    pub total_input_ops: usize,
    pub binned_op_refs: usize,
    pub culled_ops: u64,
    pub occluded_window_tile_skips: u64,
    pub opaque_covered_tiles: usize,
    pub active_tiles: usize,
}

/// Complete binned frame ready for single-pass GPU compute dispatch or software reference rendering.
#[derive(Clone, Debug)]
pub struct TileGrid {
    pub screen_width: u32,
    pub screen_height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    /// Screen-space translated ops referenced by [`TileBin::op_indices`].
    pub global_ops: Vec<SceneOp>,
    /// Row-major `tiles_x * tiles_y` array of `16×16` tile bins.
    pub tiles: Vec<TileBin>,
    pub stats: BinningStats,
}

impl TileGrid {
    /// Look up the tile bin at `(tile_x, tile_y)`.
    #[inline]
    pub fn tile(&self, tile_x: u32, tile_y: u32) -> Option<&TileBin> {
        if tile_x < self.tiles_x && tile_y < self.tiles_y {
            let idx = (tile_y * self.tiles_x + tile_x) as usize;
            self.tiles.get(idx)
        } else {
            None
        }
    }

    /// Total number of tiles (`tiles_x * tiles_y`).
    #[inline]
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Pack [`Self::global_ops`] into a flat `u32` GPU SSBO (`8` words per op).
    pub fn pack_ops_buffer(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.global_ops.len() * 8);
        for op in &self.global_ops {
            out.extend_from_slice(&op.to_words());
        }
        out
    }

    /// Pack all tile headers and op-index lists into a flat `u32` GPU SSBO:
    /// - Words `[0 .. 2 * tile_count)`: `(offset, count)` per tile
    /// - Words `[2 * tile_count ..]`: concatenated `op_indices`
    pub fn pack_tile_buffer(&self) -> Vec<u32> {
        let header_words = self.tiles.len() * 2;
        let total_indices: usize = self.tiles.iter().map(|t| t.op_indices.len()).sum();
        let mut out = Vec::with_capacity(header_words + total_indices);
        out.resize(header_words, 0);

        for (i, tile) in self.tiles.iter().enumerate() {
            let offset = out.len() as u32;
            let count = tile.op_indices.len() as u32;
            out[i * 2] = offset;
            out[i * 2 + 1] = count;
            out.extend_from_slice(&tile.op_indices);
        }
        out
    }
}

/// Exact memory bandwidth comparison between SexOS capability-shared VRAM scene
/// lists and Wayland/DWM full-bitmap desktop compositing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandwidthComparison {
    pub screen_width: u32,
    pub screen_height: u32,
    pub refresh_hz: u32,
    pub window_count: usize,
    /// Full RGBA8 bitmap bytes per frame in Wayland/DWM (`sum(w * h * 4)`).
    pub wayland_bytes_per_frame: u64,
    /// Total retained `SceneOp` command bytes across all windows.
    pub sexos_scene_ops_bytes: u64,
    /// Total active bytes including per-window 64-byte VRAM headers.
    pub sexos_total_bytes: u64,
    /// Delta bytes written on window move or scroll (64-byte header per moved window).
    pub sexos_move_scroll_delta_bytes: u64,
    /// Wayland/DWM bandwidth in GB/s at `refresh_hz`.
    pub wayland_gb_per_sec: f64,
    /// SexOS full-scene bandwidth in GB/s at `refresh_hz`.
    pub sexos_scene_gb_per_sec: f64,
    /// SexOS move/scroll bandwidth in GB/s at `refresh_hz`.
    pub sexos_move_scroll_gb_per_sec: f64,
    /// Bandwidth reduction ratio (`wayland_bytes_per_frame / sexos_scene_ops_bytes`).
    pub scene_reduction_factor: f64,
    /// Bandwidth reduction ratio on move/scroll (`wayland_bytes_per_frame / sexos_move_scroll_delta_bytes`).
    pub move_scroll_reduction_factor: f64,
}

/// 16×16 tile binner with front-to-back opaque occlusion culling.
#[derive(Clone, Copy, Debug)]
pub struct TileBinner {
    screen_width: u32,
    screen_height: u32,
    tiles_x: u32,
    tiles_y: u32,
}

/// Pre-processed screen-space op metadata for a single window during binning.
#[derive(Clone, Copy)]
struct PreparedOp {
    global_idx: u32,
    kind: SceneOpKind,
    /// Clipped visual bounding box in screen coordinates.
    clipped_visual: RectI32,
    /// Guaranteed opaque inner rectangle (already clipped), if any.
    opaque_cover: Option<RectI32>,
    /// Clip depth before this op (used to keep `ClipPush`/`ClipPop` balanced).
    clip_depth: u16,
}

impl TileBinner {
    /// Create a tile binner for a display of `screen_width × screen_height` pixels.
    #[inline]
    pub const fn new(screen_width: u32, screen_height: u32) -> Self {
        let tiles_x = screen_width.div_ceil(TILE_SIZE);
        let tiles_y = screen_height.div_ceil(TILE_SIZE);
        Self {
            screen_width,
            screen_height,
            tiles_x,
            tiles_y,
        }
    }

    #[inline]
    pub const fn screen_width(&self) -> u32 {
        self.screen_width
    }

    #[inline]
    pub const fn screen_height(&self) -> u32 {
        self.screen_height
    }

    #[inline]
    pub const fn tiles_x(&self) -> u32 {
        self.tiles_x
    }

    #[inline]
    pub const fn tiles_y(&self) -> u32 {
        self.tiles_y
    }

    #[inline]
    pub const fn tile_count(&self) -> usize {
        (self.tiles_x as usize) * (self.tiles_y as usize)
    }

    /// Bin all submitted windows into `16×16` tiles with front-to-back opaque
    /// occlusion culling.
    pub fn bin_windows(&self, windows: &[WindowLayer<'_>]) -> TileGrid {
        let screen_rect = RectI32::new(0, 0, self.screen_width, self.screen_height);
        let tile_count = self.tile_count();

        let mut tiles = Vec::with_capacity(tile_count);
        for ty in 0..self.tiles_y {
            for tx in 0..self.tiles_x {
                tiles.push(TileBin {
                    tile_x: tx as u16,
                    tile_y: ty as u16,
                    op_indices: Vec::new(),
                    occluded_windows: 0,
                    culled_ops: 0,
                    opaque_covered: false,
                });
            }
        }

        // Per-tile storage of per-window op slices in front-to-back order;
        // reversed at the end to emit back-to-front painter's order.
        let mut tile_chunks: Vec<Vec<Vec<u32>>> = vec![Vec::new(); tile_count];
        let mut global_ops: Vec<SceneOp> = Vec::new();

        // Sort window indices front-to-back (highest z_order first; tie-break by later index).
        let mut order: Vec<usize> = (0..windows.len()).collect();
        order.sort_by(|&a, &b| {
            windows[b]
                .z_order
                .cmp(&windows[a].z_order)
                .then_with(|| b.cmp(&a))
        });

        let mut window_visible = vec![false; windows.len()];
        let mut total_input_ops = 0usize;
        let mut total_culled_ops = 0u64;
        let mut total_occluded_skips = 0u64;

        for &w_idx in &order {
            let win = &windows[w_idx];
            let ops = win.scene.ops();
            total_input_ops += ops.len();
            if ops.is_empty() {
                continue;
            }

            let wb = win.scene.window_bounds();
            let (scroll_x, scroll_y) = win.scene.scroll_offset();
            let dx = wb.x.saturating_sub(scroll_x);
            let dy = wb.y.saturating_sub(scroll_y);

            // Prepare screen-space ops & track clip stack.
            let mut prepared: Vec<PreparedOp> = Vec::with_capacity(ops.len());
            let mut clip_stack: Vec<(RectI32, bool)> = Vec::new(); // (rect, has_rounded_corners)
            let mut win_min_x = i32::MAX;
            let mut win_min_y = i32::MAX;
            let mut win_max_x = i32::MIN;
            let mut win_max_y = i32::MIN;

            for &raw_op in ops {
                let Some(kind) = raw_op.kind() else {
                    continue;
                };
                let op = raw_op.translated(dx, dy);
                let global_idx = global_ops.len() as u32;
                global_ops.push(op);

                match kind {
                    SceneOpKind::ClipPush => {
                        let raw_rect = op.bounds();
                        let rounded = op.corner_radius() > 0.0;
                        let eff = match clip_stack.last() {
                            Some(&(prev, prev_rounded)) => {
                                (prev.intersect(raw_rect), prev_rounded || rounded)
                            }
                            None => (raw_rect.intersect(screen_rect), rounded),
                        };
                        let depth = clip_stack.len() as u16;
                        clip_stack.push(eff);
                        prepared.push(PreparedOp {
                            global_idx,
                            kind,
                            clipped_visual: eff.0,
                            opaque_cover: None,
                            clip_depth: depth,
                        });
                    }
                    SceneOpKind::ClipPop => {
                        let depth = clip_stack.len().saturating_sub(1) as u16;
                        let popped = clip_stack.pop().map(|(r, _)| r).unwrap_or(screen_rect);
                        prepared.push(PreparedOp {
                            global_idx,
                            kind,
                            clipped_visual: popped,
                            opaque_cover: None,
                            clip_depth: depth,
                        });
                    }
                    _ => {
                        let (active_clip, clip_rounded) =
                            clip_stack.last().copied().unwrap_or((screen_rect, false));
                        let vis = op.visual_bounds().intersect(active_clip);
                        if !vis.is_empty() {
                            if vis.x < win_min_x {
                                win_min_x = vis.x;
                            }
                            if vis.y < win_min_y {
                                win_min_y = vis.y;
                            }
                            if vis.right() > win_max_x {
                                win_max_x = vis.right();
                            }
                            if vis.bottom() > win_max_y {
                                win_max_y = vis.bottom();
                            }
                        }
                        let opaque_cover = if clip_rounded {
                            None
                        } else {
                            op.opaque_inner_rect()
                                .map(|r| r.intersect(active_clip))
                                .filter(|r| !r.is_empty())
                        };
                        prepared.push(PreparedOp {
                            global_idx,
                            kind,
                            clipped_visual: vis,
                            opaque_cover,
                            clip_depth: clip_stack.len() as u16,
                        });
                    }
                }
            }

            if win_min_x >= win_max_x || win_min_y >= win_max_y {
                continue;
            }

            let tx0 = (win_min_x.max(0) as u32) / TILE_SIZE;
            let ty0 = (win_min_y.max(0) as u32) / TILE_SIZE;
            let tx1 = ((win_max_x.max(0) as u32).div_ceil(TILE_SIZE)).min(self.tiles_x);
            let ty1 = ((win_max_y.max(0) as u32).div_ceil(TILE_SIZE)).min(self.tiles_y);

            let has_clips = prepared
                .iter()
                .any(|p| matches!(p.kind, SceneOpKind::ClipPush | SceneOpKind::ClipPop));

            for ty in ty0..ty1 {
                for tx in tx0..tx1 {
                    let tile_idx = (ty * self.tiles_x + tx) as usize;
                    let tile = &mut tiles[tile_idx];

                    // Front-to-back opaque occlusion culling: skip this window completely!
                    if tile.opaque_covered {
                        tile.occluded_windows = tile.occluded_windows.saturating_add(1);
                        tile.culled_ops = tile.culled_ops.saturating_add(prepared.len() as u32);
                        total_occluded_skips += 1;
                        total_culled_ops += prepared.len() as u64;
                        continue;
                    }

                    let tile_rect = tile.pixel_rect();
                    let mut chunk = Vec::new();
                    let mut covers_tile_opaquely = false;
                    let mut has_drawable = false;

                    if !has_clips {
                        for p in &prepared {
                            if p.clipped_visual.intersects(tile_rect) {
                                chunk.push(p.global_idx);
                                has_drawable = true;
                                if let Some(cov) = p.opaque_cover {
                                    if cov.contains_rect(tile_rect) {
                                        covers_tile_opaquely = true;
                                    }
                                }
                            }
                        }
                    } else {
                        // Preserve balanced ClipPush / ClipPop pairs when any drawable hits the tile.
                        let mut active_pushes: Vec<u32> = Vec::new();
                        let mut emitted_depth: usize = 0;
                        for p in &prepared {
                            match p.kind {
                                SceneOpKind::ClipPush => {
                                    active_pushes.push(p.global_idx);
                                }
                                SceneOpKind::ClipPop => {
                                    let _ = active_pushes.pop();
                                    if emitted_depth > active_pushes.len() {
                                        chunk.push(p.global_idx);
                                        emitted_depth -= 1;
                                    }
                                }
                                _ => {
                                    if p.clipped_visual.intersects(tile_rect) {
                                        // Lazily emit any unemitted enclosing ClipPush ops.
                                        while emitted_depth < active_pushes.len() {
                                            chunk.push(active_pushes[emitted_depth]);
                                            emitted_depth += 1;
                                        }
                                        chunk.push(p.global_idx);
                                        has_drawable = true;
                                        if let Some(cov) = p.opaque_cover {
                                            if cov.contains_rect(tile_rect) {
                                                covers_tile_opaquely = true;
                                            }
                                        }
                                    }
                                }
                            }
                            let _ = p.clip_depth;
                        }
                        // Close any remaining emitted clips (defensive against unbalanced input).
                        while emitted_depth > 0 {
                            let pop_idx = global_ops.len() as u32;
                            global_ops.push(SceneOp::clip_pop());
                            chunk.push(pop_idx);
                            emitted_depth -= 1;
                        }
                    }

                    if has_drawable {
                        window_visible[w_idx] = true;
                        tile_chunks[tile_idx].push(chunk);
                        if covers_tile_opaquely {
                            tile.opaque_covered = true;
                        }
                    }
                }
            }
        }

        // Flatten per-tile chunks in reverse (back-to-front painter's order).
        let mut binned_op_refs = 0usize;
        let mut opaque_covered_tiles = 0usize;
        let mut active_tiles = 0usize;

        for (tile_idx, tile) in tiles.iter_mut().enumerate() {
            let chunks = &tile_chunks[tile_idx];
            if !chunks.is_empty() {
                active_tiles += 1;
                let total_len: usize = chunks.iter().map(|c| c.len()).sum();
                tile.op_indices.reserve(total_len);
                for chunk in chunks.iter().rev() {
                    tile.op_indices.extend_from_slice(chunk);
                }
                binned_op_refs += tile.op_indices.len();
            }
            if tile.opaque_covered {
                opaque_covered_tiles += 1;
            }
        }

        let visible_windows = window_visible.iter().filter(|&&v| v).count();
        let fully_occluded_windows = windows
            .iter()
            .enumerate()
            .filter(|(i, w)| !w.scene.ops().is_empty() && !window_visible[*i])
            .count();

        TileGrid {
            screen_width: self.screen_width,
            screen_height: self.screen_height,
            tiles_x: self.tiles_x,
            tiles_y: self.tiles_y,
            global_ops,
            tiles,
            stats: BinningStats {
                total_windows: windows.len(),
                visible_windows,
                fully_occluded_windows,
                total_input_ops,
                binned_op_refs,
                culled_ops: total_culled_ops,
                occluded_window_tile_skips: total_occluded_skips,
                opaque_covered_tiles,
                active_tiles,
            },
        }
    }

    /// Compute exact memory bandwidth comparison versus Wayland/DWM full-bitmap
    /// compositing at `refresh_hz` (e.g. `360`).
    pub fn compare_bandwidth(
        &self,
        windows: &[WindowLayer<'_>],
        refresh_hz: u32,
        moved_or_scrolled_windows: usize,
    ) -> BandwidthComparison {
        let mut wayland_bytes_per_frame = 0u64;
        let mut sexos_scene_ops_bytes = 0u64;
        let mut sexos_total_bytes = 0u64;

        for w in windows {
            let b = w.scene.window_bounds();
            // Wayland/DWM allocates and composites full RGBA8 (4 bytes/pixel) backing bitmaps.
            wayland_bytes_per_frame = wayland_bytes_per_frame.saturating_add(b.area().saturating_mul(4));
            sexos_scene_ops_bytes =
                sexos_scene_ops_bytes.saturating_add(w.scene.ops_byte_size() as u64);
            sexos_total_bytes =
                sexos_total_bytes.saturating_add(w.scene.total_byte_size() as u64);
        }

        let moved = moved_or_scrolled_windows.max(1) as u64;
        let sexos_move_scroll_delta_bytes =
            moved.saturating_mul(core::mem::size_of::<AppSceneHeader>() as u64);

        let hz = refresh_hz as f64;
        let wayland_gb_per_sec = (wayland_bytes_per_frame as f64) * hz / 1_000_000_000.0;
        let sexos_scene_gb_per_sec = (sexos_scene_ops_bytes as f64) * hz / 1_000_000_000.0;
        let sexos_move_scroll_gb_per_sec =
            (sexos_move_scroll_delta_bytes as f64) * hz / 1_000_000_000.0;

        let scene_reduction_factor = if sexos_scene_ops_bytes > 0 {
            (wayland_bytes_per_frame as f64) / (sexos_scene_ops_bytes as f64)
        } else {
            0.0
        };
        let move_scroll_reduction_factor = if sexos_move_scroll_delta_bytes > 0 {
            (wayland_bytes_per_frame as f64) / (sexos_move_scroll_delta_bytes as f64)
        } else {
            0.0
        };

        BandwidthComparison {
            screen_width: self.screen_width,
            screen_height: self.screen_height,
            refresh_hz,
            window_count: windows.len(),
            wayland_bytes_per_frame,
            sexos_scene_ops_bytes,
            sexos_total_bytes,
            sexos_move_scroll_delta_bytes,
            wayland_gb_per_sec,
            sexos_scene_gb_per_sec,
            sexos_move_scroll_gb_per_sec,
            scene_reduction_factor,
            move_scroll_reduction_factor,
        }
    }
}
