// SPDX-License-Identifier: GPL-3.0-only
//! 16×16 Tile-Binned Single-Pass 360 Hz Compositor (`TileBinner`).
//!
//! Bins all visible windows and [`SceneOp`] primitives into `16×16` pixel screen
//! tiles (1080p = `120×68`, 4K = `240×135`), performs front-to-back opaque
//! occlusion culling to skip hidden windows completely, and computes exact
//! memory bandwidth savings versus Wayland/DWM full-bitmap compositing.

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

    /// Pack [`Self::global_ops`] into a flat `u32` GPU SSBO (`8` words per op),
    /// reusing `out`'s existing allocation.
    pub fn pack_ops_into(&self, out: &mut Vec<u32>) {
        out.clear();
        let needed = self.global_ops.len() * 8;
        if out.capacity() < needed {
            out.reserve(needed - out.capacity());
        }
        for op in &self.global_ops {
            out.extend_from_slice(&op.to_words());
        }
    }

    /// Pack [`Self::global_ops`] into a flat `u32` GPU SSBO (`8` words per op).
    pub fn pack_ops_buffer(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.global_ops.len() * 8);
        self.pack_ops_into(&mut out);
        out
    }

    /// Pack all tile headers and op-index lists into a flat `u32` GPU SSBO,
    /// reusing `out`'s existing allocation:
    /// - Words `[0 .. 2 * tile_count)`: `(offset, count)` per tile
    /// - Words `[2 * tile_count ..]`: concatenated `op_indices`
    pub fn pack_tile_into(&self, out: &mut Vec<u32>) {
        let header_words = self.tiles.len() * 2;
        let total_indices: usize = self.tiles.iter().map(|t| t.op_indices.len()).sum();
        let needed = header_words + total_indices;
        out.clear();
        if out.capacity() < needed {
            out.reserve(needed - out.capacity());
        }
        out.resize(header_words, 0);

        for (i, tile) in self.tiles.iter().enumerate() {
            let offset = out.len() as u32;
            let count = tile.op_indices.len() as u32;
            out[i * 2] = offset;
            out[i * 2 + 1] = count;
            out.extend_from_slice(&tile.op_indices);
        }
    }

    /// Pack all tile headers and op-index lists into a flat `u32` GPU SSBO:
    /// - Words `[0 .. 2 * tile_count)`: `(offset, count)` per tile
    /// - Words `[2 * tile_count ..]`: concatenated `op_indices`
    pub fn pack_tile_buffer(&self) -> Vec<u32> {
        let header_words = self.tiles.len() * 2;
        let total_indices: usize = self.tiles.iter().map(|t| t.op_indices.len()).sum();
        let mut out = Vec::with_capacity(header_words + total_indices);
        self.pack_tile_into(&mut out);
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

/// Sentinel index indicating the end of a per-tile chunk linked list.
const CHUNK_NONE: u32 = u32::MAX;

/// Flat-arena node linking per-window op chunks for a single tile.
///
/// Windows are binned front-to-back and prepended to `tile_head_chunk[tile_idx]`,
/// so walking the linked list from head to tail visits chunks in back-to-front
/// painter's order with zero per-tile `Vec` allocations.
#[derive(Clone, Copy, Debug)]
struct ChunkNode {
    start: u32,
    len: u32,
    next: u32,
}

/// Snapshot of internal buffer addresses and capacities for verifying
/// zero-reallocation steady-state execution of [`TileBinnerScratch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchBufferSnapshot {
    pub global_ops_ptr: usize,
    pub global_ops_cap: usize,
    pub csr_offsets_ptr: usize,
    pub csr_offsets_cap: usize,
    pub csr_op_indices_ptr: usize,
    pub csr_op_indices_cap: usize,
    pub chunk_ops_ptr: usize,
    pub chunk_ops_cap: usize,
    pub chunk_nodes_ptr: usize,
    pub chunk_nodes_cap: usize,
    pub order_ptr: usize,
    pub order_cap: usize,
    pub prepared_ptr: usize,
    pub prepared_cap: usize,
    pub tile_head_chunk_ptr: usize,
    pub tile_head_chunk_cap: usize,
    pub tile_dirty_ptr: usize,
    pub tile_dirty_cap: usize,
}

/// Reusable zero-allocation CSR / flat-offset arena for [`TileBinner`].
///
/// Eliminates the 32,400+ per-frame `Vec` allocations on 4K displays by storing
/// all per-window tile chunks and final painter-ordered tile op lists in flat
/// contiguous buffers whose capacities are retained across frames.
#[derive(Clone, Debug, Default)]
pub struct TileBinnerScratch {
    screen_width: u32,
    screen_height: u32,
    tiles_x: u32,
    tiles_y: u32,

    // Reusable per-frame scratch buffers.
    order: Vec<usize>,
    window_visible: Vec<bool>,
    prepared: Vec<PreparedOp>,
    clip_stack: Vec<(RectI32, bool)>,
    active_pushes: Vec<u32>,
    chunk_ops: Vec<u32>,
    chunk_nodes: Vec<ChunkNode>,

    // Per-tile flat metadata arrays (length = tiles_x * tiles_y).
    tile_head_chunk: Vec<u32>,
    tile_op_counts: Vec<u32>,
    tile_occluded_windows: Vec<u32>,
    tile_culled_ops: Vec<u32>,
    tile_opaque_covered: Vec<bool>,
    tile_dirty: Vec<bool>,

    // Output CSR buffers (length of csr_offsets = tile_count + 1).
    global_ops: Vec<SceneOp>,
    csr_offsets: Vec<u32>,
    csr_op_indices: Vec<u32>,
    stats: BinningStats,
    dirty_tile_count: usize,
}

impl TileBinnerScratch {
    /// Create an empty reusable scratch arena (grows on first frame, then zero-alloc).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocate per-tile arrays for a given [`TileBinner`] so even the first
    /// frame avoids per-tile reallocations.
    pub fn for_binner(binner: &TileBinner) -> Self {
        let tile_count = binner.tile_count();
        Self {
            screen_width: binner.screen_width,
            screen_height: binner.screen_height,
            tiles_x: binner.tiles_x,
            tiles_y: binner.tiles_y,
            order: Vec::with_capacity(16),
            window_visible: Vec::with_capacity(16),
            prepared: Vec::with_capacity(256),
            clip_stack: Vec::with_capacity(8),
            active_pushes: Vec::with_capacity(8),
            chunk_ops: Vec::with_capacity(tile_count.saturating_mul(2)),
            chunk_nodes: Vec::with_capacity(tile_count),
            tile_head_chunk: Vec::with_capacity(tile_count),
            tile_op_counts: Vec::with_capacity(tile_count),
            tile_occluded_windows: Vec::with_capacity(tile_count),
            tile_culled_ops: Vec::with_capacity(tile_count),
            tile_opaque_covered: Vec::with_capacity(tile_count),
            tile_dirty: Vec::with_capacity(tile_count),
            global_ops: Vec::with_capacity(512),
            csr_offsets: Vec::with_capacity(tile_count.saturating_add(1)),
            csr_op_indices: Vec::with_capacity(tile_count.saturating_mul(2)),
            stats: BinningStats::default(),
            dirty_tile_count: 0,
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
    pub fn tile_count(&self) -> usize {
        self.tile_op_counts.len()
    }

    /// Screen-space translated [`SceneOp`] slice referenced by CSR op indices.
    #[inline]
    pub fn global_ops(&self) -> &[SceneOp] {
        &self.global_ops
    }

    /// CSR row offsets (length `tile_count + 1`). Tile `i`'s op indices are
    /// `&csr_op_indices()[csr_offsets()[i] as usize .. csr_offsets()[i + 1] as usize]`.
    #[inline]
    pub fn csr_offsets(&self) -> &[u32] {
        &self.csr_offsets
    }

    /// Flat concatenated painter-ordered op indices across all tiles.
    #[inline]
    pub fn csr_op_indices(&self) -> &[u32] {
        &self.csr_op_indices
    }

    /// Painter-ordered op indices for tile `(tile_x, tile_y)`.
    #[inline]
    pub fn tile_ops(&self, tile_x: u32, tile_y: u32) -> Option<&[u32]> {
        if tile_x < self.tiles_x && tile_y < self.tiles_y {
            let idx = (tile_y * self.tiles_x + tile_x) as usize;
            Some(self.tile_ops_by_index(idx))
        } else {
            None
        }
    }

    /// Painter-ordered op indices for flat row-major `tile_idx`.
    #[inline]
    pub fn tile_ops_by_index(&self, tile_idx: usize) -> &[u32] {
        let start = self.csr_offsets[tile_idx] as usize;
        let end = self.csr_offsets[tile_idx + 1] as usize;
        &self.csr_op_indices[start..end]
    }

    /// Returns `true` if tile `tile_idx` is completely covered by an opaque primitive.
    #[inline]
    pub fn tile_opaque_covered(&self, tile_idx: usize) -> bool {
        self.tile_opaque_covered.get(tile_idx).copied().unwrap_or(false)
    }

    /// Number of occluded windows skipped on `tile_idx`.
    #[inline]
    pub fn tile_occluded_windows(&self, tile_idx: usize) -> u32 {
        self.tile_occluded_windows.get(tile_idx).copied().unwrap_or(0)
    }

    /// Number of culled ops skipped on `tile_idx`.
    #[inline]
    pub fn tile_culled_ops(&self, tile_idx: usize) -> u32 {
        self.tile_culled_ops.get(tile_idx).copied().unwrap_or(0)
    }

    /// Returns `true` if `tile_idx` was marked dirty in the most recent binning pass.
    #[inline]
    pub fn tile_is_dirty(&self, tile_idx: usize) -> bool {
        self.tile_dirty.get(tile_idx).copied().unwrap_or(false)
    }

    /// Number of tiles marked dirty in the most recent binning pass.
    #[inline]
    pub const fn dirty_tile_count(&self) -> usize {
        self.dirty_tile_count
    }

    /// Summary statistics from the most recent binning pass.
    #[inline]
    pub const fn stats(&self) -> BinningStats {
        self.stats
    }

    /// Snapshot internal buffer pointers and capacities for zero-allocation steady-state checks.
    #[inline]
    pub fn buffer_snapshot(&self) -> ScratchBufferSnapshot {
        ScratchBufferSnapshot {
            global_ops_ptr: self.global_ops.as_ptr() as usize,
            global_ops_cap: self.global_ops.capacity(),
            csr_offsets_ptr: self.csr_offsets.as_ptr() as usize,
            csr_offsets_cap: self.csr_offsets.capacity(),
            csr_op_indices_ptr: self.csr_op_indices.as_ptr() as usize,
            csr_op_indices_cap: self.csr_op_indices.capacity(),
            chunk_ops_ptr: self.chunk_ops.as_ptr() as usize,
            chunk_ops_cap: self.chunk_ops.capacity(),
            chunk_nodes_ptr: self.chunk_nodes.as_ptr() as usize,
            chunk_nodes_cap: self.chunk_nodes.capacity(),
            order_ptr: self.order.as_ptr() as usize,
            order_cap: self.order.capacity(),
            prepared_ptr: self.prepared.as_ptr() as usize,
            prepared_cap: self.prepared.capacity(),
            tile_head_chunk_ptr: self.tile_head_chunk.as_ptr() as usize,
            tile_head_chunk_cap: self.tile_head_chunk.capacity(),
            tile_dirty_ptr: self.tile_dirty.as_ptr() as usize,
            tile_dirty_cap: self.tile_dirty.capacity(),
        }
    }

    /// Pack [`Self::global_ops`] into a flat `u32` GPU SSBO (`8` words per op),
    /// reusing `out`'s existing allocation.
    pub fn pack_ops_into(&self, out: &mut Vec<u32>) {
        out.clear();
        let needed = self.global_ops.len() * 8;
        if out.capacity() < needed {
            out.reserve(needed - out.capacity());
        }
        for op in &self.global_ops {
            out.extend_from_slice(&op.to_words());
        }
    }

    /// Pack CSR tile headers `(offset, count)` and concatenated `op_indices` into
    /// a flat `u32` GPU SSBO, reusing `out`'s existing allocation with a single
    /// bulk copy of [`Self::csr_op_indices`].
    pub fn pack_tile_into(&self, out: &mut Vec<u32>) {
        let tile_count = self.tile_count();
        let header_words = tile_count * 2;
        let needed = header_words + self.csr_op_indices.len();
        out.clear();
        if out.capacity() < needed {
            out.reserve(needed - out.capacity());
        }
        let header_u32 = header_words as u32;
        for i in 0..tile_count {
            let start = self.csr_offsets[i];
            let end = self.csr_offsets[i + 1];
            out.push(header_u32 + start);
            out.push(end - start);
        }
        out.extend_from_slice(&self.csr_op_indices);
    }

    /// Pack both ops and tile SSBOs into caller-owned reusable buffers.
    pub fn pack_into(&self, ops_out: &mut Vec<u32>, tiles_out: &mut Vec<u32>) {
        self.pack_ops_into(ops_out);
        self.pack_tile_into(tiles_out);
    }

    /// Materialize a legacy owned [`TileGrid`] from the current CSR state.
    pub fn to_tile_grid(&self) -> TileGrid {
        let tile_count = self.tile_count();
        let mut tiles = Vec::with_capacity(tile_count);
        for ty in 0..self.tiles_y {
            for tx in 0..self.tiles_x {
                let idx = (ty * self.tiles_x + tx) as usize;
                let ops = self.tile_ops_by_index(idx);
                let mut op_indices = Vec::with_capacity(ops.len());
                op_indices.extend_from_slice(ops);
                tiles.push(TileBin {
                    tile_x: tx as u16,
                    tile_y: ty as u16,
                    op_indices,
                    occluded_windows: self.tile_occluded_windows[idx],
                    culled_ops: self.tile_culled_ops[idx],
                    opaque_covered: self.tile_opaque_covered[idx],
                });
            }
        }
        TileGrid {
            screen_width: self.screen_width,
            screen_height: self.screen_height,
            tiles_x: self.tiles_x,
            tiles_y: self.tiles_y,
            global_ops: self.global_ops.clone(),
            tiles,
            stats: self.stats,
        }
    }
}

/// Pre-processed screen-space op metadata for a single window during binning.
#[derive(Clone, Copy, Debug)]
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
        let mut scratch = TileBinnerScratch::for_binner(self);
        self.bin_windows_into(windows, &mut scratch);
        scratch.to_tile_grid()
    }

    /// Zero-allocation (after warmup) CSR binning of all submitted windows into
    /// a reusable [`TileBinnerScratch`] arena.
    pub fn bin_windows_into(&self, windows: &[WindowLayer<'_>], scratch: &mut TileBinnerScratch) {
        self.bin_windows_core(windows, None, scratch);
    }

    /// Zero-allocation (after warmup) CSR binning restricted to tiles overlapping
    /// `dirty_rects`. Clean tiles are skipped completely (0 ops, `tile_is_dirty == false`).
    pub fn bin_windows_dirty_into(
        &self,
        windows: &[WindowLayer<'_>],
        dirty_rects: &[RectI32],
        scratch: &mut TileBinnerScratch,
    ) {
        self.bin_windows_core(windows, Some(dirty_rects), scratch);
    }

    /// Convenience wrapper around [`Self::bin_windows_dirty_into`] returning an owned [`TileGrid`].
    pub fn bin_windows_dirty(
        &self,
        windows: &[WindowLayer<'_>],
        dirty_rects: &[RectI32],
    ) -> TileGrid {
        let mut scratch = TileBinnerScratch::for_binner(self);
        self.bin_windows_dirty_into(windows, dirty_rects, &mut scratch);
        scratch.to_tile_grid()
    }

    fn bin_windows_core(
        &self,
        windows: &[WindowLayer<'_>],
        dirty_rects: Option<&[RectI32]>,
        scratch: &mut TileBinnerScratch,
    ) {
        let screen_rect = RectI32::new(0, 0, self.screen_width, self.screen_height);
        let tile_count = self.tile_count();

        scratch.screen_width = self.screen_width;
        scratch.screen_height = self.screen_height;
        scratch.tiles_x = self.tiles_x;
        scratch.tiles_y = self.tiles_y;

        // Reset reusable per-tile arrays without freeing capacity.
        scratch.tile_head_chunk.clear();
        scratch.tile_head_chunk.resize(tile_count, CHUNK_NONE);
        scratch.tile_op_counts.clear();
        scratch.tile_op_counts.resize(tile_count, 0);
        scratch.tile_occluded_windows.clear();
        scratch.tile_occluded_windows.resize(tile_count, 0);
        scratch.tile_culled_ops.clear();
        scratch.tile_culled_ops.resize(tile_count, 0);
        scratch.tile_opaque_covered.clear();
        scratch.tile_opaque_covered.resize(tile_count, false);

        scratch.chunk_ops.clear();
        scratch.chunk_nodes.clear();
        scratch.global_ops.clear();

        // Populate dirty-tile mask and aggregate dirty tile bounding box.
        let (dirty_tx0, dirty_ty0, dirty_tx1, dirty_ty1, dirty_tile_count) = match dirty_rects {
            None => {
                scratch.tile_dirty.clear();
                scratch.tile_dirty.resize(tile_count, true);
                (0u32, 0u32, self.tiles_x, self.tiles_y, tile_count)
            }
            Some(rects) => {
                scratch.tile_dirty.clear();
                scratch.tile_dirty.resize(tile_count, false);
                let mut d_tx0 = self.tiles_x;
                let mut d_ty0 = self.tiles_y;
                let mut d_tx1 = 0u32;
                let mut d_ty1 = 0u32;
                let mut count = 0usize;

                for &raw in rects {
                    let r = raw.intersect(screen_rect);
                    if r.is_empty() {
                        continue;
                    }
                    let rx0 = (r.x.max(0) as u32) / TILE_SIZE;
                    let ry0 = (r.y.max(0) as u32) / TILE_SIZE;
                    let rx1 = ((r.right().max(0) as u32).div_ceil(TILE_SIZE)).min(self.tiles_x);
                    let ry1 = ((r.bottom().max(0) as u32).div_ceil(TILE_SIZE)).min(self.tiles_y);
                    if rx0 < d_tx0 {
                        d_tx0 = rx0;
                    }
                    if ry0 < d_ty0 {
                        d_ty0 = ry0;
                    }
                    if rx1 > d_tx1 {
                        d_tx1 = rx1;
                    }
                    if ry1 > d_ty1 {
                        d_ty1 = ry1;
                    }
                    for ty in ry0..ry1 {
                        let row = (ty * self.tiles_x) as usize;
                        for tx in rx0..rx1 {
                            let idx = row + tx as usize;
                            if !scratch.tile_dirty[idx] {
                                scratch.tile_dirty[idx] = true;
                                count += 1;
                            }
                        }
                    }
                }
                (d_tx0, d_ty0, d_tx1, d_ty1, count)
            }
        };
        scratch.dirty_tile_count = dirty_tile_count;

        // Sort window indices front-to-back (highest z_order first; tie-break by later index).
        // `sort_unstable_by` is in-place (zero heap allocation) and deterministic because
        // `b.cmp(&a)` breaks all ties with a strict total order.
        scratch.order.clear();
        scratch.order.extend(0..windows.len());
        scratch.order.sort_unstable_by(|&a, &b| {
            windows[b]
                .z_order
                .cmp(&windows[a].z_order)
                .then_with(|| b.cmp(&a))
        });

        scratch.window_visible.clear();
        scratch.window_visible.resize(windows.len(), false);

        let mut total_input_ops = 0usize;
        let mut total_culled_ops = 0u64;
        let mut total_occluded_skips = 0u64;
        let use_dirty_mask = dirty_rects.is_some();

        // Walk windows front-to-back.
        for order_pos in 0..scratch.order.len() {
            let w_idx = scratch.order[order_pos];
            let win = &windows[w_idx];
            let ops = win.scene.ops();
            total_input_ops += ops.len();
            if ops.is_empty() || dirty_tile_count == 0 {
                continue;
            }

            let wb = win.scene.window_bounds();
            let (scroll_x, scroll_y) = win.scene.scroll_offset();
            let dx = wb.x.saturating_sub(scroll_x);
            let dy = wb.y.saturating_sub(scroll_y);

            // Prepare screen-space ops & track clip stack using reusable scratch vectors.
            scratch.prepared.clear();
            scratch.clip_stack.clear();
            let mut win_min_x = i32::MAX;
            let mut win_min_y = i32::MAX;
            let mut win_max_x = i32::MIN;
            let mut win_max_y = i32::MIN;
            let mut has_clips = false;

            for &raw_op in ops {
                let Some(kind) = raw_op.kind() else {
                    continue;
                };
                let op = raw_op.translated(dx, dy);
                let global_idx = scratch.global_ops.len() as u32;
                scratch.global_ops.push(op);

                match kind {
                    SceneOpKind::ClipPush => {
                        has_clips = true;
                        let raw_rect = op.bounds();
                        let rounded = op.corner_radius() > 0.0;
                        let eff = match scratch.clip_stack.last() {
                            Some(&(prev, prev_rounded)) => {
                                (prev.intersect(raw_rect), prev_rounded || rounded)
                            }
                            None => (raw_rect.intersect(screen_rect), rounded),
                        };
                        let depth = scratch.clip_stack.len() as u16;
                        scratch.clip_stack.push(eff);
                        scratch.prepared.push(PreparedOp {
                            global_idx,
                            kind,
                            clipped_visual: eff.0,
                            opaque_cover: None,
                            clip_depth: depth,
                        });
                    }
                    SceneOpKind::ClipPop => {
                        has_clips = true;
                        let depth = scratch.clip_stack.len().saturating_sub(1) as u16;
                        let popped = scratch
                            .clip_stack
                            .pop()
                            .map(|(r, _)| r)
                            .unwrap_or(screen_rect);
                        scratch.prepared.push(PreparedOp {
                            global_idx,
                            kind,
                            clipped_visual: popped,
                            opaque_cover: None,
                            clip_depth: depth,
                        });
                    }
                    _ => {
                        let (active_clip, clip_rounded) = scratch
                            .clip_stack
                            .last()
                            .copied()
                            .unwrap_or((screen_rect, false));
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
                        scratch.prepared.push(PreparedOp {
                            global_idx,
                            kind,
                            clipped_visual: vis,
                            opaque_cover,
                            clip_depth: scratch.clip_stack.len() as u16,
                        });
                    }
                }
            }

            if win_min_x >= win_max_x || win_min_y >= win_max_y {
                continue;
            }

            let tx0 = ((win_min_x.max(0) as u32) / TILE_SIZE).max(dirty_tx0);
            let ty0 = ((win_min_y.max(0) as u32) / TILE_SIZE).max(dirty_ty0);
            let tx1 = ((win_max_x.max(0) as u32).div_ceil(TILE_SIZE))
                .min(self.tiles_x)
                .min(dirty_tx1);
            let ty1 = ((win_max_y.max(0) as u32).div_ceil(TILE_SIZE))
                .min(self.tiles_y)
                .min(dirty_ty1);

            if tx0 >= tx1 || ty0 >= ty1 {
                continue;
            }

            let prepared_len = scratch.prepared.len();

            for ty in ty0..ty1 {
                let tile_y_px = (ty as i32) * (TILE_SIZE as i32);
                let row_base = (ty * self.tiles_x) as usize;
                for tx in tx0..tx1 {
                    let tile_idx = row_base + tx as usize;

                    // Skip clean tiles when dirty-rect culling is active.
                    if use_dirty_mask && !scratch.tile_dirty[tile_idx] {
                        continue;
                    }

                    // Front-to-back opaque occlusion culling: skip this window completely!
                    if scratch.tile_opaque_covered[tile_idx] {
                        scratch.tile_occluded_windows[tile_idx] =
                            scratch.tile_occluded_windows[tile_idx].saturating_add(1);
                        scratch.tile_culled_ops[tile_idx] =
                            scratch.tile_culled_ops[tile_idx].saturating_add(prepared_len as u32);
                        total_occluded_skips += 1;
                        total_culled_ops += prepared_len as u64;
                        continue;
                    }

                    let tile_rect = RectI32 {
                        x: (tx as i32) * (TILE_SIZE as i32),
                        y: tile_y_px,
                        w: TILE_SIZE,
                        h: TILE_SIZE,
                    };

                    let chunk_start = scratch.chunk_ops.len() as u32;
                    let mut covers_tile_opaquely = false;
                    let mut has_drawable = false;

                    if !has_clips {
                        for p in &scratch.prepared {
                            if p.clipped_visual.intersects(tile_rect) {
                                scratch.chunk_ops.push(p.global_idx);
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
                        scratch.active_pushes.clear();
                        let mut emitted_depth: usize = 0;
                        for p in &scratch.prepared {
                            match p.kind {
                                SceneOpKind::ClipPush => {
                                    scratch.active_pushes.push(p.global_idx);
                                }
                                SceneOpKind::ClipPop => {
                                    let _ = scratch.active_pushes.pop();
                                    if emitted_depth > scratch.active_pushes.len() {
                                        scratch.chunk_ops.push(p.global_idx);
                                        emitted_depth -= 1;
                                    }
                                }
                                _ => {
                                    if p.clipped_visual.intersects(tile_rect) {
                                        // Lazily emit any unemitted enclosing ClipPush ops.
                                        while emitted_depth < scratch.active_pushes.len() {
                                            scratch
                                                .chunk_ops
                                                .push(scratch.active_pushes[emitted_depth]);
                                            emitted_depth += 1;
                                        }
                                        scratch.chunk_ops.push(p.global_idx);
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
                            let pop_idx = scratch.global_ops.len() as u32;
                            scratch.global_ops.push(SceneOp::clip_pop());
                            scratch.chunk_ops.push(pop_idx);
                            emitted_depth -= 1;
                        }
                    }

                    if has_drawable {
                        scratch.window_visible[w_idx] = true;
                        let chunk_len = (scratch.chunk_ops.len() as u32) - chunk_start;
                        let node_idx = scratch.chunk_nodes.len() as u32;
                        scratch.chunk_nodes.push(ChunkNode {
                            start: chunk_start,
                            len: chunk_len,
                            next: scratch.tile_head_chunk[tile_idx],
                        });
                        scratch.tile_head_chunk[tile_idx] = node_idx;
                        scratch.tile_op_counts[tile_idx] += chunk_len;
                        if covers_tile_opaquely {
                            scratch.tile_opaque_covered[tile_idx] = true;
                        }
                    } else {
                        scratch.chunk_ops.truncate(chunk_start as usize);
                    }
                }
            }
        }

        // Flatten per-tile linked chunks into contiguous CSR arrays.
        // Because windows were prepended front-to-back, walking head -> tail
        // directly emits back-to-front painter's order!
        scratch.csr_offsets.clear();
        scratch.csr_op_indices.clear();
        if scratch.csr_offsets.capacity() < tile_count + 1 {
            let extra = (tile_count + 1) - scratch.csr_offsets.capacity();
            scratch.csr_offsets.reserve(extra);
        }

        let mut total_binned_refs = 0usize;
        let mut opaque_covered_tiles = 0usize;
        let mut active_tiles = 0usize;

        for tile_idx in 0..tile_count {
            let cnt = scratch.tile_op_counts[tile_idx] as usize;
            total_binned_refs += cnt;
            if cnt > 0 {
                active_tiles += 1;
            }
            if scratch.tile_opaque_covered[tile_idx] {
                opaque_covered_tiles += 1;
            }
        }

        if scratch.csr_op_indices.capacity() < total_binned_refs {
            let extra = total_binned_refs - scratch.csr_op_indices.capacity();
            scratch.csr_op_indices.reserve(extra);
        }

        for tile_idx in 0..tile_count {
            scratch
                .csr_offsets
                .push(scratch.csr_op_indices.len() as u32);
            let mut node = scratch.tile_head_chunk[tile_idx];
            while node != CHUNK_NONE {
                let cn = scratch.chunk_nodes[node as usize];
                let start = cn.start as usize;
                let end = start + cn.len as usize;
                scratch
                    .csr_op_indices
                    .extend_from_slice(&scratch.chunk_ops[start..end]);
                node = cn.next;
            }
        }
        scratch
            .csr_offsets
            .push(scratch.csr_op_indices.len() as u32);

        let visible_windows = scratch.window_visible.iter().filter(|&&v| v).count();
        let fully_occluded_windows = windows
            .iter()
            .enumerate()
            .filter(|(i, w)| !w.scene.ops().is_empty() && !scratch.window_visible[*i])
            .count();

        scratch.stats = BinningStats {
            total_windows: windows.len(),
            visible_windows,
            fully_occluded_windows,
            total_input_ops,
            binned_op_refs: total_binned_refs,
            culled_ops: total_culled_ops,
            occluded_window_tile_skips: total_occluded_skips,
            opaque_covered_tiles,
            active_tiles,
        };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{GpuCapHandle, Rgba8};

    fn build_multi_window_scene() -> Vec<AppSceneBuffer> {
        // Window 0 (z=0): full-screen opaque background 64x48.
        let mut bg = AppSceneBuffer::with_default_capacity(
            1,
            10,
            GpuCapHandle::from_parts(1, 1),
            RectI32::new(0, 0, 64, 48),
        );
        bg.push_op(SceneOp::solid_rect(0, 0, 64, 48, Rgba8::rgb(20, 30, 40)))
            .unwrap();

        // Window 1 (z=5): semi-transparent clipped overlay + partially offscreen left/top rect.
        let mut mid = AppSceneBuffer::with_default_capacity(
            2,
            20,
            GpuCapHandle::from_parts(2, 1),
            RectI32::new(-8, -8, 48, 40),
        );
        mid.push_op(SceneOp::clip_push(0, 0, 40, 32, 0.0)).unwrap();
        mid.push_op(SceneOp::solid_rect(0, 0, 48, 40, Rgba8::new(200, 40, 40, 128)))
            .unwrap();
        mid.push_op(SceneOp::clip_pop()).unwrap();
        mid.push_op(SceneOp::rounded_rect(16, 16, 24, 20, Rgba8::new(40, 200, 40, 180), 4.0))
            .unwrap();

        // Window 2 (z=10): opaque front window covering right half (x=32..64, y=0..48).
        let mut front = AppSceneBuffer::with_default_capacity(
            3,
            30,
            GpuCapHandle::from_parts(3, 1),
            RectI32::new(32, 0, 32, 48),
        );
        front
            .push_op(SceneOp::solid_rect(0, 0, 32, 48, Rgba8::rgb(240, 220, 60)))
            .unwrap();

        alloc::vec![bg, mid, front]
    }

    #[test]
    fn csr_scratch_bit_identical_to_tile_grid_and_ssbo_packing() {
        let binner = TileBinner::new(64, 48); // 4x3 = 12 tiles
        let scenes = build_multi_window_scene();
        let layers = [
            WindowLayer::new(10, 0, &scenes[0]),
            WindowLayer::new(20, 5, &scenes[1]),
            WindowLayer::new(30, 10, &scenes[2]),
        ];

        let grid = binner.bin_windows(&layers);
        let grid_ops = grid.pack_ops_buffer();
        let grid_tiles = grid.pack_tile_buffer();

        let mut scratch = TileBinnerScratch::for_binner(&binner);
        binner.bin_windows_into(&layers, &mut scratch);

        let mut csr_ops = Vec::new();
        let mut csr_tiles = Vec::new();
        scratch.pack_into(&mut csr_ops, &mut csr_tiles);

        assert_eq!(scratch.stats(), grid.stats);
        assert_eq!(scratch.global_ops(), grid.global_ops.as_slice());
        assert_eq!(csr_ops, grid_ops);
        assert_eq!(csr_tiles, grid_tiles);
        assert_eq!(scratch.dirty_tile_count(), binner.tile_count());

        // Verify per-tile CSR slices match TileGrid tile-by-tile, including painter's order.
        for ty in 0..binner.tiles_y() {
            for tx in 0..binner.tiles_x() {
                let idx = (ty * binner.tiles_x() + tx) as usize;
                let tile = grid.tile(tx, ty).unwrap();
                assert_eq!(scratch.tile_ops(tx, ty).unwrap(), tile.op_indices.as_slice());
                assert_eq!(scratch.tile_opaque_covered(idx), tile.opaque_covered);
                assert_eq!(scratch.tile_occluded_windows(idx), tile.occluded_windows);
                assert_eq!(scratch.tile_culled_ops(idx), tile.culled_ops);
                assert!(scratch.tile_is_dirty(idx));
            }
        }

        // Tile (0, 0) has bg (z=0) first, then mid's clip_push + solid_rect + clip_pop + rounded_rect (z=5).
        let t00 = scratch.tile_ops(0, 0).unwrap();
        assert_eq!(t00.len(), 5);
        assert_eq!(scratch.global_ops()[t00[0] as usize].primary_color(), Rgba8::rgb(20, 30, 40));
        assert_eq!(scratch.global_ops()[t00[1] as usize].kind(), Some(SceneOpKind::ClipPush));
        assert_eq!(scratch.global_ops()[t00[2] as usize].primary_color(), Rgba8::new(200, 40, 40, 128));
        assert_eq!(scratch.global_ops()[t00[3] as usize].kind(), Some(SceneOpKind::ClipPop));
        assert_eq!(scratch.global_ops()[t00[4] as usize].kind(), Some(SceneOpKind::RoundedRect));

        // Tile (2, 0) is opaquely covered by front (z=10), so bg and mid are occluded.
        let t20 = scratch.tile_ops(2, 0).unwrap();
        assert_eq!(t20.len(), 1);
        assert_eq!(scratch.global_ops()[t20[0] as usize].primary_color(), Rgba8::rgb(240, 220, 60));
    }

    #[test]
    fn csr_scratch_zero_reallocation_in_steady_state() {
        let binner = TileBinner::new(128, 64); // 8x4 = 32 tiles
        let scenes = build_multi_window_scene();
        let layers = [
            WindowLayer::new(10, 0, &scenes[0]),
            WindowLayer::new(20, 5, &scenes[1]),
            WindowLayer::new(30, 10, &scenes[2]),
        ];

        let mut scratch = TileBinnerScratch::for_binner(&binner);
        let mut ops_out = Vec::new();
        let mut tiles_out = Vec::new();

        // Warmup frame.
        binner.bin_windows_into(&layers, &mut scratch);
        scratch.pack_into(&mut ops_out, &mut tiles_out);

        let snapshot = |s: &TileBinnerScratch, ops: &Vec<u32>, tiles: &Vec<u32>| {
            [
                (s.global_ops.as_ptr() as usize, s.global_ops.capacity()),
                (s.csr_offsets.as_ptr() as usize, s.csr_offsets.capacity()),
                (s.csr_op_indices.as_ptr() as usize, s.csr_op_indices.capacity()),
                (s.chunk_ops.as_ptr() as usize, s.chunk_ops.capacity()),
                (s.chunk_nodes.as_ptr() as usize, s.chunk_nodes.capacity()),
                (s.order.as_ptr() as usize, s.order.capacity()),
                (ops.as_ptr() as usize, ops.capacity()),
                (tiles.as_ptr() as usize, tiles.capacity()),
            ]
        };

        let ptrs_and_caps = snapshot(&scratch, &ops_out, &tiles_out);
        let expected_ops = ops_out.clone();
        let expected_tiles = tiles_out.clone();

        // Steady-state frames: zero buffer reallocations and bit-identical output.
        for _ in 0..5 {
            binner.bin_windows_into(&layers, &mut scratch);
            scratch.pack_into(&mut ops_out, &mut tiles_out);

            assert_eq!(ops_out, expected_ops);
            assert_eq!(tiles_out, expected_tiles);
            assert_eq!(
                snapshot(&scratch, &ops_out, &tiles_out),
                ptrs_and_caps,
                "steady-state CSR binning/packing must not reallocate any buffer"
            );
        }
    }

    #[test]
    fn dirty_rect_tile_culling_skips_clean_tiles_and_matches_full_frame_on_dirty_tiles() {
        let binner = TileBinner::new(64, 48); // 4x3 = 12 tiles
        let scenes = build_multi_window_scene();
        let layers = [
            WindowLayer::new(10, 0, &scenes[0]),
            WindowLayer::new(20, 5, &scenes[1]),
            WindowLayer::new(30, 10, &scenes[2]),
        ];

        let mut full = TileBinnerScratch::for_binner(&binner);
        binner.bin_windows_into(&layers, &mut full);

        // 1. Single small dirty rect covering only tile (0, 0) and tile (1, 0) (pixels x=4..20, y=2..14).
        let mut dirty = TileBinnerScratch::for_binner(&binner);
        binner.bin_windows_dirty_into(&layers, &[RectI32::new(4, 2, 16, 12)], &mut dirty);
        assert_eq!(dirty.dirty_tile_count(), 2);
        assert_eq!(dirty.stats().active_tiles, 2);

        for ty in 0..binner.tiles_y() {
            for tx in 0..binner.tiles_x() {
                let idx = (ty * binner.tiles_x() + tx) as usize;
                let expected_dirty = ty == 0 && (tx == 0 || tx == 1);
                assert_eq!(dirty.tile_is_dirty(idx), expected_dirty);
                if expected_dirty {
                    assert_eq!(
                        dirty.tile_ops(tx, ty).unwrap(),
                        full.tile_ops(tx, ty).unwrap(),
                        "dirty tile ({tx}, {ty}) must match full-frame binning"
                    );
                } else {
                    assert!(
                        dirty.tile_ops(tx, ty).unwrap().is_empty(),
                        "clean tile ({tx}, {ty}) must have 0 binned ops"
                    );
                }
            }
        }

        // 2. Disjoint dirty rects: (0, 0) and (3, 2), plus partially offscreen rect.
        binner.bin_windows_dirty_into(
            &layers,
            &[
                RectI32::new(-10, -10, 14, 14), // clamps to [0..4, 0..4] -> tile (0, 0)
                RectI32::new(50, 34, 40, 40),   // clamps to [50..64, 34..48] -> tile (3, 2)
            ],
            &mut dirty,
        );
        assert_eq!(dirty.dirty_tile_count(), 2);
        assert_eq!(dirty.tile_ops(0, 0), full.tile_ops(0, 0));
        assert_eq!(dirty.tile_ops(3, 2), full.tile_ops(3, 2));
        assert!(dirty.tile_ops(1, 1).unwrap().is_empty());

        // 3. Empty damage list skips all tiles cleanly.
        binner.bin_windows_dirty_into(&layers, &[], &mut dirty);
        assert_eq!(dirty.dirty_tile_count(), 0);
        assert_eq!(dirty.stats().active_tiles, 0);
        assert!(dirty.csr_op_indices().is_empty());

        // 4. Full-screen dirty rect matches full-frame binning bit-for-bit.
        binner.bin_windows_dirty_into(&layers, &[RectI32::new(0, 0, 64, 48)], &mut dirty);
        assert_eq!(dirty.dirty_tile_count(), binner.tile_count());
        assert_eq!(dirty.stats(), full.stats());
        let mut full_ops = Vec::new();
        let mut full_tiles = Vec::new();
        let mut dirty_ops = Vec::new();
        let mut dirty_tiles = Vec::new();
        full.pack_into(&mut full_ops, &mut full_tiles);
        dirty.pack_into(&mut dirty_ops, &mut dirty_tiles);
        assert_eq!(dirty_ops, full_ops);
        assert_eq!(dirty_tiles, full_tiles);
    }
}
