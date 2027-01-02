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

/// Sentinel rank indicating a tile is not opaquely covered by any window.
const RANK_NONE: u32 = u32::MAX;

/// Sentinel link index indicating the end of a per-depth clip-tile list.
const LINK_NONE: u32 = u32::MAX;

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
            let idx = (tile_y as usize) * (self.tiles_x as usize) + (tile_x as usize);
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
        let needed = self.global_ops.len().saturating_mul(8);
        out.clear();
        if out.capacity() < needed {
            out.reserve(needed - out.capacity());
        }
        out.resize(needed, 0);
        for (dst, op) in out.chunks_exact_mut(8).zip(self.global_ops.iter()) {
            dst.copy_from_slice(&op.to_words());
        }
    }

    /// Pack [`Self::global_ops`] into a flat `u32` GPU SSBO (`8` words per op).
    pub fn pack_ops_buffer(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.global_ops.len().saturating_mul(8));
        self.pack_ops_into(&mut out);
        out
    }

    /// Pack all tile headers and op-index lists into a flat `u32` GPU SSBO,
    /// reusing `out`'s existing allocation:
    /// - Words `[0 .. 2 * tile_count)`: `(offset, count)` per tile
    /// - Words `[2 * tile_count ..]`: concatenated `op_indices`
    pub fn pack_tile_into(&self, out: &mut Vec<u32>) {
        let header_words = self.tiles.len().saturating_mul(2);
        let total_indices: usize = self.tiles.iter().map(|t| t.op_indices.len()).sum();
        let needed = header_words.saturating_add(total_indices);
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
        let header_words = self.tiles.len().saturating_mul(2);
        let total_indices: usize = self.tiles.iter().map(|t| t.op_indices.len()).sum();
        let mut out = Vec::with_capacity(header_words.saturating_add(total_indices));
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

/// Pre-processed screen-space op metadata with exact precomputed tile ranges.
#[derive(Clone, Copy, Debug)]
struct PreparedOp {
    global_idx: u32,
    kind: SceneOpKind,
    /// Exact tile range intersecting `clipped_visual` (clamped to dirty bbox).
    /// Empty when `tx0 >= tx1 || ty0 >= ty1`.
    tx0: u32,
    ty0: u32,
    tx1: u32,
    ty1: u32,
    /// Exact tile range completely covered by `opaque_cover` (clamped to dirty bbox).
    /// Empty when `cov_tx0 >= cov_tx1 || cov_ty0 >= cov_ty1`.
    cov_tx0: u32,
    cov_ty0: u32,
    cov_tx1: u32,
    cov_ty1: u32,
}

/// Per-window scatter plan saved between Pass 1 (counting + occlusion) and
/// Pass 2 (back-to-front direct CSR scatter).
#[derive(Clone, Copy, Debug)]
struct WindowPlan {
    rank: u32,
    prep_start: u32,
    prep_end: u32,
    has_clips: bool,
    fully_unoccluded: bool,
    synth_pop_idx: u32,
}

/// Reusable zero-allocation CSR / flat-offset arena for [`TileBinner`].
///
/// Uses 64-bit tile bitsets (`opaque_bits`, `dirty_bits`), op-driven tile
/// scattering (`O(sum(op_tile_area))` instead of `O(tiles * ops)`), and direct
/// 2-pass count + back-to-front CSR scatter with zero intermediate chunk lists
/// and zero steady-state heap allocations.
#[derive(Clone, Debug, Default)]
pub struct TileBinnerScratch {
    screen_width: u32,
    screen_height: u32,
    tiles_x: u32,
    tiles_y: u32,

    // Packed front-to-back window sort keys: (!z_ord_biased << 32) | !idx.
    order_keys: Vec<u64>,
    order_scratch: Vec<u64>,
    window_visible: Vec<bool>,
    prepared: Vec<PreparedOp>,
    win_plans: Vec<WindowPlan>,
    clip_stack: Vec<(RectI32, bool)>,
    active_pushes: Vec<u32>,
    depth_head: Vec<u32>,
    clip_links: Vec<(u32, u32)>,
    clip_flat_tiles: Vec<u32>,

    // Per-tile flat metadata arrays (length = tiles_x * tiles_y) & 64-bit bitsets.
    tile_occluding_rank: Vec<u32>,
    tile_op_counts: Vec<u32>,
    tile_write_cursor: Vec<u32>,
    tile_occluded_windows: Vec<u32>,
    tile_culled_ops: Vec<u32>,
    tile_emitted_depth: Vec<u16>,
    opaque_bits: Vec<u64>,
    dirty_bits: Vec<u64>,

    // Bounding box of tiles touched in the previous frame so partial dirty-rect
    // frames clear only previously touched tiles instead of the entire 4K grid.
    prev_dirty_box: (u32, u32, u32, u32),
    prev_was_full: bool,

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
        let tile_words = tile_count.div_ceil(64);
        Self {
            screen_width: binner.screen_width,
            screen_height: binner.screen_height,
            tiles_x: binner.tiles_x,
            tiles_y: binner.tiles_y,
            order_keys: Vec::with_capacity(16),
            order_scratch: Vec::new(),
            window_visible: Vec::with_capacity(16),
            prepared: Vec::with_capacity(256),
            win_plans: Vec::with_capacity(16),
            clip_stack: Vec::with_capacity(8),
            active_pushes: Vec::with_capacity(8),
            depth_head: Vec::with_capacity(8),
            clip_links: Vec::with_capacity(tile_count.min(4096)),
            clip_flat_tiles: Vec::with_capacity(tile_count.min(8192)),
            tile_occluding_rank: alloc::vec![RANK_NONE; tile_count],
            tile_op_counts: alloc::vec![0u32; tile_count],
            tile_write_cursor: alloc::vec![0u32; tile_count],
            tile_occluded_windows: alloc::vec![0u32; tile_count],
            tile_culled_ops: alloc::vec![0u32; tile_count],
            tile_emitted_depth: alloc::vec![0u16; tile_count],
            opaque_bits: alloc::vec![0u64; tile_words],
            dirty_bits: alloc::vec![0u64; tile_words],
            prev_dirty_box: (0, 0, 0, 0),
            prev_was_full: false,
            global_ops: Vec::with_capacity(512),
            csr_offsets: alloc::vec![0u32; tile_count.saturating_add(1)],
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
            let idx = (tile_y as usize) * (self.tiles_x as usize) + (tile_x as usize);
            Some(self.tile_ops_by_index(idx))
        } else {
            None
        }
    }

    /// Painter-ordered op indices for flat row-major `tile_idx`.
    #[inline]
    pub fn tile_ops_by_index(&self, tile_idx: usize) -> &[u32] {
        if tile_idx + 1 >= self.csr_offsets.len() {
            return &[];
        }
        let start = self.csr_offsets[tile_idx] as usize;
        let end = self.csr_offsets[tile_idx + 1] as usize;
        self.csr_op_indices.get(start..end).unwrap_or(&[])
    }

    /// Returns `true` if tile `tile_idx` is completely covered by an opaque primitive.
    #[inline]
    pub fn tile_opaque_covered(&self, tile_idx: usize) -> bool {
        if tile_idx >= self.tile_op_counts.len() {
            return false;
        }
        let w = tile_idx >> 6;
        let b = tile_idx & 63;
        ((self.opaque_bits[w] >> b) & 1) != 0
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
        if tile_idx >= self.tile_op_counts.len() {
            return false;
        }
        let w = tile_idx >> 6;
        let b = tile_idx & 63;
        ((self.dirty_bits[w] >> b) & 1) != 0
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
            chunk_ops_ptr: self.tile_write_cursor.as_ptr() as usize,
            chunk_ops_cap: self.tile_write_cursor.capacity(),
            chunk_nodes_ptr: self.opaque_bits.as_ptr() as usize,
            chunk_nodes_cap: self.opaque_bits.capacity(),
            order_ptr: self.order_keys.as_ptr() as usize,
            order_cap: self.order_keys.capacity(),
            prepared_ptr: self.prepared.as_ptr() as usize,
            prepared_cap: self.prepared.capacity(),
            tile_head_chunk_ptr: self.tile_occluding_rank.as_ptr() as usize,
            tile_head_chunk_cap: self.tile_occluding_rank.capacity(),
            tile_dirty_ptr: self.dirty_bits.as_ptr() as usize,
            tile_dirty_cap: self.dirty_bits.capacity(),
        }
    }

    /// Pack [`Self::global_ops`] into a flat `u32` GPU SSBO (`8` words per op),
    /// reusing `out`'s existing allocation.
    pub fn pack_ops_into(&self, out: &mut Vec<u32>) {
        let needed = self.global_ops.len().saturating_mul(8);
        out.clear();
        if out.capacity() < needed {
            out.reserve(needed - out.capacity());
        }
        out.resize(needed, 0);
        for (dst, op) in out.chunks_exact_mut(8).zip(self.global_ops.iter()) {
            dst.copy_from_slice(&op.to_words());
        }
    }

    /// Pack CSR tile headers `(offset, count)` and concatenated `op_indices` into
    /// a flat `u32` GPU SSBO, reusing `out`'s existing allocation with a single
    /// bulk copy of [`Self::csr_op_indices`].
    pub fn pack_tile_into(&self, out: &mut Vec<u32>) {
        let tile_count = self.tile_count();
        let header_words = tile_count.saturating_mul(2);
        let needed = header_words.saturating_add(self.csr_op_indices.len());
        out.clear();
        if out.capacity() < needed {
            out.reserve(needed - out.capacity());
        }
        out.resize(header_words, 0);
        let header_u32 = header_words as u32;
        for (pair, win) in out.chunks_exact_mut(2).zip(self.csr_offsets.windows(2)) {
            let start = win[0];
            let end = win[1];
            pair[0] = header_u32.wrapping_add(start);
            pair[1] = end.wrapping_sub(start);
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
                let idx = (ty as usize) * (self.tiles_x as usize) + (tx as usize);
                let ops = self.tile_ops_by_index(idx);
                let mut op_indices = Vec::with_capacity(ops.len());
                op_indices.extend_from_slice(ops);
                tiles.push(TileBin {
                    tile_x: tx as u16,
                    tile_y: ty as u16,
                    op_indices,
                    occluded_windows: self.tile_occluded_windows[idx],
                    culled_ops: self.tile_culled_ops[idx],
                    opaque_covered: self.tile_opaque_covered(idx),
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

/// Compute 64-bit word range `(w0, w1, lo_mask, hi_mask)` for a non-empty bit span `[start, end)`.
#[inline]
const fn bit_range_words(start: usize, end: usize) -> (usize, usize, u64, u64) {
    let w0 = start >> 6;
    let w1 = (end - 1) >> 6;
    let lo_mask = u64::MAX << (start & 63);
    let hi_rem = end & 63;
    let hi_mask = if hi_rem == 0 {
        u64::MAX
    } else {
        (1u64 << hi_rem) - 1
    };
    (w0, w1, lo_mask, hi_mask)
}

/// Clear all bits in `[start, end)` inside `bits`.
#[inline]
fn bitset_clear_range(bits: &mut [u64], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let (w0, w1, lo_mask, hi_mask) = bit_range_words(start, end);
    if w0 == w1 {
        bits[w0] &= !(lo_mask & hi_mask);
    } else {
        bits[w0] &= !lo_mask;
        for w in &mut bits[w0 + 1..w1] {
            *w = 0;
        }
        bits[w1] &= !hi_mask;
    }
}

/// Set all bits in `[start, end)` inside `bits`, returning how many 0->1 transitions occurred.
#[inline]
fn bitset_set_range_count(bits: &mut [u64], start: usize, end: usize) -> usize {
    if start >= end {
        return 0;
    }
    let (w0, w1, lo_mask, hi_mask) = bit_range_words(start, end);
    if w0 == w1 {
        let mask = lo_mask & hi_mask;
        let old = bits[w0];
        bits[w0] = old | mask;
        (mask & !old).count_ones() as usize
    } else {
        let old0 = bits[w0];
        bits[w0] = old0 | lo_mask;
        let mut added = (lo_mask & !old0).count_ones() as usize;
        for w in &mut bits[w0 + 1..w1] {
            let old = *w;
            *w = u64::MAX;
            added += (!old).count_ones() as usize;
        }
        let old1 = bits[w1];
        bits[w1] = old1 | hi_mask;
        added += (hi_mask & !old1).count_ones() as usize;
        added
    }
}

/// Sort packed window keys `(key_hi << 32) | key_lo` ascending in-place.
///
/// Keys are constructed in reverse input index order so `key_lo` is already
/// ascending. Common desktop cases (already-sorted, reverse-sorted, `<= 32`
/// windows) complete in linear or tiny insertion-sort time; large window counts
/// (`>= 128`) run a 4-pass LSD radix sort over the upper 32 bits (`z_order`),
/// skipping constant bytes.
fn sort_window_keys(keys: &mut Vec<u64>, scratch: &mut Vec<u64>) {
    let n = keys.len();
    if n <= 1 {
        return;
    }

    // Fast O(N) check for already-sorted or reverse-sorted z-orders.
    let mut is_asc = true;
    let mut is_desc = true;
    for i in 1..n {
        if keys[i - 1] > keys[i] {
            is_asc = false;
        }
        if keys[i - 1] < keys[i] {
            is_desc = false;
        }
        if !is_asc && !is_desc {
            break;
        }
    }
    if is_asc {
        return;
    }
    if is_desc {
        keys.reverse();
        return;
    }

    if n <= 32 {
        for i in 1..n {
            let k = keys[i];
            let mut j = i;
            while j > 0 && keys[j - 1] > k {
                keys[j] = keys[j - 1];
                j -= 1;
            }
            keys[j] = k;
        }
        return;
    }

    if n < 128 {
        keys.sort_unstable();
        return;
    }

    // 4-pass LSD radix sort on upper 32 bits (key_lo is already strictly ascending).
    scratch.clear();
    if scratch.capacity() < n {
        scratch.reserve(n - scratch.capacity());
    }
    scratch.resize(n, 0);

    let mut from_keys = true;
    for byte_idx in 0..4u32 {
        let shift = 32 + byte_idx * 8;
        let src: &[u64] = if from_keys { keys } else { scratch };
        let first_b = ((src[0] >> shift) & 0xFF) as usize;
        let mut counts = [0usize; 256];
        let mut all_same = true;
        for &k in src {
            let b = ((k >> shift) & 0xFF) as usize;
            counts[b] += 1;
            if b != first_b {
                all_same = false;
            }
        }
        if all_same {
            continue;
        }
        let mut sum = 0usize;
        for c in &mut counts {
            let cnt = *c;
            *c = sum;
            sum += cnt;
        }
        if from_keys {
            for &k in keys.iter() {
                let b = ((k >> shift) & 0xFF) as usize;
                let dst_idx = counts[b];
                scratch[dst_idx] = k;
                counts[b] = dst_idx + 1;
            }
        } else {
            for &k in scratch.iter() {
                let b = ((k >> shift) & 0xFF) as usize;
                let dst_idx = counts[b];
                keys[dst_idx] = k;
                counts[b] = dst_idx + 1;
            }
        }
        from_keys = !from_keys;
    }
    if !from_keys {
        keys.copy_from_slice(&scratch[..n]);
    }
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
        (self.tiles_x as usize).saturating_mul(self.tiles_y as usize)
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
        let tile_words = tile_count.div_ceil(64);
        let tiles_x_usize = self.tiles_x as usize;
        let use_dirty_mask = dirty_rects.is_some();

        // Ensure per-tile buffers are sized and clean without reallocating in steady state.
        let dims_changed = scratch.tiles_x != self.tiles_x
            || scratch.tiles_y != self.tiles_y
            || scratch.tile_op_counts.len() != tile_count
            || scratch.opaque_bits.len() != tile_words;

        scratch.screen_width = self.screen_width;
        scratch.screen_height = self.screen_height;
        scratch.tiles_x = self.tiles_x;
        scratch.tiles_y = self.tiles_y;

        if dims_changed {
            scratch.tile_occluding_rank.clear();
            scratch.tile_occluding_rank.resize(tile_count, RANK_NONE);
            scratch.tile_op_counts.clear();
            scratch.tile_op_counts.resize(tile_count, 0);
            scratch.tile_write_cursor.clear();
            scratch.tile_write_cursor.resize(tile_count, 0);
            scratch.tile_occluded_windows.clear();
            scratch.tile_occluded_windows.resize(tile_count, 0);
            scratch.tile_culled_ops.clear();
            scratch.tile_culled_ops.resize(tile_count, 0);
            scratch.tile_emitted_depth.clear();
            scratch.tile_emitted_depth.resize(tile_count, 0);
            scratch.opaque_bits.clear();
            scratch.opaque_bits.resize(tile_words, 0);
            scratch.dirty_bits.clear();
            scratch.dirty_bits.resize(tile_words, 0);
            scratch.csr_offsets.clear();
            scratch.csr_offsets.resize(tile_count.saturating_add(1), 0);
        } else if scratch.prev_was_full {
            scratch.tile_occluding_rank.fill(RANK_NONE);
            scratch.tile_op_counts.fill(0);
            scratch.tile_occluded_windows.fill(0);
            scratch.tile_culled_ops.fill(0);
            scratch.opaque_bits.fill(0);
            if use_dirty_mask {
                scratch.dirty_bits.fill(0);
            }
        } else {
            let (px0, py0, px1, py1) = scratch.prev_dirty_box;
            if px0 < px1 && py0 < py1 {
                for ty in py0..py1 {
                    let row = (ty as usize) * tiles_x_usize;
                    let s = row + px0 as usize;
                    let e = row + px1 as usize;
                    scratch.tile_occluding_rank[s..e].fill(RANK_NONE);
                    scratch.tile_op_counts[s..e].fill(0);
                    scratch.tile_occluded_windows[s..e].fill(0);
                    scratch.tile_culled_ops[s..e].fill(0);
                    bitset_clear_range(&mut scratch.opaque_bits, s, e);
                    if use_dirty_mask {
                        bitset_clear_range(&mut scratch.dirty_bits, s, e);
                    }
                }
            }
        }

        scratch.global_ops.clear();
        scratch.prepared.clear();
        scratch.win_plans.clear();

        // Populate dirty-tile bitset and aggregate dirty tile bounding box.
        let (dirty_tx0, dirty_ty0, dirty_tx1, dirty_ty1, dirty_tile_count) = match dirty_rects {
            None => {
                if tile_count > 0 {
                    if !scratch.prev_was_full || dims_changed {
                        scratch.dirty_bits.fill(u64::MAX);
                        let rem = tile_count & 63;
                        if rem != 0 {
                            scratch.dirty_bits[tile_words - 1] = (1u64 << rem) - 1;
                        }
                    }
                }
                (0u32, 0u32, self.tiles_x, self.tiles_y, tile_count)
            }
            Some(rects) => {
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
                    let rx0 = (r.x.max(0) as u32) >> 4;
                    let ry0 = (r.y.max(0) as u32) >> 4;
                    let rx1 = ((r.right().max(0) as u32).div_ceil(TILE_SIZE)).min(self.tiles_x);
                    let ry1 = ((r.bottom().max(0) as u32).div_ceil(TILE_SIZE)).min(self.tiles_y);
                    if rx0 >= rx1 || ry0 >= ry1 {
                        continue;
                    }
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
                        let row = (ty as usize) * tiles_x_usize;
                        count += bitset_set_range_count(
                            &mut scratch.dirty_bits,
                            row + rx0 as usize,
                            row + rx1 as usize,
                        );
                    }
                }
                (d_tx0, d_ty0, d_tx1, d_ty1, count)
            }
        };
        scratch.dirty_tile_count = dirty_tile_count;
        scratch.prev_was_full = !use_dirty_mask && tile_count > 0;
        scratch.prev_dirty_box = if dirty_tile_count > 0 {
            (dirty_tx0, dirty_ty0, dirty_tx1, dirty_ty1)
        } else {
            (0, 0, 0, 0)
        };

        // Fast exit when there are zero dirty tiles or zero screen tiles.
        if dirty_tile_count == 0 || tile_count == 0 {
            let total_input_ops: usize = windows.iter().map(|w| w.scene.ops().len()).sum();
            let non_empty_windows = windows.iter().filter(|w| !w.scene.ops().is_empty()).count();
            scratch.csr_offsets.fill(0);
            scratch.csr_op_indices.clear();
            scratch.stats = BinningStats {
                total_windows: windows.len(),
                visible_windows: 0,
                fully_occluded_windows: non_empty_windows,
                total_input_ops,
                binned_op_refs: 0,
                culled_ops: 0,
                occluded_window_tile_skips: 0,
                opaque_covered_tiles: 0,
                active_tiles: 0,
            };
            return;
        }

        // Build packed front-to-back sort keys (iterating in reverse so tie-breaker `!idx`
        // starts strictly ascending -> O(N) fast path for ascending z_order lists!).
        scratch.order_keys.clear();
        if scratch.order_keys.capacity() < windows.len() {
            scratch
                .order_keys
                .reserve(windows.len() - scratch.order_keys.capacity());
        }
        for i in (0..windows.len()).rev() {
            let uz = (windows[i].z_order as u32) ^ 0x8000_0000;
            let key = ((!uz as u64) << 32) | (!(i as u32) as u64);
            scratch.order_keys.push(key);
        }
        sort_window_keys(&mut scratch.order_keys, &mut scratch.order_scratch);

        scratch.window_visible.clear();
        scratch.window_visible.resize(windows.len(), false);

        let mut total_input_ops = 0usize;
        let mut total_culled_ops = 0u64;
        let mut total_occluded_skips = 0u64;
        let mut remaining_uncovered = dirty_tile_count;
        let mut opaque_covered_tiles = 0usize;

        // Deferred full-screen occlusion accumulators (collapses N fully-occluded
        // fullscreen background windows into a single SIMD pass).
        let mut bulk_full_occ_wins = 0u32;
        let mut bulk_full_culled_ops = 0u32;

        // =====================================================================
        // PASS 1 (Front-to-Back): Prepare ops, count tile refs, mark occlusion.
        // =====================================================================
        for rank in 0..scratch.order_keys.len() {
            let w_idx = !(scratch.order_keys[rank] as u32) as usize;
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

            let prep_start = scratch.prepared.len();
            scratch.clip_stack.clear();
            let mut win_min_x = i32::MAX;
            let mut win_min_y = i32::MAX;
            let mut win_max_x = i32::MIN;
            let mut win_max_y = i32::MIN;
            let mut has_clips = false;
            let mut valid_ops = 0usize;

            let all_occluded_already = remaining_uncovered == 0;

            for &raw_op in ops {
                let Some(kind) = raw_op.kind() else {
                    continue;
                };
                valid_ops += 1;
                let op = raw_op.translated(dx, dy);
                let global_idx = scratch.global_ops.len() as u32;
                scratch.global_ops.push(op);

                match kind {
                    SceneOpKind::ClipPush => {
                        has_clips = true;
                        let raw_rect = op.bounds();
                        let rounded = {
                            let r = op.corner_radius();
                            r.is_finite() && r > 0.0
                        };
                        let eff = match scratch.clip_stack.last() {
                            Some(&(prev, prev_rounded)) => {
                                (prev.intersect(raw_rect), prev_rounded || rounded)
                            }
                            None => (raw_rect.intersect(screen_rect), rounded),
                        };
                        scratch.clip_stack.push(eff);
                        if !all_occluded_already {
                            scratch.prepared.push(PreparedOp {
                                global_idx,
                                kind,
                                tx0: 0,
                                ty0: 0,
                                tx1: 0,
                                ty1: 0,
                                cov_tx0: 0,
                                cov_ty0: 0,
                                cov_tx1: 0,
                                cov_ty1: 0,
                            });
                        }
                    }
                    SceneOpKind::ClipPop => {
                        has_clips = true;
                        let _ = scratch.clip_stack.pop();
                        if !all_occluded_already {
                            scratch.prepared.push(PreparedOp {
                                global_idx,
                                kind,
                                tx0: 0,
                                ty0: 0,
                                tx1: 0,
                                ty1: 0,
                                cov_tx0: 0,
                                cov_ty0: 0,
                                cov_tx1: 0,
                                cov_ty1: 0,
                            });
                        }
                    }
                    _ => {
                        let (active_clip, clip_rounded) = scratch
                            .clip_stack
                            .last()
                            .copied()
                            .unwrap_or((screen_rect, false));
                        let vis = op.visual_bounds().intersect(active_clip);
                        let (op_tx0, op_ty0, op_tx1, op_ty1) = if !vis.is_empty() {
                            let vr = vis.right();
                            let vb = vis.bottom();
                            if vis.x < win_min_x {
                                win_min_x = vis.x;
                            }
                            if vis.y < win_min_y {
                                win_min_y = vis.y;
                            }
                            if vr > win_max_x {
                                win_max_x = vr;
                            }
                            if vb > win_max_y {
                                win_max_y = vb;
                            }
                            if all_occluded_already {
                                (0, 0, 0, 0)
                            } else {
                                let x0 = ((vis.x.max(0) as u32) >> 4).max(dirty_tx0);
                                let y0 = ((vis.y.max(0) as u32) >> 4).max(dirty_ty0);
                                let x1 = ((vr.max(0) as u32).div_ceil(TILE_SIZE))
                                    .min(self.tiles_x)
                                    .min(dirty_tx1);
                                let y1 = ((vb.max(0) as u32).div_ceil(TILE_SIZE))
                                    .min(self.tiles_y)
                                    .min(dirty_ty1);
                                (x0, y0, x1, y1)
                            }
                        } else {
                            (0, 0, 0, 0)
                        };

                        if !all_occluded_already {
                            let (cov_tx0, cov_ty0, cov_tx1, cov_ty1) = if clip_rounded {
                                (0, 0, 0, 0)
                            } else if let Some(cov) = op
                                .opaque_inner_rect()
                                .map(|r| r.intersect(active_clip))
                                .filter(|r| !r.is_empty())
                            {
                                let cx0 = ((cov.x.max(0) as u32).div_ceil(TILE_SIZE)).max(dirty_tx0);
                                let cy0 = ((cov.y.max(0) as u32).div_ceil(TILE_SIZE)).max(dirty_ty0);
                                let cx1 = ((cov.right().max(0) as u32) >> 4)
                                    .min(self.tiles_x)
                                    .min(dirty_tx1);
                                let cy1 = ((cov.bottom().max(0) as u32) >> 4)
                                    .min(self.tiles_y)
                                    .min(dirty_ty1);
                                (cx0, cy0, cx1, cy1)
                            } else {
                                (0, 0, 0, 0)
                            };
                            scratch.prepared.push(PreparedOp {
                                global_idx,
                                kind,
                                tx0: op_tx0,
                                ty0: op_ty0,
                                tx1: op_tx1,
                                ty1: op_ty1,
                                cov_tx0,
                                cov_ty0,
                                cov_tx1,
                                cov_ty1,
                            });
                        }
                    }
                }
            }

            if win_min_x >= win_max_x || win_min_y >= win_max_y {
                scratch.prepared.truncate(prep_start);
                continue;
            }

            let tx0 = ((win_min_x.max(0) as u32) >> 4).max(dirty_tx0);
            let ty0 = ((win_min_y.max(0) as u32) >> 4).max(dirty_ty0);
            let tx1 = ((win_max_x.max(0) as u32).div_ceil(TILE_SIZE))
                .min(self.tiles_x)
                .min(dirty_tx1);
            let ty1 = ((win_max_y.max(0) as u32).div_ceil(TILE_SIZE))
                .min(self.tiles_y)
                .min(dirty_ty1);

            if tx0 >= tx1 || ty0 >= ty1 {
                scratch.prepared.truncate(prep_start);
                continue;
            }

            let valid_ops_u32 = valid_ops as u32;

            // Fast path: every dirty tile on screen is ALREADY opaquely covered!
            if all_occluded_already {
                if !use_dirty_mask
                    && tx0 == 0
                    && ty0 == 0
                    && tx1 == self.tiles_x
                    && ty1 == self.tiles_y
                {
                    bulk_full_occ_wins = bulk_full_occ_wins.saturating_add(1);
                    bulk_full_culled_ops = bulk_full_culled_ops.saturating_add(valid_ops_u32);
                    let skipped = tile_count as u64;
                    total_occluded_skips += skipped;
                    total_culled_ops += skipped * (valid_ops as u64);
                } else {
                    for ty in ty0..ty1 {
                        let row = (ty as usize) * tiles_x_usize;
                        let s = row + tx0 as usize;
                        let e = row + tx1 as usize;
                        if !use_dirty_mask {
                            for v in &mut scratch.tile_occluded_windows[s..e] {
                                *v = v.saturating_add(1);
                            }
                            for v in &mut scratch.tile_culled_ops[s..e] {
                                *v = v.saturating_add(valid_ops_u32);
                            }
                            let skipped = (e - s) as u64;
                            total_occluded_skips += skipped;
                            total_culled_ops += skipped * (valid_ops as u64);
                        } else {
                            let (w0, w1, lo_mask, hi_mask) = bit_range_words(s, e);
                            for w in w0..=w1 {
                                let mut m = u64::MAX;
                                if w == w0 {
                                    m &= lo_mask;
                                }
                                if w == w1 {
                                    m &= hi_mask;
                                }
                                let mut occ = m & scratch.dirty_bits[w];
                                if occ == 0 {
                                    continue;
                                }
                                let base = w << 6;
                                let cnt = occ.count_ones() as u64;
                                total_occluded_skips += cnt;
                                total_culled_ops += cnt * (valid_ops as u64);
                                if occ == u64::MAX {
                                    for v in &mut scratch.tile_occluded_windows[base..base + 64] {
                                        *v = v.saturating_add(1);
                                    }
                                    for v in &mut scratch.tile_culled_ops[base..base + 64] {
                                        *v = v.saturating_add(valid_ops_u32);
                                    }
                                } else {
                                    while occ != 0 {
                                        let idx = base + occ.trailing_zeros() as usize;
                                        scratch.tile_occluded_windows[idx] =
                                            scratch.tile_occluded_windows[idx].saturating_add(1);
                                        scratch.tile_culled_ops[idx] =
                                            scratch.tile_culled_ops[idx].saturating_add(valid_ops_u32);
                                        occ &= occ - 1;
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }

            let prep_end = scratch.prepared.len();

            // Account for tiles within this window's bbox already occluded by earlier windows,
            // and track whether ANY tile in this window's bbox was occluded!
            let mut win_any_occluded = false;
            if opaque_covered_tiles > 0 {
                for ty in ty0..ty1 {
                    let row = (ty as usize) * tiles_x_usize;
                    let s = row + tx0 as usize;
                    let e = row + tx1 as usize;
                    let (w0, w1, lo_mask, hi_mask) = bit_range_words(s, e);
                    for w in w0..=w1 {
                        let mut m = u64::MAX;
                        if w == w0 {
                            m &= lo_mask;
                        }
                        if w == w1 {
                            m &= hi_mask;
                        }
                        let mut occ = m & scratch.opaque_bits[w];
                        if use_dirty_mask {
                            occ &= scratch.dirty_bits[w];
                        }
                        if occ == 0 {
                            continue;
                        }
                        win_any_occluded = true;
                        let base = w << 6;
                        let cnt = occ.count_ones() as u64;
                        total_occluded_skips += cnt;
                        total_culled_ops += cnt * (valid_ops as u64);
                        if occ == u64::MAX {
                            for v in &mut scratch.tile_occluded_windows[base..base + 64] {
                                *v = v.saturating_add(1);
                            }
                            for v in &mut scratch.tile_culled_ops[base..base + 64] {
                                *v = v.saturating_add(valid_ops_u32);
                            }
                        } else {
                            while occ != 0 {
                                let idx = base + occ.trailing_zeros() as usize;
                                scratch.tile_occluded_windows[idx] =
                                    scratch.tile_occluded_windows[idx].saturating_add(1);
                                scratch.tile_culled_ops[idx] =
                                    scratch.tile_culled_ops[idx].saturating_add(valid_ops_u32);
                                occ &= occ - 1;
                            }
                        }
                    }
                }
            }

            // Count ops hitting unoccluded dirty tiles using op-driven tile iteration!
            let mut win_visible = false;
            let mut synth_pop_idx = LINK_NONE;
            let fast_unoccluded_full = !use_dirty_mask && !win_any_occluded;

            if !has_clips {
                for pi in prep_start..prep_end {
                    let p = scratch.prepared[pi];
                    if p.tx0 >= p.tx1 || p.ty0 >= p.ty1 {
                        continue;
                    }
                    if fast_unoccluded_full {
                        win_visible = true;
                        for ty in p.ty0..p.ty1 {
                            let row = (ty as usize) * tiles_x_usize;
                            let s = row + p.tx0 as usize;
                            let e = row + p.tx1 as usize;
                            for c in &mut scratch.tile_op_counts[s..e] {
                                *c += 1;
                            }
                        }
                    } else {
                        for ty in p.ty0..p.ty1 {
                            let row = (ty as usize) * tiles_x_usize;
                            let s = row + p.tx0 as usize;
                            let e = row + p.tx1 as usize;
                            let (w0, w1, lo_mask, hi_mask) = bit_range_words(s, e);
                            for w in w0..=w1 {
                                let mut m = u64::MAX;
                                if w == w0 {
                                    m &= lo_mask;
                                }
                                if w == w1 {
                                    m &= hi_mask;
                                }
                                let mut vis = m & !scratch.opaque_bits[w];
                                if use_dirty_mask {
                                    vis &= scratch.dirty_bits[w];
                                }
                                if vis == 0 {
                                    continue;
                                }
                                win_visible = true;
                                let base = w << 6;
                                if vis == u64::MAX {
                                    for c in &mut scratch.tile_op_counts[base..base + 64] {
                                        *c += 1;
                                    }
                                } else {
                                    while vis != 0 {
                                        let idx = base + vis.trailing_zeros() as usize;
                                        scratch.tile_op_counts[idx] += 1;
                                        vis &= vis - 1;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                // Check max clip nesting depth so depth==1 uses flat linear `clip_flat_tiles`
                // instead of pointer-chasing `clip_links`!
                let mut cur_depth: u16 = 0;
                let mut max_depth: u16 = 0;
                for pi in prep_start..prep_end {
                    match scratch.prepared[pi].kind {
                        SceneOpKind::ClipPush => {
                            cur_depth += 1;
                            if cur_depth > max_depth {
                                max_depth = cur_depth;
                            }
                        }
                        SceneOpKind::ClipPop => {
                            cur_depth = cur_depth.saturating_sub(1);
                        }
                        _ => {}
                    }
                }

                if max_depth <= 1 {
                    // Single-level clip fast path: flat sequential `clip_flat_tiles`, zero linked-list!
                    scratch.clip_flat_tiles.clear();
                    let mut in_clip = false;
                    for pi in prep_start..prep_end {
                        let p = scratch.prepared[pi];
                        match p.kind {
                            SceneOpKind::ClipPush => {
                                in_clip = true;
                            }
                            SceneOpKind::ClipPop => {
                                if in_clip {
                                    in_clip = false;
                                    for &t_idx in &scratch.clip_flat_tiles {
                                        let ti = t_idx as usize;
                                        scratch.tile_emitted_depth[ti] = 0;
                                        scratch.tile_op_counts[ti] += 1;
                                    }
                                    scratch.clip_flat_tiles.clear();
                                }
                            }
                            _ => {
                                if p.tx0 >= p.tx1 || p.ty0 >= p.ty1 {
                                    continue;
                                }
                                if fast_unoccluded_full {
                                    win_visible = true;
                                    if !in_clip {
                                        for ty in p.ty0..p.ty1 {
                                            let row = (ty as usize) * tiles_x_usize;
                                            let s = row + p.tx0 as usize;
                                            let e = row + p.tx1 as usize;
                                            for c in &mut scratch.tile_op_counts[s..e] {
                                                *c += 1;
                                            }
                                        }
                                    } else {
                                        for ty in p.ty0..p.ty1 {
                                            let row = (ty as usize) * tiles_x_usize;
                                            let s = row + p.tx0 as usize;
                                            let e = row + p.tx1 as usize;
                                            for idx in s..e {
                                                if scratch.tile_emitted_depth[idx] == 0 {
                                                    scratch.tile_emitted_depth[idx] = 1;
                                                    scratch.clip_flat_tiles.push(idx as u32);
                                                    scratch.tile_op_counts[idx] += 2;
                                                } else {
                                                    scratch.tile_op_counts[idx] += 1;
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    for ty in p.ty0..p.ty1 {
                                        let row = (ty as usize) * tiles_x_usize;
                                        let s = row + p.tx0 as usize;
                                        let e = row + p.tx1 as usize;
                                        let (w0, w1, lo_mask, hi_mask) = bit_range_words(s, e);
                                        for w in w0..=w1 {
                                            let mut m = u64::MAX;
                                            if w == w0 {
                                                m &= lo_mask;
                                            }
                                            if w == w1 {
                                                m &= hi_mask;
                                            }
                                            let mut vis = m & !scratch.opaque_bits[w];
                                            if use_dirty_mask {
                                                vis &= scratch.dirty_bits[w];
                                            }
                                            if vis == 0 {
                                                continue;
                                            }
                                            win_visible = true;
                                            let base = w << 6;
                                            if !in_clip {
                                                if vis == u64::MAX {
                                                    for c in
                                                        &mut scratch.tile_op_counts[base..base + 64]
                                                    {
                                                        *c += 1;
                                                    }
                                                } else {
                                                    while vis != 0 {
                                                        let idx =
                                                            base + vis.trailing_zeros() as usize;
                                                        scratch.tile_op_counts[idx] += 1;
                                                        vis &= vis - 1;
                                                    }
                                                }
                                            } else {
                                                while vis != 0 {
                                                    let idx = base + vis.trailing_zeros() as usize;
                                                    if scratch.tile_emitted_depth[idx] == 0 {
                                                        scratch.tile_emitted_depth[idx] = 1;
                                                        scratch.clip_flat_tiles.push(idx as u32);
                                                        scratch.tile_op_counts[idx] += 2;
                                                    } else {
                                                        scratch.tile_op_counts[idx] += 1;
                                                    }
                                                    vis &= vis - 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if in_clip && !scratch.clip_flat_tiles.is_empty() {
                        synth_pop_idx = scratch.global_ops.len() as u32;
                        scratch.global_ops.push(SceneOp::clip_pop());
                        for &t_idx in &scratch.clip_flat_tiles {
                            let ti = t_idx as usize;
                            scratch.tile_emitted_depth[ti] = 0;
                            scratch.tile_op_counts[ti] += 1;
                        }
                        scratch.clip_flat_tiles.clear();
                    }
                } else {
                    // Arbitrary nested clip depth path.
                    scratch.depth_head.clear();
                    scratch.clip_links.clear();
                    let mut cur_depth: u16 = 0;

                    for pi in prep_start..prep_end {
                        let p = scratch.prepared[pi];
                        match p.kind {
                            SceneOpKind::ClipPush => {
                                scratch.depth_head.push(LINK_NONE);
                                cur_depth += 1;
                            }
                            SceneOpKind::ClipPop => {
                                if let Some(mut link) = scratch.depth_head.pop() {
                                    cur_depth -= 1;
                                    while link != LINK_NONE {
                                        let (t_idx, next) = scratch.clip_links[link as usize];
                                        let ti = t_idx as usize;
                                        scratch.tile_emitted_depth[ti] = cur_depth;
                                        scratch.tile_op_counts[ti] += 1;
                                        link = next;
                                    }
                                }
                            }
                            _ => {
                                if p.tx0 >= p.tx1 || p.ty0 >= p.ty1 {
                                    continue;
                                }
                                for ty in p.ty0..p.ty1 {
                                    let row = (ty as usize) * tiles_x_usize;
                                    let s = row + p.tx0 as usize;
                                    let e = row + p.tx1 as usize;
                                    let (w0, w1, lo_mask, hi_mask) = bit_range_words(s, e);
                                    for w in w0..=w1 {
                                        let mut m = u64::MAX;
                                        if w == w0 {
                                            m &= lo_mask;
                                        }
                                        if w == w1 {
                                            m &= hi_mask;
                                        }
                                        let mut vis = m & !scratch.opaque_bits[w];
                                        if use_dirty_mask {
                                            vis &= scratch.dirty_bits[w];
                                        }
                                        if vis == 0 {
                                            continue;
                                        }
                                        win_visible = true;
                                        let base = w << 6;
                                        if cur_depth == 0 {
                                            if vis == u64::MAX {
                                                for c in
                                                    &mut scratch.tile_op_counts[base..base + 64]
                                                {
                                                    *c += 1;
                                                }
                                            } else {
                                                while vis != 0 {
                                                    let idx = base + vis.trailing_zeros() as usize;
                                                    scratch.tile_op_counts[idx] += 1;
                                                    vis &= vis - 1;
                                                }
                                            }
                                        } else {
                                            while vis != 0 {
                                                let idx = base + vis.trailing_zeros() as usize;
                                                let emitted = scratch.tile_emitted_depth[idx];
                                                if emitted < cur_depth {
                                                    for lvl in
                                                        (emitted as usize)..(cur_depth as usize)
                                                    {
                                                        let node = scratch.clip_links.len() as u32;
                                                        scratch.clip_links.push((
                                                            idx as u32,
                                                            scratch.depth_head[lvl],
                                                        ));
                                                        scratch.depth_head[lvl] = node;
                                                    }
                                                    scratch.tile_op_counts[idx] +=
                                                        (cur_depth - emitted) as u32;
                                                    scratch.tile_emitted_depth[idx] = cur_depth;
                                                }
                                                scratch.tile_op_counts[idx] += 1;
                                                vis &= vis - 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Close any unbalanced open ClipPush scopes (reusing a single synthetic ClipPop).
                    while let Some(mut link) = scratch.depth_head.pop() {
                        cur_depth -= 1;
                        if link != LINK_NONE && synth_pop_idx == LINK_NONE {
                            synth_pop_idx = scratch.global_ops.len() as u32;
                            scratch.global_ops.push(SceneOp::clip_pop());
                        }
                        while link != LINK_NONE {
                            let (t_idx, next) = scratch.clip_links[link as usize];
                            let ti = t_idx as usize;
                            scratch.tile_emitted_depth[ti] = cur_depth;
                            scratch.tile_op_counts[ti] += 1;
                            link = next;
                        }
                    }
                }
            }

            if win_visible {
                scratch.window_visible[w_idx] = true;
                scratch.win_plans.push(WindowPlan {
                    rank: rank as u32,
                    prep_start: prep_start as u32,
                    prep_end: prep_end as u32,
                    has_clips,
                    fully_unoccluded: !win_any_occluded,
                    synth_pop_idx,
                });

                // Commit opaque coverage for this window into `opaque_bits` and `tile_occluding_rank`.
                let rank_u32 = rank as u32;
                for pi in prep_start..prep_end {
                    let p = scratch.prepared[pi];
                    if p.cov_tx0 >= p.cov_tx1 || p.cov_ty0 >= p.cov_ty1 {
                        continue;
                    }
                    for ty in p.cov_ty0..p.cov_ty1 {
                        let row = (ty as usize) * tiles_x_usize;
                        let s = row + p.cov_tx0 as usize;
                        let e = row + p.cov_tx1 as usize;
                        let (w0, w1, lo_mask, hi_mask) = bit_range_words(s, e);
                        for w in w0..=w1 {
                            let mut m = u64::MAX;
                            if w == w0 {
                                m &= lo_mask;
                            }
                            if w == w1 {
                                m &= hi_mask;
                            }
                            let mut newly = m & !scratch.opaque_bits[w];
                            if use_dirty_mask {
                                newly &= scratch.dirty_bits[w];
                            }
                            if newly == 0 {
                                continue;
                            }
                            scratch.opaque_bits[w] |= newly;
                            let added = newly.count_ones() as usize;
                            opaque_covered_tiles += added;
                            remaining_uncovered -= added;
                            let base = w << 6;
                            if newly == u64::MAX {
                                scratch.tile_occluding_rank[base..base + 64].fill(rank_u32);
                            } else {
                                while newly != 0 {
                                    let idx = base + newly.trailing_zeros() as usize;
                                    scratch.tile_occluding_rank[idx] = rank_u32;
                                    newly &= newly - 1;
                                }
                            }
                        }
                    }
                }
            } else {
                scratch.prepared.truncate(prep_start);
            }
        }

        // Apply deferred bulk full-screen occlusion counters in a single contiguous pass.
        if bulk_full_occ_wins > 0 {
            for v in &mut scratch.tile_occluded_windows {
                *v = v.saturating_add(bulk_full_occ_wins);
            }
            for v in &mut scratch.tile_culled_ops {
                *v = v.saturating_add(bulk_full_culled_ops);
            }
        }

        // =====================================================================
        // PREFIX SUM: Build `csr_offsets` & `tile_write_cursor` in one pass.
        // =====================================================================
        let mut running = 0u32;
        let mut active_tiles = 0usize;

        if !use_dirty_mask {
            for idx in 0..tile_count {
                scratch.csr_offsets[idx] = running;
                scratch.tile_write_cursor[idx] = running;
                let cnt = scratch.tile_op_counts[idx];
                if cnt > 0 {
                    active_tiles += 1;
                    running += cnt;
                }
            }
            scratch.csr_offsets[tile_count] = running;
        } else {
            let pre_end = (dirty_ty0 as usize) * tiles_x_usize;
            scratch.csr_offsets[..pre_end].fill(0);
            for ty in dirty_ty0..dirty_ty1 {
                let row = (ty as usize) * tiles_x_usize;
                let d0 = row + dirty_tx0 as usize;
                let d1 = row + dirty_tx1 as usize;
                let row_end = row + tiles_x_usize;
                scratch.csr_offsets[row..d0].fill(running);
                for idx in d0..d1 {
                    scratch.csr_offsets[idx] = running;
                    scratch.tile_write_cursor[idx] = running;
                    let cnt = scratch.tile_op_counts[idx];
                    if cnt > 0 {
                        active_tiles += 1;
                        running += cnt;
                    }
                }
                scratch.csr_offsets[d1..row_end].fill(running);
            }
            let post_start = (dirty_ty1 as usize) * tiles_x_usize;
            scratch.csr_offsets[post_start..=tile_count].fill(running);
        }

        let total_binned_refs = running as usize;
        scratch.csr_op_indices.clear();
        if scratch.csr_op_indices.capacity() < total_binned_refs {
            let extra = total_binned_refs - scratch.csr_op_indices.capacity();
            scratch.csr_op_indices.reserve(extra);
        }
        scratch.csr_op_indices.resize(total_binned_refs, 0);

        // =====================================================================
        // PASS 2 (Back-to-Front): Scatter visible window ops directly into CSR!
        // =====================================================================
        for plan_idx in (0..scratch.win_plans.len()).rev() {
            let plan = scratch.win_plans[plan_idx];
            let rank = plan.rank;
            let prep_start = plan.prep_start as usize;
            let prep_end = plan.prep_end as usize;
            let rank_always_visible = plan.fully_unoccluded || rank == 0 || opaque_covered_tiles == 0;

            if !plan.has_clips {
                for pi in prep_start..prep_end {
                    let p = scratch.prepared[pi];
                    if p.tx0 >= p.tx1 || p.ty0 >= p.ty1 {
                        continue;
                    }
                    let gidx = p.global_idx;
                    for ty in p.ty0..p.ty1 {
                        let row = (ty as usize) * tiles_x_usize;
                        let s = row + p.tx0 as usize;
                        let e = row + p.tx1 as usize;
                        if !use_dirty_mask && rank_always_visible {
                            for cursor in &mut scratch.tile_write_cursor[s..e] {
                                let pos = *cursor as usize;
                                scratch.csr_op_indices[pos] = gidx;
                                *cursor = (pos + 1) as u32;
                            }
                        } else if !use_dirty_mask {
                            for idx in s..e {
                                if rank <= scratch.tile_occluding_rank[idx] {
                                    let pos = scratch.tile_write_cursor[idx] as usize;
                                    scratch.csr_op_indices[pos] = gidx;
                                    scratch.tile_write_cursor[idx] = (pos + 1) as u32;
                                }
                            }
                        } else {
                            let (w0, w1, lo_mask, hi_mask) = bit_range_words(s, e);
                            for w in w0..=w1 {
                                let mut m = u64::MAX;
                                if w == w0 {
                                    m &= lo_mask;
                                }
                                if w == w1 {
                                    m &= hi_mask;
                                }
                                let mut dirty = m & scratch.dirty_bits[w];
                                if dirty == 0 {
                                    continue;
                                }
                                let base = w << 6;
                                while dirty != 0 {
                                    let idx = base + dirty.trailing_zeros() as usize;
                                    if rank_always_visible || rank <= scratch.tile_occluding_rank[idx]
                                    {
                                        let pos = scratch.tile_write_cursor[idx] as usize;
                                        scratch.csr_op_indices[pos] = gidx;
                                        scratch.tile_write_cursor[idx] = (pos + 1) as u32;
                                    }
                                    dirty &= dirty - 1;
                                }
                            }
                        }
                    }
                }
            } else {
                // Check max clip nesting depth so depth==1 uses flat sequential `clip_flat_tiles`.
                let mut cur_d: u16 = 0;
                let mut max_d: u16 = 0;
                for pi in prep_start..prep_end {
                    match scratch.prepared[pi].kind {
                        SceneOpKind::ClipPush => {
                            cur_d += 1;
                            if cur_d > max_d {
                                max_d = cur_d;
                            }
                        }
                        SceneOpKind::ClipPop => {
                            cur_d = cur_d.saturating_sub(1);
                        }
                        _ => {}
                    }
                }

                if max_d <= 1 {
                    scratch.clip_flat_tiles.clear();
                    let mut in_clip = false;
                    let mut push_gidx = 0u32;
                    for pi in prep_start..prep_end {
                        let p = scratch.prepared[pi];
                        match p.kind {
                            SceneOpKind::ClipPush => {
                                in_clip = true;
                                push_gidx = p.global_idx;
                            }
                            SceneOpKind::ClipPop => {
                                if in_clip {
                                    in_clip = false;
                                    let pop_gidx = p.global_idx;
                                    for &t_idx in &scratch.clip_flat_tiles {
                                        let ti = t_idx as usize;
                                        scratch.tile_emitted_depth[ti] = 0;
                                        let pos = scratch.tile_write_cursor[ti] as usize;
                                        scratch.csr_op_indices[pos] = pop_gidx;
                                        scratch.tile_write_cursor[ti] = (pos + 1) as u32;
                                    }
                                    scratch.clip_flat_tiles.clear();
                                }
                            }
                            _ => {
                                if p.tx0 >= p.tx1 || p.ty0 >= p.ty1 {
                                    continue;
                                }
                                let gidx = p.global_idx;
                                if !use_dirty_mask && rank_always_visible {
                                    if !in_clip {
                                        for ty in p.ty0..p.ty1 {
                                            let row = (ty as usize) * tiles_x_usize;
                                            let s = row + p.tx0 as usize;
                                            let e = row + p.tx1 as usize;
                                            for cursor in &mut scratch.tile_write_cursor[s..e] {
                                                let pos = *cursor as usize;
                                                scratch.csr_op_indices[pos] = gidx;
                                                *cursor = (pos + 1) as u32;
                                            }
                                        }
                                    } else {
                                        for ty in p.ty0..p.ty1 {
                                            let row = (ty as usize) * tiles_x_usize;
                                            let s = row + p.tx0 as usize;
                                            let e = row + p.tx1 as usize;
                                            for idx in s..e {
                                                let mut pos =
                                                    scratch.tile_write_cursor[idx] as usize;
                                                if scratch.tile_emitted_depth[idx] == 0 {
                                                    scratch.tile_emitted_depth[idx] = 1;
                                                    scratch.clip_flat_tiles.push(idx as u32);
                                                    scratch.csr_op_indices[pos] = push_gidx;
                                                    pos += 1;
                                                }
                                                scratch.csr_op_indices[pos] = gidx;
                                                scratch.tile_write_cursor[idx] = (pos + 1) as u32;
                                            }
                                        }
                                    }
                                } else if !use_dirty_mask {
                                    for ty in p.ty0..p.ty1 {
                                        let row = (ty as usize) * tiles_x_usize;
                                        let s = row + p.tx0 as usize;
                                        let e = row + p.tx1 as usize;
                                        for idx in s..e {
                                            if rank <= scratch.tile_occluding_rank[idx] {
                                                let mut pos =
                                                    scratch.tile_write_cursor[idx] as usize;
                                                if in_clip && scratch.tile_emitted_depth[idx] == 0 {
                                                    scratch.tile_emitted_depth[idx] = 1;
                                                    scratch.clip_flat_tiles.push(idx as u32);
                                                    scratch.csr_op_indices[pos] = push_gidx;
                                                    pos += 1;
                                                }
                                                scratch.csr_op_indices[pos] = gidx;
                                                scratch.tile_write_cursor[idx] = (pos + 1) as u32;
                                            }
                                        }
                                    }
                                } else {
                                    for ty in p.ty0..p.ty1 {
                                        let row = (ty as usize) * tiles_x_usize;
                                        let s = row + p.tx0 as usize;
                                        let e = row + p.tx1 as usize;
                                        let (w0, w1, lo_mask, hi_mask) = bit_range_words(s, e);
                                        for w in w0..=w1 {
                                            let mut m = u64::MAX;
                                            if w == w0 {
                                                m &= lo_mask;
                                            }
                                            if w == w1 {
                                                m &= hi_mask;
                                            }
                                            let mut dirty = m & scratch.dirty_bits[w];
                                            if dirty == 0 {
                                                continue;
                                            }
                                            let base = w << 6;
                                            while dirty != 0 {
                                                let idx = base + dirty.trailing_zeros() as usize;
                                                if rank_always_visible
                                                    || rank <= scratch.tile_occluding_rank[idx]
                                                {
                                                    let mut pos =
                                                        scratch.tile_write_cursor[idx] as usize;
                                                    if in_clip
                                                        && scratch.tile_emitted_depth[idx] == 0
                                                    {
                                                        scratch.tile_emitted_depth[idx] = 1;
                                                        scratch.clip_flat_tiles.push(idx as u32);
                                                        scratch.csr_op_indices[pos] = push_gidx;
                                                        pos += 1;
                                                    }
                                                    scratch.csr_op_indices[pos] = gidx;
                                                    scratch.tile_write_cursor[idx] =
                                                        (pos + 1) as u32;
                                                }
                                                dirty &= dirty - 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if in_clip && !scratch.clip_flat_tiles.is_empty() {
                        for &t_idx in &scratch.clip_flat_tiles {
                            let ti = t_idx as usize;
                            scratch.tile_emitted_depth[ti] = 0;
                            let pos = scratch.tile_write_cursor[ti] as usize;
                            scratch.csr_op_indices[pos] = plan.synth_pop_idx;
                            scratch.tile_write_cursor[ti] = (pos + 1) as u32;
                        }
                        scratch.clip_flat_tiles.clear();
                    }
                } else {
                    // Arbitrary nested clip depth scatter.
                    scratch.active_pushes.clear();
                    scratch.depth_head.clear();
                    scratch.clip_links.clear();
                    let mut cur_depth: u16 = 0;

                    for pi in prep_start..prep_end {
                        let p = scratch.prepared[pi];
                        match p.kind {
                            SceneOpKind::ClipPush => {
                                scratch.active_pushes.push(p.global_idx);
                                scratch.depth_head.push(LINK_NONE);
                                cur_depth += 1;
                            }
                            SceneOpKind::ClipPop => {
                                let _ = scratch.active_pushes.pop();
                                if let Some(mut link) = scratch.depth_head.pop() {
                                    cur_depth -= 1;
                                    let pop_gidx = p.global_idx;
                                    while link != LINK_NONE {
                                        let (t_idx, next) = scratch.clip_links[link as usize];
                                        let ti = t_idx as usize;
                                        scratch.tile_emitted_depth[ti] = cur_depth;
                                        let pos = scratch.tile_write_cursor[ti] as usize;
                                        scratch.csr_op_indices[pos] = pop_gidx;
                                        scratch.tile_write_cursor[ti] = (pos + 1) as u32;
                                        link = next;
                                    }
                                }
                            }
                            _ => {
                                if p.tx0 >= p.tx1 || p.ty0 >= p.ty1 {
                                    continue;
                                }
                                let gidx = p.global_idx;
                                for ty in p.ty0..p.ty1 {
                                    let row = (ty as usize) * tiles_x_usize;
                                    let s = row + p.tx0 as usize;
                                    let e = row + p.tx1 as usize;
                                    if !use_dirty_mask {
                                        if cur_depth == 0 {
                                            for idx in s..e {
                                                if rank_always_visible
                                                    || rank <= scratch.tile_occluding_rank[idx]
                                                {
                                                    let pos =
                                                        scratch.tile_write_cursor[idx] as usize;
                                                    scratch.csr_op_indices[pos] = gidx;
                                                    scratch.tile_write_cursor[idx] =
                                                        (pos + 1) as u32;
                                                }
                                            }
                                        } else {
                                            for idx in s..e {
                                                if rank_always_visible
                                                    || rank <= scratch.tile_occluding_rank[idx]
                                                {
                                                    let mut pos =
                                                        scratch.tile_write_cursor[idx] as usize;
                                                    let emitted = scratch.tile_emitted_depth[idx];
                                                    if emitted < cur_depth {
                                                        for lvl in (emitted as usize)
                                                            ..(cur_depth as usize)
                                                        {
                                                            scratch.csr_op_indices[pos] =
                                                                scratch.active_pushes[lvl];
                                                            pos += 1;
                                                            let node =
                                                                scratch.clip_links.len() as u32;
                                                            scratch.clip_links.push((
                                                                idx as u32,
                                                                scratch.depth_head[lvl],
                                                            ));
                                                            scratch.depth_head[lvl] = node;
                                                        }
                                                        scratch.tile_emitted_depth[idx] = cur_depth;
                                                    }
                                                    scratch.csr_op_indices[pos] = gidx;
                                                    scratch.tile_write_cursor[idx] =
                                                        (pos + 1) as u32;
                                                }
                                            }
                                        }
                                    } else {
                                        let (w0, w1, lo_mask, hi_mask) = bit_range_words(s, e);
                                        for w in w0..=w1 {
                                            let mut m = u64::MAX;
                                            if w == w0 {
                                                m &= lo_mask;
                                            }
                                            if w == w1 {
                                                m &= hi_mask;
                                            }
                                            let mut dirty = m & scratch.dirty_bits[w];
                                            if dirty == 0 {
                                                continue;
                                            }
                                            let base = w << 6;
                                            while dirty != 0 {
                                                let idx = base + dirty.trailing_zeros() as usize;
                                                if rank_always_visible
                                                    || rank <= scratch.tile_occluding_rank[idx]
                                                {
                                                    let mut pos =
                                                        scratch.tile_write_cursor[idx] as usize;
                                                    let emitted = scratch.tile_emitted_depth[idx];
                                                    if emitted < cur_depth {
                                                        for lvl in (emitted as usize)
                                                            ..(cur_depth as usize)
                                                        {
                                                            scratch.csr_op_indices[pos] =
                                                                scratch.active_pushes[lvl];
                                                            pos += 1;
                                                            let node =
                                                                scratch.clip_links.len() as u32;
                                                            scratch.clip_links.push((
                                                                idx as u32,
                                                                scratch.depth_head[lvl],
                                                            ));
                                                            scratch.depth_head[lvl] = node;
                                                        }
                                                        scratch.tile_emitted_depth[idx] = cur_depth;
                                                    }
                                                    scratch.csr_op_indices[pos] = gidx;
                                                    scratch.tile_write_cursor[idx] =
                                                        (pos + 1) as u32;
                                                }
                                                dirty &= dirty - 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Close any unbalanced open ClipPush scopes with the shared synthetic ClipPop.
                    while let Some(mut link) = scratch.depth_head.pop() {
                        cur_depth -= 1;
                        while link != LINK_NONE {
                            let (t_idx, next) = scratch.clip_links[link as usize];
                            let ti = t_idx as usize;
                            scratch.tile_emitted_depth[ti] = cur_depth;
                            let pos = scratch.tile_write_cursor[ti] as usize;
                            scratch.csr_op_indices[pos] = plan.synth_pop_idx;
                            scratch.tile_write_cursor[ti] = (pos + 1) as u32;
                            link = next;
                        }
                    }
                }
            }
        }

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
            wayland_bytes_per_frame =
                wayland_bytes_per_frame.saturating_add(b.area().saturating_mul(4));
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
        mid.push_op(SceneOp::rounded_rect(
            16,
            16,
            24,
            20,
            Rgba8::new(40, 200, 40, 180),
            4.0,
        ))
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
        assert_eq!(
            scratch.global_ops()[t00[0] as usize].primary_color(),
            Rgba8::rgb(20, 30, 40)
        );
        assert_eq!(
            scratch.global_ops()[t00[1] as usize].kind(),
            Some(SceneOpKind::ClipPush)
        );
        assert_eq!(
            scratch.global_ops()[t00[2] as usize].primary_color(),
            Rgba8::new(200, 40, 40, 128)
        );
        assert_eq!(
            scratch.global_ops()[t00[3] as usize].kind(),
            Some(SceneOpKind::ClipPop)
        );
        assert_eq!(
            scratch.global_ops()[t00[4] as usize].kind(),
            Some(SceneOpKind::RoundedRect)
        );

        // Tile (2, 0) is opaquely covered by front (z=10), so bg and mid are occluded.
        let t20 = scratch.tile_ops(2, 0).unwrap();
        assert_eq!(t20.len(), 1);
        assert_eq!(
            scratch.global_ops()[t20[0] as usize].primary_color(),
            Rgba8::rgb(240, 220, 60)
        );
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
            (
                s.buffer_snapshot(),
                (ops.as_ptr() as usize, ops.capacity()),
                (tiles.as_ptr() as usize, tiles.capacity()),
            )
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
