// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive correctness, oracle-parity, adversarial edge-case, and
//! performance benchmark suite for `batik_core::tile_arena`.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use batik_core::geom::Rect;
use batik_core::tile_arena::{
    apply_reader_pkru, crc32_ieee, crc32_pixels_le, fnv1a_64_pixels, owner_rw_pkru_mask,
    pkru_allows_read, pkru_allows_write, pkru_is_read_only, reader_pkru_mask, revoked_pkru_mask,
    validate_pku_key, ArenaError, CanvasTileArena, CowSaveDelta, CowSaveJournal, DirtyTileBitmask,
    ScanoutHeader, ScanoutState, TileData, TileSaveEntry, BATIK_ARENA_VERSION, BATIK_DELTA_MAGIC,
    BATIK_SCANOUT_MAGIC, MAX_PKU_KEY, MIN_PKU_KEY, TILE_DIM, TILE_PIXELS,
};

// ---------------------------------------------------------------------------
// Independent Reference Oracles (simple, unoptimized, obviously correct)
// ---------------------------------------------------------------------------

fn oracle_crc32_ieee(bytes: &[u8]) -> u32 {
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

fn oracle_crc32_pixels_le(pixels: &[u32]) -> u32 {
    let mut bytes = Vec::with_capacity(pixels.len() * 4);
    for &p in pixels {
        bytes.extend_from_slice(&p.to_le_bytes());
    }
    oracle_crc32_ieee(&bytes)
}

fn oracle_fnv1a_64_pixels(pixels: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &p in pixels {
        for b in p.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn extract_valid_pixels(tile_pixels: &[u32], width: usize, height: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(width * height);
    for ly in 0..height {
        let row = ly * TILE_DIM;
        out.extend_from_slice(&tile_pixels[row..row + width]);
    }
    out
}

fn verify_arena_descriptors_against_oracle(arena: &CanvasTileArena) {
    for ty in 0..arena.tiles_y() {
        for tx in 0..arena.tiles_x() {
            let desc = arena.tile_descriptor(tx, ty).expect("descriptor");
            let px = arena.tile_pixels(tx, ty).expect("pixels");
            let expected_w = (arena.width() - tx * TILE_DIM).min(TILE_DIM);
            let expected_h = (arena.height() - ty * TILE_DIM).min(TILE_DIM);
            assert_eq!(desc.width as usize, expected_w);
            assert_eq!(desc.height as usize, expected_h);
            assert_eq!(desc.pixel_vaddr, px.as_ptr() as usize as u64);

            let valid = extract_valid_pixels(px, expected_w, expected_h);
            assert_eq!(
                desc.crc32,
                oracle_crc32_pixels_le(&valid),
                "CRC-32 mismatch at tile ({tx}, {ty})"
            );
            assert_eq!(
                desc.content_hash,
                oracle_fnv1a_64_pixels(&valid),
                "FNV-1a mismatch at tile ({tx}, {ty})"
            );
            let expected_opaque = valid.iter().all(|&p| (p >> 24) == 0xFF);
            assert_eq!(
                desc.is_opaque(),
                expected_opaque,
                "opacity flag mismatch at tile ({tx}, {ty})"
            );
        }
    }
}

/// Deterministic xorshift64* PRNG for reproducible tests without external crates.
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Hashing & Descriptor Oracle Parity (full + all partial edge shapes)
// ---------------------------------------------------------------------------

#[test]
fn test_hash_and_crc32_oracle_parity_across_lengths() {
    let mut rng = Rng64::new(0xA1B2_C3D4_E5F6_0718);
    let lengths = [
        0usize, 1, 2, 3, 7, 15, 16, 63, 64, 65, 127, 128, 255, 511, 512, 513, 1024, 2048,
        TILE_PIXELS,
    ];
    for &len in &lengths {
        let pixels: Vec<u32> = (0..len).map(|_| rng.next_u32()).collect();
        let bytes: Vec<u8> = pixels.iter().flat_map(|p| p.to_le_bytes()).collect();
        assert_eq!(crc32_ieee(&bytes), oracle_crc32_ieee(&bytes), "crc32_ieee len={len}");
        assert_eq!(
            crc32_pixels_le(&pixels),
            oracle_crc32_pixels_le(&pixels),
            "crc32_pixels_le len={len}"
        );
        assert_eq!(
            fnv1a_64_pixels(&pixels),
            oracle_fnv1a_64_pixels(&pixels),
            "fnv1a_64_pixels len={len}"
        );
    }
}

#[test]
fn test_edge_tile_descriptor_oracle_parity_and_opacity() {
    let dims = [(1, 1), (63, 64), (64, 63), (65, 65), (129, 3), (193, 131)];
    let mut rng = Rng64::new(0xDEAD_BEEF_1234_5678);

    for &(w, h) in &dims {
        let mut arena = CanvasTileArena::new(w, h, 0xFFFF_FFFF).expect("create arena");
        verify_arena_descriptors_against_oracle(&arena);

        // Mutate every tile with random opaque pixels, then make one tile semi-transparent.
        let tiles_x = arena.tiles_x();
        let tiles_y = arena.tiles_y();
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let tw = (w - tx * TILE_DIM).min(TILE_DIM);
                let th = (h - ty * TILE_DIM).min(TILE_DIM);
                let tile = arena.tile_pixels_mut(tx, ty).expect("tile mut");
                for ly in 0..th {
                    for lx in 0..tw {
                        tile[ly * TILE_DIM + lx] = 0xFF00_0000 | (rng.next_u32() & 0x00FF_FFFF);
                    }
                }
                // Put a transparent pixel in the LAST valid pixel of the corner tile.
                if tx + 1 == tiles_x && ty + 1 == tiles_y {
                    tile[(th - 1) * TILE_DIM + (tw - 1)] &= 0xFEFF_FFFF;
                }
                arena.finish_tile_write(tx, ty).expect("finish");
            }
        }
        verify_arena_descriptors_against_oracle(&arena);
    }
}

// ---------------------------------------------------------------------------
// 2. DirtyTileBitmask Exhaustive Parity vs Vec<bool> Oracle
// ---------------------------------------------------------------------------

#[test]
fn test_dirty_tile_bitmask_oracle_parity_multiword() {
    let mut rng = Rng64::new(0x1357_9BDF_2468_ACE0);
    // Cover single-word, exact 64-bit boundary, and multi-word grids (e.g. 17x13 = 221 tiles -> 4 words).
    for &(tx_n, ty_n) in &[(1, 1), (8, 8), (9, 8), (17, 13), (65, 3)] {
        let canvas_w = tx_n * TILE_DIM - (tx_n % 7);
        let canvas_h = ty_n * TILE_DIM - (ty_n % 5);
        let total = tx_n * ty_n;
        let mut mask = DirtyTileBitmask::new(tx_n, ty_n);
        let mut oracle = vec![false; total];

        for step in 0..120 {
            match step % 6 {
                0 => {
                    let tx = rng.next_range(tx_n + 2);
                    let ty = rng.next_range(ty_n + 2);
                    mask.mark_tile(tx, ty);
                    if tx < tx_n && ty < ty_n {
                        oracle[ty * tx_n + tx] = true;
                    }
                }
                1 => {
                    let tx = rng.next_range(tx_n + 2);
                    let ty = rng.next_range(ty_n + 2);
                    mask.clear_tile(tx, ty);
                    if tx < tx_n && ty < ty_n {
                        oracle[ty * tx_n + tx] = false;
                    }
                }
                2 => {
                    let x = (rng.next_range(canvas_w + 100) as i32) - 50;
                    let y = (rng.next_range(canvas_h + 100) as i32) - 50;
                    let rw = rng.next_range(canvas_w.min(600) + 1);
                    let rh = rng.next_range(canvas_h.min(600) + 1);
                    let rect = Rect::new(x, y, rw, rh);
                    mask.mark_rect(rect, canvas_w, canvas_h);
                    if let Some(c) = rect.clamp_to_bounds(canvas_w, canvas_h) {
                        let x0 = (c.x as usize) / TILE_DIM;
                        let y0 = (c.y as usize) / TILE_DIM;
                        let x1 = ((c.x as usize + c.width - 1) / TILE_DIM).min(tx_n - 1);
                        let y1 = ((c.y as usize + c.height - 1) / TILE_DIM).min(ty_n - 1);
                        for ty in y0..=y1 {
                            for tx in x0..=x1 {
                                oracle[ty * tx_n + tx] = true;
                            }
                        }
                    }
                }
                3 => {
                    let mut other = DirtyTileBitmask::new(tx_n, ty_n);
                    for _ in 0..5 {
                        let idx = rng.next_range(total);
                        other.mark_index(idx);
                        oracle[idx] = true;
                    }
                    mask.union_with(&other);
                }
                4 if step % 30 == 4 => {
                    mask.mark_all();
                    oracle.fill(true);
                }
                5 if step % 30 == 17 => {
                    mask.clear_all();
                    oracle.fill(false);
                }
                _ => {}
            }

            // Verify dirty_count, any_dirty, iter_dirty, and dirty_bounding_rect
            let expected_dirty: Vec<(usize, usize, usize)> = oracle
                .iter()
                .enumerate()
                .filter_map(|(idx, &d)| d.then_some((idx, idx % tx_n, idx / tx_n)))
                .collect();
            assert_eq!(mask.dirty_count(), expected_dirty.len());
            assert_eq!(mask.any_dirty(), !expected_dirty.is_empty());
            let actual_dirty: Vec<(usize, usize, usize)> = mask.iter_dirty().collect();
            assert_eq!(actual_dirty, expected_dirty);

            let expected_bbox = if expected_dirty.is_empty() {
                None
            } else {
                let min_tx = expected_dirty.iter().map(|t| t.1).min().unwrap();
                let max_tx = expected_dirty.iter().map(|t| t.1).max().unwrap();
                let min_ty = expected_dirty.iter().map(|t| t.2).min().unwrap();
                let max_ty = expected_dirty.iter().map(|t| t.2).max().unwrap();
                let bx = min_tx * TILE_DIM;
                let by = min_ty * TILE_DIM;
                let br = ((max_tx + 1) * TILE_DIM).min(canvas_w);
                let bb = ((max_ty + 1) * TILE_DIM).min(canvas_h);
                Some(Rect::new(bx as i32, by as i32, br - bx, bb - by))
            };
            assert_eq!(mask.dirty_bounding_rect(canvas_w, canvas_h), expected_bbox);
        }
    }
}

#[test]
fn test_dirty_bitmask_adversarial_edge_cases() {
    // 0x0 bitmask must not panic on any operation
    let mut empty = DirtyTileBitmask::new(0, 0);
    empty.mark_all();
    empty.mark_tile(0, 0);
    empty.mark_index(0);
    empty.mark_rect(Rect::new(0, 0, 100, 100), 100, 100);
    assert_eq!(empty.dirty_count(), 0);
    assert!(!empty.any_dirty());
    assert_eq!(empty.iter_dirty().count(), 0);
    assert_eq!(empty.dirty_bounding_rect(100, 100), None);

    // Passing canvas_w/canvas_h smaller than dirty tile's origin must not underflow/panic
    let mut mask = DirtyTileBitmask::new(4, 4);
    mask.mark_tile(3, 3); // pixel_x = 192, pixel_y = 192
    assert_eq!(mask.dirty_bounding_rect(100, 100), None);
    assert_eq!(mask.dirty_bounding_rect(192, 192), None);
    assert_eq!(
        mask.dirty_bounding_rect(193, 193),
        Some(Rect::new(192, 192, 1, 1))
    );
}

// ---------------------------------------------------------------------------
// 3. write_rect_pixels, sync_dirty_tiles_with, copy_to_flat_buffer Parity
// ---------------------------------------------------------------------------

#[test]
fn test_write_rect_and_flatten_oracle_parity() {
    let w = 259usize;
    let h = 195usize;
    let fill = 0xFF10_2030u32;
    let mut arena = CanvasTileArena::new(w, h, fill).expect("arena");
    let mut oracle_flat = vec![fill; w * h];
    let mut rng = Rng64::new(0xCAFE_BABE_0001_0002);

    for _ in 0..40 {
        let rx = (rng.next_range(w + 40) as i32) - 20;
        let ry = (rng.next_range(h + 40) as i32) - 20;
        let rw = rng.next_range(160) + 1;
        let rh = rng.next_range(140) + 1;
        let rect = Rect::new(rx, ry, rw, rh);

        let clamped = rect.clamp_to_bounds(w, h);
        let stride = clamped.map(|c| c.width + 7).unwrap_or(rw + 7);
        let rows = clamped.map(|c| c.height).unwrap_or(rh);
        let mut src = vec![0u32; stride * rows];
        for px in &mut src {
            *px = rng.next_u32();
        }

        arena
            .write_rect_pixels(rect, &src, stride)
            .expect("write_rect_pixels");

        if let Some(c) = clamped {
            for ly in 0..c.height {
                for lx in 0..c.width {
                    oracle_flat[(c.y as usize + ly) * w + (c.x as usize + lx)] =
                        src[ly * stride + lx];
                }
            }
        }
    }

    let mut actual_flat = vec![0u32; w * h];
    arena.copy_to_flat_buffer(&mut actual_flat).expect("flatten");
    assert_eq!(actual_flat, oracle_flat);
    verify_arena_descriptors_against_oracle(&arena);

    // Partial masked flatten parity
    let mut partial_flat = vec![0u32; w * h];
    let mut sub_mask = DirtyTileBitmask::new(arena.tiles_x(), arena.tiles_y());
    sub_mask.mark_tile(0, 0);
    sub_mask.mark_tile(arena.tiles_x() - 1, arena.tiles_y() - 1);
    let copied = arena
        .copy_masked_tiles_to_flat_buffer(&sub_mask, &mut partial_flat)
        .expect("masked flatten");
    assert_eq!(copied, 2);
    for ty in 0..arena.tiles_y() {
        for tx in 0..arena.tiles_x() {
            let expected_copied = (tx == 0 && ty == 0)
                || (tx == arena.tiles_x() - 1 && ty == arena.tiles_y() - 1);
            let px = tx * TILE_DIM;
            let py = ty * TILE_DIM;
            let tw = (w - px).min(TILE_DIM);
            let th = (h - py).min(TILE_DIM);
            for ly in 0..th {
                for lx in 0..tw {
                    let got = partial_flat[(py + ly) * w + (px + lx)];
                    let want = if expected_copied {
                        oracle_flat[(py + ly) * w + (px + lx)]
                    } else {
                        0
                    };
                    assert_eq!(got, want);
                }
            }
        }
    }

    // Mismatched mask dimensions must return Err(DimensionMismatch), not panic
    let bad_mask = DirtyTileBitmask::all_dirty(arena.tiles_x() + 5, arena.tiles_y() + 5);
    assert_eq!(
        arena.copy_masked_tiles_to_flat_buffer(&bad_mask, &mut partial_flat),
        Err(ArenaError::DimensionMismatch)
    );
}

#[test]
fn test_sync_dirty_tiles_with_zero_churn_and_clean_preservation() {
    let mut arena = CanvasTileArena::new(320, 256, 0xFFAA_BBCC).expect("arena");
    let clean_vaddr = arena.tile_descriptor(4, 3).unwrap().pixel_vaddr;
    let clean_gen = arena.tile_descriptor(4, 3).unwrap().generation;

    arena.mark_rect_dirty(Rect::new(60, 60, 12, 12)); // touches (0,0), (1,0), (0,1), (1,1)
    let mut visited = Vec::new();
    let updated = arena.sync_dirty_tiles_with(|rect, pixels, stride| {
        assert_eq!(stride, TILE_DIM);
        visited.push(rect);
        for ly in 0..rect.height {
            for lx in 0..rect.width {
                pixels[ly * stride + lx] = 0xFF11_2233 ^ ((rect.x as u32) << 8) ^ (rect.y as u32);
            }
        }
    });
    assert_eq!(updated, 4);
    assert_eq!(visited.len(), 4);
    assert!(!arena.dirty_mask().any_dirty());
    assert_eq!(arena.tile_descriptor(4, 3).unwrap().pixel_vaddr, clean_vaddr);
    assert_eq!(arena.tile_descriptor(4, 3).unwrap().generation, clean_gen);
    verify_arena_descriptors_against_oracle(&arena);
}

// ---------------------------------------------------------------------------
// 4. CoW Undo/Redo Stress & Edge Cases (including skipped finish_tile_write)
// ---------------------------------------------------------------------------

#[test]
fn test_cow_undo_redo_multistep_stress_and_skipped_finish() {
    let w = 260usize;
    let h = 200usize;
    let mut arena = CanvasTileArena::new(w, h, 0xFFFF_FFFF).expect("arena");
    let mut snapshots: Vec<Vec<u32>> = Vec::new();
    let mut flat = vec![0u32; w * h];
    arena.copy_to_flat_buffer(&mut flat).unwrap();
    snapshots.push(flat.clone());

    let mut rng = Rng64::new(0x9876_5432_10FE_DCBA);

    // Abandoned checkpoint followed by real checkpoint
    arena.begin_undo_checkpoint();
    arena.tile_pixels_mut(0, 0).unwrap()[0] = 0xFF01_0203;
    arena.finish_tile_write(0, 0).unwrap();
    // Overwrite checkpoint without committing the earlier one
    arena.begin_undo_checkpoint();
    assert_eq!(arena.commit_undo_delta("empty-after-reset"), 0);
    arena.copy_to_flat_buffer(&mut flat).unwrap();
    snapshots[0] = flat.clone();

    // 10 multi-tile edits (including duplicate touches & one edit skipping finish_tile_write)
    for step in 0..10 {
        arena.begin_undo_checkpoint();
        let touches = (step % 4) + 1;
        for t in 0..touches {
            let tx = rng.next_range(arena.tiles_x());
            let ty = rng.next_range(arena.tiles_y());
            let color = 0xFF00_0000 | rng.next_u32();
            {
                let px = arena.tile_pixels_mut(tx, ty).unwrap();
                px[0] = color;
                px[17] = color ^ 0x00FF_00FF;
            }
            // Touch same tile twice in one checkpoint on even steps
            if t == 0 && step % 2 == 0 {
                arena.tile_pixels_mut(tx, ty).unwrap()[1] = color ^ 0x0000_FFFF;
            }
            // Deliberately skip finish_tile_write on step 5 to verify undo/redo self-heals metadata
            if step != 5 {
                arena.finish_tile_write(tx, ty).unwrap();
            }
        }
        let changed = arena.commit_undo_delta(&format!("step-{step}"));
        assert!(changed >= 1);
        arena.copy_to_flat_buffer(&mut flat).unwrap();
        snapshots.push(flat.clone());
    }

    // Undo all 10 steps and verify exact pixel equality at every step.
    // Step 5 skipped `finish_tile_write`, so full descriptor oracle parity resumes
    // once step 5 is undone (proving `undo()` self-heals metadata).
    for step in (0..10).rev() {
        let restored = arena.undo().expect("undo");
        assert!(restored.any_dirty());
        arena.copy_to_flat_buffer(&mut flat).unwrap();
        assert_eq!(flat, snapshots[step], "undo mismatch at step {step}");
        if step <= 5 {
            verify_arena_descriptors_against_oracle(&arena);
        }
    }
    assert!(!arena.can_undo());

    // Redo all 10 steps and verify exact pixel + descriptor oracle parity at every step
    for step in 1..=10 {
        let redone = arena.redo().expect("redo");
        assert!(redone.any_dirty());
        arena.copy_to_flat_buffer(&mut flat).unwrap();
        assert_eq!(flat, snapshots[step], "redo mismatch at step {step}");
        verify_arena_descriptors_against_oracle(&arena);
    }
    assert!(!arena.can_redo());

    // Undo 3 steps, then perform a new edit -> redo stack must clear cleanly
    for _ in 0..3 {
        arena.undo().unwrap();
    }
    assert_eq!(arena.redo_len(), 3);
    arena.begin_undo_checkpoint();
    arena.tile_pixels_mut(0, 0).unwrap()[2] = 0xFFAA_55AA;
    arena.finish_tile_write(0, 0).unwrap();
    assert_eq!(arena.commit_undo_delta("branch"), 1);
    assert_eq!(arena.redo_len(), 0);
    verify_arena_descriptors_against_oracle(&arena);
}

// ---------------------------------------------------------------------------
// 5. Adversarial Hardening: OOM bombs, corrupt deltas, atomicity, bounds
// ---------------------------------------------------------------------------

fn sign_delta_frame(mut body: Vec<u8>) -> Vec<u8> {
    let crc = crc32_ieee(&body);
    body.extend_from_slice(&crc.to_le_bytes());
    body
}

#[test]
fn test_dimension_overflow_and_bounds_hardening() {
    assert_eq!(CanvasTileArena::new(0, 10, 0).err(), Some(ArenaError::InvalidDimensions));
    assert_eq!(CanvasTileArena::new(10, 0, 0).err(), Some(ArenaError::InvalidDimensions));
    assert_eq!(CanvasTileArena::new(usize::MAX, 1, 0).err(), Some(ArenaError::TooLarge));
    assert_eq!(CanvasTileArena::new(1, usize::MAX, 0).err(), Some(ArenaError::TooLarge));
    // Exceeding u16 tiles_x (65536 * 64 = 4_194_304) must fail cleanly instead of truncating tile_x
    assert_eq!(
        CanvasTileArena::new((u16::MAX as usize + 1) * TILE_DIM, 1, 0).err(),
        Some(ArenaError::TooLarge)
    );
    assert_eq!(
        CanvasTileArena::new(1, (u16::MAX as usize + 1) * TILE_DIM, 0).err(),
        Some(ArenaError::TooLarge)
    );
}

#[test]
fn test_cow_save_delta_adversarial_decode_and_oom_guard() {
    // 1. OOM bomb: valid 44-byte frame CRC claiming 100,000,000 entries
    let mut oom_body = Vec::new();
    oom_body.extend_from_slice(&BATIK_DELTA_MAGIC.to_le_bytes());
    oom_body.extend_from_slice(&BATIK_ARENA_VERSION.to_le_bytes());
    oom_body.extend_from_slice(&1u64.to_le_bytes()); // base_epoch
    oom_body.extend_from_slice(&2u64.to_le_bytes()); // target_epoch
    oom_body.extend_from_slice(&1_000_000u32.to_le_bytes()); // canvas_width
    oom_body.extend_from_slice(&1_000_000u32.to_le_bytes()); // canvas_height
    oom_body.extend_from_slice(&(TILE_DIM as u16).to_le_bytes());
    oom_body.extend_from_slice(&0u16.to_le_bytes());
    oom_body.extend_from_slice(&100_000_000u32.to_le_bytes()); // entry_count!
    let oom_frame = sign_delta_frame(oom_body);
    assert!(matches!(
        CowSaveDelta::decode(&oom_frame),
        Err(ArenaError::CorruptDelta(_))
    ));

    // 2. Crafted edge tile with wrong width (canvas 65x64 -> tile (1,0) must have width == 1, not 64)
    let tile = TileData::solid(0xFF11_2233);
    let mut bad_edge = Vec::new();
    bad_edge.extend_from_slice(&BATIK_DELTA_MAGIC.to_le_bytes());
    bad_edge.extend_from_slice(&BATIK_ARENA_VERSION.to_le_bytes());
    bad_edge.extend_from_slice(&1u64.to_le_bytes());
    bad_edge.extend_from_slice(&2u64.to_le_bytes());
    bad_edge.extend_from_slice(&65u32.to_le_bytes());
    bad_edge.extend_from_slice(&64u32.to_le_bytes());
    bad_edge.extend_from_slice(&(TILE_DIM as u16).to_le_bytes());
    bad_edge.extend_from_slice(&0u16.to_le_bytes());
    bad_edge.extend_from_slice(&1u32.to_le_bytes());
    // Entry header for tile (1, 0) falsely claiming width=64, height=64
    bad_edge.extend_from_slice(&1u32.to_le_bytes()); // tile_index
    bad_edge.extend_from_slice(&1u16.to_le_bytes()); // tile_x
    bad_edge.extend_from_slice(&0u16.to_le_bytes()); // tile_y
    bad_edge.extend_from_slice(&64u16.to_le_bytes()); // bogus width (expected 1)
    bad_edge.extend_from_slice(&64u16.to_le_bytes()); // height
    bad_edge.extend_from_slice(&fnv1a_64_pixels(tile.pixels()).to_le_bytes());
    bad_edge.extend_from_slice(&crc32_pixels_le(tile.pixels()).to_le_bytes());
    for &p in tile.pixels() {
        bad_edge.extend_from_slice(&p.to_le_bytes());
    }
    let bad_edge_frame = sign_delta_frame(bad_edge);
    assert!(matches!(
        CowSaveDelta::decode(&bad_edge_frame),
        Err(ArenaError::CorruptDelta(_))
    ));

    // 3. Trailing garbage bytes after valid entries
    let mut arena = CanvasTileArena::new(65, 65, 0xFF00_1122).unwrap();
    arena.tile_pixels_mut(1, 1).unwrap()[0] = 0xFF99_8877;
    arena.finish_tile_write(1, 1).unwrap();
    let delta = arena.commit_save_delta();
    let mut valid_encoded = delta.encode();
    let decoded = CowSaveDelta::decode(&valid_encoded).expect("valid decode");
    assert_eq!(decoded.entries.len(), 1);
    assert_eq!(decoded.entries[0].width, 1);
    assert_eq!(decoded.entries[0].height, 1);

    // Strip old CRC, append 4 garbage bytes, re-sign -> must reject trailing garbage
    valid_encoded.truncate(valid_encoded.len() - 4);
    valid_encoded.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let trailing_frame = sign_delta_frame(valid_encoded);
    assert!(matches!(
        CowSaveDelta::decode(&trailing_frame),
        Err(ArenaError::CorruptDelta(_))
    ));
}

#[test]
fn test_apply_save_delta_atomic_on_error_and_journal_rollback() {
    let mut arena = CanvasTileArena::new(128, 128, 0xFF11_1111).unwrap();
    let before_epoch = arena.epoch();
    let before_tile0 = arena.tile_pixels(0, 0).unwrap()[0];

    // Delta with entry 0 valid, entry 1 out-of-bounds -> must NOT mutate tile 0!
    let bad_delta = CowSaveDelta {
        base_epoch: before_epoch,
        target_epoch: before_epoch + 1,
        canvas_width: 128,
        canvas_height: 128,
        tile_dim: TILE_DIM as u16,
        entries: vec![
            TileSaveEntry {
                tile_index: 0,
                tile_x: 0,
                tile_y: 0,
                width: 64,
                height: 64,
                content_hash: 0,
                tile_crc32: 0,
                tile: Arc::new(TileData::solid(0xFF99_9999)),
            },
            TileSaveEntry {
                tile_index: 99,
                tile_x: 99,
                tile_y: 0,
                width: 64,
                height: 64,
                content_hash: 0,
                tile_crc32: 0,
                tile: Arc::new(TileData::solid(0xFF88_8888)),
            },
        ],
        frame_crc32: 0,
    };

    assert_eq!(
        arena.apply_save_delta(&bad_delta),
        Err(ArenaError::TileOutOfBounds { tx: 99, ty: 0 })
    );
    assert_eq!(arena.epoch(), before_epoch);
    assert_eq!(arena.tile_pixels(0, 0).unwrap()[0], before_tile0);

    // Journal multi-frame rollback preserves exact last_epoch
    let mut journal = CowSaveJournal::new();
    let mut src = CanvasTileArena::new(130, 70, 0xFF22_3344).unwrap();
    let mut epochs = Vec::new();
    for i in 0..4u32 {
        let tx = (i as usize) % src.tiles_x();
        src.tile_pixels_mut(tx, 0).unwrap()[i as usize] = 0xFF00_0000 | (i * 0x1111);
        src.finish_tile_write(tx, 0).unwrap();
        let d = src.commit_save_delta();
        epochs.push(d.target_epoch);
        journal.append_delta(&d).unwrap();
    }
    assert_eq!(journal.frame_count(), 4);
    assert_eq!(journal.last_epoch(), epochs[3]);
    assert!(journal.rollback_last().is_some());
    assert_eq!(journal.last_epoch(), epochs[2]);
    assert!(journal.rollback_last().is_some());
    assert_eq!(journal.last_epoch(), epochs[1]);
    assert!(journal.rollback_last().is_some());
    assert_eq!(journal.last_epoch(), epochs[0]);
    assert!(journal.rollback_last().is_some());
    assert_eq!(journal.last_epoch(), 0);
    assert!(journal.rollback_last().is_none());
}

#[test]
fn test_pku_key_exhaustiveness_and_scanout_lifecycle() {
    assert_eq!(validate_pku_key(0), Err(ArenaError::InvalidPkuKey(0)));
    assert_eq!(validate_pku_key(16), Err(ArenaError::InvalidPkuKey(16)));
    assert_eq!(validate_pku_key(255), Err(ArenaError::InvalidPkuKey(255)));

    for key in MIN_PKU_KEY..=MAX_PKU_KEY {
        assert_eq!(validate_pku_key(key), Ok(key));
        let ro = reader_pkru_mask(key).unwrap();
        let rw = owner_rw_pkru_mask(key).unwrap();
        assert!(pkru_is_read_only(ro, key));
        assert!(pkru_allows_read(ro, key));
        assert!(!pkru_allows_write(ro, key));
        assert!(pkru_allows_read(rw, key));
        assert!(pkru_allows_write(rw, key));
        assert!(!pkru_is_read_only(rw, key));
        let down = apply_reader_pkru(rw, key).unwrap();
        assert!(pkru_is_read_only(down, key));
        assert!(!pkru_allows_read(revoked_pkru_mask(), key));
    }

    let mut arena = CanvasTileArena::new(193, 130, 0xFF30_4050).unwrap();
    let mut snap = arena.seal_scanout_snapshot(42, 7).unwrap();
    let ro7 = reader_pkru_mask(7).unwrap();
    assert_eq!(snap.header().magic, BATIK_SCANOUT_MAGIC);
    assert_eq!(snap.header().header_crc32, snap.header().compute_crc32());

    let lease = snap.acquire_reader_lease(99, ro7).unwrap();
    assert_eq!(snap.active_readers(), 1);
    snap.release_reader_lease(lease).unwrap();
    assert_eq!(snap.active_readers(), 0);
    // Double release must fail with InvalidLease
    assert_eq!(snap.release_reader_lease(lease), Err(ArenaError::InvalidLease));

    snap.revoke();
    assert_eq!(snap.state(), ScanoutState::Revoked);
    assert_eq!(snap.header().header_crc32, snap.header().compute_crc32());
    assert_eq!(snap.open_view(ro7).err(), Some(ArenaError::Revoked));
    assert!(snap.check_reclaimable().is_ok());

    // Verify ScanoutHeader CRC matches oracle
    let hdr: &ScanoutHeader = snap.header();
    let mut hbuf = [0u8; 60];
    hbuf[0..4].copy_from_slice(&hdr.magic.to_le_bytes());
    hbuf[4..8].copy_from_slice(&hdr.version.to_le_bytes());
    hbuf[8..12].copy_from_slice(&hdr.owner_pd.to_le_bytes());
    hbuf[12] = hdr.pku_key;
    hbuf[13] = hdr.pixel_format;
    hbuf[14..16].copy_from_slice(&hdr.flags.to_le_bytes());
    hbuf[16..24].copy_from_slice(&hdr.epoch.to_le_bytes());
    hbuf[24..32].copy_from_slice(&hdr.generation.to_le_bytes());
    hbuf[32..36].copy_from_slice(&hdr.width.to_le_bytes());
    hbuf[36..40].copy_from_slice(&hdr.height.to_le_bytes());
    hbuf[40..42].copy_from_slice(&hdr.tile_dim.to_le_bytes());
    hbuf[42..44].copy_from_slice(&hdr.tiles_x.to_le_bytes());
    hbuf[44..46].copy_from_slice(&hdr.tiles_y.to_le_bytes());
    hbuf[46..48].copy_from_slice(&hdr.dirty_tile_count.to_le_bytes());
    hbuf[48..52].copy_from_slice(&hdr.reader_pkru_mask.to_le_bytes());
    hbuf[52..60].copy_from_slice(&hdr.descriptors_vaddr.to_le_bytes());
    assert_eq!(hdr.header_crc32, oracle_crc32_ieee(&hbuf));
}

// ---------------------------------------------------------------------------
// 6. #[ignore] Release Benchmark Suite (warmup + black_box + min/p50/p99)
// ---------------------------------------------------------------------------

struct Stats {
    min_ns: f64,
    p50_ns: f64,
    p99_ns: f64,
}

fn measure<F: FnMut()>(warmup: usize, samples: usize, inner_iters: usize, mut f: F) -> Stats {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        for _ in 0..inner_iters {
            f();
        }
        let dt = t0.elapsed().as_nanos() as f64 / (inner_iters as f64);
        times.push(dt);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let min_ns = times[0];
    let p50_ns = times[samples / 2];
    let p99_ns = times[(samples * 99) / 100];
    Stats { min_ns, p50_ns, p99_ns }
}

fn print_row(name: &str, s: &Stats) {
    println!(
        "{:<42} min={:10.1} ns  p50={:10.1} ns  p99={:10.1} ns",
        name, s.min_ns, s.p50_ns, s.p99_ns
    );
}

#[test]
#[ignore]
fn bench_tile_arena_comprehensive() {
    println!("\n=== BATIK TILE_ARENA COMPREHENSIVE BENCHMARK (4K 3840x2160 = 2040 tiles) ===");

    // 1. CanvasTileArena::new (4K)
    let s_new = measure(5, 40, 1, || {
        let a = CanvasTileArena::new(black_box(3840), black_box(2160), black_box(0xFFFF_FFFF)).unwrap();
        black_box(a.tile_count());
    });
    print_row("CanvasTileArena::new (4K)", &s_new);

    // 2. DirtyTileBitmask::mark_rect (4K full canvas)
    let mut mask = DirtyTileBitmask::new(60, 34);
    let s_mark_rect = measure(50, 200, 100, || {
        mask.clear_all();
        mask.mark_rect(black_box(Rect::new(0, 0, 3840, 2160)), 3840, 2160);
        black_box(mask.words()[0]);
    });
    print_row("DirtyTileBitmask::mark_rect (4K full)", &s_mark_rect);

    // 3. DirtyTileBitmask::dirty_bounding_rect (4K 50% dirty)
    let mut mask_half = DirtyTileBitmask::new(60, 34);
    mask_half.mark_rect(Rect::new(640, 320, 2560, 1400), 3840, 2160);
    let s_bbox = measure(50, 200, 50, || {
        black_box(black_box(&mask_half).dirty_bounding_rect(3840, 2160));
    });
    print_row("DirtyTileBitmask::dirty_bounding_rect", &s_bbox);

    // 4. DirtyTileBitmask::iter_dirty (4K all 2040 tiles)
    let mask_all = DirtyTileBitmask::all_dirty(60, 34);
    let s_iter = measure(50, 200, 20, || {
        let mut acc = 0usize;
        for (i, tx, ty) in black_box(&mask_all).iter_dirty() {
            acc = acc.wrapping_add(i ^ tx ^ ty);
        }
        black_box(acc);
    });
    print_row("DirtyTileBitmask::iter_dirty (2040)", &s_iter);

    // 5. unique_tile_allocations (4K all 2040 unique)
    let mut arena_u = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    for ty in 0..arena_u.tiles_y() {
        for tx in 0..arena_u.tiles_x() {
            arena_u.tile_pixels_mut(tx, ty).unwrap()[0] = ((ty * 60 + tx) as u32) | 0xFF00_0000;
            arena_u.finish_tile_write(tx, ty).unwrap();
        }
    }
    let s_unique = measure(20, 100, 10, || {
        black_box(black_box(&arena_u).unique_tile_allocations());
    });
    print_row("unique_tile_allocations (4K unique)", &s_unique);

    // 6. write_rect_pixels (512x512 = 64 tiles on 4K canvas)
    let mut arena_w = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    let patch: Vec<u32> = (0..(512 * 512))
        .map(|i| 0xFF00_0000 | ((i as u32).wrapping_mul(0x9E37_79B9) & 0x00FF_FFFF))
        .collect();
    let s_write = measure(3, 30, 1, || {
        let n = arena_w
            .write_rect_pixels(black_box(Rect::new(256, 256, 512, 512)), black_box(&patch), 512)
            .unwrap();
        black_box(n);
    });
    print_row("write_rect_pixels (512x512 = 64 tiles)", &s_write);

    // 7. sync_dirty_tiles_with (16 dirty tiles on 4K canvas)
    let mut arena_sync = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    let s_sync = measure(5, 40, 1, || {
        arena_sync.mark_rect_dirty(Rect::new(512, 512, 256, 256));
        let n = arena_sync.sync_dirty_tiles_with(|rect, px, stride| {
            for ly in 0..rect.height {
                px[ly * stride..ly * stride + rect.width].fill(0xFF44_5566);
            }
        });
        black_box(n);
    });
    print_row("sync_dirty_tiles_with (16 tiles on 4K)", &s_sync);

    // 8. copy_to_flat_buffer (4K 3840x2160 full flatten)
    let mut flat = vec![0u32; 3840 * 2160];
    let s_flat = measure(3, 25, 1, || {
        arena_u.copy_to_flat_buffer(black_box(&mut flat)).unwrap();
        black_box(flat[0]);
    });
    print_row("copy_to_flat_buffer (4K 3840x2160)", &s_flat);

    // 9. begin_undo_checkpoint + commit_undo_delta (4-tile brush dab on 4K!)
    let mut arena_uc = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    arena_uc.set_max_undo_bytes(2 * 1024 * 1024);
    let mut toggle = 0u32;
    let s_undo_ckpt = measure(10, 60, 1, || {
        toggle = toggle.wrapping_add(1);
        arena_uc.begin_undo_checkpoint();
        for i in 0..4 {
            arena_uc.tile_pixels_mut(10 + i, 10).unwrap()[0] = 0xFF00_0000 | toggle;
            arena_uc.finish_tile_write(10 + i, 10).unwrap();
        }
        black_box(arena_uc.commit_undo_delta("dab"));
    });
    print_row("begin+commit_undo_delta (4 tiles, 4K)", &s_undo_ckpt);

    // 10. undo + redo round-trip (64-tile stroke on 4K!)
    let mut arena_ur = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    arena_ur.begin_undo_checkpoint();
    arena_ur
        .write_rect_pixels(Rect::new(256, 256, 512, 512), &patch, 512)
        .unwrap();
    arena_ur.commit_undo_delta("stroke-64");
    let s_undo_redo = measure(5, 40, 1, || {
        let u = arena_ur.undo().unwrap();
        let r = arena_ur.redo().unwrap();
        black_box((u.dirty_count(), r.dirty_count()));
    });
    print_row("undo + redo roundtrip (64 tiles, 4K)", &s_undo_redo);

    // 11. commit_save_delta (4 dirty tiles on 4K)
    let mut arena_sd4 = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    let s_save_4 = measure(10, 60, 1, || {
        for i in 0..4 {
            arena_sd4.tile_pixels_mut(i, 0).unwrap()[0] ^= 1;
            arena_sd4.finish_tile_write(i, 0).unwrap();
        }
        let d = arena_sd4.commit_save_delta();
        black_box(d.changed_tile_count());
    });
    print_row("commit_save_delta (4 dirty tiles, 4K)", &s_save_4);

    // 12. CowSaveDelta::encode & decode (64 tiles = 1 MiB)
    let mut arena_ed = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    arena_ed
        .write_rect_pixels(Rect::new(256, 256, 512, 512), &patch, 512)
        .unwrap();
    let delta64 = arena_ed.commit_save_delta();
    let s_encode = measure(5, 40, 1, || {
        let enc = black_box(&delta64).encode();
        black_box(enc.len());
    });
    print_row("CowSaveDelta::encode (64 tiles = 1MiB)", &s_encode);

    let encoded64 = delta64.encode();
    let s_decode = measure(5, 40, 1, || {
        let dec = CowSaveDelta::decode(black_box(&encoded64)).unwrap();
        black_box(dec.entries.len());
    });
    print_row("CowSaveDelta::decode (64 tiles = 1MiB)", &s_decode);

    // 13. seal_scanout_snapshot (4K, 16 dirty tiles)
    let mut arena_sc = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    let s_seal = measure(5, 40, 1, || {
        for i in 0..16 {
            arena_sc.tile_pixels_mut(i, 0).unwrap()[0] ^= 1;
        }
        let snap = arena_sc.seal_scanout_snapshot(1, 3).unwrap();
        black_box(snap.header().header_crc32);
    });
    print_row("seal_scanout_snapshot (4K, 16 dirty)", &s_seal);

    // 14. finish_tile_write on partial edge tile (63x64)
    let mut arena_edge = CanvasTileArena::new(63, 64, 0xFFFF_FFFF).unwrap();
    let s_edge_finish = measure(20, 100, 5, || {
        arena_edge.tile_pixels_mut(0, 0).unwrap()[0] ^= 1;
        arena_edge.finish_tile_write(0, 0).unwrap();
        black_box(arena_edge.tile_descriptor(0, 0).unwrap().crc32);
    });
    print_row("finish_tile_write (63x64 edge tile)", &s_edge_finish);

    // 15. CowSaveJournal::rollback_last (1 MiB delta frame)
    let s_rollback = measure(5, 40, 1, || {
        let mut j = CowSaveJournal::new();
        j.append_delta(&delta64).unwrap();
        let mut d2 = delta64.clone();
        d2.base_epoch = delta64.target_epoch;
        d2.target_epoch = delta64.target_epoch + 1;
        d2.entries.truncate(1);
        j.append_delta(&d2).unwrap();
        let popped = j.rollback_last().unwrap();
        black_box((popped.len(), j.last_epoch()));
    });
    print_row("CowSaveJournal::rollback_last (1MiB)", &s_rollback);

    // 16. begin_undo_checkpoint + commit_undo_delta (isolated from finish_tile_write)
    let mut arena_uc_only = CanvasTileArena::new(3840, 2160, 0xFFFF_FFFF).unwrap();
    arena_uc_only.set_max_undo_bytes(2 * 1024 * 1024);
    let s_uc_only = measure(10, 60, 1, || {
        arena_uc_only.begin_undo_checkpoint();
        arena_uc_only.tile_pixels_mut(5, 5).unwrap()[0] ^= 1;
        black_box(arena_uc_only.commit_undo_delta("1-tile"));
    });
    print_row("undo_ckpt+commit (1 tile, no finish)", &s_uc_only);
}
