// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests for zero-copy PKU-sealed `CanvasTileArena`, dirty-tile bitmasks,
//! RO-sealed scanout snapshots, reader-lease safety, and incremental CoW undo/save deltas.

use batik_core::blend::BlendMode;
use batik_core::brush::{Brush, BrushPreset, PointerSample, StrokeEngine};
use batik_core::document::{BackgroundMode, Document};
use batik_core::geom::Rect;
use batik_core::layer::LayerKind;
use batik_core::selection::SelectionMask;
use batik_core::tile_arena::{
    apply_reader_pkru, crc32_ieee, owner_rw_pkru_mask, pkru_allows_read, pkru_allows_write,
    pkru_is_read_only, reader_pkru_mask, revoked_pkru_mask, ArenaError, CanvasTileArena,
    CowSaveDelta, CowSaveJournal, DirtyTileBitmask, ScanoutHeader, ScanoutState, TileData,
    TileDescriptor, BATIK_SCANOUT_MAGIC, TILE_BYTES, TILE_DIM, TILE_FLAG_DIRTY,
    TILE_FLAG_RO_SEALED,
};
use sex_image::Limits;

#[test]
fn test_64b_alignment_and_cow_initial_sharing() {
    assert_eq!(core::mem::size_of::<TileDescriptor>(), 64);
    assert_eq!(core::mem::align_of::<TileDescriptor>(), 64);
    assert_eq!(core::mem::size_of::<ScanoutHeader>(), 64);
    assert_eq!(core::mem::align_of::<ScanoutHeader>(), 64);
    assert_eq!(core::mem::align_of::<TileData>(), 64);
    assert_eq!(core::mem::size_of::<TileData>(), TILE_BYTES);

    let mut arena = CanvasTileArena::new(512, 512, 0xFFFF_FFFF).expect("create 512x512 arena");
    assert_eq!(arena.tiles_x(), 8);
    assert_eq!(arena.tiles_y(), 8);
    assert_eq!(arena.tile_count(), 64);

    // All 64 tiles CoW-share a single 16 KiB TileData allocation at creation.
    assert_eq!(arena.unique_tile_allocations(), 1);

    // Every descriptor and backing pixel buffer is strictly 64-byte aligned.
    for desc in arena.descriptors() {
        let desc_addr = desc as *const TileDescriptor as usize;
        assert_eq!(desc_addr % 64, 0, "TileDescriptor must be 64B aligned");
        assert_eq!(desc.pixel_vaddr % 64, 0, "Tile pixel buffer must be 64B aligned");
        assert!(desc.is_opaque());
    }

    // Mutate 1 pixel in tile (3, 4); only that single tile is CoW-duplicated.
    let before_untouched_vaddr = arena.tile_descriptor(0, 0).unwrap().pixel_vaddr;
    {
        let tile = arena.tile_pixels_mut(3, 4).unwrap();
        tile[0] = 0xFF12_3456;
    }
    arena.finish_tile_write(3, 4).unwrap();

    assert_eq!(arena.unique_tile_allocations(), 2);
    assert_eq!(
        arena.tile_descriptor(0, 0).unwrap().pixel_vaddr,
        before_untouched_vaddr
    );
    assert_ne!(
        arena.tile_descriptor(3, 4).unwrap().pixel_vaddr,
        before_untouched_vaddr
    );
    assert_eq!(arena.tile_pixels(3, 4).unwrap()[0], 0xFF12_3456);
    assert_eq!(arena.tile_pixels(0, 0).unwrap()[0], 0xFFFF_FFFF);
}

#[test]
fn test_edge_tile_clamping_and_flat_roundtrip() {
    let mut arena = CanvasTileArena::new(130, 75, 0xFF00_0000).expect("130x75 arena");
    assert_eq!(arena.tiles_x(), 3);
    assert_eq!(arena.tiles_y(), 2);
    assert_eq!(arena.tile_count(), 6);

    let corner = arena.tile_descriptor(2, 1).unwrap();
    assert_eq!(corner.pixel_x, 128);
    assert_eq!(corner.pixel_y, 64);
    assert_eq!(corner.width, 2);
    assert_eq!(corner.height, 11);
    assert_eq!(corner.rect(), Rect::new(128, 64, 2, 11));

    // Write a 20x10 rectangle spanning tile boundaries (54..74, 60..70)
    let mut patch = vec![0u32; 20 * 10];
    for y in 0..10 {
        for x in 0..20 {
            patch[y * 20 + x] = 0xFF00_0000 | ((y as u32) << 8) | (x as u32);
        }
    }
    let touched = arena
        .write_rect_pixels(Rect::new(54, 60, 20, 10), &patch, 20)
        .expect("write cross-tile rect");
    assert_eq!(touched, 4);

    let mut flat = vec![0u32; 130 * 75];
    arena.copy_to_flat_buffer(&mut flat).expect("flatten");
    for y in 0..75 {
        for x in 0..130 {
            let p = flat[y * 130 + x];
            if (54..74).contains(&x) && (60..70).contains(&y) {
                let expected = 0xFF00_0000 | (((y - 60) as u32) << 8) | ((x - 54) as u32);
                assert_eq!(p, expected, "mismatch at ({x}, {y})");
            } else {
                assert_eq!(p, 0xFF00_0000, "unexpected write at ({x}, {y})");
            }
        }
    }
}

#[test]
fn test_dirty_tile_bitmask_and_selective_document_compositing() {
    // Test bitmask spanning multiple u64 words (10x10 = 100 tiles -> 2 words)
    let mut mask = DirtyTileBitmask::new(10, 10);
    assert_eq!(mask.words().len(), 2);
    mask.mark_all();
    assert_eq!(mask.dirty_count(), 100);
    mask.clear_all();
    assert_eq!(mask.dirty_count(), 0);

    mask.mark_rect(Rect::new(63, 63, 4, 4), 640, 640);
    // Straddles tiles (0,0), (1,0), (0,1), (1,1)
    assert_eq!(mask.dirty_count(), 4);
    assert_eq!(
        mask.dirty_bounding_rect(640, 640),
        Some(Rect::new(0, 0, 128, 128))
    );
    let coords: Vec<(usize, usize)> = mask.iter_dirty().map(|(_, tx, ty)| (tx, ty)).collect();
    assert_eq!(coords, vec![(0, 0), (1, 0), (0, 1), (1, 1)]);

    // Document -> CanvasTileArena selective re-compositing
    let mut doc = Document::new(256, 256, BackgroundMode::Solid(0xFFFF_FFFF), Limits::PHOTO)
        .expect("doc");
    let layer_id = doc
        .add_raster_layer("Paint", BlendMode::Normal, 255)
        .expect("layer");
    let mut arena = doc.to_tile_arena().expect("initial arena");
    assert_eq!(arena.tile_count(), 16);
    assert!(!arena.dirty_mask().any_dirty());

    let clean_vaddr_3_3 = arena.tile_descriptor(3, 3).unwrap().pixel_vaddr;
    let clean_gen_3_3 = arena.tile_descriptor(3, 3).unwrap().generation;

    // Paint a small dab inside tile (0, 0) only
    let mut brush = Brush::from_preset(BrushPreset::HardRound);
    brush.size = 10.0;
    brush.color = 0xFFFF_0000;
    let mut engine = StrokeEngine::new(brush);
    let sel = SelectionMask::new(256, 256).unwrap();
    let sample = PointerSample::new(20.0, 20.0, 1.0);
    let dirty_rect = {
        let layer = doc.get_layer_mut(layer_id).unwrap();
        let LayerKind::Raster(ref mut raster) = layer.kind else {
            panic!("expected raster");
        };
        engine.paint_to_dirty(raster, &sel, sample).unwrap().unwrap()
    };

    let updated = doc.sync_tile_arena_rect(&mut arena, dirty_rect).unwrap();
    assert_eq!(updated, 1, "only tile (0, 0) should be re-composited");
    assert_eq!(arena.tile_pixels(0, 0).unwrap()[20 * TILE_DIM + 20], 0xFFFF_0000);

    // Clean tile (3, 3) was NOT touched or copied
    assert_eq!(arena.tile_descriptor(3, 3).unwrap().pixel_vaddr, clean_vaddr_3_3);
    assert_eq!(arena.tile_descriptor(3, 3).unwrap().generation, clean_gen_3_3);
}

#[test]
fn test_ro_sealed_pku_scanout_zero_copy_and_reader_leases() {
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    // Verify PKRU bitmask semantics (AD=0, WD=1 for RO)
    let ro3 = reader_pkru_mask(3).unwrap();
    assert!(pkru_is_read_only(ro3, 3));
    assert!(pkru_allows_read(ro3, 3));
    assert!(!pkru_allows_write(ro3, 3));
    assert!(!pkru_allows_read(ro3, 4));
    assert!(!pkru_allows_write(ro3, 4));

    let rw3 = owner_rw_pkru_mask(3).unwrap();
    assert!(pkru_allows_write(rw3, 3));
    assert!(!pkru_is_read_only(rw3, 3));

    // apply_reader_pkru strips write permission while preserving other bits
    let downgraded = apply_reader_pkru(rw3, 3).unwrap();
    assert!(pkru_is_read_only(downgraded, 3));
    assert!(!pkru_allows_write(downgraded, 3));
    assert!(!pkru_allows_read(revoked_pkru_mask(), 3));

    let mut arena = CanvasTileArena::new(192, 128, 0xFF20_4060).expect("192x128 arena");
    let _epoch1 = arena.publish_scanout(1, 3).expect("publish initial scanout");
    let snap1 = arena.front_scanout().unwrap();
    assert_eq!(snap1.header().magic, BATIK_SCANOUT_MAGIC);
    assert_eq!(snap1.header().dirty_tile_count, 6);
    assert_eq!(snap1.state(), ScanoutState::SealedReadOnly);

    // Reject RW mask or wrong key
    assert_eq!(
        snap1.open_view(rw3).err(),
        Some(ArenaError::UnsafePkruMask(rw3))
    );
    assert_eq!(
        snap1.open_view(reader_pkru_mask(4).unwrap()).err(),
        Some(ArenaError::UnsafePkruMask(reader_pkru_mask(4).unwrap()))
    );

    // Open RO-sealed view and verify 0 RGBA copies (identical backing pointer addresses)
    let view1 = snap1.open_view(ro3).expect("open RO view");
    for ty in 0..2 {
        for tx in 0..3 {
            let view_ptr = view1.tile_pixels(tx, ty).unwrap().as_ptr();
            let arena_ptr = arena.tile_pixels(tx, ty).unwrap().as_ptr();
            assert_eq!(
                view_ptr, arena_ptr,
                "scanout view must reference tile ({tx}, {ty}) with 0 copies"
            );
            let desc = view1.tile_descriptor(tx, ty).unwrap();
            assert_ne!(desc.flags & TILE_FLAG_RO_SEALED, 0);
            assert_ne!(desc.flags & TILE_FLAG_DIRTY, 0);
            assert_eq!(desc.pku_key, 3);
            view1.verify_tile_integrity(tx, ty).unwrap();
        }
    }

    // Acquire a reader lease on front scanout, then mutate 1 tile and publish frame 2.
    let lease1 = arena
        .front_scanout()
        .unwrap()
        .acquire_reader_lease(77, ro3)
        .expect("acquire lease");
    assert_eq!(arena.front_scanout().unwrap().active_readers(), 1);

    {
        let t = arena.tile_pixels_mut(2, 1).unwrap();
        t[0] = 0xFFAA_BBCC;
    }
    arena.finish_tile_write(2, 1).unwrap();

    let _epoch2 = arena.publish_scanout(1, 3).expect("publish frame 2");
    let snap2 = arena.front_scanout().unwrap();
    assert_eq!(snap2.header().dirty_tile_count, 1);
    assert!(snap2.dirty_mask().is_dirty(2, 1));
    assert!(!snap2.dirty_mask().is_dirty(0, 0));

    let view2 = snap2.open_view(ro3).unwrap();
    assert_eq!(view2.damage_rects(), vec![Rect::new(128, 64, 64, 64)]);
    assert_eq!(
        view2.tile_pixels(2, 1).unwrap().as_ptr(),
        arena.tile_pixels(2, 1).unwrap().as_ptr()
    );
    assert_eq!(view2.tile_row(2, 1, 0).unwrap()[0], 0xFFAA_BBCC);

    // Frame 1 is retired & revoked, pinned in retired list until lease1 is released!
    assert_eq!(arena.pinned_retired_scanouts(), 1);
    assert_eq!(arena.reclaim_retired_scanouts(), 0);

    // Simulate releasing the lease by dropping the pinned retired scanout check via standalone snapshot
    let mut standalone = arena.seal_scanout_snapshot(1, 3).unwrap();
    let s_lease = standalone.acquire_reader_lease(88, ro3).unwrap();
    standalone.revoke();
    assert_eq!(
        standalone.open_view(ro3).err(),
        Some(ArenaError::Revoked)
    );
    assert_eq!(
        standalone.check_reclaimable(),
        Err(ArenaError::ReadersStillActive(1))
    );
    standalone.release_reader_lease(s_lease).unwrap();
    assert!(standalone.check_reclaimable().is_ok());

    let _ = lease1;
}

#[test]
fn test_cow_undo_redo_and_budget_eviction() {
    let mut arena = CanvasTileArena::new(512, 512, 0xFFFF_FFFF).expect("512x512");
    let orig_tile_1_1_vaddr = arena.tile_descriptor(1, 1).unwrap().pixel_vaddr;

    // Edit 1: touch only tile (1, 1)
    arena.begin_undo_checkpoint();
    arena.tile_pixels_mut(1, 1).unwrap()[10] = 0xFF11_2233;
    arena.finish_tile_write(1, 1).unwrap();
    let changed = arena.commit_undo_delta("dab-1");
    assert_eq!(changed, 1);
    assert_eq!(arena.undo_len(), 1);
    assert!(
        arena.undo_bytes() < 32 * 1024,
        "CoW undo delta should store only 1 tile (~16 KiB), not 1 MiB"
    );
    let edit1_vaddr = arena.tile_descriptor(1, 1).unwrap().pixel_vaddr;

    // Edit 2: touch tile (4, 5)
    arena.begin_undo_checkpoint();
    arena.tile_pixels_mut(4, 5).unwrap()[5] = 0xFF44_5566;
    arena.finish_tile_write(4, 5).unwrap();
    assert_eq!(arena.commit_undo_delta("dab-2"), 1);
    assert_eq!(arena.undo_len(), 2);

    // Undo Edit 2 -> tile (4, 5) reverts to white, tile (1, 1) untouched
    let restored2 = arena.undo().expect("undo edit 2");
    assert_eq!(restored2.dirty_count(), 1);
    assert!(restored2.is_dirty(4, 5));
    assert_eq!(arena.tile_pixels(4, 5).unwrap()[5], 0xFFFF_FFFF);
    assert_eq!(arena.tile_pixels(1, 1).unwrap()[10], 0xFF11_2233);
    assert_eq!(arena.redo_len(), 1);

    // Undo Edit 1 -> exact original Arc<TileData> vaddr restored with 0 pixel copies!
    let restored1 = arena.undo().expect("undo edit 1");
    assert!(restored1.is_dirty(1, 1));
    assert_eq!(
        arena.tile_descriptor(1, 1).unwrap().pixel_vaddr,
        orig_tile_1_1_vaddr
    );
    assert_eq!(arena.tile_pixels(1, 1).unwrap()[10], 0xFFFF_FFFF);
    assert!(!arena.can_undo());
    assert_eq!(arena.redo_len(), 2);

    // Redo Edit 1 -> exact edit1 Arc<TileData> vaddr restored with 0 pixel copies!
    let redone1 = arena.redo().expect("redo edit 1");
    assert!(redone1.is_dirty(1, 1));
    assert_eq!(arena.tile_descriptor(1, 1).unwrap().pixel_vaddr, edit1_vaddr);
    assert_eq!(arena.tile_pixels(1, 1).unwrap()[10], 0xFF11_2233);

    // Budget eviction keeps at least 1 newest entry when budget is smaller than 2 deltas
    arena.set_max_undo_bytes(20 * 1024);
    arena.begin_undo_checkpoint();
    arena.tile_pixels_mut(0, 0).unwrap()[0] = 0xFF77_8899;
    arena.finish_tile_write(0, 0).unwrap();
    arena.commit_undo_delta("dab-3");
    assert_eq!(arena.undo_len(), 1);
    assert_eq!(arena.redo_len(), 0);
}

#[test]
fn test_cow_save_delta_and_journal_replay_corruption_rejection() {
    let mut src = CanvasTileArena::new(256, 256, 0xFFFF_FFFF).expect("src 256x256");

    // No changes yet -> empty save delta
    let empty_delta = src.commit_save_delta();
    assert_eq!(empty_delta.changed_tile_count(), 0);

    let mut journal = CowSaveJournal::new();

    // Mutate 2 tiles out of 16, commit incremental save delta #1
    src.tile_pixels_mut(0, 0).unwrap()[7] = 0xFFFF_0000;
    src.finish_tile_write(0, 0).unwrap();
    src.tile_pixels_mut(3, 2).unwrap()[12] = 0xFF00_FF00;
    src.finish_tile_write(3, 2).unwrap();

    let delta1 = src.commit_save_delta();
    assert_eq!(delta1.changed_tile_count(), 2);
    let bytes1 = delta1.encode();
    assert!(
        bytes1.len() < 40 * 1024,
        "2-tile CoW delta ({} B) must be far smaller than 256 KiB full rewrite",
        bytes1.len()
    );
    journal.append_delta(&delta1).expect("append delta1");

    // Verify tamper detection on serialized delta frame
    let mut tampered = bytes1.clone();
    tampered[60] ^= 0x01;
    assert!(matches!(
        CowSaveDelta::decode(&tampered),
        Err(ArenaError::CrcMismatch { .. })
    ));
    assert!(matches!(
        CowSaveDelta::decode(&bytes1[..20]),
        Err(ArenaError::CorruptDelta(_))
    ));

    // Mutate 1 more tile, commit incremental save delta #2
    src.tile_pixels_mut(1, 1).unwrap()[99] = 0xFF00_00FF;
    src.finish_tile_write(1, 1).unwrap();
    let delta2 = src.commit_save_delta();
    assert_eq!(delta2.changed_tile_count(), 1);
    journal.append_delta(&delta2).expect("append delta2");

    // Replay journal onto a fresh arena and verify exact pixel equivalence
    let mut dst = CanvasTileArena::new(256, 256, 0xFFFF_FFFF).expect("dst 256x256");
    journal.replay_into(&mut dst).expect("replay journal");
    let mut src_flat = vec![0u32; 256 * 256];
    let mut dst_flat = vec![0u32; 256 * 256];
    src.copy_to_flat_buffer(&mut src_flat).unwrap();
    dst.copy_to_flat_buffer(&mut dst_flat).unwrap();
    assert_eq!(src_flat, dst_flat);

    // Epoch mismatch rejection
    let mut out_of_order = CanvasTileArena::new(256, 256, 0xFFFF_FFFF).expect("ooo");
    assert!(matches!(
        out_of_order.apply_save_delta(&delta2),
        Err(ArenaError::EpochMismatch { .. })
    ));

    // Rollback & journal compaction
    assert!(journal.rollback_last().is_some());
    assert_eq!(journal.frame_count(), 1);
    let compacted_bytes = journal.compact_to_checkpoint(&src);
    assert_eq!(journal.frame_count(), 1);
    assert!(compacted_bytes > bytes1.len());

    let mut replayed_compact = CanvasTileArena::new(256, 256, 0xFFFF_FFFF).unwrap();
    journal
        .replay_into(&mut replayed_compact)
        .expect("replay compacted checkpoint");
    let mut compact_flat = vec![0u32; 256 * 256];
    replayed_compact.copy_to_flat_buffer(&mut compact_flat).unwrap();
    assert_eq!(src_flat, compact_flat);
}
