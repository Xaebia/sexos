// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end integration tests for the zero-copy **Burlesque** -> **Cabaret**
//! live presentation bridge (`LivePresentationBridge`).
//!
//! Validates:
//! - Zero-copy RO-sealed `PresentationArena` (`Rgba8888Straight` & `Argb8888Premul`)
//!   -> `LivePresentationBridge` -> `RoFrameBank` & linear FP32 compositor handoff
//! - RAII `SlideFrameLease` / `ScopedPresentationFrame` / `SealedFrameView`
//!   reader-lease safety and non-tearing double-buffered reclamation
//! - Strict epoch monotonicity, unchanged deduplication, and stale/regressed epoch rejection
//! - O(1) membrane revocation (`PresentationArena::revoke`) and `rearm` recovery
//! - `SasosControlEndpoint` scene-switch triggers (Program, Preview+TAKE, OverlayMode,
//!   edge-triggering, and decoupled cross-PD endpoint drain)

use burlesque_core::{
    pkru_is_revoked, pkru_is_ro_sealed, ArenaError, LivePresentationSource, PixelEncoding,
    PresentationArena, PresentationOverlayMode, PublishOutcome, SlideFrameDescriptor,
    SlidePublishMeta, DEFAULT_PRESENTATION_PKU_KEY,
};
use cabaret::control::{drain_sasos_control_endpoint, run_cli_args};
use cabaret::presentation_bridge::{
    BridgeConfig, BridgeError, BridgeSyncOutcome, LivePresentationBridge, SceneSwitchTarget,
    SlideSceneTrigger,
};
use cabaret::render::{
    render_program_frame, render_program_frame_with_presentation_lease, UI_PREVIEW_H, UI_PREVIEW_W,
};
use cabaret::studio::CabaretStudio;
use cabaret_core::frame_bank::{
    pkru_is_read_only, FrameBankError, PresentationOverlayKind, RoFrameBank,
};
use cabaret_core::scene::SourceKind;
use cabaret_proto::json::JsonVal;
use cabaret_proto::sasos_ring::{SasosControlEndpoint, SasosControlReply};

const TEST_DECK_MD: &str = r#"# Opening Keynote
- Zero-Copy SASOS Presentation Arena
- Hardware PKU RO-Sealing
<!-- build: 1 DissolveIn 200 -->
<!-- build: 2 DissolveIn 200 -->
---
# Live Coding Demo
- Real-Time Scene Triggering via SasosControlEndpoint
- Non-Tearing Double-Buffered Frame Bank
<!-- build: 1 DissolveIn 200 -->
---
# Q&A and Wrap-Up
- Thank you for watching Cabaret on SexOS
"#;

#[test]
fn zero_copy_rgba8_and_argb_arena_to_frame_bank_and_compositor() {
    let mut source = LivePresentationSource::from_markdown(TEST_DECK_MD).expect("deck");
    source.set_animate_steps(false);

    let mut arena = PresentationArena::with_encoding(
        UI_PREVIEW_W,
        UI_PREVIEW_H,
        DEFAULT_PRESENTATION_PKU_KEY,
        PixelEncoding::Rgba8888Straight,
    )
    .expect("create rgba8 arena");
    let mut studio = CabaretStudio::new_seeded();
    let mut bridge = LivePresentationBridge::new();

    // Ensure Program is on Main Camera & Slides (which displays presentation_deck).
    studio.set_program_studio(studio.studios.main_camera_slides);

    // 1. Publish Slide 0 into PresentationArena and sync into CabaretStudio.
    let desc1 = source
        .publish_to_arena(&mut arena, UI_PREVIEW_W, UI_PREVIEW_H, 10_000)
        .expect("publish slide 0");
    assert_eq!(desc1.epoch, 1);
    assert_eq!(desc1.slide_index, 0);
    assert!(desc1.is_ro_sealed());
    assert!(pkru_is_ro_sealed(desc1.pkru_word(), DEFAULT_PRESENTATION_PKU_KEY));

    // Verify wire round-trip of the 64-byte cache-line descriptor.
    let wire = desc1.to_bytes();
    assert_eq!(SlideFrameDescriptor::from_bytes(&wire).unwrap(), desc1);

    let outcome1 = bridge
        .sync_to_studio(&arena, &mut studio)
        .expect("sync slide 0");
    let (ptr1, bank_handle1) = match outcome1 {
        BridgeSyncOutcome::Ingested {
            descriptor,
            arena_buffer_ptr,
            frame_bank_handle,
            ..
        } => {
            assert_eq!(descriptor, desc1);
            (arena_buffer_ptr, frame_bank_handle.expect("mirrored handle"))
        }
        other => panic!("expected Ingested, got {other:?}"),
    };

    // Prove zero-copy pointer identity & zero bytes copied to readers in PresentationArena.
    let direct_lease = arena.acquire_front().expect("second concurrent reader");
    assert_eq!(direct_lease.buffer_ptr_addr(), ptr1);
    assert_eq!(arena.stats().bytes_copied_to_readers, 0);
    assert_eq!(bridge.stats().bytes_copied_from_arena, 0);
    assert!(direct_lease.verify_integrity());
    drop(direct_lease);

    // Verify RoFrameBank sealed handle, PKRU read-only mask, and zero-copy view.
    assert!(pkru_is_read_only(
        bank_handle1.descriptor.reader_pkru_mask,
        studio.presentation_frame_bank.pku_key()
    ));
    assert_eq!(bank_handle1.descriptor.slide_index, 0);
    assert_eq!(bank_handle1.descriptor.total_slides, 3);
    assert_eq!(
        bank_handle1.descriptor.overlay_mode,
        PresentationOverlayKind::FullSlide as u8
    );

    {
        let view = studio
            .open_presentation_frame_view()
            .expect("open view")
            .expect("some view");
        assert_eq!(view.bytes_copied(), 0);
        assert_eq!(view.width(), UI_PREVIEW_W);
        assert_eq!(view.height(), UI_PREVIEW_H);
        assert_eq!(view.overlay_mode(), PresentationOverlayKind::FullSlide);
    }

    let fb_slide0 = render_program_frame(&mut studio, UI_PREVIEW_W, UI_PREVIEW_H);

    // 2. Advance to Slide 1 with TransparentSlide overlay and publish into slot 1.
    source.goto_slide(1);
    source.set_overlay_mode(PresentationOverlayMode::TransparentSlide);
    let desc2 = source
        .publish_to_arena(&mut arena, UI_PREVIEW_W, UI_PREVIEW_H, 20_000)
        .expect("publish slide 1");
    assert_eq!(desc2.epoch, 2);
    assert_eq!(desc2.slot_index, 1);
    assert!(desc2.has_transparency());

    let outcome2 = bridge
        .sync_to_studio(&arena, &mut studio)
        .expect("sync slide 1");
    match outcome2 {
        BridgeSyncOutcome::Ingested {
            descriptor,
            arena_buffer_ptr,
            frame_bank_handle,
            ..
        } => {
            assert_eq!(descriptor.epoch, 2);
            assert_ne!(arena_buffer_ptr, ptr1, "double-buffered slot pointer must flip");
            let fh = frame_bank_handle.expect("bank handle");
            assert_eq!(fh.descriptor.slide_index, 1);
            assert_eq!(
                fh.descriptor.overlay_mode,
                PresentationOverlayKind::TransparentSlide as u8
            );
            assert!(fh.descriptor.sequence > bank_handle1.descriptor.sequence);
        }
        other => panic!("expected Ingested, got {other:?}"),
    }

    // Verify Cabaret scene metadata updated and compositor output visibly changed.
    if let Some(src) = studio.collection.source(studio.sources.presentation_deck) {
        assert!(matches!(
            src.kind,
            SourceKind::PresentationDeck {
                slide_idx: 1,
                build_step: 0,
                ..
            }
        ));
    } else {
        panic!("missing presentation_deck source");
    }

    let fb_slide1 = render_program_frame(&mut studio, UI_PREVIEW_W, UI_PREVIEW_H);
    assert_ne!(fb_slide0.pixels, fb_slide1.pixels);

    // 3. Also verify native Argb8888Premul arena path end-to-end (direct u32 -> linear FP32 & RoFrameBank).
    let mut argb_arena = PresentationArena::new(64, 36, 7).expect("argb arena");
    let mut argb_bridge = LivePresentationBridge::new();
    let mut argb_studio = CabaretStudio::new_seeded();
    let argb_desc = argb_arena
        .publish_argb_with(
            SlidePublishMeta {
                slide_index: 2,
                total_slides: 3,
                step_index: 1,
                total_steps: 2,
                overlay_mode: PresentationOverlayMode::LowerThird,
                is_animating: false,
            },
            64,
            36,
            30_000,
            |buf, _w, _h| {
                // Semi-transparent premultiplied magenta (a=128, r_premul=128, g=0, b_premul=64)
                buf.fill(0x8080_0040);
                true
            },
        )
        .expect("publish argb");
    assert_eq!(argb_desc.encoding(), Some(PixelEncoding::Argb8888Premul));

    let argb_out = argb_bridge
        .sync_to_studio(&argb_arena, &mut argb_studio)
        .expect("sync argb");
    assert!(argb_out.was_ingested());
    assert_eq!(argb_studio.presentation_fb_cache.width, 64);
    assert_eq!(argb_studio.presentation_fb_cache.height, 36);
    let px = argb_studio.presentation_fb_cache.get_pixel(0, 0).unwrap();
    assert!(px[0] > 0.9, "unpremultiplied red should be near 1.0, got {}", px[0]);
    assert!(px[1] < 0.01, "green should be 0.0, got {}", px[1]);
    assert!((px[3] - (128.0 / 255.0)).abs() < 0.01);
}

#[test]
fn raii_reader_lease_reclamation_safety_and_double_buffer_no_tear() {
    let mut source = LivePresentationSource::from_markdown(TEST_DECK_MD).expect("deck");
    source.set_animate_steps(false);

    let mut arena = PresentationArena::with_encoding(
        160,
        90,
        DEFAULT_PRESENTATION_PKU_KEY,
        PixelEncoding::Rgba8888Straight,
    )
    .expect("arena");
    let mut studio = CabaretStudio::new_seeded();
    let mut bridge = LivePresentationBridge::new();

    // Publish Slide 0 -> Slot 0 (epoch 1).
    let d1 = source
        .publish_to_arena(&mut arena, 160, 90, 1_000)
        .expect("publish 1");
    assert_eq!(d1.slot_index, 0);

    // Bridge acquires and pins RAII SlideFrameLease on Slot 0.
    assert!(bridge.sync_to_studio(&arena, &mut studio).unwrap().was_ingested());
    assert_eq!(arena.control_block().slot_leases(0), 1);
    assert_eq!(arena.control_block().slot_leases(1), 0);
    assert!(bridge.active_lease_valid());

    // Snapshot pinned Slot 0 bytes directly from active lease.
    let slot0_snapshot = bridge
        .active_lease()
        .unwrap()
        .rgba_bytes()
        .unwrap()
        .to_vec();

    // Producer publishes Slide 1 -> succeeds into Slot 1 without tearing Slot 0!
    source.goto_slide(1);
    let d2 = source
        .publish_to_arena(&mut arena, 160, 90, 2_000)
        .expect("publish 2 into back slot 1");
    assert_eq!(d2.slot_index, 1);
    assert_eq!(d2.epoch, 2);

    // Producer tries to publish Slide 2 while Cabaret STILL holds Slot 0 lease ->
    // MUST refuse with BackBufferLeased (zero tearing!).
    source.goto_slide(2);
    let conflict = source.publish_to_arena(&mut arena, 160, 90, 3_000);
    assert_eq!(
        conflict,
        Err(ArenaError::BackBufferLeased {
            slot: 0,
            active_leases: 1
        })
    );
    assert_eq!(arena.stats().lease_conflicts, 1);
    // Slot 0 bytes remain bit-identical while leased.
    assert_eq!(
        bridge.active_lease().unwrap().rgba_bytes().unwrap(),
        slot0_snapshot.as_slice()
    );

    // Cabaret ingests epoch 2 -> atomically swaps active_lease to Slot 1 and drops Slot 0 lease!
    assert!(bridge.sync_to_studio(&arena, &mut studio).unwrap().was_ingested());
    assert_eq!(arena.control_block().slot_leases(0), 0);
    assert_eq!(arena.control_block().slot_leases(1), 1);

    // Now producer can immediately reclaim Slot 0 for Slide 2 with zero allocations!
    let d3 = source
        .publish_to_arena(&mut arena, 160, 90, 4_000)
        .expect("publish 3 into reclaimed slot 0");
    assert_eq!(d3.slot_index, 0);
    assert_eq!(d3.epoch, 3);

    // Verify RoFrameBank RAII SealedFrameView also guards bank reclamation.
    {
        let bank_view = studio
            .open_presentation_frame_view()
            .unwrap()
            .expect("active bank view");
        let active_slot = bank_view.descriptor().slot_index as usize;
        assert_eq!(studio.presentation_frame_bank.slot_active_readers(active_slot), Some(1));
        drop(bank_view);
        assert_eq!(studio.presentation_frame_bank.slot_active_readers(active_slot), Some(0));
    }
    // Hold an IPC lease on RoFrameBank and confirm reclaim_slot rejects while active.
    let bank_handle = {
        let view = studio.open_presentation_frame_view().unwrap().unwrap();
        *view.handle()
    };
    let ipc_lease = studio
        .presentation_frame_bank
        .acquire_ipc_lease(2, &bank_handle)
        .expect("acquire ipc lease");
    assert_eq!(
        studio
            .presentation_frame_bank
            .reclaim_slot(bank_handle.descriptor.slot_index as usize),
        Err(FrameBankError::ReadersStillActive(1))
    );
    studio
        .presentation_frame_bank
        .release_ipc_lease(ipc_lease)
        .expect("release ipc lease");

    // Verify ScopedPresentationFrame RAII guard drops lease immediately at end of scope.
    let mut scoped_bridge = LivePresentationBridge::new();
    {
        let guard = scoped_bridge
            .acquire_scoped(&arena)
            .expect("acquire scoped")
            .expect("new epoch 3");
        assert_eq!(guard.slot_index(), 0);
        assert_eq!(guard.epoch(), 3);
        assert_eq!(arena.control_block().slot_leases(0), 1);
    }
    assert_eq!(arena.control_block().slot_leases(0), 0);

    // Dropping the main bridge releases Slot 1 lease as well.
    drop(bridge);
    assert_eq!(arena.control_block().slot_leases(1), 0);
}

#[test]
fn epoch_monotonicity_deduplication_and_regression_rejection() {
    let mut source = LivePresentationSource::from_markdown(TEST_DECK_MD).expect("deck");
    source.set_animate_steps(false);

    let mut arena = PresentationArena::with_encoding(
        128,
        72,
        DEFAULT_PRESENTATION_PKU_KEY,
        PixelEncoding::Rgba8888Straight,
    )
    .expect("arena");
    let mut studio = CabaretStudio::new_seeded();
    let mut bridge = LivePresentationBridge::new();

    // Unpublished arena rejected cleanly.
    assert_eq!(
        bridge.sync_to_studio(&arena, &mut studio).unwrap_err(),
        BridgeError::Unpublished
    );

    // Publish epoch 1.
    source
        .publish_to_arena(&mut arena, 128, 72, 100)
        .expect("epoch 1");
    let stale_lease_epoch1 = arena.acquire_front().expect("hold epoch 1 lease");

    assert!(bridge.sync_to_studio(&arena, &mut studio).unwrap().was_ingested());
    assert_eq!(bridge.last_epoch(), 1);

    // Polling again with no new publish returns Unchanged.
    assert!(matches!(
        bridge.sync_to_studio(&arena, &mut studio).unwrap(),
        BridgeSyncOutcome::Unchanged { epoch: 1 }
    ));
    assert_eq!(bridge.stats().unchanged_polls, 1);

    // Content-hash deduplicated publish with no slide change skips flip -> bridge sees Unchanged.
    let dedup = source
        .publish_to_arena_if_changed(&mut arena, 128, 72, 200)
        .expect("dedup publish");
    assert!(matches!(dedup, PublishOutcome::Unchanged(_)));
    assert!(matches!(
        bridge.sync_to_studio(&arena, &mut studio).unwrap(),
        BridgeSyncOutcome::Unchanged { epoch: 1 }
    ));

    // Advance slide -> publish epoch 2 into Slot 1 -> bridge advances to epoch 2.
    source.goto_slide(1);
    let d2 = source
        .publish_to_arena(&mut arena, 128, 72, 300)
        .expect("epoch 2");
    assert_eq!(d2.epoch, 2);
    assert!(bridge.sync_to_studio(&arena, &mut studio).unwrap().was_ingested());
    assert_eq!(bridge.last_epoch(), 2);

    // Injecting an older lease (epoch 1 < last_epoch 2) MUST be rejected as EpochRegressed!
    let err = bridge
        .ingest_lease_into_studio(stale_lease_epoch1, &mut studio)
        .unwrap_err();
    assert_eq!(
        err,
        BridgeError::EpochRegressed {
            last_epoch: 2,
            received_epoch: 1
        }
    );
    assert_eq!(bridge.stats().epoch_regressions_rejected, 1);
    assert_eq!(bridge.last_epoch(), 2);

    // Polling a stale/lower-epoch arena also fails with EpochRegressed.
    let mut stale_arena = PresentationArena::with_encoding(
        128,
        72,
        DEFAULT_PRESENTATION_PKU_KEY,
        PixelEncoding::Rgba8888Straight,
    )
    .expect("stale arena");
    source
        .publish_to_arena(&mut stale_arena, 128, 72, 400)
        .expect("stale epoch 1");
    let err2 = bridge
        .sync_to_studio(&stale_arena, &mut studio)
        .unwrap_err();
    assert_eq!(
        err2,
        BridgeError::EpochRegressed {
            last_epoch: 2,
            received_epoch: 1
        }
    );
    assert_eq!(bridge.stats().epoch_regressions_rejected, 2);
}

#[test]
fn membrane_revocation_and_clean_rearm_recovery() {
    let mut source = LivePresentationSource::from_markdown(TEST_DECK_MD).expect("deck");
    source.set_animate_steps(false);

    let mut arena = PresentationArena::with_encoding(
        128,
        72,
        DEFAULT_PRESENTATION_PKU_KEY,
        PixelEncoding::Rgba8888Straight,
    )
    .expect("arena");
    let mut studio = CabaretStudio::new_seeded();
    let mut bridge = LivePresentationBridge::new();

    source
        .publish_to_arena(&mut arena, 128, 72, 100)
        .expect("publish");
    assert!(bridge.sync_to_studio(&arena, &mut studio).unwrap().was_ingested());
    let gen_before = bridge.last_generation().expect("generation");
    assert!(bridge.active_lease_valid());

    // O(1) membrane revocation invalidates active lease immediately.
    arena.revoke();
    assert!(!bridge.active_lease_valid());
    let pinned = bridge.active_lease().unwrap();
    assert!(pinned.is_revoked());
    assert!(pkru_is_revoked(
        pinned.pku_pkru_word(),
        DEFAULT_PRESENTATION_PKU_KEY
    ));

    // Attempting to composite a revoked pinned lease fails cleanly.
    assert_eq!(
        bridge.composite_active_into_studio(&mut studio).unwrap_err(),
        BridgeError::LeaseRevoked
    );

    // Producer cannot re-arm while Cabaret still holds the stale lease.
    assert_eq!(
        arena.rearm(),
        Err(ArenaError::ActiveLeasesRemaining { total_leases: 1 })
    );

    // Next bridge sync observes revocation and automatically drops the stale lease!
    assert_eq!(
        bridge.sync_to_studio(&arena, &mut studio).unwrap_err(),
        BridgeError::ArenaRevoked
    );
    assert!(bridge.active_lease().is_none());
    assert_eq!(arena.control_block().slot_leases(0), 0);
    assert_eq!(arena.control_block().slot_leases(1), 0);

    // Producer re-arms cleanly and publishes a fresh session at epoch 1 under the new generation.
    arena.rearm().expect("rearm after lease released");
    let gen_after = arena.control_block().revocation_generation();
    assert!(gen_after > gen_before);
    source
        .publish_to_arena(&mut arena, 128, 72, 500)
        .expect("publish after rearm");

    // Bridge refuses silent epoch-reset until caller explicitly acknowledges the new generation.
    assert_eq!(
        bridge.sync_to_studio(&arena, &mut studio).unwrap_err(),
        BridgeError::GenerationChanged {
            expected: gen_before,
            found: gen_after
        }
    );

    bridge.resync_session();
    let resynced = bridge
        .sync_to_studio(&arena, &mut studio)
        .expect("sync after resync_session");
    assert!(resynced.was_ingested());
    assert_eq!(bridge.last_epoch(), 1);
    assert_eq!(bridge.last_generation(), Some(gen_after));
    assert!(bridge.active_lease_valid());
}

#[test]
fn sasos_control_endpoint_scene_switch_triggers_and_cross_pd_drain() {
    let mut source = LivePresentationSource::from_markdown(TEST_DECK_MD).expect("deck");
    source.set_animate_steps(false);

    let mut arena = PresentationArena::with_encoding(
        160,
        90,
        DEFAULT_PRESENTATION_PKU_KEY,
        PixelEncoding::Rgba8888Straight,
    )
    .expect("arena");
    let mut studio = CabaretStudio::new_seeded();
    // Start on BRB so Slide 0 trigger produces an observable switch.
    studio.set_program_studio(studio.studios.brb_starting_soon);

    let mut bridge = LivePresentationBridge::new();
    bridge.add_trigger(SlideSceneTrigger::on_slide(1, 0, "Main Camera & Slides"));
    bridge.add_trigger(SlideSceneTrigger::on_slide_take(2, 1, "Coding & Terminal"));
    bridge.add_trigger(SlideSceneTrigger::on_overlay_mode(
        3,
        PresentationOverlayMode::LowerThird,
        "Screen + Picture-in-Picture",
    ));
    bridge.add_trigger(SlideSceneTrigger::on_slide(4, 2, "BRB / Starting Soon"));

    // 1. Slide 0 -> triggers SetCurrentProgramScene("Main Camera & Slides") via SasosControlEndpoint.
    source
        .publish_to_arena(&mut arena, 160, 90, 1_000)
        .expect("slide 0");
    let out0 = bridge
        .sync_to_studio(&arena, &mut studio)
        .expect("sync slide 0");
    match out0 {
        BridgeSyncOutcome::Ingested {
            triggered_switches,
            dispatched_control_cmds,
            ..
        } => {
            assert_eq!(triggered_switches.len(), 1);
            assert_eq!(triggered_switches[0].rule_id, 1);
            assert_eq!(dispatched_control_cmds, 1);
            assert_eq!(triggered_switches[0].responses.len(), 1);
            assert!(triggered_switches[0].responses[0].status.result);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(
        studio.studio_mode.program_studio,
        studio.studios.main_camera_slides
    );

    // 2. Intra-slide build step 1 on Slide 0: edge-triggered rule #1 MUST NOT re-fire.
    assert!(source.next_step());
    source
        .publish_to_arena(&mut arena, 160, 90, 2_000)
        .expect("slide 0 step 1");
    let out0_step1 = bridge
        .sync_to_studio(&arena, &mut studio)
        .expect("sync slide 0 step 1");
    match out0_step1 {
        BridgeSyncOutcome::Ingested {
            descriptor,
            triggered_switches,
            dispatched_control_cmds,
            ..
        } => {
            assert_eq!(descriptor.slide_index, 0);
            assert_eq!(descriptor.step_index, 1);
            assert!(triggered_switches.is_empty());
            assert_eq!(dispatched_control_cmds, 0);
        }
        other => panic!("unexpected {other:?}"),
    }

    // 3. Slide 1 -> stages Preview="Coding & Terminal" + triggers TAKE over SasosControlEndpoint.
    source.goto_slide(1);
    source
        .publish_to_arena(&mut arena, 160, 90, 3_000)
        .expect("slide 1");
    let out1 = bridge
        .sync_to_studio(&arena, &mut studio)
        .expect("sync slide 1");
    match out1 {
        BridgeSyncOutcome::Ingested {
            triggered_switches,
            dispatched_control_cmds,
            ..
        } => {
            assert_eq!(triggered_switches.len(), 1);
            assert_eq!(triggered_switches[0].rule_id, 2);
            assert_eq!(triggered_switches[0].correlation_ids.len(), 2);
            assert_eq!(dispatched_control_cmds, 2);
            assert_eq!(triggered_switches[0].responses.len(), 2);
            assert!(triggered_switches[0].responses.iter().all(|r| r.status.result));
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(
        studio.studio_mode.program_studio,
        studio.studios.coding_terminal
    );

    // 4. Switch Burlesque overlay mode to LowerThird -> triggers "Screen + Picture-in-Picture".
    source.set_overlay_mode(PresentationOverlayMode::LowerThird);
    source
        .publish_to_arena(&mut arena, 160, 90, 4_000)
        .expect("slide 1 lower-third");
    let out_lt = bridge
        .sync_to_studio(&arena, &mut studio)
        .expect("sync lower-third");
    assert!(out_lt.was_ingested());
    assert_eq!(
        studio.studio_mode.program_studio,
        studio.studios.screen_pip
    );

    // 5. Decoupled cross-PD test: sync_to_bank_and_endpoint queues requests on a separate
    //    SasosControlEndpoint (Burlesque PD 5 -> Cabaret PD 2, PKU key 6) and drains via
    //    drain_sasos_control_endpoint.
    let mut external_bank = RoFrameBank::for_presentation(160, 90).expect("external bank");
    let mut cross_pd_endpoint = SasosControlEndpoint::new(5, 2, 6, 64).expect("cross-pd ep");
    let mut cross_bridge = LivePresentationBridge::new();
    cross_bridge.add_trigger(SlideSceneTrigger::on_any_slide_change(
        99,
        SceneSwitchTarget::Program(String::from("BRB / Starting Soon")),
    ));

    source.goto_slide(2);
    source.set_overlay_mode(PresentationOverlayMode::FullSlide);
    source
        .publish_to_arena(&mut arena, 160, 90, 5_000)
        .expect("slide 2");

    let cross_out = cross_bridge
        .sync_to_bank_and_endpoint(&arena, &mut external_bank, &mut cross_pd_endpoint)
        .expect("cross-pd sync");
    assert!(cross_out.was_ingested());
    assert_eq!(cross_pd_endpoint.pending_requests(), 1);
    assert_eq!(external_bank.current_sequence(), 1);

    // Cabaret drains the cross-PD SasosControlEndpoint and switches Program to BRB.
    assert_eq!(
        drain_sasos_control_endpoint(&mut studio, &mut cross_pd_endpoint),
        1
    );
    assert_eq!(
        studio.studio_mode.program_studio,
        studio.studios.brb_starting_soon
    );
    let (_, reply) = cross_pd_endpoint
        .poll_response()
        .expect("poll reply")
        .expect("some reply");
    match reply {
        SasosControlReply::Obs(resp) => {
            assert!(resp.status.result);
            assert_eq!(resp.request_type, "SetCurrentProgramScene");
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn direct_lease_compositor_without_frame_bank_mirror_and_cli_status() {
    let mut source = LivePresentationSource::from_markdown(TEST_DECK_MD).expect("deck");
    source.set_animate_steps(false);

    let mut arena = PresentationArena::with_encoding(
        UI_PREVIEW_W,
        UI_PREVIEW_H,
        DEFAULT_PRESENTATION_PKU_KEY,
        PixelEncoding::Rgba8888Straight,
    )
    .expect("arena");
    let mut studio = CabaretStudio::new_seeded();
    studio.set_program_studio(studio.studios.main_camera_slides);

    // Pre-populate RoFrameBank via embedded deck so we prove pure-lease mode does NOT get
    // overwritten by stale RoFrameBank data!
    let _ = render_program_frame(&mut studio, UI_PREVIEW_W, UI_PREVIEW_H);
    let seq_before = studio.presentation_frame_bank.current_sequence();

    let mut bridge = LivePresentationBridge::with_config(BridgeConfig {
        mirror_to_frame_bank: false,
        ..BridgeConfig::default()
    });

    // Publish a distinctive solid-green slide directly into PresentationArena.
    arena
        .publish_argb_with(
            SlidePublishMeta {
                slide_index: 1,
                total_slides: 3,
                ..SlidePublishMeta::default()
            },
            UI_PREVIEW_W,
            UI_PREVIEW_H,
            9_000,
            |buf, _w, _h| {
                buf.fill(0xFF00_FF00);
                true
            },
        )
        .expect("publish solid green");

    let out = bridge
        .sync_to_studio(&arena, &mut studio)
        .expect("sync direct");
    match out {
        BridgeSyncOutcome::Ingested {
            frame_bank_handle, ..
        } => assert!(frame_bank_handle.is_none()),
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(studio.presentation_frame_bank.current_sequence(), seq_before);
    assert!(studio.presentation_bridge_active);
    assert!(!studio.presentation_bridge_mirrors_bank);
    assert_eq!(studio.presentation_bridge_epoch, 1);

    // Render Program and confirm the pure-lease green slide is preserved (not clobbered by RoFrameBank).
    let fb_green = render_program_frame(&mut studio, UI_PREVIEW_W, UI_PREVIEW_H);
    let fb_direct = render_program_frame_with_presentation_lease(
        &mut studio,
        bridge.active_lease().unwrap(),
        UI_PREVIEW_W,
        UI_PREVIEW_H,
    )
    .expect("direct lease render");
    assert_eq!(fb_green.pixels, fb_direct.pixels);

    // Verify CLI `status --json` reports presentationBridgeActive & presentationBridgeEpoch.
    let status_out = run_cli_args(&mut studio, &["status", "--json"]);
    assert_eq!(status_out.exit_code, 0);
    let json = JsonVal::parse(&status_out.stdout).expect("valid status json");
    assert_eq!(json.get_bool("presentationBridgeActive"), Some(true));
    assert_eq!(json.get_u64("presentationBridgeEpoch"), Some(1));

    // Detaching bridge returns studio cleanly to embedded deck mode.
    studio.detach_presentation_bridge();
    assert!(!studio.presentation_bridge_active);
    assert_eq!(studio.presentation_bridge_epoch, 0);
}
