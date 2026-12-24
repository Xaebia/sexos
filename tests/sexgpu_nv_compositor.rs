// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests for `servers/sexgpu-nv/src/compositor.rs` (MW12-A).
//!
//! Run directly with:
//! `rustc --edition 2021 --test tests/sexgpu_nv_compositor.rs -o /tmp/mw12-a-test && /tmp/mw12-a-test`

#[path = "../crates/sex-gpu-nv/src/doorbell.rs"]
pub mod doorbell_impl;

pub mod sex_gpu_nv {
    pub use crate::doorbell_impl as doorbell;
}

pub mod sex_pdx {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PdxMessage {
        pub type_id: u64,
        pub arg0: u64,
        pub arg1: u64,
        pub arg2: u64,
        pub caller_pd: u32,
        pub caller_task: u32,
    }

    pub mod display_ready {
        pub const DISPLAY_PD_ID: u32 = 1;
    }

    pub mod display_frames {
        pub const GPU_SLOT: u64 = 92;
        pub const SCENE_SLOT: u64 = 93;
        pub const SCENE_REGION_ID: u32 = 0x4214;
        pub const SCENE_BYTES: u64 = 8192;
        pub const MAX_WIDTH: u64 = 8192;
        pub const MAX_HEIGHT: u64 = 4320;
        pub const PAGE: u64 = 4096;
    }

    pub mod dma_lend {
        pub const OP_LEND_SELF: u64 = 6;
        pub const OP_OFFER_SHOWN: u64 = 8;
        pub const DEVICE_READ: u64 = 1;
        pub const DEVICE_WRITE: u64 = 2;
        pub const DEVICE_LARGE: u64 = 4;
        pub const SELF_STEP: u64 = 16 * 1024 * 1024;
    }
}

#[path = "../servers/sexgpu-nv/src/compositor.rs"]
mod compositor;

use compositor::{
    handle_offer, on_client_exit, status, validate_spirv_bytes, CompositorState, DispatchError,
    OfferAction, OfferError, OfferSource, OfferTable, SpirvValidationError, TileDispatchDesc,
    ACK_MODE_MARK_SEEN, ACK_MODE_SLEEP_IF_IDLE, ACK_MODE_WAKE_ACK, COMPOSITOR_OFFER_OP,
    COMPOSITOR_STATUS_OP, MAX_ACTIVE_OFFERS, MAX_OFFER_BYTES, OFFER_REPLY_TAG, REJECTED,
    SPIRV_MAGIC, SPIRV_VERSION_1_5, STATUS_DOORBELL, STATUS_LAST_DISPATCH, STATUS_REPLY_TAG,
    STATUS_SUMMARY, SUB_OP_ACK_FRAME, SUB_OP_ADVANCE_EPOCH, SUB_OP_LEND_SELF, SUB_OP_OFFER_SHOWN,
    SUB_OP_SUBMIT_FRAME, TILE_SIZE,
};
use sex_gpu_nv::doorbell::{NeedKick, SleepState};
use sex_pdx::{display_frames, display_ready, dma_lend, PdxMessage};

fn pack_arg0(sub_op: u64, flags: u64, generation: u32, hi_u32: u32) -> u64 {
    (sub_op & 0xF)
        | ((flags & 0xFF) << 4)
        | ((u64::from(generation) & 0xF_FFFF) << 12)
        | (u64::from(hi_u32) << 32)
}

fn pack_scene_arg2(gpu_slot: u64, scene_slot: u64, scene_region_id: u32) -> u64 {
    (gpu_slot & 0xFFFF) | ((scene_slot & 0xFFFF) << 16) | (u64::from(scene_region_id) << 32)
}

#[test]
fn offer_registration_replacement_duplicate_stale_and_overflow() {
    let mut table = OfferTable::new(1);

    // Register initial offer for client PD 10.
    let res = table.register(
        display_ready::DISPLAY_PD_ID,
        10,
        OfferSource::OfferShown,
        0x1000_0000,
        4096 * 4,
        dma_lend::DEVICE_READ,
        1,
        display_frames::GPU_SLOT,
        display_frames::SCENE_SLOT,
        display_frames::SCENE_REGION_ID,
    );
    assert_eq!(
        res,
        Ok(OfferAction::Registered {
            slot_index: 0,
            replaced: false
        })
    );
    assert_eq!(table.active_count(), 1);
    assert_eq!(table.get(10).unwrap().generation, 1);

    // Duplicate generation is rejected.
    let dup = table.register(
        display_ready::DISPLAY_PD_ID,
        10,
        OfferSource::OfferShown,
        0x1000_0000,
        4096 * 4,
        dma_lend::DEVICE_READ,
        1,
        display_frames::GPU_SLOT,
        display_frames::SCENE_SLOT,
        display_frames::SCENE_REGION_ID,
    );
    assert_eq!(dup, Err(OfferError::DuplicateOffer));

    // Newer generation replaces in place without growing active_count.
    let rep = table.register(
        display_ready::DISPLAY_PD_ID,
        10,
        OfferSource::OfferShown,
        0x2000_0000,
        4096 * 8,
        dma_lend::DEVICE_READ | dma_lend::DEVICE_LARGE,
        5,
        display_frames::GPU_SLOT,
        display_frames::SCENE_SLOT,
        display_frames::SCENE_REGION_ID,
    );
    assert_eq!(
        rep,
        Ok(OfferAction::Registered {
            slot_index: 0,
            replaced: true
        })
    );
    assert_eq!(table.active_count(), 1);
    assert_eq!(table.get(10).unwrap().generation, 5);

    // Stale generation (< 5) is rejected.
    let stale = table.register(
        display_ready::DISPLAY_PD_ID,
        10,
        OfferSource::OfferShown,
        0x3000_0000,
        4096,
        dma_lend::DEVICE_READ,
        4,
        display_frames::GPU_SLOT,
        display_frames::SCENE_SLOT,
        display_frames::SCENE_REGION_ID,
    );
    assert_eq!(stale, Err(OfferError::StaleGeneration));

    // Fill remaining 31 slots to reach MAX_ACTIVE_OFFERS (32).
    for pd in 11..(10 + MAX_ACTIVE_OFFERS as u32) {
        let r = table.register(
            display_ready::DISPLAY_PD_ID,
            pd,
            OfferSource::OfferShown,
            0x1000_0000 + u64::from(pd) * 4096,
            4096,
            dma_lend::DEVICE_READ,
            1,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
        );
        assert!(r.is_ok(), "slot for pd {} should succeed", pd);
    }
    assert_eq!(table.active_count(), MAX_ACTIVE_OFFERS);

    // 33rd distinct client must fail with TableFull (no overwrite, no panic).
    let overflow = table.register(
        display_ready::DISPLAY_PD_ID,
        999,
        OfferSource::OfferShown,
        0x4000_0000,
        4096,
        dma_lend::DEVICE_READ,
        1,
        display_frames::GPU_SLOT,
        display_frames::SCENE_SLOT,
        display_frames::SCENE_REGION_ID,
    );
    assert_eq!(overflow, Err(OfferError::TableFull));

    // Withdraw client 10 (bytes == 0), then 999 succeeds in freed slot 0.
    let wd = table.register(
        display_ready::DISPLAY_PD_ID,
        10,
        OfferSource::OfferShown,
        0,
        0,
        0,
        0,
        display_frames::GPU_SLOT,
        display_frames::SCENE_SLOT,
        display_frames::SCENE_REGION_ID,
    );
    assert_eq!(wd, Ok(OfferAction::Withdrawn { existed: true }));
    assert_eq!(table.active_count(), MAX_ACTIVE_OFFERS - 1);
    assert!(table.get(10).is_none());

    let reused = table.register(
        display_ready::DISPLAY_PD_ID,
        999,
        OfferSource::OfferShown,
        0x4000_0000,
        4096,
        dma_lend::DEVICE_READ,
        1,
        display_frames::GPU_SLOT,
        display_frames::SCENE_SLOT,
        display_frames::SCENE_REGION_ID,
    );
    assert_eq!(
        reused,
        Ok(OfferAction::Registered {
            slot_index: 0,
            replaced: false
        })
    );

    // Epoch bump evicts all stale offers cleanly.
    assert_eq!(table.advance_epoch(1), Err(OfferError::StaleGeneration));
    assert_eq!(table.advance_epoch(2), Ok(MAX_ACTIVE_OFFERS));
    assert_eq!(table.active_count(), 0);
    assert_eq!(table.epoch(), 2);
}

#[test]
fn device_large_and_slot_bounds_enforced() {
    let mut table = OfferTable::new(1);

    // OP_OFFER_SHOWN must never permit DEVICE_WRITE.
    assert_eq!(
        table.register(
            display_ready::DISPLAY_PD_ID,
            20,
            OfferSource::OfferShown,
            0x1000_0000,
            4096,
            dma_lend::DEVICE_READ | dma_lend::DEVICE_WRITE,
            1,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
        ),
        Err(OfferError::InvalidAccess)
    );

    // OP_LEND_SELF must carry DEVICE_LARGE (4) and stay <= SELF_STEP (16 MiB).
    assert_eq!(
        table.register(
            display_ready::DISPLAY_PD_ID,
            20,
            OfferSource::LendSelf,
            0x1000_0000,
            4096,
            dma_lend::DEVICE_READ, // missing DEVICE_LARGE
            1,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
        ),
        Err(OfferError::InvalidAccess)
    );
    assert_eq!(
        table.register(
            display_ready::DISPLAY_PD_ID,
            20,
            OfferSource::LendSelf,
            0x1000_0000,
            dma_lend::SELF_STEP + 4096, // exceeds SELF_STEP
            dma_lend::DEVICE_READ | dma_lend::DEVICE_LARGE,
            1,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
        ),
        Err(OfferError::InvalidLength)
    );
    // Valid OP_LEND_SELF at exact SELF_STEP succeeds.
    assert!(table
        .register(
            display_ready::DISPLAY_PD_ID,
            20,
            OfferSource::LendSelf,
            0x1000_0000,
            dma_lend::SELF_STEP,
            dma_lend::DEVICE_READ | dma_lend::DEVICE_WRITE | dma_lend::DEVICE_LARGE,
            1,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
        )
        .is_ok());

    // Unknown access bit (bit 3 = 8) rejected.
    assert_eq!(
        table.register(
            display_ready::DISPLAY_PD_ID,
            21,
            OfferSource::OfferShown,
            0x1000_0000,
            4096,
            dma_lend::DEVICE_READ | 8,
            1,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
        ),
        Err(OfferError::InvalidAccess)
    );

    // Exceeding MAX_OFFER_BYTES on OP_OFFER_SHOWN rejected.
    assert_eq!(
        table.register(
            display_ready::DISPLAY_PD_ID,
            21,
            OfferSource::OfferShown,
            0x1000_0000,
            MAX_OFFER_BYTES + 4096,
            dma_lend::DEVICE_READ,
            1,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
        ),
        Err(OfferError::InvalidLength)
    );

    // Unaligned address, zero address, and u64::MAX address overflow rejected.
    assert_eq!(
        table.register(
            display_ready::DISPLAY_PD_ID,
            21,
            OfferSource::OfferShown,
            0x1000_0001,
            4096,
            dma_lend::DEVICE_READ,
            1,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
        ),
        Err(OfferError::UnalignedAddress)
    );
    assert_eq!(
        table.register(
            display_ready::DISPLAY_PD_ID,
            21,
            OfferSource::OfferShown,
            u64::MAX - 4095,
            8192,
            dma_lend::DEVICE_READ,
            1,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
        ),
        Err(OfferError::AddressOverflow)
    );
}

#[test]
fn scene_slot_and_tile_dispatch_validation() {
    // 1920x1080 -> 120 x 68 = 8160 tiles (16x16 each).
    let desc = TileDispatchDesc::new(
        1920,
        1080,
        0,
        4096,
        display_frames::GPU_SLOT,
        display_frames::SCENE_SLOT,
        display_frames::SCENE_REGION_ID,
        1,
        1,
    )
    .expect("1080p dispatch descriptor should be valid");
    assert_eq!(desc.tiles_x, 120);
    assert_eq!(desc.tiles_y, 68);
    assert_eq!(desc.tile_count, 8160);
    assert_eq!(desc.workgroup_size, [TILE_SIZE, TILE_SIZE, 1]);
    assert_eq!(desc.scene_region_id, 0x4214);

    // Wrong GPU_SLOT, SCENE_SLOT, or SCENE_REGION_ID rejected.
    assert_eq!(
        TileDispatchDesc::new(1920, 1080, 0, 4096, 91, 93, 0x4214, 1, 1),
        Err(DispatchError::InvalidSceneRegion)
    );
    assert_eq!(
        TileDispatchDesc::new(1920, 1080, 0, 4096, 92, 94, 0x4214, 1, 1),
        Err(DispatchError::InvalidSceneRegion)
    );
    assert_eq!(
        TileDispatchDesc::new(1920, 1080, 0, 4096, 92, 93, 0x4213, 1, 1),
        Err(DispatchError::InvalidSceneRegion)
    );

    // Frame index >= 2, zero/oversized scene_bytes, zero/oversized geometry rejected.
    assert_eq!(
        TileDispatchDesc::new(1920, 1080, 2, 4096, 92, 93, 0x4214, 1, 1),
        Err(DispatchError::InvalidFrameIndex)
    );
    assert_eq!(
        TileDispatchDesc::new(1920, 1080, 0, 0, 92, 93, 0x4214, 1, 1),
        Err(DispatchError::InvalidSceneBytes)
    );
    assert_eq!(
        TileDispatchDesc::new(1920, 1080, 0, 8193, 92, 93, 0x4214, 1, 1),
        Err(DispatchError::InvalidSceneBytes)
    );
    assert_eq!(
        TileDispatchDesc::new(0, 1080, 0, 4096, 92, 93, 0x4214, 1, 1),
        Err(DispatchError::InvalidGeometry)
    );
    assert_eq!(
        TileDispatchDesc::new(8193, 1080, 0, 4096, 92, 93, 0x4214, 1, 1),
        Err(DispatchError::InvalidGeometry)
    );
}

fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[test]
fn spirv_magic_and_word_validation() {
    // Valid SPIR-V 1.5 binary with two instructions.
    let valid_words: [u32; 10] = [
        SPIRV_MAGIC,
        SPIRV_VERSION_1_5,
        0x5345_5800,
        4,
        0,
        (2 << 16) | 17, // OpCapability
        1,
        (3 << 16) | 14, // OpMemoryModel
        0,
        1,
    ];
    let valid_bytes = words_to_le_bytes(&valid_words);
    let hdr = validate_spirv_bytes(&valid_bytes).expect("valid SPIR-V 1.5 must pass");
    assert_eq!(hdr.version, SPIRV_VERSION_1_5);
    assert_eq!(hdr.bound, 4);
    assert_eq!(hdr.word_count, 10);
    assert_eq!(hdr.instruction_count, 2);

    // Too short / unaligned.
    assert_eq!(validate_spirv_bytes(&[0u8; 16]), Err(SpirvValidationError::TooShort));
    assert_eq!(
        validate_spirv_bytes(&[0u8; 21]),
        Err(SpirvValidationError::UnalignedByteLength)
    );

    // Bad magic.
    let mut bad_magic = valid_words;
    bad_magic[0] = 0xDEAD_BEEF;
    assert_eq!(
        validate_spirv_bytes(&words_to_le_bytes(&bad_magic)),
        Err(SpirvValidationError::BadMagic(0xDEAD_BEEF))
    );

    // Zero bound & non-zero reserved schema.
    let mut zero_bound = valid_words;
    zero_bound[3] = 0;
    assert_eq!(
        validate_spirv_bytes(&words_to_le_bytes(&zero_bound)),
        Err(SpirvValidationError::ZeroBound)
    );
    let mut bad_reserved = valid_words;
    bad_reserved[4] = 1;
    assert_eq!(
        validate_spirv_bytes(&words_to_le_bytes(&bad_reserved)),
        Err(SpirvValidationError::NonZeroReserved(1))
    );

    // Truncated / zero-length instruction must be rejected without panic.
    let mut zero_inst = valid_words;
    zero_inst[5] = 0x0000_0011; // word_count = 0
    assert_eq!(
        validate_spirv_bytes(&words_to_le_bytes(&zero_inst)),
        Err(SpirvValidationError::MalformedInstruction { word_index: 5 })
    );
    let mut overrun_inst = valid_words;
    overrun_inst[7] = (99 << 16) | 14; // extends past end of stream
    assert_eq!(
        validate_spirv_bytes(&words_to_le_bytes(&overrun_inst)),
        Err(SpirvValidationError::MalformedInstruction { word_index: 7 })
    );

    // Install validated SPIR-V into CompositorState.
    let mut state = CompositorState::new(1);
    assert!(state.install_spirv_bytes(&valid_bytes).is_ok());
    assert_eq!(state.spirv_header(), Some(hdr));
}

#[test]
fn dekker_doorbell_ring_handoff() {
    let mut state = CompositorState::new(1);

    // Consumer starts asleep (`awake = 0`): first submit MUST request a kick.
    let (d1, k1) = state
        .submit_frame(
            3840,
            2160,
            0,
            4096,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
            1,
        )
        .expect("4K frame 1 submit");
    assert_eq!(d1.tiles_x, 240);
    assert_eq!(d1.tiles_y, 135);
    assert_eq!(d1.doorbell_seq, 1);
    assert_eq!(k1, NeedKick::Yes);
    assert_eq!(state.doorbell().pending(), 1);

    // Consumer wakes up (`wake_ack`) and marks seq 1 seen.
    assert_eq!(state.doorbell().wake_ack(), 1);
    state.doorbell().mark_seen(1);
    assert_eq!(state.doorbell().pending(), 0);

    // While consumer is awake, next submit skips kick (`NeedKick::No`).
    let (d2, k2) = state
        .submit_frame(
            3840,
            2160,
            1,
            4096,
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
            2,
        )
        .expect("4K frame 2 submit");
    assert_eq!(d2.doorbell_seq, 2);
    assert_eq!(k2, NeedKick::No);

    // Consumer tries to sleep while seq 2 is unconsumed -> Dekker catches it (`StayAwake`).
    assert_eq!(
        state.doorbell().sleep_if_idle(),
        SleepState::StayAwake { put: 2 }
    );
    assert!(state.doorbell().is_awake());

    // After marking seq 2 seen, consumer sleeps cleanly.
    state.doorbell().mark_seen(2);
    assert_eq!(state.doorbell().sleep_if_idle(), SleepState::Sleep);
    assert!(!state.doorbell().is_awake());

    let stats = state.doorbell().stats();
    assert_eq!(stats.kicks_sent, 1);
    assert_eq!(stats.kicks_skipped, 1);
    assert_eq!(stats.spurious_rechecks, 1);
}

#[test]
fn ipc_dispatch_and_malformed_rejection() {
    let mut state = CompositorState::new(1);

    // Unauthorized caller PD (not DISPLAY_PD_ID=1) rejected cleanly.
    let unauth = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(SUB_OP_OFFER_SHOWN, dma_lend::DEVICE_READ, 1, 42),
        arg1: 0x1000_0000,
        arg2: 4096,
        caller_pd: 99,
        caller_task: 1,
    };
    assert_eq!(state.handle_offer_message(unauth), REJECTED);
    assert_eq!(state.rejected_ipcs(), 1);

    // Valid OP_OFFER_SHOWN from Display PD succeeds.
    let ok_offer = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(SUB_OP_OFFER_SHOWN, dma_lend::DEVICE_READ, 1, 42),
        arg1: 0x1000_0000,
        arg2: 4096 * 2,
        caller_pd: display_ready::DISPLAY_PD_ID,
        caller_task: 1,
    };
    let reply = state.handle_offer_message(ok_offer);
    assert_eq!(reply & 0xFFFF_0000_0000_0000, OFFER_REPLY_TAG);
    assert_eq!(state.offers().active_count(), 1);

    // Valid SUB_OP_SUBMIT_FRAME from Display PD rings doorbell and returns kick=1, seq=1.
    let submit = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(SUB_OP_SUBMIT_FRAME, 0, 1, 4096),
        arg1: 1920 | (1080u64 << 32),
        arg2: pack_scene_arg2(
            display_frames::GPU_SLOT,
            display_frames::SCENE_SLOT,
            display_frames::SCENE_REGION_ID,
        ),
        caller_pd: display_ready::DISPLAY_PD_ID,
        caller_task: 1,
    };
    let sreply = state.handle_offer_message(submit);
    assert_eq!(sreply & 0xFFFF_0000_0000_0000, OFFER_REPLY_TAG);
    assert_eq!((sreply >> 32) & 1, 1); // kick = Yes
    assert_eq!(sreply & 0xFFFF_FFFF, 1); // doorbell_seq = 1
    assert_eq!(state.submitted_frames(), 1);
    assert!(state.last_dispatch().is_some());

    // Ack wake + mark seen + sleep via SUB_OP_ACK_FRAME.
    let wake = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(SUB_OP_ACK_FRAME, 0, 0, 0),
        arg1: ACK_MODE_WAKE_ACK,
        arg2: 0,
        caller_pd: display_ready::DISPLAY_PD_ID,
        caller_task: 1,
    };
    assert_eq!(state.handle_offer_message(wake) & 0xFFFF_FFFF, 1);

    let seen = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(SUB_OP_ACK_FRAME, 0, 0, 1),
        arg1: ACK_MODE_MARK_SEEN,
        arg2: 0,
        caller_pd: display_ready::DISPLAY_PD_ID,
        caller_task: 1,
    };
    assert_eq!(state.handle_offer_message(seen) & 0xFFFF_FFFF, 0);

    let sleep = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(SUB_OP_ACK_FRAME, 0, 0, 0),
        arg1: ACK_MODE_SLEEP_IF_IDLE,
        arg2: 0,
        caller_pd: display_ready::DISPLAY_PD_ID,
        caller_task: 1,
    };
    assert_eq!((state.handle_offer_message(sleep) >> 32) & 1, 0);

    // Status queries return tagged replies; malformed status queries return REJECTED.
    for sel in [STATUS_SUMMARY, STATUS_DOORBELL, STATUS_LAST_DISPATCH] {
        let q = PdxMessage {
            type_id: COMPOSITOR_STATUS_OP,
            arg0: sel,
            arg1: 0,
            arg2: 0,
            caller_pd: 7,
            caller_task: 1,
        };
        assert_eq!(
            state.handle_status_message(q) & 0xFFFF_0000_0000_0000,
            STATUS_REPLY_TAG
        );
    }
    let bad_status = PdxMessage {
        type_id: COMPOSITOR_STATUS_OP,
        arg0: 99,
        arg1: 0,
        arg2: 0,
        caller_pd: 7,
        caller_task: 1,
    };
    assert_eq!(state.handle_status_message(bad_status), REJECTED);

    // Unknown sub_op, wrong type_id, and non-zero reserved args on epoch bump all return REJECTED.
    let bad_sub = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(15, 0, 0, 0),
        arg1: 0,
        arg2: 0,
        caller_pd: display_ready::DISPLAY_PD_ID,
        caller_task: 1,
    };
    assert_eq!(state.handle_offer_message(bad_sub), REJECTED);

    let bad_epoch = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(SUB_OP_ADVANCE_EPOCH, 0, 0, 0),
        arg1: 2,
        arg2: 1, // reserved arg2 must be 0
        caller_pd: display_ready::DISPLAY_PD_ID,
        caller_task: 1,
    };
    assert_eq!(state.handle_offer_message(bad_epoch), REJECTED);

    // Valid SUB_OP_LEND_SELF + epoch bump evicts all offers.
    let lend = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(
            SUB_OP_LEND_SELF,
            dma_lend::DEVICE_READ | dma_lend::DEVICE_LARGE,
            1,
            43,
        ),
        arg1: 0x2000_0000,
        arg2: 4096,
        caller_pd: display_ready::DISPLAY_PD_ID,
        caller_task: 1,
    };
    assert_eq!(
        state.handle_offer_message(lend) & 0xFFFF_0000_0000_0000,
        OFFER_REPLY_TAG
    );
    assert_eq!(state.offers().active_count(), 2);

    let bump = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(SUB_OP_ADVANCE_EPOCH, 0, 0, 0),
        arg1: 2,
        arg2: 0,
        caller_pd: display_ready::DISPLAY_PD_ID,
        caller_task: 1,
    };
    assert_eq!(state.handle_offer_message(bump) & 0xFFFF_FFFF, 2);
    assert_eq!(state.offers().active_count(), 0);
}

#[test]
fn global_service_entrypoints_and_client_exit_eviction() {
    let offer = PdxMessage {
        type_id: COMPOSITOR_OFFER_OP,
        arg0: pack_arg0(SUB_OP_OFFER_SHOWN, dma_lend::DEVICE_READ, 1, 77),
        arg1: 0x3000_0000,
        arg2: 4096,
        caller_pd: display_ready::DISPLAY_PD_ID,
        caller_task: 1,
    };
    assert_eq!(
        handle_offer(offer) & 0xFFFF_0000_0000_0000,
        OFFER_REPLY_TAG
    );

    let q = PdxMessage {
        type_id: COMPOSITOR_STATUS_OP,
        arg0: STATUS_SUMMARY,
        arg1: 0,
        arg2: 0,
        caller_pd: 7,
        caller_task: 1,
    };
    let s1 = status(q);
    assert_eq!(s1 & 0xFFFF_0000_0000_0000, STATUS_REPLY_TAG);
    assert_eq!((s1 >> 47) & 1, 1); // probe shader ready
    assert_eq!((s1 >> 32) & 0xFF, 1); // 1 active offer

    on_client_exit(77);
    let s2 = status(q);
    assert_eq!((s2 >> 32) & 0xFF, 0); // evicted on exit
}
