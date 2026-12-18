// SPDX-License-Identifier: GPL-3.0-only
//! Black-box acceptance, security-invariant, and structural verification suite
//! for `sex-x9-fast` (V1–V4 / V5 readiness).

#[path = "../src/http_baseline.rs"]
mod http_baseline;

use std::fs;
use std::path::{Path, PathBuf};

use ed25519_dalek::SigningKey;
use http_baseline::{
    encode_hex, format_http_200_response, format_http_304_response, format_http_get_request,
    parse_http_request_line, parse_http_response, HttpBaselineServer, HttpKeepAliveClient,
};
use sex_x9_fast::pku_handoff::{
    compute_pkru_for_domain, validate_frame_for_pku, HandoffErr, PkuArenaRegistry,
    ZeroCopyAssetHandle, PKU_AD_BIT, PKU_WD_BIT,
};
use sex_x9_fast::ring::{RingErr, ShmSlotDesc, Sxp9Ring, MAX_BATCH, RING_SLOTS};
use sex_x9_fast::session::X9FastSession;
use sxp_cap::{Blake3Hash, CapError, CapToken, NodeId, Rights, CAP_TOKEN_LEN};
use sxp_ns::MemNamespace;
use sxp_wire::payload::{AttachReq, CondReadReq, ReadReq, WalkReq};
use sxp_wire::{
    flags, FrameHeader, FrameView, FrameWriter, Opcode, Status, WireError, FRAME_HEADER_LEN,
};

#[repr(align(8))]
struct AlignedBuf<const N: usize>([u8; N]);

fn encode_walk(new_fid: u32, path: &str) -> Vec<u8> {
    let mut out = vec![0u8; 4 + path.len()];
    WalkReq { new_fid, path }.encode(&mut out).unwrap();
    out
}

fn encode_read(offset: u32, max_len: u32) -> [u8; ReadReq::ENCODED_LEN] {
    let mut out = [0u8; ReadReq::ENCODED_LEN];
    ReadReq { offset, max_len }.encode(&mut out).unwrap();
    out
}

fn encode_cond_read(offset: u32, max_len: u32, etag: [u8; 32]) -> [u8; CondReadReq::ENCODED_LEN] {
    let mut out = [0u8; CondReadReq::ENCODED_LEN];
    CondReadReq {
        offset,
        max_len,
        if_none_match: etag,
    }
    .encode(&mut out)
    .unwrap();
    out
}

fn setup_test_namespace() -> MemNamespace {
    let mut ns = MemNamespace::new();
    ns.insert("/gpu0/temp", b"63C".to_vec());
    ns.insert("/gpu0/metrics/power", b"310W".to_vec());
    ns.insert("/gpu00/trap", b"SIBLING_TRAP".to_vec());
    ns.insert("/ui/index", b"SXUI_DASH_V1".to_vec());
    ns.insert("/wallet/keys", b"TOP_SECRET_KEY".to_vec());
    ns
}

fn build_compound_walk_read_clunk(
    dst: &mut [u8],
    session_id: u64,
    seq: u64,
    pku_domain: u32,
    path: &str,
) -> usize {
    let mut w = FrameWriter::new(dst, session_id, seq, pku_domain, flags::PKU_HANDOFF).unwrap();
    w.push_op(Opcode::Walk, 0, Status::Ok, &encode_walk(1, path))
        .unwrap()
        .push_op(Opcode::Read, 1, Status::Ok, &encode_read(0, 256))
        .unwrap()
        .push_op(Opcode::Clunk, 1, Status::Ok, &[])
        .unwrap();
    w.finish().unwrap()
}

fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;

    while i < bytes.len() {
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }

        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(' ');
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

#[test]
fn v4_1_crate_enforces_forbid_unsafe_code_and_contains_no_unsafe_tokens() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let lib_rs = fs::read_to_string(src_dir.join("lib.rs")).expect("read src/lib.rs");
    assert!(
        lib_rs.contains("#![forbid(unsafe_code)]"),
        "src/lib.rs must enforce #![forbid(unsafe_code)]"
    );
    assert!(
        lib_rs.contains("#![no_std]"),
        "src/lib.rs must enforce #![no_std]"
    );

    for file in ["lib.rs", "ring.rs", "pku_handoff.rs", "session.rs"] {
        let raw = fs::read_to_string(src_dir.join(file)).expect("read crate source");
        let stripped = strip_comments_and_strings(&raw);
        let tokens: Vec<&str> = stripped
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|t| !t.is_empty())
            .collect();

        for (idx, tok) in tokens.iter().enumerate() {
            if *tok == "unsafe" {
                panic!("unexpected `unsafe` token in src/{file} at token #{idx}");
            }
            if *tok == "unsafe_code" {
                assert_eq!(
                    file, "lib.rs",
                    "unsafe_code token only allowed in lib.rs attribute"
                );
                assert!(
                    idx > 0 && tokens[idx - 1] == "forbid",
                    "unsafe_code in lib.rs must be inside #![forbid(unsafe_code)]"
                );
            }
        }
    }
}

#[test]
fn v4_2_zero_copy_pointer_provenance_for_frames_and_sealed_arenas() {
    let mut arena = AlignedBuf([0u8; 512]);
    let offset = 64usize;
    let flen =
        build_compound_walk_read_clunk(&mut arena.0[offset..], 0xDEAD_BEEF, 11, 5, "/gpu0/temp");

    let cap = CapToken::mint(
        NodeId([0x10; 32]),
        NodeId([0x20; 32]),
        Rights::READ,
        5,
        10_000,
        "/gpu0",
    )
    .unwrap();

    let (view, grant) =
        validate_frame_for_pku(&arena.0[..offset + flen], offset, &cap, 5, 100).unwrap();

    let arena_start = arena.0.as_ptr() as usize;
    let frame_start = arena_start + offset;
    let frame_end = frame_start + flen;
    assert_eq!(grant.frame_offset, offset);
    assert_eq!(grant.frame_len, flen);
    assert_eq!(grant.payload_ptr_addr, frame_start + FRAME_HEADER_LEN);
    assert!(grant.payload_ptr_addr > frame_start && grant.payload_ptr_addr < frame_end);

    for op in view.ops() {
        let p = op.body.as_ptr() as usize;
        assert!(
            p >= frame_start + FRAME_HEADER_LEN && p + op.body.len() <= frame_end,
            "op body pointer {p:#x} must lie inside original frame [{frame_start:#x}..{frame_end:#x}]"
        );
    }

    // Verify PkuArenaRegistry + X9FastSession::handoff_asset returns exact original heap buffer slice.
    let asset = vec![0xA5u8; 128 * 1024];
    let expected_ptr = asset.as_ptr() as usize;
    let expected_hash = Blake3Hash::hash_bytes(&asset).0;

    let mut session = X9FastSession::new(cap, setup_test_namespace());
    let handle = session
        .arena_registry_mut()
        .register_asset(asset, 5)
        .unwrap();
    assert_eq!(handle.blake3_etag, expected_hash);

    let resolved = session.handoff_asset(&handle, 5).unwrap();
    assert_eq!(resolved.as_ptr() as usize, expected_ptr);
    assert_eq!(resolved.len(), 128 * 1024);

    let sub_handle = ZeroCopyAssetHandle {
        offset: 4096,
        len: 8192,
        ..handle
    };
    let sub_slice = session.handoff_asset(&sub_handle, 5).unwrap();
    assert_eq!(sub_slice.as_ptr() as usize, expected_ptr + 4096);
    assert_eq!(sub_slice.len(), 8192);
}

#[test]
fn v4_3_pku_compute_pkru_rejects_key0_and_out_of_range_and_enforces_wd0() {
    for mask in [0u16, 0b1, 0b1010_0101_0001, u16::MAX] {
        assert_eq!(
            compute_pkru_for_domain(0, mask),
            Err(HandoffErr::ReservedKeyZero)
        );
    }
    for bad_key in [16u8, 17, 32, 255] {
        assert_eq!(
            compute_pkru_for_domain(bad_key, 0b1),
            Err(HandoffErr::KeyOutOfRange)
        );
    }

    for owned_key in 1..=15u8 {
        for mask in [0u16, 0b0001u16, 0b0100_0000_0001_0000u16, u16::MAX] {
            let pkru = compute_pkru_for_domain(owned_key, mask).unwrap();
            assert_ne!(
                pkru & PKU_WD_BIT,
                0,
                "WD0 must always be 1 for key {owned_key}"
            );

            let key0_bits = pkru & 0b11;
            if (mask & 1) != 0 {
                assert_eq!(key0_bits, PKU_WD_BIT);
            } else {
                assert_eq!(key0_bits, PKU_AD_BIT | PKU_WD_BIT);
            }

            for k in 1..=15u8 {
                let bits = (pkru >> (u32::from(k) * 2)) & 0b11;
                if k == owned_key {
                    assert_eq!(bits, 0b00, "owned key {owned_key} must have AD=0, WD=0");
                } else if (mask & (1u16 << k)) != 0 {
                    assert_eq!(bits, PKU_WD_BIT, "shared RO key {k} must have AD=0, WD=1");
                } else {
                    assert_eq!(
                        bits,
                        PKU_AD_BIT | PKU_WD_BIT,
                        "unshared key {k} must have AD=1, WD=1"
                    );
                }
            }
        }
    }
}

#[test]
fn v4_4_validation_and_session_reject_adversarial_frames_caps_and_cache_escapes() {
    let sk = SigningKey::from_bytes(&[0x55u8; 32]);
    let issuer = NodeId::from_verifying_key(&sk.verifying_key());
    let subject = NodeId([0x66u8; 32]);

    // Unsigned token rejected by new_verified.
    let mut cap_gpu = CapToken::mint(issuer, subject, Rights::READ, 5, 5_000, "/gpu0").unwrap();
    assert!(matches!(
        X9FastSession::new_verified(cap_gpu, setup_test_namespace()),
        Err(HandoffErr::Cap(CapError::InvalidSignature))
    ));
    cap_gpu.sign(&sk);

    let mut frame = AlignedBuf([0u8; 512]);
    let flen = build_compound_walk_read_clunk(&mut frame.0, 0x1111, 1, 5, "/gpu0/temp");

    // 1. Unaligned offset and unaligned buffer pointer.
    for bad_off in [1usize, 2, 4, 7] {
        assert_eq!(
            validate_frame_for_pku(&frame.0[..flen], bad_off, &cap_gpu, 5, 1_000).unwrap_err(),
            HandoffErr::UnalignedFrame
        );
    }
    let mut unaligned_buf = AlignedBuf([0u8; 520]);
    unaligned_buf.0[3..3 + flen].copy_from_slice(&frame.0[..flen]);
    assert_eq!(
        validate_frame_for_pku(&unaligned_buf.0[3..3 + flen], 0, &cap_gpu, 5, 1_000).unwrap_err(),
        HandoffErr::UnalignedFrame
    );

    // 2. PKU domain mismatches (frame vs target_pku, and cap vs target_pku).
    assert_eq!(
        validate_frame_for_pku(&frame.0[..flen], 0, &cap_gpu, 9, 1_000).unwrap_err(),
        HandoffErr::PkuMismatch {
            expected: 9,
            got: 5
        }
    );
    let mut frame_pku9 = AlignedBuf([0u8; 512]);
    let flen9 = build_compound_walk_read_clunk(&mut frame_pku9.0, 0x1111, 1, 9, "/gpu0/temp");
    assert_eq!(
        validate_frame_for_pku(&frame_pku9.0[..flen9], 0, &cap_gpu, 9, 1_000).unwrap_err(),
        HandoffErr::Cap(CapError::PkuMismatch)
    );

    // 3. Expired token in validate_frame_for_pku.
    assert_eq!(
        validate_frame_for_pku(&frame.0[..flen], 0, &cap_gpu, 5, 5_001).unwrap_err(),
        HandoffErr::Cap(CapError::Expired)
    );

    // 4. Corrupted SXP9 magic and truncated frames.
    let mut bad_magic = AlignedBuf([0u8; 512]);
    bad_magic.0[..flen].copy_from_slice(&frame.0[..flen]);
    bad_magic.0[0] ^= 0xFF;
    assert_eq!(
        validate_frame_for_pku(&bad_magic.0[..flen], 0, &cap_gpu, 5, 1_000).unwrap_err(),
        HandoffErr::Wire(WireError::BadMagic)
    );
    assert_eq!(
        validate_frame_for_pku(&frame.0[..FRAME_HEADER_LEN - 1], 0, &cap_gpu, 5, 1_000)
            .unwrap_err(),
        HandoffErr::Wire(WireError::BufferTooSmall)
    );
    assert_eq!(
        validate_frame_for_pku(&frame.0[..flen - 4], 0, &cap_gpu, 5, 1_000).unwrap_err(),
        HandoffErr::Wire(WireError::TruncatedPayload)
    );

    // 5. Session-level checks: unaligned, PKU mismatch, bad magic, truncated, expired, prefix escape.
    let mut session = X9FastSession::new_verified(cap_gpu, setup_test_namespace()).unwrap();
    let mut resp = [0u8; 512];

    assert_eq!(
        session
            .dispatch_zero_copy(&unaligned_buf.0[3..3 + flen], &mut resp, 5, 1_000)
            .unwrap_err(),
        HandoffErr::UnalignedFrame
    );
    assert_eq!(
        session
            .dispatch_zero_copy(&frame.0[..flen], &mut resp, 8, 1_000)
            .unwrap_err(),
        HandoffErr::PkuMismatch {
            expected: 8,
            got: 5
        }
    );
    assert_eq!(
        session
            .dispatch_zero_copy(&bad_magic.0[..flen], &mut resp, 5, 1_000)
            .unwrap_err(),
        HandoffErr::Wire(WireError::BadMagic)
    );
    assert_eq!(
        session
            .dispatch_zero_copy(&frame.0[..flen - 4], &mut resp, 5, 1_000)
            .unwrap_err(),
        HandoffErr::Wire(WireError::TruncatedPayload)
    );

    // Valid dispatch populates CapCacheEntry for session 0x1111.
    let sid = 0x1111u64;
    let rlen = session
        .dispatch_zero_copy(&frame.0[..flen], &mut resp, 5, 1_000)
        .unwrap();
    let rview = FrameView::parse_and_validate(&resp[..rlen]).unwrap();
    assert_eq!(rview.ops().nth(1).unwrap().body, b"63C");
    assert!(session.cached_cap(sid).is_some());

    // Cached hit still enforces expiry.
    assert_eq!(
        session
            .dispatch_zero_copy(&frame.0[..flen], &mut resp, 5, 5_001)
            .unwrap_err(),
        HandoffErr::Cap(CapError::Expired)
    );

    // Cached hit enforces Walk prefix confinement: sibling prefix (/gpu00/trap), unrelated (/wallet/keys), traversal (..).
    for bad_path in [
        "/gpu00/trap",
        "/wallet/keys",
        "/gpu0/../wallet/keys",
        "/ui/index",
    ] {
        let mut req_bad = AlignedBuf([0u8; 256]);
        let bad_len = build_compound_walk_read_clunk(&mut req_bad.0, sid, 2, 5, bad_path);
        assert_eq!(
            session
                .dispatch_zero_copy(&req_bad.0[..bad_len], &mut resp, 5, 1_000)
                .unwrap_err(),
            HandoffErr::Cap(CapError::PathEscape),
            "cached Walk must reject {bad_path}"
        );
    }

    // Wrong-prefix CapToken directly at session start (e.g. cap scoped to /ui trying /gpu0/temp).
    let mut cap_ui = CapToken::mint(issuer, subject, Rights::READ, 5, 5_000, "/ui").unwrap();
    cap_ui.sign(&sk);
    let mut ui_session = X9FastSession::new_verified(cap_ui, setup_test_namespace()).unwrap();
    assert_eq!(
        ui_session
            .dispatch_zero_copy(&frame.0[..flen], &mut resp, 5, 1_000)
            .unwrap_err(),
        HandoffErr::Cap(CapError::PathEscape)
    );

    // Opcode::Attach invalidates cache immediately and updates prefix confinement to /ui.
    let attach_bytes = cap_ui.to_bytes();
    let mut attach_body = [0u8; CAP_TOKEN_LEN];
    AttachReq {
        token_bytes: &attach_bytes,
    }
    .encode(&mut attach_body)
    .unwrap();
    let mut req_attach = AlignedBuf([0u8; 512]);
    let mut w = FrameWriter::new(&mut req_attach.0, sid, 3, 5, flags::PKU_HANDOFF).unwrap();
    w.push_op(Opcode::Attach, 0, Status::Ok, &attach_body)
        .unwrap();
    let attach_len = w.finish().unwrap();

    session
        .dispatch_zero_copy(&req_attach.0[..attach_len], &mut resp, 5, 1_000)
        .unwrap();
    assert!(
        session.cached_cap(sid).is_none(),
        "Attach must invalidate cap cache"
    );
    assert_eq!(session.cap().prefix_str(), "/ui");

    // Old /gpu0/temp path now fails; /ui/index succeeds.
    assert_eq!(
        session
            .dispatch_zero_copy(&frame.0[..flen], &mut resp, 5, 1_000)
            .unwrap_err(),
        HandoffErr::Cap(CapError::PathEscape)
    );
    let mut req_ui = AlignedBuf([0u8; 256]);
    let ui_len = build_compound_walk_read_clunk(&mut req_ui.0, sid, 4, 5, "/ui/index");
    let ui_rlen = session
        .dispatch_zero_copy(&req_ui.0[..ui_len], &mut resp, 5, 1_000)
        .unwrap();
    let ui_view = FrameView::parse_and_validate(&resp[..ui_rlen]).unwrap();
    assert_eq!(ui_view.ops().nth(1).unwrap().body, b"SXUI_DASH_V1");
}

#[test]
fn v4_5_revoke_epoch_and_revoke_generation_invalidate_in_o1() {
    let mut reg = PkuArenaRegistry::new();
    let h0 = reg.register_asset(vec![1u8; 4096], 3).unwrap();
    let h1 = reg.register_asset(vec![2u8; 4096], 3).unwrap();

    assert_eq!(reg.resolve_slice(&h0, 3).unwrap().len(), 4096);
    assert_eq!(reg.resolve_slice(&h1, 3).unwrap().len(), 4096);

    // revoke_generation only invalidates arena 0.
    reg.revoke_generation(h0.arena_id);
    assert_eq!(
        reg.resolve_slice(&h0, 3).unwrap_err(),
        HandoffErr::GenerationRevoked
    );
    assert_eq!(reg.resolve_slice(&h1, 3).unwrap().len(), 4096);

    // revoke_epoch invalidates all remaining handles.
    reg.revoke_epoch();
    assert_eq!(
        reg.resolve_slice(&h1, 3).unwrap_err(),
        HandoffErr::GenerationRevoked
    );

    // Session revoke_epoch invalidates both cached capability entries and arena handles.
    let cap = CapToken::mint(
        NodeId([1; 32]),
        NodeId([2; 32]),
        Rights::READ,
        5,
        10_000,
        "/gpu0",
    )
    .unwrap();
    let mut session = X9FastSession::new(cap, setup_test_namespace());
    let handle = session
        .arena_registry_mut()
        .register_asset(vec![9u8; 8192], 5)
        .unwrap();

    let mut req = AlignedBuf([0u8; 256]);
    let mut resp = [0u8; 256];
    let sid = 0xBEEFu64;
    let flen = build_compound_walk_read_clunk(&mut req.0, sid, 1, 5, "/gpu0/temp");
    session
        .dispatch_zero_copy(&req.0[..flen], &mut resp, 5, 100)
        .unwrap();
    assert!(session.cached_cap(sid).is_some());
    assert_eq!(session.handoff_asset(&handle, 5).unwrap().len(), 8192);

    session.revoke_epoch();
    assert!(session.cached_cap(sid).is_none());
    assert_eq!(
        session.handoff_asset(&handle, 5).unwrap_err(),
        HandoffErr::GenerationRevoked
    );
}

#[test]
fn v4_6_ring_wraparound_backpressure_slot_partitioning_and_error_cases() {
    const STRIDE: usize = 256;
    let cap = CapToken::mint(
        NodeId([1; 32]),
        NodeId([2; 32]),
        Rights::READ,
        4,
        0,
        "/gpu0",
    )
    .unwrap();
    let mut session = X9FastSession::new(cap, setup_test_namespace());

    let mut req_arena = AlignedBuf([0u8; RING_SLOTS * STRIDE]);
    let mut resp_arena = AlignedBuf([0xCCu8; RING_SLOTS * STRIDE]);
    let rx_ring = Sxp9Ring::new(req_arena.0.len());
    let tx_ring = Sxp9Ring::new(resp_arena.0.len());

    // 1. Invalid resp_stride (< 64) and undersized resp_arena rejected.
    assert_eq!(
        session
            .dispatch_ring_batch(
                &req_arena.0,
                &mut resp_arena.0,
                63,
                &rx_ring,
                &tx_ring,
                4,
                0
            )
            .unwrap_err(),
        HandoffErr::InvalidStride
    );
    assert_eq!(
        session
            .dispatch_ring_batch(
                &req_arena.0,
                &mut resp_arena.0[..RING_SLOTS * STRIDE - 1],
                STRIDE,
                &rx_ring,
                &tx_ring,
                4,
                0,
            )
            .unwrap_err(),
        HandoffErr::OutOfBounds
    );

    // 2. Wraparound across > RING_SLOTS items (4 full cycles + remainder = 1061 requests)
    //    verifying exact non-overlapping resp_arena slot partitioning and payload equality.
    let total_reqs: u64 = (RING_SLOTS as u64) * 4 + 37;
    let mut next_seq = 0u64;
    let mut completed = 0u64;
    while completed < total_reqs {
        let to_push = (total_reqs - next_seq).min(MAX_BATCH as u64) as usize;
        if to_push > 0 && rx_ring.free_slots() >= to_push {
            let mut batch = Vec::with_capacity(to_push);
            for i in 0..to_push {
                let seq = next_seq + i as u64;
                let slot_idx = (seq as usize) % RING_SLOTS;
                let off = slot_idx * STRIDE;
                let flen = build_compound_walk_read_clunk(
                    &mut req_arena.0[off..off + STRIDE],
                    0x2026,
                    seq,
                    4,
                    "/gpu0/temp",
                );
                batch.push(ShmSlotDesc {
                    seq,
                    epoch: 1,
                    offset: off as u32,
                    len: flen as u32,
                    pku_domain: 4,
                    flags: 0,
                });
            }
            let pushed = rx_ring.push_batch(&batch).unwrap();
            next_seq += pushed as u64;
        }

        let dispatched = session
            .dispatch_ring_batch(
                &req_arena.0,
                &mut resp_arena.0,
                STRIDE,
                &rx_ring,
                &tx_ring,
                4,
                0,
            )
            .unwrap();
        if dispatched > 0 {
            let mut out = [ShmSlotDesc {
                seq: 0,
                epoch: 0,
                offset: 0,
                len: 0,
                pku_domain: 0,
                flags: 0,
            }; MAX_BATCH];
            let popped = tx_ring.pop_batch(&mut out);
            assert_eq!(popped, dispatched);
            for d in &out[..popped] {
                assert_eq!(d.seq, completed);
                let expected_off = ((d.seq as usize) % RING_SLOTS) * STRIDE;
                assert_eq!(d.offset as usize, expected_off);
                assert!((d.len as usize) <= STRIDE);
                let view = FrameView::parse_and_validate(
                    &resp_arena.0[expected_off..expected_off + d.len as usize],
                )
                .unwrap();
                assert_eq!(view.ops().nth(1).unwrap().body, b"63C");
                completed += 1;
            }
        }
    }
    assert!(rx_ring.is_empty());
    assert!(tx_ring.is_empty());

    // 3. Pre-pop backpressure when tx_ring is near-full and full (no dropped requests!).
    let mut seq = total_reqs;
    for _ in 0..(RING_SLOTS - 2) {
        let off = ((seq as usize) % RING_SLOTS) * STRIDE;
        tx_ring
            .push(ShmSlotDesc {
                seq,
                epoch: 1,
                offset: off as u32,
                len: 64,
                pku_domain: 4,
                flags: 0,
            })
            .unwrap();
        seq += 1;
    }
    assert_eq!(tx_ring.free_slots(), 2);

    // Put 5 valid requests into rx_ring (seq values mapping to free + busy slots; ensure busy slot sentinel stays untouched).
    let sentinel_slot = ((seq as usize + 2) % RING_SLOTS) * STRIDE;
    resp_arena.0[sentinel_slot..sentinel_slot + 8].copy_from_slice(b"KEEP_ME!");

    for idx in 0..5u64 {
        let rseq = seq + idx;
        let off = ((rseq as usize) % RING_SLOTS) * STRIDE;
        let flen = build_compound_walk_read_clunk(
            &mut req_arena.0[off..off + STRIDE],
            0x2026,
            rseq,
            4,
            "/gpu0/temp",
        );
        rx_ring
            .push(ShmSlotDesc {
                seq: rseq,
                epoch: 1,
                offset: off as u32,
                len: flen as u32,
                pku_domain: 4,
                flags: 0,
            })
            .unwrap();
    }

    let n1 = session
        .dispatch_ring_batch(
            &req_arena.0,
            &mut resp_arena.0,
            STRIDE,
            &rx_ring,
            &tx_ring,
            4,
            0,
        )
        .unwrap();
    assert_eq!(n1, 2);
    assert_eq!(rx_ring.len(), 3);
    assert_eq!(tx_ring.free_slots(), 0);
    assert_eq!(&resp_arena.0[sentinel_slot..sentinel_slot + 8], b"KEEP_ME!");

    // Full tx_ring -> Ok(0) without popping rx_ring.
    let n_full = session
        .dispatch_ring_batch(
            &req_arena.0,
            &mut resp_arena.0,
            STRIDE,
            &rx_ring,
            &tx_ring,
            4,
            0,
        )
        .unwrap();
    assert_eq!(n_full, 0);
    assert_eq!(rx_ring.len(), 3);

    // Drain tx_ring and dispatch remaining 3 requests.
    while tx_ring.pop().is_ok() {}
    let n2 = session
        .dispatch_ring_batch(
            &req_arena.0,
            &mut resp_arena.0,
            STRIDE,
            &rx_ring,
            &tx_ring,
            4,
            0,
        )
        .unwrap();
    assert_eq!(n2, 3);
    assert!(rx_ring.is_empty());
    assert_eq!(tx_ring.len(), 3);
    while tx_ring.pop().is_ok() {}

    // 4. Out-of-bounds and unaligned descriptors in rx_ring.
    let bad_ring = Sxp9Ring::new(req_arena.0.len() + 1024);
    let empty_tx = Sxp9Ring::new(resp_arena.0.len());
    bad_ring
        .push(ShmSlotDesc {
            seq: 1,
            epoch: 1,
            offset: 4, // unaligned
            len: 64,
            pku_domain: 4,
            flags: 0,
        })
        .unwrap();
    assert_eq!(
        session
            .dispatch_ring_batch(
                &req_arena.0,
                &mut resp_arena.0,
                STRIDE,
                &bad_ring,
                &empty_tx,
                4,
                0
            )
            .unwrap_err(),
        HandoffErr::UnalignedFrame
    );

    bad_ring
        .push(ShmSlotDesc {
            seq: 2,
            epoch: 1,
            offset: req_arena.0.len() as u32,
            len: 64,
            pku_domain: 4,
            flags: 0,
        })
        .unwrap();
    assert_eq!(
        session
            .dispatch_ring_batch(
                &req_arena.0,
                &mut resp_arena.0,
                STRIDE,
                &bad_ring,
                &empty_tx,
                4,
                0
            )
            .unwrap_err(),
        HandoffErr::OutOfBounds
    );

    // 5. Ring-level invalid slice and epoch regression checks.
    assert_eq!(
        rx_ring.push(ShmSlotDesc {
            seq: 9999,
            epoch: 1,
            offset: req_arena.0.len() as u32,
            len: 1,
            pku_domain: 4,
            flags: 0,
        }),
        Err(RingErr::InvalidSlice)
    );
    assert_eq!(
        rx_ring.push(ShmSlotDesc {
            seq: 0,
            epoch: 0,
            offset: 0,
            len: 64,
            pku_domain: 4,
            flags: 0,
        }),
        Err(RingErr::EpochRegressed)
    );
}

#[test]
fn v1_v3_roadmap_document_is_grounded_in_verified_sex_and_x9_artifacts() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let sex_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("Sex repo root");
    let x9_root = sex_root.parent().expect("Projects parent").join("x9");

    let roadmap_path = sex_root.join("docs/plans/X9_SEXOS_NON_POSIX_ROADMAP.md");
    assert!(
        roadmap_path.is_file(),
        "missing roadmap doc at {}",
        roadmap_path.display()
    );

    let doc = fs::read_to_string(&roadmap_path).expect("read roadmap doc");
    assert!(doc.len() > 10_000, "roadmap doc unexpectedly short");

    // Required R1, R2, R3, R4 sections and scope separation.
    for section in [
        "R1 — Core `x9` Non-POSIX Architecture",
        "R2 — Quantitative Target Budgets",
        "R3 — Secondary Integration Examples",
        "R4 — Reference Proof-of-Concept",
        "same_host_sasos",
        "wire_protocol",
        "5,000x",
        "3x–10x",
    ] {
        assert!(
            doc.contains(section),
            "roadmap missing required section/term: {section}"
        );
    }

    // Real Sex repo paths that must both exist on disk AND be cited in the roadmap.
    let sex_paths = [
        "crates/sexweb-core/src/x9.rs",
        "crates/sexgate-core/src/x9files.rs",
        "apps/kaleidoscope/src/x9_bridge.rs",
        "apps/kaleidoscope/src/x9_tab_teleport.rs",
        "ARCHITECTURE.md",
        "crates/sex-pdx/src/endpoint.rs",
        "crates/sex-pdx/src/dma_lend.rs",
        "crates/sex-pdx/src/uiir.rs",
        "crates/sex-pdx/src/screen_share.rs",
        "crates/sex-rfb/src/lib.rs",
        "apps/lurk/src/main.rs",
        "crates/sex-gl/src/threejs_scene_graph.rs",
        "apps/sexport/src/main.rs",
        "crates/sex-sdl/src/lib.rs",
        "crates/sex-x9-fast/src/ring.rs",
        "crates/sex-x9-fast/src/pku_handoff.rs",
        "crates/sex-x9-fast/src/session.rs",
    ];
    for rel in sex_paths {
        assert!(
            sex_root.join(rel).is_file(),
            "cited Sex repo path does not exist: {rel}"
        );
        assert!(
            doc.contains(rel),
            "roadmap must cite verified Sex path: {rel}"
        );
    }

    // Cited unmerged Sex branches/worktrees.
    for branch in [
        "wave-b/item3-x9-cap-tokens",
        "wave-b/item4-cap-tokens-signed-only",
        "mw2/w3-l1-sasos-direct-ipc-pku",
        "mw2/w4-l4-x9-cluster-mesh",
        "mw2/w5-l1-zero-deser-pku-arena",
        "mw2/w7-l1-cet-pku-callgate-ipc",
        "next-wave/w13-l1-x9-remote-fabric",
        "next-wave/w16-l4-zcring-ipc-transport",
        "next-wave/w21-l1-x9-fabric-session",
        "next-wave/w36-l4-tether-x9-wireguard-pipe",
        "next-wave/w43-l3-x9-server-migrate",
    ] {
        assert!(
            doc.contains(branch),
            "roadmap must cite unmerged Sex branch/worktree: {branch}"
        );
    }

    // Cited Projects/x9 (formerly Lugosi) crates and docs (must exist on disk and be cited).
    let x9_paths = [
        "crates/sxp-wire/src/lib.rs",
        "crates/sxp-cap/src/lib.rs",
        "crates/sxp-ns/src/lib.rs",
        "crates/sxp-sexos/src/lib.rs",
        "crates/sxp-bench/src/main.rs",
        "docs/x9_vs_http_benchmarks.md",
        "docs/x9_protocol_roadmap.md",
    ];
    assert!(
        x9_root.is_dir(),
        "expected x9 repo at {}",
        x9_root.display()
    );
    for rel in x9_paths {
        assert!(
            x9_root.join(rel).is_file(),
            "cited x9 repo path does not exist: {rel}"
        );
    }
    for term in [
        "sxp-wire",
        "sxp-cap",
        "sxp-ns",
        "sxp-sexos",
        "sxp-bench",
        "docs/x9_vs_http_benchmarks.md",
        "docs/x9_protocol_roadmap.md",
    ] {
        assert!(
            doc.contains(term),
            "roadmap must cite x9 repo artifact: {term}"
        );
    }

    // R3 secondary examples grounding check.
    for r3_sym in ["SXRD", "SXIN", "SXTP", "SXMG", "RustDesk", "Three.js"] {
        assert!(
            doc.contains(r3_sym),
            "roadmap R3 missing symbol/topic: {r3_sym}"
        );
    }

    // Keep CondReadReq helper exercised for wire format sanity.
    let cond = encode_cond_read(0, 4096, [0x77; 32]);
    let decoded = CondReadReq::decode(&cond).unwrap();
    assert_eq!(decoded.if_none_match, [0x77; 32]);
    assert_eq!(FrameHeader::new(1, 2, 3, 0).pku_domain, 3);
}

#[test]
fn v5_7_http_baseline_round_trip_and_x9_payload_equivalence() {
    let telemetry_json =
        br#"{"node":"sexos-node0","temp_c":63.4,"vram_pct":41,"power_w":285,"fps":120}"#.to_vec();
    let telemetry_etag = *blake3::hash(&telemetry_json).as_bytes();
    let telemetry_etag_hex = encode_hex(&telemetry_etag);

    let state_initial = br#"{"node":"sexos-node0","seq":1,"mode":"idle"}"#.to_vec();
    let state_updated = br#"{"node":"sexos-node0","seq":2,"mode":"render","peers":4}"#.to_vec();

    // Deterministic 4 MiB synthetic .glb asset payload.
    let mut asset_4m = vec![0u8; 4 * 1024 * 1024];
    for (idx, chunk) in asset_4m.chunks_exact_mut(4).enumerate() {
        let word = (idx as u32).wrapping_mul(0x9E37_79B9) ^ 0x676C_5446;
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    let asset_etag = *blake3::hash(&asset_4m).as_bytes();
    let asset_orig_ptr = asset_4m.as_ptr() as usize;

    // Verify helper functions format_http_get_request, parse_http_request_line,
    // format_http_200_response, format_http_304_response, and parse_http_response.
    let formatted_req = format_http_get_request("/telemetry/summary", "127.0.0.1");
    assert_eq!(
        parse_http_request_line(&formatted_req),
        Some(("GET", "/telemetry/summary"))
    );
    let raw_200 =
        format_http_200_response("application/json", &telemetry_etag_hex, &telemetry_json);
    assert_eq!(
        parse_http_response(&raw_200),
        Some((200, telemetry_json.len(), telemetry_json.as_slice()))
    );
    let raw_304 = format_http_304_response(&telemetry_etag_hex);
    assert_eq!(parse_http_response(&raw_304), Some((304, 0, &[][..])));

    // Start HTTP/1.1 baseline server and connect keep-alive client.
    let server = HttpBaselineServer::start(
        telemetry_json.clone(),
        asset_4m.clone(),
        asset_etag,
        state_initial.clone(),
    )
    .expect("start HttpBaselineServer");
    let addr = server.addr();
    let mut client = HttpKeepAliveClient::connect(addr).expect("connect HttpKeepAliveClient");

    // 1. GET /telemetry/summary -> 200 OK
    let (status_tel, http_tel_body) = client
        .get("/telemetry/summary", None)
        .expect("GET /telemetry/summary");
    assert_eq!(status_tel, 200);
    assert_eq!(http_tel_body, telemetry_json);

    // 2. Conditional GET /telemetry/summary with If-None-Match -> 304 Not Modified
    let (status_304, body_304) = client
        .get("/telemetry/summary", Some(&telemetry_etag_hex))
        .expect("conditional GET /telemetry/summary");
    assert_eq!(status_304, 304);
    assert!(body_304.is_empty());

    // 3. GET /asset/4m.glb -> 200 OK + BLAKE3 verification
    let (status_asset, http_asset_body) = client
        .get("/asset/4m.glb", None)
        .expect("GET /asset/4m.glb");
    assert_eq!(status_asset, 200);
    assert_eq!(http_asset_body.len(), 4 * 1024 * 1024);
    assert_eq!(*blake3::hash(&http_asset_body).as_bytes(), asset_etag);
    assert_eq!(http_asset_body, asset_4m);

    // 4. POST /state + GET /state round-trip
    let (status_post, post_echo) = client
        .post_state("/state", &state_updated)
        .expect("POST /state");
    assert_eq!(status_post, 200);
    assert_eq!(post_echo, state_updated);

    let (status_state_get, http_state_body) = client.get("/state", None).expect("GET /state");
    assert_eq!(status_state_get, 200);
    assert_eq!(http_state_body, state_updated);

    drop(client);
    server.shutdown();

    // 5. X9FastSession payload equivalence across all four operations.
    let sk = SigningKey::from_bytes(&[0x7Au8; 32]);
    let issuer = NodeId::from_verifying_key(&sk.verifying_key());
    let mut cap = CapToken::mint(
        issuer,
        NodeId([0x8Bu8; 32]),
        Rights::READ.union(Rights::WRITE),
        5,
        10_000,
        "/",
    )
    .unwrap();
    cap.sign(&sk);

    let mut ns = MemNamespace::new();
    ns.insert("/telemetry/summary", telemetry_json);
    ns.insert("/state", state_initial);

    let mut x9 = X9FastSession::new_verified(cap, ns).unwrap();
    let asset_handle = x9.arena_registry_mut().register_asset(asset_4m, 5).unwrap();

    let mut req_buf = AlignedBuf([0u8; 1024]);
    let mut resp_buf = [0u8; 1024];

    // (a) X9 telemetry read == HTTP /telemetry/summary
    let flen_tel =
        build_compound_walk_read_clunk(&mut req_buf.0, 0x9001, 1, 5, "/telemetry/summary");
    let rlen_tel = x9
        .dispatch_zero_copy(&req_buf.0[..flen_tel], &mut resp_buf, 5, 100)
        .unwrap();
    let rview_tel = FrameView::parse_and_validate(&resp_buf[..rlen_tel]).unwrap();
    let x9_tel_op = rview_tel.ops().nth(1).unwrap();
    assert_eq!(Status::from_u16(x9_tel_op.header.status), Status::Ok);
    assert_eq!(x9_tel_op.body, http_tel_body.as_slice());

    // (b) X9 CondReadReq == HTTP 304 Not Modified
    let mut w_cond = FrameWriter::new(&mut req_buf.0, 0x9001, 2, 5, flags::PKU_HANDOFF).unwrap();
    w_cond
        .push_op(
            Opcode::Walk,
            0,
            Status::Ok,
            &encode_walk(1, "/telemetry/summary"),
        )
        .unwrap()
        .push_op(
            Opcode::Read,
            1,
            Status::Ok,
            &encode_cond_read(0, 4096, telemetry_etag),
        )
        .unwrap()
        .push_op(Opcode::Clunk, 1, Status::Ok, &[])
        .unwrap();
    let flen_cond = w_cond.finish().unwrap();
    let rlen_cond = x9
        .dispatch_zero_copy(&req_buf.0[..flen_cond], &mut resp_buf, 5, 100)
        .unwrap();
    let rview_cond = FrameView::parse_and_validate(&resp_buf[..rlen_cond]).unwrap();
    let x9_cond_op = rview_cond.ops().nth(1).unwrap();
    assert_eq!(
        Status::from_u16(x9_cond_op.header.status),
        Status::NotModified
    );
    assert!(x9_cond_op.body.is_empty());

    // (c) X9 zero-copy asset handoff == HTTP /asset/4m.glb + zero-copy provenance
    let x9_asset_slice = x9.handoff_asset(&asset_handle, 5).unwrap();
    assert_eq!(x9_asset_slice.as_ptr() as usize, asset_orig_ptr);
    assert_eq!(*blake3::hash(x9_asset_slice).as_bytes(), asset_etag);
    assert_eq!(x9_asset_slice, http_asset_body.as_slice());

    // (d) X9 Write /state + Read /state == HTTP POST /state + GET /state
    let mut w_state = FrameWriter::new(&mut req_buf.0, 0x9001, 3, 5, flags::PKU_HANDOFF).unwrap();
    w_state
        .push_op(Opcode::Walk, 0, Status::Ok, &encode_walk(2, "/state"))
        .unwrap()
        .push_op(Opcode::Write, 2, Status::Ok, &state_updated)
        .unwrap()
        .push_op(Opcode::Read, 2, Status::Ok, &encode_read(0, 512))
        .unwrap()
        .push_op(Opcode::Clunk, 2, Status::Ok, &[])
        .unwrap();
    let flen_state = w_state.finish().unwrap();
    let rlen_state = x9
        .dispatch_zero_copy(&req_buf.0[..flen_state], &mut resp_buf, 5, 100)
        .unwrap();
    let rview_state = FrameView::parse_and_validate(&resp_buf[..rlen_state]).unwrap();
    let x9_state_op = rview_state.ops().nth(2).unwrap();
    assert_eq!(Status::from_u16(x9_state_op.header.status), Status::Ok);
    assert_eq!(x9_state_op.body, http_state_body.as_slice());
}
