// SPDX-License-Identifier: GPL-3.0-only
//! Independent Gate 2 Challenger boundary, concurrency, and adversarial
//! regression tests for `sex-x9-fast`.

#[path = "../src/http_baseline.rs"]
mod http_baseline;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::thread;
use std::time::Duration;

use ed25519_dalek::SigningKey;
use http_baseline::{
    encode_hex, format_http_200_response, format_http_304_response, format_http_get_request,
    format_http_post_request, parse_http_request_line, HttpBaselineServer, HttpKeepAliveClient,
};
use sex_x9_fast::pku_handoff::{
    validate_frame_for_pku, HandoffErr, PkuArenaRegistry, ZeroCopyAssetHandle,
};
use sex_x9_fast::ring::{RingErr, ShmSlotDesc, Sxp9Ring, MAX_BATCH, RING_SLOTS};
use sex_x9_fast::session::X9FastSession;
use sxp_cap::{CapError, CapToken, NodeId, Rights, CAP_TOKEN_LEN};
use sxp_ns::{MemNamespace, Namespace};
use sxp_wire::payload::{AttachReq, ReadReq, WalkReq};
use sxp_wire::{flags, FrameView, FrameWriter, Opcode, Status, WireError};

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

fn setup_ns() -> MemNamespace {
    let mut ns = MemNamespace::new();
    ns.create("/gpu0/metrics", true).unwrap();
    ns.insert("/gpu0/temp", b"63C".to_vec());
    ns.insert("/gpu0/metrics/power", b"310W".to_vec());
    ns.insert("/gpu0/metrics/fan", b"42%".to_vec());
    ns.insert("/ui/index", b"SXUI_DASH".to_vec());
    ns.insert("/wallet/keys", b"TOP_SECRET".to_vec());
    ns
}

fn build_walk_read_clunk(
    dst: &mut [u8],
    session_id: u64,
    seq: u64,
    pku_domain: u32,
    path: &str,
) -> usize {
    let mut w = FrameWriter::new(dst, session_id, seq, pku_domain, flags::PKU_HANDOFF).unwrap();
    w.push_op(Opcode::Walk, 0, Status::Ok, &encode_walk(1, path))
        .unwrap()
        .push_op(Opcode::Read, 1, Status::Ok, &encode_read(0, 128))
        .unwrap()
        .push_op(Opcode::Clunk, 1, Status::Ok, &[])
        .unwrap();
    w.finish().unwrap()
}

#[test]
fn challenger_ring_edge_cases_atomic_batch_reject_and_epoch_reset() {
    let ring = Sxp9Ring::new(4096);

    // Empty batch is a no-op even if ring is later full.
    assert_eq!(ring.push_batch(&[]), Ok(0));
    let mut empty_out = [];
    assert_eq!(ring.pop_batch(&mut empty_out), 0);

    // Zero-length slice exactly at arena_capacity is valid; 1 byte past or u32 overflow is InvalidSlice.
    assert_eq!(
        ring.push(ShmSlotDesc {
            seq: 1,
            epoch: 1,
            offset: 4096,
            len: 0,
            pku_domain: 3,
            flags: 0,
        }),
        Ok(())
    );
    assert_eq!(ring.pop().unwrap().offset, 4096);

    assert_eq!(
        ring.push(ShmSlotDesc {
            seq: 2,
            epoch: 1,
            offset: u32::MAX,
            len: 1,
            pku_domain: 3,
            flags: 0,
        }),
        Err(RingErr::InvalidSlice)
    );
    assert_eq!(
        ring.push(ShmSlotDesc {
            seq: 3,
            epoch: 1,
            offset: 4095,
            len: 2,
            pku_domain: 3,
            flags: 0,
        }),
        Err(RingErr::InvalidSlice)
    );

    // Atomic batch rejection: valid first item + invalid last item must leave ring empty and epoch unchanged.
    let bad_batch = [
        ShmSlotDesc {
            seq: 10,
            epoch: 2,
            offset: 0,
            len: 64,
            pku_domain: 3,
            flags: 0,
        },
        ShmSlotDesc {
            seq: 11,
            epoch: 2,
            offset: 4090,
            len: 16,
            pku_domain: 3,
            flags: 0,
        },
    ];
    assert_eq!(ring.push_batch(&bad_batch), Err(RingErr::InvalidSlice));
    assert!(ring.is_empty());

    // Epoch 2 seq 5 should still succeed (epoch was NOT bumped to 2 by failed batch).
    assert_eq!(
        ring.push(ShmSlotDesc {
            seq: 5,
            epoch: 2,
            offset: 0,
            len: 64,
            pku_domain: 3,
            flags: 0,
        }),
        Ok(())
    );
    // Epoch 3 resets seq back to 0 cleanly.
    assert_eq!(
        ring.push(ShmSlotDesc {
            seq: 0,
            epoch: 3,
            offset: 64,
            len: 64,
            pku_domain: 3,
            flags: 0,
        }),
        Ok(())
    );
    assert_eq!(ring.pop().unwrap().seq, 5);
    assert_eq!(ring.pop().unwrap().epoch, 3);
}

#[test]
fn challenger_ring_spsc_batched_100k_stress_with_epoch_transitions() {
    let ring = Sxp9Ring::new(16384);
    const TOTAL_ITEMS: usize = 100_000;
    const EPOCH_SPAN: usize = 4_096;

    thread::scope(|s| {
        let prod = s.spawn(|| {
            let mut sent = 0usize;
            let mut batch = [ShmSlotDesc {
                seq: 0,
                epoch: 0,
                offset: 0,
                len: 0,
                pku_domain: 0,
                flags: 0,
            }; MAX_BATCH];

            while sent < TOTAL_ITEMS {
                let want = ((sent % MAX_BATCH) + 1).min(TOTAL_ITEMS - sent);
                for (i, slot) in batch[..want].iter_mut().enumerate() {
                    let idx = sent + i;
                    let epoch = (idx / EPOCH_SPAN) as u64 + 1;
                    let seq = (idx % EPOCH_SPAN) as u64;
                    *slot = ShmSlotDesc {
                        seq,
                        epoch,
                        offset: ((idx * 64) % 8192) as u32,
                        len: 64,
                        pku_domain: 5,
                        flags: flags::PKU_HANDOFF as u32,
                    };
                }
                match ring.push_batch(&batch[..want]) {
                    Ok(n) => sent += n,
                    Err(RingErr::Full) => thread::yield_now(),
                    Err(e) => panic!("unexpected push_batch error: {e:?}"),
                }
            }
        });

        let cons = s.spawn(|| {
            let mut recv = 0usize;
            let mut out = [ShmSlotDesc {
                seq: 0,
                epoch: 0,
                offset: 0,
                len: 0,
                pku_domain: 0,
                flags: 0,
            }; MAX_BATCH];

            while recv < TOTAL_ITEMS {
                let n = ring.pop_batch(&mut out);
                if n == 0 {
                    thread::yield_now();
                    continue;
                }
                for d in &out[..n] {
                    let expected_epoch = (recv / EPOCH_SPAN) as u64 + 1;
                    let expected_seq = (recv % EPOCH_SPAN) as u64;
                    assert_eq!(d.epoch, expected_epoch);
                    assert_eq!(d.seq, expected_seq);
                    assert_eq!(d.offset, ((recv * 64) % 8192) as u32);
                    recv += 1;
                }
            }
        });

        prod.join().unwrap();
        cons.join().unwrap();
    });

    assert!(ring.is_empty());
}

#[test]
fn challenger_pku_handoff_and_arena_registry_boundaries() {
    let mut buf = AlignedBuf([0u8; 256]);
    let flen = build_walk_read_clunk(&mut buf.0, 42, 1, 7, "/gpu0/temp");

    let cap_wildcard_pku = CapToken::mint(
        NodeId([1; 32]),
        NodeId([2; 32]),
        Rights::READ,
        0,
        1_000,
        "/gpu0",
    )
    .unwrap();

    // Wildcard cap (pku_domain=0) authorizes valid non-zero target_pku=7.
    let (_view, grant) =
        validate_frame_for_pku(&buf.0[..flen], 0, &cap_wildcard_pku, 7, 1_000).unwrap();
    assert_eq!(grant.target_domain, 7);

    // Inclusive boundary: now_secs == expires_at succeeds; expires_at + 1 fails.
    assert_eq!(
        validate_frame_for_pku(&buf.0[..flen], 0, &cap_wildcard_pku, 7, 1_001).unwrap_err(),
        HandoffErr::Cap(CapError::Expired)
    );

    // Out-of-bounds offset and exact-end offset.
    assert_eq!(
        validate_frame_for_pku(&buf.0[..flen], flen + 8, &cap_wildcard_pku, 7, 500).unwrap_err(),
        HandoffErr::OutOfBounds
    );
    assert_eq!(
        validate_frame_for_pku(&buf.0[..flen], flen, &cap_wildcard_pku, 7, 500).unwrap_err(),
        HandoffErr::Wire(WireError::BufferTooSmall)
    );

    // Target PKU > 15 rejected with KeyOutOfRange.
    let mut buf16 = AlignedBuf([0u8; 256]);
    let flen16 = build_walk_read_clunk(&mut buf16.0, 42, 2, 16, "/gpu0/temp");
    assert_eq!(
        validate_frame_for_pku(&buf16.0[..flen16], 0, &cap_wildcard_pku, 16, 500).unwrap_err(),
        HandoffErr::KeyOutOfRange
    );

    // Rights::NONE rejected with PermissionDenied.
    let cap_no_rights = CapToken::mint(
        NodeId([1; 32]),
        NodeId([2; 32]),
        Rights::NONE,
        7,
        0,
        "/gpu0",
    )
    .unwrap();
    assert_eq!(
        validate_frame_for_pku(&buf.0[..flen], 0, &cap_no_rights, 7, u64::MAX).unwrap_err(),
        HandoffErr::Cap(CapError::PermissionDenied)
    );

    // PkuArenaRegistry edge cases: empty asset, u32::MAX arena_id, u32 offset+len overflow, forged epoch.
    let mut reg = PkuArenaRegistry::new();
    let empty_h = reg.register_asset(Vec::new(), 4).unwrap();
    assert_eq!(reg.resolve_slice(&empty_h, 4).unwrap(), &[]);

    let h = reg.register_asset(vec![0xABu8; 128], 4).unwrap();
    let overflow_h = ZeroCopyAssetHandle {
        offset: u32::MAX,
        len: 1,
        ..h
    };
    assert_eq!(
        reg.resolve_slice(&overflow_h, 4).unwrap_err(),
        HandoffErr::OutOfBounds
    );

    let unknown_arena = ZeroCopyAssetHandle {
        arena_id: u32::MAX,
        ..h
    };
    assert_eq!(
        reg.resolve_slice(&unknown_arena, 4).unwrap_err(),
        HandoffErr::OutOfBounds
    );
    reg.revoke_generation(u32::MAX); // Must not panic.

    reg.revoke_epoch();
    let forged_epoch = ZeroCopyAssetHandle {
        generation: h.generation + 1,
        ..h
    };
    assert_eq!(
        reg.resolve_slice(&forged_epoch, 4).unwrap_err(),
        HandoffErr::GenerationRevoked
    );
}

#[test]
fn challenger_session_cache_collisions_relative_fids_and_deep_compound_walks() {
    let sk = SigningKey::from_bytes(&[0x44u8; 32]);
    let issuer = NodeId::from_verifying_key(&sk.verifying_key());
    let mut cap_gpu =
        CapToken::mint(issuer, NodeId([0x55; 32]), Rights::READ, 5, 5_000, "/gpu0").unwrap();
    cap_gpu.sign(&sk);

    let mut session = X9FastSession::new_verified(cap_gpu, setup_ns()).unwrap();
    let mut req = AlignedBuf([0u8; 4096]);
    let mut resp = [0u8; 4096];

    // 1. Direct-mapped CapCacheEntry collision: session_id=1 and session_id=65 map to slot 1.
    let sid1 = 1u64;
    let sid2 = 65u64;
    let len1 = build_walk_read_clunk(&mut req.0, sid1, 1, 5, "/gpu0/temp");
    session
        .dispatch_zero_copy(&req.0[..len1], &mut resp, 5, 1_000)
        .unwrap();
    assert_eq!(session.cached_cap(sid1).unwrap().session_id, sid1);
    assert!(session.cached_cap(sid2).is_none());

    // Colliding sid2 overwrites slot 1 cleanly and still enforces prefix confinement.
    let len2_bad = build_walk_read_clunk(&mut req.0, sid2, 1, 5, "/wallet/keys");
    assert_eq!(
        session
            .dispatch_zero_copy(&req.0[..len2_bad], &mut resp, 5, 1_000)
            .unwrap_err(),
        HandoffErr::Cap(CapError::PathEscape)
    );
    let len2_ok = build_walk_read_clunk(&mut req.0, sid2, 2, 5, "/gpu0/temp");
    session
        .dispatch_zero_copy(&req.0[..len2_ok], &mut resp, 5, 1_000)
        .unwrap();
    assert_eq!(session.cached_cap(sid2).unwrap().session_id, sid2);
    assert!(session.cached_cap(sid1).is_none());

    // 2. Relative path on non-zero fid across frames & clunk invalidation in same frame.
    let mut w_open = FrameWriter::new(&mut req.0, sid1, 2, 5, flags::PKU_HANDOFF).unwrap();
    w_open
        .push_op(
            Opcode::Walk,
            0,
            Status::Ok,
            &encode_walk(10, "/gpu0/metrics"),
        )
        .unwrap();
    let open_len = w_open.finish().unwrap();
    session
        .dispatch_zero_copy(&req.0[..open_len], &mut resp, 5, 1_000)
        .unwrap();

    // Relative walk with ".." from non-zero fid=10 must be rejected.
    let mut w_rel_esc = FrameWriter::new(&mut req.0, sid1, 3, 5, flags::PKU_HANDOFF).unwrap();
    w_rel_esc
        .push_op(
            Opcode::Walk,
            10,
            Status::Ok,
            &encode_walk(11, "../wallet/keys"),
        )
        .unwrap();
    let rel_esc_len = w_rel_esc.finish().unwrap();
    assert_eq!(
        session
            .dispatch_zero_copy(&req.0[..rel_esc_len], &mut resp, 5, 1_000)
            .unwrap_err(),
        HandoffErr::Cap(CapError::PathEscape)
    );

    // Valid relative walk from fid=10 followed by Clunk(10) and reuse of clunked fid=10 in same frame.
    let mut w_clunk_reuse = FrameWriter::new(&mut req.0, sid1, 4, 5, flags::PKU_HANDOFF).unwrap();
    w_clunk_reuse
        .push_op(Opcode::Walk, 10, Status::Ok, &encode_walk(12, "power"))
        .unwrap()
        .push_op(Opcode::Read, 12, Status::Ok, &encode_read(0, 32))
        .unwrap()
        .push_op(Opcode::Clunk, 10, Status::Ok, &[])
        .unwrap()
        .push_op(Opcode::Walk, 10, Status::Ok, &encode_walk(13, "fan"))
        .unwrap();
    let clunk_reuse_len = w_clunk_reuse.finish().unwrap();
    let cr_rlen = session
        .dispatch_zero_copy(&req.0[..clunk_reuse_len], &mut resp, 5, 1_000)
        .unwrap();
    let cr_view = FrameView::parse_and_validate(&resp[..cr_rlen]).unwrap();
    let cr_ops: Vec<_> = cr_view.ops().collect();
    assert_eq!(Status::from_u16(cr_ops[0].header.status), Status::Ok);
    assert_eq!(cr_ops[1].body, b"310W");
    assert_eq!(Status::from_u16(cr_ops[2].header.status), Status::Ok);
    assert_eq!(
        Status::from_u16(cr_ops[3].header.status),
        Status::InvalidFid
    );

    // 3. Exceeding MAX_PENDING_FIDS (32) in one frame and MAX_TRACKED_FIDS (64) across frames.
    let mut w_many = FrameWriter::new(&mut req.0, sid1, 5, 5, flags::PKU_HANDOFF).unwrap();
    for fid in 100..170u32 {
        w_many
            .push_op(
                Opcode::Walk,
                0,
                Status::Ok,
                &encode_walk(fid, "/gpu0/metrics"),
            )
            .unwrap();
    }
    let many_len = w_many.finish().unwrap();
    session
        .dispatch_zero_copy(&req.0[..many_len], &mut resp, 5, 1_000)
        .unwrap();

    // Relative walk on fid=169 (beyond 64 tracked slots) still enforces cap confinement.
    let mut w_fid169 = FrameWriter::new(&mut req.0, sid1, 6, 5, flags::PKU_HANDOFF).unwrap();
    w_fid169
        .push_op(Opcode::Walk, 169, Status::Ok, &encode_walk(170, "fan"))
        .unwrap()
        .push_op(Opcode::Read, 170, Status::Ok, &encode_read(0, 16))
        .unwrap();
    let fid169_len = w_fid169.finish().unwrap();
    let r169 = session
        .dispatch_zero_copy(&req.0[..fid169_len], &mut resp, 5, 1_000)
        .unwrap();
    let v169 = FrameView::parse_and_validate(&resp[..r169]).unwrap();
    assert_eq!(v169.ops().nth(1).unwrap().body, b"42%");

    // 4. Path exceeding MAX_TRACKED_PATH_LEN (256) returns OutOfBounds cleanly (no panic).
    let long_path = format!("/gpu0/{}", "a".repeat(260));
    let mut w_long = FrameWriter::new(&mut req.0, sid1, 7, 5, flags::PKU_HANDOFF).unwrap();
    w_long
        .push_op(Opcode::Walk, 0, Status::Ok, &encode_walk(200, &long_path))
        .unwrap();
    let long_len = w_long.finish().unwrap();
    assert_eq!(
        session
            .dispatch_zero_copy(&req.0[..long_len], &mut resp, 5, 1_000)
            .unwrap_err(),
        HandoffErr::OutOfBounds
    );

    // 5. Failed Attach (unsigned token) preserves existing /gpu0 cap and fid table.
    let unsigned_ui =
        CapToken::mint(issuer, NodeId([0x55; 32]), Rights::READ, 5, 5_000, "/ui").unwrap();
    let mut attach_body = [0u8; CAP_TOKEN_LEN];
    AttachReq {
        token_bytes: &unsigned_ui.to_bytes(),
    }
    .encode(&mut attach_body)
    .unwrap();
    let mut w_bad_attach = FrameWriter::new(&mut req.0, sid1, 8, 5, flags::PKU_HANDOFF).unwrap();
    w_bad_attach
        .push_op(Opcode::Attach, 0, Status::Ok, &attach_body)
        .unwrap()
        .push_op(Opcode::Read, 170, Status::Ok, &encode_read(0, 16))
        .unwrap();
    let bad_attach_len = w_bad_attach.finish().unwrap();
    let rba = session
        .dispatch_zero_copy(&req.0[..bad_attach_len], &mut resp, 5, 1_000)
        .unwrap();
    let vba = FrameView::parse_and_validate(&resp[..rba]).unwrap();
    let ops_ba: Vec<_> = vba.ops().collect();
    assert_eq!(
        Status::from_u16(ops_ba[0].header.status),
        Status::PermissionDenied
    );
    assert_eq!(session.cap().prefix_str(), "/gpu0");
    assert_eq!(ops_ba[1].body, b"42%");

    // 6. Compound [Walk("/wallet/keys"), Attach(signed_ui)] must block Walk against old /gpu0 cap.
    let mut signed_ui = unsigned_ui;
    signed_ui.sign(&sk);
    AttachReq {
        token_bytes: &signed_ui.to_bytes(),
    }
    .encode(&mut attach_body)
    .unwrap();
    let mut w_sneaky = FrameWriter::new(&mut req.0, sid1, 9, 5, flags::PKU_HANDOFF).unwrap();
    w_sneaky
        .push_op(
            Opcode::Walk,
            0,
            Status::Ok,
            &encode_walk(201, "/wallet/keys"),
        )
        .unwrap()
        .push_op(Opcode::Attach, 0, Status::Ok, &attach_body)
        .unwrap();
    let sneaky_len = w_sneaky.finish().unwrap();
    let rsneaky = session
        .dispatch_zero_copy(&req.0[..sneaky_len], &mut resp, 5, 1_000)
        .unwrap();
    let vsneaky = FrameView::parse_and_validate(&resp[..rsneaky]).unwrap();
    let ops_sneaky: Vec<_> = vsneaky.ops().collect();
    assert_eq!(
        Status::from_u16(ops_sneaky[0].header.status),
        Status::PermissionDenied
    );
    assert_eq!(Status::from_u16(ops_sneaky[1].header.status), Status::Ok);
    assert_eq!(session.cap().prefix_str(), "/ui");
}

#[test]
fn challenger_dispatch_ring_batch_stride_overflow_and_partial_batch_error() {
    let cap = CapToken::mint(
        NodeId([1; 32]),
        NodeId([2; 32]),
        Rights::READ,
        4,
        0,
        "/gpu0",
    )
    .unwrap();
    let mut session = X9FastSession::new(cap, setup_ns());

    let mut req_arena = AlignedBuf([0u8; RING_SLOTS * 128]);
    let mut resp_arena = AlignedBuf([0u8; RING_SLOTS * 64]);
    let rx_ring = Sxp9Ring::new(req_arena.0.len());
    let tx_ring = Sxp9Ring::new(resp_arena.0.len());

    // Huge resp_stride that would overflow RING_SLOTS * resp_stride -> InvalidStride (no panic).
    assert_eq!(
        session
            .dispatch_ring_batch(
                &req_arena.0,
                &mut resp_arena.0,
                usize::MAX / 2,
                &rx_ring,
                &tx_ring,
                4,
                0
            )
            .unwrap_err(),
        HandoffErr::InvalidStride
    );

    // Exact minimum valid stride = 64 works for a 48-byte single-op Clunk response!
    let mut w_clunk =
        FrameWriter::new(&mut req_arena.0[0..128], 1, 1, 4, flags::PKU_HANDOFF).unwrap();
    w_clunk.push_op(Opcode::Clunk, 99, Status::Ok, &[]).unwrap();
    let clunk_len = w_clunk.finish().unwrap();

    // Item 0: valid; Item 1: wrong PKU domain -> Item 0 must be flushed to tx_ring before Err!
    rx_ring
        .push_batch(&[
            ShmSlotDesc {
                seq: 1,
                epoch: 1,
                offset: 0,
                len: clunk_len as u32,
                pku_domain: 4,
                flags: 0,
            },
            ShmSlotDesc {
                seq: 2,
                epoch: 1,
                offset: 128,
                len: clunk_len as u32,
                pku_domain: 9,
                flags: 0,
            },
        ])
        .unwrap();

    assert_eq!(
        session
            .dispatch_ring_batch(
                &req_arena.0,
                &mut resp_arena.0,
                64,
                &rx_ring,
                &tx_ring,
                4,
                0
            )
            .unwrap_err(),
        HandoffErr::PkuMismatch {
            expected: 4,
            got: 9
        }
    );
    assert_eq!(tx_ring.len(), 1);
    let rdesc = tx_ring.pop().unwrap();
    assert_eq!(rdesc.seq, 1);
    assert_eq!(rdesc.len, 48);
    let rview = FrameView::parse_and_validate(
        &resp_arena.0[rdesc.offset as usize..(rdesc.offset + rdesc.len) as usize],
    )
    .unwrap();
    assert_eq!(
        Status::from_u16(rview.ops().next().unwrap().header.status),
        Status::Ok
    );
}

#[test]
fn challenger_http_baseline_malformed_requests_split_writes_and_404() {
    let telemetry = br#"{"ok":true}"#.to_vec();
    let telemetry_etag_hex = encode_hex(blake3::hash(&telemetry).as_bytes());
    let server = HttpBaselineServer::start(
        telemetry.clone(),
        vec![0x11; 1024],
        *blake3::hash(&[0x11; 1024]).as_bytes(),
        br#"{"seq":0}"#.to_vec(),
    )
    .unwrap();
    let addr = server.addr();

    // 1. Malformed / invalid UTF-8 / absurd Content-Length connections must not crash server.
    for payload in [
        &b"GARBAGE\r\n\r\n"[..],
        &b"GET\r\n\r\n"[..],
        &b"\xff\xfe\xfd\r\n\r\n"[..],
        &b"POST /state HTTP/1.1\r\nContent-Length: 9999999999\r\n\r\n"[..],
        &b"POST /state HTTP/1.1\r\nContent-Length: 100\r\n\r\nshort"[..],
    ] {
        let mut s = TcpStream::connect(addr).unwrap();
        let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
        let _ = s.write_all(payload);
        let _ = s.shutdown(std::net::Shutdown::Write);
        let mut sink = [0u8; 64];
        let _ = s.read(&mut sink);
    }

    // 2. Partial split writes on POST /state (1 byte per write) + keep-alive 404 + ETag "*" & weak raw W/"...".
    {
        let mut raw_stream = TcpStream::connect(addr).unwrap();
        raw_stream.set_nodelay(true).unwrap();
        let body = br#"{"seq":42}"#;
        let mut full = format_http_post_request("/state", &addr.to_string(), body);
        for b in full.chunks(1) {
            raw_stream.write_all(b).unwrap();
        }
        let mut resp = Vec::new();
        // Keep-alive stays open until we send Connection: close or drop, so send a close GET after POST.
        let close_get = format!("GET /state HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        raw_stream.write_all(close_get.as_bytes()).unwrap();
        let _ = &mut full;
        raw_stream.read_to_end(&mut resp).unwrap();
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(resp_str.starts_with("HTTP/1.1 200 OK"));
        assert!(resp_str.ends_with(r#"{"seq":42}"#));
    }

    let mut client = HttpKeepAliveClient::connect(addr).unwrap();
    let (st_404, body_404) = client.get("/does/not/exist", None).unwrap();
    assert_eq!(st_404, 404);
    assert!(body_404.is_empty());

    let (st_star, _) = client.get("/telemetry/summary", Some("*")).unwrap();
    assert_eq!(st_star, 304);

    // Raw HTTP wire request with weak ETag W/"blake3:<hex>".
    {
        let mut raw_stream = TcpStream::connect(addr).unwrap();
        let req = format!(
            "GET /telemetry/summary HTTP/1.1\r\nHost: {addr}\r\nIf-None-Match: W/\"blake3:{telemetry_etag_hex}\"\r\nConnection: close\r\n\r\n"
        );
        raw_stream.write_all(req.as_bytes()).unwrap();
        let mut resp = Vec::new();
        raw_stream.read_to_end(&mut resp).unwrap();
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(resp_str.starts_with("HTTP/1.1 304 Not Modified"));
    }

    // Exercise post_state & format helpers cleanly.
    let (st_post, post_echo) = client.post_state("/state", br#"{"seq":43}"#).unwrap();
    assert_eq!(st_post, 200);
    assert_eq!(post_echo, br#"{"seq":43}"#);

    let (st_state, got_state) = client.get("/state", None).unwrap();
    assert_eq!(st_state, 200);
    assert_eq!(got_state, br#"{"seq":43}"#);

    let sample_get = format_http_get_request("/telemetry/summary", "127.0.0.1");
    assert_eq!(
        parse_http_request_line(&sample_get),
        Some(("GET", "/telemetry/summary"))
    );
    assert!(
        !format_http_200_response("application/json", &telemetry_etag_hex, &telemetry).is_empty()
    );
    assert!(!format_http_304_response(&telemetry_etag_hex).is_empty());

    drop(client);
    server.shutdown();
}
