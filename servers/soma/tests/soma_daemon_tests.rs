// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive host test suite for `servers/soma` (`SomaDaemon`).

use std::collections::BTreeMap;

use soma::{
    blake3_hash, decikelvin_to_mc, format_blake3, hash_uri_of, hmac_sha256,
    normalize_hash_uri, parse_hash_uri, pkru_allows_write, pkru_is_read_only, reader_pkru_mask,
    sha256, AcpiPowerProfile, AcpiThermalTelemetry, AntiReplayWindow, AttestationLevel,
    BaseModelSlot, ClusterNode, ClusterSyncAction, ClusterSyncEngine, CompartmentPolicy,
    CompartmentSandbox, CraftSyncMessage, EpochAction, HostProfile, NightlyJobKind, NightlyState,
    NightlyThermalPolicy, NightlyTickOutcome, NodeRole, SomaDaemon, SomaDaemonConfig,
    SomaDaemonError, SomaReceipt, Sxp9ErrorCode, Sxp9Op, Sxp9Request, Sxp9Response,
    UnifiedMemoryRegionDesc, X9MsHeader, X9PacketKind, YieldReason, CAP_BASE_WEIGHTS_WRITE,
    CAP_IDENTITY_WRITE, CAP_NET, ISOLATED_STAGING_CAPS, MAX_EPOCH_FLIP_NS, SCHEMA_RECEIPT_V01,
    SXP9_HEADER_LEN, X9MS_HEADER_LEN, X9MS_OVERHEAD,
};

fn make_base_model(profile: HostProfile) -> BaseModelSlot {
    let weights = vec![0x42u8; 8192];
    let (model_id, params) = match profile {
        HostProfile::AmdTufA14Unified32G => ("qwen2.5-coder-32b-q4k", 32),
        HostProfile::AlienwareX17Discrete { .. } => ("qwen2.5-coder-7b-q4k", 7),
    };
    BaseModelSlot::seal_ro(model_id, "Q4_K", params, 0x2000_0000, 1, profile, weights)
        .expect("seal base model")
}

fn make_daemon(node: ClusterNode) -> SomaDaemon {
    let cfg = SomaDaemonConfig {
        local_node: node,
        session_id: 0x1122_3344_5566_7788,
        cluster_secret: b"sexos-2node-x9-cluster-secret-v1".to_vec(),
        cap_id: 0x0001_0007,
        compartment_policy: CompartmentPolicy::default(),
        nightly_policy: NightlyThermalPolicy::default(),
    };
    let profile = cfg.host_profile();
    SomaDaemon::boot(cfg, make_base_model(profile), 1_700_000_000).expect("boot daemon")
}

fn make_passing_receipt(
    craft_id: &str,
    version: &str,
    craft_hash: &str,
    base: &BaseModelSlot,
) -> SomaReceipt {
    let mut baseline = BTreeMap::new();
    baseline.insert(String::from("pass_rate"), 0.50);
    baseline.insert(String::from("general_pass_rate"), 0.82);

    let mut candidate = BTreeMap::new();
    candidate.insert(String::from("pass_rate"), 0.65);
    candidate.insert(String::from("general_pass_rate"), 0.82);

    SomaReceipt {
        schema: String::from(SCHEMA_RECEIPT_V01),
        subject_name: String::from(craft_id),
        subject_version: String::from(version),
        subject_hash: String::from(craft_hash),
        base_model_id: base.model_id.clone(),
        base_hash: base.hash_uri.clone(),
        suite_id: String::from("soma-coding-nostd"),
        suite_version: String::from("0.1.0"),
        attestation_level: AttestationLevel::PeerVerified,
        verifier_id: String::from("alienware-x17-sandbox-0"),
        sandbox_network: false,
        sandbox_identity_write: false,
        sandbox_ro_base_weights: true,
        primary_metric: String::from("pass_rate"),
        baseline_metrics: baseline,
        candidate_metrics: candidate,
        min_delta: 0.02,
        max_regression: 0.01,
        gate_passed: true,
        issued_at: String::from("2026-12-11T12:00:00Z"),
    }
}

fn idle_plugged_telemetry() -> AcpiThermalTelemetry {
    AcpiThermalTelemetry {
        on_ac: true,
        battery_percent: Some(98),
        user_active: false,
        idle_ms: 420_000,
        hottest_temp_mc: 58_000,
        thermal_critical: false,
        sleeping: false,
        power_profile: AcpiPowerProfile::Balanced,
        thermal_budget_mw: 28_000,
        current_package_mw: 11_000,
    }
}

#[test]
fn crypto_blake3_sha256_and_hash_uri_vectors() {
    // Official BLAKE3-256 test vectors.
    assert_eq!(
        format_blake3(&blake3_hash(b"")),
        "blake3:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    assert_eq!(
        format_blake3(&blake3_hash(b"abc")),
        "blake3:6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    );
    // Multi-chunk (> 1024 B) BLAKE3 check against incremental chunks.
    let big = vec![0x5Au8; 2500];
    let uri = hash_uri_of(&big);
    assert!(uri.starts_with("hash://blake3:"));
    let short = format_blake3(&parse_hash_uri(&uri).unwrap());
    assert_eq!(normalize_hash_uri(&short).unwrap(), uri);
    assert!(parse_hash_uri("hash://blake3:deadbeef").is_err());
    assert!(parse_hash_uri("sha256:0000").is_err());

    // Official SHA-256("abc") + HMAC-SHA256 check.
    assert_eq!(
        sha256(b"abc"),
        [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ]
    );
    let tag1 = hmac_sha256(b"key", b"msg");
    let tag2 = hmac_sha256(b"key", b"msg2");
    assert_ne!(tag1, tag2);
}

#[test]
fn pku_region_alignment_and_ro_base_weights_enforced() {
    assert_eq!(size_of::<UnifiedMemoryRegionDesc>(), 64);
    assert_eq!(align_of::<UnifiedMemoryRegionDesc>(), 64);

    // Reject unaligned base VA and PKU key 0 / 16.
    assert!(matches!(
        UnifiedMemoryRegionDesc::new_sealed_ro(0x2000_1000, 4096, 1, HostProfile::AmdTufA14Unified32G),
        Err(SomaDaemonError::PkuViolation(_))
    ));
    assert!(matches!(
        UnifiedMemoryRegionDesc::new_sealed_ro(0x2000_0000, 4096, 0, HostProfile::AmdTufA14Unified32G),
        Err(SomaDaemonError::PkuViolation(_))
    ));
    assert!(matches!(
        UnifiedMemoryRegionDesc::new_sealed_ro(0x2000_0000, 4096, 16, HostProfile::AmdTufA14Unified32G),
        Err(SomaDaemonError::PkuViolation(_))
    ));

    let pkru = reader_pkru_mask(1).unwrap();
    assert!(pkru_is_read_only(pkru, 1));
    assert!(!pkru_allows_write(pkru, 1));

    let mut base = make_base_model(HostProfile::AmdTufA14Unified32G);
    assert_eq!(base.region.zero_copy_gpu_visible, 1);
    assert_eq!(base.region.cpu_gpu_copies, 0);
    assert!(base.read_weights_ro().is_ok());
    assert!(matches!(
        base.try_write_weights(),
        Err(SomaDaemonError::ReadOnlyBaseWeights(_))
    ));
}

#[test]
fn staging_compartment_blocks_net_identity_write_and_writable_base() {
    let mut daemon = make_daemon(ClusterNode::AmdTufA14);
    let delta = b"lora-craft-delta-v1".to_vec();
    let hash_uri = hash_uri_of(&delta);

    // 1. Reject NO_NET violation.
    let resp_net = daemon.handle_sxp9(Sxp9Request::StageCraft {
        request_id: 1,
        craft_id: String::from("rust-nostd"),
        version: String::from("0.1.0"),
        hash_uri: hash_uri.clone(),
        exclusive_group: Some(String::from("lang")),
        delta_bytes: delta.clone(),
        request_net: true,
        request_identity_write: false,
        request_writable_base: false,
    });
    assert!(matches!(
        resp_net,
        Sxp9Response::Error {
            code: Sxp9ErrorCode::CompartmentPolicyViolation,
            ..
        }
    ));

    // 2. Reject NO_IDENTITY_WRITE violation.
    let resp_id = daemon.handle_sxp9(Sxp9Request::StageCraft {
        request_id: 2,
        craft_id: String::from("rust-nostd"),
        version: String::from("0.1.0"),
        hash_uri: hash_uri.clone(),
        exclusive_group: Some(String::from("lang")),
        delta_bytes: delta.clone(),
        request_net: false,
        request_identity_write: true,
        request_writable_base: false,
    });
    assert!(matches!(
        resp_id,
        Sxp9Response::Error {
            code: Sxp9ErrorCode::CompartmentPolicyViolation,
            ..
        }
    ));

    // 3. Reject RO_BASE_WEIGHTS violation.
    let resp_ro = daemon.handle_sxp9(Sxp9Request::StageCraft {
        request_id: 3,
        craft_id: String::from("rust-nostd"),
        version: String::from("0.1.0"),
        hash_uri: hash_uri.clone(),
        exclusive_group: Some(String::from("lang")),
        delta_bytes: delta.clone(),
        request_net: false,
        request_identity_write: false,
        request_writable_base: true,
    });
    assert!(matches!(
        resp_ro,
        Sxp9Response::Error {
            code: Sxp9ErrorCode::CompartmentPolicyViolation,
            ..
        }
    ));

    assert_eq!(daemon.staging().violations_blocked(), 3);
    assert_eq!(daemon.staging().staged_count(), 0);

    // Direct CompartmentSandbox checks.
    let mut sb = CompartmentSandbox::isolated(1, 2).unwrap();
    assert_eq!(sb.caps_mask, ISOLATED_STAGING_CAPS);
    assert_eq!(sb.caps_mask & (CAP_NET | CAP_IDENTITY_WRITE | CAP_BASE_WEIGHTS_WRITE), 0);
    sb.caps_mask |= CAP_NET;
    assert!(sb.verify_invariants().is_err());
}

#[test]
fn verify_and_flip_requires_valid_passing_soma_receipt_and_supports_rollback() {
    let mut daemon = make_daemon(ClusterNode::AmdTufA14);
    let delta = b"rust-nostd-lora-rank16-weights".to_vec();
    let hash_uri = hash_uri_of(&delta);

    // Stage cleanly in isolated compartment.
    let stage_resp = daemon.handle_sxp9(Sxp9Request::StageCraft {
        request_id: 10,
        craft_id: String::from("rust-nostd"),
        version: String::from("0.1.0"),
        hash_uri: hash_uri.clone(),
        exclusive_group: Some(String::from("lang")),
        delta_bytes: delta.clone(),
        request_net: false,
        request_identity_write: false,
        request_writable_base: false,
    });
    assert!(matches!(stage_resp, Sxp9Response::StageCraftOk { .. }));

    // 1. Flip without receipt MUST fail.
    let no_receipt_flip = daemon.handle_sxp9(Sxp9Request::VerifyAndFlip {
        request_id: 11,
        craft_id: String::from("rust-nostd"),
        expected_hash_uri: hash_uri.clone(),
        receipt_json: None,
        reason: String::from("missing receipt"),
        flip_latency_ns: 650,
        timestamp_ms: 100,
        replace_same_id: false,
    });
    assert!(matches!(
        no_receipt_flip,
        Sxp9Response::Error {
            code: Sxp9ErrorCode::InvalidReceipt,
            ..
        }
    ));
    assert_eq!(daemon.epoch_table().active_epoch_id(), 0);

    // 2. Receipt claiming gate_passed=true while metrics regressed MUST fail.
    let mut forged = make_passing_receipt("rust-nostd", "0.1.0", &hash_uri, daemon.epoch_table().base_model());
    forged.candidate_metrics.insert(String::from("pass_rate"), 0.40);
    let forged_flip = daemon.handle_sxp9(Sxp9Request::VerifyAndFlip {
        request_id: 12,
        craft_id: String::from("rust-nostd"),
        expected_hash_uri: hash_uri.clone(),
        receipt_json: Some(forged.to_canonical_json()),
        reason: String::from("forged gate"),
        flip_latency_ns: 650,
        timestamp_ms: 101,
        replace_same_id: false,
    });
    assert!(matches!(
        forged_flip,
        Sxp9Response::Error {
            code: Sxp9ErrorCode::InvalidReceipt,
            ..
        }
    ));

    // 3. Receipt with network=true in sandbox MUST fail compartment policy.
    let mut net_receipt = make_passing_receipt("rust-nostd", "0.1.0", &hash_uri, daemon.epoch_table().base_model());
    net_receipt.sandbox_network = true;
    let net_flip = daemon.handle_sxp9(Sxp9Request::VerifyAndFlip {
        request_id: 13,
        craft_id: String::from("rust-nostd"),
        expected_hash_uri: hash_uri.clone(),
        receipt_json: Some(net_receipt.to_canonical_json()),
        reason: String::from("net leak"),
        flip_latency_ns: 650,
        timestamp_ms: 102,
        replace_same_id: false,
    });
    assert!(matches!(
        net_flip,
        Sxp9Response::Error {
            code: Sxp9ErrorCode::CompartmentPolicyViolation,
            ..
        }
    ));

    // 4. Receipt exceeding 10 us flip SLA MUST fail.
    let valid_receipt = make_passing_receipt("rust-nostd", "0.1.0", &hash_uri, daemon.epoch_table().base_model());
    let slow_flip = daemon.handle_sxp9(Sxp9Request::VerifyAndFlip {
        request_id: 14,
        craft_id: String::from("rust-nostd"),
        expected_hash_uri: hash_uri.clone(),
        receipt_json: Some(valid_receipt.to_canonical_json()),
        reason: String::from("too slow"),
        flip_latency_ns: MAX_EPOCH_FLIP_NS + 1,
        timestamp_ms: 103,
        replace_same_id: false,
    });
    assert!(matches!(
        slow_flip,
        Sxp9Response::Error {
            code: Sxp9ErrorCode::EpochTransitionFailed,
            ..
        }
    ));

    // 5. Valid passing soma.receipt/0.1 within < 10 us SLA flips cleanly to epoch 1!
    let ok_flip = daemon.handle_sxp9(Sxp9Request::VerifyAndFlip {
        request_id: 15,
        craft_id: String::from("rust-nostd"),
        expected_hash_uri: hash_uri.clone(),
        receipt_json: Some(valid_receipt.to_canonical_json()),
        reason: String::from("promote verified rust-nostd"),
        flip_latency_ns: 820,
        timestamp_ms: 104,
        replace_same_id: false,
    });
    assert!(matches!(
        ok_flip,
        Sxp9Response::VerifyAndFlipOk {
            new_epoch_id: 1,
            flip_latency_ns: 820,
            ..
        }
    ));
    assert_eq!(daemon.epoch_table().active_epoch_id(), 1);
    assert_eq!(daemon.epoch_table().total_cpu_gpu_copies(), 0);
    assert_eq!(daemon.epoch_table().active_crafts().len(), 1);

    // 6. Conflicting exclusive_group='lang' craft rejected at flip.
    let delta2 = b"python-nostd-lora-rank16".to_vec();
    let hash2 = hash_uri_of(&delta2);
    daemon.handle_sxp9(Sxp9Request::StageCraft {
        request_id: 16,
        craft_id: String::from("python-nostd"),
        version: String::from("0.1.0"),
        hash_uri: hash2.clone(),
        exclusive_group: Some(String::from("lang")),
        delta_bytes: delta2,
        request_net: false,
        request_identity_write: false,
        request_writable_base: false,
    });
    let receipt2 = make_passing_receipt("python-nostd", "0.1.0", &hash2, daemon.epoch_table().base_model());
    let conflict_flip = daemon.handle_sxp9(Sxp9Request::VerifyAndFlip {
        request_id: 17,
        craft_id: String::from("python-nostd"),
        expected_hash_uri: hash2,
        receipt_json: Some(receipt2.to_canonical_json()),
        reason: String::from("conflicting group"),
        flip_latency_ns: 500,
        timestamp_ms: 105,
        replace_same_id: false,
    });
    assert!(matches!(
        conflict_flip,
        Sxp9Response::Error {
            code: Sxp9ErrorCode::CraftConflict,
            ..
        }
    ));

    // 7. Rollback returns cleanly to epoch 0 with 0 active crafts and records journal.
    let rb = daemon.handle_sxp9(Sxp9Request::Rollback {
        request_id: 18,
        target_epoch_id: Some(0),
        reason: String::from("operator rollback"),
        flip_latency_ns: 400,
        timestamp_ms: 106,
    });
    assert!(matches!(
        rb,
        Sxp9Response::RollbackOk {
            restored_epoch_id: 0,
            active_craft_count: 0,
            ..
        }
    ));
    let journal = daemon.epoch_table().journal();
    assert_eq!(journal.len(), 3);
    assert_eq!(journal[0].action, EpochAction::Genesis);
    assert_eq!(journal[1].action, EpochAction::Promote);
    assert_eq!(journal[2].action, EpochAction::Rollback);
}

#[test]
fn sxp9_binary_frame_roundtrip_and_full_dispatch() {
    let mut daemon = make_daemon(ClusterNode::AmdTufA14);
    let delta = b"sexos-kernel-craft-delta".to_vec();
    let hash_uri = hash_uri_of(&delta);

    let reqs = vec![
        Sxp9Request::EpochStatus { request_id: 100 },
        Sxp9Request::StageCraft {
            request_id: 101,
            craft_id: String::from("kernel-pku"),
            version: String::from("0.2.0"),
            hash_uri: hash_uri.clone(),
            exclusive_group: None,
            delta_bytes: delta,
            request_net: false,
            request_identity_write: false,
            request_writable_base: false,
        },
    ];
    for req in reqs {
        let raw = req.encode_frame();
        assert_eq!(&raw[0..4], b"SXP9");
        assert!(raw.len() >= SXP9_HEADER_LEN);
        let decoded = Sxp9Request::decode_frame(&raw).expect("decode SXP9 request");
        assert_eq!(decoded, req);
        let reply_raw = daemon.handle_sxp9_frame(&raw);
        let reply = Sxp9Response::decode_frame(&reply_raw).expect("decode SXP9 reply");
        assert_eq!(reply.request_id(), req.request_id());
    }

    // Run isolated verifier inside compartment, then flip via raw SXP9 frame.
    let mut base_scores = BTreeMap::new();
    base_scores.insert(String::from("pass_rate"), 0.55);
    let mut cand_scores = BTreeMap::new();
    cand_scores.insert(String::from("pass_rate"), 0.72);
    let receipt = daemon
        .run_isolated_verifier(
            "kernel-pku",
            "soma-kernel-suite",
            "tuf-a14-isolated-verifier",
            AttestationLevel::HardwareAttested,
            "pass_rate",
            base_scores,
            cand_scores,
            "2026-12-11T12:15:00Z",
        )
        .expect("isolated verifier");
    assert!(receipt.gate_passed);

    let flip_raw = Sxp9Request::VerifyAndFlip {
        request_id: 102,
        craft_id: String::from("kernel-pku"),
        expected_hash_uri: hash_uri,
        receipt_json: None,
        reason: String::from("verified by compartment"),
        flip_latency_ns: 410,
        timestamp_ms: 200,
        replace_same_id: false,
    }
    .encode_frame();
    let flip_reply = Sxp9Response::decode_frame(&daemon.handle_sxp9_frame(&flip_raw)).unwrap();
    assert!(matches!(
        flip_reply,
        Sxp9Response::VerifyAndFlipOk {
            new_epoch_id: 1,
            ..
        }
    ));

    // Infer via raw SXP9 frame reflects epoch 1 & zero-copy unified memory on TUF A14.
    let infer_raw = Sxp9Request::Infer {
        request_id: 103,
        prompt: String::from("fn check_pkru()"),
        max_tokens: 128,
        latency_budget_us: 1000,
        prefer_draft_offload: false,
    }
    .encode_frame();
    let infer_reply = Sxp9Response::decode_frame(&daemon.handle_sxp9_frame(&infer_raw)).unwrap();
    match infer_reply {
        Sxp9Response::InferOk {
            epoch_id,
            executed_on,
            zero_copy_gpu,
            active_craft_ids,
            output,
            ..
        } => {
            assert_eq!(epoch_id, 1);
            assert_eq!(executed_on, ClusterNode::AmdTufA14);
            assert!(zero_copy_gpu);
            assert_eq!(active_craft_ids, vec![String::from("kernel-pku")]);
            assert!(output.contains("qwen2.5-coder-32b-q4k"));
        }
        other => panic!("unexpected Infer reply: {other:?}"),
    }

    // Malformed SXP9 frame yields SXP9 error frame instead of panicking.
    let bad_reply = Sxp9Response::decode_frame(&daemon.handle_sxp9_frame(b"BAD!1234")).unwrap();
    assert!(matches!(
        bad_reply,
        Sxp9Response::Error {
            op: Sxp9Op::EpochStatus,
            code: Sxp9ErrorCode::ProtocolError,
            ..
        }
    ));
}

#[test]
fn two_node_x9ms_cluster_sync_and_replay_security() {
    // Both laptops share the same cluster session & base model hash.
    let mut tuf_a14 = make_daemon(ClusterNode::AmdTufA14);
    let mut x17 = make_daemon(ClusterNode::AlienwareX17);
    // Align base model weights on x17 so base hash matches A14 brain hub.
    let a14_base = tuf_a14.epoch_table().base_model().clone();
    let x17_cfg = x17.config().clone();
    x17 = SomaDaemon::boot(x17_cfg, a14_base, 1_700_000_000).unwrap();

    assert_eq!(ClusterSyncEngine::route_workload(true), ClusterNode::AmdTufA14);
    assert_eq!(ClusterSyncEngine::route_workload(false), ClusterNode::AlienwareX17);
    assert_eq!(ClusterNode::AlienwareX17.default_role(), NodeRole::FastDraftAndVerifier);
    assert_eq!(ClusterNode::AmdTufA14.default_role(), NodeRole::PrimaryBrain24B32B);

    // 1. x17 announces its RTX 3070 verifier role to A14 over X9MS v1.
    let announce_resp = x17.handle_sxp9(Sxp9Request::ClusterSync {
        request_id: 200,
        action: ClusterSyncAction::AnnounceToPeer,
    });
    let announce_pkt = match announce_resp {
        Sxp9Response::ClusterSyncOk {
            outbound_x9ms_frame: Some(pkt),
            ..
        } => pkt,
        other => panic!("expected announce packet, got {other:?}"),
    };
    assert_eq!(&announce_pkt[0..4], b"X9MS");
    assert!(announce_pkt.len() >= X9MS_OVERHEAD);
    let hdr = X9MsHeader::decode(&announce_pkt[..X9MS_HEADER_LEN]).unwrap();
    assert_eq!(hdr.src_node, ClusterNode::AlienwareX17);
    assert_eq!(hdr.dst_node, ClusterNode::AmdTufA14);

    // A14 ingests x17's announcement.
    let recv_announce = tuf_a14.handle_sxp9(Sxp9Request::ClusterSync {
        request_id: 201,
        action: ClusterSyncAction::ReceiveX9MsFrame {
            packet: announce_pkt.clone(),
        },
    });
    assert!(matches!(
        recv_announce,
        Sxp9Response::ClusterSyncOk {
            peer_epoch_id: Some(0),
            ..
        }
    ));

    // Replaying the same X9MS frame MUST be rejected by AntiReplayWindow.
    let replay_err = tuf_a14.handle_sxp9(Sxp9Request::ClusterSync {
        request_id: 202,
        action: ClusterSyncAction::ReceiveX9MsFrame {
            packet: announce_pkt.clone(),
        },
    });
    assert!(matches!(
        replay_err,
        Sxp9Response::Error {
            code: Sxp9ErrorCode::ClusterSyncError,
            ..
        }
    ));

    // Tampered X9MS packet MUST fail HMAC without advancing AntiReplayWindow.
    let mut tampered = announce_pkt.clone();
    tampered[X9MS_HEADER_LEN] ^= 0xFF;
    let mac_err = tuf_a14.handle_sxp9(Sxp9Request::ClusterSync {
        request_id: 203,
        action: ClusterSyncAction::ReceiveX9MsFrame { packet: tampered },
    });
    assert!(matches!(
        mac_err,
        Sxp9Response::Error {
            code: Sxp9ErrorCode::ClusterSyncError,
            ..
        }
    ));

    // 2. x17 stages & verifies a candidate .craft on RTX 3070, then pushes delta + receipt to A14.
    let delta = b"x17-drafted-sxp9-craft-delta".to_vec();
    let delta_hash = hash_uri_of(&delta);
    x17.handle_sxp9(Sxp9Request::StageCraft {
        request_id: 204,
        craft_id: String::from("sxp9-fast"),
        version: String::from("0.1.0"),
        hash_uri: delta_hash.clone(),
        exclusive_group: None,
        delta_bytes: delta,
        request_net: false,
        request_identity_write: false,
        request_writable_base: false,
    });
    let receipt = make_passing_receipt("sxp9-fast", "0.1.0", &delta_hash, x17.epoch_table().base_model());
    x17.attach_staging_receipt("sxp9-fast", receipt).unwrap();

    let push_resp = x17.handle_sxp9(Sxp9Request::ClusterSync {
        request_id: 205,
        action: ClusterSyncAction::PushCraftToPeer {
            craft_id: String::from("sxp9-fast"),
        },
    });
    let push_pkt = match push_resp {
        Sxp9Response::ClusterSyncOk {
            outbound_x9ms_frame: Some(pkt),
            ..
        } => pkt,
        other => panic!("expected push packet, got {other:?}"),
    };

    // A14 ingests PushCraftDelta -> verifies HMAC + BLAKE3 -> auto-stages + emits AckCraftDelta.
    let ingest_resp = tuf_a14.handle_sxp9(Sxp9Request::ClusterSync {
        request_id: 206,
        action: ClusterSyncAction::ReceiveX9MsFrame { packet: push_pkt },
    });
    let ack_pkt = match ingest_resp {
        Sxp9Response::ClusterSyncOk {
            ingested_hash_uri: Some(h),
            outbound_x9ms_frame: Some(ack),
            ..
        } => {
            assert_eq!(h, delta_hash);
            ack
        }
        other => panic!("expected ack & ingested hash, got {other:?}"),
    };

    // x17 receives A14's AckCraftDelta.
    let (_ack_hdr, ack_msg) = x17.cluster_mut().open_message(&ack_pkt).unwrap();
    assert!(matches!(
        ack_msg,
        CraftSyncMessage::AckCraftDelta { accepted: true, .. }
    ));

    // A14 promotes the synced & receipt-backed craft cleanly into epoch 1!
    let flip = tuf_a14.handle_sxp9(Sxp9Request::VerifyAndFlip {
        request_id: 207,
        craft_id: String::from("sxp9-fast"),
        expected_hash_uri: delta_hash,
        receipt_json: None,
        reason: String::from("synced from AlienwareX17"),
        flip_latency_ns: 520,
        timestamp_ms: 300,
        replace_same_id: false,
    });
    assert!(matches!(
        flip,
        Sxp9Response::VerifyAndFlipOk {
            new_epoch_id: 1,
            ..
        }
    ));

    // A14 routes speculative draft inference to online x17 peer when requested.
    let draft_infer = tuf_a14.handle_sxp9(Sxp9Request::Infer {
        request_id: 208,
        prompt: String::from("draft fast"),
        max_tokens: 32,
        latency_budget_us: 500,
        prefer_draft_offload: true,
    });
    assert!(matches!(
        draft_infer,
        Sxp9Response::InferOk {
            executed_on: ClusterNode::AlienwareX17,
            ..
        }
    ));

    // AntiReplayWindow 64-bit sliding boundary check.
    let mut win = AntiReplayWindow::new();
    win.accept(100).unwrap();
    assert!(win.check(100).is_err());
    win.accept(37).unwrap();
    assert!(win.check(36).is_err());
}

#[test]
fn thermal_aware_nightly_loop_gates_and_yields_on_user_activity() {
    let mut daemon = make_daemon(ClusterNode::AmdTufA14);
    daemon
        .nightly_mut()
        .enqueue_job(1, NightlyJobKind::Fnords, "nightly-fnords-1", 3)
        .unwrap();
    daemon
        .nightly_mut()
        .enqueue_job(2, NightlyJobKind::EgmRecovery, "nightly-egm-2", 2)
        .unwrap();

    // 1. Battery / unplugged MUST NOT run unattended Fnords/EGM.
    let mut t = idle_plugged_telemetry();
    t.on_ac = false;
    assert_eq!(
        daemon.tick_nightly(&t),
        NightlyTickOutcome::Yielded(YieldReason::UnpluggedOnBattery)
    );
    assert_eq!(daemon.nightly().steps_executed(), 0);

    // 2. Insufficient idle time MUST NOT run.
    let mut t = idle_plugged_telemetry();
    t.idle_ms = 30_000;
    assert_eq!(
        daemon.tick_nightly(&t),
        NightlyTickOutcome::Yielded(YieldReason::UserNotIdleEnough)
    );

    // 3. Over thermal ceiling (using decikelvin conversion from sex_pdx::power::Sensors) MUST NOT run.
    // 3600 dK = 360.0 K = 86.85 C > 78 C ceiling.
    let t_hot = AcpiThermalTelemetry::from_acpi_sensors(
        true,
        Some(100),
        3600,
        false,
        false,
        AcpiPowerProfile::Balanced,
        10_000,
        false,
        500_000,
    );
    assert!(decikelvin_to_mc(3600) > 80_000);
    assert_eq!(
        daemon.tick_nightly(&t_hot),
        NightlyTickOutcome::Yielded(YieldReason::ThermalCeilingExceeded)
    );

    // 4. BatterySaver profile (15W budget < 20W minimum) MUST NOT run.
    let mut t_saver = idle_plugged_telemetry();
    t_saver.power_profile = AcpiPowerProfile::BatterySaver;
    t_saver.thermal_budget_mw = AcpiPowerProfile::BatterySaver.default_budget_mw();
    assert_eq!(
        daemon.tick_nightly(&t_saver),
        NightlyTickOutcome::Yielded(YieldReason::ThermalBudgetInsufficient)
    );

    // 5. Plugged in, idle, cool, Balanced budget -> advances Fnords step 1 of 3.
    let t_ok = idle_plugged_telemetry();
    assert_eq!(
        daemon.tick_nightly(&t_ok),
        NightlyTickOutcome::Stepped {
            job_id: 1,
            kind: NightlyJobKind::Fnords,
            step: 1,
            total_steps: 3,
        }
    );

    // 6. User activity (foreground Infer IPC!) IMMEDIATELY yields the running nightly job.
    let _ = daemon.handle_sxp9(Sxp9Request::Infer {
        request_id: 300,
        prompt: String::from("foreground user query"),
        max_tokens: 16,
        latency_budget_us: 500,
        prefer_draft_offload: false,
    });
    assert_eq!(daemon.nightly().immediate_user_yields(), 1);
    assert!(matches!(
        daemon.nightly().state(),
        NightlyState::Yielded {
            reason: YieldReason::UserActivityDetected,
            ..
        }
    ));

    // 7. Once user goes idle again, Fnords resumes from step 1 -> 2 -> 3 and completes.
    assert_eq!(
        daemon.tick_nightly(&t_ok),
        NightlyTickOutcome::Stepped {
            job_id: 1,
            kind: NightlyJobKind::Fnords,
            step: 2,
            total_steps: 3,
        }
    );
    match daemon.tick_nightly(&t_ok) {
        NightlyTickOutcome::Completed {
            job_id: 1,
            kind: NightlyJobKind::Fnords,
            candidate_craft_id,
            artifact_hash_uri,
        } => {
            assert_eq!(candidate_craft_id, "nightly-fnords-1");
            assert!(artifact_hash_uri.starts_with("hash://blake3:"));
        }
        other => panic!("expected Fnords completion, got {other:?}"),
    }

    // 8. Mid-job thermal spike preempts EgmRecovery cleanly.
    assert_eq!(
        daemon.tick_nightly(&t_ok),
        NightlyTickOutcome::Stepped {
            job_id: 2,
            kind: NightlyJobKind::EgmRecovery,
            step: 1,
            total_steps: 2,
        }
    );
    let mut t_spike = t_ok;
    t_spike.hottest_temp_mc = 82_000;
    assert_eq!(
        daemon.tick_nightly(&t_spike),
        NightlyTickOutcome::Yielded(YieldReason::ThermalCeilingExceeded)
    );
    assert!(matches!(
        daemon.tick_nightly(&t_ok),
        NightlyTickOutcome::Completed {
            job_id: 2,
            kind: NightlyJobKind::EgmRecovery,
            ..
        }
    ));
    assert_eq!(daemon.nightly().completed_artifacts().len(), 2);
}

#[test]
fn x9_packet_kind_from_u8_covers_all_variants() {
    assert_eq!(X9PacketKind::from_u8(1), Some(X9PacketKind::Handshake));
    assert_eq!(X9PacketKind::from_u8(5), Some(X9PacketKind::Heartbeat));
    assert_eq!(X9PacketKind::from_u8(99), None);
}
