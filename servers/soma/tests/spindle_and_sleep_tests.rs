// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for M6-C:
//! - Spindle `SXP9` (`0x534D`) CRC32-IEEE wire bridge (`spindle_bridge`)
//! - Live `WoodshopRouter` + `HandbookStore` + `HolographicEngramBank` + `SpectralCraftBank` + `Stratum0Jepa` `Infer`
//! - Real `soma sleep` consolidation pipeline (`sleep_consolidation`)

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use soma::crypto::{blake3_hash, format_hash_uri};
use soma::{
    crc32_ieee, AttestationLevel, BaseModelSlot, ClusterNode, CompartmentPolicy,
    CompartmentSandbox, HostProfile, HomeostasisAction, NightlyThermalPolicy, ProofCertificate,
    SleepEpisode, SomaDaemon, SomaDaemonConfig, SpindleControlRequest, SpindleControlResponse,
    SpindleResponsePayload, SpindleSomaOp, SpindleWireError, Sxp9ErrorCode, Sxp9Request,
    Sxp9Response, D_A, D_Z, SLEEP_CERT_DOMAIN, SLEEP_VERIFIED_FLAG, SPINDLE_SXP9_MAGIC,
    SPINDLE_SXP9_VERSION, SXP9_CHANNEL_SOMA,
};

fn boot_test_daemon() -> SomaDaemon {
    let cfg = SomaDaemonConfig {
        local_node: ClusterNode::AmdTufA14,
        session_id: 42,
        cluster_secret: vec![0x3C; 32],
        cap_id: 0x0002_0001,
        compartment_policy: CompartmentPolicy::default(),
        nightly_policy: NightlyThermalPolicy::default(),
    };
    let base = BaseModelSlot::seal_ro(
        "qwen2.5-coder-32b-q4k",
        "Q4_K",
        32,
        0x2000_0000,
        1,
        HostProfile::AmdTufA14Unified32G,
        vec![0x11; 4096],
    )
    .expect("seal base model");
    SomaDaemon::boot(cfg, base, 1_765_432_000_000).expect("boot daemon")
}

fn stage_craft(daemon: &mut SomaDaemon, craft_id: &str, attach_pass_receipt: bool) -> String {
    let delta = vec![0x42u8; 512];
    let hash_uri = format_hash_uri(&blake3_hash(&delta));
    let base_pku = daemon.epoch_table().base_model().region.pku_key;
    let (va, pku) = daemon.epoch_table_mut().alloc_craft_slot_layout(delta.len());
    let sandbox = CompartmentSandbox::isolated(base_pku, pku).expect("isolated sandbox");
    let base_model = daemon.epoch_table().base_model().clone();
    let profile = daemon.config().host_profile();
    daemon
        .staging_mut()
        .stage_candidate(
            &base_model,
            String::from(craft_id),
            String::from("1.0.0"),
            &hash_uri,
            None,
            delta,
            va,
            pku,
            profile,
            sandbox,
        )
        .expect("stage craft");

    if attach_pass_receipt {
        let mut baseline = BTreeMap::new();
        baseline.insert(String::from("pass_rate"), 0.70);
        let mut candidate = BTreeMap::new();
        candidate.insert(String::from("pass_rate"), 0.92);
        daemon
            .run_isolated_verifier(
                craft_id,
                "suite-m6c",
                "verifier-m6c",
                AttestationLevel::HardwareAttested,
                "pass_rate",
                baseline,
                candidate,
                "2026-12-25T19:54:00Z",
            )
            .expect("verify staged craft");
    }
    hash_uri
}

fn synth_spindle_req(request_id: u64, op: SpindleSomaOp) -> Vec<u8> {
    SpindleControlRequest {
        request_id,
        target: String::from("servers/soma"),
        endpoint: String::from("sxp9://localhost/servers/soma"),
        op,
    }
    .encode()
}

fn make_episode_dynamics(step: usize) -> ([f32; D_Z], [f32; D_A], [f32; D_Z]) {
    let t = (step as f32) * 0.37;
    let mut z_t = [0.0_f32; D_Z];
    let mut a_t = [0.0_f32; D_A];
    let mut z_next = [0.0_f32; D_Z];
    for i in 0..D_Z {
        z_t[i] = 0.5 * (t + (i as f32) * 0.25).sin();
    }
    for m in 0..D_A {
        a_t[m] = 0.6 * (t * 1.3 + (m as f32) * 0.45).cos();
    }
    for i in 0..D_Z {
        // Consistent smooth linear residual transition easily learned online.
        let drive = a_t[i % D_A] * 0.25 + z_t[(i + 1) % D_Z] * 0.15;
        z_next[i] = z_t[i] + drive;
    }
    (z_t, a_t, z_next)
}

#[test]
fn spindle_crc32_vector_and_envelope_byte_exact_layout() {
    // Canonical IEEE 802.3 CRC-32 check vector.
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    let req_bytes = synth_spindle_req(0x0102_0304_0506_0708, SpindleSomaOp::Rollback);
    assert_eq!(&req_bytes[0..4], &SPINDLE_SXP9_MAGIC);
    assert_eq!(
        u16::from_le_bytes([req_bytes[4], req_bytes[5]]),
        SPINDLE_SXP9_VERSION
    );
    assert_eq!(
        u16::from_le_bytes([req_bytes[6], req_bytes[7]]),
        SXP9_CHANNEL_SOMA
    );
    assert_eq!(
        u64::from_le_bytes(req_bytes[8..16].try_into().unwrap()),
        0x0102_0304_0506_0708
    );
    assert_eq!(req_bytes[16], 0x03); // Rollback opcode
    let body = &req_bytes[..req_bytes.len() - 4];
    let trailer_crc = u32::from_le_bytes(req_bytes[req_bytes.len() - 4..].try_into().unwrap());
    assert_eq!(trailer_crc, crc32_ieee(body));

    let decoded = SpindleControlRequest::decode(&req_bytes).expect("decode valid frame");
    assert_eq!(decoded.request_id, 0x0102_0304_0506_0708);
    assert_eq!(decoded.op, SpindleSomaOp::Rollback);
}

#[test]
fn spindle_bridge_rejects_corrupt_truncated_wrong_channel_and_bad_utf8_frames() {
    let mut daemon = boot_test_daemon();

    // 1. Every truncation from 0..21 bytes returns a valid CRC32-signed Error frame.
    for len in 0..21 {
        let zeros = vec![0u8; len];
        let raw = daemon.handle_spindle_frame(&zeros);
        let resp = SpindleControlResponse::decode(&raw).expect("valid error frame");
        assert!(matches!(
            resp.payload,
            SpindleResponsePayload::Error { code, .. } if code == Sxp9ErrorCode::ProtocolError as u16
        ));
    }

    // 2. Single-bit flip -> CRC32 mismatch error frame.
    let valid = synth_spindle_req(
        77,
        SpindleSomaOp::EpochStatus {
            include_epochs: false,
        },
    );
    let mut bad_crc = valid.clone();
    bad_crc[16] ^= 0x01;
    let resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&bad_crc))
        .expect("valid error frame");
    assert!(matches!(
        resp.payload,
        SpindleResponsePayload::Error { ref message, .. } if message.contains("CRC32")
    ));

    // 3. Valid CRC32 but wrong channel -> UnexpectedChannel error frame.
    let mut wrong_ch = valid.clone();
    let body_len = wrong_ch.len() - 4;
    wrong_ch[6..8].copy_from_slice(&0x1234u16.to_le_bytes());
    let new_crc = crc32_ieee(&wrong_ch[..body_len]);
    wrong_ch[body_len..].copy_from_slice(&new_crc.to_le_bytes());
    assert_eq!(
        SpindleControlRequest::decode(&wrong_ch).unwrap_err(),
        SpindleWireError::UnexpectedChannel(0x1234)
    );
    let resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&wrong_ch))
        .expect("valid error frame");
    assert!(matches!(
        resp.payload,
        SpindleResponsePayload::Error { ref message, .. } if message.contains("0x1234")
    ));

    // 4. Valid CRC32 with invalid UTF-8 string payload -> InvalidUtf8 error frame.
    let mut bad_utf8 = Vec::new();
    bad_utf8.extend_from_slice(&SPINDLE_SXP9_MAGIC);
    bad_utf8.extend_from_slice(&SPINDLE_SXP9_VERSION.to_le_bytes());
    bad_utf8.extend_from_slice(&SXP9_CHANNEL_SOMA.to_le_bytes());
    bad_utf8.extend_from_slice(&99u64.to_le_bytes());
    bad_utf8.push(0x03);
    bad_utf8.extend_from_slice(&2u32.to_le_bytes());
    bad_utf8.extend_from_slice(&[0xFF, 0xFE]); // invalid UTF-8 target
    bad_utf8.extend_from_slice(&0u32.to_le_bytes());
    let crc = crc32_ieee(&bad_utf8);
    bad_utf8.extend_from_slice(&crc.to_le_bytes());
    let resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&bad_utf8))
        .expect("valid error frame");
    assert_eq!(resp.request_id, 99);
    assert!(matches!(
        resp.payload,
        SpindleResponsePayload::Error { ref message, .. } if message.contains("UTF-8")
    ));

    // 5. Valid CRC32 with absurd u32::MAX string length -> TruncatedPayload (zero OOM/panic).
    let mut huge_len = Vec::new();
    huge_len.extend_from_slice(&SPINDLE_SXP9_MAGIC);
    huge_len.extend_from_slice(&SPINDLE_SXP9_VERSION.to_le_bytes());
    huge_len.extend_from_slice(&SXP9_CHANNEL_SOMA.to_le_bytes());
    huge_len.extend_from_slice(&123u64.to_le_bytes());
    huge_len.push(0x03);
    huge_len.extend_from_slice(&u32::MAX.to_le_bytes());
    huge_len.extend_from_slice(&0u32.to_le_bytes());
    let crc = crc32_ieee(&huge_len);
    huge_len.extend_from_slice(&crc.to_le_bytes());
    let resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&huge_len))
        .expect("valid error frame");
    assert_eq!(resp.request_id, 123);
    assert!(matches!(resp.payload, SpindleResponsePayload::Error { .. }));

    // 6. Valid CRC32 with trailing byte -> TrailingBytes error frame.
    let mut trailing = Vec::from(&valid[..valid.len() - 4]);
    trailing.push(0xAA);
    let crc = crc32_ieee(&trailing);
    trailing.extend_from_slice(&crc.to_le_bytes());
    let resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&trailing))
        .expect("valid error frame");
    assert!(matches!(
        resp.payload,
        SpindleResponsePayload::Error { ref message, .. } if message.contains("trailing")
    ));
}

#[test]
fn spindle_bridge_executes_status_epochs_flip_rollback_and_all_woodshop_infer_routes() {
    let mut daemon = boot_test_daemon();

    // Seed exact Handbook entries and an episodic Engram entry.
    daemon
        .handbook_mut()
        .insert("SYS_ENDPOINT", "syscall", "SYS_ENDPOINT=105")
        .unwrap();
    daemon
        .handbook_mut()
        .insert("AWCC_GMODE", "acpi", "AWCC_GMODE=0xAB")
        .unwrap();
    daemon
        .engram_mut()
        .insert_fact("boot_scheduler_fix", "pin_irq_to_cpu0", Some("spin_wait_forever"), 0.35);

    // 1. EpochStatus (status summary).
    let status_resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&synth_spindle_req(
        1,
        SpindleSomaOp::EpochStatus {
            include_epochs: false,
        },
    )))
    .unwrap();
    match status_resp.payload {
        SpindleResponsePayload::Status(s) => {
            assert_eq!(s.base_model, "qwen2.5-coder-32b-q4k");
            assert_eq!(s.active_epoch_id, 0);
            assert_eq!(s.staged_epoch_id, None);
            assert!(s.pku_sealed);
            assert!(s.thermal_budget_ok);
        }
        other => panic!("expected Status, got {other:?}"),
    }

    // 2. Rollback past genesis epoch 0 returns error cleanly.
    let rb0 = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&synth_spindle_req(
        2,
        SpindleSomaOp::Rollback,
    )))
    .unwrap();
    assert!(matches!(rb0.payload, SpindleResponsePayload::Error { .. }));

    // 3. Staged craft WITHOUT receipt must be rejected by Spindle VerifyAndFlip.
    stage_craft(&mut daemon, "epoch-1", false);
    let flip_unverified = SpindleControlResponse::decode(
        &daemon.handle_spindle_frame(&synth_spindle_req(
            3,
            SpindleSomaOp::VerifyAndFlip { target_epoch_id: 1 },
        )),
    )
    .unwrap();
    assert!(matches!(
        flip_unverified.payload,
        SpindleResponsePayload::Error { code, .. } if code == Sxp9ErrorCode::InvalidReceipt as u16
    ));
    assert_eq!(daemon.epoch_table().active_epoch_id(), 0);

    // 4. Attach passing receipt -> Spindle VerifyAndFlip promotes atomically to epoch 1.
    let mut baseline = BTreeMap::new();
    baseline.insert(String::from("pass_rate"), 0.70);
    let mut candidate = BTreeMap::new();
    candidate.insert(String::from("pass_rate"), 0.95);
    daemon
        .run_isolated_verifier(
            "epoch-1",
            "suite-spindle",
            "verifier-spindle",
            AttestationLevel::HardwareAttested,
            "pass_rate",
            baseline,
            candidate,
            "2026-12-25T19:55:00Z",
        )
        .unwrap();

    let flip_ok = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&synth_spindle_req(
        4,
        SpindleSomaOp::VerifyAndFlip { target_epoch_id: 1 },
    )))
    .unwrap();
    match flip_ok.payload {
        SpindleResponsePayload::Flipped(sw) => {
            assert_eq!(sw.previous_epoch_id, 0);
            assert_eq!(sw.active_epoch_id, 1);
            assert!(sw.verified);
            assert!(sw.receipt_id.starts_with("hash://blake3:"));
        }
        other => panic!("expected Flipped, got {other:?}"),
    }

    // 5. EpochStatus { include_epochs: true } lists genesis + epoch 1.
    let epochs_resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&synth_spindle_req(
        5,
        SpindleSomaOp::EpochStatus {
            include_epochs: true,
        },
    )))
    .unwrap();
    match epochs_resp.payload {
        SpindleResponsePayload::Epochs(rows) => {
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].epoch_id, 0);
            assert!(!rows[0].active);
            assert_eq!(rows[1].epoch_id, 1);
            assert!(rows[1].active);
            assert!(rows[1].verified);
        }
        other => panic!("expected Epochs, got {other:?}"),
    }

    // 6. Infer -> HandbookExact hit (direct key AND embedded token).
    for (req_id, prompt, expected_verbatim) in [
        (10, "SYS_ENDPOINT", "SYS_ENDPOINT=105"),
        (11, "what is the value of AWCC_GMODE?", "AWCC_GMODE=0xAB"),
    ] {
        let resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&synth_spindle_req(
            req_id,
            SpindleSomaOp::Infer {
                prompt: String::from(prompt),
                craft_id: None,
                max_tokens: 128,
            },
        )))
        .unwrap();
        match resp.payload {
            SpindleResponsePayload::Answer(ans) => {
                assert_eq!(ans.epoch_id, 1);
                assert_eq!(ans.crafts_used, vec![String::from("epoch-1")]);
                assert!(
                    ans.text.starts_with("[woodshop:handbook]"),
                    "unexpected prefix: {}",
                    ans.text
                );
                assert!(ans.text.contains(expected_verbatim));
                assert!(ans.text.contains("verified=blake3"));
            }
            other => panic!("expected Answer, got {other:?}"),
        }
    }

    // 7. Infer -> HandbookExact miss abstains instead of hallucinating.
    let hb_miss = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&synth_spindle_req(
        12,
        SpindleSomaOp::Infer {
            prompt: String::from("fn nonexistent_syscall()"),
            craft_id: None,
            max_tokens: 64,
        },
    )))
    .unwrap();
    match hb_miss.payload {
        SpindleResponsePayload::Answer(ans) => {
            assert!(ans.text.starts_with("[woodshop:handbook] miss (abstain"));
            assert!(ans.text.contains("qwen2.5-coder-32b-q4k"));
        }
        other => panic!("expected Answer, got {other:?}"),
    }

    // 8. Infer -> HolographicEngram recalls winning action over rejected trap.
    let eng_resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&synth_spindle_req(
        13,
        SpindleSomaOp::Infer {
            prompt: String::from("remember boot_scheduler_fix from last session"),
            craft_id: None,
            max_tokens: 64,
        },
    )))
    .unwrap();
    match eng_resp.payload {
        SpindleResponsePayload::Answer(ans) => {
            assert!(ans.text.starts_with("[woodshop:engram] pin_irq_to_cpu0"));
            assert!(!ans.text.contains("spin_wait_forever"));
        }
        other => panic!("expected Answer, got {other:?}"),
    }

    // 9. Infer -> SpectralCraft evaluates craft bank + JEPA (zero prompt echo).
    let craft_resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&synth_spindle_req(
        14,
        SpindleSomaOp::Infer {
            prompt: String::from("refactor the frame scheduler loop"),
            craft_id: None,
            max_tokens: 96,
        },
    )))
    .unwrap();
    match craft_resp.payload {
        SpindleResponsePayload::Answer(ans) => {
            assert!(ans.text.starts_with("[woodshop:craft+jepa]"));
            assert!(ans.text.contains("craft_l2="));
            assert!(ans.text.contains("jepa_delta_l2="));
            assert!(!ans.text.contains("refactor the frame scheduler loop"));
        }
        other => panic!("expected Answer, got {other:?}"),
    }

    // 10. Infer -> FallbackSpine evaluates JEPA + active craft metadata (zero prompt echo).
    let unique_prompt = "compare hexagon and triangle tilings over alpine ridges";
    let spine_resp = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&synth_spindle_req(
        15,
        SpindleSomaOp::Infer {
            prompt: String::from(unique_prompt),
            craft_id: None,
            max_tokens: 96,
        },
    )))
    .unwrap();
    match spine_resp.payload {
        SpindleResponsePayload::Answer(ans) => {
            assert!(ans.text.starts_with("[woodshop:spine+jepa]"));
            assert!(ans.text.contains("crafts=[epoch-1]"));
            assert!(ans.text.contains("jepa_delta_l2="));
            assert!(!ans.text.contains(unique_prompt));
        }
        other => panic!("expected Answer, got {other:?}"),
    }

    // 11. Spindle Rollback steps back from epoch 1 to genesis epoch 0.
    let rb_ok = SpindleControlResponse::decode(&daemon.handle_spindle_frame(&synth_spindle_req(
        16,
        SpindleSomaOp::Rollback,
    )))
    .unwrap();
    match rb_ok.payload {
        SpindleResponsePayload::RolledBack(sw) => {
            assert_eq!(sw.previous_epoch_id, 1);
            assert_eq!(sw.active_epoch_id, 0);
            assert!(sw.verified);
        }
        other => panic!("expected RolledBack, got {other:?}"),
    }
    assert_eq!(daemon.epoch_table().active_epoch_id(), 0);

    // 12. Native SXP9 Infer also routes through WoodshopRouter.
    let sxp_infer = daemon.handle_sxp9(Sxp9Request::Infer {
        request_id: 20,
        prompt: String::from("SYS_ENDPOINT"),
        max_tokens: 64,
        latency_budget_us: 1_000,
        prefer_draft_offload: false,
    });
    match sxp_infer {
        Sxp9Response::InferOk { output, .. } => {
            assert!(output.starts_with("[woodshop:handbook] SYS_ENDPOINT=105"));
        }
        other => panic!("expected InferOk, got {other:?}"),
    }
}

#[test]
fn sleep_consolidation_rejects_unverified_drops_surprise_recalls_engram_and_seals_chain() {
    let mut daemon = boot_test_daemon();

    // 1. Unverified episodes MUST NEVER mutate JEPA weights, curvature, engram, or cert_chain.
    let jepa_before = daemon.jepa().encode_bytes();
    let (uz, ua, unext) = make_episode_dynamics(0);
    let unverified_only = [SleepEpisode {
        cue: String::from("poisoned_cue"),
        winning_action: String::from("bad_action"),
        rejected_trap: Some(String::from("good_action")),
        z_t: uz,
        a_t: ua,
        z_next: unext,
        verified: false,
    }];
    let report0 = daemon.run_sleep_consolidation(1, &unverified_only, 0.08);
    assert_eq!(report0.episodes_folded, 0);
    assert!(!report0.cert_sealed);
    assert_eq!(report0.cert_digest, None);
    assert_eq!(daemon.jepa().encode_bytes(), jepa_before);
    assert_eq!(daemon.engram().len(), 0);
    assert_eq!(daemon.curvature().samples(), 0);
    assert_eq!(daemon.cert_chain().len(), 0);

    // 2. Mixed batch: unverified episode skipped; verified episodes fold, drop surprise,
    //    achieve 100% engram recall@1, update curvature/continuum, and seal SOMA-PC1 cert.
    let mut batch1 = Vec::new();
    batch1.push(SleepEpisode {
        cue: String::from("unverified_trap_cue"),
        winning_action: String::from("corrupt_memory"),
        rejected_trap: None,
        z_t: uz,
        a_t: ua,
        z_next: [99.0; D_Z],
        verified: false,
    });
    let mut verified_facts = Vec::new();
    for i in 0..16usize {
        let (z_t, a_t, z_next) = make_episode_dynamics(i + 1);
        let cue = format!("os_cue_{i:02}");
        let win = format!("win_action_{i:02}");
        let trap = format!("trap_action_{i:02}");
        verified_facts.push((cue.clone(), win.clone(), trap.clone()));
        batch1.push(SleepEpisode {
            cue,
            winning_action: win,
            rejected_trap: Some(trap),
            z_t,
            a_t,
            z_next,
            verified: true,
        });
    }

    let report1 = daemon.run_sleep_consolidation(1, &batch1, 0.08);
    assert_eq!(report1.episodes_folded, 16);
    assert!(
        report1.after_mean_surprise < report1.before_mean_surprise,
        "expected surprise drop: before={}, after={}",
        report1.before_mean_surprise,
        report1.after_mean_surprise
    );
    assert!(report1.cert_sealed);
    let cert1_digest = report1.cert_digest.expect("cert1 digest");
    assert_eq!(daemon.cert_chain().len(), 1);
    let cert1 = daemon.cert_chain().latest().expect("latest cert1");
    assert_eq!(cert1.epoch, 1);
    assert_eq!(cert1.domain, SLEEP_CERT_DOMAIN);
    assert_eq!(cert1.verifier_flags, SLEEP_VERIFIED_FLAG);
    assert_eq!(cert1.cert_hash, cert1_digest);
    assert!(cert1.verify_seal());
    let wire1 = cert1.encode_bytes();
    assert_eq!(ProofCertificate::decode_bytes(&wire1).unwrap(), *cert1);
    daemon.cert_chain().verify_all().expect("chain verify_all");

    // Curvature & continuum updated; unverified cue excluded.
    assert_eq!(daemon.curvature().samples(), 16);
    assert_eq!(daemon.continuum().step_count, 16);
    assert!(daemon.engram().entry("unverified_trap_cue").is_none());
    assert_eq!(daemon.engram().len(), 16);

    // 100% recall@1 across all 16 verified cues against both winning actions and traps.
    let mut all_candidates = Vec::with_capacity(32);
    for (_, win, trap) in &verified_facts {
        all_candidates.push(win.as_str());
        all_candidates.push(trap.as_str());
    }
    let mut hits = 0usize;
    for (cue, win, _) in &verified_facts {
        let (recalled, _) = daemon.engram().recall(cue, &all_candidates).expect("recall");
        if recalled == win.as_str() {
            hits += 1;
        }
    }
    assert_eq!(hits, verified_facts.len(), "expected 100% engram recall@1");

    // 3. Second sleep cycle uses curvature-protected null-space freeze & chains cert2 onto cert1.
    let mut batch2 = Vec::new();
    for i in 16..24usize {
        let (z_t, a_t, z_next) = make_episode_dynamics(i + 1);
        batch2.push(SleepEpisode {
            cue: format!("os_cue_{i:02}"),
            winning_action: format!("win_action_{i:02}"),
            rejected_trap: Some(format!("trap_action_{i:02}")),
            z_t,
            a_t,
            z_next,
            verified: true,
        });
    }
    let top_protected = daemon.curvature().top_k_indices(2);
    let w_before_cycle2 = *daemon.jepa().w_out();
    let b_before_cycle2 = *daemon.jepa().b_out();

    let report2 = daemon.run_sleep_consolidation(2, &batch2, 0.08);
    assert_eq!(report2.episodes_folded, 8);
    assert!(report2.cert_sealed);
    assert_eq!(daemon.cert_chain().len(), 2);
    let cert2 = daemon.cert_chain().latest().expect("latest cert2");
    assert_eq!(cert2.prev_cert_hash, cert1_digest);
    daemon.cert_chain().verify_all().expect("chain2 verify_all");
    for idx in top_protected {
        assert_eq!(
            daemon.jepa().w_out()[idx],
            w_before_cycle2[idx],
            "curvature-protected w_out[{idx}] mutated in cycle 2"
        );
        assert_eq!(
            daemon.jepa().b_out()[idx],
            b_before_cycle2[idx],
            "curvature-protected b_out[{idx}] mutated in cycle 2"
        );
    }

    // 4. HomeostasisGuard Rollback gate refuses to seal when NaN episode arrives.
    let mut bad_z = uz;
    bad_z[0] = f32::NAN;
    let bad_batch = [SleepEpisode {
        cue: String::from("nan_cue"),
        winning_action: String::from("nan_action"),
        rejected_trap: None,
        z_t: bad_z,
        a_t: ua,
        z_next: unext,
        verified: true,
    }];
    let report_bad = daemon.run_sleep_consolidation(3, &bad_batch, 0.05);
    assert_eq!(report_bad.episodes_folded, 0);
    assert!(!report_bad.cert_sealed);
    assert_eq!(report_bad.cert_digest, None);
    assert_eq!(daemon.homeostasis().last_action(), HomeostasisAction::Rollback);
    assert_eq!(daemon.cert_chain().len(), 2);
    assert!(daemon.engram().entry("nan_cue").is_none());

    // 5. While Rollback remains latched, even valid verified episodes refuse to seal.
    let report_latched = daemon.run_sleep_consolidation(3, &batch2, 0.05);
    assert_eq!(report_latched.episodes_folded, 0);
    assert!(!report_latched.cert_sealed);
    assert_eq!(daemon.cert_chain().len(), 2);
}
