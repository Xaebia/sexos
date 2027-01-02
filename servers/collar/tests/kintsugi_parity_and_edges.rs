// SPDX-License-Identifier: GPL-3.0-only
//! Parity and adversarial edge-case test suite for `servers/collar`.
//!
//! Verifies:
//! 1. Bit-for-bit audit `detail_hash` and `compute_hash` parity with canonical format strings.
//! 2. Bit-for-bit `CollarService` diary wire parity (stack fast-path + >512B heap fallback).
//! 3. Differential parity between indexed `ProfileRegistry` and unindexed `AppProfile`.
//! 4. C0/DEL/C1 (`b >= 0x7F`), malformed IPC, integer overflow, and truncated-capsule DoS rejection.
//! 5. Non-monotonic clock, table wrap/eviction, and multi-session invariants.

use collar::diary_codec::{decode_jsonl, encode_jsonl, format_human_line, DiaryCodecError};
use collar::live_enforcer::hotswap_state::{
    active_cap_bits_map, compute_audit_entry_hash, compute_cap_bits_digest, export_collar_state,
    hydrate_collar_bytes, CollarHotswapCapsule, CollarLiveState, HotswapError, PreservedCapGrant,
    TaintMarkState, CAPSULE_MAGIC, CAPSULE_VERSION, CAP_BITS_DIGEST_DOMAIN,
};
use collar::{
    decode_reply, encode_reply, sha256, AgentActionKind, AiAgentGuard, AppProfile, AuditAction,
    AuditDecision, AuditEntry, AuditRing, CollarEnforcer, CollarService, ConsentStatus, DenyReason,
    DeviceKind, FsAccess, FsOp, GrantGuard, GuardDenial, LeaseError, MemoryDiary, NetRule,
    ProfileRegistry, ReplyStatus, SessionBudget, Sha256, TaintLevel, UndoOperation,
    MAX_ACTIVE_GRANTS, MAX_TRACKED_PDS, SILK_SHELL_PD,
};
use sex_collar::{DiaryRecord, Effect, Right};

// ============================================================================
// 1. Audit Entry & Enforcer detail_hash Bit-for-Bit Parity
// ============================================================================

#[test]
fn audit_entry_fast_hash_matches_streaming_sha256_and_hotswap() {
    let actions = [
        AuditAction::FsAccess,
        AuditAction::NetConnect,
        AuditAction::LeaseGrant,
        AuditAction::LeaseUse,
        AuditAction::LeaseRevoke,
        AuditAction::LeaseExpire,
        AuditAction::ProfileRegister,
        AuditAction::ProfilePrune,
        AuditAction::PolicyViolation,
    ];
    let decisions = [
        AuditDecision::Allow,
        AuditDecision::Deny,
        AuditDecision::Revoke,
    ];

    for (i, &action) in actions.iter().enumerate() {
        for (j, &decision) in decisions.iter().enumerate() {
            let detail = format!("detail-{i}-{j}");
            let detail_hash = sha256(detail.as_bytes());
            let prev_hash = sha256(&[i as u8, j as u8]);
            let seq = if i == 0 && j == 0 {
                u64::MAX
            } else {
                (i as u64) * 100 + (j as u64) + 1
            };
            let ts = if j == 2 {
                u64::MAX
            } else {
                1_700_000_000u64.wrapping_add(seq)
            };
            let app_id = if i == 8 { u32::MAX } else { (i as u32) * 17 };

            let entry = AuditEntry {
                seq,
                timestamp: ts,
                app_id,
                action,
                decision,
                detail_hash,
                prev_hash,
                entry_hash: [0u8; 32],
            };

            let mut ref_h = Sha256::new();
            ref_h.update(b"sexos.collar.audit.v1");
            ref_h.update(&prev_hash);
            ref_h.update(&seq.to_le_bytes());
            ref_h.update(&ts.to_le_bytes());
            ref_h.update(&app_id.to_le_bytes());
            ref_h.update(&[action.as_u8(), decision.as_u8()]);
            ref_h.update(&detail_hash);
            let expected = ref_h.finalize();

            assert_eq!(entry.compute_hash(), expected);
            assert_eq!(
                compute_audit_entry_hash(
                    &prev_hash,
                    seq,
                    ts,
                    app_id,
                    action.as_u8(),
                    decision.as_u8(),
                    detail.as_bytes(),
                ),
                expected
            );
        }
    }
}

#[test]
fn enforcer_zero_alloc_audit_detail_hashes_match_canonical_format_strings() {
    let mut enforcer = CollarEnforcer::new();
    let mut p = AppProfile::new(77, "parity-app");
    p.add_fs_rule("/rw", FsAccess::ReadWrite).unwrap();
    p.add_fs_rule("/ro", FsAccess::ReadOnly).unwrap();
    p.add_fs_rule("/rw/deny", FsAccess::Deny).unwrap();
    p.add_net_rule(NetRule::exact_port("ok.sexos.org", 443).unwrap());
    p.allow_device(DeviceKind::Camera, 100, false)
        .allow_device(DeviceKind::Clipboard, 30, true);

    let reg = enforcer.register_profile(p, 10);
    assert_eq!(reg.detail_hash, sha256(b"profile_register:77:parity-app"));

    // Path checks covering Allow + every FsAccess/PathError deny variant
    for (app, path, op) in [
        (77u32, "/rw/ok.txt", FsOp::Write),
        (999, "/rw/ok.txt", FsOp::Read),
        (77, "", FsOp::Read),
        (77, "rel", FsOp::Read),
        (77, "/a\0b", FsOp::Read),
        (77, "/..", FsOp::Read),
        (77, "/outside", FsOp::Read),
        (77, "/rw/deny/x", FsOp::Read),
        (77, "/ro/x", FsOp::Write),
    ] {
        let dec = enforcer.check_path(app, path, op, 20);
        let op_label = match op {
            FsOp::Read => "read",
            FsOp::Write => "write",
        };
        let expected = format!("fs:{op_label}:{path}:{dec:?}");
        assert_eq!(
            enforcer.audit_ring().latest().unwrap().detail_hash,
            sha256(expected.as_bytes()),
            "mismatch for {expected}"
        );
    }

    // Net checks covering Allow + InvalidDomain + DomainNotAllowed + PortNotAllowed + UnknownApp
    for (app, dom, port) in [
        (77u32, "ok.sexos.org", 443u16),
        (77, "-bad", 443),
        (77, "nope.sexos.org", 443),
        (77, "ok.sexos.org", 80),
        (999, "ok.sexos.org", 443),
    ] {
        let dec = enforcer.check_network(app, dom, port, 30);
        let expected = format!("net:{dom}:{port}:{dec:?}");
        assert_eq!(
            enforcer.audit_ring().latest().unwrap().detail_hash,
            sha256(expected.as_bytes()),
            "mismatch for {expected}"
        );
    }

    // Lease acquire / use / deny / revoke / lock_revoke / prune_profile
    let cam = enforcer
        .acquire_device_lease(77, DeviceKind::Camera, false, 50, 40)
        .unwrap();
    assert_eq!(
        enforcer.audit_ring().latest().unwrap().detail_hash,
        sha256(format!("lease_grant:camera:id={}:one_shot=false:ttl=50", cam.lease_id).as_bytes())
    );

    let err = enforcer
        .acquire_device_lease(77, DeviceKind::Clipboard, false, 10, 41)
        .unwrap_err();
    assert_eq!(
        enforcer.audit_ring().latest().unwrap().detail_hash,
        sha256(format!("lease_deny:clipboard:{err:?}").as_bytes())
    );

    enforcer
        .use_device_lease(77, cam.lease_id, DeviceKind::Camera, 42)
        .unwrap();
    assert_eq!(
        enforcer.audit_ring().latest().unwrap().detail_hash,
        sha256(format!("lease_use:camera:id={}", cam.lease_id).as_bytes())
    );

    let uerr = enforcer
        .use_device_lease(77, cam.lease_id, DeviceKind::Microphone, 43)
        .unwrap_err();
    assert_eq!(
        enforcer.audit_ring().latest().unwrap().detail_hash,
        sha256(format!("lease_use_deny:microphone:id={}:{uerr:?}", cam.lease_id).as_bytes())
    );

    assert_eq!(enforcer.revoke_on_lock(44), 1);
    assert_eq!(
        enforcer.audit_ring().latest().unwrap().detail_hash,
        sha256(format!("lock_revoke:camera:id={}", cam.lease_id).as_bytes())
    );

    assert_eq!(
        enforcer.acquire_device_lease(77, DeviceKind::Camera, false, 10, 45),
        Err(LeaseError::SessionLocked)
    );
    assert_eq!(
        enforcer.audit_ring().latest().unwrap().detail_hash,
        sha256(b"lease_deny:camera:session_locked")
    );

    enforcer.on_unlock();
    let cam2 = enforcer
        .acquire_device_lease(77, DeviceKind::Camera, false, 50, 46)
        .unwrap();
    assert!(enforcer.revoke_lease(77, cam2.lease_id, 47));
    assert_eq!(
        enforcer.audit_ring().latest().unwrap().detail_hash,
        sha256(format!("lease_revoke:id={}", cam2.lease_id).as_bytes())
    );

    assert!(enforcer.prune_profile(77, 48));
    assert_eq!(
        enforcer.audit_ring().latest().unwrap().detail_hash,
        sha256(b"profile_prune:77:removed=true:revoked=0")
    );
    assert_eq!(enforcer.verify_audit_chain(), Ok(()));
}

// ============================================================================
// 2. CollarService Diary Parity, Rule Precedence & Capacity Edges
// ============================================================================

#[test]
fn service_diary_encoding_matches_sex_collar_for_short_and_over_512b_records() {
    let mut svc = CollarService::new(MemoryDiary::new());
    let long_target = format!("/apps/{}", "a".repeat(300));
    let long_actor = format!("actor_{}", "b".repeat(200));
    let rules = format!(
        "permit graft target /short run 1 until 500\n\
         permit network target {long_target} run 2 until 500\n"
    );
    svc.reload_rules(&rules).unwrap();

    assert!(matches!(
        svc.request_grant(10, "pd:10", Right::Graft, "/short", 1, 100, 100),
        ConsentStatus::Granted(_)
    ));
    assert!(matches!(
        svc.request_grant(11, &long_actor, Right::Network, &long_target, 2, 100, 100),
        ConsentStatus::Granted(_)
    ));

    let raw_lines = svc.diary().lines();
    let decoded = svc.diary().decoded_records().unwrap();
    assert_eq!(raw_lines.len(), 2);
    for (raw, rec) in raw_lines.iter().zip(decoded.iter()) {
        assert_eq!(raw, &rec.encode(), "wire diary line must match DiaryRecord::encode()");
    }
}

#[test]
fn service_diary_stack_buffer_boundary_with_u64_max_never_panics_across_all_rights() {
    let actor = "b".repeat(16);
    for right in Right::ALL {
        for target_len in 195usize..=205 {
            let target = format!("/{}", "a".repeat(target_len - 1));
            assert_eq!(target.len(), target_len);

            let mut svc = CollarService::new(MemoryDiary::new());
            let rule = format!(
                "permit {} target {} run {} until {}\n",
                right.as_str(),
                target,
                u64::MAX,
                u64::MAX
            );
            svc.reload_rules(&rule).unwrap();

            let status = svc.request_grant(
                10,
                &actor,
                right,
                &target,
                u64::MAX,
                100,
                u64::MAX - 10,
            );
            assert!(
                matches!(status, ConsentStatus::Granted(_)),
                "boundary request_grant failed for right={right:?} target_len={target_len}: {status:?}"
            );

            let raw_lines = svc.diary().lines();
            let decoded = svc.diary().decoded_records().unwrap();
            assert_eq!(raw_lines.len(), 1);
            assert_eq!(
                raw_lines[0],
                decoded[0].encode(),
                "boundary diary wire mismatch for right={right:?} target_len={target_len}"
            );
        }
    }
}

#[test]
fn service_overlapping_permit_and_deny_rules_with_different_expiries() {
    let mut svc = CollarService::new(MemoryDiary::new());
    // Deny expires at 200; permit expires at 500.
    let rules = "\
permit disks target /disk/0 run 7 until 300
permit disks target /disk/0 run 7 until 500
deny disks target /disk/0 run 7 until 200
";
    svc.reload_rules(rules).unwrap();

    // At t=199, deny is active -> RuleDenied.
    assert_eq!(
        svc.request_grant(20, "app", Right::Disks, "/disk/0", 7, 1000, 199),
        ConsentStatus::Denied(DenyReason::RuleDenied)
    );
    // At t=200, deny has expired -> permit takes effect up to max permit expiry (500).
    let status = svc.request_grant(20, "app", Right::Disks, "/disk/0", 7, 1000, 200);
    let ConsentStatus::Granted(g) = status else {
        panic!("expected granted after deny expired, got {status:?}");
    };
    assert_eq!(g.expires_at, 500);
    assert!(svc.check_grant(20, Right::Disks, "/disk/0", 7, 499));
    assert!(!svc.check_grant(20, Right::Disks, "/disk/0", 7, 500));
}

#[test]
fn service_max_active_grants_capacity_and_index_consistency() {
    let mut svc = CollarService::new(MemoryDiary::new());
    svc.grant_guard_mut().set_rate_limit(0, 0);
    let mut rules = String::new();
    for i in 1..=(MAX_ACTIVE_GRANTS as u64 + 2) {
        rules.push_str(&format!("permit graft target /g/{i} run {i} until 5000\n"));
    }
    svc.reload_rules(&rules).unwrap();

    for i in 1..=(MAX_ACTIVE_GRANTS as u64) {
        let t = format!("/g/{i}");
        assert!(matches!(
            svc.request_grant(50, "a", Right::Graft, &t, i, 100 + i, 100),
            ConsentStatus::Granted(_)
        ));
    }
    // 65th grant hits GrantsFull.
    let overflow_t = format!("/g/{}", MAX_ACTIVE_GRANTS + 1);
    assert_eq!(
        svc.request_grant(
            50,
            "a",
            Right::Graft,
            &overflow_t,
            MAX_ACTIVE_GRANTS as u64 + 1,
            100,
            100
        ),
        ConsentStatus::Denied(DenyReason::GrantsFull)
    );

    // Revoke grant #1 by ID, then 65th succeeds.
    let g1_id = svc.active_grants()[0].grant_id;
    assert_eq!(svc.grant_owner(g1_id), Some(50));
    assert!(svc.revoke_grant(g1_id, 101));
    assert_eq!(svc.grant_owner(g1_id), None);
    assert!(!svc.check_grant(50, Right::Graft, "/g/1", 1, 101));
    assert!(matches!(
        svc.request_grant(
            50,
            "a",
            Right::Graft,
            &overflow_t,
            MAX_ACTIVE_GRANTS as u64 + 1,
            100,
            101
        ),
        ConsentStatus::Granted(_)
    ));
    assert!(svc.check_grant(50, Right::Graft, &overflow_t, MAX_ACTIVE_GRANTS as u64 + 1, 102));
}

// ============================================================================
// 3. ProfileRegistry Compiled Index vs AppProfile Differential Parity
// ============================================================================

#[test]
fn profile_registry_fs_and_net_match_unindexed_app_profile_exhaustively() {
    let mut profile = AppProfile::new(11, "diff-app");
    profile.add_fs_rule("/", FsAccess::ReadOnly).unwrap();
    profile.add_fs_rule("/a", FsAccess::ReadWrite).unwrap();
    profile.add_fs_rule("/a/b", FsAccess::Deny).unwrap();
    profile.add_fs_rule("/a/b/c", FsAccess::ReadOnly).unwrap();
    profile.add_fs_rule("/a/b/c/", FsAccess::ReadWrite).unwrap(); // tie -> ReadOnly wins
    let deep_rule = format!("/{}", (0..70).map(|i| format!("d{i}")).collect::<Vec<_>>().join("/"));
    profile.add_fs_rule(&deep_rule, FsAccess::Deny).unwrap();
    let long_rule = format!("/long/{}", "x".repeat(550));
    profile.add_fs_rule(&long_rule, FsAccess::ReadWrite).unwrap();

    profile
        .add_net_rule(NetRule::exact_port("api.sexos.org", 443).unwrap())
        .add_net_rule(NetRule::exact_port("api.sexos.org", 8443).unwrap())
        .add_net_rule(NetRule::port_range("*.svc.sexos.org", 8000, 8010).unwrap())
        .add_net_rule(NetRule::exact_port("*.svc.sexos.org", 443).unwrap())
        .add_net_rule(NetRule::exact_port("*.deep.svc.sexos.org", 9000).unwrap());

    let mut reg = ProfileRegistry::new();
    reg.register_profile(profile.clone());

    let deep_child = format!("{deep_rule}/leaf.txt");
    let deep_dotdot = format!("{deep_rule}/sub/../leaf.txt");
    let long_child = format!("{long_rule}/sub/../f.txt");
    let paths = [
        "/",
        "//",
        "/.",
        "/..",
        "",
        "rel/path",
        "/a\0b",
        "../\0bad",
        "/a",
        "/a/",
        "/a/.hidden",
        "/a/..hidden",
        "/a/file.txt",
        "/a/b",
        "/a/b/file.txt",
        "/a/b_other/file.txt",
        "/a/b/c",
        "/a/b/c/file.txt",
        "/a/b/c/../file.txt",
        "/other",
        deep_child.as_str(),
        deep_dotdot.as_str(),
        long_child.as_str(),
    ];
    for p in paths {
        for op in [FsOp::Read, FsOp::Write] {
            assert_eq!(
                reg.check_fs(11, p, op),
                profile.check_fs(p, op),
                "FS parity mismatch for path={p:?} op={op:?}"
            );
        }
    }

    let domains = [
        "api.sexos.org",
        "API.SexOS.ORG.",
        "sub.api.sexos.org",
        "svc.sexos.org",
        "x.svc.sexos.org",
        "a.b.svc.sexos.org",
        "n.deep.svc.sexos.org",
        "evil-svc.sexos.org",
        "org",
        "",
        "-bad.sexos.org",
        "bad-.sexos.org",
        "bad..sexos.org",
    ];
    let ports = [0u16, 80, 443, 8000, 8005, 8010, 8011, 8443, 9000];
    for d in domains {
        for port in ports {
            assert_eq!(
                reg.check_net(11, d, port),
                profile.check_net(d, port),
                "Net parity mismatch for domain={d:?} port={port}"
            );
        }
    }
}

// ============================================================================
// 4. C0/DEL/C1 (b >= 0x7F), Malformed IPC, Overflow & DoS Rejection
// ============================================================================

#[test]
fn diary_codec_rejects_raw_c0_del_c1_and_overflow_while_roundtripping_escaped_c1() {
    // Raw C0, DEL (0x7F), and UTF-8 C1 (U+0080..=U+009F) must be rejected when unescaped.
    let bad_lines = [
        "{\"at\":1,\"effect\":\"permit\",\"right\":\"graft\",\"target\":\"a\x01b\",\"run\":1,\"until\":2,\"actor\":\"x\"}",
        "{\"at\":1,\"effect\":\"permit\",\"right\":\"graft\",\"target\":\"a\x7fb\",\"run\":1,\"until\":2,\"actor\":\"x\"}",
        "{\"at\":1,\"effect\":\"permit\",\"right\":\"graft\",\"target\":\"a\u{0080}b\",\"run\":1,\"until\":2,\"actor\":\"x\"}",
        "{\"at\":1,\"effect\":\"permit\",\"right\":\"graft\",\"target\":\"a\u{009b}31m\",\"run\":1,\"until\":2,\"actor\":\"x\"}",
    ];
    for line in bad_lines {
        assert_eq!(
            decode_jsonl(line),
            Err(DiaryCodecError::MalformedJson),
            "raw control/DEL/C1 must fail closed: {line:?}"
        );
    }

    // u64 overflow in JSON number fails closed.
    assert_eq!(
        decode_jsonl("{\"at\":18446744073709551616,\"effect\":\"permit\",\"right\":\"graft\",\"target\":\"/a\",\"run\":1,\"until\":2,\"actor\":\"x\"}"),
        Err(DiaryCodecError::InvalidNumber("at"))
    );

    // Truncated/invalid/surrogate \uXXXX escapes fail closed.
    assert_eq!(
        decode_jsonl("{\"at\":1,\"effect\":\"permit\",\"right\":\"graft\",\"target\":\"\\u12\",\"run\":1,\"until\":2,\"actor\":\"x\"}"),
        Err(DiaryCodecError::InvalidEscape)
    );
    assert_eq!(
        decode_jsonl("{\"at\":1,\"effect\":\"permit\",\"right\":\"graft\",\"target\":\"\\uD800\",\"run\":1,\"until\":2,\"actor\":\"x\"}"),
        Err(DiaryCodecError::InvalidEscape)
    );

    // Escaping DEL/C1/C0 + non-ASCII UTF-8 round-trips losslessly with zero raw control bytes.
    let rec = DiaryRecord {
        at: u64::MAX,
        effect: Effect::Deny,
        right: Right::Diary,
        target: "a\x00\x1f\x7f\u{0080}\u{009f}é\"\\".to_string(),
        run: 42,
        expires_at: u64::MAX,
        actor: "silk-shell:café".to_string(),
    };
    let encoded = encode_jsonl(&rec);
    assert!(!encoded.bytes().any(|b| b < 0x20 || b == 0x7F));
    assert!(!encoded.chars().any(|c| ('\u{0080}'..='\u{009F}').contains(&c)));
    assert_eq!(decode_jsonl(&encoded), Ok(rec.clone()));
    assert!(format_human_line(&rec).contains("DENY"));

    // Unknown fields (string with escapes + u64) skipped cleanly.
    let with_extra = "{\"extra_s\":\"hi\\n\\\"there\\\"\",\"at\":5,\"extra_n\":99,\"effect\":\"permit\",\"right\":\"power\",\"target\":\"machine\",\"run\":1,\"until\":9,\"actor\":\"a\"}";
    assert_eq!(decode_jsonl(with_extra).unwrap().at, 5);
}

#[test]
fn protocol_decode_reply_rejects_malformed_denied_upper_bits_and_invalid_tags() {
    // Valid round-trip for every DenyReason.
    for code in 1..=15u8 {
        let reason = DenyReason::from_u8(code).unwrap();
        let word = encode_reply(ReplyStatus::Denied { reason });
        assert_eq!(decode_reply(word), Some(ReplyStatus::Denied { reason }));
    }
    // Malformed Denied word with non-zero reserved bits above byte 1 must fail closed.
    let malformed_denied = (0x1u64 << 16) | ((DenyReason::RuleDenied.as_u8() as u64) << 8) | 3;
    assert_eq!(decode_reply(malformed_denied), None);
    // Invalid DenyReason codes 0 and 16.
    assert_eq!(decode_reply((0u64 << 8) | 3), None);
    assert_eq!(decode_reply((16u64 << 8) | 3), None);
    // Invalid tag.
    assert_eq!(decode_reply(0), None);
    assert_eq!(decode_reply(5), None);
}

#[test]
fn hotswap_rejects_forged_grant_count_dos_and_matches_cap_bits_digest_parity() {
    // Craft a tiny 30-byte packet claiming grant_count = 4096 (MAX_PRESERVED_GRANTS).
    // Must fail closed immediately with TruncatedEncoding without allocating 4096 slots.
    let mut forged = Vec::new();
    forged.extend_from_slice(&CAPSULE_MAGIC);
    forged.extend_from_slice(&CAPSULE_VERSION.to_le_bytes());
    forged.extend_from_slice(&1u64.to_le_bytes()); // generation
    forged.extend_from_slice(&1000u64.to_le_bytes()); // exported_at_ms
    forged.extend_from_slice(&4096u32.to_le_bytes()); // forged grant_count
    assert_eq!(
        CollarHotswapCapsule::from_bytes(&forged),
        Err(HotswapError::TruncatedEncoding)
    );

    // Exceeding MAX_PRESERVED_GRANTS returns TooManyGrants.
    let mut too_many = forged.clone();
    let len = too_many.len();
    too_many[len - 4..].copy_from_slice(&4097u32.to_le_bytes());
    assert_eq!(
        CollarHotswapCapsule::from_bytes(&too_many),
        Err(HotswapError::TooManyGrants(4097))
    );

    // Parity of compute_cap_bits_digest for both <=64 stack path and >64 heap path.
    for count in [0usize, 1, 16, 64, 65, 200] {
        let grants: Vec<PreservedCapGrant> = (0..count as u32)
            .map(|i| PreservedCapGrant {
                pd_id: 1 + (i % 19),
                cap_bits: 1u64 << (i % 32),
                expires_at_ms: if i % 5 == 0 { 500 } else { 5_000 },
                revoked: i % 7 == 0,
            })
            .collect();
        let got = compute_cap_bits_digest(&grants, 1_000);
        // Reference digest from BTreeMap.
        let map = active_cap_bits_map(&grants, 1_000);
        let mut h = Sha256::new();
        h.update(CAP_BITS_DIGEST_DOMAIN);
        h.update(&(map.len() as u64).to_le_bytes());
        for (pd, bits) in map {
            h.update(&pd.to_le_bytes());
            h.update(&bits.to_le_bytes());
        }
        assert_eq!(got, h.finalize(), "cap_bits_digest mismatch for count={count}");
    }

    // Zero-pruned fast path vs partial-pruned path during hydration.
    let mut live = CollarLiveState::new();
    live.grant_cap(10, 0x3, 20_000);
    live.escalate_taint(1, 10, TaintMarkState::Tainted, 100);
    let wire = export_collar_state(&live, 10_000).to_bytes();
    let r = hydrate_collar_bytes(&wire, 10_000, &[]);
    assert!(!r.fail_closed_triggered);
    assert!(r.cap_bits_digest_matched);
    assert_eq!(r.restored_grants, 1);
    assert_eq!(r.pruned_grants, 0);
}

// ============================================================================
// 5. Non-Monotonic Clock, Eviction & Multi-Session Edge Tests
// ============================================================================

#[test]
fn grant_guard_handles_non_monotonic_clock_and_eviction_beyond_64_pds() {
    let mut gg = GrantGuard::new(2, 60);
    // Out-of-order timestamps: t=200, then t=150.
    gg.record_grant(1, 200);
    gg.record_grant(1, 150);
    assert_eq!(gg.recent_grant_count(1, 205), 2);
    assert_eq!(gg.check(1, 205), Err(GuardDenial::RateLimited));
    // At t=210, ts=150 slides out (210-150 >= 60), ts=200 remains -> count=1.
    assert_eq!(gg.recent_grant_count(1, 210), 1);
    assert_eq!(gg.check(1, 210), Ok(()));

    // Insert more than MAX_TRACKED_PDS (64) distinct PDs at t=300.
    for pd in 10..(10 + MAX_TRACKED_PDS as u32 + 20) {
        gg.record_grant(pd, 300);
        assert_eq!(gg.recent_grant_count(pd, 300), 1);
    }
    gg.clear_pd(80);
    assert_eq!(gg.recent_grant_count(80, 300), 0);
}

#[test]
fn ai_agent_guard_handles_non_monotonic_window_and_multi_session_pd_prune() {
    let mut guard = AiAgentGuard::new();
    let budget = SessionBudget::new(10, 10, 10, 10, 2);
    let s1 = guard.start_session(50, budget, 100);
    let s2 = guard.start_session(50, budget, 101);
    let s3 = guard.start_session(51, budget, 102);

    // ensure_pd_session must return the first session for PD 50.
    assert_eq!(guard.ensure_pd_session(50, 105), s1);

    // Non-monotonic evaluation timestamps on s1.
    assert_eq!(
        guard.evaluate_action(s1, AgentActionKind::ReadLocal, "/a", 200),
        collar::GuardDecision::Allow
    );
    assert_eq!(
        guard.evaluate_action(s1, AgentActionKind::ReadLocal, "/b", 195),
        collar::GuardDecision::Allow
    );
    assert_eq!(
        guard.evaluate_action(s1, AgentActionKind::ReadLocal, "/c", 201),
        collar::GuardDecision::DenyBudgetExhausted
    );
    // At t=206, ts=195 <= cutoff(196) expires, leaving ts=200 -> allowed!
    assert_eq!(
        guard.evaluate_action(s1, AgentActionKind::ReadLocal, "/d", 206),
        collar::GuardDecision::Allow
    );

    // Taint s2 and s3, grant overrides, record undo entries, then prune PD 50.
    guard.record_taint(s2, TaintLevel::UntrustedExternal, "web");
    guard.record_taint(s3, TaintLevel::UntrustedExternal, "web");
    guard
        .grant_human_consent(SILK_SHELL_PD, s2, AgentActionKind::NetworkEgress, "a.com", 60, 210)
        .unwrap();
    guard
        .grant_human_consent(SILK_SHELL_PD, s3, AgentActionKind::NetworkEgress, "b.com", 60, 210)
        .unwrap();
    guard.undo_journal_mut().record(
        s2,
        210,
        AgentActionKind::WriteLocal,
        "/x",
        UndoOperation::RemoveCreated { path: "/x".into() },
    );
    guard.undo_journal_mut().record(
        s3,
        210,
        AgentActionKind::WriteLocal,
        "/y",
        UndoOperation::RemoveCreated { path: "/y".into() },
    );
    assert_eq!(guard.posture(211).tainted_sessions, 2);
    assert_eq!(guard.posture(211).active_consent_overrides, 2);
    assert_eq!(guard.posture(211).pending_undo_entries, 2);

    // Pruning PD 50 removes s1 & s2 + s2's override & undo entry, keeping s3 intact!
    assert_eq!(guard.prune_pd_sessions(50), 2);
    assert_eq!(guard.session(s1), None);
    assert_eq!(guard.session(s2), None);
    assert!(guard.session(s3).is_some());
    assert_eq!(guard.posture(212).active_sessions, 1);
    assert_eq!(guard.posture(212).tainted_sessions, 1);
    assert_eq!(guard.posture(212).active_consent_overrides, 1);
    assert_eq!(guard.posture(212).pending_undo_entries, 1);
    assert_eq!(guard.undo_journal_mut().rollback_last(s3).unwrap().target, "/y");
    assert_eq!(guard.posture(212).pending_undo_entries, 0);
}

#[test]
fn audit_ring_zero_capacity_does_not_panic() {
    let mut ring = AuditRing::<0>::new();
    assert!(ring.is_empty());
    assert_eq!(ring.get(0), None);
    assert_eq!(ring.latest(), None);
    assert_eq!(ring.verify_chain(), Ok(()));
    let e = ring.record(1, 1, AuditAction::FsAccess, AuditDecision::Allow, b"x");
    assert_eq!(e.seq, 1);
    assert_eq!(ring.len(), 0);
    assert_eq!(ring.verify_chain(), Ok(()));
}
