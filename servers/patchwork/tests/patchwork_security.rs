// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive parity, security, malformed-wire, overflow, and anti-tamper tests for `patchwork`.

use patchwork::hybrid_ota::{HybridOtaError, HybridOtaManifest, HybridOtaVerifier, RootDelegation};
use patchwork::ota_delta_server::{
    constant_time_eq, sha256, signature_transcript, BootSlot, DeltaChunk, DeltaChunkPlan,
    ManifestSignature, OtaChannel, OtaError, OtaFeedClient, OtaSignature, SignedOtaManifest,
    SlotState, TrustedOtaKey, DELTA_PLAN_WIRE_MAGIC, OTA_PLAN_DOMAIN,
};
use sex_crypt::hybrid::{sha384, HybridSignKey, RootSignKey};

fn make_bytes(len: usize, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for _ in 0..len {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push((x >> 33) as u8);
    }
    out
}

fn ed_key(id: &str, seed_byte: u8, expires_epoch: Option<u64>) -> ([u8; 32], TrustedOtaKey) {
    let seed = [seed_byte; 32];
    let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed));
    (seed, TrustedOtaKey::active_ed25519(id, *kp.pk, expires_epoch))
}

fn ed_key_u32(id: &str, tag: u32) -> ([u8; 32], TrustedOtaKey) {
    let mut seed = [0u8; 32];
    seed[..4].copy_from_slice(&tag.to_le_bytes());
    seed[4] = 0xA7;
    let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed));
    (seed, TrustedOtaKey::active_ed25519(id, *kp.pk, None))
}

fn reference_plan_digest(plan: &DeltaChunkPlan) -> [u8; 32] {
    let mut buf = Vec::new();
    buf.extend_from_slice(OTA_PLAN_DOMAIN);
    buf.extend_from_slice(&plan.source_image_sha256);
    buf.extend_from_slice(&plan.source_image_size.to_le_bytes());
    buf.extend_from_slice(&plan.target_image_sha256);
    buf.extend_from_slice(&plan.target_image_size.to_le_bytes());
    buf.extend_from_slice(&(plan.chunks.len() as u64).to_le_bytes());
    for chunk in &plan.chunks {
        match chunk {
            DeltaChunk::CopyFromSlotA { src_offset, len } => {
                buf.push(0x01);
                buf.extend_from_slice(&src_offset.to_le_bytes());
                buf.extend_from_slice(&len.to_le_bytes());
            }
            DeltaChunk::PatchDeltaBytes { data, chunk_sha256 } => {
                buf.push(0x02);
                buf.extend_from_slice(chunk_sha256);
                buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
                buf.extend_from_slice(data);
            }
        }
    }
    sha256(&buf)
}

#[test]
fn streaming_digests_match_canonical_payload_bytes_bit_for_bit() {
    let slot_a = make_bytes(4096, 0x11);
    let mut target = slot_a.clone();
    target[2048] ^= 0xFF;
    let plan = DeltaChunkPlan::from_images(&slot_a, &target, 512);

    // SignedOtaManifest::canonical_digest parity for empty, normal, and >300-byte versions.
    for ver in ["", "2026.12.99", &"v".repeat(320)] {
        let mf = SignedOtaManifest::from_plan(ver, OtaChannel::Stable, 42, &plan);
        assert_eq!(mf.canonical_digest(), sha256(&mf.canonical_payload_bytes()));
    }

    // HybridOtaManifest::manifest_sha384 parity for empty, normal, and >300-byte release_ids.
    for rid in ["", "2026.12.99-rc1", &"r".repeat(320)] {
        let hmf = HybridOtaManifest::new(OtaChannel::Canary, rid, 77, &target);
        assert_eq!(hmf.manifest_sha384(), sha384(&hmf.canonical_body()));
    }

    // DeltaChunkPlan::canonical_digest parity across empty, small-scratch, and large-scratch plans.
    let empty_plan = DeltaChunkPlan::from_images(&[], &[], 4096);
    assert_eq!(empty_plan.canonical_digest(), reference_plan_digest(&empty_plan));

    let mut mixed_chunks = Vec::new();
    // 40 CopyFromSlotA chunks (> 512B stack batcher -> forces multiple flushes).
    for i in 0..40u64 {
        mixed_chunks.push(DeltaChunk::CopyFromSlotA {
            src_offset: i * 8,
            len: 8,
        });
    }
    // Small patches (fit inside scratch) + large patches (bypass scratch) + empty patch.
    mixed_chunks.push(DeltaChunk::patch_bytes(Vec::new()));
    mixed_chunks.push(DeltaChunk::patch_bytes(vec![0xAB; 13]));
    mixed_chunks.push(DeltaChunk::patch_bytes(vec![0xCD; 513]));
    mixed_chunks.push(DeltaChunk::patch_bytes(vec![0xEF; 4096]));
    mixed_chunks.push(DeltaChunk::CopyFromSlotA {
        src_offset: 0,
        len: 32,
    });
    let mixed = DeltaChunkPlan {
        source_image_sha256: sha256(&slot_a),
        source_image_size: slot_a.len() as u64,
        target_image_sha256: sha256(&target),
        target_image_size: target.len() as u64,
        chunks: mixed_chunks,
    };
    assert_eq!(mixed.canonical_digest(), reference_plan_digest(&mixed));
}

#[test]
fn from_images_and_apply_to_standby_exhaustive_shape_parity() {
    let cases: Vec<(Vec<u8>, Vec<u8>)> = vec![
        (vec![], vec![]),
        (make_bytes(137, 0x01), vec![]),
        (vec![], make_bytes(137, 0x02)),
        (make_bytes(1024, 0x03), make_bytes(1024, 0x03)), // 100% identical
        ({
            let a = make_bytes(1024, 0x04);
            let b = a[..512].to_vec(); // strict prefix shrink
            (a, b)
        }),
        ({
            let a = make_bytes(512, 0x05);
            let mut b = a.clone();
            b.extend_from_slice(&make_bytes(333, 0x06)); // append
            (a, b)
        }),
        ({
            let a = make_bytes(2048, 0x07);
            let mut b = a.clone();
            b[0] ^= 1; // diverge at byte 0
            (a, b)
        }),
        ({
            let a = make_bytes(2048, 0x08);
            let mut b = a.clone();
            b[2047] ^= 1; // diverge at final byte
            (a, b)
        }),
        ({
            let a = make_bytes(4096, 0x09);
            let mut b = a.clone();
            for byte in &mut b[1500..2100] {
                *byte ^= 0x55;
            }
            (a, b)
        }),
    ];

    for (slot_a, target) in &cases {
        for &chunk_size in &[0usize, 1, 7, 64, 512, 4096, usize::MAX] {
            let plan = DeltaChunkPlan::from_images(slot_a, target, chunk_size);
            assert_eq!(plan.source_image_sha256, sha256(slot_a));
            assert_eq!(plan.source_image_size, slot_a.len() as u64);
            assert_eq!(plan.target_image_sha256, sha256(target));
            assert_eq!(plan.target_image_size, target.len() as u64);
            assert_eq!(plan.canonical_digest(), reference_plan_digest(&plan));

            let wire = plan.to_bytes();
            let decoded = DeltaChunkPlan::from_bytes(&wire).unwrap();
            assert_eq!(decoded, plan);

            let rebuilt = decoded
                .apply_to_standby(slot_a, target.len().max(1) + 64)
                .unwrap();
            assert_eq!(&rebuilt, target);
        }
    }
}

#[test]
fn channel_parser_rejects_path_traversal_c0_del_and_c1_bytes() {
    assert_eq!(OtaChannel::from_str_ascii("stable"), Some(OtaChannel::Stable));
    assert_eq!(OtaChannel::from_str_ascii("STABLE"), Some(OtaChannel::Stable));
    assert_eq!(OtaChannel::from_str_ascii("Beta"), Some(OtaChannel::Beta));
    assert_eq!(OtaChannel::from_str_ascii("cAnArY"), Some(OtaChannel::Canary));

    let rejected = [
        "",
        " ",
        " stable",
        "stable ",
        "../stable",
        "stable/..",
        "stable\\x",
        "beta/canary",
        "stable\0",
        "beta\0",
        "stable\n",
        "stable\r",
        "beta\t",
        "stable\x1f",
        "beta\x7f",
        "stable\x7f",
        "beta\u{0080}",
        "stable\u{0085}",
        "canary\u{009f}",
        "stäble",
        "b\u{00e9}ta",
    ];
    for bad in rejected {
        assert_eq!(OtaChannel::from_str_ascii(bad), None, "must reject {:?}", bad);
    }
}

#[test]
fn wire_decoder_hardened_against_bombs_truncation_tags_and_trailing_bytes() {
    let slot_a = make_bytes(256, 0x21);
    let target = make_bytes(256, 0x22);
    let valid_plan = DeltaChunkPlan::from_images(&slot_a, &target, 128);
    let valid_wire = valid_plan.to_bytes();

    // 1. Short headers and bad magic.
    assert_eq!(DeltaChunkPlan::from_bytes(&[]), Err(OtaError::MalformedPlan));
    assert_eq!(DeltaChunkPlan::from_bytes(&valid_wire[..89]), Err(OtaError::MalformedPlan));
    let mut bad_magic = valid_wire.clone();
    bad_magic[5] = 0x02;
    assert_eq!(DeltaChunkPlan::from_bytes(&bad_magic), Err(OtaError::MalformedPlan));

    // 2. Pre-allocation bombs: count > rem / 17.
    let mut header = [0u8; 90];
    header[..6].copy_from_slice(DELTA_PLAN_WIRE_MAGIC);
    // count = u32::MAX with 0 remaining bytes.
    header[86..90].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(DeltaChunkPlan::from_bytes(&header), Err(OtaError::MalformedPlan));

    // Exact 17-byte boundary: count = 1 with only 16 remaining bytes -> rejected.
    let mut boundary_16 = header.to_vec();
    boundary_16[86..90].copy_from_slice(&1u32.to_le_bytes());
    boundary_16.extend_from_slice(&[0x01; 16]);
    assert_eq!(DeltaChunkPlan::from_bytes(&boundary_16), Err(OtaError::MalformedPlan));

    // count = 2 with 33 remaining bytes (33 / 17 == 1 < 2) -> rejected.
    let mut boundary_33 = header.to_vec();
    boundary_33[86..90].copy_from_slice(&2u32.to_le_bytes());
    boundary_33.extend_from_slice(&[0x01; 33]);
    assert_eq!(DeltaChunkPlan::from_bytes(&boundary_33), Err(OtaError::MalformedPlan));

    // 3. Unknown chunk tags (including C1 >= 0x7F).
    for tag in [0x00u8, 0x03, 0x7F, 0x80, 0xFE, 0xFF] {
        let mut bad_tag = header.to_vec();
        bad_tag[86..90].copy_from_slice(&1u32.to_le_bytes());
        bad_tag.push(tag);
        bad_tag.extend_from_slice(&[0u8; 40]);
        assert_eq!(DeltaChunkPlan::from_bytes(&bad_tag), Err(OtaError::MalformedPlan));
    }

    // 4. PatchDeltaBytes with u32::MAX length overflow probe.
    let mut patch_overflow = header.to_vec();
    patch_overflow[86..90].copy_from_slice(&1u32.to_le_bytes());
    patch_overflow.push(0x02);
    patch_overflow.extend_from_slice(&[0u8; 32]); // sha256
    patch_overflow.extend_from_slice(&u32::MAX.to_le_bytes());
    patch_overflow.extend_from_slice(&[0u8; 16]);
    assert_eq!(DeltaChunkPlan::from_bytes(&patch_overflow), Err(OtaError::MalformedPlan));

    // 5. Trailing garbage byte rejected.
    let mut trailing = valid_wire.clone();
    trailing.push(0x00);
    assert_eq!(DeltaChunkPlan::from_bytes(&trailing), Err(OtaError::MalformedPlan));
}

#[test]
fn apply_to_standby_hardened_against_oom_bomb_overflow_and_error_precedence() {
    let slot_a = make_bytes(256, 0x31);
    let slot_a_sha = sha256(&slot_a);

    // 1. 64 MiB empty-chunk OOM pre-allocation bomb fails cleanly with TargetSizeMismatch.
    let oom_bomb = DeltaChunkPlan {
        source_image_sha256: slot_a_sha,
        source_image_size: slot_a.len() as u64,
        target_image_sha256: [0xAA; 32],
        target_image_size: 64 * 1024 * 1024,
        chunks: Vec::new(),
    };
    assert_eq!(
        oom_bomb.apply_to_standby(&slot_a, 64 * 1024 * 1024),
        Err(OtaError::TargetSizeMismatch {
            expected: 64 * 1024 * 1024,
            actual: 0,
        })
    );

    // 2. SourceHashMismatch takes precedence over TargetSizeExceeded / ChunkOutOfBounds.
    let bad_src_plan = DeltaChunkPlan {
        source_image_sha256: [0x00; 32],
        source_image_size: slot_a.len() as u64,
        target_image_sha256: [0x11; 32],
        target_image_size: u64::MAX,
        chunks: vec![DeltaChunk::CopyFromSlotA {
            src_offset: u64::MAX,
            len: u64::MAX,
        }],
    };
    assert!(matches!(
        bad_src_plan.apply_to_standby(&slot_a, 128),
        Err(OtaError::SourceHashMismatch { .. })
    ));

    // 3. ArithmeticOverflow on CopyFromSlotA src_offset + len overflow.
    let overflow_plan = DeltaChunkPlan {
        source_image_sha256: slot_a_sha,
        source_image_size: slot_a.len() as u64,
        target_image_sha256: [0x22; 32],
        target_image_size: 64,
        chunks: vec![DeltaChunk::CopyFromSlotA {
            src_offset: u64::MAX,
            len: 1,
        }],
    };
    assert_eq!(
        overflow_plan.apply_to_standby(&slot_a, 1024),
        Err(OtaError::ArithmeticOverflow)
    );

    // 4. ChunkOutOfBounds after valid leading identity-prefix copy.
    let oob_after_prefix = DeltaChunkPlan {
        source_image_sha256: slot_a_sha,
        source_image_size: slot_a.len() as u64,
        target_image_sha256: [0x33; 32],
        target_image_size: 300,
        chunks: vec![
            DeltaChunk::CopyFromSlotA {
                src_offset: 0,
                len: 0,
            },
            DeltaChunk::CopyFromSlotA {
                src_offset: 0,
                len: 128,
            },
            DeltaChunk::CopyFromSlotA {
                src_offset: 200,
                len: 100, // 300 > 256
            },
        ],
    };
    assert_eq!(
        oob_after_prefix.apply_to_standby(&slot_a, 1024),
        Err(OtaError::ChunkOutOfBounds {
            chunk_index: 2,
            offset: 200,
            len: 100,
            source_len: 256,
        })
    );

    // 5. TargetSizeExceeded when leading copy chunk alone exceeds max_image_bytes.
    let exceeds_max = DeltaChunkPlan {
        source_image_sha256: slot_a_sha,
        source_image_size: slot_a.len() as u64,
        target_image_sha256: slot_a_sha,
        target_image_size: 100,
        chunks: vec![DeltaChunk::CopyFromSlotA {
            src_offset: 0,
            len: 200,
        }],
    };
    assert_eq!(
        exceeds_max.apply_to_standby(&slot_a, 150),
        Err(OtaError::TargetSizeExceeded {
            max_allowed: 150,
            requested: 200,
        })
    );

    // 6. TargetHashMismatch when all chunks verify individually and size matches.
    let mut wrong_final_sha = slot_a_sha;
    wrong_final_sha[0] ^= 0x01;
    let bad_target_hash = DeltaChunkPlan {
        source_image_sha256: slot_a_sha,
        source_image_size: slot_a.len() as u64,
        target_image_sha256: wrong_final_sha,
        target_image_size: slot_a.len() as u64,
        chunks: vec![
            DeltaChunk::CopyFromSlotA {
                src_offset: 0,
                len: 128,
            },
            DeltaChunk::CopyFromSlotA {
                src_offset: 128,
                len: 128,
            },
        ],
    };
    assert_eq!(
        bad_target_hash.apply_to_standby(&slot_a, 1024),
        Err(OtaError::TargetHashMismatch {
            expected: wrong_final_sha,
            actual: slot_a_sha,
        })
    );
}

#[test]
fn root_delegation_u64_max_epoch_and_inverted_window_hardening() {
    let root = RootSignKey::from_seeds([0xA1; 32], [0xA2; 32], [0xA3; 32], [0xA4; 32]);
    let rel_sk = HybridSignKey::from_seeds([0x51; 32], [0x91; 32]);

    // Delegation valid through u64::MAX must NOT overflow expires_epoch or reject u64::MAX!
    let long_key_id = "k".repeat(220); // also exercises heap fallback in with_canonical_payload + with_signature_transcript
    let max_del = RootDelegation::issue(
        &root,
        long_key_id.clone(),
        OtaChannel::Stable,
        10,
        u64::MAX,
        rel_sk.verifying_key(),
    )
    .unwrap();
    max_del.verify(&root.verifying_key()).unwrap();

    let slot_a = make_bytes(512, 0x41);
    let target = make_bytes(512, 0x42);
    let plan = DeltaChunkPlan::from_images(&slot_a, &target, 256);

    let mut client = OtaFeedClient::new(OtaChannel::Stable, 10, sha256(&slot_a))
        .with_pinned_root(root.verifying_key());
    client.install_root_delegation(&max_del).unwrap();

    let mut mf_max = SignedOtaManifest::from_plan("2099.12.31", OtaChannel::Stable, u64::MAX, &plan);
    mf_max.sign_with_hybrid(&long_key_id, &rel_sk).unwrap();
    client.verify_manifest(&mf_max).unwrap();

    // Inverted delegation window (not_before > not_after) must reject every epoch.
    let inv_del = RootDelegation::issue(
        &root,
        "inverted-key",
        OtaChannel::Stable,
        100,
        50,
        rel_sk.verifying_key(),
    )
    .unwrap();
    client.install_root_delegation(&inv_del).unwrap();
    for epoch in [10u64, 50, 75, 100, u64::MAX] {
        let mut mf_inv = SignedOtaManifest::from_plan("2026.1.1", OtaChannel::Stable, epoch, &plan);
        mf_inv.sign_with_hybrid("inverted-key", &rel_sk).unwrap();
        assert_eq!(
            client.verify_manifest(&mf_inv),
            Err(OtaError::KeyExpired {
                key_id: "inverted-key".to_string()
            })
        );
    }
}

#[test]
fn ota_client_algorithm_mismatch_large_quorum_256_keys_and_unconfirmed_slot() {
    let slot_a = make_bytes(1024, 0x51);
    let target = make_bytes(1024, 0x52);
    let plan = DeltaChunkPlan::from_images(&slot_a, &target, 512);

    let mut client = OtaFeedClient::new(OtaChannel::Stable, 5, sha256(&slot_a))
        .with_signature_threshold(20)
        .unwrap();

    // Register 256 Ed25519 keys + 1 Hybrid key (tests FlatStrMap growth, clone, lookup, revoke).
    let mut seeds = Vec::with_capacity(256);
    for i in 0..256u32 {
        let id = format!("signer-{i:04}");
        let (seed, tk) = ed_key_u32(&id, i);
        client.add_trusted_key(tk).unwrap();
        seeds.push((id, seed));
    }
    let h_sk = HybridSignKey::from_seeds([0x77; 32], [0xB7; 32]);
    client
        .add_trusted_key(TrustedOtaKey::active_hybrid(
            "hybrid-only",
            h_sk.verifying_key(),
            None,
        ))
        .unwrap();

    // Mismatched algorithm pair: Hybrid key presented with Ed25519 signature -> InvalidSignature.
    let mut mismatch_mf = SignedOtaManifest::from_plan("2026.12.1", OtaChannel::Stable, 6, &plan);
    mismatch_mf.sign_with_ed25519("hybrid-only", &seeds[0].1);
    assert_eq!(
        client.verify_manifest(&mismatch_mf),
        Err(OtaError::InvalidSignature {
            key_id: "hybrid-only".to_string()
        })
    );

    // Mismatched algorithm pair: Ed25519 key presented with Hybrid signature -> InvalidSignature.
    let mut mismatch_mf2 = SignedOtaManifest::from_plan("2026.12.1", OtaChannel::Stable, 6, &plan);
    mismatch_mf2.sign_with_hybrid(&seeds[0].0, &h_sk).unwrap();
    assert_eq!(
        client.verify_manifest(&mismatch_mf2),
        Err(OtaError::InvalidSignature {
            key_id: seeds[0].0.clone()
        })
    );

    // Large quorum (> 16 signers -> exercises BTreeSet<&str> duplicate detection).
    let mut mf20 = SignedOtaManifest::from_plan("2026.12.2", OtaChannel::Stable, 6, &plan);
    for (id, seed) in seeds.iter().take(20) {
        mf20.sign_with_ed25519(id, seed);
    }
    let mut mf20_dup = mf20.clone();
    mf20_dup.sign_with_ed25519(&seeds[19].0, &seeds[19].1);
    assert_eq!(
        client.verify_manifest(&mf20_dup),
        Err(OtaError::DuplicateSigner {
            key_id: seeds[19].0.clone()
        })
    );

    // Valid 20-of-256 stages cleanly into SlotB.
    let cloned = client.clone();
    assert_eq!(cloned.verify_manifest(&mf20).unwrap().approved_by.len(), 20);
    let staged = client.stage_hotswap_delta(&mf20, &plan, &slot_a).unwrap();
    assert_eq!(staged.target_slot, BootSlot::SlotB);
    assert_eq!(
        client.health().slot_meta(BootSlot::SlotB).state,
        SlotState::StagedUnverified
    );

    // Staging again before confirming userspace health must be refused to protect SlotA fallback.
    let plan2 = DeltaChunkPlan::from_images(&target, &slot_a, 512);
    let mut mf_next = SignedOtaManifest::from_plan("2026.12.3", OtaChannel::Stable, 7, &plan2);
    for (id, seed) in seeds.iter().take(20) {
        mf_next.sign_with_ed25519(id, seed);
    }
    assert_eq!(
        client.stage_hotswap_delta(&mf_next, &plan2, &target),
        Err(OtaError::ActiveSlotUnconfirmed {
            slot: BootSlot::SlotB
        })
    );

    // Revoking a key out of 256 takes immediate effect.
    client.revoke_key(&seeds[10].0).unwrap();
    assert_eq!(
        client.verify_manifest(&mf20),
        Err(OtaError::KeyRevoked {
            key_id: seeds[10].0.clone()
        })
    );
    // Duplicate key re-add is blocked.
    let (_, dup_tk) = ed_key(&seeds[10].0, 0x99, None);
    assert_eq!(
        client.add_trusted_key(dup_tk),
        Err(OtaError::DuplicateKeyId {
            key_id: seeds[10].0.clone()
        })
    );
}

#[test]
fn hybrid_ota_verifier_hardening_blake3_sha384_long_ids_and_revocation_persistence() {
    let root = RootSignKey::from_seeds([0xA1; 32], [0xA2; 32], [0xA3; 32], [0xA4; 32]);
    let rel = HybridSignKey::from_seeds([0x33; 32], [0x73; 32]);
    let del = RootDelegation::issue(
        &root,
        "rel-hardened",
        OtaChannel::Stable,
        1,
        100,
        rel.verifying_key(),
    )
    .unwrap();

    // Threshold 0 is clamped to 1 -> empty signature list rejected.
    let mut verifier = HybridOtaVerifier::new(root.verifying_key(), OtaChannel::Stable, 0, 5);
    verifier.install_delegation(del.clone()).unwrap();

    let img = make_bytes(2048, 0x61);
    let long_release_id = "r".repeat(260); // exercises heap fallback in with_canonical_body
    let empty_mf = HybridOtaManifest::new(OtaChannel::Stable, &long_release_id, 10, &img);
    assert_eq!(
        verifier.verify_manifest(&empty_mf),
        Err(HybridOtaError::ThresholdNotMet)
    );

    let mut mf = empty_mf;
    mf.sign_with("rel-hardened", &rel).unwrap();
    verifier.verify_manifest_and_image(&mf, &img).unwrap();

    // Tampering with ONLY target_image_sha384 (keeping blake3 valid) MUST still be caught!
    let mut bad_sha384_mf = mf.clone();
    bad_sha384_mf.target_image_sha384[47] ^= 0x01;
    bad_sha384_mf.signatures.clear();
    bad_sha384_mf.sign_with("rel-hardened", &rel).unwrap();
    assert_eq!(
        verifier.verify_manifest_and_image(&bad_sha384_mf, &img),
        Err(HybridOtaError::ImageDigestMismatch)
    );

    // Tampering with ONLY target_image_blake3 (keeping sha384 valid) MUST be caught!
    let mut bad_blake3_mf = mf.clone();
    bad_blake3_mf.target_image_blake3[31] ^= 0x01;
    bad_blake3_mf.signatures.clear();
    bad_blake3_mf.sign_with("rel-hardened", &rel).unwrap();
    assert_eq!(
        verifier.verify_manifest_and_image(&bad_blake3_mf, &img),
        Err(HybridOtaError::ImageDigestMismatch)
    );

    // Wrong image length rejected.
    assert_eq!(
        verifier.verify_manifest_and_image(&mf, &img[..img.len() - 1]),
        Err(HybridOtaError::ImageDigestMismatch)
    );

    // Re-installing a previously revoked delegation MUST NOT un-revoke it!
    verifier.revoke_release_key("rel-hardened");
    verifier.install_delegation(del).unwrap();
    assert_eq!(
        verifier.verify_manifest(&mf),
        Err(HybridOtaError::RevokedReleaseKey)
    );

    // Signature transcript parity check for public API.
    let digest = sha256(b"manifest-digest");
    let t = signature_transcript("k", &digest);
    assert_eq!(t.len(), 9 + 4 + 1 + 32);
    let _ = ManifestSignature {
        key_id: "k".to_string(),
        signature: OtaSignature::Ed25519([0u8; 64]),
    };
}

#[test]
fn constant_time_eq_catches_every_single_bit_position() {
    let base = sha256(b"constant-time-check");
    assert!(constant_time_eq(&base, &base));
    for byte_idx in 0..32 {
        for bit in 0..8u8 {
            let mut mutated = base;
            mutated[byte_idx] ^= 1u8 << bit;
            assert!(
                !constant_time_eq(&base, &mutated),
                "bit flip at byte {byte_idx} bit {bit} not detected"
            );
        }
    }
}
