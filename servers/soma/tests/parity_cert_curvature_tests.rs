// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for `servers/soma::{proof_certificate, curvature}` (K5-E).

use soma::crypto::blake3_hash;
use soma::curvature::{DiagonalCurvature, DEFAULT_CURVATURE_DECAY, DEFAULT_CURVATURE_EPS};
use soma::homeostasis::HomeostasisAction;
use soma::proof_certificate::{
    CertificateChain, ProofCertificate, GENESIS_PREV_HASH, PROOF_CERT_WIRE_LEN,
};

#[test]
fn proof_certificate_seal_verify_roundtrip_and_single_bit_tamper_rejection() {
    let artifact_hash = blake3_hash(b"craft.artifact.epoch.1");
    let cert = ProofCertificate::seal(
        1,
        3,
        artifact_hash,
        0x0005_000A,
        HomeostasisAction::Nominal,
        12_345,
        GENESIS_PREV_HASH,
    );
    assert!(cert.verify_seal());
    assert!(cert.verify_link(&GENESIS_PREV_HASH, None).is_ok());

    let wire = cert.encode_bytes();
    assert_eq!(wire.len(), PROOF_CERT_WIRE_LEN);
    let decoded = ProofCertificate::decode_bytes(&wire).expect("decode valid cert");
    assert_eq!(decoded, cert);

    // Flip every single bit in every byte of the wire representation: all must be rejected.
    for byte_idx in 0..wire.len() {
        for bit in 0..8 {
            let mut tampered = wire;
            tampered[byte_idx] ^= 1 << bit;
            assert!(
                ProofCertificate::decode_bytes(&tampered).is_err(),
                "tamper at byte={byte_idx} bit={bit} was not rejected"
            );
        }
    }

    // Wrong lengths, bad magic, and invalid HomeostasisAction byte never panic.
    assert!(ProofCertificate::decode_bytes(&[]).is_err());
    assert!(ProofCertificate::decode_bytes(&wire[..wire.len() - 1]).is_err());
    let mut extra = wire.to_vec();
    extra.push(0);
    assert!(ProofCertificate::decode_bytes(&extra).is_err());
    let mut bad_action = wire;
    bad_action[21] = 0xFE;
    assert!(ProofCertificate::decode_bytes(&bad_action).is_err());

    // Direct field tampering on an in-memory struct must fail seal verification.
    let mut f = cert;
    f.score_q16 += 1;
    assert!(!f.verify_seal());
    let mut f = cert;
    f.domain ^= 1;
    assert!(!f.verify_seal());
    let mut f = cert;
    f.verifier_flags ^= 1;
    assert!(!f.verify_seal());
    let mut f = cert;
    f.homeostasis_action = HomeostasisAction::Dampen;
    assert!(!f.verify_seal());
    let mut f = cert;
    f.artifact_hash[0] ^= 0x80;
    assert!(!f.verify_seal());
    let mut f = cert;
    f.epoch += 1;
    assert!(!f.verify_seal());
}

#[test]
fn certificate_chain_continuity_monotonic_epoch_and_atomic_rejection() {
    let mut chain = CertificateChain::new();
    assert!(chain.is_empty());
    assert_eq!(chain.last_hash(), GENESIS_PREV_HASH);
    assert_eq!(chain.last_epoch(), None);

    let c0 = chain
        .seal_and_append(
            0,
            1,
            blake3_hash(b"art-0"),
            0x01,
            HomeostasisAction::Nominal,
            0,
        )
        .expect("append genesis epoch 0");
    let c1 = ProofCertificate::seal(
        2,
        2,
        blake3_hash(b"art-2"),
        0x03,
        HomeostasisAction::Dampen,
        -65_536,
        c0.cert_hash,
    );
    chain.append_verified(c1).expect("append epoch 2");
    assert_eq!(chain.len(), 2);
    assert_eq!(chain.last_epoch(), Some(2));
    assert_eq!(chain.last_hash(), c1.cert_hash);
    assert!(chain.verify_all().is_ok());

    // Hash-chain break (wrong prev_cert_hash) must fail atomically.
    let bad_prev = ProofCertificate::seal(
        3,
        2,
        blake3_hash(b"art-3"),
        0x03,
        HomeostasisAction::Nominal,
        10,
        c0.cert_hash, // stale link!
    );
    assert!(chain.append_verified(bad_prev).is_err());
    assert_eq!(chain.len(), 2);
    assert_eq!(chain.last_epoch(), Some(2));
    assert_eq!(chain.last_hash(), c1.cert_hash);

    // Duplicate epoch must fail atomically.
    let dup_epoch = ProofCertificate::seal(
        2,
        2,
        blake3_hash(b"art-dup"),
        0x03,
        HomeostasisAction::Nominal,
        10,
        c1.cert_hash,
    );
    assert!(chain.append_verified(dup_epoch).is_err());
    assert_eq!(chain.len(), 2);

    // Regressing epoch must fail atomically.
    let old_epoch = ProofCertificate::seal(
        1,
        2,
        blake3_hash(b"art-old"),
        0x03,
        HomeostasisAction::Rollback,
        -100,
        c1.cert_hash,
    );
    assert!(chain.append_verified(old_epoch).is_err());
    assert_eq!(chain.len(), 2);

    // Tampered seal with valid prev_cert_hash and valid epoch must fail atomically.
    let mut tampered = ProofCertificate::seal(
        5,
        2,
        blake3_hash(b"art-5"),
        0x03,
        HomeostasisAction::Nominal,
        99,
        c1.cert_hash,
    );
    tampered.cert_hash[31] ^= 0x01;
    assert!(chain.append_verified(tampered).is_err());
    assert_eq!(chain.len(), 2);

    // Valid follow-up still succeeds cleanly.
    let c2 = chain
        .seal_and_append(
            5,
            0,
            blake3_hash(b"art-5-ok"),
            0xFF,
            HomeostasisAction::Nominal,
            131_072,
        )
        .expect("append epoch 5");
    assert_eq!(chain.latest(), Some(&c2));
    assert!(chain.verify_all().is_ok());

    // Custom genesis anchor rejects GENESIS_PREV_HASH root.
    let custom_genesis = blake3_hash(b"custom-genesis");
    let mut custom_chain = CertificateChain::with_genesis_hash(custom_genesis);
    let wrong_root = ProofCertificate::seal(
        1,
        0,
        blake3_hash(b"root"),
        0,
        HomeostasisAction::Nominal,
        1,
        GENESIS_PREV_HASH,
    );
    assert!(custom_chain.append_verified(wrong_root).is_err());
    let right_root = ProofCertificate::seal(
        1,
        0,
        blake3_hash(b"root"),
        0,
        HomeostasisAction::Nominal,
        1,
        custom_genesis,
    );
    assert!(custom_chain.append_verified(right_root).is_ok());
    assert!(custom_chain.verify_all().is_ok());
}

#[test]
fn curvature_top_k_protection_null_space_and_weighted_drift_exactness() {
    let mut curv = DiagonalCurvature::with_params(6, 0.5, DEFAULT_CURVATURE_EPS).expect("params");
    // Unbiased first update: s_i = g_i^2.
    curv.observe_grad(&[1.0, -3.0, 2.0, 3.0, 0.0, 0.5])
        .expect("obs 1");
    assert_eq!(curv.samples(), 1);
    assert_eq!(curv.sensitivities(), &[1.0, 9.0, 4.0, 9.0, 0.0, 0.25]);

    // Tie-breaking by ascending index: indices 1 and 3 both have 9.0.
    assert_eq!(curv.top_k_indices(0), Vec::<usize>::new());
    assert_eq!(curv.top_k_indices(3), vec![1, 3, 2]);
    assert_eq!(curv.top_k_indices(99), vec![1, 3, 2, 0, 5, 4]);
    assert_eq!(
        curv.protected_mask(3),
        vec![false, true, true, true, false, false]
    );

    // Null-space projection zeroes only protected top-k coordinates.
    let mut delta = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let zeroed = curv.project_null_space(&mut delta, 3).expect("project");
    assert_eq!(zeroed, 3);
    assert_eq!(delta, [1.0, 0.0, 0.0, 0.0, 5.0, 6.0]);

    // EMA second update: s_i = 0.5 * s_i + 0.5 * g_i^2.
    curv.observe_grad(&[3.0, 1.0, 0.0, 1.0, 2.0, 0.5])
        .expect("obs 2");
    assert_eq!(curv.samples(), 2);
    assert_eq!(curv.sensitivities(), &[5.0, 5.0, 2.0, 5.0, 2.0, 0.25]);

    // Exact sensitivity-weighted L2 penalty: sum_i s_i * (after[i] - before[i])^2.
    let before = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let after = [2.0_f32, 4.0, 3.5, 3.0, 8.0, 4.0];
    let diff = [1.0_f64, 2.0, 0.5, -1.0, 3.0, -2.0];
    let expected = 5.0 * 1.0 + 5.0 * 4.0 + 2.0 * 0.25 + 5.0 * 1.0 + 2.0 * 9.0 + 0.25 * 4.0;
    let got = curv.weighted_drift(&before, &after).expect("weighted_drift");
    assert!((got - expected).abs() < 1.0e-12, "got={got} expected={expected}");
    let delta_f32: Vec<f32> = diff.iter().map(|&d| d as f32).collect();
    let got_d = curv.weighted_drift_delta(&delta_f32).expect("delta");
    assert!((got_d - expected).abs() < 1.0e-12);

    // Normalized sensitivities sum to 1.0.
    let norm = curv.normalized_sensitivities();
    let sum: f32 = norm.iter().sum();
    assert!((sum - 1.0).abs() < 1.0e-6);
}

#[test]
fn curvature_guards_nan_inf_negative_zero_div_and_overflow() {
    assert!(DiagonalCurvature::with_params(4, -0.1, 1e-6).is_err());
    assert!(DiagonalCurvature::with_params(4, 1.0, 1e-6).is_err());
    assert!(DiagonalCurvature::with_params(4, f32::NAN, 1e-6).is_err());
    assert!(DiagonalCurvature::with_params(4, DEFAULT_CURVATURE_DECAY, 0.0).is_err());
    assert!(DiagonalCurvature::with_params(4, DEFAULT_CURVATURE_DECAY, f32::INFINITY).is_err());
    assert!(DiagonalCurvature::from_sensitivities(vec![1.0, -0.01], 0.9, 1e-8).is_err());
    assert!(DiagonalCurvature::from_sensitivities(vec![1.0, f32::NAN], 0.9, 1e-8).is_err());

    let mut curv = DiagonalCurvature::new(4);
    // Zero-div guard when all sensitivities are 0.
    assert_eq!(curv.normalized_sensitivities(), vec![0.0; 4]);

    curv.observe_grad(&[1.0, 2.0, 3.0, 4.0]).expect("valid");
    let snapshot = curv.clone();

    // Non-finite inputs must reject atomically without mutating state.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(curv.observe_grad(&[1.0, bad, 3.0, 4.0]).is_err());
        assert_eq!(curv, snapshot);
        assert!(curv.observe_diag(&[1.0, bad, 3.0, 4.0]).is_err());
        assert_eq!(curv, snapshot);
        assert!(curv.weighted_drift(&[0.0, bad, 0.0, 0.0], &[0.0; 4]).is_err());
        assert!(curv.weighted_drift(&[0.0; 4], &[0.0, 0.0, bad, 0.0]).is_err());
        assert!(curv.weighted_drift_delta(&[0.0, bad, 0.0, 0.0]).is_err());
        let mut d = [1.0, bad, 2.0, 3.0];
        assert!(curv.project_null_space(&mut d, 1).is_err());
        assert_eq!(d[1].to_bits(), bad.to_bits());
    }
    assert!(curv.observe_diag(&[1.0, -0.1, 2.0, 3.0]).is_err());
    assert_eq!(curv, snapshot);
    assert!(curv.observe_grad(&[1.0, 2.0]).is_err());

    // Overflowing finite gradient squares saturate safely to f32::MAX (never Inf/NaN).
    curv.observe_grad(&[1.0e30_f32, 0.0, f32::MAX, 1.0])
        .expect("saturating finite update");
    assert!(curv.sensitivities().iter().all(|s| s.is_finite() && *s >= 0.0));
    assert_eq!(curv.sensitivities()[0], f32::MAX);
    assert_eq!(curv.sensitivities()[2], f32::MAX);

    // Empty dimension works cleanly.
    let empty = DiagonalCurvature::new(0);
    assert!(empty.top_k_indices(5).is_empty());
    assert!(empty.protected_mask(5).is_empty());
    assert!(empty.normalized_sensitivities().is_empty());
    assert_eq!(empty.weighted_drift(&[], &[]).expect("empty drift"), 0.0);
}
