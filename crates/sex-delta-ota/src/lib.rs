// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Signed Binary Delta OTA (`SXDP` v1) and TUF-Style M-of-N Supply-Chain Verifier (`SXOT` v1).
//!
//! Designed for 2-hour x17 OTA release trains and cryptographically signed Graft Store releases:
//! - `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external dependencies.
//! - Pure integer arithmetic (`+soft-float` safe).
//! - Fail-closed verification on every cryptographic, anti-rollback, bounds, and zip-bomb check.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod delta_patch;
pub mod tuf_manifest;

use alloc::vec::Vec;

pub use delta_patch::{
    apply_delta, create_delta, create_delta_patch, DeltaError, DeltaOp, DeltaPatch,
    SXDP_HEADER_LEN, SXDP_MAGIC, SXDP_VERSION,
};
pub use tuf_manifest::{
    ct_eq_32, hmac_sha256, sha256, KeyAction, KeyRole, OtaManifest, RootRotation, Sha256,
    Signature, TrustStore, TrustedKey, TufError, MAX_ARTIFACT_NAME_LEN, MAX_ROTATION_ACTIONS,
    MAX_SIGNATURES, SHA256_LEN, SXOT_MAGIC, SXOT_VERSION,
};

/// Combined error for end-to-end signed delta OTA verification and patching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OtaError {
    /// TUF manifest decoding or supply-chain verification failed.
    Tuf(TufError),
    /// Binary delta decoding or fail-closed patching failed.
    Delta(DeltaError),
    /// Delta wire length did not match `manifest.delta_size`.
    DeltaSizeMismatch { expected: u64, actual: u64 },
    /// Delta wire SHA-256 did not match `manifest.delta_sha256`.
    DeltaHashMismatch,
    /// Resulting target size did not match `manifest.target_size`.
    TargetSizeMismatch { expected: u64, actual: u64 },
    /// Resulting target SHA-256 did not match `manifest.target_sha256`.
    TargetHashMismatch,
    /// Source image SHA-256 did not match `manifest.source_sha256`.
    SourceHashMismatch,
}

impl From<TufError> for OtaError {
    fn from(err: TufError) -> Self {
        Self::Tuf(err)
    }
}

impl From<DeltaError> for OtaError {
    fn from(err: DeltaError) -> Self {
        Self::Delta(err)
    }
}

/// Verifies a signed `SXOT` v1 wire manifest against `store`, checks the `SXDP` v1 delta
/// integrity against the manifest, applies the delta to `old_bytes`, and verifies the
/// resulting target image against the manifest's `target_sha256` and `target_size`.
pub fn verify_and_apply_ota(
    store: &TrustStore,
    manifest_wire: &[u8],
    old_bytes: &[u8],
    delta_wire: &[u8],
    current_version: u64,
    now_unix: u64,
    max_output_bytes: usize,
) -> Result<(OtaManifest, Vec<u8>), OtaError> {
    let manifest = store.verify_manifest_wire(manifest_wire, current_version, now_unix)?;

    if (delta_wire.len() as u64) != manifest.delta_size {
        return Err(OtaError::DeltaSizeMismatch {
            expected: manifest.delta_size,
            actual: delta_wire.len() as u64,
        });
    }

    let actual_delta_sha = sha256(delta_wire);
    if !ct_eq_32(&actual_delta_sha, &manifest.delta_sha256) {
        return Err(OtaError::DeltaHashMismatch);
    }

    let actual_source_sha = sha256(old_bytes);
    if !ct_eq_32(&actual_source_sha, &manifest.source_sha256) {
        return Err(OtaError::SourceHashMismatch);
    }

    let output = apply_delta(old_bytes, delta_wire, max_output_bytes)?;

    if (output.len() as u64) != manifest.target_size {
        return Err(OtaError::TargetSizeMismatch {
            expected: manifest.target_size,
            actual: output.len() as u64,
        });
    }

    let actual_target_sha = sha256(&output);
    if !ct_eq_32(&actual_target_sha, &manifest.target_sha256) {
        return Err(OtaError::TargetHashMismatch);
    }

    Ok((manifest, output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec;

    fn make_secret(seed: u8) -> [u8; 32] {
        let mut s = [0u8; 32];
        for (i, b) in s.iter_mut().enumerate() {
            *b = seed.wrapping_mul(31).wrapping_add(i as u8);
        }
        s
    }

    fn make_synthetic_image(len: usize, seed: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut x = seed;
        for _ in 0..len {
            // Simple deterministic LCG (pure integer math).
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            out.push((x >> 24) as u8);
        }
        out
    }

    fn provisioned_store() -> (TrustStore, [TrustedKey; 3], [TrustedKey; 3], TrustedKey) {
        let mut store = TrustStore::new(2, 2, 1).expect("valid thresholds");
        let roots = [
            TrustedKey::new(1, KeyRole::Root, make_secret(10)),
            TrustedKey::new(2, KeyRole::Root, make_secret(20)),
            TrustedKey::new(3, KeyRole::Root, make_secret(30)),
        ];
        let targets = [
            TrustedKey::new(101, KeyRole::Targets, make_secret(40)),
            TrustedKey::new(102, KeyRole::Targets, make_secret(50)),
            TrustedKey::new(103, KeyRole::Targets, make_secret(60)),
        ];
        let ts = TrustedKey::new(201, KeyRole::Timestamp, make_secret(70));

        for k in &roots {
            store.add_key(k.clone()).unwrap();
        }
        for k in &targets {
            store.add_key(k.clone()).unwrap();
        }
        store.add_key(ts.clone()).unwrap();
        (store, roots, targets, ts)
    }

    fn sample_manifest(version: u64, expires_unix: u64) -> OtaManifest {
        OtaManifest {
            role: KeyRole::Targets,
            version,
            expires_unix,
            target_version: 1700 + version,
            artifact_name: String::from("x17-kernel.img"),
            source_sha256: sha256(b"old-image"),
            target_sha256: sha256(b"new-image"),
            delta_sha256: sha256(b"delta-bytes"),
            delta_size: 11,
            target_size: 9,
            signatures: Vec::new(),
        }
    }

    #[test]
    fn test_sha256_nist_vectors() {
        // SHA-256("")
        let empty = sha256(b"");
        let expected_empty: [u8; 32] = [
            0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
            0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
            0x78, 0x52, 0xb8, 0x55,
        ];
        assert_eq!(empty, expected_empty);

        // SHA-256("abc")
        let abc = sha256(b"abc");
        let expected_abc: [u8; 32] = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(abc, expected_abc);

        // Multi-block streaming equivalence
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let expected_multi: [u8; 32] = [
            0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8, 0xe5, 0xc0, 0x26, 0x93, 0x0c, 0x3e,
            0x60, 0x39, 0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67, 0xf6, 0xec, 0xed, 0xd4,
            0x19, 0xdb, 0x06, 0xc1,
        ];
        let mut h = Sha256::new();
        h.update(&msg[..17]);
        h.update(&msg[17..41]);
        h.update(&msg[41..]);
        assert_eq!(h.finalize(), expected_multi);
    }

    #[test]
    fn test_hmac_sha256_rfc4231_vector() {
        // RFC 4231 Test Case 2
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        let expected: [u8; 32] = [
            0x5b, 0xdc, 0xc1, 0x46, 0xbf, 0x60, 0x75, 0x4e, 0x6a, 0x04, 0x24, 0x26, 0x08, 0x95,
            0x75, 0xc7, 0x5a, 0x00, 0x3f, 0x08, 0x9d, 0x27, 0x39, 0x83, 0x9d, 0xec, 0x58, 0xb9,
            0x64, 0xec, 0x38, 0x43,
        ];
        assert_eq!(mac, expected);

        // Key > 64 bytes (RFC 4231 Test Case 6)
        let long_key = [0xaau8; 131];
        let mac6 = hmac_sha256(&long_key, b"Test Using Larger Than Block-Size Key - Hash Key First");
        let expected6: [u8; 32] = [
            0x60, 0xe4, 0x31, 0x59, 0x1e, 0xe0, 0xb6, 0x7f, 0x0d, 0x8a, 0x26, 0xaa, 0xcb, 0xf5,
            0xb7, 0x7f, 0x8e, 0x0b, 0xc6, 0x21, 0x37, 0x28, 0xc5, 0x14, 0x05, 0x46, 0x04, 0x0f,
            0x0e, 0xe3, 0x7f, 0x54,
        ];
        assert_eq!(mac6, expected6);
    }

    #[test]
    fn test_ct_eq_32_behavior() {
        let a = sha256(b"alpha");
        let mut b = a;
        assert!(ct_eq_32(&a, &b));
        b[31] ^= 0x01;
        assert!(!ct_eq_32(&a, &b));
    }

    #[test]
    fn test_m_of_n_threshold_pass() {
        let (store, _roots, targets, _ts) = provisioned_store();
        let mut m = sample_manifest(5, 2_000_000_000);
        m.sign_with(&targets[0]).unwrap();
        m.sign_with(&targets[2]).unwrap();

        let valid = store.verify_manifest(&m, 4, 1_900_000_000).unwrap();
        assert_eq!(valid, 2);
    }

    #[test]
    fn test_m_of_n_threshold_fail_insufficient() {
        let (store, _roots, targets, _ts) = provisioned_store();
        let mut m = sample_manifest(5, 2_000_000_000);
        m.sign_with(&targets[0]).unwrap();

        let err = store.verify_manifest(&m, 4, 1_900_000_000).unwrap_err();
        assert_eq!(
            err,
            TufError::InsufficientSignatures {
                valid: 1,
                required: 2
            }
        );
    }

    #[test]
    fn test_duplicate_signer_refusal() {
        let (store, _roots, targets, _ts) = provisioned_store();
        let mut m = sample_manifest(5, 2_000_000_000);
        m.sign_with(&targets[0]).unwrap();
        m.sign_with(&targets[0]).unwrap();

        let err = store.verify_manifest(&m, 4, 1_900_000_000).unwrap_err();
        assert_eq!(err, TufError::DuplicateSigner(101));
    }

    #[test]
    fn test_wrong_key_role_refusal() {
        let (store, _roots, targets, ts) = provisioned_store();
        let mut m = sample_manifest(5, 2_000_000_000);
        m.sign_with(&targets[0]).unwrap();
        m.sign_with(&ts).unwrap();

        let err = store.verify_manifest(&m, 4, 1_900_000_000).unwrap_err();
        assert_eq!(
            err,
            TufError::WrongKeyRole {
                key_id: 201,
                expected: KeyRole::Targets,
                actual: KeyRole::Timestamp,
            }
        );
    }

    #[test]
    fn test_revoked_key_refusal_via_root_rotation() {
        let (mut store, roots, targets, _ts) = provisioned_store();

        let mut rot = RootRotation {
            root_version: 1,
            expires_unix: 2_000_000_000,
            actions: vec![KeyAction::Revoke { key_id: 101 }],
            signatures: Vec::new(),
        };
        rot.sign_with(&roots[0]).unwrap();
        rot.sign_with(&roots[1]).unwrap();
        store.apply_root_rotation(&rot, 1_900_000_000).unwrap();
        assert!(store.is_revoked(101));
        assert_eq!(store.root_version(), 1);

        let mut m = sample_manifest(6, 2_000_000_000);
        m.sign_with(&targets[0]).unwrap(); // revoked key 101
        m.sign_with(&targets[1]).unwrap();
        let err = store.verify_manifest(&m, 5, 1_900_000_000).unwrap_err();
        assert_eq!(err, TufError::RevokedKey(101));
    }

    #[test]
    fn test_root_signed_key_rotation_and_threshold_update() {
        let (mut store, roots, targets, _ts) = provisioned_store();
        let rotated_102 = TrustedKey::new(102, KeyRole::Targets, make_secret(99));
        let new_104 = TrustedKey::new(104, KeyRole::Targets, make_secret(105));

        let mut rot = RootRotation {
            root_version: 1,
            expires_unix: 2_000_000_000,
            actions: vec![
                KeyAction::AddOrRotate {
                    key_id: rotated_102.key_id,
                    role: KeyRole::Targets,
                    secret: rotated_102.secret,
                },
                KeyAction::AddOrRotate {
                    key_id: new_104.key_id,
                    role: KeyRole::Targets,
                    secret: new_104.secret,
                },
                KeyAction::SetThreshold {
                    role: KeyRole::Targets,
                    threshold: 3,
                },
            ],
            signatures: Vec::new(),
        };
        rot.sign_with(&roots[0]).unwrap();
        rot.sign_with(&roots[2]).unwrap();
        store.apply_root_rotation(&rot, 1_900_000_000).unwrap();
        assert_eq!(store.threshold_for(KeyRole::Targets), 3);

        // Old secret for key 102 must now fail
        let mut bad_m = sample_manifest(7, 2_000_000_000);
        bad_m.sign_with(&targets[0]).unwrap();
        bad_m.sign_with(&targets[1]).unwrap(); // old secret!
        bad_m.sign_with(&new_104).unwrap();
        assert_eq!(
            store.verify_manifest(&bad_m, 6, 1_900_000_000).unwrap_err(),
            TufError::InvalidSignature(102)
        );

        // New rotated key + new key + existing key 101 pass 3-of-N
        let mut good_m = sample_manifest(7, 2_000_000_000);
        good_m.sign_with(&targets[0]).unwrap();
        good_m.sign_with(&rotated_102).unwrap();
        good_m.sign_with(&new_104).unwrap();
        assert_eq!(store.verify_manifest(&good_m, 6, 1_900_000_000).unwrap(), 3);
    }

    #[test]
    fn test_root_rotation_rollback_and_insufficient_sigs_refusal() {
        let (mut store, roots, _targets, _ts) = provisioned_store();

        // Only 1 root signature when threshold is 2
        let mut rot1 = RootRotation {
            root_version: 1,
            expires_unix: 2_000_000_000,
            actions: vec![KeyAction::Revoke { key_id: 101 }],
            signatures: Vec::new(),
        };
        rot1.sign_with(&roots[0]).unwrap();
        assert_eq!(
            store.apply_root_rotation(&rot1, 1_900_000_000).unwrap_err(),
            TufError::InsufficientSignatures {
                valid: 1,
                required: 2
            }
        );
        assert!(!store.is_revoked(101));

        // Apply valid v2 rotation
        rot1.root_version = 2;
        rot1.signatures.clear();
        rot1.sign_with(&roots[0]).unwrap();
        rot1.sign_with(&roots[1]).unwrap();
        store.apply_root_rotation(&rot1, 1_900_000_000).unwrap();

        // Replay / rollback to v2 must fail
        assert_eq!(
            store.apply_root_rotation(&rot1, 1_900_000_000).unwrap_err(),
            TufError::RollbackDetected {
                manifest_version: 2,
                current_version: 2
            }
        );
    }

    #[test]
    fn test_expired_manifest_refusal() {
        let (store, _roots, targets, _ts) = provisioned_store();
        let mut m = sample_manifest(5, 1_900_000_000);
        m.sign_with(&targets[0]).unwrap();
        m.sign_with(&targets[1]).unwrap();

        // Exact boundary is still valid
        assert_eq!(store.verify_manifest(&m, 4, 1_900_000_000).unwrap(), 2);

        // One second past expiration is rejected
        let err = store.verify_manifest(&m, 4, 1_900_000_001).unwrap_err();
        assert_eq!(
            err,
            TufError::ManifestExpired {
                now_unix: 1_900_000_001,
                expires_unix: 1_900_000_000
            }
        );
    }

    #[test]
    fn test_monotonic_anti_rollback_refusal() {
        let (store, _roots, targets, _ts) = provisioned_store();
        let mut m = sample_manifest(10, 2_000_000_000);
        m.sign_with(&targets[0]).unwrap();
        m.sign_with(&targets[1]).unwrap();

        // Equal version rejected
        assert_eq!(
            store.verify_manifest(&m, 10, 1_900_000_000).unwrap_err(),
            TufError::RollbackDetected {
                manifest_version: 10,
                current_version: 10
            }
        );

        // Lower version rejected
        assert_eq!(
            store.verify_manifest(&m, 12, 1_900_000_000).unwrap_err(),
            TufError::RollbackDetected {
                manifest_version: 10,
                current_version: 12
            }
        );
    }

    #[test]
    fn test_sxot_wire_roundtrip_and_tamper_refusal() {
        let (store, _roots, targets, _ts) = provisioned_store();
        let mut m = sample_manifest(11, 2_000_000_000);
        m.sign_with(&targets[0]).unwrap();
        m.sign_with(&targets[1]).unwrap();

        let wire = m.encode().unwrap();
        let decoded = store
            .verify_manifest_wire(&wire, 10, 1_900_000_000)
            .unwrap();
        assert_eq!(decoded, m);

        // Tamper 1 bit in target_sha256 field
        let mut tampered = wire.clone();
        tampered[64] ^= 0x80;
        assert_eq!(
            store
                .verify_manifest_wire(&tampered, 10, 1_900_000_000)
                .unwrap_err(),
            TufError::InvalidSignature(101)
        );

        // Bad magic
        let mut bad_magic = wire.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            OtaManifest::decode(&bad_magic).unwrap_err(),
            TufError::InvalidMagic
        );

        // Trailing garbage bytes
        let mut trailing = wire.clone();
        trailing.push(0x00);
        assert_eq!(
            OtaManifest::decode(&trailing).unwrap_err(),
            TufError::TrailingBytes
        );

        // Truncated wire
        assert_eq!(
            OtaManifest::decode(&wire[..wire.len() - 1]).unwrap_err(),
            TufError::TruncatedWire
        );
    }

    #[test]
    fn test_sxdp_delta_in_place_patch_compression_over_80_pct() {
        let old_img = make_synthetic_image(65_536, 0x1234_5678);
        let mut new_img = old_img.clone();
        // Patch 1024 bytes in the middle of a 64 KiB image
        for i in 0..1024 {
            new_img[20_000 + i] ^= 0xA5;
        }

        let delta = create_delta(&old_img, &new_img);
        // Verify > 80% size reduction (delta < 20% of target size) using integer math
        assert!(
            delta.len() * 5 < new_img.len(),
            "expected >80% reduction, got delta={} vs target={}",
            delta.len(),
            new_img.len()
        );

        let patched = apply_delta(&old_img, &delta, 128 * 1024).unwrap();
        assert_eq!(patched, new_img);
    }

    #[test]
    fn test_sxdp_delta_shifted_insertion_compression_over_80_pct() {
        let old_img = make_synthetic_image(65_536, 0xDEAD_BEEF);
        let mut new_img = Vec::with_capacity(old_img.len() + 512);
        new_img.extend_from_slice(&old_img[..17_333]);
        new_img.extend_from_slice(&make_synthetic_image(512, 0x9999));
        new_img.extend_from_slice(&old_img[17_333..]);

        let delta = create_delta(&old_img, &new_img);
        // Rolling window must still achieve > 80% size reduction despite unaligned shift!
        assert!(
            delta.len() * 5 < new_img.len(),
            "expected >80% reduction on shifted image, got delta={} vs target={}",
            delta.len(),
            new_img.len()
        );

        let patched = apply_delta(&old_img, &delta, 128 * 1024).unwrap();
        assert_eq!(patched, new_img);
    }

    #[test]
    fn test_sxdp_delta_empty_small_and_identical_images() {
        // Identical 8 KiB image -> single Copy op
        let img = make_synthetic_image(8192, 42);
        let patch = create_delta_patch(&img, &img);
        assert_eq!(patch.ops.len(), 1);
        let wire = patch.encode().unwrap();
        assert_eq!(apply_delta(&img, &wire, 16384).unwrap(), img);

        // Empty target
        let empty_delta = create_delta(&img, &[]);
        assert_eq!(apply_delta(&img, &empty_delta, 16384).unwrap(), Vec::<u8>::new());

        // Small (< BLOCK_SIZE) images
        let small_old = b"hello sexos";
        let small_new = b"hello sexos v2";
        let small_delta = create_delta(small_old, small_new);
        assert_eq!(apply_delta(small_old, &small_delta, 1024).unwrap(), small_new);
    }

    #[test]
    fn test_sxdp_wrong_source_refusal() {
        let old_img = make_synthetic_image(4096, 1);
        let mut new_img = old_img.clone();
        new_img[100] ^= 0xFF;
        let delta = create_delta(&old_img, &new_img);

        let mut wrong_source = old_img.clone();
        wrong_source[0] ^= 0x01;
        assert_eq!(
            apply_delta(&wrong_source, &delta, 8192).unwrap_err(),
            DeltaError::SourceHashMismatch
        );
    }

    #[test]
    fn test_sxdp_target_hash_mismatch_refusal() {
        let old_img = make_synthetic_image(4096, 2);
        let mut new_img = old_img.clone();
        new_img[512] ^= 0x55;
        let mut patch = create_delta_patch(&old_img, &new_img);
        patch.target_sha256[0] ^= 0x01;
        let wire = patch.encode().unwrap();

        assert_eq!(
            apply_delta(&old_img, &wire, 8192).unwrap_err(),
            DeltaError::TargetHashMismatch
        );
    }

    #[test]
    fn test_sxdp_copy_oob_and_overflow_refusal() {
        let old_img = make_synthetic_image(1024, 3);

        // Case 1: Copy past end of source
        let oob_patch = DeltaPatch {
            source_sha256: sha256(&old_img),
            target_sha256: [0u8; 32],
            expected_target_len: 2048,
            ops: vec![DeltaOp::Copy {
                src_offset: 1000,
                len: 100,
            }],
        };
        let oob_wire = oob_patch.encode().unwrap();
        assert_eq!(
            apply_delta(&old_img, &oob_wire, 4096).unwrap_err(),
            DeltaError::CopyOutOfBounds {
                src_offset: 1000,
                len: 100,
                source_len: 1024
            }
        );

        // Case 2: Arithmetic overflow on src_offset + len
        let ovf_patch = DeltaPatch {
            source_sha256: sha256(&old_img),
            target_sha256: [0u8; 32],
            expected_target_len: 16,
            ops: vec![DeltaOp::Copy {
                src_offset: u64::MAX - 4,
                len: 16,
            }],
        };
        let ovf_wire = ovf_patch.encode().unwrap();
        assert_eq!(
            apply_delta(&old_img, &ovf_wire, 4096).unwrap_err(),
            DeltaError::CopyOutOfBounds {
                src_offset: u64::MAX - 4,
                len: 16,
                source_len: 1024
            }
        );
    }

    #[test]
    fn test_sxdp_zip_bomb_cap_refusal() {
        let old_img = make_synthetic_image(1024, 4);

        // Case 1: Header claims 10 MiB output, cap is 4 KiB
        let mut ops = Vec::new();
        for _ in 0..16 {
            ops.push(DeltaOp::Copy {
                src_offset: 0,
                len: 1024,
            });
        }
        let bomb_patch = DeltaPatch {
            source_sha256: sha256(&old_img),
            target_sha256: [0u8; 32],
            expected_target_len: 16_384,
            ops: ops.clone(),
        };
        let bomb_wire = bomb_patch.encode().unwrap();
        assert_eq!(
            apply_delta(&old_img, &bomb_wire, 4096).unwrap_err(),
            DeltaError::OutputLimitExceeded {
                requested: 16_384,
                max: 4096
            }
        );

        // Case 2: Header lies (claims 2048), but ops expand to 16_384
        let lying_bomb = DeltaPatch {
            source_sha256: sha256(&old_img),
            target_sha256: [0u8; 32],
            expected_target_len: 2048,
            ops,
        };
        let lying_wire = lying_bomb.encode().unwrap();
        assert_eq!(
            apply_delta(&old_img, &lying_wire, 4096).unwrap_err(),
            DeltaError::TargetLengthMismatch {
                expected: 2048,
                actual: 3072
            }
        );
    }

    #[test]
    fn test_sxdp_malformed_op_count_and_trailing_bytes_refusal() {
        let old_img = make_synthetic_image(256, 5);
        let wire = create_delta(&old_img, &old_img);

        // Inflate op_count in header to u32::MAX to test OOM guard
        let mut bad_count = wire.clone();
        bad_count[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            DeltaPatch::decode(&bad_count).unwrap_err(),
            DeltaError::InvalidOpCount(u32::MAX)
        );

        // Trailing byte
        let mut trailing = wire.clone();
        trailing.push(0x99);
        assert_eq!(
            DeltaPatch::decode(&trailing).unwrap_err(),
            DeltaError::TrailingBytes
        );
    }

    #[test]
    fn test_end_to_end_signed_delta_ota_pipeline() {
        let (store, _roots, targets, _ts) = provisioned_store();
        let old_img = make_synthetic_image(32_768, 0xCAFE);
        let mut new_img = old_img.clone();
        for i in 0..512 {
            new_img[10_000 + i] = (i as u8).wrapping_mul(7);
        }

        let delta_wire = create_delta(&old_img, &new_img);
        let mut manifest = OtaManifest {
            role: KeyRole::Targets,
            version: 42,
            expires_unix: 2_000_000_000,
            target_version: 2026120701,
            artifact_name: String::from("x17-train-root.img"),
            source_sha256: sha256(&old_img),
            target_sha256: sha256(&new_img),
            delta_sha256: sha256(&delta_wire),
            delta_size: delta_wire.len() as u64,
            target_size: new_img.len() as u64,
            signatures: Vec::new(),
        };
        manifest.sign_with(&targets[0]).unwrap();
        manifest.sign_with(&targets[1]).unwrap();
        let manifest_wire = manifest.encode().unwrap();

        let (verified_manifest, patched) = verify_and_apply_ota(
            &store,
            &manifest_wire,
            &old_img,
            &delta_wire,
            41,
            1_900_000_000,
            65_536,
        )
        .unwrap();
        assert_eq!(verified_manifest.version, 42);
        assert_eq!(patched, new_img);

        // Tampering with delta wire fails before patching
        let mut tampered_delta = delta_wire.clone();
        let last = tampered_delta.len() - 1;
        tampered_delta[last] ^= 0x01;
        assert_eq!(
            verify_and_apply_ota(
                &store,
                &manifest_wire,
                &old_img,
                &tampered_delta,
                41,
                1_900_000_000,
                65_536,
            )
            .unwrap_err(),
            OtaError::DeltaHashMismatch
        );
    }
}
