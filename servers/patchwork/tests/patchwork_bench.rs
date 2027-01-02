// SPDX-License-Identifier: GPL-3.0-only
//! Release `black_box` performance benchmarks for `patchwork`.

use core::hint::black_box;
use std::time::Instant;

use patchwork::hybrid_ota::{HybridOtaManifest, HybridOtaVerifier, RootDelegation};
use patchwork::ota_delta_server::{
    constant_time_eq, sha256, DeltaChunkPlan, OtaChannel, OtaFeedClient, SignedOtaManifest,
    TrustedOtaKey, DEFAULT_DELTA_CHUNK_BYTES,
};
use sex_crypt::hybrid::{HybridSignKey, RootSignKey};

fn make_image(len: usize, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for _ in 0..len {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push((x >> 33) as u8);
    }
    out
}

fn bench_ns<F: FnMut()>(iters: u64, mut f: F) -> f64 {
    // Warmup
    f();
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    elapsed.as_nanos() as f64 / iters as f64
}

#[test]
fn bench_patchwork_hot_paths() {
    let scale = if cfg!(debug_assertions) { 1u64 } else { 10u64 };
    let img_len = if cfg!(debug_assertions) {
        256 * 1024
    } else {
        4 * 1024 * 1024
    };

    // 4 MiB image (release) with 50% unchanged leading prefix, 10% patched middle, 40% unchanged tail.
    let slot_a = make_image(img_len, 0x11);
    let mut target_10pct = slot_a.clone();
    let patch_start = img_len / 2;
    let patch_end = patch_start + img_len / 10;
    for b in &mut target_10pct[patch_start..patch_end] {
        *b ^= 0xA5;
    }

    // 4 MiB image with 50% patched (for wire/digest stress).
    let mut target_50pct = slot_a.clone();
    for chunk_idx in (0..(img_len / DEFAULT_DELTA_CHUNK_BYTES)).step_by(2) {
        let s = chunk_idx * DEFAULT_DELTA_CHUNK_BYTES;
        let e = (s + DEFAULT_DELTA_CHUNK_BYTES).min(img_len);
        for b in &mut target_50pct[s..e] {
            *b ^= 0x5A;
        }
    }

    let plan_10pct = DeltaChunkPlan::from_images(&slot_a, &target_10pct, DEFAULT_DELTA_CHUNK_BYTES);
    let plan_50pct = DeltaChunkPlan::from_images(&slot_a, &target_50pct, DEFAULT_DELTA_CHUNK_BYTES);
    let wire_50pct = plan_50pct.to_bytes();

    // 1. canonical_digest (50% patched, ~2 MiB patch bytes)
    let ns_plan_digest = bench_ns(2 * scale, || {
        let d = black_box(&plan_50pct).canonical_digest();
        black_box(d);
    });

    // 2. to_bytes (50% patched, ~2 MiB wire payload)
    let ns_to_bytes = bench_ns(5 * scale, || {
        let w = black_box(&plan_50pct).to_bytes();
        black_box(w.len());
    });

    // 3. from_bytes (~2 MiB wire payload)
    let ns_from_bytes = bench_ns(5 * scale, || {
        let p = DeltaChunkPlan::from_bytes(black_box(&wire_50pct)).unwrap();
        black_box(p.chunks.len());
    });

    // 4. from_images (4 MiB, 10% modified in middle)
    let ns_from_images = bench_ns(scale, || {
        let p = DeltaChunkPlan::from_images(
            black_box(&slot_a),
            black_box(&target_10pct),
            DEFAULT_DELTA_CHUNK_BYTES,
        );
        black_box(p.chunks.len());
    });

    // 5. apply_to_standby (4 MiB, 50% unchanged leading prefix + 10% patch + 40% copy)
    let ns_apply_standby = bench_ns(scale, || {
        let out = black_box(&plan_10pct)
            .apply_to_standby(black_box(&slot_a), img_len * 2)
            .unwrap();
        black_box(out.len());
    });

    // 6. stage_hotswap_delta (end-to-end with 128 keys + Ed25519 + 4 MiB image)
    let mut keys_seeds = Vec::with_capacity(128);
    let base_client_template = {
        let mut c = OtaFeedClient::new(OtaChannel::Stable, 10, sha256(&slot_a))
            .with_signature_threshold(2)
            .unwrap()
            .with_max_image_bytes(img_len * 2);
        for i in 0..128u32 {
            let mut seed = [0u8; 32];
            seed[..4].copy_from_slice(&i.to_le_bytes());
            seed[4] = 0x5E;
            let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed));
            let id = format!("rel-key-{i:04}");
            c.add_trusted_key(TrustedOtaKey::active_ed25519(id.clone(), *kp.pk, None))
                .unwrap();
            keys_seeds.push((id, seed));
        }
        c
    };

    let mut manifest = SignedOtaManifest::from_plan("2026.12.99", OtaChannel::Stable, 15, &plan_10pct);
    manifest.sign_with_ed25519(&keys_seeds[73].0, &keys_seeds[73].1);
    manifest.sign_with_ed25519(&keys_seeds[119].0, &keys_seeds[119].1);

    let ns_stage_hotswap = bench_ns(scale, || {
        let mut c = base_client_template.clone();
        let staged = c
            .stage_hotswap_delta(
                black_box(&manifest),
                black_box(&plan_10pct),
                black_box(&slot_a),
            )
            .unwrap();
        black_box(staged.image_bytes.len());
    });

    // 7. verify_manifest (2-of-128 Ed25519)
    let ns_verify_manifest = bench_ns(20 * scale, || {
        let r = base_client_template
            .verify_manifest(black_box(&manifest))
            .unwrap();
        black_box(r.manifest_digest);
    });

    // 8. SignedOtaManifest::canonical_digest tight loop
    let ns_manifest_digest = bench_ns(2000 * scale, || {
        let d = black_box(&manifest).canonical_digest();
        black_box(d);
    });

    // 9. HybridOtaManifest::manifest_sha384 tight loop
    let root_sk = RootSignKey::from_seeds([0xA1; 32], [0xA2; 32], [0xA3; 32], [0xA4; 32]);
    let rel_sk = HybridSignKey::from_seeds([0x21; 32], [0x61; 32]);
    let del = RootDelegation::issue(
        &root_sk,
        "rel-hybrid-bench",
        OtaChannel::Stable,
        1,
        100,
        rel_sk.verifying_key(),
    )
    .unwrap();
    let mut hybrid_verifier = HybridOtaVerifier::new(root_sk.verifying_key(), OtaChannel::Stable, 1, 5);
    hybrid_verifier.install_delegation(del).unwrap();

    let mut hybrid_manifest = HybridOtaManifest::new(OtaChannel::Stable, "2026.12.99", 15, &target_10pct);
    hybrid_manifest.sign_with("rel-hybrid-bench", &rel_sk).unwrap();

    let ns_hybrid_sha384 = bench_ns(2000 * scale, || {
        let d = black_box(&hybrid_manifest).manifest_sha384();
        black_box(d);
    });

    // 10. HybridOtaVerifier::verify_manifest_and_image on tampered 4 MiB image
    let mut tampered_img = target_10pct.clone();
    tampered_img[img_len - 1] ^= 0x01;
    let ns_hybrid_tampered_img = bench_ns(scale, || {
        let res = hybrid_verifier.verify_manifest_and_image(
            black_box(&hybrid_manifest),
            black_box(&tampered_img),
        );
        assert!(res.is_err());
        black_box(res.is_err());
    });

    // 11. constant_time_eq tight loop
    let h1 = sha256(b"digest-a");
    let h2 = h1;
    let ns_ct_eq = bench_ns(50_000 * scale, || {
        let eq = constant_time_eq(black_box(&h1), black_box(&h2));
        black_box(eq);
    });

    println!("=== PATCHWORK BENCH ({} KiB image, scale={}) ===", img_len / 1024, scale);
    println!("  delta_plan_canonical_digest_50pct : {:10.1} us", ns_plan_digest / 1e3);
    println!("  delta_plan_to_bytes_50pct         : {:10.1} us", ns_to_bytes / 1e3);
    println!("  delta_plan_from_bytes_50pct       : {:10.1} us", ns_from_bytes / 1e3);
    println!("  delta_plan_from_images_10pct      : {:10.1} us", ns_from_images / 1e3);
    println!("  delta_plan_apply_standby_10pct    : {:10.1} us", ns_apply_standby / 1e3);
    println!("  stage_hotswap_delta_ed25519_10pct : {:10.1} us", ns_stage_hotswap / 1e3);
    println!("  verify_manifest_ed25519_128keys   : {:10.1} us", ns_verify_manifest / 1e3);
    println!("  manifest_canonical_digest         : {:10.1} ns", ns_manifest_digest);
    println!("  hybrid_manifest_sha384            : {:10.1} ns", ns_hybrid_sha384);
    println!("  hybrid_verify_tampered_img_4mib   : {:10.1} us", ns_hybrid_tampered_img / 1e3);
    println!("  constant_time_eq_32               : {:10.2} ns", ns_ct_eq);
}
