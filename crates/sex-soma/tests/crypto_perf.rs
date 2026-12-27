// SPDX-License-Identifier: Apache-2.0
//! Correctness, edge-case, security-invariant tests and `--release` micro-benchmarks
//! for `sex_soma::blake3` and `sex_soma::ed25519`.
//!
//! Run tests:
//!   cargo test --manifest-path crates/sex-soma/Cargo.toml --release --test crypto_perf
//!
//! Run micro-benchmarks:
//!   cargo test --manifest-path crates/sex-soma/Cargo.toml --release --test crypto_perf -- --ignored --nocapture

use std::hint::black_box;
use std::time::Instant;

use sex_soma::blake3::{
    format_blake3, hash_bytes, hash_raw, parse_blake3, tree_hash_entries, Blake3Hasher,
    TreeFileEntry,
};
use sex_soma::ed25519;

fn hex_to_bytes<const N: usize>(hex: &str) -> [u8; N] {
    assert_eq!(hex.len(), N * 2);
    let b = hex.as_bytes();
    let mut out = [0u8; N];
    for i in 0..N {
        let hi = match b[i * 2] {
            b'0'..=b'9' => b[i * 2] - b'0',
            b'a'..=b'f' => b[i * 2] - b'a' + 10,
            _ => panic!("invalid hex"),
        };
        let lo = match b[i * 2 + 1] {
            b'0'..=b'9' => b[i * 2 + 1] - b'0',
            b'a'..=b'f' => b[i * 2 + 1] - b'a' + 10,
            _ => panic!("invalid hex"),
        };
        out[i] = (hi << 4) | lo;
    }
    out
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    }
}

fn bench_ns_per_op(warmup: usize, trials: usize, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        samples.push(elapsed_ns / (iters as f64));
    }
    median(&mut samples)
}

// ------------------------------------------------------------------ BLAKE3 tests

#[test]
fn blake3_official_and_large_vectors() {
    let vectors: &[(usize, &str)] = &[
        (
            0,
            "blake3:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        ),
        (
            1,
            "blake3:2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
        ),
        (
            63,
            "blake3:e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b",
        ),
        (
            64,
            "blake3:4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
        ),
        (
            65,
            "blake3:de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
        ),
        (
            1023,
            "blake3:10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11",
        ),
        (
            1024,
            "blake3:42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
        ),
        (
            1025,
            "blake3:d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
        ),
        (
            2048,
            "blake3:e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
        ),
        (
            2049,
            "blake3:5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030",
        ),
        (
            3072,
            "blake3:b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2",
        ),
        (
            5000,
            "blake3:ee78d92070de3df1c57c37002abf0a6b1a6589acdeef4d8ffac7cf3d9e8f2836",
        ),
        (
            8192,
            "blake3:aae792484c8efe4f19e2ca7d371d8c467ffb10748d8a5a1ae579948f718a2a63",
        ),
        (
            31744,
            "blake3:62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47",
        ),
        (
            65536,
            "blake3:68d647e619a930e7b1082f74f334b0c65a315725569bdc123f0ee11881717bfe",
        ),
        (
            100_000,
            "blake3:d93c23eedaf165a7e0be908ba86f1a7a520d568d2d13cde787c8580c5c72cc54",
        ),
        (
            1_048_576,
            "blake3:74cb441fd087764ca9c3694da742ebe30cbeb3060a17009ca81825c7a8d10343",
        ),
    ];

    for &(len, expected) in vectors {
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let got = hash_bytes(&data);
        assert_eq!(got, expected, "one-shot mismatch at len={len}");

        // Streaming across tricky block/chunk boundaries.
        let step_list: &[usize] = if len >= 65536 {
            &[63, 64, 1024, 1025, 4096, 16385]
        } else {
            &[1, 13, 63, 64, 65, 1023, 1024, 1025, 2049]
        };
        for &step in step_list {
            let mut h = Blake3Hasher::new();
            for chunk in data.chunks(step) {
                h.update(chunk);
            }
            let d1 = h.finalize();
            let d2 = h.finalize();
            assert_eq!(d1, d2, "finalize must be idempotent at len={len}");
            assert_eq!(
                format_blake3(&d1),
                expected,
                "streaming mismatch at len={len}, step={step}"
            );
        }
    }
}

#[test]
fn blake3_boundary_consistency_and_helpers() {
    // Mixed irregular chunk splits across 0..=4160 bytes around block/chunk boundaries.
    let data: Vec<u8> = (0..4160usize).map(|i| (i.wrapping_mul(73) ^ (i >> 3)) as u8).collect();
    let lengths = [
        0usize, 1, 2, 62, 63, 64, 65, 66, 127, 128, 129, 1022, 1023, 1024, 1025, 1026,
        2047, 2048, 2049, 3071, 3072, 3073, 4095, 4096, 4097, 4160,
    ];
    for len in lengths {
        let slice = &data[..len];
        let oneshot = hash_raw(slice);
        let mut h = Blake3Hasher::new();
        let mut off = 0usize;
        let pattern = [0usize, 1, 63, 64, 65, 1024, 17, 1023, 257];
        let mut p = 0usize;
        while off < len {
            let take = pattern[p % pattern.len()].min(len - off);
            p += 1;
            h.update(&slice[off..off + take]);
            off += take;
        }
        assert_eq!(h.finalize(), oneshot, "mixed-split mismatch at len={len}");
        let formatted = format_blake3(&oneshot);
        assert_eq!(parse_blake3(&formatted).unwrap(), oneshot);
    }

    // parse_blake3 rejections.
    let zero_hex = "0".repeat(64);
    assert!(parse_blake3(&format!("sha256:{zero_hex}")).is_err());
    assert!(parse_blake3(&format!("blake3:{}", "0".repeat(63))).is_err());
    assert!(parse_blake3(&format!("blake3:{}", "0".repeat(65))).is_err());
    assert!(parse_blake3(&format!("blake3:{}", "A".repeat(64))).is_err());
    assert!(parse_blake3(&format!("blake3:{}", "g".repeat(64))).is_err());

    // tree_hash_entries validation.
    assert!(tree_hash_entries(&[]).is_err());
    let e_a = TreeFileEntry::from_bytes("a.bin", b"alpha");
    let e_b = TreeFileEntry::from_bytes("b/c.bin", b"beta");
    assert_eq!(
        tree_hash_entries(&[e_a.clone(), e_b.clone()]).unwrap(),
        tree_hash_entries(&[e_b, e_a.clone()]).unwrap()
    );
    assert!(tree_hash_entries(&[e_a.clone(), e_a]).is_err());
    assert!(tree_hash_entries(&[TreeFileEntry::from_bytes(".hidden", b"x")]).is_err());
    assert!(tree_hash_entries(&[TreeFileEntry::from_bytes("../escape", b"x")]).is_err());
    assert!(tree_hash_entries(&[TreeFileEntry::from_bytes("/abs", b"x")]).is_err());
    assert!(tree_hash_entries(&[TreeFileEntry::from_bytes("a\\b", b"x")]).is_err());
}

// ------------------------------------------------------------------ Ed25519 tests

#[test]
fn ed25519_rfc8032_vectors_and_determinism() {
    // RFC 8032 §7.1 TEST 1
    let sk1 = hex_to_bytes::<32>("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
    let pk1 = hex_to_bytes::<32>("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a");
    let sig1 = hex_to_bytes::<64>(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
         5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    );
    assert_eq!(ed25519::public_key_from_seed(&sk1), pk1);
    assert_eq!(ed25519::sign(&sk1, b""), sig1);
    assert_eq!(ed25519::sign(&sk1, b""), sig1); // deterministic
    assert!(ed25519::verify(&pk1, b"", &sig1).is_ok());

    // RFC 8032 §7.1 TEST 2
    let sk2 = hex_to_bytes::<32>("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb");
    let pk2 = hex_to_bytes::<32>("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c");
    let sig2 = hex_to_bytes::<64>(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
         085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    );
    assert_eq!(ed25519::public_key_from_seed(&sk2), pk2);
    assert_eq!(ed25519::sign(&sk2, &[0x72]), sig2);
    assert!(ed25519::verify(&pk2, &[0x72], &sig2).is_ok());

    // RFC 8032 §7.1 TEST 3
    let sk3 = hex_to_bytes::<32>("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7");
    let pk3 = hex_to_bytes::<32>("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025");
    let sig3 = hex_to_bytes::<64>(
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
         18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    );
    assert_eq!(ed25519::public_key_from_seed(&sk3), pk3);
    assert_eq!(ed25519::sign(&sk3, &[0xaf, 0x82]), sig3);
    assert!(ed25519::verify(&pk3, &[0xaf, 0x82], &sig3).is_ok());

    // RFC 8032 §7.1 TEST SHA(ABC) (64-byte message)
    let sk_sha = hex_to_bytes::<32>("833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42");
    let pk_sha = hex_to_bytes::<32>("ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf");
    let msg_sha = hex_to_bytes::<64>(
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
         2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
    );
    let sig_sha = hex_to_bytes::<64>(
        "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b589\
         09351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704",
    );
    assert_eq!(ed25519::public_key_from_seed(&sk_sha), pk_sha);
    assert_eq!(ed25519::sign(&sk_sha, &msg_sha), sig_sha);
    assert!(ed25519::verify(&pk_sha, &msg_sha, &sig_sha).is_ok());

    // Round-trip across many seeds and message lengths (including SHA-512 block boundaries).
    for msg_len in [0usize, 1, 32, 63, 64, 65, 111, 112, 113, 127, 128, 129, 1024] {
        let mut seed = [0u8; 32];
        seed[0] = (msg_len & 0xff) as u8;
        seed[1] = ((msg_len >> 8) & 0xff) as u8;
        seed[31] = 0xa5;
        let msg: Vec<u8> = (0..msg_len).map(|i| (i * 37 + 13) as u8).collect();
        let pk = ed25519::public_key_from_seed(&seed);
        let sig = ed25519::sign(&seed, &msg);
        assert!(ed25519::verify(&pk, &msg, &sig).is_ok(), "roundtrip failed at len={msg_len}");

        // Single-bit flip in message, pk, R, or S must fail.
        if !msg.is_empty() {
            let mut bad_msg = msg.clone();
            bad_msg[0] ^= 1;
            assert!(ed25519::verify(&pk, &bad_msg, &sig).is_err());
        }
        let mut bad_sig = sig;
        bad_sig[0] ^= 1;
        assert!(ed25519::verify(&pk, &msg, &bad_sig).is_err());
        let mut bad_sig_s = sig;
        bad_sig_s[63] ^= 1;
        assert!(ed25519::verify(&pk, &msg, &bad_sig_s).is_err());
        let mut bad_pk = pk;
        bad_pk[0] ^= 1;
        assert!(ed25519::verify(&bad_pk, &msg, &sig).is_err());
    }
}

#[test]
fn ed25519_malleability_and_non_canonical_rejections() {
    // l = 2^252 + 27742317777372353535851937790883648493
    const L_BYTES: [u8; 32] = [
        0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58,
        0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
    ];

    let sk = hex_to_bytes::<32>("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
    let pk = ed25519::public_key_from_seed(&sk);
    let sig = ed25519::sign(&sk, b"soma-malleability-check");
    assert!(ed25519::verify(&pk, b"soma-malleability-check", &sig).is_ok());

    // Non-canonical S = S + l must be rejected.
    let mut sig_plus_l = sig;
    let mut carry = 0u16;
    for i in 0..32 {
        let sum = sig_plus_l[32 + i] as u16 + L_BYTES[i] as u16 + carry;
        sig_plus_l[32 + i] = sum as u8;
        carry = sum >> 8;
    }
    assert_eq!(carry, 0, "S + l should fit in 32 bytes");
    assert!(ed25519::verify(&pk, b"soma-malleability-check", &sig_plus_l).is_err());

    // S = l exactly and S = 0xff..ff must be rejected.
    let mut sig_l = sig;
    sig_l[32..64].copy_from_slice(&L_BYTES);
    assert!(ed25519::verify(&pk, b"soma-malleability-check", &sig_l).is_err());
    let mut sig_max = sig;
    sig_max[32..64].fill(0xff);
    assert!(ed25519::verify(&pk, b"soma-malleability-check", &sig_max).is_err());

    // Non-canonical y = p (= 2^255 - 19) and y = 2^255 - 1 must be rejected for both A and R.
    let mut y_eq_p = [0xffu8; 32];
    y_eq_p[0] = 0xed;
    y_eq_p[31] = 0x7f;
    let mut y_max = [0xffu8; 32];
    y_max[31] = 0x7f;
    // Negative zero: y = 1 (x = 0) with sign bit 1.
    let mut neg_zero_id = [0u8; 32];
    neg_zero_id[0] = 1;
    neg_zero_id[31] = 0x80;
    // Negative zero: y = p - 1 (x = 0) with sign bit 1.
    let mut neg_zero_ord2 = [0xffu8; 32];
    neg_zero_ord2[0] = 0xec;
    neg_zero_ord2[31] = 0xff;
    // Non-canonical y = p + 1 (= 2^255 - 18).
    let mut y_p_plus_1 = [0xffu8; 32];
    y_p_plus_1[0] = 0xee;
    y_p_plus_1[31] = 0x7f;

    for bad_pt in [y_eq_p, y_p_plus_1, y_max, neg_zero_id, neg_zero_ord2] {
        assert!(ed25519::verify(&bad_pt, b"msg", &sig).is_err());
        let mut bad_r = sig;
        bad_r[..32].copy_from_slice(&bad_pt);
        assert!(ed25519::verify(&pk, b"msg", &bad_r).is_err());
    }

    // Small-order A and R (identity (0, 1) and order-2 (0, -1)) forgery attempt must fail.
    let mut identity = [0u8; 32];
    identity[0] = 1;
    let mut order2 = [0xffu8; 32];
    order2[0] = 0xec;
    order2[31] = 0x7f;
    let mut forged = [0u8; 64];
    forged[..32].copy_from_slice(&identity);
    // Forgery for identity pk: [0]B == I + [k]I = I.
    assert!(
        ed25519::verify(&identity, b"forge", &forged).is_err(),
        "identity public key forgery must be rejected"
    );
    let mut forged_r_ord2 = [0u8; 64];
    forged_r_ord2[..32].copy_from_slice(&order2);
    assert!(
        ed25519::verify(&identity, b"forge", &forged_r_ord2).is_err(),
        "small-order identity/order-2 forgery must be rejected"
    );
}

// ------------------------------------------------------------------ Micro-benchmarks

#[test]
#[ignore = "run explicitly with -- --ignored --nocapture"]
fn bench_crypto_release() {
    let sizes: &[(usize, &str, usize)] = &[
        (64, "64B", 2000),
        (1024, "1KiB", 500),
        (65536, "64KiB", 20),
        (1_048_576, "1MiB", 2),
    ];

    println!("=== BLAKE3 micro-bench (release, black_box, warmup + median of 7) ===");
    for &(len, label, iters) in sizes {
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let ns = bench_ns_per_op(10, 7, iters, || {
            let out = hash_raw(black_box(&data));
            black_box(out);
        });
        let mib_s = (len as f64) / (1024.0 * 1024.0) / (ns * 1e-9);
        println!("  BLAKE3 {label:>5}: {ns:>10.1} ns/op  ({mib_s:>8.2} MiB/s)");
    }

    let seed = hex_to_bytes::<32>("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
    let msg = [0x42u8; 64];
    let pk = ed25519::public_key_from_seed(&seed);
    let sig = ed25519::sign(&seed, &msg);

    println!("=== Ed25519 micro-bench (release, black_box, warmup + median of 7) ===");
    let keygen_ns = bench_ns_per_op(5, 7, 50, || {
        let out = ed25519::public_key_from_seed(black_box(&seed));
        black_box(out);
    });
    println!(
        "  Ed25519 keygen: {:>8.2} us/op  ({:>8.1} ops/s)",
        keygen_ns / 1e3,
        1e9 / keygen_ns
    );

    let sign_ns = bench_ns_per_op(5, 7, 50, || {
        let out = ed25519::sign(black_box(&seed), black_box(&msg));
        black_box(out);
    });
    println!(
        "  Ed25519 sign  : {:>8.2} us/op  ({:>8.1} ops/s)",
        sign_ns / 1e3,
        1e9 / sign_ns
    );

    let verify_ns = bench_ns_per_op(5, 7, 50, || {
        let out = ed25519::verify(black_box(&pk), black_box(&msg), black_box(&sig));
        black_box(out.is_ok());
    });
    println!(
        "  Ed25519 verify: {:>8.2} us/op  ({:>8.1} ops/s)",
        verify_ns / 1e3,
        1e9 / verify_ns
    );
}
