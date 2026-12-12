// SPDX-License-Identifier: Apache-2.0
use std::collections::BTreeMap;
use std::mem::{align_of, size_of};

use sex_soma::{
    build_signing_preimage, canonical_json_string, content_digest_raw, content_hash, ed25519,
    evaluate_gate, format_public_key, hash_bytes, hash_raw, parse_and_validate_json,
    parse_and_validate_toml, parse_json, sign_document_value, tree_hash_entries,
    verify_craft_bundle, verify_document_signature, verify_receipt_for_promotion,
    AttestationLevel, BaseModelRef, BaseSpineArena, Blake3Hasher, CraftDeltaArena, DocumentKind,
    HostProfile, JournalAction, JsonValue, MountPolicy, SomaDocument, SomaEpochArena, SomaError,
    StagedEpochCandidate, StagingGatePolicy, TreeFileEntry, UnifiedMemoryRegionDesc,
    HUGE_PAGE_2MIB,
};

const DEMO_MANIFEST_TOML: &str = r#"schema = "soma.manifest/0.1"
bundle = "demo"
active_epoch = 1
active_epoch_hash = "blake3:6ff32cace856460503f3802e3668f9de359da7820d8c876783a522bb2f8b8eb2"
previous_epoch = 0
updated_at = "2026-12-05T17:06:01Z"
"#;

const DEMO_EPOCH_0_TOML: &str = r#"schema = "soma.epoch/0.1"
epoch = 0
created_at = "2026-12-05T16:00:00Z"
reason = "genesis: base only"

[spine]
model_id = "example/base-model-mlx-4bit"
hash = "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2"
quantization = "mlx-4bit"
"#;

const DEMO_EPOCH_1_TOML: &str = r#"schema = "soma.epoch/0.1"
epoch = 1
parent = 0
parent_hash = "blake3:2b93554c05377dd8c96d9950998f8245a6dfd8517cde225f7ee5fe858e0604c9"
created_at = "2026-12-05T17:06:00Z"
reason = "mount rust-nostd 0.1.0"

[spine]
model_id = "example/base-model-mlx-4bit"
hash = "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2"
quantization = "mlx-4bit"

[[crafts]]
name = "rust-nostd"
version = "0.1.0"
hash = "blake3:65afb293a177fb0e366a4c9e8b3394a7d62e70165049126db7075fbc3887bf37"
mount = "on_demand"

[[receipts]]
hash = "blake3:a6212688c684ebc0efc82c30e0b080a17fcd66176c6b7cdf198e62742d919625"
path = "crafts/rust-nostd.craft/receipts/self.json"
suite = "soma-coding@0.1.0"
level = "self"

[scores]
pass_rate = 0.625
general_pass_rate = 0.81
"#;

const DEMO_CRAFT_TOML: &str = r#"schema = "soma.craft/0.1"
name = "rust-nostd"
version = "0.1.0"
kind = "lora"
description = "no_std Rust: allocator-free idioms, panic handlers, linker errors"
license = "Apache-2.0"
created_at = "2026-12-05T17:00:00Z"

[base]
model_id = "example/base-model-mlx-4bit"
hash = "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2"
quantization = "mlx-4bit"

[adapter]
format = "mlx-lora"
rank = 16
alpha = 32.0
target_modules = [
    "q_proj",
    "v_proj",
]
layers = "all"
fused = false

[[files]]
path = "adapters/adapter_config.json"
size = 28
hash = "blake3:4ef2e2eebbd0ef1bde0aa11354422e02a94b3aadfe7a49bd82a2077d3cdbf24d"
role = "config"

[[files]]
path = "adapters/adapters.safetensors"
size = 64
hash = "blake3:4d006976636a8696d909a630a4081aad4d7c50f81afdee04020bf05086ab6a55"
role = "weights"

[router]
domains = [
    "rust",
]
keywords = [
    "no_std",
    "panic_handler",
    "alloc",
]
exclusive_group = "lang"

[provenance]
author = "example"
method = "lora-sft"
data = "private repo history, stays local"
tool = "mlx-recover 0.1.0"
"#;

const DEMO_RECEIPT_JSON: &str = r#"{
  "schema": "soma.receipt/0.1",
  "subject": {
    "kind": "craft",
    "name": "rust-nostd",
    "version": "0.1.0",
    "hash": "blake3:65afb293a177fb0e366a4c9e8b3394a7d62e70165049126db7075fbc3887bf37"
  },
  "base": {
    "model_id": "example/base-model-mlx-4bit",
    "hash": "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2",
    "quantization": "mlx-4bit"
  },
  "suite": {
    "id": "soma-coding",
    "version": "0.1.0",
    "hash": "blake3:1869e3f1f851d0c30e87a4f731e2ff77cc079965e490b9056f32ea97f0edef04",
    "visibility": "public",
    "tasks": 8
  },
  "attestation": {
    "level": "self",
    "verifier_id": "example-local-rig",
    "sandbox": {
      "kind": "none",
      "network": false
    }
  },
  "results": {
    "primary_metric": "pass_rate",
    "baseline": {
      "pass_rate": 0.5,
      "general_pass_rate": 0.81
    },
    "candidate": {
      "pass_rate": 0.625,
      "general_pass_rate": 0.81
    },
    "baseline_report": "blake3:1df32648d4a1e39114fce8f3185f79d83c7fde114a0132d38906691b5f12ac76",
    "candidate_report": "blake3:0aa98ad440818527354bc4974cb0b9eeee1b56f5b599466842de125a7fe4469d"
  },
  "gate": {
    "passed": true,
    "policy": {
      "min_delta": 0.02,
      "max_regression": 0.01
    }
  },
  "issued_at": "2026-12-05T17:05:00Z",
  "reproduce": {
    "command": "python -m evals.run --endpoint {endpoint} --out {out}"
  }
}"#;

const DEMO_EVAL_BASELINE_JSON: &str = r#"{
  "schema": "soma.eval_report/0.1",
  "suite": {
    "id": "soma-coding",
    "version": "0.1.0",
    "hash": "blake3:1869e3f1f851d0c30e87a4f731e2ff77cc079965e490b9056f32ea97f0edef04",
    "visibility": "public",
    "tasks": 8
  },
  "target": {
    "model": "default",
    "base_hash": "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2",
    "crafts": [],
    "sampling": {
      "temperature": 0.0,
      "seed": 0,
      "max_tokens": 2048,
      "samples": 1
    }
  },
  "environment": {
    "runner": "evals 0.1.0",
    "os": "macos",
    "arch": "arm64",
    "tools": {
      "rustc": "1.91.0"
    },
    "sandbox": {
      "kind": "none",
      "network": false
    }
  },
  "metrics": {
    "pass_rate": 0.5,
    "general_pass_rate": 0.81
  },
  "tasks": [
    { "id": "task-000", "score": 1.0, "kind": "compile", "failure": null },
    { "id": "task-001", "score": 1.0, "kind": "compile", "failure": null },
    { "id": "task-002", "score": 1.0, "kind": "compile", "failure": null },
    { "id": "task-003", "score": 1.0, "kind": "compile", "failure": null },
    { "id": "task-004", "score": 0.0, "kind": "compile", "failure": "test_failed" },
    { "id": "task-005", "score": 0.0, "kind": "compile", "failure": "test_failed" },
    { "id": "task-006", "score": 0.0, "kind": "compile", "failure": "test_failed" },
    { "id": "task-007", "score": 0.0, "kind": "compile", "failure": "test_failed" }
  ],
  "started_at": "2026-12-05T17:01:00Z",
  "finished_at": "2026-12-05T17:04:00Z"
}"#;

fn hex_to_bytes<const N: usize>(hex: &str) -> [u8; N] {
    assert_eq!(hex.len(), N * 2);
    let b = hex.as_bytes();
    let mut out = [0u8; N];
    for i in 0..N {
        let hi = match b[i * 2] {
            b'0'..=b'9' => b[i * 2] - b'0',
            b'a'..=b'f' => b[i * 2] - b'a' + 10,
            _ => panic!("bad hex"),
        };
        let lo = match b[i * 2 + 1] {
            b'0'..=b'9' => b[i * 2 + 1] - b'0',
            b'a'..=b'f' => b[i * 2 + 1] - b'a' + 10,
            _ => panic!("bad hex"),
        };
        out[i] = (hi << 4) | lo;
    }
    out
}

#[test]
fn test_blake3_official_vectors() {
    // Official BLAKE3 test vectors across block (64B) and chunk (1024B) boundaries
    // and multi-chunk Merkle trees; byte i is i % 251.
    let want = [
        (0usize, "blake3:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
        (1, "blake3:2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"),
        (63, "blake3:e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b"),
        (64, "blake3:4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"),
        (65, "blake3:de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"),
        (1023, "blake3:10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11"),
        (1024, "blake3:42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"),
        (1025, "blake3:d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"),
        (2048, "blake3:e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"),
        (2049, "blake3:5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"),
        (3072, "blake3:b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2"),
        (5000, "blake3:ee78d92070de3df1c57c37002abf0a6b1a6589acdeef4d8ffac7cf3d9e8f2836"),
        (8192, "blake3:aae792484c8efe4f19e2ca7d371d8c467ffb10748d8a5a1ae579948f718a2a63"),
        (31744, "blake3:62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47"),
        (100_000, "blake3:d93c23eedaf165a7e0be908ba86f1a7a520d568d2d13cde787c8580c5c72cc54"),
    ];
    for (n, expected) in want {
        let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        assert_eq!(hash_bytes(&data), expected, "one-shot {n} bytes");
        for chunk in [1usize, 7, 64, 1000, 1024, 4097] {
            let mut h = Blake3Hasher::new();
            for part in data.chunks(chunk) {
                h.update(part);
            }
            assert_eq!(
                sex_soma::format_blake3(&h.finalize()),
                expected,
                "streaming {n} bytes in {chunk}B chunks"
            );
        }
    }
    let big: Vec<u8> = (0..5000usize).map(|i| (i % 251) as u8).collect();
    let mut h = Blake3Hasher::new();
    h.update(&big);
    assert_eq!(h.finalize(), hash_raw(&big));
}

#[test]
fn test_rfc8785_canonical_json_and_utf16_sort() {
    // Verify ECMAScript number formatting + UTF-16 code unit key sorting.
    let doc = parse_json(
        r#"{"b":[1,2.5,true,null],"a":"q\"\\\n\u0001é","€":1,"\ud83d\ude00":2,"aa":{"z":1e21,"y":-0.0}}"#,
    )
    .expect("valid json");
    let want = "{\"a\":\"q\\\"\\\\\\n\\u0001é\",\"aa\":{\"y\":0,\"z\":1e+21},\"b\":[1,2.5,true,null],\"€\":1,\"😀\":2}";
    let canon = canonical_json_string(&doc).expect("canonicalize");
    assert_eq!(canon, want);
    assert_eq!(
        hash_bytes(canon.as_bytes()),
        "blake3:cc8b4fa0db1d1a2b22b28a781bece217c1ea2094d598c5fec381b2ffb0cfc3ff"
    );

    // UTF-16 code unit ordering: U+D83D (high surrogate) < U+FFFD even though UTF-8 is opposite.
    let raw = r#"{"b":32.0,"a":-0.0,"c":0.5,"d":1e20,"e":1e21,"f":1e-6,"g":1e-7,"\uD83D\uDE00":1,"\uFFFD":2}"#;
    let val = parse_json(raw).expect("valid json");
    let canon2 = canonical_json_string(&val).expect("canonicalize");
    assert_eq!(
        canon2,
        "{\"a\":0,\"b\":32,\"c\":0.5,\"d\":100000000000000000000,\"e\":1e+21,\"f\":0.000001,\"g\":1e-7,\"😀\":1,\"\u{FFFD}\":2}"
    );

    assert_eq!(
        canonical_json_string(&JsonValue::Float(f64::NAN)),
        Err(SomaError::NonFiniteFloat)
    );
    assert_eq!(
        canonical_json_string(&JsonValue::Float(f64::INFINITY)),
        Err(SomaError::NonFiniteFloat)
    );
}

#[test]
fn test_ed25519_rfc8032_vectors_and_soma_preimage() {
    // RFC 8032 §7.1 TEST 1 (empty message)
    let sk1 = hex_to_bytes::<32>("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
    let pk1 = hex_to_bytes::<32>("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a");
    let sig1 = hex_to_bytes::<64>(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
         5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    );
    assert_eq!(ed25519::public_key_from_seed(&sk1), pk1);
    assert_eq!(ed25519::sign(&sk1, b""), sig1);
    ed25519::verify(&pk1, b"", &sig1).expect("RFC 8032 vector 1 verify");

    // RFC 8032 §7.1 TEST 2 (1-byte message 0x72)
    let sk2 = hex_to_bytes::<32>("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb");
    let pk2 = hex_to_bytes::<32>("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c");
    let sig2 = hex_to_bytes::<64>(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
         085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    );
    assert_eq!(ed25519::public_key_from_seed(&sk2), pk2);
    assert_eq!(ed25519::sign(&sk2, &[0x72]), sig2);
    ed25519::verify(&pk2, &[0x72], &sig2).expect("RFC 8032 vector 2 verify");

    // RFC 8032 §7.1 TEST 3 (2-byte message 0xaf82)
    let sk3 = hex_to_bytes::<32>("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7");
    let pk3 = hex_to_bytes::<32>("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025");
    let sig3 = hex_to_bytes::<64>(
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
         18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    );
    assert_eq!(ed25519::public_key_from_seed(&sk3), pk3);
    assert_eq!(ed25519::sign(&sk3, &[0xaf, 0x82]), sig3);
    ed25519::verify(&pk3, &[0xaf, 0x82], &sig3).expect("RFC 8032 vector 3 verify");

    // Tampered message fails.
    assert!(ed25519::verify(&pk3, &[0xaf, 0x83], &sig3).is_err());

    // SOMA signing preimage & document round-trip.
    let (_, manifest_val) = parse_and_validate_toml(DEMO_MANIFEST_TOML, Some(DocumentKind::Manifest))
        .expect("demo manifest");
    let digest = content_digest_raw(&manifest_val).expect("digest");
    let preimage = build_signing_preimage("soma.manifest/0.1", &digest);
    assert!(preimage.starts_with(b"soma-sig-v0.1:soma.manifest/0.1:"));
    assert_eq!(preimage.len(), b"soma-sig-v0.1:soma.manifest/0.1:".len() + 32);

    let signed = sign_document_value(&manifest_val, &sk1).expect("sign manifest");
    // Adding signature MUST NOT change content_hash!
    assert_eq!(
        content_hash(&signed).unwrap(),
        content_hash(&manifest_val).unwrap()
    );
    let pk1_str = format_public_key(&pk1);
    let signer = verify_document_signature(&signed, Some(&[pk1_str.as_str()])).expect("verify");
    assert_eq!(signer, pk1_str);
    // Untrusted signer fails.
    let pk2_str = format_public_key(&pk2);
    assert!(verify_document_signature(&signed, Some(&[pk2_str.as_str()])).is_err());
}

#[test]
fn test_demo_soma_golden_hashes_and_validation() {
    let (_e0, e0_val) = parse_and_validate_toml(DEMO_EPOCH_0_TOML, Some(DocumentKind::Epoch))
        .expect("epoch_0000");
    assert_eq!(
        content_hash(&e0_val).unwrap(),
        "blake3:2b93554c05377dd8c96d9950998f8245a6dfd8517cde225f7ee5fe858e0604c9"
    );

    let (_e1, e1_val) = parse_and_validate_toml(DEMO_EPOCH_1_TOML, Some(DocumentKind::Epoch))
        .expect("epoch_0001");
    assert_eq!(
        content_hash(&e1_val).unwrap(),
        "blake3:6ff32cace856460503f3802e3668f9de359da7820d8c876783a522bb2f8b8eb2"
    );

    let (m_doc, _m_val) = parse_and_validate_toml(DEMO_MANIFEST_TOML, Some(DocumentKind::Manifest))
        .expect("manifest");
    if let SomaDocument::Manifest(m) = m_doc {
        assert_eq!(m.active_epoch, 1);
        assert_eq!(m.active_epoch_hash, content_hash(&e1_val).unwrap());
    } else {
        panic!("expected manifest");
    }

    let (_c, c_val) = parse_and_validate_toml(DEMO_CRAFT_TOML, Some(DocumentKind::Craft))
        .expect("craft");
    let chash = content_hash(&c_val).unwrap();
    assert_eq!(
        chash,
        "blake3:65afb293a177fb0e366a4c9e8b3394a7d62e70165049126db7075fbc3887bf37"
    );

    // Verify craft payload files against craft.toml exact sizes and BLAKE3 hashes.
    let cfg_bytes = b"{\"rank\": 16, \"alpha\": 32.0}\n";
    let weight_bytes = [0u8; 64];
    verify_craft_bundle(
        &c_val,
        &[
            ("adapters/adapter_config.json", cfg_bytes),
            ("adapters/adapters.safetensors", &weight_bytes),
        ],
        Some(&chash),
        Some("blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2"),
        None,
    )
    .expect("demo craft payload verifies");

    let (_b, b_val) =
        parse_and_validate_json(DEMO_EVAL_BASELINE_JSON, Some(DocumentKind::EvalReport))
            .expect("baseline eval_report");
    assert_eq!(
        content_hash(&b_val).unwrap(),
        "blake3:1df32648d4a1e39114fce8f3185f79d83c7fde114a0132d38906691b5f12ac76"
    );

    let (_r, r_val) = parse_and_validate_json(DEMO_RECEIPT_JSON, Some(DocumentKind::Receipt))
        .expect("receipt");
    assert_eq!(
        content_hash(&r_val).unwrap(),
        "blake3:a6212688c684ebc0efc82c30e0b080a17fcd66176c6b7cdf198e62742d919625"
    );
    verify_receipt_for_promotion(
        &r_val,
        &chash,
        "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2",
        AttestationLevel::SelfClaim,
        None,
    )
    .expect("demo receipt passes promotion check");
}

#[test]
fn test_strict_schema_rejections_and_ext_table() {
    // 1. Unknown top-level key outside [ext] rejected.
    let bad_manifest = format!("{DEMO_MANIFEST_TOML}rogue_field = \"nope\"\n");
    assert!(matches!(
        parse_and_validate_toml(&bad_manifest, None),
        Err(SomaError::UnknownKey { ref key, .. }) if key == "rogue_field"
    ));

    // 2. [ext] is allowed and hashed into content_hash.
    let with_ext = format!("{DEMO_MANIFEST_TOML}\n[ext]\ncustom = 42\n");
    let (_, val_orig) = parse_and_validate_toml(DEMO_MANIFEST_TOML, None).unwrap();
    let (_, val_ext) = parse_and_validate_toml(&with_ext, None).unwrap();
    assert_ne!(
        content_hash(&val_orig).unwrap(),
        content_hash(&val_ext).unwrap()
    );

    // 3. Unsupported schema version rejected.
    let v02 = DEMO_MANIFEST_TOML.replace("soma.manifest/0.1", "soma.manifest/0.2");
    assert!(matches!(
        parse_and_validate_toml(&v02, None),
        Err(SomaError::UnsupportedSchemaVersion { ref found, .. }) if found == "0.2"
    ));

    // 4. Native TOML datetime rejected.
    let native_dt = DEMO_MANIFEST_TOML.replace("\"2026-12-05T17:06:01Z\"", "2026-12-05T17:06:01Z");
    assert!(matches!(
        parse_and_validate_toml(&native_dt, None),
        Err(SomaError::NativeTomlDatetimeNotAllowed(_))
    ));

    // 5. Epoch with parent but missing parent_hash rejected.
    let bad_epoch = DEMO_EPOCH_0_TOML.replace("epoch = 0", "epoch = 1\nparent = 0");
    assert!(matches!(
        parse_and_validate_toml(&bad_epoch, None),
        Err(SomaError::MissingRequiredField { field: "parent_hash", .. })
    ));

    // 6. Craft unsafe file format rejected (Rule 2).
    let unsafe_craft = DEMO_CRAFT_TOML.replace("adapters/adapters.safetensors", "adapters/evil.pkl");
    let (_, unsafe_val) = parse_and_validate_toml(&unsafe_craft, Some(DocumentKind::Craft)).unwrap();
    let err = verify_craft_bundle(&unsafe_val, &[], None, None, None).unwrap_err();
    assert!(matches!(err, SomaError::UnsafeCraftFormat(_)));

    // 7. Contradictory receipt (gate.passed = true while candidate regressed) rejected.
    let bad_receipt = DEMO_RECEIPT_JSON.replace("\"pass_rate\": 0.625", "\"pass_rate\": 0.1");
    let (_, bad_r_val) = parse_and_validate_json(&bad_receipt, Some(DocumentKind::Receipt)).unwrap();
    let err = verify_receipt_for_promotion(
        &bad_r_val,
        "blake3:65afb293a177fb0e366a4c9e8b3394a7d62e70165049126db7075fbc3887bf37",
        "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2",
        AttestationLevel::SelfClaim,
        None,
    )
    .unwrap_err();
    assert!(matches!(err, SomaError::ReceiptGateError(_)));
}

#[test]
fn test_tree_hash_entries() {
    let e1 = TreeFileEntry::from_bytes("weights/model.safetensors", b"weights-bytes");
    let e2 = TreeFileEntry::from_bytes("config.json", b"{\"hidden\":4096}");
    let h1 = tree_hash_entries(&[e1.clone(), e2.clone()]).unwrap();
    // Order-independent (sorted by path bytes).
    let h2 = tree_hash_entries(&[e2, e1]).unwrap();
    assert_eq!(h1, h2);
    // Rejects dotfiles.
    let dot = TreeFileEntry::from_bytes(".DS_Store", b"x");
    assert!(tree_hash_entries(&[dot]).is_err());
}

#[test]
fn test_soma_epoch_arena_pku_unified_flip_gate_and_rollback() {
    assert_eq!(size_of::<UnifiedMemoryRegionDesc>(), 64);
    assert_eq!(align_of::<UnifiedMemoryRegionDesc>(), 64);

    // Reject non-2 MiB aligned VA.
    assert!(matches!(
        UnifiedMemoryRegionDesc::new_sealed_ro(
            0x1000_0000 + 4096,
            1024,
            1,
            HostProfile::AmdTufA14Unified32G,
        ),
        Err(SomaError::ArenaLayoutError(_))
    ));

    let base_hash = "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2";
    let spine_ref = BaseModelRef {
        model_id: String::from("example/base-model-mlx-4bit"),
        hash: String::from(base_hash),
        quantization: Some(String::from("mlx-4bit")),
        revision: None,
    };

    let base_va = 0x1000_0000_u64 * 2; // 2 MiB aligned
    assert_eq!(base_va % (HUGE_PAGE_2MIB as u64), 0);
    let mut base_arena = BaseSpineArena::seal_ro(
        spine_ref,
        base_va,
        1,
        HostProfile::AmdTufA14Unified32G,
        vec![0xAA; 4 * 1024 * 1024], // 4 MiB = 2 huge pages
    )
    .expect("seal RO base spine");
    assert_eq!(base_arena.region.huge_page_count, 2);
    assert_eq!(base_arena.region.cpu_gpu_copies, 0);
    assert_eq!(base_arena.region.zero_copy_gpu_visible, 1);
    assert!(sex_soma::arena::pkru_is_read_only(
        base_arena.region.reader_pkru,
        1
    ));
    assert!(!sex_soma::arena::pkru_allows_write(
        base_arena.region.reader_pkru,
        1
    ));
    // Attempting a write into RO PKU base arena must fault.
    assert!(matches!(
        base_arena.try_write_byte(0, 0xFF),
        Err(SomaError::PkuError(_))
    ));

    let mut arena = SomaEpochArena::init_genesis(
        "demo",
        HostProfile::AmdTufA14Unified32G,
        base_arena,
        "2026-12-05T16:00:00Z",
        "genesis: base only",
    )
    .expect("genesis arena");
    assert_eq!(arena.total_cpu_gpu_copies(), 0);
    assert_eq!(arena.active_view().epoch.epoch, 0);

    // Stage demo craft delta arena in PKU key 2.
    let (_, craft_val) = parse_and_validate_toml(DEMO_CRAFT_TOML, Some(DocumentKind::Craft)).unwrap();
    let cfg_bytes = b"{\"rank\": 16, \"alpha\": 32.0}\n";
    let weight_bytes = [0u8; 64];
    let craft_delta = CraftDeltaArena::stage_and_seal_ro(
        &craft_val,
        &[
            ("adapters/adapter_config.json", cfg_bytes),
            ("adapters/adapters.safetensors", &weight_bytes),
        ],
        base_hash,
        MountPolicy::OnDemand,
        base_va + 8 * (HUGE_PAGE_2MIB as u64),
        2,
        HostProfile::AmdTufA14Unified32G,
        None,
    )
    .expect("stage craft delta");
    assert_eq!(craft_delta.region.cpu_gpu_copies, 0);
    assert!(craft_delta.try_write_denied().is_err());

    // Gate rule 6: cannot promote without a passing receipt!
    let candidate_no_receipt = StagedEpochCandidate {
        craft_deltas: vec![craft_delta.clone()],
        reason: String::from("unverified promotion"),
        scores: BTreeMap::new(),
        timestamp: String::from("2026-12-05T17:06:00Z"),
    };
    assert!(matches!(
        arena.promote_staged_epoch(
            candidate_no_receipt,
            &[],
            &StagingGatePolicy::default(),
            420,
        ),
        Err(SomaError::StagingGateRejected(_))
    ));
    assert_eq!(arena.active_view().epoch.epoch, 0);

    // Gate rejects flip latency >= 10 us (10_000 ns).
    let (_, receipt_val) = parse_and_validate_json(DEMO_RECEIPT_JSON, Some(DocumentKind::Receipt)).unwrap();
    let candidate_slow = StagedEpochCandidate {
        craft_deltas: vec![craft_delta.clone()],
        reason: String::from("slow flip"),
        scores: BTreeMap::new(),
        timestamp: String::from("2026-12-05T17:06:00Z"),
    };
    assert!(matches!(
        arena.promote_staged_epoch(
            candidate_slow,
            &[(&receipt_val, Some("crafts/rust-nostd.craft/receipts/self.json"))],
            &StagingGatePolicy::default(),
            12_000,
        ),
        Err(SomaError::StagingGateRejected(_))
    ));

    // Valid promotion with < 10 us flip (850 ns) & passing receipt.
    let mut scores = BTreeMap::new();
    scores.insert(String::from("pass_rate"), 0.625);
    scores.insert(String::from("general_pass_rate"), 0.81);
    let candidate_ok = StagedEpochCandidate {
        craft_deltas: vec![craft_delta],
        reason: String::from("mount rust-nostd 0.1.0"),
        scores,
        timestamp: String::from("2026-12-05T17:06:00Z"),
    };
    let ep1 = arena
        .promote_staged_epoch(
            candidate_ok,
            &[(&receipt_val, Some("crafts/rust-nostd.craft/receipts/self.json"))],
            &StagingGatePolicy::default(),
            850,
        )
        .expect("promote epoch 1");
    assert_eq!(ep1, 1);
    assert!(arena.flip_within_budget());
    assert_eq!(arena.total_cpu_gpu_copies(), 0);
    assert_eq!(arena.active_view().epoch.epoch, 1);
    assert_eq!(arena.active_view().mounted_crafts.len(), 1);
    assert_eq!(
        arena.active_view().mounted_crafts[0]
            .read_file_ro("adapters/adapters.safetensors")
            .unwrap()
            .len(),
        64
    );

    // One-step atomic rollback to epoch 0.
    arena
        .rollback(0, "2026-12-05T17:07:00Z", "rollback test", 410)
        .expect("rollback to epoch 0");
    assert!(arena.flip_within_budget());
    assert_eq!(arena.active_view().epoch.epoch, 0);
    assert!(arena.active_view().mounted_crafts.is_empty());
    let manifest = arena.manifest();
    assert_eq!(manifest.active_epoch, 0);
    assert_eq!(manifest.previous_epoch, Some(1));

    // Journal records Genesis -> Flip -> Rollback.
    assert_eq!(arena.journal().len(), 3);
    assert_eq!(arena.journal()[0].action, JournalAction::Genesis);
    assert_eq!(arena.journal()[1].action, JournalAction::Flip);
    assert_eq!(arena.journal()[2].action, JournalAction::Rollback);
    let jsonl = arena.journal_jsonl().unwrap();
    assert_eq!(jsonl.lines().count(), 3);

    // Gate policy evaluation unit check.
    let mut b = BTreeMap::new();
    b.insert(String::from("pass_rate"), 0.5);
    b.insert(String::from("general"), 0.8);
    let mut c = BTreeMap::new();
    c.insert(String::from("pass_rate"), 0.55);
    c.insert(String::from("general"), 0.78);
    let (ok, reasons) = evaluate_gate(&b, &c, "pass_rate", 0.02, 0.01);
    assert!(!ok);
    assert_eq!(reasons.len(), 1);
}

#[test]
fn test_craft_runtime_and_exclusive_group_and_discrete_profile() {
    // Non-LoRA kind requires [runtime], rejects missing [runtime].
    let egm_missing_rt = r#"schema = "soma.craft/0.1"
name = "egm-fast"
version = "0.2.0"
kind = "egm_solver"
license = "Apache-2.0"

[base]
model_id = "example/base"
hash = "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2"

[[files]]
path = "weights.safetensors"
size = 4
hash = "blake3:af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
"#;
    assert!(matches!(
        parse_and_validate_toml(egm_missing_rt, Some(DocumentKind::Craft)),
        Err(SomaError::MissingRequiredField { field: "runtime", .. })
    ));

    let egm_ok = format!(
        "{egm_missing_rt}\n[runtime]\nid = \"sexos-egm\"\nversion = \"1.0.0\"\n"
    );
    let (doc, _) = parse_and_validate_toml(&egm_ok, Some(DocumentKind::Craft)).expect("valid egm craft");
    assert!(matches!(doc, SomaDocument::Craft(_)));

    // Exclusive group conflict is rejected by SomaEpochArena staging gate.
    let base_hash = "blake3:187caec50138ffb1062206e0a5e2e9d64de0e580a76b49fdba63e8924b793ed2";
    let base_va = 0x2000_0000_u64;
    let spine_ref = BaseModelRef {
        model_id: String::from("example/base-model-mlx-4bit"),
        hash: String::from(base_hash),
        quantization: Some(String::from("mlx-4bit")),
        revision: None,
    };
    let spine_x17 = BaseSpineArena::seal_ro(
        spine_ref,
        base_va,
        1,
        HostProfile::AlienwareX17Discrete {
            vram_bytes: 8 * 1024 * 1024 * 1024,
        },
        vec![0u8; 4096],
    )
    .expect("x17 discrete spine");
    assert_eq!(spine_x17.region.zero_copy_gpu_visible, 0);
    assert_eq!(spine_x17.region.cpu_gpu_copies, 1);

    let mut arena = SomaEpochArena::init_genesis(
        "x17-bundle",
        HostProfile::AlienwareX17Discrete {
            vram_bytes: 8 * 1024 * 1024 * 1024,
        },
        spine_x17,
        "2026-12-05T16:00:00Z",
        "genesis",
    )
    .unwrap();
    assert_eq!(arena.total_cpu_gpu_copies(), 1);

    let (_, craft_val1) = parse_and_validate_toml(DEMO_CRAFT_TOML, Some(DocumentKind::Craft)).unwrap();
    let craft_toml2 = DEMO_CRAFT_TOML.replace("name = \"rust-nostd\"", "name = \"python-nostd\"");
    let (_, craft_val2) = parse_and_validate_toml(&craft_toml2, Some(DocumentKind::Craft)).unwrap();
    let cfg_bytes = b"{\"rank\": 16, \"alpha\": 32.0}\n";
    let weight_bytes = [0u8; 64];

    let d1 = CraftDeltaArena::stage_and_seal_ro(
        &craft_val1,
        &[
            ("adapters/adapter_config.json", cfg_bytes),
            ("adapters/adapters.safetensors", &weight_bytes),
        ],
        base_hash,
        MountPolicy::OnDemand,
        base_va + 2 * (HUGE_PAGE_2MIB as u64),
        2,
        HostProfile::AmdTufA14Unified32G,
        None,
    )
    .unwrap();
    let d2 = CraftDeltaArena::stage_and_seal_ro(
        &craft_val2,
        &[
            ("adapters/adapter_config.json", cfg_bytes),
            ("adapters/adapters.safetensors", &weight_bytes),
        ],
        base_hash,
        MountPolicy::OnDemand,
        base_va + 4 * (HUGE_PAGE_2MIB as u64),
        3,
        HostProfile::AmdTufA14Unified32G,
        None,
    )
    .unwrap();
    let (_, receipt_val) = parse_and_validate_json(DEMO_RECEIPT_JSON, Some(DocumentKind::Receipt)).unwrap();
    let cand = StagedEpochCandidate {
        craft_deltas: vec![d1, d2],
        reason: String::from("conflict exclusive_group=lang"),
        scores: BTreeMap::new(),
        timestamp: String::from("2026-12-05T17:08:00Z"),
    };
    assert!(matches!(
        arena.promote_staged_epoch(
            cand,
            &[(&receipt_val, None)],
            &StagingGatePolicy::default(),
            500,
        ),
        Err(SomaError::MountRejected(_))
    ));
}
