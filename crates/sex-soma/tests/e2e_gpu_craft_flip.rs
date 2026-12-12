// SPDX-License-Identifier: Apache-2.0
//! End-to-End SOMA Q4_K + LoRA `.craft` Flip Proof (`sex-soma` + `soma-kernels`).
//!
//! Proves the complete native SOMA pipeline end-to-end:
//! 1. Maps a Q4_K quantized base model into `SomaEpochArena`
//!    (`HostProfile::AmdTufA14Unified32G`, RO PKU `WD=1, AD=0`, 2 MiB huge-page
//!    descriptor, 0 PCIe copies).
//! 2. Runs baseline Q4_K GEMV inference directly from the RO PKU base spine.
//! 3. Stages a signed `.craft` LoRA delta and proves `SomaEpochArena` refuses
//!    promotion without a passing `soma.receipt/0.1` (and rejects failing or
//!    untrusted receipts).
//! 4. Attaches a verified Ed25519-signed `soma.receipt/0.1`, executes an atomic
//!    `< 10 us` epoch flip, runs fused Q4_K + LoRA forward inference verifying
//!    the exact weight delta changes output while RO `W_base` stays byte-for-byte
//!    untouched, then executes instant rollback to epoch 0 verifying output
//!    returns to exact baseline.
//! 5. Validates all 5 SPIR-V 1.5 compute shaders (`spv_q4k_gemv`,
//!    `spv_q6k_gemv`, `spv_lora_fwd`, `spv_lora_bwd`, `spv_fnords_recover`) and
//!    both `AmdTufA14Gfx1151` and `AlienwareX17Sm86` dispatch descriptors.

use std::collections::BTreeMap;
use std::mem::{align_of, size_of};

use sex_soma::arena::{pkru_allows_write, pkru_is_read_only};
use sex_soma::{
    ed25519, format_public_key, hash_bytes, parse_and_validate_json, parse_and_validate_toml,
    sign_document_value, verify_document_signature, AttestationLevel, BaseModelRef,
    BaseSpineArena, CraftDeltaArena, DocumentKind, HostProfile, JournalAction, MountPolicy,
    SomaEpochArena, SomaError, StagedEpochCandidate, StagingGatePolicy, UnifiedMemoryRegionDesc,
    HUGE_PAGE_2MIB, MAX_EPOCH_FLIP_NS,
};
use soma_kernels::spirv::{cap, SPIRV_MAGIC, SPIRV_VERSION_1_5};
use soma_kernels::{
    dispatch_fnords_recover, dispatch_lora_bwd, dispatch_lora_fwd, dispatch_q4k_gemv,
    dispatch_q6k_gemv, fnords_recover_step, gemv_q4k, spv_fnords_recover, spv_lora_bwd,
    spv_lora_fwd, spv_q4k_gemv, spv_q6k_gemv, validate_spirv_1_5, BaseWeights, BlockQ4K,
    BufferAccess, DispatchDescriptor, GpuTarget, LoraCraftAdapter, LoraGradAccum, MemoryDomain,
    SpvModuleInfo, Q4K_BLOCK_BYTES, QK_K,
};

struct DeterministicRng(u64);

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        2.0 * u - 1.0
    }
}

fn decode_q4k_blocks_ro(bytes: &[u8], expected_blocks: usize) -> Vec<BlockQ4K> {
    assert_eq!(bytes.len(), expected_blocks * Q4K_BLOCK_BYTES);
    bytes
        .chunks_exact(Q4K_BLOCK_BYTES)
        .map(|chunk| {
            let arr: &[u8; Q4K_BLOCK_BYTES] = chunk.try_into().expect("exact Q4K block");
            BlockQ4K::from_bytes(arr)
        })
        .collect()
}

fn encode_lora_safetensors(adapter: &LoraCraftAdapter) -> Vec<u8> {
    let mut out = Vec::with_capacity((adapter.a.len() + adapter.b.len()) * 4);
    for &v in &adapter.a {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &adapter.b {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decode_lora_safetensors(
    bytes: &[u8],
    epoch_id: u64,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    alpha: f32,
) -> LoraCraftAdapter {
    let a_elems = rank * in_dim;
    let b_elems = out_dim * rank;
    assert_eq!(bytes.len(), (a_elems + b_elems) * 4);
    let mut a = Vec::with_capacity(a_elems);
    for chunk in bytes[..a_elems * 4].chunks_exact(4) {
        a.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let mut b = Vec::with_capacity(b_elems);
    for chunk in bytes[a_elems * 4..].chunks_exact(4) {
        b.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    LoraCraftAdapter::new(epoch_id, in_dim, out_dim, rank, alpha, a, b)
        .expect("valid LoraCraftAdapter")
}

fn assert_dispatch_matches_spirv(desc: &DispatchDescriptor, info: &SpvModuleInfo) {
    desc.validate().expect("dispatch descriptor valid");
    assert_eq!(desc.workgroup_size, info.local_size);
    assert_eq!(desc.bindings.len(), info.storage_bindings.len());
    assert_eq!(desc.push_constants.len(), info.push_constant_members as usize);
    for b in &desc.bindings {
        assert!(
            info.storage_bindings.contains(&b.binding),
            "missing binding {} in {:?}",
            b.binding,
            desc.kernel
        );
        match b.access {
            BufferAccess::ReadOnly | BufferAccess::ReadOnlyPku => {
                assert!(
                    info.readonly_bindings.contains(&b.binding),
                    "expected readonly SPIR-V binding {} for {:?}",
                    b.binding,
                    desc.kernel
                );
            }
            BufferAccess::ReadWrite | BufferAccess::WriteOnly => {
                assert!(
                    !info.readonly_bindings.contains(&b.binding),
                    "writable binding {} marked readonly in {:?}",
                    b.binding,
                    desc.kernel
                );
            }
        }
    }
}

#[test]
fn e2e_q4k_base_craft_lora_flip_and_rollback_proof() {
    // ------------------------------------------------------------------
    // 1. Quantize a tiny Q4_K base model and seal it into RO PKU arena
    // ------------------------------------------------------------------
    assert_eq!(size_of::<UnifiedMemoryRegionDesc>(), 64);
    assert_eq!(align_of::<UnifiedMemoryRegionDesc>(), 64);

    let out_dim = 8usize;
    let in_dim = QK_K; // 256 (1 Q4_K super-block per row)
    let rank = 4usize;
    let alpha = 8.0f32;

    let mut rng = DeterministicRng::new(0x534f_4d41_0007_0001);
    let mut spine_bytes = Vec::with_capacity(out_dim * Q4K_BLOCK_BYTES);
    let mut q4k_blocks_orig = Vec::with_capacity(out_dim);
    for _r in 0..out_dim {
        let mut row = [0.0f32; QK_K];
        for v in &mut row {
            *v = rng.next_f32() * 0.75;
        }
        let blk = BlockQ4K::quantize(&row);
        spine_bytes.extend_from_slice(&blk.to_bytes());
        q4k_blocks_orig.push(blk);
    }

    let spine_hash = hash_bytes(&spine_bytes);
    let spine_ref = BaseModelRef {
        model_id: String::from("sexos/soma-tiny-q4k"),
        hash: spine_hash.clone(),
        quantization: Some(String::from("q4_k")),
        revision: Some(String::from("v0.1")),
    };

    let base_va = 0x2000_0000_u64;
    assert_eq!(base_va % (HUGE_PAGE_2MIB as u64), 0);

    let mut base_arena = BaseSpineArena::seal_ro(
        spine_ref,
        base_va,
        1,
        HostProfile::AmdTufA14Unified32G,
        spine_bytes,
    )
    .expect("seal Q4_K base spine RO");

    assert_eq!(base_arena.region.pku_key, 1);
    assert_eq!(base_arena.region.sealed_ro, 1);
    assert_eq!(base_arena.region.huge_page_count, 1);
    assert_eq!(base_arena.region.aligned_span_bytes, HUGE_PAGE_2MIB as u64);
    assert_eq!(base_arena.region.zero_copy_gpu_visible, 1);
    assert_eq!(base_arena.region.cpu_gpu_copies, 0);
    assert!(pkru_is_read_only(base_arena.region.reader_pkru, 1));
    assert!(!pkru_allows_write(base_arena.region.reader_pkru, 1));
    assert!(matches!(
        base_arena.try_write_byte(0, 0xFF),
        Err(SomaError::PkuError(_))
    ));

    let w_base_snapshot = base_arena.as_ro_bytes().to_vec();

    let mut arena = SomaEpochArena::init_genesis(
        "soma-e2e-q4k",
        HostProfile::AmdTufA14Unified32G,
        base_arena,
        "2026-12-12T01:00:00Z",
        "genesis: Q4_K base spine",
    )
    .expect("init genesis arena");

    assert_eq!(arena.host_profile(), HostProfile::AmdTufA14Unified32G);
    assert_eq!(arena.total_cpu_gpu_copies(), 0);
    assert_eq!(arena.active_view().epoch.epoch, 0);
    assert!(arena.active_view().mounted_crafts.is_empty());

    // ------------------------------------------------------------------
    // 2. Baseline Q4_K GEMV inference directly from RO PKU base spine
    // ------------------------------------------------------------------
    let x: Vec<f32> = (0..in_dim).map(|_| rng.next_f32()).collect();
    let w_blocks_ep0 = decode_q4k_blocks_ro(arena.active_view().spine.as_ro_bytes(), out_dim);
    assert_eq!(w_blocks_ep0, q4k_blocks_orig);

    let mut y_baseline = vec![0.0f32; out_dim];
    BaseWeights::Q4K(&w_blocks_ep0)
        .gemv(out_dim, in_dim, &x, &mut y_baseline)
        .expect("baseline Q4_K GEMV");

    let mut y_direct = vec![0.0f32; out_dim];
    gemv_q4k(&w_blocks_ep0, out_dim, in_dim, &x, &mut y_direct).expect("direct gemv_q4k");
    assert_eq!(y_baseline, y_direct);
    assert!(y_baseline.iter().any(|&v| v.abs() > 1e-3));

    // ------------------------------------------------------------------
    // 3. Stage candidate .craft LoRA delta; prove gate refuses flip without
    //    a passing soma.receipt/0.1
    // ------------------------------------------------------------------
    let a_weights: Vec<f32> = (0..rank * in_dim).map(|_| rng.next_f32() * 0.25).collect();
    let b_weights: Vec<f32> = (0..out_dim * rank).map(|_| rng.next_f32() * 0.25).collect();
    let candidate_adapter =
        LoraCraftAdapter::new(1, in_dim, out_dim, rank, alpha, a_weights, b_weights)
            .expect("build LoraCraftAdapter");

    let mut y_delta_expected = vec![0.0f32; out_dim];
    candidate_adapter
        .forward_delta(&x, &mut y_delta_expected)
        .expect("LoRA forward delta");
    assert!(
        y_delta_expected.iter().any(|&v| v.abs() > 1e-3),
        "LoRA delta must materially change output"
    );

    let adapter_cfg_bytes =
        b"{\"format\":\"soma-lora\",\"rank\":4,\"alpha\":8.0,\"in_dim\":256,\"out_dim\":8}\n";
    let adapter_tensor_bytes = encode_lora_safetensors(&candidate_adapter);
    let cfg_hash = hash_bytes(adapter_cfg_bytes);
    let tensor_hash = hash_bytes(&adapter_tensor_bytes);

    let craft_toml = format!(
        r#"schema = "soma.craft/0.1"
name = "q4k-lora-skill"
version = "0.1.0"
kind = "lora"
description = "End-to-end Q4_K LoRA delta craft"
license = "Apache-2.0"
created_at = "2026-12-12T01:01:00Z"

[base]
model_id = "sexos/soma-tiny-q4k"
hash = "{spine_hash}"
quantization = "q4_k"

[adapter]
format = "mlx-lora"
rank = {rank}
alpha = {alpha:.1}
target_modules = ["q_proj", "v_proj"]
layers = "all"
fused = false

[[files]]
path = "adapters/adapter_config.json"
size = {}
hash = "{cfg_hash}"
role = "config"

[[files]]
path = "adapters/adapters.safetensors"
size = {}
hash = "{tensor_hash}"
role = "weights"

[router]
domains = ["reasoning"]
keywords = ["q4k", "lora"]
exclusive_group = "skill"
"#,
        adapter_cfg_bytes.len(),
        adapter_tensor_bytes.len(),
    );

    let (_, craft_val_unsigned) =
        parse_and_validate_toml(&craft_toml, Some(DocumentKind::Craft)).expect("valid craft TOML");
    let author_sk: [u8; 32] = [0x42; 32];
    let author_pk = ed25519::public_key_from_seed(&author_sk);
    let author_pk_str = format_public_key(&author_pk);
    let craft_val_signed =
        sign_document_value(&craft_val_unsigned, &author_sk).expect("sign craft manifest");

    let craft_delta = CraftDeltaArena::stage_and_seal_ro(
        &craft_val_signed,
        &[
            ("adapters/adapter_config.json", adapter_cfg_bytes),
            ("adapters/adapters.safetensors", &adapter_tensor_bytes),
        ],
        &spine_hash,
        MountPolicy::Always,
        base_va + (HUGE_PAGE_2MIB as u64),
        2,
        HostProfile::AmdTufA14Unified32G,
        Some(&[author_pk_str.as_str()]),
    )
    .expect("stage and seal RO craft delta");

    assert_eq!(craft_delta.region.pku_key, 2);
    assert_eq!(craft_delta.region.cpu_gpu_copies, 0);
    assert_eq!(craft_delta.region.zero_copy_gpu_visible, 1);
    assert!(pkru_is_read_only(craft_delta.region.reader_pkru, 2));
    assert!(craft_delta.try_write_denied().is_err());

    let verifier_sk: [u8; 32] = [0x99; 32];
    let verifier_pk = ed25519::public_key_from_seed(&verifier_sk);
    let verifier_pk_str = format_public_key(&verifier_pk);

    let policy = StagingGatePolicy {
        min_attestation_level: AttestationLevel::ThirdParty,
        trusted_verifier_keys: Some(vec![verifier_pk_str.clone()]),
    };

    // Gate must refuse promotion when no receipt is supplied.
    let cand_no_receipt = StagedEpochCandidate {
        craft_deltas: vec![craft_delta.clone()],
        reason: String::from("promote without receipt"),
        scores: BTreeMap::new(),
        timestamp: String::from("2026-12-12T01:02:00Z"),
    };
    assert!(matches!(
        arena.promote_staged_epoch(cand_no_receipt, &[], &policy, 450),
        Err(SomaError::StagingGateRejected(_))
    ));
    assert_eq!(arena.active_view().epoch.epoch, 0);

    // Gate must refuse a failing receipt (gate.passed = false).
    let failing_receipt_json = format!(
        r#"{{
  "schema": "soma.receipt/0.1",
  "subject": {{
    "kind": "craft",
    "name": "q4k-lora-skill",
    "version": "0.1.0",
    "hash": "{}"
  }},
  "base": {{
    "model_id": "sexos/soma-tiny-q4k",
    "hash": "{spine_hash}",
    "quantization": "q4_k"
  }},
  "suite": {{
    "id": "soma-e2e-suite",
    "version": "0.1.0",
    "hash": "blake3:1869e3f1f851d0c30e87a4f731e2ff77cc079965e490b9056f32ea97f0edef04",
    "visibility": "public",
    "tasks": 8
  }},
  "attestation": {{
    "level": "third_party",
    "verifier_id": "sexos-ci-verifier",
    "sandbox": {{ "kind": "none", "network": false }}
  }},
  "results": {{
    "primary_metric": "pass_rate",
    "baseline": {{ "pass_rate": 0.5, "general_pass_rate": 0.85 }},
    "candidate": {{ "pass_rate": 0.51, "general_pass_rate": 0.85 }}
  }},
  "gate": {{
    "passed": false,
    "policy": {{ "min_delta": 0.05, "max_regression": 0.01 }}
  }},
  "issued_at": "2026-12-12T01:01:30Z"
}}"#,
        craft_delta.craft_hash
    );
    let (_, failing_receipt_unsigned) =
        parse_and_validate_json(&failing_receipt_json, Some(DocumentKind::Receipt))
            .expect("valid failing receipt schema");
    let failing_receipt_signed =
        sign_document_value(&failing_receipt_unsigned, &verifier_sk).expect("sign failing");
    let cand_fail_receipt = StagedEpochCandidate {
        craft_deltas: vec![craft_delta.clone()],
        reason: String::from("promote with failing receipt"),
        scores: BTreeMap::new(),
        timestamp: String::from("2026-12-12T01:02:00Z"),
    };
    assert!(matches!(
        arena.promote_staged_epoch(
            cand_fail_receipt,
            &[(&failing_receipt_signed, Some("receipts/fail.json"))],
            &policy,
            450,
        ),
        Err(SomaError::StagingGateRejected(_))
    ));
    assert_eq!(arena.active_view().epoch.epoch, 0);

    // ------------------------------------------------------------------
    // 4. Attach verified Ed25519-signed receipt, execute <10 us flip,
    //    verify Q4_K + LoRA delta output & RO W_base immutability, then rollback
    // ------------------------------------------------------------------
    let passing_receipt_json = format!(
        r#"{{
  "schema": "soma.receipt/0.1",
  "subject": {{
    "kind": "craft",
    "name": "q4k-lora-skill",
    "version": "0.1.0",
    "hash": "{}"
  }},
  "base": {{
    "model_id": "sexos/soma-tiny-q4k",
    "hash": "{spine_hash}",
    "quantization": "q4_k"
  }},
  "suite": {{
    "id": "soma-e2e-suite",
    "version": "0.1.0",
    "hash": "blake3:1869e3f1f851d0c30e87a4f731e2ff77cc079965e490b9056f32ea97f0edef04",
    "visibility": "public",
    "tasks": 8
  }},
  "attestation": {{
    "level": "third_party",
    "verifier_id": "sexos-ci-verifier",
    "sandbox": {{ "kind": "none", "network": false }}
  }},
  "results": {{
    "primary_metric": "pass_rate",
    "baseline": {{ "pass_rate": 0.5, "general_pass_rate": 0.85 }},
    "candidate": {{ "pass_rate": 0.75, "general_pass_rate": 0.85 }}
  }},
  "gate": {{
    "passed": true,
    "policy": {{ "min_delta": 0.05, "max_regression": 0.01 }}
  }},
  "issued_at": "2026-12-12T01:02:00Z"
}}"#,
        craft_delta.craft_hash
    );
    let (_, passing_receipt_unsigned) =
        parse_and_validate_json(&passing_receipt_json, Some(DocumentKind::Receipt))
            .expect("valid passing receipt schema");
    let passing_receipt_signed =
        sign_document_value(&passing_receipt_unsigned, &verifier_sk).expect("sign passing");

    // Untrusted key must fail, trusted verifier key must pass.
    assert!(verify_document_signature(&passing_receipt_signed, Some(&[author_pk_str.as_str()])).is_err());
    assert_eq!(
        verify_document_signature(&passing_receipt_signed, Some(&[verifier_pk_str.as_str()]))
            .expect("verify trusted receipt signature"),
        verifier_pk_str
    );

    let mut scores = BTreeMap::new();
    scores.insert(String::from("pass_rate"), 0.75);
    scores.insert(String::from("general_pass_rate"), 0.85);
    let cand_ok = StagedEpochCandidate {
        craft_deltas: vec![craft_delta],
        reason: String::from("mount q4k-lora-skill 0.1.0"),
        scores,
        timestamp: String::from("2026-12-12T01:03:00Z"),
    };

    let ep1 = arena
        .promote_staged_epoch(
            cand_ok,
            &[(
                &passing_receipt_signed,
                Some("crafts/q4k-lora-skill.craft/receipts/verifier.json"),
            )],
            &policy,
            620, // < 10_000 ns (10 us)
        )
        .expect("promote epoch 1 with signed receipt");
    assert_eq!(ep1, 1);
    assert!(arena.flip_within_budget());
    assert!(arena.last_flip_ns() < MAX_EPOCH_FLIP_NS);
    assert_eq!(arena.total_cpu_gpu_copies(), 0);

    let view1 = arena.active_view();
    assert_eq!(view1.epoch.epoch, 1);
    assert_eq!(view1.mounted_crafts.len(), 1);
    assert_eq!(view1.spine.as_ro_bytes(), w_base_snapshot.as_slice());

    // Zero-copy read RO W_base + RO .craft delta from active epoch 1.
    let w_blocks_ep1 = decode_q4k_blocks_ro(view1.spine.as_ro_bytes(), out_dim);
    let ro_tensor_bytes = view1.mounted_crafts[0]
        .read_file_ro("adapters/adapters.safetensors")
        .expect("mounted adapter weights");
    let live_adapter = decode_lora_safetensors(ro_tensor_bytes, 1, in_dim, out_dim, rank, alpha);

    let mut y_epoch1 = vec![0.0f32; out_dim];
    live_adapter
        .forward_fused(BaseWeights::Q4K(&w_blocks_ep1), &x, &mut y_epoch1)
        .expect("fused Q4_K + LoRA forward");

    // Exact delta check: y_epoch1 == y_baseline + y_delta_expected.
    assert_ne!(y_epoch1, y_baseline);
    for i in 0..out_dim {
        let expected = y_baseline[i] + y_delta_expected[i];
        assert!(
            (y_epoch1[i] - expected).abs() < 1e-5,
            "row {i}: epoch1={} expected={expected}",
            y_epoch1[i]
        );
    }

    // Exercise backward + Fnords recovery on a mutable candidate clone while
    // confirming RO W_base in the arena remains byte-for-byte untouched.
    let mut grad_accum = LoraGradAccum::zeros_for(&live_adapter);
    let grad_y = vec![0.25f32; out_dim];
    let (h_hid, g_hid) = grad_accum
        .backward_accumulate(&live_adapter, &x, &grad_y)
        .expect("backward accumulate");
    assert_eq!(h_hid.len(), rank);
    assert_eq!(g_hid.len(), rank);
    let mut next_adapter = live_adapter.clone();
    grad_accum
        .apply_sgd(&mut next_adapter, 1e-2, 1e-4, 5.0)
        .expect("apply sgd");
    let anchor = vec![0.0f32; next_adapter.b.len()];
    let fisher = vec![1.0f32; next_adapter.b.len()];
    let grad_b_zero = vec![0.0f32; next_adapter.b.len()];
    fnords_recover_step(
        &mut next_adapter.b,
        &anchor,
        &grad_b_zero,
        &fisher,
        1e-2,
        0.5,
        1.0,
    )
    .expect("fnords recover step");
    assert_eq!(arena.active_view().spine.as_ro_bytes(), w_base_snapshot.as_slice());

    // Instant atomic rollback back to epoch 0 (< 10 us).
    arena
        .rollback(0, "2026-12-12T01:05:00Z", "rollback to baseline epoch 0", 390)
        .expect("rollback to epoch 0");
    assert!(arena.flip_within_budget());
    assert!(arena.last_flip_ns() < MAX_EPOCH_FLIP_NS);
    assert_eq!(arena.active_view().epoch.epoch, 0);
    assert!(arena.active_view().mounted_crafts.is_empty());
    assert_eq!(arena.manifest().active_epoch, 0);
    assert_eq!(arena.manifest().previous_epoch, Some(1));
    assert_eq!(arena.active_view().spine.as_ro_bytes(), w_base_snapshot.as_slice());

    let w_blocks_after_rb = decode_q4k_blocks_ro(arena.active_view().spine.as_ro_bytes(), out_dim);
    let mut y_after_rollback = vec![0.0f32; out_dim];
    BaseWeights::Q4K(&w_blocks_after_rb)
        .gemv(out_dim, in_dim, &x, &mut y_after_rollback)
        .expect("post-rollback Q4_K GEMV");
    assert_eq!(
        y_after_rollback, y_baseline,
        "rollback to epoch 0 must restore exact baseline output"
    );

    assert_eq!(arena.journal().len(), 3);
    assert_eq!(arena.journal()[0].action, JournalAction::Genesis);
    assert_eq!(arena.journal()[1].action, JournalAction::Flip);
    assert_eq!(arena.journal()[2].action, JournalAction::Rollback);
    assert_eq!(arena.journal_jsonl().expect("journal jsonl").lines().count(), 3);

    // ------------------------------------------------------------------
    // 5. Validate all 5 SPIR-V 1.5 compute shaders & both GPU targets
    // ------------------------------------------------------------------
    let spv_q4k_mod = spv_q4k_gemv();
    let info_q4k = validate_spirv_1_5(&spv_q4k_mod).expect("spv_q4k_gemv valid SPIR-V 1.5");
    assert_eq!(info_q4k.version, SPIRV_VERSION_1_5);
    assert_eq!(info_q4k.entry_name, "main");
    assert!(info_q4k.uses_subgroup_ops);
    assert!(info_q4k.capabilities.contains(&cap::SHADER));
    assert!(info_q4k.capabilities.contains(&cap::GROUP_NON_UNIFORM));
    assert!(info_q4k
        .capabilities
        .contains(&cap::GROUP_NON_UNIFORM_ARITHMETIC));

    let spv_q6k_mod = spv_q6k_gemv();
    let info_q6k = validate_spirv_1_5(&spv_q6k_mod).expect("spv_q6k_gemv valid SPIR-V 1.5");
    assert!(info_q6k.uses_subgroup_ops);

    let spv_lf_mod = spv_lora_fwd();
    let info_lf = validate_spirv_1_5(&spv_lf_mod).expect("spv_lora_fwd valid SPIR-V 1.5");
    assert!(info_lf.uses_subgroup_ops);

    let spv_lb_mod = spv_lora_bwd();
    let info_lb = validate_spirv_1_5(&spv_lb_mod).expect("spv_lora_bwd valid SPIR-V 1.5");
    assert!(!info_lb.uses_subgroup_ops);

    let spv_fn_mod = spv_fnords_recover();
    let info_fn = validate_spirv_1_5(&spv_fn_mod).expect("spv_fnords_recover valid SPIR-V 1.5");
    assert!(!info_fn.uses_subgroup_ops);

    for spv in [&spv_q4k_mod, &spv_q6k_mod, &spv_lf_mod, &spv_lb_mod, &spv_fn_mod] {
        assert_eq!(spv[0], SPIRV_MAGIC);
        assert_eq!(spv[1], SPIRV_VERSION_1_5);
    }

    let infos = [&info_q4k, &info_q6k, &info_lf, &info_lb, &info_fn];
    let rows_u32 = out_dim as u32;
    let cols_u32 = in_dim as u32;
    let rank_u32 = rank as u32;
    let recover_len = (out_dim * rank) as u32;

    // AmdTufA14Gfx1151: Wave32 unified coherent memory -> 0 PCIe copies.
    let tuf = GpuTarget::AmdTufA14Gfx1151;
    assert!(tuf.profile().unified_memory);
    assert_eq!(tuf.profile().subgroup_size, 32);
    let tuf_dispatches = [
        dispatch_q4k_gemv(tuf, rows_u32, cols_u32).expect("tuf q4k"),
        dispatch_q6k_gemv(tuf, rows_u32, cols_u32).expect("tuf q6k"),
        dispatch_lora_fwd(tuf, rows_u32, cols_u32, rank_u32, alpha).expect("tuf lora_fwd"),
        dispatch_lora_bwd(tuf, rows_u32, cols_u32, rank_u32, alpha).expect("tuf lora_bwd"),
        dispatch_fnords_recover(tuf, recover_len, 1e-2, 0.5, 1.0).expect("tuf fnords"),
    ];
    for (desc, info) in tuf_dispatches.iter().zip(infos.iter()) {
        assert_dispatch_matches_spirv(desc, info);
        assert!(desc.wave32_mode);
        assert_eq!(desc.pcie_copy_count, 0);
        assert_eq!(desc.pcie_copy_bytes, 0);
        assert!(desc
            .bindings
            .iter()
            .all(|b| b.domain == MemoryDomain::UnifiedZeroCopy && !b.requires_pcie_copy));
    }
    assert_eq!(tuf_dispatches[0].bindings[0].access, BufferAccess::ReadOnlyPku);
    assert_eq!(tuf_dispatches[1].bindings[0].access, BufferAccess::ReadOnlyPku);
    assert_eq!(tuf_dispatches[2].bindings[0].access, BufferAccess::ReadOnlyPku);

    // AlienwareX17Sm86: Warp32 discrete 8 GiB VRAM -> resident RO PKU weights, PCIe staging for host activations.
    let x17 = GpuTarget::AlienwareX17Sm86;
    assert!(!x17.profile().unified_memory);
    assert_eq!(x17.profile().subgroup_size, 32);
    let x17_dispatches = [
        dispatch_q4k_gemv(x17, rows_u32, cols_u32).expect("x17 q4k"),
        dispatch_q6k_gemv(x17, rows_u32, cols_u32).expect("x17 q6k"),
        dispatch_lora_fwd(x17, rows_u32, cols_u32, rank_u32, alpha).expect("x17 lora_fwd"),
        dispatch_lora_bwd(x17, rows_u32, cols_u32, rank_u32, alpha).expect("x17 lora_bwd"),
        dispatch_fnords_recover(x17, recover_len, 1e-2, 0.5, 1.0).expect("x17 fnords"),
    ];
    for (desc, info) in x17_dispatches.iter().zip(infos.iter()) {
        assert_dispatch_matches_spirv(desc, info);
        assert!(desc.wave32_mode);
        assert!(desc.pcie_copy_count > 0);
        assert!(desc.pcie_copy_bytes > 0);
    }
    assert_eq!(x17_dispatches[0].bindings[0].access, BufferAccess::ReadOnlyPku);
    assert_eq!(x17_dispatches[0].bindings[0].domain, MemoryDomain::DeviceLocalVram);
    assert!(!x17_dispatches[0].bindings[0].requires_pcie_copy);
    assert_eq!(x17_dispatches[0].bindings[1].domain, MemoryDomain::HostPinnedStaging);
    assert!(x17_dispatches[0].bindings[1].requires_pcie_copy);
}
