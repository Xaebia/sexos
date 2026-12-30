// SPDX-License-Identifier: Apache-2.0
//! Integration tests for the ported `soma-core` `#![no_std]` trio in `sex-soma`:
//! `egm_port`, `capsule`, and `policy`.

use sex_soma::blake3::{hash_bytes, parse_blake3};
use sex_soma::capsule::{
    evaluate_quorum_stage, PromotionStage, ReplayWitness, TensionTicket, TraceProof,
    VerifiedKnowledgeCapsule, CAPSULE_SCHEMA, TENSION_TICKET_SCHEMA, WITNESS_SCHEMA,
};
use sex_soma::egm_port::{EgmError, EgmPort, EgmTensor, ModalityId, RelativityCoords};
use sex_soma::policy::{
    ApprovalTier, CapsuleMetadata, CuriosityTicket, MutationScope, PolicyGate, SimVerdict,
    SourceTier, VerifierKind,
};

struct QuadraticBoundedPort {
    name: &'static str,
    modality: ModalityId,
    weight: f32,
    target: EgmTensor,
    bound: f32,
}

impl EgmPort for QuadraticBoundedPort {
    fn port_name(&self) -> &str {
        self.name
    }

    fn modality(&self) -> ModalityId {
        self.modality
    }

    fn precision_weight(&self) -> f32 {
        self.weight
    }

    fn compute_energy_grad(
        &self,
        egm_state: &EgmTensor,
        coords: &[RelativityCoords],
        grad_out: &mut EgmTensor,
    ) -> Result<f32, EgmError> {
        if egm_state.rows != self.target.rows || egm_state.cols != self.target.cols {
            return Err(EgmError::ShapeMismatch {
                expected: self.target.len(),
                got: egm_state.len(),
            });
        }
        if grad_out.rows != egm_state.rows || grad_out.cols != egm_state.cols {
            return Err(EgmError::ShapeMismatch {
                expected: egm_state.len(),
                got: grad_out.len(),
            });
        }
        if coords.len() != egm_state.rows {
            return Err(EgmError::ShapeMismatch {
                expected: egm_state.rows,
                got: coords.len(),
            });
        }

        let w = self.precision_weight();
        let mut energy = 0.0_f32;
        for i in 0..egm_state.len() {
            let s = egm_state.data[i];
            if !s.is_finite() {
                return Err(EgmError::InvalidState("non-finite element in egm_state"));
            }
            let diff = s - self.target.data[i];
            energy += 0.5 * w * diff * diff;
            grad_out.data[i] += w * diff;
        }
        Ok(energy)
    }

    fn hard_project(&self, egm_state: &mut EgmTensor) -> Result<(), EgmError> {
        for (idx, val) in egm_state.data.iter_mut().enumerate() {
            if !val.is_finite() {
                return Err(EgmError::HardConstraintViolation(format!(
                    "non-finite value at index {idx}"
                )));
            }
            *val = val.clamp(-self.bound, self.bound);
        }
        Ok(())
    }
}

fn push_framed(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn sample_capsule() -> VerifiedKnowledgeCapsule {
    VerifiedKnowledgeCapsule {
        schema: CAPSULE_SCHEMA.into(),
        capsule_id: "cap-abi-layout-001".into(),
        source_arch: "apple-m5-ultra".into(),
        egm_16kb_hash: hash_bytes(b"egm-16kb-payload"),
        handbook_rules: vec![
            "align repr(C) structs to max field alignment".into(),
            "insert explicit tail padding".into(),
        ],
        verified_traces: vec![TraceProof {
            input_hash: hash_bytes(b"input-01"),
            trace_hash: hash_bytes(b"trace-01"),
            verdict_passed: true,
            suite_id: "repr_c_layout_v1".into(),
        }],
        publisher_key: format!("ed25519:{}", "11".repeat(32)),
        signature_hex: "aa".repeat(64),
    }
}

fn sample_ticket() -> TensionTicket {
    TensionTicket {
        schema: TENSION_TICKET_SCHEMA.into(),
        ticket_id: "ticket-001".into(),
        domain: "systems.abi".into(),
        subgraph_hash: hash_bytes(b"subgraph-abi"),
        failure_hash: hash_bytes(b"failure-padding"),
        tension_energy_milli: 8750,
        required_organ_tags: vec!["repr-c".into(), "cuda-sm75".into()],
        claimed_by: None,
        settled_capsule_hash: None,
    }
}

fn sample_witness(capsule_hash: &str, auditor_id: &str, pass_bps: u32) -> ReplayWitness {
    ReplayWitness {
        capsule_hash: capsule_hash.into(),
        auditor_id: auditor_id.into(),
        hardware_profile: "nvidia-rtx-2080-8gb".into(),
        sandbox_kind: "wasm".into(),
        reproduced_pass_bps: pass_bps,
        receipt_hash: hash_bytes(auditor_id.as_bytes()),
        signature_hex: "bb".repeat(64),
    }
}

fn sample_curiosity_ticket() -> CuriosityTicket {
    CuriosityTicket::new(
        SourceTier::Tier1JepaSurprise,
        0.72,
        hash_bytes(b"subgraph-001"),
        String::from("panic:alignment-mismatch"),
        String::from("epoch-0042"),
        vec![String::from("rust"), String::from("abi")],
        VerifierKind::CargoTest,
    )
}

fn sample_candidate() -> CapsuleMetadata {
    CapsuleMetadata {
        capsule_hash: hash_bytes(b"capsule-001"),
        source_domain: String::from("docs.rs"),
        mutation_scope: MutationScope::Egm16Kb,
        verifier_kind: VerifierKind::CargoTest,
        verifier_passed: true,
        compute_minutes: 5,
        sanitization_clean: true,
    }
}

fn sample_sim_ok() -> SimVerdict {
    SimVerdict {
        locked_split_delta_bps: 12,
        max_regression_bps: 0,
        passed: true,
    }
}

#[test]
fn egm_relativity_coords_shift_invariance_and_bounds() {
    let ast_a = RelativityCoords::new(ModalityId::CodeAst, 12, 40, 2);
    let ast_b = RelativityCoords::new(ModalityId::CodeAst, 28, 55, 5);
    let ast_delta = ast_a.relative_delta(&ast_b);
    assert_eq!(ast_delta, (16, 15, 3));

    let ast_a_shifted = RelativityCoords::new(ModalityId::CodeAst, 1012, -210, 9);
    let ast_b_shifted = RelativityCoords::new(ModalityId::CodeAst, 1028, -195, 12);
    assert_eq!(ast_a_shifted.relative_delta(&ast_b_shifted), ast_delta);

    // Wrapping shift invariance across i32 boundaries.
    let wrap_a = RelativityCoords::new(ModalityId::HardwareMmio, i32::MAX - 2, i32::MIN + 1, 0);
    let wrap_b = RelativityCoords::new(ModalityId::HardwareMmio, i32::MAX, i32::MIN + 5, 3);
    let wrap_a_s = RelativityCoords::new(
        ModalityId::HardwareMmio,
        wrap_a.spatial_x_or_col.wrapping_add(10),
        wrap_a.spatial_y_or_line.wrapping_sub(10),
        wrap_a.causal_hop.wrapping_add(100),
    );
    let wrap_b_s = RelativityCoords::new(
        ModalityId::HardwareMmio,
        wrap_b.spatial_x_or_col.wrapping_add(10),
        wrap_b.spatial_y_or_line.wrapping_sub(10),
        wrap_b.causal_hop.wrapping_add(100),
    );
    assert_eq!(wrap_a.relative_delta(&wrap_b), wrap_a_s.relative_delta(&wrap_b_s));

    let norm = RelativityCoords::new(ModalityId::VisionVla, 320, 240, 1).to_normalized_f32();
    assert!((norm[0] - 0.5).abs() < 1e-6);
    for &c in &norm[1..] {
        assert!(c.is_finite() && (-1.0..=1.0).contains(&c));
    }

    let extreme = RelativityCoords::new(ModalityId::AudioSensor, i32::MIN, i32::MAX, 0)
        .to_normalized_f32();
    assert_eq!(extreme[0], 1.0);
    assert_eq!(extreme[1], -1.0);
    assert_eq!(extreme[2], 1.0);
    assert_eq!(extreme[3], 0.0);
}

#[test]
fn egm_tensor_operations_streaming_blake3_and_overflow_safety() {
    assert_eq!(
        EgmTensor::try_zeros(usize::MAX, 2),
        Err(EgmError::InvalidState("tensor dimensions overflow usize"))
    );
    assert_eq!(
        EgmTensor::from_vec(usize::MAX, 2, vec![]),
        Err(EgmError::InvalidState("tensor dimensions overflow usize"))
    );
    assert_eq!(
        EgmTensor::from_vec(2, 3, vec![1.0, 2.0, 3.0]),
        Err(EgmError::ShapeMismatch {
            expected: 6,
            got: 3
        })
    );

    let mut t = EgmTensor::from_vec(1, 2, vec![3.0, -4.0]).unwrap();
    assert_eq!(t.len(), 2);
    assert!(!t.is_empty());
    assert!((t.l2_norm() - 5.0).abs() < 1e-6);

    // Streaming Blake3Hasher digest must match flat-buffer hash_bytes exactly.
    let mut flat = Vec::new();
    flat.extend_from_slice(&(1u64).to_le_bytes());
    flat.extend_from_slice(&(2u64).to_le_bytes());
    flat.extend_from_slice(&3.0_f32.to_le_bytes());
    flat.extend_from_slice(&(-4.0_f32).to_le_bytes());
    let h1 = t.blake3_hash();
    assert_eq!(h1, hash_bytes(&flat));
    assert!(parse_blake3(&h1).is_ok());

    let transposed = EgmTensor::from_vec(2, 1, vec![3.0, -4.0]).unwrap();
    assert_ne!(h1, transposed.blake3_hash());

    // Non-finite L2 norm handling without panic.
    assert!(EgmTensor::from_vec(1, 1, vec![f32::NAN]).unwrap().l2_norm().is_nan());
    assert_eq!(
        EgmTensor::from_vec(1, 1, vec![f32::INFINITY]).unwrap().l2_norm(),
        f32::INFINITY
    );

    // Subnormal f32 elements produce finite positive norm.
    let tiny = EgmTensor::from_vec(1, 1, vec![f32::from_bits(1)]).unwrap();
    assert!(tiny.l2_norm() > 0.0 && tiny.l2_norm().is_finite());

    t.clear();
    assert_eq!(t, EgmTensor::try_zeros(1, 2).unwrap());
    assert_eq!(t.l2_norm(), 0.0);
    assert_ne!(t.blake3_hash(), h1);
}

#[test]
fn egm_port_energy_grad_and_hard_projection() {
    let port = QuadraticBoundedPort {
        name: "test-bounded-vision",
        modality: ModalityId::VisionVla,
        weight: 2.0,
        target: EgmTensor::from_vec(2, 2, vec![1.0, -1.0, 0.5, 0.0]).unwrap(),
        bound: 1.5,
    };
    let port_ref: &dyn EgmPort = &port;
    assert_eq!(port_ref.port_name(), "test-bounded-vision");
    assert_eq!(port_ref.modality(), ModalityId::VisionVla);
    assert_eq!(port_ref.precision_weight(), 2.0);

    let mut state = EgmTensor::from_vec(2, 2, vec![3.0, -3.0, 1.5, 1.0]).unwrap();
    let coords = [
        RelativityCoords::new(ModalityId::VisionVla, 10, 20, 0),
        RelativityCoords::new(ModalityId::VisionVla, 14, 24, 1),
    ];
    let mut grad = EgmTensor::try_zeros(2, 2).unwrap();

    let e0 = port_ref
        .compute_energy_grad(&state, &coords, &mut grad)
        .unwrap();
    assert!((e0 - 10.0).abs() < 1e-6);
    assert_eq!(grad.data, vec![4.0, -4.0, 2.0, 2.0]);

    for (s, g) in state.data.iter_mut().zip(grad.data.iter()) {
        *s -= 0.25 * *g;
    }
    port_ref.hard_project(&mut state).unwrap();
    assert!(state.data.iter().all(|&v| (-1.5..=1.5).contains(&v)));

    grad.clear();
    let e1 = port_ref
        .compute_energy_grad(&state, &coords, &mut grad)
        .unwrap();
    assert!(e1 < e0);

    state.data[0] = f32::NAN;
    assert!(matches!(
        port_ref.hard_project(&mut state),
        Err(EgmError::HardConstraintViolation(_))
    ));
}

#[test]
fn capsule_content_hash_matches_reference_framing_and_excludes_signature() {
    let mut a = sample_capsule();
    let mut b = sample_capsule();
    b.signature_hex = "ff".repeat(64);

    // Cross-check streaming Blake3Hasher framing against reference flat buffer.
    let mut buf = Vec::new();
    push_framed(&mut buf, "soma.capsule.content_hash/0.1");
    push_framed(&mut buf, &a.schema);
    push_framed(&mut buf, &a.capsule_id);
    push_framed(&mut buf, &a.source_arch);
    push_framed(&mut buf, &a.egm_16kb_hash);
    buf.extend_from_slice(&(a.handbook_rules.len() as u64).to_le_bytes());
    for r in &a.handbook_rules {
        push_framed(&mut buf, r);
    }
    buf.extend_from_slice(&(a.verified_traces.len() as u64).to_le_bytes());
    for tr in &a.verified_traces {
        push_framed(&mut buf, &tr.input_hash);
        push_framed(&mut buf, &tr.trace_hash);
        buf.push(u8::from(tr.verdict_passed));
        push_framed(&mut buf, &tr.suite_id);
    }
    push_framed(&mut buf, &a.publisher_key);

    let h_a = a.content_hash();
    assert_eq!(h_a, hash_bytes(&buf));
    assert_eq!(h_a, b.content_hash());

    a.source_arch = "cuda-sm75-8gb".into();
    assert_ne!(a.content_hash(), b.content_hash());

    let mut c = sample_capsule();
    c.verified_traces[0].verdict_passed = false;
    assert_ne!(c.content_hash(), b.content_hash());
}

#[test]
fn capsule_validate_enforces_strict_blake3_and_fail_closed_rules() {
    assert!(sample_capsule().validate().is_ok());

    let mut bad_schema = sample_capsule();
    bad_schema.schema = "soma.capsule/0.2".into();
    assert!(bad_schema.validate().is_err());

    let mut empty_id = sample_capsule();
    empty_id.capsule_id = "   ".into();
    assert!(empty_id.validate().is_err());

    for bad_hash in [
        "sha256:0000",
        "blake3:",
        "blake3:short",
        &format!("blake3:{}", "A".repeat(64)),
    ] {
        let mut c = sample_capsule();
        c.egm_16kb_hash = bad_hash.into();
        assert!(c.validate().is_err(), "expected rejection for {bad_hash}");
    }

    let mut no_traces = sample_capsule();
    no_traces.verified_traces.clear();
    assert!(no_traces.validate().is_err());

    let mut failing_trace = sample_capsule();
    failing_trace.verified_traces[0].verdict_passed = false;
    assert!(failing_trace.validate().is_err());
}

#[test]
fn tension_ticket_witness_and_quorum_resist_sybil_and_whitespace_padding() {
    let mut t1 = sample_ticket();
    let mut t2 = sample_ticket();
    t2.ticket_id = "ticket-999".into();
    t2.claimed_by = Some("node-nvidia-8gb".into());
    assert_eq!(t1.ticket_hash(), t2.ticket_hash());
    assert!(t1.is_open());
    assert!(!t2.is_open());

    t1.settled_capsule_hash = Some(hash_bytes(b"settled-capsule"));
    assert!(!t1.is_open());

    let base_hash = sample_ticket().ticket_hash();
    let mut t_energy = sample_ticket();
    t_energy.tension_energy_milli = 8751;
    assert_ne!(t_energy.ticket_hash(), base_hash);

    let mut t_tags = sample_ticket();
    t_tags.required_organ_tags.push("wasm-sandbox".into());
    assert_ne!(t_tags.ticket_hash(), base_hash);

    let cap_hash = sample_capsule().content_hash();
    let mut w1 = sample_witness(&cap_hash, "auditor-alpha", 9500);
    let mut w2 = sample_witness(&cap_hash, "auditor-alpha", 9500);
    w2.signature_hex = "00".repeat(64);
    assert_eq!(w1.witness_hash(), w2.witness_hash());

    let mut w_buf = Vec::new();
    push_framed(&mut w_buf, WITNESS_SCHEMA);
    push_framed(&mut w_buf, &w1.capsule_hash);
    push_framed(&mut w_buf, &w1.auditor_id);
    push_framed(&mut w_buf, &w1.hardware_profile);
    push_framed(&mut w_buf, &w1.sandbox_kind);
    w_buf.extend_from_slice(&w1.reproduced_pass_bps.to_le_bytes());
    push_framed(&mut w_buf, &w1.receipt_hash);
    assert_eq!(w1.witness_hash(), hash_bytes(&w_buf));

    w1.sandbox_kind = "qemu".into();
    assert_ne!(w1.witness_hash(), w2.witness_hash());

    assert_eq!(evaluate_quorum_stage(&[], &cap_hash, 9000), PromotionStage::Canary);

    // Sybil spam including whitespace-padded auditor IDs stays at Beta (1 distinct auditor).
    let sybil = vec![
        sample_witness(&cap_hash, "sybil-node", 9500),
        sample_witness(&cap_hash, " sybil-node ", 9600),
        sample_witness(&cap_hash, "\tsybil-node\n", 9900),
        sample_witness(&cap_hash, "   ", 10_000),
    ];
    assert_eq!(evaluate_quorum_stage(&sybil, &cap_hash, 9000), PromotionStage::Beta);

    let other_hash = hash_bytes(b"other-capsule");
    let mut witnesses = vec![
        sample_witness(&cap_hash, "auditor-1", 9000),
        sample_witness(&cap_hash, "auditor-2", 9500),
        sample_witness(&cap_hash, "auditor-3-low", 8999),
        sample_witness(&other_hash, "auditor-4-wrong-cap", 10_000),
        sample_witness(&cap_hash, "auditor-5-overflow", 10_001),
    ];
    assert_eq!(
        evaluate_quorum_stage(&witnesses, &cap_hash, 9000),
        PromotionStage::Beta
    );

    witnesses.push(sample_witness(&cap_hash, "auditor-3", 9200));
    assert_eq!(
        evaluate_quorum_stage(&witnesses, &cap_hash, 9000),
        PromotionStage::Stable
    );
}

#[test]
fn policy_gate_routing_domain_allowlist_and_fail_closed_checks() {
    let gate = PolicyGate::new();
    let ticket = sample_curiosity_ticket();
    let sim = sample_sim_ok();

    // Cross-check ticket_id framing against flat hash_bytes.
    let mut id_buf = Vec::new();
    push_framed(&mut id_buf, "soma.curiosity_ticket.id/0.1");
    push_framed(&mut id_buf, &ticket.subgraph_hash);
    push_framed(&mut id_buf, &ticket.failure_signature);
    push_framed(&mut id_buf, &ticket.epoch_id);
    assert_eq!(ticket.ticket_id, hash_bytes(&id_buf));

    assert!(gate.should_forage(&ticket));
    let mut nan_ticket = ticket.clone();
    nan_ticket.surprise_score = f32::NAN;
    assert!(!gate.should_forage(&nan_ticket));
    let mut low_ticket = ticket.clone();
    low_ticket.surprise_score = 0.24;
    assert!(!gate.should_forage(&low_ticket));

    // AutoPromote happy paths (Egm16Kb & CraftCapsule, subdomain match).
    let mut candidate = sample_candidate();
    assert_eq!(
        gate.evaluate(&ticket, &candidate, &sim).tier,
        ApprovalTier::AutoPromote
    );
    candidate.source_domain = String::from("API.DOCS.RS");
    candidate.mutation_scope = MutationScope::CraftCapsule;
    candidate.compute_minutes = 15;
    assert_eq!(
        gate.evaluate(&ticket, &candidate, &sim).tier,
        ApprovalTier::AutoPromote
    );

    // StageAndNotify for compute budget overflow and CrossDomainRules.
    let mut high_compute = sample_candidate();
    high_compute.compute_minutes = 16;
    assert_eq!(
        gate.evaluate(&ticket, &high_compute, &sim).tier,
        ApprovalTier::StageAndNotify
    );

    let mut cross_domain = sample_candidate();
    cross_domain.mutation_scope = MutationScope::CrossDomainRules;
    assert_eq!(
        gate.evaluate(&ticket, &cross_domain, &sim).tier,
        ApprovalTier::StageAndNotify
    );

    // Domain allowlist checks.
    assert!(gate.is_domain_allowed("github.com"));
    assert!(gate.is_domain_allowed("raw.github.com"));
    assert!(!gate.is_domain_allowed("evil-github.com"));
    assert!(!gate.is_domain_allowed(".github.com"));
    assert!(!gate.is_domain_allowed("github.com."));
    assert!(!gate.is_domain_allowed("github..com"));
    assert!(!gate.is_domain_allowed("github.com.evil.org"));

    // Fail-closed signoff triggers.
    let mut tampered = ticket.clone();
    tampered.ticket_id = hash_bytes(b"tampered");
    assert_eq!(
        gate.evaluate(&tampered, &sample_candidate(), &sim).tier,
        ApprovalTier::RequireHumanSignoff
    );

    for bad_hash in ["sha256:1234", "blake3:", "blake3:not-hex"] {
        let mut c = sample_candidate();
        c.capsule_hash = bad_hash.into();
        assert_eq!(
            gate.evaluate(&ticket, &c, &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );
    }

    let mut dirty = sample_candidate();
    dirty.sanitization_clean = false;
    assert_eq!(
        gate.evaluate(&ticket, &dirty, &sim).tier,
        ApprovalTier::RequireHumanSignoff
    );

    let mut subj_c = sample_candidate();
    subj_c.verifier_kind = VerifierKind::SubjectiveText;
    assert_eq!(
        gate.evaluate(&ticket, &subj_c, &sim).tier,
        ApprovalTier::RequireHumanSignoff
    );

    let mut subj_t = ticket.clone();
    subj_t.verifier_kind = VerifierKind::SubjectiveText;
    assert_eq!(
        gate.evaluate(&subj_t, &sample_candidate(), &sim).tier,
        ApprovalTier::RequireHumanSignoff
    );

    let mut failed_v = sample_candidate();
    failed_v.verifier_passed = false;
    assert_eq!(
        gate.evaluate(&ticket, &failed_v, &sim).tier,
        ApprovalTier::RequireHumanSignoff
    );

    for scope in [
        MutationScope::HandbookAxioms,
        MutationScope::SoulMd,
        MutationScope::Tier0Spine,
    ] {
        let mut c = sample_candidate();
        c.mutation_scope = scope;
        assert_eq!(
            gate.evaluate(&ticket, &c, &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );
    }

    let mut spoofed = sample_candidate();
    spoofed.source_domain = String::from("evil-github.com");
    assert_eq!(
        gate.evaluate(&ticket, &spoofed, &sim).tier,
        ApprovalTier::RequireHumanSignoff
    );

    for bad_sim in [
        SimVerdict {
            locked_split_delta_bps: 5,
            max_regression_bps: 1,
            passed: true,
        },
        SimVerdict {
            locked_split_delta_bps: -1,
            max_regression_bps: 0,
            passed: true,
        },
        SimVerdict {
            locked_split_delta_bps: 5,
            max_regression_bps: 0,
            passed: false,
        },
    ] {
        assert_eq!(
            gate.evaluate(&ticket, &sample_candidate(), &bad_sim).tier,
            ApprovalTier::RequireHumanSignoff
        );
    }
}

#[test]
fn kintsugi_hardening_untrusted_inputs_and_overflow_bounds() {
    // EgmTensor: allocation failure without abort/panic and extreme finite l2_norm.
    assert_eq!(
        EgmTensor::try_zeros(usize::MAX / 2, 1),
        Err(EgmError::InvalidState("tensor allocation failed"))
    );
    // Test legacy deprecated zeros() fallback explicitly.
    #[allow(deprecated)]
    let overflow_zero = EgmTensor::zeros(usize::MAX, 2);
    assert_eq!(overflow_zero.rows, 0);
    assert_eq!(overflow_zero.cols, 0);
    assert!(overflow_zero.is_empty());

    let max_t = EgmTensor::from_vec(1, 1, vec![f32::MAX]).unwrap();
    let max_norm = max_t.l2_norm();
    assert!(max_norm.is_finite() && (max_norm - f32::MAX).abs() / f32::MAX < 1e-6);

    // Capsule: reject blank source_arch/publisher_key/suite_id and invalid trace digests.
    let mut bad_arch = sample_capsule();
    bad_arch.source_arch = "  ".into();
    assert!(bad_arch.validate().is_err());

    let mut bad_pub = sample_capsule();
    bad_pub.publisher_key = "".into();
    assert!(bad_pub.validate().is_err());

    let mut bad_suite = sample_capsule();
    bad_suite.verified_traces[0].suite_id = "   ".into();
    assert!(bad_suite.validate().is_err());

    let mut bad_input = sample_capsule();
    bad_input.verified_traces[0].input_hash = "not-blake3".into();
    assert!(bad_input.validate().is_err());

    let mut bad_trace = sample_capsule();
    bad_trace.verified_traces[0].trace_hash = "blake3:bad".into();
    assert!(bad_trace.validate().is_err());

    // Quorum: reject invalid capsule_hash, min_pass_bps > 10_000, and unhashed receipts.
    let cap_hash = sample_capsule().content_hash();
    let good_witnesses = vec![
        sample_witness(&cap_hash, "a1", 9800),
        sample_witness(&cap_hash, "a2", 9800),
        sample_witness(&cap_hash, "a3", 9800),
    ];
    assert_eq!(
        evaluate_quorum_stage(&good_witnesses, "not-a-digest", 9000),
        PromotionStage::Canary
    );
    assert_eq!(
        evaluate_quorum_stage(&good_witnesses, &cap_hash, 10_001),
        PromotionStage::Canary
    );
    let mut bad_receipts = good_witnesses;
    bad_receipts[2].receipt_hash = "sha256:fake".into();
    assert_eq!(
        evaluate_quorum_stage(&bad_receipts, &cap_hash, 9000),
        PromotionStage::Beta
    );

    // PolicyGate: non-finite or negative min_surprise_for_forage fails closed; RFC host label bounds.
    let mut bad_gate = PolicyGate::new();
    bad_gate.min_surprise_for_forage = f32::NEG_INFINITY;
    assert!(!bad_gate.should_forage(&sample_curiosity_ticket()));
    bad_gate.min_surprise_for_forage = f32::NAN;
    assert!(!bad_gate.should_forage(&sample_curiosity_ticket()));
    bad_gate.min_surprise_for_forage = -0.1;
    assert!(!bad_gate.should_forage(&sample_curiosity_ticket()));

    let gate = PolicyGate::new();
    assert!(!gate.is_domain_allowed("-sub.github.com"));
    assert!(!gate.is_domain_allowed("sub-.github.com"));
    let overlong_label = format!("{}.github.com", "a".repeat(64));
    assert!(!gate.is_domain_allowed(&overlong_label));
    let overlong_host = format!("{}.github.com", "a.".repeat(125));
    assert!(!gate.is_domain_allowed(&overlong_host));
}

#[test]
fn gap_auditor_w4_1_kintsugi_regressions() {
    let cap_hash = sample_capsule().content_hash();

    // P1-1: receipt replay across distinct auditors must only count once.
    let mut r2 = sample_witness(&cap_hash, "auditor-2", 9500);
    let r1 = sample_witness(&cap_hash, "auditor-1", 9500);
    r2.receipt_hash = r1.receipt_hash.clone();
    let r3 = sample_witness(&cap_hash, "auditor-3", 9500);
    assert_eq!(
        evaluate_quorum_stage(&[r1.clone(), r2, r3.clone()], &cap_hash, 9000),
        PromotionStage::Beta
    );

    // P1-1: empty / malformed Ed25519 signature_hex rejected.
    let mut empty_sig = sample_witness(&cap_hash, "auditor-4", 9500);
    empty_sig.signature_hex.clear();
    let mut short_sig = sample_witness(&cap_hash, "auditor-5", 9500);
    short_sig.signature_hex = "bb".repeat(32);
    let mut upper_sig = sample_witness(&cap_hash, "auditor-6", 9500);
    upper_sig.signature_hex = "BB".repeat(64);
    assert_eq!(
        evaluate_quorum_stage(
            &[r1.clone(), empty_sig, short_sig, upper_sig],
            &cap_hash,
            9000
        ),
        PromotionStage::Beta
    );

    // P1-1: case / zero-width / control / interior-whitespace Sybil attempts cannot inflate quorum.
    let sybil_variants = vec![
        sample_witness(&cap_hash, "auditor-1", 9500),
        sample_witness(&cap_hash, "AUDITOR-1", 9500),
        sample_witness(&cap_hash, "auditor-1\u{200b}", 9500),
        sample_witness(&cap_hash, "auditor-1\x00", 9500),
        sample_witness(&cap_hash, "auditor 1", 9500),
    ];
    assert_eq!(
        evaluate_quorum_stage(&sybil_variants, &cap_hash, 9000),
        PromotionStage::Beta
    );

    // P1-1: conflicting failing vote after quorum threshold #3 disqualifies auditor.
    let a1_pass = sample_witness(&cap_hash, "auditor-1", 9500);
    let a2_pass = sample_witness(&cap_hash, "auditor-2", 9500);
    let a3_pass = sample_witness(&cap_hash, "auditor-3", 9500);
    let mut a1_fail = sample_witness(&cap_hash, "AUDITOR-1", 5000);
    a1_fail.receipt_hash = hash_bytes(b"auditor-1-conflict-receipt");
    assert_eq!(
        evaluate_quorum_stage(
            &[a1_pass.clone(), a2_pass.clone(), a3_pass.clone(), a1_fail.clone()],
            &cap_hash,
            9000
        ),
        PromotionStage::Beta
    );
    // Reverse order (fail before pass) also stays disqualified.
    assert_eq!(
        evaluate_quorum_stage(&[a1_fail, a1_pass, a2_pass.clone(), a3_pass.clone()], &cap_hash, 9000),
        PromotionStage::Beta
    );

    // P1-1: empty hardware_profile or sandbox_kind rejected.
    let mut empty_hw = sample_witness(&cap_hash, "auditor-hw", 9500);
    empty_hw.hardware_profile = "  ".into();
    let mut empty_sb = sample_witness(&cap_hash, "auditor-sb", 9500);
    empty_sb.sandbox_kind = "".into();
    assert_eq!(
        evaluate_quorum_stage(&[empty_hw, empty_sb, a2_pass.clone(), a3_pass.clone()], &cap_hash, 9000),
        PromotionStage::Beta
    );

    // P2-2: min_pass_bps == 0 fails closed to Canary.
    assert_eq!(
        evaluate_quorum_stage(&[r1, a2_pass, a3_pass], &cap_hash, 0),
        PromotionStage::Canary
    );

    // P1-2: invalid publisher_key or signature_hex rejected in VerifiedKnowledgeCapsule::validate.
    for bad_pk in [
        "ed25519:pub_m5_ultra_01".to_string(),
        format!("ed25519:{}", "11".repeat(16)),
        format!("ed25519:{}", "AA".repeat(32)),
        "11".repeat(32),
    ] {
        let mut c = sample_capsule();
        c.publisher_key = bad_pk;
        assert!(c.validate().is_err());
    }
    for bad_sig in ["", &"aa".repeat(63), &"AA".repeat(64), &"zz".repeat(64)] {
        let mut c = sample_capsule();
        c.signature_hex = bad_sig.into();
        assert!(c.validate().is_err());
    }

    // P1-2: mixed valid + failing or malformed TraceProof list must be rejected.
    let mut mixed_fail = sample_capsule();
    mixed_fail.verified_traces.push(TraceProof {
        input_hash: hash_bytes(b"input-02"),
        trace_hash: hash_bytes(b"trace-02"),
        verdict_passed: false,
        suite_id: "suite_v2".into(),
    });
    assert!(mixed_fail.validate().is_err());

    let mut mixed_bad_hash = sample_capsule();
    mixed_bad_hash.verified_traces.push(TraceProof {
        input_hash: "not-blake3".into(),
        trace_hash: hash_bytes(b"trace-03"),
        verdict_passed: true,
        suite_id: "suite_v3".into(),
    });
    assert!(mixed_bad_hash.validate().is_err());

    // P2-3: PolicyGate::evaluate rejects invalid ticket subgraph_hash and non-finite surprise_score.
    let gate = PolicyGate::new();
    let candidate = sample_candidate();
    let sim = sample_sim_ok();

    let bad_subgraph_ticket = CuriosityTicket::new(
        SourceTier::Tier1JepaSurprise,
        0.72,
        String::from("not-a-blake3-hash"),
        String::from("panic:alignment-mismatch"),
        String::from("epoch-0042"),
        vec![String::from("rust")],
        VerifierKind::CargoTest,
    );
    assert_eq!(
        gate.evaluate(&bad_subgraph_ticket, &candidate, &sim).tier,
        ApprovalTier::RequireHumanSignoff
    );

    for bad_score in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_surprise = sample_curiosity_ticket();
        bad_surprise.surprise_score = bad_score;
        assert_eq!(
            gate.evaluate(&bad_surprise, &candidate, &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );
    }

    // P2-1: zero-alloc case-insensitive host and strict subdomain matching still work.
    assert!(gate.is_domain_allowed("GITHUB.COM"));
    assert!(gate.is_domain_allowed("Raw.GitHub.Com"));
    assert!(!gate.is_domain_allowed("evil-GITHUB.COM"));
    assert!(!gate.is_domain_allowed("git\u{017f}hub.com"));
}
