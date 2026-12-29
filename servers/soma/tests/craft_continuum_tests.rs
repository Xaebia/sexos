// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests and release microbench for `servers/soma::{spectral_craft, continuum_memory}` (W3-CRAFT).

use core::mem::size_of;
use std::hint::black_box;
use std::time::Instant;

use sex_soma_abi::TelepathyPacket;
use soma::{
    pack_ternary, quantize_absmean_ternary, unpack_ternary, unpack_ternary_at,
    ContinuumMemorySystem, EvictionBoundaryMicroSleep, MemoryTier, MemoryTrace, RrrRenormalizer,
    SkillCode, SleepGate, SpectralCraftBank, TemporalFact, TierPolicy, TieredContinuumMemory,
    PERIOD_MID, PERIOD_SLEEP, PERIOD_SLOW, SKILL_CODE_BYTES, SKILL_M, SKILL_PACKED_BYTES,
};

fn make_synthetic_atoms(out_dim: usize, in_dim: usize, m_atoms: usize) -> Vec<Vec<f32>> {
    let mut state: u64 = 0x534F_4D41_158B_0001;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as f32) / 16_777_216.0 - 0.5
    };
    (0..m_atoms)
        .map(|_| (0..(out_dim * in_dim)).map(|_| next() * 0.25).collect())
        .collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
    let na = a.iter().map(|&x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if na <= 1.0e-8 || nb <= 1.0e-8 {
        0.0
    } else {
        dot / (na * nb)
    }
}

#[test]
fn skill_code_exact_8byte_layout_and_telepathy_parity() {
    assert_eq!(SKILL_M, 12);
    assert_eq!(SKILL_PACKED_BYTES, 6);
    assert_eq!(SKILL_CODE_BYTES, 8);
    assert_eq!(size_of::<SkillCode>(), 8);

    let salt = b"sexos.soma.w3-craft.salt";
    let coeffs_cases: [[f32; 12]; 4] = [
        [0.0; 12],
        [0.9, -0.6, 0.4, 0.0, -0.8, 0.5, 0.3, -0.2, 0.7, -0.4, 0.1, 0.6],
        [-7.0, 7.0, -3.5, 3.5, -1.0, 1.0, -0.25, 0.25, -5.2, 2.8, -6.9, 6.9],
        [1.0e-4, -1.0e-4, 5.0e-5, -5.0e-5, 2.0e-5, 0.0, 9.0e-5, -8.0e-5, 3.0e-5, -4.0e-5, 7.0e-5, -6.0e-5],
    ];

    for (case_idx, coeffs) in coeffs_cases.iter().enumerate() {
        let code = SkillCode::quantize(coeffs).expect("quantize finite coeffs");
        assert_eq!(code.payload_bytes(), 8);
        let wire8 = code.to_bytes();
        assert_eq!(SkillCode::from_bytes(wire8), code);
        assert_eq!(SkillCode::try_from_slice(&wire8).expect("slice"), code);

        // Bit-exact wire parity with sex_soma_abi::TelepathyPacket bytes[0..8].
        let pkt = TelepathyPacket::encode_f32(coeffs, 42, 0x0F, 0xBEEF, salt)
            .expect("encode TelepathyPacket");
        assert_eq!(
            wire8,
            pkt.0[..8],
            "case {case_idx} diverged from TelepathyPacket bytes[0..8]"
        );

        let wrapped = code
            .to_telepathy_packet(42, 0x0F, 0xBEEF, salt)
            .expect("wrap into TelepathyPacket");
        assert_eq!(wrapped, pkt);

        let dec = wrapped.decode_verified(salt).expect("verify packet");
        let abi_f32 = dec.try_dequantize_f32().expect("finite scale");
        let code_f32 = code.dequantize().expect("dequantize");
        for i in 0..SKILL_M {
            assert_eq!(code_f32[i].to_bits(), abi_f32[i].to_bits());
        }

        let (extracted, dec2) = SkillCode::from_telepathy_packet(&wrapped, salt).expect("extract");
        assert_eq!(extracted, code);
        assert_eq!(dec2, dec);

        // Single-bit tamper must fail authentication.
        let mut tampered = wrapped;
        tampered.0[3] ^= 0x01;
        assert!(SkillCode::from_telepathy_packet(&tampered, salt).is_none());
    }

    assert!(SkillCode::try_from_slice(&[0u8; 7]).is_err());
    assert!(SkillCode::try_from_slice(&[0u8; 9]).is_err());
}

#[test]
fn nan_and_inf_rejected_across_craft_and_continuum() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut c = [0.1_f32; SKILL_M];
        c[5] = bad;
        assert!(SkillCode::quantize(&c).is_err());
        assert!(quantize_absmean_ternary(&[0.5, bad, -0.5]).is_err());
    }

    // Non-finite BF16 scales (+Inf, -Inf, qNaN, sNaN).
    for bad_scale in [0x7F80_u16, 0xFF80_u16, 0x7FC1_u16, 0x7F81_u16] {
        let raw = SkillCode::from_bytes([0x88, 0x88, 0x88, 0x88, 0x88, 0x88, bad_scale as u8, (bad_scale >> 8) as u8]);
        assert!(raw.scale_f32().is_none());
        assert!(raw.dequantize().is_err());
        assert!(SkillCode::from_quantized([0; SKILL_M], bad_scale).is_err());
        assert!(SkillCode::try_from_slice(&raw.to_bytes()).is_err());
    }

    let atoms = make_synthetic_atoms(8, 8, SKILL_M);
    let mut bad_atoms = atoms.clone();
    bad_atoms[0][3] = f32::NAN;
    assert!(SpectralCraftBank::from_fp32_atoms(8, 8, &bad_atoms).is_err());

    let mut bank = SpectralCraftBank::from_fp32_atoms(8, 8, &atoms).expect("bank");
    let mut bad_c = [0.2_f32; SKILL_M];
    bad_c[0] = f32::INFINITY;
    assert!(bank.insert("bad", &bad_c).is_err());
    let bad_code = SkillCode::from_bytes([0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x80, 0x7F]);
    assert!(bank.insert_code("bad_code", bad_code).is_err());
    assert!(bank.compose_codes(&[bad_code], &[0.1; 8]).is_err());
    let mut bad_x = [0.1_f32; 8];
    bad_x[2] = f32::NAN;
    assert!(bank.forward_with_coeffs(&[0.1; SKILL_M], &bad_x).is_err());

    // ContinuumMemorySystem ignores non-finite inputs without polluting weights.
    let mut cms = ContinuumMemorySystem::new(4);
    let stats_bad = cms.step_observe(&[1.0, f32::NAN, 0.0, 0.0], &[0.5, 0.5, 0.5, 0.5], 0.9);
    assert!(!stats_bad.fast_updated);
    assert_eq!(cms.step_count, 0);
    assert!(cms.fast.fast_weights.iter().all(|&w| w == 0.0));

    let stats_bad_s = cms.step_observe(&[1.0, 0.0, 0.0, 0.0], &[0.5, 0.5, 0.5, 0.5], f32::NAN);
    assert!(stats_bad_s.fast_updated);
    assert!(cms.fast.fast_weights.iter().all(|w| w.is_finite()));

    let mut tiered = TieredContinuumMemory::new(TierPolicy::default());
    assert!(tiered.observe("nan_val", vec![0.1, f32::NAN], 0.5).is_err());
    assert!(tiered.observe("inf_surp", vec![0.1, 0.2], f32::INFINITY).is_err());
    assert!(tiered.observe("neg_surp", vec![0.1, 0.2], -0.1).is_err());
}

#[test]
fn spectral_craft_ternary_zero_drift_ttt_tent12_and_binary_roundtrip() {
    let vals = [-1_i8, 0, 1, -1, 1, 1, 0, -1, 0];
    let pk = pack_ternary(&vals);
    assert_eq!(unpack_ternary(&pk, vals.len()).expect("unpack"), vals);
    for (i, &v) in vals.iter().enumerate() {
        assert_eq!(unpack_ternary_at(&pk, i), v as f32);
    }

    let atoms = make_synthetic_atoms(64, 64, SKILL_M);
    let mut bank = SpectralCraftBank::from_fp32_atoms(64, 64, &atoms).expect("bank");
    for k in 0..256 {
        let mut coeffs = [0.0_f32; SKILL_M];
        for m in 0..SKILL_M {
            coeffs[m] = (((k * 7 + m * 13) % 15) as f32 - 7.0) * 0.15;
        }
        bank.insert(format!("craft_{k}"), &coeffs).expect("insert");
    }
    let (total_comp, marginal_comp) = bank.compression_ratio_vs_fp16();
    assert!(total_comp > 120.0, "total_comp={total_comp:.1}x");
    assert!(marginal_comp > 1000.0, "marginal_comp={marginal_comp:.1}x");

    let probe_x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.11).sin()).collect();
    let baseline = bank.compose_delta(&["craft_0", "craft_7"], &probe_x).expect("compose");

    // Mount an unseen skill via 12-scalar TTT and another via Hadamard-12 SPSA TENT-12.
    let true_coeffs = [0.9, -0.6, 0.4, 0.0, -0.8, 0.5, 0.3, -0.2, 0.7, -0.4, 0.1, 0.6];
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut base_logits = Vec::new();
    for s in 0..16 {
        let x: Vec<f32> = (0..64)
            .map(|i| (((s * 31 + i * 7) as f32) * 0.17).cos())
            .collect();
        let y = bank.forward_with_coeffs(&true_coeffs, &x).expect("fwd");
        let bl: Vec<f32> = (0..64).map(|j| (((s + j) % 5) as f32) * 0.15).collect();
        xs.push(x);
        ys.push(y);
        base_logits.push(bl);
    }

    let (_, init_mse, final_mse) = bank
        .spectral_ttt_adapt("ephemeral_ttt", &xs, &ys, 80, 0.08)
        .expect("ttt");
    assert!(final_mse < init_mse * 0.05, "init={init_mse}, final={final_mse}");

    let (_, init_h, final_h) = bank
        .tent12_hadamard_spsa_adapt("ephemeral_tent", &base_logits[..8], &xs[..8], 24, 0.35, 0.03)
        .expect("tent12");
    assert!(final_h < init_h * 0.8, "init_h={init_h}, final_h={final_h}");

    // Unmount both new skills -> bit-exact 0.0 drift!
    assert!(bank.remove("ephemeral_ttt").is_some());
    assert!(bank.remove("ephemeral_tent").is_some());
    let after = bank.compose_delta(&["craft_0", "craft_7"], &probe_x).expect("compose after");
    let max_drift = baseline
        .iter()
        .zip(after.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(max_drift, 0.0);
    for (a, b) in baseline.iter().zip(after.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Binary encode/decode round-trip must be bit-exact and reject corruption.
    let encoded = bank.encode_bytes().expect("encode bank");
    let decoded = SpectralCraftBank::decode_bytes(&encoded).expect("decode bank");
    assert_eq!(
        decoded.compose_delta(&["craft_0", "craft_7"], &probe_x).expect("decoded compose"),
        baseline
    );
    let mut corrupt = encoded.clone();
    corrupt.push(0xFF);
    assert!(SpectralCraftBank::decode_bytes(&corrupt).is_err());
    corrupt.truncate(encoded.len());
    corrupt[0] ^= 0xFF;
    assert!(SpectralCraftBank::decode_bytes(&corrupt).is_err());
}

#[test]
fn continuum_hope_bands_sleep_gate_rrr_and_micro_sleep() {
    let mut cms = ContinuumMemorySystem::new(4);
    let key_a = [1.0, 0.0, 0.0, 0.0];
    let val_a = [0.2, 0.9, -0.3, 0.5];
    let key_b = [0.0, 1.0, 0.0, 0.0];
    let val_b = [-0.6, 0.4, 0.8, 0.1];

    for step in 1..=260 {
        let (k, v) = if step % 2 == 1 {
            (&key_a, &val_a)
        } else {
            (&key_b, &val_b)
        };
        let stats = cms.step_observe(k, v, 0.9);
        assert!(stats.fast_updated);
        assert_eq!(stats.mid_updated, step % PERIOD_MID == 0);
        assert_eq!(stats.slow_updated, step % PERIOD_SLOW == 0);
        assert_eq!(stats.sleep_updated, step % PERIOD_SLEEP == 0);
    }
    assert!(cosine_sim(&cms.query(&key_a), &val_a) > 0.98);
    assert!(cosine_sim(&cms.query(&key_b), &val_b) > 0.98);

    // Binary encode/decode round-trip.
    let encoded = cms.encode_bytes().expect("encode cms");
    let decoded = ContinuumMemorySystem::decode_bytes(&encoded).expect("decode cms");
    assert_eq!(decoded, cms);
    let mut bad = encoded;
    bad[0] ^= 1;
    assert!(ContinuumMemorySystem::decode_bytes(&bad).is_err());

    // Bounded SleepGate: conflict eviction + hard capacity caps under heavy ingestion.
    let mut gate = SleepGate::with_capacity_limits(16, 8);
    assert!(gate
        .ingest_fact(TemporalFact::new("Task", "offset", "16", 1, 0.85, false))
        .is_none());
    let conflict = gate
        .ingest_fact(TemporalFact::new("Task", "offset", "24", 2, 0.9, false))
        .expect("conflict");
    assert_eq!(conflict.evicted_value, "16");
    assert_eq!(conflict.retained_value, "24");
    for i in 0..200_u64 {
        let _ = gate.ingest_fact(TemporalFact::new(
            format!("e{i}"),
            "k",
            format!("v{i}"),
            10 + i,
            0.5,
            i % 10 == 0,
        ));
        assert!(gate.len() <= 16);
        assert!(gate.eviction_history().len() <= 8);
    }

    // RRR selectionist sleep renormalizer.
    let target_energy = 2.5_f32;
    let rrr = RrrRenormalizer::new(2, target_energy, 0.5);
    let mut traces = vec![
        MemoryTrace {
            id: "noisy".into(),
            energy: 0.4,
            resonance_hits: 0,
            verified_coactivations: 0,
            weight_vec: vec![0.4, 0.0],
        },
        MemoryTrace {
            id: "res_unv".into(),
            energy: 0.6,
            resonance_hits: 3,
            verified_coactivations: 0,
            weight_vec: vec![0.6, 0.0],
        },
        MemoryTrace {
            id: "res_ver".into(),
            energy: 0.6,
            resonance_hits: 4,
            verified_coactivations: 3,
            weight_vec: vec![0.0, 0.6],
        },
    ];
    let rep = rrr.consolidate(&mut traces);
    assert_eq!(rep.pruned_count, 1);
    assert_eq!(rep.reinforced_count, 1);
    assert!((rep.post_renormalized_energy - target_energy).abs() < 1.0e-4);

    // Eviction-boundary micro-sleep + limit=0 no-growth guard.
    let mut ms_zero = EvictionBoundaryMicroSleep::new(0, 2);
    for _ in 0..32 {
        let r = ms_zero.observe_kv_token(vec![1.0; 4], vec![0.5; 4], 0.9, &mut cms);
        assert!(!r.triggered);
        assert!(ms_zero.kv_span.is_empty());
    }

    let mut ms_cms = ContinuumMemorySystem::new(4);
    let mut ms = EvictionBoundaryMicroSleep::new(4, 3);
    let tokens = [
        (vec![1.0, 0.0, 0.0, 0.0], vec![0.8, 0.1, 0.0, 0.2], 0.9),
        (vec![0.0, 1.0, 0.0, 0.0], vec![0.1, 0.9, -0.2, 0.0], 0.8),
        (vec![0.0, 0.0, 1.0, 0.0], vec![-0.3, 0.2, 0.7, 0.4], 0.85),
        (vec![0.0, 0.0, 0.0, 1.0], vec![0.5, -0.4, 0.1, 0.9], 0.95),
    ];
    for (i, (k, v, s)) in tokens.iter().enumerate() {
        let r = ms.observe_kv_token(k.clone(), v.clone(), *s, &mut ms_cms);
        if i == 3 {
            assert!(r.triggered);
            assert_eq!(r.evict_kv_tokens, 4);
            assert!(r.final_recall_mse < 0.05);
        }
    }
    assert!(ms.kv_span.is_empty());
    assert!(cosine_sim(&ms_cms.query(&tokens[0].0), &tokens[0].1) > 0.95);
}

#[test]
fn tiered_continuum_promotion_decay_and_bounded_eviction() {
    let policy = TierPolicy {
        fast_cap: 8,
        medium_cap: 6,
        slow_cap: 4,
        promote_to_medium_surprise: 0.6,
        promote_to_slow_surprise: 1.2,
        fast_decay: 0.5,
        medium_decay: 0.85,
        slow_decay: 0.98,
        evict_threshold: 0.1,
    };
    let mut mem = TieredContinuumMemory::new(policy);

    // Surprise-gated promotion Fast -> Medium -> Slow.
    assert_eq!(mem.observe("k1", vec![1.0, 2.0], 0.4).expect("fast"), MemoryTier::Fast);
    assert_eq!(mem.tier_of("k1"), Some(MemoryTier::Fast));
    assert_eq!(mem.observe("k1", vec![1.0, 2.0], 0.8).expect("med"), MemoryTier::Medium);
    assert_eq!(mem.tier_of("k1"), Some(MemoryTier::Medium));
    assert_eq!(mem.observe("k1", vec![1.0, 2.0], 1.5).expect("slow"), MemoryTier::Slow);
    assert_eq!(mem.tier_of("k1"), Some(MemoryTier::Slow));
    assert_eq!(mem.total_promotions, 2);

    // Differential decay: Fast decays far faster than Medium and Slow.
    mem.observe("fast_ephemeral", vec![0.1], 0.3).expect("f");
    mem.observe("med_item", vec![0.2], 0.3).expect("m");
    mem.observe("med_item", vec![0.2], 0.7).expect("promote m");
    for _ in 0..4 {
        let _ = mem.decay_step();
    }
    assert!(mem.get("fast_ephemeral").is_none());
    assert!(mem.get("med_item").is_some());
    assert!(mem.get("k1").is_some());

    // Bounded capacity eviction under 500 inserts across all tiers.
    for i in 0..500_u32 {
        let k = format!("item_{i:04}");
        let s = 0.2 + ((i % 7) as f32) * 0.1;
        let _ = mem.observe(k.clone(), vec![i as f32], s).expect("obs");
        if i % 3 == 0 {
            let _ = mem.observe(k.clone(), vec![i as f32], 0.9).expect("med");
        }
        if i % 5 == 0 {
            let _ = mem.observe(k, vec![i as f32], 1.5).expect("slow");
        }
        assert!(mem.tier_len(MemoryTier::Fast) <= policy.fast_cap);
        assert!(mem.tier_len(MemoryTier::Medium) <= policy.medium_cap);
        assert!(mem.tier_len(MemoryTier::Slow) <= policy.slow_cap);
    }
    assert!(mem.total_evictions > 0);
    // Deterministic sorted BTreeMap order.
    let slow_keys = mem.keys_in_tier(MemoryTier::Slow);
    assert!(slow_keys.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn bench_w3_craft_quantize_and_compose() {
    let coeffs = [0.9_f32, -0.6, 0.4, 0.0, -0.8, 0.5, 0.3, -0.2, 0.7, -0.4, 0.1, 0.6];
    let q_iters = 100_000_usize;
    let t0 = Instant::now();
    let mut q_sink = 0_u64;
    for i in 0..q_iters {
        let mut c = coeffs;
        c[0] += (i & 7) as f32 * 1.0e-4;
        let code = SkillCode::quantize(black_box(&c)).expect("quantize");
        q_sink ^= u64::from_le_bytes(black_box(code.to_bytes()));
    }
    let quantize_ns = (t0.elapsed().as_nanos() as f64) / (q_iters as f64);
    black_box(q_sink);

    let atoms = make_synthetic_atoms(64, 64, SKILL_M);
    let mut bank = SpectralCraftBank::from_fp32_atoms(64, 64, &atoms).expect("bank");
    bank.insert("s0", &coeffs).expect("s0");
    bank.insert("s1", &[-0.5, 0.3, 0.7, -0.2, 0.1, -0.8, 0.4, 0.6, -0.3, 0.2, -0.1, 0.9])
        .expect("s1");
    let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin()).collect();
    let names = ["s0", "s1"];

    let c_iters = 5_000_usize;
    let mut out_buf = vec![0.0_f32; 64];

    // Verify zero-alloc *_into APIs match reference ternary matvec across aligned & unaligned dims.
    for &(od, id) in &[(64usize, 64usize), (5, 64), (3, 64), (7, 13), (5, 20), (3, 1)] {
        let a = make_synthetic_atoms(od, id, SKILL_M);
        let mut b = SpectralCraftBank::from_fp32_atoms(od, id, &a).expect("bank");
        b.insert("s0", &coeffs).expect("s0");
        b.insert("s1", &[-0.5, 0.3, 0.7, -0.2, 0.1, -0.8, 0.4, 0.6, -0.3, 0.2, -0.1, 0.9])
            .expect("s1");
        let xv: Vec<f32> = (0..id).map(|i| ((i as f32) * 0.19).cos()).collect();
        let ref_y = {
            let cs0 = b.get("s0").expect("s0").dequantize().expect("dq0");
            let cs1 = b.get("s1").expect("s1").dequantize().expect("dq1");
            let mut ry = vec![0.0_f32; od];
            for m in 0..SKILL_M {
                let scale = (cs0[m] + cs1[m]) * b.atom_gammas[m];
                let pk = &b.packed_atoms[m * b.bytes_per_atom..(m + 1) * b.bytes_per_atom];
                for r in 0..od {
                    let mut acc = 0.0_f32;
                    for c in 0..id {
                        acc += unpack_ternary_at(pk, r * id + c) * xv[c];
                    }
                    ry[r] += acc * scale;
                }
            }
            ry
        };
        let mut got = vec![123.0_f32; od];
        b.compose_delta_into(&["s0", "s1"], &xv, &mut got)
            .expect("compose_delta_into");
        let max_err = got
            .iter()
            .zip(ref_y.iter())
            .map(|(g, r)| (g - r).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1.0e-5, "od={od} id={id} max_err={max_err}");
        let mut got_codes = vec![0.0_f32; od];
        b.compose_codes_into(
            &[*b.get("s0").expect("s0"), *b.get("s1").expect("s1")],
            &xv,
            &mut got_codes,
        )
        .expect("compose_codes_into");
        assert_eq!(got, got_codes);
        let mut short_out = vec![0.0_f32; od.saturating_sub(1)];
        assert!(b.forward_with_coeffs_into(&coeffs, &xv, &mut short_out).is_err());
    }

    // Warmup.
    for _ in 0..500 {
        bank.compose_delta_into(black_box(&names), black_box(&x), black_box(&mut out_buf))
            .expect("compose_into");
    }

    fn run_5<F: FnMut() -> f32>(iters: usize, mut f: F) -> (f64, f64, f64) {
        let mut samples = [0.0_f64; 5];
        for s in &mut samples {
            let t = Instant::now();
            let mut sink = 0.0_f32;
            for _ in 0..iters {
                sink += f();
            }
            black_box(sink);
            *s = (t.elapsed().as_nanos() as f64) / (iters as f64);
        }
        samples.sort_by(f64::total_cmp);
        (samples[0], samples[2], samples[4])
    }

    let (a_min, a_p50, a_p99) = run_5(c_iters, || {
        let y = bank.compose_delta(black_box(&names), black_box(&x)).expect("compose");
        y[0]
    });
    let (ci_min, ci_p50, ci_p99) = run_5(c_iters, || {
        bank.compose_delta_into(black_box(&names), black_box(&x), black_box(&mut out_buf))
            .expect("compose_into");
        out_buf[0]
    });
    let mut summed_coeffs = [0.0_f32; SKILL_M];
    for &n in &names {
        let dq = bank.get(n).expect("skill").dequantize().expect("dq");
        for m in 0..SKILL_M {
            summed_coeffs[m] += dq[m];
        }
    }
    let (fi_min, fi_p50, fi_p99) = run_5(c_iters, || {
        bank.forward_with_coeffs_into(
            black_box(&summed_coeffs),
            black_box(&x),
            black_box(&mut out_buf),
        )
        .expect("fwd_into");
        out_buf[0]
    });

    println!(
        "BENCH w3_craft: quantize_ns={quantize_ns:.1} compose_ns={a_p50:.1} compose_alloc=({a_min:.1}/{a_p50:.1}/{a_p99:.1}) compose_into=({ci_min:.1}/{ci_p50:.1}/{ci_p99:.1}) fwd_into=({fi_min:.1}/{fi_p50:.1}/{fi_p99:.1})"
    );
}

#[test]
fn unpack_ternary_at_oob_returns_zero() {
    assert_eq!(unpack_ternary_at(&[], 0), 0.0);
    assert_eq!(unpack_ternary_at(&[], usize::MAX), 0.0);

    let pk = pack_ternary(&[1_i8, -1, 1, -1, 1]);
    assert_eq!(pk.len(), 2);
    assert_eq!(unpack_ternary_at(&pk, 4), 1.0);
    // Remaining slots in the trailing byte are zero-padded.
    assert_eq!(unpack_ternary_at(&pk, 5), 0.0);
    assert_eq!(unpack_ternary_at(&pk, 7), 0.0);
    // First index past the final packed byte and extreme indices must not panic.
    assert_eq!(unpack_ternary_at(&pk, 8), 0.0);
    assert_eq!(unpack_ternary_at(&pk, 1024), 0.0);
    assert_eq!(unpack_ternary_at(&pk, usize::MAX), 0.0);
}

#[test]
fn cms_decode_bytes_rejects_oversized_dim_and_truncated_headers_before_alloc() {
    let make_header = |dim: u32| -> Vec<u8> {
        let mut buf = Vec::with_capacity(24);
        buf.extend_from_slice(b"SOMA-CM1");
        buf.extend_from_slice(&1_u32.to_le_bytes());
        buf.extend_from_slice(&dim.to_le_bytes());
        buf.extend_from_slice(&0_u64.to_le_bytes());
        buf
    };

    assert_eq!(soma::continuum_memory::MAX_CMS_DECODE_BYTES, 64 * 1024 * 1024);

    // dim = 1182 requires 67_118_688 float bytes (> 64 MiB), dim = 4096 requires ~768 MiB,
    // and dim = u32::MAX overflows checked usize arithmetic.
    for oversized_dim in [1182_u32, 2048, 4096, 65536, u32::MAX] {
        let hdr = make_header(oversized_dim);
        let err = ContinuumMemorySystem::decode_bytes(&hdr)
            .expect_err("oversized SOMA-CM1 dim must be rejected");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("MAX_CMS_DECODE_BYTES") || msg.contains("overflow"),
            "dim={oversized_dim} unexpected err: {msg}"
        );
    }

    // dim = 1181 fits under 64 MiB (67_005_216 bytes) but a 24-byte truncated buffer must be
    // rejected before any Vec::with_capacity allocation.
    let truncated_ok_dim = make_header(1181);
    let err = ContinuumMemorySystem::decode_bytes(&truncated_ok_dim)
        .expect_err("truncated SOMA-CM1 payload must be rejected");
    assert!(
        format!("{err:?}").contains("payload length"),
        "unexpected err: {err:?}"
    );

    // dim = 0 remains a valid empty round-trip.
    let zero = ContinuumMemorySystem::new(0);
    let enc = zero.encode_bytes().expect("encode dim=0");
    assert_eq!(ContinuumMemorySystem::decode_bytes(&enc).expect("decode dim=0"), zero);
}

#[test]
fn continuum_step_observe_extreme_magnitude_clamps_in_f64_without_poison() {
    let dim = 4;
    let mut cms = ContinuumMemorySystem::new(dim);
    let huge = [1e20_f32; 4];

    let stats = cms.step_observe(&huge, &huge, 0.9);
    assert!(
        stats.fast_updated,
        "extreme finite [1e20; 4] key must not be dropped by f32 norm overflow"
    );
    assert!(stats.pre_recall_error.is_finite());
    assert!(stats.post_recall_error.is_finite());
    assert!(cms.fast.fast_weights.iter().all(|w| w.is_finite()));
    assert!(cms.fast.w_write.iter().all(|w| w.is_finite()));
    assert!(cms.fast.w_erase.iter().all(|w| w.is_finite()));
    assert!(cms.fast.b_write.is_finite());
    assert!(cms.fast.b_erase.is_finite());

    let frob_sq: f64 = cms
        .fast
        .fast_weights
        .iter()
        .map(|&w| (w as f64) * (w as f64))
        .sum();
    let frob = frob_sq.sqrt();
    assert!(
        frob.is_finite() && frob <= 64.0 + 1e-3,
        "fast_weights frobenius norm exceeded cap: {frob}"
    );

    let ww_norm = cms
        .fast
        .w_write
        .iter()
        .map(|&w| (w as f64) * (w as f64))
        .sum::<f64>()
        .sqrt();
    let we_norm = cms
        .fast
        .w_erase
        .iter()
        .map(|&w| (w as f64) * (w as f64))
        .sum::<f64>()
        .sqrt();
    assert!(ww_norm <= 4.0 + 1e-3, "w_write norm exceeded cap: {ww_norm}");
    assert!(we_norm <= 4.0 + 1e-3, "w_erase norm exceeded cap: {we_norm}");

    let q = cms.query(&huge);
    assert_eq!(q.len(), dim);
    assert!(q.iter().all(|x| x.is_finite()));
}
