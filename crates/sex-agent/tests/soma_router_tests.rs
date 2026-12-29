// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for `sex_agent::soma_router`.

use sex_agent::soma_router::{
    AgentRunSpec, BurstClass, DvfsPhase, HardwareBudget, JepaDomain, KvBudgetError, KvFormat,
    KvGeometry, Outcome, RouteReason, RouteTier, SomaAgentRouter, SomaRouterConfig,
    DEFAULT_MAX_DEVICE_TEMP_C, GIB, MIB, VERIFY_ALL_KNOWN, VERIFY_AUDIO_ECHOGRAM,
    VERIFY_AUDIO_PHASE_PLV, VERIFY_COMPILER_OR_KANI, VERIFY_NONE, VERIFY_PKU_BOUNDS,
    VERIFY_RAY_ENERGY_CONSERVED, VERIFY_SCHED_DEADLINE,
};

fn default_8gb_router() -> SomaAgentRouter {
    // 8 GiB RTX 3070 with 512 MiB headroom and 4.5 GiB model weights -> 3.0 GiB KV budget.
    let hw = HardwareBudget::rtx_3070_8gb(4_608 * MIB);
    let geom = KvGeometry::new(32, 8, 128);
    SomaAgentRouter::new(SomaRouterConfig::new(hw, geom))
}

#[test]
fn fast_turbo_quant_kv_byte_math_and_overflow_guards() {
    assert_eq!(KvFormat::Fp16.bytes_per_vec(128), Some(256));
    assert_eq!(KvFormat::Bits2Qjl1.bytes_per_vec(128), Some(56));
    assert_eq!(KvFormat::Bits3Qjl1.bytes_per_vec(128), Some(72));
    assert_eq!(KvFormat::Bits4Qjl1.bytes_per_vec(128), Some(88));

    assert_eq!(KvFormat::Fp16.compression_ratio_x100(128), Some(100));
    assert_eq!(KvFormat::Bits4Qjl1.compression_ratio_x100(128), Some(291));
    assert_eq!(KvFormat::Bits3Qjl1.compression_ratio_x100(128), Some(356));
    assert_eq!(KvFormat::Bits2Qjl1.compression_ratio_x100(128), Some(457));

    // All supported head dims match `Fast-TurboQuant` (8 + mse_bytes + qjl_bytes).
    for (dim, b2, b3, b4) in [
        (32u64, 20u64, 24u64, 28u64),
        (64, 32, 40, 48),
        (128, 56, 72, 88),
        (256, 104, 136, 168),
    ] {
        assert_eq!(KvFormat::Bits2Qjl1.bytes_per_vec(dim), Some(b2));
        assert_eq!(KvFormat::Bits3Qjl1.bytes_per_vec(dim), Some(b3));
        assert_eq!(KvFormat::Bits4Qjl1.bytes_per_vec(dim), Some(b4));
    }

    // Unsupported dims rejected.
    assert_eq!(KvFormat::Bits3Qjl1.bytes_per_vec(96), None);
    assert_eq!(KvFormat::Fp16.bytes_per_vec(0), None);

    // Overflow checks on u64::MAX inputs.
    let geom = KvGeometry::new(32, 8, 128);
    assert_eq!(
        geom.estimate_kv_bytes(u64::MAX, KvFormat::Bits3Qjl1),
        Err(KvBudgetError::Overflow)
    );
    let huge_geom = KvGeometry::new(u64::MAX, 2, 128);
    assert_eq!(
        huge_geom.bytes_per_token(KvFormat::Fp16),
        Err(KvBudgetError::Overflow)
    );
    assert_eq!(KvFormat::Fp16.bytes_per_vec(u64::MAX), None);

    // Zero geometry rejected cleanly without div-by-zero.
    let zero_geom = KvGeometry::new(0, 8, 128);
    assert_eq!(
        zero_geom.max_context_tokens(8 * GIB, KvFormat::Fp16),
        Err(KvBudgetError::InvalidGeometry)
    );

    // Overflow inside router input estimation escalates instead of wrapping or OOMing.
    let router = default_8gb_router();
    let overflow_run = AgentRunSpec::new(&["rust"], u64::MAX, false, false)
        .with_expected_output_tokens(u64::MAX);
    let decision = router.route(&overflow_run);
    assert_eq!(decision.tier, RouteTier::EscalateProvider);
    assert_eq!(decision.reason, RouteReason::KvBudgetOverflow);
    assert_eq!(decision.dvfs_phase, DvfsPhase::Idle);
    assert_eq!(decision.selected_kv_format, None);
}

#[test]
fn vram_fit_8gb_budget_shows_real_356x_longer_context() {
    let geom = KvGeometry::new(32, 8, 128);
    let budget_8gib = 8 * GIB;

    let fp16_tokens = geom.max_context_tokens(budget_8gib, KvFormat::Fp16).unwrap();
    let b4_tokens = geom
        .max_context_tokens(budget_8gib, KvFormat::Bits4Qjl1)
        .unwrap();
    let b3_tokens = geom
        .max_context_tokens(budget_8gib, KvFormat::Bits3Qjl1)
        .unwrap();
    let b2_tokens = geom
        .max_context_tokens(budget_8gib, KvFormat::Bits2Qjl1)
        .unwrap();

    // 32 * 8 * 2 = 512 vectors/token:
    // FP16: 131_072 B/tok -> 65_536 tokens in 8 GiB.
    // Bits3Qjl1: 36_864 B/tok -> 233_016 tokens in 8 GiB (3.5555x ≈ 3.56x).
    assert_eq!(fp16_tokens, 65_536);
    assert_eq!(b4_tokens, 190_650);
    assert_eq!(b3_tokens, 233_016);
    assert_eq!(b2_tokens, 299_593);

    let ratio_3b = b3_tokens as f64 / fp16_tokens as f64;
    let ratio_2b = b2_tokens as f64 / fp16_tokens as f64;
    assert!((ratio_3b - 3.5555).abs() < 0.01, "ratio_3b={ratio_3b}");
    assert!((ratio_2b - 4.5714).abs() < 0.01, "ratio_2b={ratio_2b}");

    println!(
        "BENCH soma_router_kv_8gib: fp16={fp16_tokens} b4={b4_tokens} b3={b3_tokens} ({ratio_3b:.2}x) b2={b2_tokens} ({ratio_2b:.2}x)"
    );

    // Router chooses Bits3Qjl1 when context exceeds FP16 & Bits4Qjl1 but fits Bits3Qjl1.
    let mut cfg = SomaRouterConfig::new(HardwareBudget::rtx_3070_8gb(0), geom);
    cfg.hardware.reserved_bytes = 0; // exact 8 GiB KV budget
    cfg.allow_2bit_fallback = false;
    let router = SomaAgentRouter::new(cfg);

    let fits_fp16 = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(65_536);
    assert_eq!(
        router.route(&fits_fp16).selected_kv_format,
        Some(KvFormat::Fp16)
    );

    let fits_b4 = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(100_000);
    assert_eq!(
        router.route(&fits_b4).selected_kv_format,
        Some(KvFormat::Bits4Qjl1)
    );

    let fits_b3 = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(200_000);
    let d3 = router.route(&fits_b3);
    assert_eq!(d3.tier, RouteTier::FastLocal);
    assert_eq!(d3.selected_kv_format, Some(KvFormat::Bits3Qjl1));
    assert!(d3.kv_bytes_required <= budget_8gib);

    let exceeds_b3 = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(233_017);
    let d_esc = router.route(&exceeds_b3);
    assert_eq!(d_esc.tier, RouteTier::EscalateProvider);
    assert_eq!(d_esc.reason, RouteReason::KvBudgetExceeded);
    assert!(d_esc.kv_bytes_required > budget_8gib);

    // Enabling 2-bit fallback unlocks 4.57x context up to 299_593 tokens.
    cfg.allow_2bit_fallback = true;
    let router_2b = SomaAgentRouter::new(cfg);
    let d2 = router_2b.route(&exceeds_b3);
    assert_eq!(d2.tier, RouteTier::FastLocal);
    assert_eq!(d2.selected_kv_format, Some(KvFormat::Bits2Qjl1));

    let exceeds_b2 = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(299_594);
    assert_eq!(
        router_2b.route(&exceeds_b2).tier,
        RouteTier::EscalateProvider
    );

    // 16 GiB unified-memory laptop preset reserves 4 GiB OS/UI headroom.
    let laptop = HardwareBudget::unified_16gb_laptop(6 * GIB);
    assert_eq!(laptop.available_kv_bytes(), 6 * GIB);
}

#[test]
fn verifier_escalation_invariant_code_repair_never_takes_fast_local() {
    let router = default_8gb_router();

    // Baseline low-surprise non-code run takes FastLocal.
    let simple = AgentRunSpec::new(&["notes"], 512, false, false).with_surprise_q16(1_024);
    let d_fast = router.route(&simple);
    assert_eq!(d_fast.tier, RouteTier::FastLocal);
    assert_eq!(d_fast.reason, RouteReason::LowSurpriseLocal);
    assert_eq!(d_fast.verifier_flags, VERIFY_NONE);
    assert!(!d_fast.requires_verifier());

    // Sweep surprise, craft counts, and body sizes: code repair NEVER takes FastLocal.
    for surprise in [0u32, 1, 16_384, 32_768, u32::MAX] {
        for body in [0u64, 16, 4_096, 128 * 1024] {
            let repair = AgentRunSpec::new(&["rust", "sex-agent"], body, true, false)
                .with_surprise_q16(surprise);
            let d = router.route(&repair);
            assert_ne!(d.tier, RouteTier::FastLocal);
            assert_eq!(d.tier, RouteTier::VerifiedLocal);
            assert_eq!(d.reason, RouteReason::CodeRepair);
            assert_ne!(d.verifier_flags & VERIFY_COMPILER_OR_KANI, 0);
            assert!(d.requires_verifier());
        }
    }

    // Explicit deterministic verify also enforces VERIFY_COMPILER_OR_KANI.
    let det = AgentRunSpec::new(&["ops"], 64, false, true).with_verifier_flags(VERIFY_PKU_BOUNDS);
    let d_det = router.route(&det);
    assert_eq!(d_det.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_det.reason, RouteReason::DeterministicVerifyRequired);
    assert_eq!(
        d_det.verifier_flags,
        VERIFY_PKU_BOUNDS | VERIFY_COMPILER_OR_KANI
    );

    // High surprise without code_repair promotes to VerifiedLocal + VERIFY_COMPILER_OR_KANI.
    let high_surprise = AgentRunSpec::new(&[], 64, false, false).with_surprise_q16(32_768);
    let d_hi = router.route(&high_surprise);
    assert_eq!(d_hi.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_hi.reason, RouteReason::HighSurprise);
    assert_ne!(d_hi.verifier_flags & VERIFY_COMPILER_OR_KANI, 0);

    // CodeAst domain promotes even with is_code_repair == false.
    let ast = AgentRunSpec::new(&[], 32, false, false).with_domain(JepaDomain::CodeAst);
    let d_ast = router.route(&ast);
    assert_eq!(d_ast.tier, RouteTier::VerifiedLocal);
    assert_ne!(d_ast.verifier_flags & VERIFY_COMPILER_OR_KANI, 0);
}

#[test]
fn consecutive_local_failures_auto_escalate_and_reset_on_verified_complete() {
    let mut router = default_8gb_router();
    let simple = AgentRunSpec::new(&[], 128, false, false);

    assert_eq!(router.consecutive_local_failures(), 0);
    assert_eq!(router.route(&simple).tier, RouteTier::FastLocal);

    // 2 local failures (< default threshold 3) remain local.
    router.record_outcome(RouteTier::FastLocal, Outcome::Failed, false);
    router.record_outcome(RouteTier::VerifiedLocal, Outcome::Failed, false);
    assert_eq!(router.consecutive_local_failures(), 2);
    assert!(!router.is_failure_escalated());
    assert_eq!(router.route(&simple).tier, RouteTier::FastLocal);

    // Unverified completion must NOT reset the failure streak.
    router.record_outcome(RouteTier::VerifiedLocal, Outcome::Complete, false);
    assert_eq!(router.consecutive_local_failures(), 2);

    // 3rd local failure triggers automatic EscalateProvider even for tiny low-surprise runs.
    router.record_outcome(RouteTier::VerifiedLocal, Outcome::Failed, false);
    assert_eq!(router.consecutive_local_failures(), 3);
    assert!(router.is_failure_escalated());
    let d_esc = router.route(&simple);
    assert_eq!(d_esc.tier, RouteTier::EscalateProvider);
    assert_eq!(d_esc.reason, RouteReason::ConsecutiveLocalFailures);
    assert_eq!(d_esc.dvfs_phase, DvfsPhase::Idle);

    // Remote provider failure does not inflate consecutive_local_failures.
    router.record_outcome(RouteTier::EscalateProvider, Outcome::Failed, false);
    assert_eq!(router.consecutive_local_failures(), 3);

    // Verified Outcome::Complete resets the counter and restores local dispatch.
    router.record_outcome(RouteTier::EscalateProvider, Outcome::Complete, true);
    assert_eq!(router.consecutive_local_failures(), 0);
    assert!(!router.is_failure_escalated());
    assert_eq!(router.route(&simple).tier, RouteTier::FastLocal);
}

#[test]
fn dvfs_phase_burst_class_and_abi_constant_parity() {
    assert_eq!(RouteTier::FastLocal.dvfs_phase() as u8, 1);
    assert_eq!(RouteTier::FastLocal.dvfs_phase(), DvfsPhase::Decode);
    assert_eq!(RouteTier::VerifiedLocal.dvfs_phase() as u8, 3);
    assert_eq!(RouteTier::VerifiedLocal.dvfs_phase(), DvfsPhase::Burst);
    assert_eq!(RouteTier::EscalateProvider.dvfs_phase() as u8, 0);
    assert_eq!(RouteTier::EscalateProvider.dvfs_phase(), DvfsPhase::Idle);

    assert_eq!(RouteTier::FastLocal.prefill_dvfs_phase() as u8, 2);
    assert_eq!(
        RouteTier::FastLocal.prefill_dvfs_phase(),
        DvfsPhase::Prefill
    );
    assert_eq!(
        RouteTier::VerifiedLocal.prefill_dvfs_phase(),
        DvfsPhase::Prefill
    );
    assert_eq!(
        RouteTier::EscalateProvider.prefill_dvfs_phase(),
        DvfsPhase::Idle
    );

    assert_eq!(DvfsPhase::from_u8(0), Some(DvfsPhase::Idle));
    assert_eq!(DvfsPhase::from_u8(1), Some(DvfsPhase::Decode));
    assert_eq!(DvfsPhase::from_u8(2), Some(DvfsPhase::Prefill));
    assert_eq!(DvfsPhase::from_u8(3), Some(DvfsPhase::Burst));
    assert_eq!(DvfsPhase::from_u8(4), None);

    assert_eq!(RouteTier::FastLocal.burst_class(), BurstClass::Interactive);
    assert_eq!(
        RouteTier::VerifiedLocal.burst_class(),
        BurstClass::BatchCompute
    );
    assert_eq!(
        RouteTier::EscalateProvider.burst_class(),
        BurstClass::Unknown
    );
    assert_eq!(BurstClass::from_u8(4), Some(BurstClass::RealTimeMedia));
    assert_eq!(BurstClass::from_u8(5), None);

    assert_eq!(JepaDomain::from_u16(0), Some(JepaDomain::Unknown));
    assert_eq!(JepaDomain::from_u16(2), Some(JepaDomain::CodeAst));
    assert_eq!(JepaDomain::from_u16(4), Some(JepaDomain::VoiceUrsula));
    assert_eq!(JepaDomain::from_u16(7), Some(JepaDomain::ThermalDvfs));
    assert_eq!(JepaDomain::from_u16(8), None);

    assert_eq!(VERIFY_NONE, 0);
    assert_eq!(VERIFY_COMPILER_OR_KANI, 1 << 0);
    assert_eq!(VERIFY_AUDIO_ECHOGRAM, 1 << 1);
    assert_eq!(VERIFY_AUDIO_PHASE_PLV, 1 << 2);
    assert_eq!(VERIFY_RAY_ENERGY_CONSERVED, 1 << 3);
    assert_eq!(VERIFY_SCHED_DEADLINE, 1 << 4);
    assert_eq!(VERIFY_PKU_BOUNDS, 1 << 5);
    assert_eq!(VERIFY_ALL_KNOWN, 0x3F);
}

#[test]
fn extra_verifier_flags_preserved_without_spurious_compiler_bit() {
    let router = default_8gb_router();

    let audio = AgentRunSpec::new(&["pms"], 128, false, false)
        .with_domain(JepaDomain::AudioPms)
        .with_surprise_q16(1_024)
        .with_verifier_flags(VERIFY_AUDIO_ECHOGRAM);
    let d_audio = router.route(&audio);
    assert_eq!(d_audio.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_audio.reason, RouteReason::DomainVerifierRequired);
    assert_eq!(d_audio.verifier_flags, VERIFY_AUDIO_ECHOGRAM);
    assert_eq!(d_audio.verifier_flags & VERIFY_COMPILER_OR_KANI, 0);

    let ray = AgentRunSpec::new(&["ray"], 128, false, false)
        .with_domain(JepaDomain::RayHouse)
        .with_surprise_q16(1_024)
        .with_verifier_flags(VERIFY_RAY_ENERGY_CONSERVED);
    let d_ray = router.route(&ray);
    assert_eq!(d_ray.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_ray.reason, RouteReason::DomainVerifierRequired);
    assert_eq!(d_ray.verifier_flags, VERIFY_RAY_ENERGY_CONSERVED);
    assert_eq!(d_ray.verifier_flags & VERIFY_COMPILER_OR_KANI, 0);

    let multi = VERIFY_AUDIO_ECHOGRAM | VERIFY_AUDIO_PHASE_PLV | VERIFY_SCHED_DEADLINE;
    let d_multi = router.route(
        &AgentRunSpec::new(&["pms"], 64, false, false)
            .with_domain(JepaDomain::AudioPms)
            .with_surprise_q16(0)
            .with_verifier_flags(multi),
    );
    assert_eq!(d_multi.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_multi.reason, RouteReason::DomainVerifierRequired);
    assert_eq!(d_multi.verifier_flags, multi);
    assert_eq!(d_multi.verifier_flags & VERIFY_COMPILER_OR_KANI, 0);

    // Explicitly passing VERIFY_COMPILER_OR_KANI preserves it unchanged.
    let d_explicit = router.route(
        &AgentRunSpec::new(&["ops"], 64, false, false)
            .with_domain(JepaDomain::OsKernel)
            .with_verifier_flags(VERIFY_COMPILER_OR_KANI),
    );
    assert_eq!(d_explicit.verifier_flags, VERIFY_COMPILER_OR_KANI);

    // Undefined verifier flag bits above VERIFY_ALL_KNOWN (0x3F) are masked and fail closed.
    let d_unknown_only = router.route(
        &AgentRunSpec::new(&["ops"], 64, false, false)
            .with_domain(JepaDomain::OsKernel)
            .with_surprise_q16(0)
            .with_verifier_flags(1 << 6),
    );
    assert_eq!(d_unknown_only.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_unknown_only.reason, RouteReason::DomainVerifierRequired);
    assert_eq!(d_unknown_only.verifier_flags, VERIFY_COMPILER_OR_KANI);
    assert_eq!(d_unknown_only.verifier_flags & !VERIFY_ALL_KNOWN, 0);

    let d_mixed = router.route(
        &AgentRunSpec::new(&["pms"], 64, false, false)
            .with_domain(JepaDomain::AudioPms)
            .with_surprise_q16(0)
            .with_verifier_flags(VERIFY_AUDIO_ECHOGRAM | 0xFF00),
    );
    assert_eq!(d_mixed.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_mixed.reason, RouteReason::DomainVerifierRequired);
    assert_eq!(
        d_mixed.verifier_flags,
        VERIFY_AUDIO_ECHOGRAM | VERIFY_COMPILER_OR_KANI
    );
    assert_eq!(d_mixed.verifier_flags & !VERIFY_ALL_KNOWN, 0);

    // Code repair with undefined high bits also strips bits above VERIFY_ALL_KNOWN.
    let d_repair_hi = router.route(
        &AgentRunSpec::new(&["rust"], 64, true, false).with_verifier_flags(0xFFC0),
    );
    assert_eq!(d_repair_hi.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_repair_hi.reason, RouteReason::CodeRepair);
    assert_eq!(d_repair_hi.verifier_flags, VERIFY_COMPILER_OR_KANI);
}

#[test]
fn route_with_device_enforces_health_thermal_and_live_vram_bounds() {
    assert_eq!(DEFAULT_MAX_DEVICE_TEMP_C, 85);
    let router = default_8gb_router();
    let spec = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(1_024);

    // Unhealthy device fails closed.
    let d_unhealthy = router.route_with_device(&spec, 7_680 * MIB, false, 52);
    assert_eq!(d_unhealthy.tier, RouteTier::EscalateProvider);
    assert_eq!(d_unhealthy.reason, RouteReason::DeviceUnhealthy);
    assert_eq!(d_unhealthy.dvfs_phase, DvfsPhase::Idle);

    // Thermal boundary: 84°C allowed, 85°C escalates.
    let d_84 = router.route_with_device(&spec, 7_680 * MIB, true, 84);
    assert_eq!(d_84.tier, RouteTier::FastLocal);
    assert_eq!(d_84.kv_budget_bytes, 3_072 * MIB);

    let d_85 = router.route_with_device(&spec, 7_680 * MIB, true, 85);
    assert_eq!(d_85.tier, RouteTier::EscalateProvider);
    assert_eq!(d_85.reason, RouteReason::DeviceOverheated);
    assert_eq!(d_85.dvfs_phase, DvfsPhase::Idle);

    // Insufficient live VRAM for weights escalates cleanly without wrapping.
    let d_low = router.route_with_device(&spec, 1_024 * MIB, true, 55);
    assert_eq!(d_low.tier, RouteTier::EscalateProvider);
    assert_eq!(d_low.reason, RouteReason::KvBudgetExceeded);
    assert_eq!(d_low.kv_budget_bytes, 0);

    // 3 GiB live KV budget selects Fp16 (16k), Bits3Qjl1 (80k), Bits2Qjl1 (100k), escalates (120k).
    assert_eq!(
        router
            .route_with_device(
                &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(16_384),
                7_680 * MIB,
                true,
                58,
            )
            .selected_kv_format,
        Some(KvFormat::Fp16)
    );
    assert_eq!(
        router
            .route_with_device(
                &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(80_000),
                7_680 * MIB,
                true,
                58,
            )
            .selected_kv_format,
        Some(KvFormat::Bits3Qjl1)
    );
    assert_eq!(
        router
            .route_with_device(
                &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(100_000),
                7_680 * MIB,
                true,
                58,
            )
            .selected_kv_format,
        Some(KvFormat::Bits2Qjl1)
    );
    assert_eq!(
        router
            .route_with_device(
                &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(120_000),
                7_680 * MIB,
                true,
                58,
            )
            .tier,
        RouteTier::EscalateProvider
    );
}
