// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for `sex_agent::soma_router`.

use sex_agent::local_ai::{
    AiError, AiJobStatus, AiTaskKind, ComputeBackend, ComputeDevice, LocalAiDispatcher,
};
use sex_agent::soma_router::{
    AgentRunSpec, BurstClass, DvfsPhase, HardwareBudget, JepaDomain, KvBudgetError, KvFormat,
    KvGeometry, KvMemoryStrategy, Outcome, RouteReason, RouteTier, SomaAgentRouter,
    SomaRouterConfig, DEFAULT_MAX_DEVICE_TEMP_C, GIB, MIB, VERIFY_ALL_KNOWN, VERIFY_AUDIO_ECHOGRAM,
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

fn rtx_3070_device(
    total_vram_mb: u32,
    reserved_vram_mb: u32,
    healthy: bool,
    temperature_c: u8,
) -> ComputeDevice {
    ComputeDevice {
        backend: ComputeBackend::SexGpuNv,
        name: String::from("RTX 3070"),
        total_vram_mb,
        reserved_vram_mb,
        used_vram_mb: 0,
        healthy,
        temperature_c,
    }
}

fn submit_llm(ai: &mut LocalAiDispatcher, max_tokens: u32, now_ms: u64) -> String {
    ai.submit_job(
        AiTaskKind::LlmCompletion {
            model: String::from("soma-local"),
            prompt_tokens: 0,
            max_tokens,
        },
        None,
        10,
        false,
        now_ms,
    )
}

#[test]
fn live_rtx3070_8gib_routes_turbo_kv_dvfs_and_reserves_exact_vram() {
    let mut ai = LocalAiDispatcher::new();
    let gpu = rtx_3070_device(8_192, 512, true, 58);
    assert_eq!(gpu.available_vram_mb(), 7_680);
    assert_eq!(gpu.available_vram_bytes(), 7_680 * MIB);
    assert!(!gpu.is_overheated());
    ai.register_device(gpu);

    let router = default_8gb_router();

    // 1. Short context fits FP16 -> FastLocal, Prefill + Decode hints, exact reservation & release.
    let j_fp16 = submit_llm(&mut ai, 16_384, 100);
    let spec_fp16 = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(16_384);
    let d_fp16 = ai
        .dispatch_with_soma_router(&j_fp16, &router, &spec_fp16, 110)
        .unwrap();
    assert_eq!(d_fp16.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(d_fp16.route.tier, RouteTier::FastLocal);
    assert_eq!(d_fp16.route.selected_kv_format, Some(KvFormat::Fp16));
    assert_eq!(d_fp16.route.kv_budget_bytes, 3_072 * MIB);
    assert_eq!(d_fp16.device_available_vram_bytes, 7_680 * MIB);
    assert_eq!(d_fp16.device_temperature_c, Some(58));
    assert_eq!(d_fp16.prefill_dvfs_phase, DvfsPhase::Prefill);
    assert_eq!(d_fp16.dvfs_phase, DvfsPhase::Decode);
    assert_eq!(ai.job(&j_fp16).unwrap().status, AiJobStatus::Dispatched);
    assert_eq!(ai.job(&j_fp16).unwrap().vram_required_mb, 6_656);
    assert_eq!(
        ai.device(ComputeBackend::SexGpuNv).unwrap().used_vram_mb,
        6_656
    );
    assert_eq!(
        ai.device(ComputeBackend::SexGpuNv)
            .unwrap()
            .available_vram_mb(),
        1_024
    );

    // Calling dispatch again on an already-dispatched job fails cleanly.
    assert_eq!(
        ai.dispatch_with_soma_router(&j_fp16, &router, &spec_fp16, 111),
        Err(AiError::InvalidState)
    );
    assert_eq!(
        ai.dispatch_with_soma_router("missing-job", &router, &spec_fp16, 111),
        Err(AiError::JobNotFound)
    );

    // While j_fp16 holds 6_656 MiB, only 1_024 MiB remain live -> second job escalates.
    let j_contended = submit_llm(&mut ai, 1_024, 115);
    let d_contended = ai
        .dispatch_with_soma_router(
            &j_contended,
            &router,
            &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(1_024),
            116,
        )
        .unwrap();
    assert_eq!(d_contended.backend, None);
    assert_eq!(d_contended.route.tier, RouteTier::EscalateProvider);
    assert_eq!(d_contended.route.reason, RouteReason::KvBudgetExceeded);
    assert_eq!(d_contended.device_available_vram_bytes, 1_024 * MIB);
    assert_eq!(d_contended.dvfs_phase, DvfsPhase::Idle);
    assert_eq!(d_contended.prefill_dvfs_phase, DvfsPhase::Idle);

    // Finishing j_fp16 releases the exact 6_656 MiB reservation.
    ai.finish_job(&j_fp16, true, "done", 120).unwrap();
    assert_eq!(ai.device(ComputeBackend::SexGpuNv).unwrap().used_vram_mb, 0);

    // 2. Medium-long context (80k) picks Bits3Qjl1 (3.56x) and reserves 4_608 + 2_813 = 7_421 MiB.
    let j_b3 = submit_llm(&mut ai, 80_000, 130);
    let d_b3 = ai
        .dispatch_with_soma_router(
            &j_b3,
            &router,
            &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(80_000),
            131,
        )
        .unwrap();
    assert_eq!(d_b3.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(d_b3.route.selected_kv_format, Some(KvFormat::Bits3Qjl1));
    assert_eq!(d_b3.prefill_dvfs_phase, DvfsPhase::Prefill);
    assert_eq!(d_b3.dvfs_phase, DvfsPhase::Decode);
    assert_eq!(ai.job(&j_b3).unwrap().vram_required_mb, 7_421);
    ai.finish_job(&j_b3, true, "done", 140).unwrap();

    // 3. Long code-repair context (100k) picks Bits2Qjl1 + VerifiedLocal + Burst + compiler gate.
    let j_b2 = submit_llm(&mut ai, 100_000, 150);
    let d_b2 = ai
        .dispatch_with_soma_router(
            &j_b2,
            &router,
            &AgentRunSpec::new(&["rust"], 0, true, false).with_expected_output_tokens(100_000),
            151,
        )
        .unwrap();
    assert_eq!(d_b2.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(d_b2.route.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_b2.route.selected_kv_format, Some(KvFormat::Bits2Qjl1));
    assert_ne!(d_b2.route.verifier_flags & VERIFY_COMPILER_OR_KANI, 0);
    assert_eq!(d_b2.prefill_dvfs_phase, DvfsPhase::Prefill);
    assert_eq!(d_b2.dvfs_phase, DvfsPhase::Burst);
    // 100_000 output + 64 craft tokens ("rust") * 28_672 B = 2_869_035_008 B -> ceil 2_737 MiB;
    // 4_608 MiB weights + 2_737 MiB KV = 7_345 MiB.
    assert_eq!(ai.job(&j_b2).unwrap().vram_required_mb, 7_345);
    ai.finish_job(&j_b2, true, "verified", 160).unwrap();

    // 4. Context beyond Bits2Qjl1 in 3 GiB KV budget (120k) escalates cleanly.
    let j_esc = submit_llm(&mut ai, 120_000, 170);
    let d_esc = ai
        .dispatch_with_soma_router(
            &j_esc,
            &router,
            &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(120_000),
            171,
        )
        .unwrap();
    assert_eq!(d_esc.backend, None);
    assert_eq!(d_esc.route.tier, RouteTier::EscalateProvider);
    assert_eq!(d_esc.route.reason, RouteReason::KvBudgetExceeded);
    assert_eq!(d_esc.route.selected_kv_format, None);
    assert_eq!(d_esc.prefill_dvfs_phase, DvfsPhase::Idle);
    assert_eq!(d_esc.dvfs_phase, DvfsPhase::Idle);
    assert_eq!(ai.job(&j_esc).unwrap().status, AiJobStatus::Queued);
    assert_eq!(ai.device(ComputeBackend::SexGpuNv).unwrap().used_vram_mb, 0);
}

#[test]
fn live_overheated_unhealthy_and_low_vram_devices_escalate_or_failover() {
    assert_eq!(DEFAULT_MAX_DEVICE_TEMP_C, 85);
    let router = default_8gb_router();
    let spec = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(1_024);

    // Zero GPU registered -> escalates cleanly as DeviceUnhealthy + Idle.
    let empty_ai = LocalAiDispatcher::new();
    let d_empty = empty_ai.route_with_soma_router(&router, &spec);
    assert_eq!(d_empty.backend, None);
    assert_eq!(d_empty.route.tier, RouteTier::EscalateProvider);
    assert_eq!(d_empty.route.reason, RouteReason::DeviceUnhealthy);
    assert_eq!(d_empty.device_temperature_c, None);
    assert_eq!(d_empty.prefill_dvfs_phase, DvfsPhase::Idle);
    assert_eq!(d_empty.dvfs_phase, DvfsPhase::Idle);

    // Boundary: 84°C runs local; 85°C and 88°C escalate as DeviceOverheated.
    let mut ai = LocalAiDispatcher::new();
    ai.register_device(rtx_3070_device(8_192, 512, true, 84));
    assert!(!ai.device(ComputeBackend::SexGpuNv).unwrap().is_overheated());
    assert_eq!(
        ai.route_with_soma_router(&router, &spec).backend,
        Some(ComputeBackend::SexGpuNv)
    );

    ai.set_device_temperature(ComputeBackend::SexGpuNv, 85);
    assert!(ai.device(ComputeBackend::SexGpuNv).unwrap().is_overheated());
    let d_85 = ai.route_with_soma_router(&router, &spec);
    assert_eq!(d_85.backend, None);
    assert_eq!(d_85.route.tier, RouteTier::EscalateProvider);
    assert_eq!(d_85.route.reason, RouteReason::DeviceOverheated);
    assert_eq!(d_85.device_temperature_c, Some(85));
    assert_eq!(d_85.prefill_dvfs_phase, DvfsPhase::Idle);
    assert_eq!(d_85.dvfs_phase, DvfsPhase::Idle);

    ai.set_device_temperature(ComputeBackend::SexGpuNv, 88);
    let j_hot = submit_llm(&mut ai, 1_024, 200);
    let d_88 = ai
        .dispatch_with_soma_router(&j_hot, &router, &spec, 201)
        .unwrap();
    assert_eq!(d_88.backend, None);
    assert_eq!(d_88.route.tier, RouteTier::EscalateProvider);
    assert_eq!(d_88.route.reason, RouteReason::DeviceOverheated);
    assert_eq!(d_88.device_temperature_c, Some(88));
    assert_eq!(ai.job(&j_hot).unwrap().status, AiJobStatus::Queued);
    assert_eq!(ai.device(ComputeBackend::SexGpuNv).unwrap().used_vram_mb, 0);

    // Adding a cool healthy SexCuda device fails over automatically.
    ai.register_device(ComputeDevice {
        backend: ComputeBackend::SexCuda,
        name: String::from("Cool CUDA GPU"),
        total_vram_mb: 8_192,
        reserved_vram_mb: 512,
        used_vram_mb: 0,
        healthy: true,
        temperature_c: 51,
    });
    let d_failover = ai
        .dispatch_with_soma_router(&j_hot, &router, &spec, 202)
        .unwrap();
    assert_eq!(d_failover.backend, Some(ComputeBackend::SexCuda));
    assert_eq!(d_failover.route.tier, RouteTier::FastLocal);
    assert_eq!(d_failover.device_temperature_c, Some(51));
    ai.finish_job(&j_hot, true, "failover ok", 210).unwrap();

    // Unhealthy primary with no healthy fallback escalates as DeviceUnhealthy.
    let mut unhealthy_ai = LocalAiDispatcher::new();
    unhealthy_ai.register_device(rtx_3070_device(8_192, 512, false, 52));
    let d_unhealthy = unhealthy_ai.route_with_soma_router(&router, &spec);
    assert_eq!(d_unhealthy.backend, None);
    assert_eq!(d_unhealthy.route.tier, RouteTier::EscalateProvider);
    assert_eq!(d_unhealthy.route.reason, RouteReason::DeviceUnhealthy);
    assert_eq!(d_unhealthy.dvfs_phase, DvfsPhase::Idle);

    // Low-VRAM 1 GiB GPU:
    // (a) With 4.5 GiB model weights -> escalates even for 0 tokens (weights don't fit).
    let mut low_ai = LocalAiDispatcher::new();
    low_ai.register_device(rtx_3070_device(1_024, 0, true, 55));
    let zero_tok = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(0);
    let d_weights = low_ai.route_with_soma_router(&router, &zero_tok);
    assert_eq!(d_weights.backend, None);
    assert_eq!(d_weights.route.tier, RouteTier::EscalateProvider);
    assert_eq!(d_weights.route.reason, RouteReason::KvBudgetExceeded);
    assert_eq!(d_weights.route.kv_budget_bytes, 0);
    assert_eq!(d_weights.device_available_vram_bytes, 1_024 * MIB);

    // (b) With weights already accounted for (`model_weights_bytes = 0`), 1 GiB KV fits
    //     Bits3Qjl1 (25k) and Bits2Qjl1 (35k), and escalates at 40k.
    let kv_only_router = SomaAgentRouter::new(SomaRouterConfig::new(
        HardwareBudget::rtx_3070_8gb(0),
        KvGeometry::new(32, 8, 128),
    ));
    let d_1g_b3 = low_ai.route_with_soma_router(
        &kv_only_router,
        &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(25_000),
    );
    assert_eq!(d_1g_b3.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(d_1g_b3.route.selected_kv_format, Some(KvFormat::Bits3Qjl1));
    assert_eq!(d_1g_b3.route.kv_budget_bytes, 1_024 * MIB);

    let d_1g_b2 = low_ai.route_with_soma_router(
        &kv_only_router,
        &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(35_000),
    );
    assert_eq!(d_1g_b2.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(d_1g_b2.route.selected_kv_format, Some(KvFormat::Bits2Qjl1));

    let d_1g_esc = low_ai.route_with_soma_router(
        &kv_only_router,
        &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(40_000),
    );
    assert_eq!(d_1g_esc.backend, None);
    assert_eq!(d_1g_esc.route.tier, RouteTier::EscalateProvider);
    assert_eq!(d_1g_esc.route.reason, RouteReason::KvBudgetExceeded);
    assert_eq!(d_1g_esc.dvfs_phase, DvfsPhase::Idle);
}

#[test]
fn live_dispatcher_escalates_after_consecutive_local_failures() {
    let mut ai = LocalAiDispatcher::new();
    ai.register_device(rtx_3070_device(8_192, 512, true, 54));
    let mut router = default_8gb_router();
    let spec = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(1_024);

    for i in 0..3u64 {
        let j = submit_llm(&mut ai, 1_024, 300 + i * 10);
        let d = ai
            .dispatch_with_soma_router(&j, &router, &spec, 301 + i * 10)
            .unwrap();
        assert_eq!(d.backend, Some(ComputeBackend::SexGpuNv));
        assert_eq!(d.route.tier, RouteTier::FastLocal);
        ai.finish_job_with_soma_router(
            &j,
            &mut router,
            d.route.tier,
            false,
            false,
            "local failure",
            305 + i * 10,
        )
        .unwrap();
    }

    assert_eq!(router.consecutive_local_failures(), 3);
    assert_eq!(ai.device(ComputeBackend::SexGpuNv).unwrap().used_vram_mb, 0);

    // 4th job on healthy cool 8 GiB RTX 3070 escalates automatically.
    let j4 = submit_llm(&mut ai, 1_024, 400);
    let d4 = ai
        .dispatch_with_soma_router(&j4, &router, &spec, 401)
        .unwrap();
    assert_eq!(d4.backend, None);
    assert_eq!(d4.route.tier, RouteTier::EscalateProvider);
    assert_eq!(d4.route.reason, RouteReason::ConsecutiveLocalFailures);
    assert_eq!(d4.prefill_dvfs_phase, DvfsPhase::Idle);
    assert_eq!(d4.dvfs_phase, DvfsPhase::Idle);

    // Unverified completion does not reset; verified completion restores local GPU dispatch.
    router.record_outcome(RouteTier::EscalateProvider, Outcome::Complete, false);
    assert_eq!(
        ai.route_with_soma_router(&router, &spec).route.tier,
        RouteTier::EscalateProvider
    );
    router.record_outcome(RouteTier::EscalateProvider, Outcome::Complete, true);
    let d_recovered = ai
        .dispatch_with_soma_router(&j4, &router, &spec, 410)
        .unwrap();
    assert_eq!(d_recovered.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(d_recovered.route.tier, RouteTier::FastLocal);
    assert_eq!(d_recovered.dvfs_phase, DvfsPhase::Decode);
}

#[test]
fn live_dispatcher_preserves_verify_all_known_fail_closed_semantics() {
    let mut ai = LocalAiDispatcher::new();
    ai.register_device(rtx_3070_device(8_192, 512, true, 56));
    let router = default_8gb_router();

    // 1. Known domain-only flag preserved without forcing VERIFY_COMPILER_OR_KANI.
    let j_dom = submit_llm(&mut ai, 1_024, 500);
    let d_dom = ai
        .dispatch_with_soma_router(
            &j_dom,
            &router,
            &AgentRunSpec::new(&["pms"], 64, false, false)
                .with_domain(JepaDomain::AudioPms)
                .with_verifier_flags(VERIFY_AUDIO_ECHOGRAM),
            501,
        )
        .unwrap();
    assert_eq!(d_dom.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(d_dom.route.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_dom.route.reason, RouteReason::DomainVerifierRequired);
    assert_eq!(d_dom.route.verifier_flags, VERIFY_AUDIO_ECHOGRAM);
    assert_eq!(d_dom.route.verifier_flags & !VERIFY_ALL_KNOWN, 0);
    assert_eq!(d_dom.dvfs_phase, DvfsPhase::Burst);
    ai.finish_job(&j_dom, true, "audio verified", 505).unwrap();

    // 2. Undefined high verifier bit (1 << 6) fails closed through LocalAiDispatcher:
    //    strips bits above VERIFY_ALL_KNOWN (0x3F) and enforces VERIFY_COMPILER_OR_KANI.
    let j_unk = submit_llm(&mut ai, 1_024, 510);
    let d_unk = ai
        .dispatch_with_soma_router(
            &j_unk,
            &router,
            &AgentRunSpec::new(&["ops"], 64, false, false)
                .with_domain(JepaDomain::OsKernel)
                .with_verifier_flags(1 << 6),
            511,
        )
        .unwrap();
    assert_eq!(d_unk.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(d_unk.route.tier, RouteTier::VerifiedLocal);
    assert_eq!(d_unk.route.reason, RouteReason::DomainVerifierRequired);
    assert_eq!(d_unk.route.verifier_flags, VERIFY_COMPILER_OR_KANI);
    assert_eq!(d_unk.route.verifier_flags & !VERIFY_ALL_KNOWN, 0);
    assert_eq!(d_unk.prefill_dvfs_phase, DvfsPhase::Prefill);
    assert_eq!(d_unk.dvfs_phase, DvfsPhase::Burst);
    ai.finish_job(&j_unk, true, "fail-closed verified", 515)
        .unwrap();

    // 3. Mixed known + undefined high bits preserve known bit, mask unknown bits, add compiler gate.
    let j_mix = submit_llm(&mut ai, 1_024, 520);
    let d_mix = ai
        .dispatch_with_soma_router(
            &j_mix,
            &router,
            &AgentRunSpec::new(&["pms"], 64, false, false)
                .with_domain(JepaDomain::AudioPms)
                .with_verifier_flags(VERIFY_AUDIO_ECHOGRAM | 0xFF00),
            521,
        )
        .unwrap();
    assert_eq!(
        d_mix.route.verifier_flags,
        VERIFY_AUDIO_ECHOGRAM | VERIFY_COMPILER_OR_KANI
    );
    assert_eq!(d_mix.route.verifier_flags & !VERIFY_ALL_KNOWN, 0);
    ai.finish_job(&j_mix, true, "mixed verified", 525).unwrap();

    // 4. Even when escalated due to thermal ceiling (85°C), undefined verifier bits are masked.
    ai.set_device_temperature(ComputeBackend::SexGpuNv, DEFAULT_MAX_DEVICE_TEMP_C);
    let j_hot_unk = submit_llm(&mut ai, 1_024, 530);
    let d_hot_unk = ai
        .dispatch_with_soma_router(
            &j_hot_unk,
            &router,
            &AgentRunSpec::new(&["ops"], 64, false, false)
                .with_domain(JepaDomain::OsKernel)
                .with_verifier_flags(0xFFC0),
            531,
        )
        .unwrap();
    assert_eq!(d_hot_unk.backend, None);
    assert_eq!(d_hot_unk.route.tier, RouteTier::EscalateProvider);
    assert_eq!(d_hot_unk.route.reason, RouteReason::DeviceOverheated);
    assert_eq!(d_hot_unk.route.verifier_flags, VERIFY_COMPILER_OR_KANI);
    assert_eq!(d_hot_unk.route.verifier_flags & !VERIFY_ALL_KNOWN, 0);
    assert_eq!(ai.job(&j_hot_unk).unwrap().status, AiJobStatus::Queued);
}

#[test]
fn live_dispatcher_selects_kv_strategy_across_16k_gate2_crossover() {
    let mut ai = LocalAiDispatcher::new();
    ai.register_device(rtx_3070_device(8_192, 512, true, 55));

    // 32B-GQA8 (64L, 8 KV heads, head_dim=128) with 4.5 GiB weights leaves 3 GiB live KV budget.
    let router = SomaAgentRouter::new(SomaRouterConfig::new(
        HardwareBudget::rtx_3070_8gb(4_608 * MIB),
        KvGeometry::new(64, 8, 128),
    ));

    // Below 16K (4K & 16,383 tokens): always selects PerLayerTurboKv.
    let j_short = submit_llm(&mut ai, 2_048, 600);
    let d_short = ai
        .dispatch_with_soma_router(
            &j_short,
            &router,
            &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(4_096),
            601,
        )
        .unwrap();
    assert_eq!(d_short.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(d_short.kv_memory_strategy, KvMemoryStrategy::PerLayerTurboKv);
    assert_eq!(
        ai.job_kv_strategy(&j_short),
        Some(KvMemoryStrategy::PerLayerTurboKv)
    );
    ai.finish_job(&j_short, true, "ok", 605).unwrap();

    let d_edge = ai.route_with_soma_router(
        &router,
        &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(16_383),
    );
    assert_eq!(d_edge.kv_memory_strategy, KvMemoryStrategy::PerLayerTurboKv);

    // >= 16K (32K) fitting inside 3 GiB live KV budget (2.25 GiB TQ3 <= 3 GiB): stays PerLayerTurboKv.
    let d_32k_fit = ai.route_with_soma_router(
        &router,
        &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(32_768),
    );
    assert_eq!(d_32k_fit.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(
        d_32k_fit.kv_memory_strategy,
        KvMemoryStrategy::PerLayerTurboKv
    );

    // >= 16K (64K -> 4.50 GiB TQ3 > 3 GiB live KV budget) overflows per-layer TQ3
    // and selects RollingMemorMoba live from LocalAiDispatcher.
    let j_long = submit_llm(&mut ai, 32_768, 700);
    let d_long = ai
        .dispatch_with_soma_router(
            &j_long,
            &router,
            &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(65_536),
            701,
        )
        .unwrap();
    assert_eq!(d_long.route.kv_budget_bytes, 3 * GIB);
    assert_eq!(
        d_long.kv_memory_strategy,
        KvMemoryStrategy::RollingMemorMoba
    );
    assert_eq!(
        ai.job_kv_strategy(&j_long),
        Some(KvMemoryStrategy::RollingMemorMoba)
    );

    // Tight 1 GiB KV-only GPU crossover at exact 16,383 -> 16,384 token boundary.
    let mut tight_ai = LocalAiDispatcher::new();
    tight_ai.register_device(rtx_3070_device(1_024, 0, true, 52));
    let kv_only_router = SomaAgentRouter::new(SomaRouterConfig::new(
        HardwareBudget::rtx_3070_8gb(0),
        KvGeometry::new(64, 8, 128),
    ));
    assert_eq!(
        tight_ai
            .route_with_soma_router(
                &kv_only_router,
                &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(16_383),
            )
            .kv_memory_strategy,
        KvMemoryStrategy::PerLayerTurboKv
    );
    assert_eq!(
        tight_ai
            .route_with_soma_router(
                &kv_only_router,
                &AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(16_384),
            )
            .kv_memory_strategy,
        KvMemoryStrategy::RollingMemorMoba
    );
}

#[test]
fn job_kv_strategy_not_stale_on_error_and_pruned_on_finish() {
    let mut ai = LocalAiDispatcher::new();
    ai.register_device(rtx_3070_device(8_192, 512, true, 55));
    let mut router = SomaAgentRouter::new(SomaRouterConfig::new(
        HardwareBudget::rtx_3070_8gb(4_608 * MIB),
        KvGeometry::new(64, 8, 128),
    ));
    let short_spec = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(4_096);
    let long_spec = AgentRunSpec::new(&[], 0, false, false).with_expected_output_tokens(65_536);

    // Failed dispatch on missing job leaves no entry.
    assert_eq!(
        ai.dispatch_with_soma_router("missing-job", &router, &short_spec, 10),
        Err(AiError::JobNotFound)
    );
    assert_eq!(ai.job_kv_strategy("missing-job"), None);

    // Escalated queued job records strategy, and failed finish_job on Queued does not prune it.
    let j_esc = submit_llm(&mut ai, 32_768, 20);
    let d_esc = ai
        .dispatch_with_soma_router(&j_esc, &router, &long_spec, 21)
        .unwrap();
    assert_eq!(d_esc.backend, None);
    assert_eq!(
        ai.job_kv_strategy(&j_esc),
        Some(KvMemoryStrategy::RollingMemorMoba)
    );
    assert_eq!(
        ai.finish_job(&j_esc, true, "not dispatched", 22),
        Err(AiError::InvalidState)
    );
    assert_eq!(
        ai.job_kv_strategy(&j_esc),
        Some(KvMemoryStrategy::RollingMemorMoba)
    );

    // Dispatched job records strategy; re-dispatch error leaves state intact; finish_job prunes it
    // without touching unrelated jobs.
    let j_ok = submit_llm(&mut ai, 2_048, 30);
    let d_ok = ai
        .dispatch_with_soma_router(&j_ok, &router, &short_spec, 31)
        .unwrap();
    assert_eq!(d_ok.backend, Some(ComputeBackend::SexGpuNv));
    assert_eq!(
        ai.job_kv_strategy(&j_ok),
        Some(KvMemoryStrategy::PerLayerTurboKv)
    );
    assert_eq!(
        ai.dispatch_with_soma_router(&j_ok, &router, &long_spec, 32),
        Err(AiError::InvalidState)
    );
    assert_eq!(
        ai.job_kv_strategy(&j_ok),
        Some(KvMemoryStrategy::PerLayerTurboKv)
    );

    ai.finish_job(&j_ok, true, "done", 35).unwrap();
    assert_eq!(ai.job_kv_strategy(&j_ok), None);
    assert_eq!(
        ai.job_kv_strategy(&j_esc),
        Some(KvMemoryStrategy::RollingMemorMoba)
    );

    // Re-finish fails without erroring on pruned map.
    assert_eq!(
        ai.finish_job(&j_ok, true, "duplicate", 36),
        Err(AiError::InvalidState)
    );
    assert_eq!(ai.job_kv_strategy(&j_ok), None);

    // Failure path via finish_job_with_soma_router also prunes the strategy entry.
    let j_fail = submit_llm(&mut ai, 2_048, 40);
    let d_fail = ai
        .dispatch_with_soma_router(&j_fail, &router, &short_spec, 41)
        .unwrap();
    assert_eq!(
        ai.job_kv_strategy(&j_fail),
        Some(KvMemoryStrategy::PerLayerTurboKv)
    );
    ai.finish_job_with_soma_router(
        &j_fail,
        &mut router,
        d_fail.route.tier,
        false,
        false,
        "boom",
        45,
    )
    .unwrap();
    assert_eq!(ai.job_kv_strategy(&j_fail), None);
    assert_eq!(router.consecutive_local_failures(), 1);
    assert_eq!(
        ai.job_kv_strategy(&j_esc),
        Some(KvMemoryStrategy::RollingMemorMoba)
    );
}
