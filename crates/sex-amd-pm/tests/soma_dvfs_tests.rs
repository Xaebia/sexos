// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
use sex_amd_pm::soma_dvfs::{
    AttentionKind, DvfsPhase, GreenLlmGovernor, HardwarePowerSpec, ModelArchParams,
    SimpleEnergyModel,
};

const LLAMA3_8B_Q4: ModelArchParams = ModelArchParams {
    layers: 32,
    d_model: 4096,
    d_ff: 14336,
    kv_heads: 8,
    q_heads: 32,
    head_dim: 128,
    bits_per_weight: 4,
    bits_per_kv: 16,
    context_len: 4096,
};

#[test]
fn dvfs_phase_matches_soma_abi_discriminants() {
    assert_eq!(DvfsPhase::Idle.as_u8(), 0);
    assert_eq!(DvfsPhase::Decode.as_u8(), 1);
    assert_eq!(DvfsPhase::Prefill.as_u8(), 2);
    assert_eq!(DvfsPhase::Burst.as_u8(), 3);
    assert_eq!(DvfsPhase::from_u8(0), Some(DvfsPhase::Idle));
    assert_eq!(DvfsPhase::from_u8(1), Some(DvfsPhase::Decode));
    assert_eq!(DvfsPhase::from_u8(2), Some(DvfsPhase::Prefill));
    assert_eq!(DvfsPhase::from_u8(3), Some(DvfsPhase::Burst));
    assert_eq!(DvfsPhase::from_u8(4), None);
}

#[test]
fn simple_law_separates_memory_bound_decode_from_compute_bound_prefill() {
    let model = SimpleEnergyModel::new(LLAMA3_8B_Q4, HardwarePowerSpec::RTX_3070_LAPTOP);
    let decode = model.estimate_decode().expect("valid decode estimate");
    let prefill = model.estimate_prefill().expect("valid prefill estimate");

    assert!(decode.memory_bound, "decode must be memory-bound");
    assert!(!prefill.memory_bound, "prefill must be compute-bound");
    assert!(
        prefill.arithmetic_intensity_x100 > decode.arithmetic_intensity_x100 * 50,
        "prefill AI ({}) should vastly exceed decode AI ({})",
        prefill.arithmetic_intensity_x100,
        decode.arithmetic_intensity_x100
    );
    assert!(
        decode.bytes_per_token > prefill.bytes_per_token * 50,
        "decode streams full weights + KV while prefill amortizes weights"
    );
    assert!(decode.total_energy_mj > prefill.total_energy_mj);
    assert!(decode.memory_share_pct >= 70);
}

#[test]
fn simple_law_mha_gqa_mla_ordering() {
    let mha_arch = ModelArchParams {
        kv_heads: 32,
        ..LLAMA3_8B_Q4
    };
    let mha = SimpleEnergyModel::new(mha_arch, HardwarePowerSpec::RTX_3070_LAPTOP)
        .estimate(AttentionKind::Mha, DvfsPhase::Decode)
        .expect("MHA decode");
    let gqa = SimpleEnergyModel::new(LLAMA3_8B_Q4, HardwarePowerSpec::RTX_3070_LAPTOP)
        .estimate(AttentionKind::Gqa, DvfsPhase::Decode)
        .expect("GQA decode");
    let mla = SimpleEnergyModel::new(LLAMA3_8B_Q4, HardwarePowerSpec::RTX_3070_LAPTOP)
        .estimate(AttentionKind::Mla { latent_dim: 576 }, DvfsPhase::Decode)
        .expect("MLA decode");

    assert!(mha.bytes_per_token > gqa.bytes_per_token);
    assert!(gqa.bytes_per_token > mla.bytes_per_token);
    assert!(mha.memory_energy_pj > gqa.memory_energy_pj);
    assert!(gqa.memory_energy_pj > mla.memory_energy_pj);
}

#[test]
fn zero_div_and_overflow_safety() {
    let hw = HardwarePowerSpec::RTX_3070_LAPTOP;
    let bad_cases = [
        ModelArchParams { context_len: 0, ..LLAMA3_8B_Q4 },
        ModelArchParams { q_heads: 0, ..LLAMA3_8B_Q4 },
        ModelArchParams { kv_heads: 0, ..LLAMA3_8B_Q4 },
        ModelArchParams { layers: 0, ..LLAMA3_8B_Q4 },
        ModelArchParams { d_model: 0, ..LLAMA3_8B_Q4 },
        ModelArchParams { head_dim: 0, ..LLAMA3_8B_Q4 },
        ModelArchParams { bits_per_weight: 0, ..LLAMA3_8B_Q4 },
        ModelArchParams { bits_per_kv: 0, ..LLAMA3_8B_Q4 },
    ];
    for arch in bad_cases {
        assert_eq!(SimpleEnergyModel::new(arch, hw).estimate_decode(), None);
        assert_eq!(SimpleEnergyModel::new(arch, hw).estimate_prefill(), None);
    }
    assert_eq!(
        SimpleEnergyModel::new(LLAMA3_8B_Q4, hw)
            .estimate(AttentionKind::Mla { latent_dim: 0 }, DvfsPhase::Decode),
        None
    );

    // kv_heads > q_heads must be rejected instead of silently clamped.
    let invalid_gqa = ModelArchParams {
        kv_heads: LLAMA3_8B_Q4.q_heads + 1,
        ..LLAMA3_8B_Q4
    };
    let invalid_model = SimpleEnergyModel::new(invalid_gqa, hw);
    assert_eq!(invalid_model.estimate_decode(), None);
    assert_eq!(invalid_model.estimate_prefill(), None);
    assert_eq!(invalid_model.estimate(AttentionKind::Gqa, DvfsPhase::Decode), None);
    assert_eq!(invalid_model.estimate(AttentionKind::Mha, DvfsPhase::Decode), None);
    assert_eq!(
        invalid_model.estimate(AttentionKind::Mla { latent_dim: 576 }, DvfsPhase::Decode),
        None
    );

    // When max_tgp_mw <= idle_mw, inferred idle energy must be 0 (no 1 mW divisor inflation).
    for max_tgp_mw in [hw.idle_mw, hw.idle_mw - 1, 0] {
        let degenerate_hw = HardwarePowerSpec { max_tgp_mw, ..hw };
        let e = SimpleEnergyModel::new(LLAMA3_8B_Q4, degenerate_hw)
            .estimate_decode()
            .expect("valid arch with degenerate power cap");
        assert_eq!(e.idle_energy_pj, 0, "unexpected idle inflation for max_tgp_mw={max_tgp_mw}");
        let explicit = SimpleEnergyModel::new(LLAMA3_8B_Q4, degenerate_hw)
            .estimate_with_step_ms(AttentionKind::Gqa, DvfsPhase::Decode, Some(10))
            .expect("explicit step_ms estimate");
        assert_eq!(explicit.idle_energy_pj, (hw.idle_mw as u128) * 10 * 1_000_000);
    }

    // Idle returns valid zero-traffic energy without dividing by zero.
    let idle = SimpleEnergyModel::new(LLAMA3_8B_Q4, HardwarePowerSpec { idle_mw: 0, max_tgp_mw: 0, ..hw })
        .estimate(AttentionKind::Gqa, DvfsPhase::Idle)
        .expect("idle estimate");
    assert_eq!(idle.flops_per_token, 0);
    assert_eq!(idle.bytes_per_token, 0);

    // Huge architecture saturates cleanly without panicking.
    let huge = ModelArchParams {
        layers: u32::MAX,
        d_model: u32::MAX,
        d_ff: u32::MAX,
        kv_heads: u32::MAX,
        q_heads: u32::MAX,
        head_dim: u32::MAX,
        bits_per_weight: 16,
        bits_per_kv: 16,
        context_len: u32::MAX,
    };
    let sat = SimpleEnergyModel::new(huge, HardwarePowerSpec { pj_per_flop: u64::MAX, pj_per_byte: u64::MAX, idle_mw: u32::MAX, max_tgp_mw: 1 })
        .estimate_decode()
        .expect("saturating huge estimate");
    assert_eq!(sat.total_energy_mj, u64::MAX);

    // simulate_energy_mj uses u128 intermediate so products > u64::MAX in uJ stay exact in mJ.
    assert_eq!(
        GreenLlmGovernor::simulate_energy_mj(1_000_000, 1_000_000_000, 20_000),
        20_000_000_000_000_000
    );

    // Governor edge cases: tbt_slo=0, max_tgp=0, idle>max, extreme i32 thermal headroom.
    let zero_gov = GreenLlmGovernor::new(HardwarePowerSpec {
        pj_per_flop: 1,
        pj_per_byte: 1,
        idle_mw: 50_000,
        max_tgp_mw: 0,
    });
    assert_eq!(zero_gov.decide(DvfsPhase::Decode, 0, u32::MAX, i32::MIN).target_mw, 0);

    let gov = GreenLlmGovernor::rtx_3070_default();
    // Zero TBT SLO slack must NOT cut Decode clock, power, or SM partition.
    let e_zero_slo = gov.decide(DvfsPhase::Decode, 0, 200, 15_000);
    assert_eq!(e_zero_slo.target_mw, gov.hw.max_tgp_mw);
    assert_eq!(e_zero_slo.clock_cap_pct, 100);
    assert_eq!(e_zero_slo.sm_partition_pct, 100);
    // Thermal safety derating still applies even when tbt_slo_ms == 0.
    let e_zero_slo_hot = gov.decide(DvfsPhase::Decode, 0, 200, 0);
    assert!(e_zero_slo_hot.target_mw < gov.hw.max_tgp_mw);
    let e_min_temp = gov.decide(DvfsPhase::Burst, 10, 50, i32::MIN);
    let e_max_temp = gov.decide(DvfsPhase::Burst, 10, 50, i32::MAX);
    assert!(e_min_temp.target_mw < e_max_temp.target_mw);
    assert_eq!(e_max_temp.target_mw, gov.hw.max_tgp_mw);
}

#[test]
fn green_llm_dvfs_envelope_and_1000_token_bench() {
    let hw = HardwarePowerSpec::RTX_3070_LAPTOP;
    let model = SimpleEnergyModel::new(LLAMA3_8B_Q4, hw);
    let decode_e = model.estimate_decode().expect("decode energy");
    let prefill_e = model.estimate_prefill().expect("prefill energy");

    let gov = GreenLlmGovernor::rtx_3070_default();
    let idle_env = gov.decide(DvfsPhase::Idle, 20, 0, 15_000);
    let decode_env = gov.decide(DvfsPhase::Decode, 20, decode_e.total_energy_mj as u32, 15_000);
    let prefill_env = gov.decide(DvfsPhase::Prefill, 20, prefill_e.total_energy_mj as u32, 15_000);
    let burst_env = gov.decide(DvfsPhase::Burst, 20, prefill_e.total_energy_mj as u32, 15_000);

    assert!(idle_env.target_mw < decode_env.target_mw);
    assert!(decode_env.target_mw < prefill_env.target_mw);
    assert_eq!(prefill_env, burst_env);
    assert_eq!(prefill_env.target_mw, hw.max_tgp_mw);
    assert_eq!(prefill_env.clock_cap_pct, 100);
    assert_eq!(prefill_env.sm_partition_pct, 100);

    // Decode downclocks ~25–35% below static max-clock baseline under achievable TBT SLO.
    let decode_pct = (decode_env.target_mw as f64 / hw.max_tgp_mw as f64) * 100.0;
    assert!(
        (65.0..=75.0).contains(&decode_pct),
        "expected decode target 65–75% of TGP, got {decode_pct:.1}%"
    );

    // Thermal monotonicity check across -10 C..+20 C headroom.
    let t_neg = gov.decide(DvfsPhase::Prefill, 20, 50, -10_000);
    let t_zero = gov.decide(DvfsPhase::Prefill, 20, 50, 0);
    let t_mid = gov.decide(DvfsPhase::Prefill, 20, 50, 7_500);
    let t_ok = gov.decide(DvfsPhase::Prefill, 20, 50, 15_000);
    assert!(t_neg.target_mw <= t_zero.target_mw);
    assert!(t_zero.target_mw <= t_mid.target_mw);
    assert!(t_mid.target_mw <= t_ok.target_mw);

    // Simulated 1000-token session: 128 prefill tokens (2 ms/tok) + 872 decode tokens (18 ms/tok).
    // Note: holding decode at 18 ms/tok reflects strictly memory-bandwidth-bound decode
    // (`decode_e.memory_bound == true`), where SM clock cuts do not stall VRAM-bound transfers.
    // Under a hypothetical compute-bound regime, step time would stretch roughly as
    // `step_ms * 100 / clock_cap_pct`, missing the 20 ms TBT SLO and erasing most savings.
    let baseline_mj = GreenLlmGovernor::simulate_energy_mj(hw.max_tgp_mw, 128, 2)
        + GreenLlmGovernor::simulate_energy_mj(hw.max_tgp_mw, 872, 18);
    let green_mj = GreenLlmGovernor::simulate_energy_mj(prefill_env.target_mw, 128, 2)
        + GreenLlmGovernor::simulate_energy_mj(decode_env.target_mw, 872, 18);
    let saved_mj = baseline_mj.saturating_sub(green_mj);
    let saved_pct = (saved_mj as f64 / baseline_mj as f64) * 100.0;
    assert!(saved_pct >= 24.0 && saved_pct <= 36.0);

    let stretched_decode_ms = (18 * 100 + decode_env.clock_cap_pct as u32 - 1)
        / decode_env.clock_cap_pct as u32;
    assert!(
        stretched_decode_ms > 20,
        "compute-bound slowdown ({stretched_decode_ms} ms/tok) should violate 20 ms TBT SLO"
    );
    let compute_bound_green_mj = GreenLlmGovernor::simulate_energy_mj(prefill_env.target_mw, 128, 2)
        + GreenLlmGovernor::simulate_energy_mj(decode_env.target_mw, 872, stretched_decode_ms);
    let compute_bound_saved_pct =
        (baseline_mj.saturating_sub(compute_bound_green_mj) as f64 / baseline_mj as f64) * 100.0;
    assert!(
        compute_bound_saved_pct < saved_pct / 2.0,
        "compute-bound savings ({compute_bound_saved_pct:.1}%) must be far smaller than memory-bound ({saved_pct:.1}%)"
    );

    println!(
        "BENCH s4_dvfs: decode_w={:.2} prefill_w={:.2} max_w={:.2} decode_mj_tok={} prefill_mj_tok={} baseline_1000tok_j={:.2} green_1000tok_j={:.2} delta_j=-{:.2} ({:.1}%) compute_bound_step_ms={} compute_bound_delta={:.1}%",
        decode_env.target_mw as f64 / 1000.0,
        prefill_env.target_mw as f64 / 1000.0,
        hw.max_tgp_mw as f64 / 1000.0,
        decode_e.total_energy_mj,
        prefill_e.total_energy_mj,
        baseline_mj as f64 / 1000.0,
        green_mj as f64 / 1000.0,
        saved_mj as f64 / 1000.0,
        saved_pct,
        stretched_decode_ms,
        compute_bound_saved_pct,
    );
}
