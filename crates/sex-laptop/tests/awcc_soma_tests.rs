// SPDX-License-Identifier: GPL-3.0-only
use sex_laptop::awcc::{
    self, args, Firmware, Kind, FAILURE, METHOD_THERMAL_CONTROL, METHOD_THERMAL_INFORMATION,
    OP_ACTIVATE_PROFILE, OP_RESOURCE_ID, OP_SYSTEM_DESCRIPTION, PROFILE_GMODE,
    PROFILE_USTT_BALANCED, PROFILE_USTT_PERFORMANCE, PROFILE_USTT_QUIET,
};
use sex_laptop::awcc_soma::{
    fan_floor_pct, fan_floor_with_lookahead, AwccSomaGovernor, AwccTier, ThermalSample,
    WorkloadPhase, CPU_EMERGENCY_MC, DEFAULT_HYSTERESIS_MC, GPU_EMERGENCY_MC, MAX_EMERGENCY_MC,
    MIN_EMERGENCY_MC,
};

#[inline]
const fn sample(cpu_mc: i32, gpu_mc: i32) -> ThermalSample {
    ThermalSample { cpu_mc, gpu_mc }
}

struct FakeX17 {
    profile: u8,
}

impl Firmware for FakeX17 {
    fn call(&mut self, method: u32, a: u32) -> Option<u32> {
        const RESOURCES: [u8; 9] = [
            0x32,
            0x33,
            0x01,
            0x06,
            0x03,
            PROFILE_USTT_BALANCED,
            PROFILE_USTT_PERFORMANCE,
            PROFILE_USTT_QUIET,
            PROFILE_GMODE,
        ];
        let [op, a1, _, _] = a.to_le_bytes();
        Some(match (method, op) {
            (METHOD_THERMAL_INFORMATION, OP_SYSTEM_DESCRIPTION) => args(2, 3, 0, 4),
            (METHOD_THERMAL_INFORMATION, OP_RESOURCE_ID) => {
                RESOURCES.get(a1 as usize).map_or(FAILURE, |v| 0x100 | *v as u32)
            }
            (METHOD_THERMAL_CONTROL, OP_ACTIVATE_PROFILE) => {
                self.profile = a1;
                0
            }
            _ => FAILURE,
        })
    }
}

#[test]
fn profile_ids_reuse_awcc_constants() {
    assert_eq!(AwccTier::Balanced.profile_id(), PROFILE_USTT_BALANCED);
    assert_eq!(AwccTier::Performance.profile_id(), PROFILE_USTT_PERFORMANCE);
    assert_eq!(AwccTier::GMode.profile_id(), PROFILE_GMODE);
    assert_eq!(PROFILE_GMODE, 0xAB);
    assert_eq!(AwccTier::GMode.kind(), Kind::GMode);

    let mut fw = FakeX17 {
        profile: PROFILE_USTT_BALANCED,
    };
    let inv = awcc::probe(&mut fw).expect("x17 probe");
    assert_eq!(AwccTier::Balanced.resolve_for_inventory(&inv), Some(PROFILE_USTT_BALANCED));
    assert_eq!(AwccTier::Performance.resolve_for_inventory(&inv), Some(PROFILE_USTT_PERFORMANCE));
    assert_eq!(AwccTier::GMode.resolve_for_inventory(&inv), Some(PROFILE_GMODE));
    assert!(awcc::activate(&mut fw, &inv, AwccTier::GMode.profile_id()));
    assert_eq!(fw.profile, PROFILE_GMODE);

    // Without GMode support, fall back to Performance rather than refusing.
    let mut no_gmode = inv;
    no_gmode.has_gmode = false;
    assert_eq!(AwccTier::GMode.resolve_for_inventory(&no_gmode), Some(PROFILE_USTT_PERFORMANCE));
}

#[test]
fn phase_progression_and_battery_lockout() {
    let mut gov = AwccSomaGovernor::new();

    // Cold AC burst steps up one tier at a time: Balanced -> Performance -> GMode.
    let d1 = gov.update(sample(60_000, 55_000), true, WorkloadPhase::Burst);
    assert_eq!(d1.tier, AwccTier::Performance);
    assert!(d1.changed);
    let d2 = gov.update(sample(60_000, 55_000), true, WorkloadPhase::Burst);
    assert_eq!(d2.tier, AwccTier::GMode);
    assert_eq!(d2.profile_id, PROFILE_GMODE);
    assert!(d2.changed);

    // Unplugging AC immediately exits GMode to Performance.
    let d3 = gov.update(sample(60_000, 55_000), false, WorkloadPhase::Burst);
    assert_eq!(d3.tier, AwccTier::Performance);
    assert!(d3.changed);

    // Stays capped at Performance while on battery across repeated Burst ticks.
    let d4 = gov.update(sample(50_000, 50_000), false, WorkloadPhase::Burst);
    assert_eq!(d4.tier, AwccTier::Performance);
    assert!(!d4.changed);

    // Decode returns to Balanced to keep the shared vapor chamber cool.
    let d5 = gov.update(sample(50_000, 50_000), true, WorkloadPhase::Decode);
    assert_eq!(d5.tier, AwccTier::Balanced);
}

#[test]
fn thermal_emergency_step_down_and_hysteresis_prevent_flapping() {
    let mut gov = AwccSomaGovernor::new();
    // Ramp to GMode under cool AC Burst.
    gov.update(sample(65_000, 60_000), true, WorkloadPhase::Burst);
    assert_eq!(gov.update(sample(65_000, 60_000), true, WorkloadPhase::Burst).tier, AwccTier::GMode);

    // CPU emergency trip at 95.0 C immediately forces Balanced and locks cooldown.
    let trip_cpu = gov.update(sample(CPU_EMERGENCY_MC, 70_000), true, WorkloadPhase::Burst);
    assert_eq!(trip_cpu.tier, AwccTier::Balanced);
    assert!(trip_cpu.thermal_throttled);
    assert_eq!(trip_cpu.fan_floor_pct, 100);
    assert_eq!(trip_cpu.fan_boost_u8, 255);
    assert_eq!(gov.thermal_trips(), 1);

    // Oscillating right below 95 C (94 C, 92 C, 90.001 C) MUST stay locked in Balanced.
    for cpu in [94_000, 92_000, CPU_EMERGENCY_MC - DEFAULT_HYSTERESIS_MC + 1] {
        let d = gov.update(sample(cpu, 70_000), true, WorkloadPhase::Burst);
        assert_eq!(d.tier, AwccTier::Balanced, "flapped at cpu={cpu} mC");
        assert!(d.thermal_throttled);
    }

    // Once CPU cools >= 5.0 C below trip (<= 90.0 C) and GPU <= 80.0 C, unlock and step up.
    let recover = gov.update(
        sample(CPU_EMERGENCY_MC - DEFAULT_HYSTERESIS_MC, 70_000),
        true,
        WorkloadPhase::Burst,
    );
    assert!(!recover.thermal_throttled);
    assert_eq!(recover.tier, AwccTier::Performance);
    assert_eq!(gov.update(sample(88_000, 70_000), true, WorkloadPhase::Burst).tier, AwccTier::GMode);

    // GPU emergency trip at 85.0 C also forces immediate step-down and requires <= 80.0 C.
    let trip_gpu = gov.update(sample(70_000, GPU_EMERGENCY_MC), true, WorkloadPhase::Burst);
    assert_eq!(trip_gpu.tier, AwccTier::Balanced);
    assert!(trip_gpu.thermal_throttled);
    assert_eq!(trip_gpu.fan_floor_pct, 100);
    assert_eq!(trip_gpu.fan_boost_u8, 255);
    assert_eq!(gov.thermal_trips(), 2);

    assert_eq!(gov.update(sample(70_000, 80_001), true, WorkloadPhase::Burst).tier, AwccTier::Balanced);
    assert_eq!(gov.update(sample(70_000, 80_000), true, WorkloadPhase::Burst).tier, AwccTier::Performance);
}

#[test]
fn with_limits_clamps_bounds_and_sensor_faults_fail_safe() {
    let mut gov = AwccSomaGovernor::with_limits(95_000, 85_000, 100);
    assert_eq!(gov.cpu_emergency_mc(), 95_000);
    assert_eq!(gov.gpu_emergency_mc(), 85_000);
    assert_eq!(gov.hysteresis_mc(), DEFAULT_HYSTERESIS_MC);
    gov.update(sample(60_000, 60_000), true, WorkloadPhase::Burst);
    assert_eq!(gov.update(sample(60_000, 60_000), true, WorkloadPhase::Burst).tier, AwccTier::GMode);
    gov.update(sample(95_000, 60_000), true, WorkloadPhase::Burst);
    // Clamped to DEFAULT_HYSTERESIS_MC (5_000), so 94_000 stays locked.
    assert_eq!(gov.update(sample(94_000, 60_000), true, WorkloadPhase::Burst).tier, AwccTier::Balanced);

    // Custom emergency limits clamp to [50 C, 105 C] and hysteresis cannot exceed min emergency.
    let low = AwccSomaGovernor::with_limits(10_000, i32::MIN, i32::MAX);
    assert_eq!(low.cpu_emergency_mc(), MIN_EMERGENCY_MC);
    assert_eq!(low.gpu_emergency_mc(), MIN_EMERGENCY_MC);
    assert_eq!(low.hysteresis_mc(), MIN_EMERGENCY_MC);
    let high = AwccSomaGovernor::with_limits(i32::MAX, 120_000, 999_999);
    assert_eq!(high.cpu_emergency_mc(), MAX_EMERGENCY_MC);
    assert_eq!(high.gpu_emergency_mc(), MAX_EMERGENCY_MC);
    assert_eq!(high.hysteresis_mc(), MAX_EMERGENCY_MC);
    let mixed = AwccSomaGovernor::with_limits(95_000, 70_000, 80_000);
    assert_eq!(mixed.hysteresis_mc(), 70_000);

    // Negative / overflow sensor faults never panic and always fail safe.
    for (cpu, gpu) in [(50_000, i32::MIN), (i32::MIN, 50_000), (50_000, i32::MAX), (i32::MAX, 50_000)] {
        let s = sample(cpu, gpu);
        assert_eq!(fan_floor_pct(s), 100);
        assert_eq!(fan_floor_with_lookahead(s, WorkloadPhase::Burst), 100);
        let d = gov.update(s, true, WorkloadPhase::Burst);
        assert_eq!(d.tier, AwccTier::Balanced);
        assert!(d.thermal_throttled);
        assert_eq!(d.fan_floor_pct, 100);
        assert_eq!(d.fan_boost_u8, 255);
    }
    assert_eq!(WorkloadPhase::from_u8(0), Some(WorkloadPhase::Idle));
    assert_eq!(WorkloadPhase::from_u8(3), Some(WorkloadPhase::Burst));
    assert_eq!(WorkloadPhase::from_u8(9), None);
}

#[test]
fn fan_floor_curve_prevents_98c_trap_and_is_monotonic() {
    let mut prev = 0;
    for c in (-10..=110).step_by(5) {
        let pct = fan_floor_pct(sample(c * 1000, 40_000));
        assert!(pct >= prev && pct <= 100);
        prev = pct;
    }
    assert_eq!(fan_floor_pct(sample(40_000, 40_000)), 25);
    assert!(fan_floor_pct(sample(85_000, 40_000)) >= 80);
    assert_eq!(fan_floor_pct(sample(92_000, 40_000)), 100);
    assert_eq!(fan_floor_pct(sample(98_000, 40_000)), 100);
    assert_eq!(fan_floor_pct(sample(40_000, 83_000)), 100);
}

#[test]
fn fan_floor_lookahead_prechills_ahead_of_prefill_and_burst() {
    // Outside 10 C window of emergency trip (CPU < 85 C and GPU < 75 C): no bump.
    let cool = sample(84_999, 74_999);
    assert_eq!(
        fan_floor_with_lookahead(cool, WorkloadPhase::Prefill),
        fan_floor_pct(cool)
    );
    assert_eq!(
        fan_floor_with_lookahead(cool, WorkloadPhase::Burst),
        fan_floor_pct(cool)
    );

    // At 10 C below CPU trip (85 C): +15% pre-chill ahead of Prefill/Burst only.
    let cpu_edge = sample(85_000, 40_000);
    let cpu_base = fan_floor_pct(cpu_edge);
    assert_eq!(fan_floor_with_lookahead(cpu_edge, WorkloadPhase::Idle), cpu_base);
    assert_eq!(fan_floor_with_lookahead(cpu_edge, WorkloadPhase::Decode), cpu_base);
    assert_eq!(fan_floor_with_lookahead(cpu_edge, WorkloadPhase::Prefill), cpu_base + 15);
    assert_eq!(fan_floor_with_lookahead(cpu_edge, WorkloadPhase::Burst), cpu_base + 15);

    // At 10 C below GPU trip (75 C): +15% pre-chill ahead of Prefill/Burst only.
    let gpu_edge = sample(40_000, 75_000);
    let gpu_base = fan_floor_pct(gpu_edge);
    assert_eq!(fan_floor_with_lookahead(gpu_edge, WorkloadPhase::Decode), gpu_base);
    assert_eq!(fan_floor_with_lookahead(gpu_edge, WorkloadPhase::Prefill), gpu_base + 15);
    assert_eq!(fan_floor_with_lookahead(gpu_edge, WorkloadPhase::Burst), gpu_base + 15);

    // Monotonicity across 70..=95 C CPU under upcoming Burst, clamping cleanly to 100%.
    let mut prev = 0;
    for c in 70..=95 {
        let pct = fan_floor_with_lookahead(sample(c * 1000, 40_000), WorkloadPhase::Burst);
        assert!(pct >= prev && pct <= 100, "non-monotonic at {c} C: {pct} < {prev}");
        prev = pct;
    }

    // Active governor update also pre-chills during Burst within 10 C of trip.
    let mut gov = AwccSomaGovernor::new();
    let d_decode = gov.update(cpu_edge, true, WorkloadPhase::Decode);
    assert_eq!(d_decode.fan_floor_pct, cpu_base);
    let d_burst = gov.update(cpu_edge, true, WorkloadPhase::Burst);
    assert_eq!(d_burst.fan_floor_pct, cpu_base + 15);
}
