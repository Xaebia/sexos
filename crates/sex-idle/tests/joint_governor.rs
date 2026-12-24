// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
#![allow(unexpected_cfgs)]
use sex_idle::joint_governor::{JointGovernor, OpPoint, Workload};

/// Realistic 6-point SoC operating table spanning low-power desktop,
/// memory-heavy sparse decode (low GPU + high Mem), balanced, and full boost.
const SOC_TABLE: [OpPoint; 6] = [
    // 0: Ultra-low desktop idle/light UI
    OpPoint { cpu_mhz: 800, gpu_mhz: 300, mem_mhz: 1600, power_mw: 4_000 },
    // 1: Sparse-decode sweet spot (FUSE: low CPU/GPU, high memory bandwidth!)
    OpPoint { cpu_mhz: 1200, gpu_mhz: 500, mem_mhz: 6400, power_mw: 9_500 },
    // 2: Balanced mid-range
    OpPoint { cpu_mhz: 2000, gpu_mhz: 1200, mem_mhz: 3200, power_mw: 16_000 },
    // 3: High-compute + high-mem (prefill efficient)
    OpPoint { cpu_mhz: 2800, gpu_mhz: 2200, mem_mhz: 6400, power_mw: 28_000 },
    // 4: Peak GPU/CPU boost (dense prefill / tight deadlines)
    OpPoint { cpu_mhz: 3600, gpu_mhz: 3400, mem_mhz: 6400, power_mw: 52_000 },
    // 5: Max overdrive turbo
    OpPoint { cpu_mhz: 4200, gpu_mhz: 4200, mem_mhz: 6400, power_mw: 75_000 },
];

#[test]
fn empty_table_returns_none() {
    let mut gov = JointGovernor::new(500, 5, 2);
    let w = Workload {
        compute_ops: 1_000_000,
        mem_bytes: 500_000,
        sparsity_pct: 0,
        deadline_us: 10_000,
        transition_uj: 50,
    };
    assert_eq!(gov.select(&[], w), None);
    assert_eq!(gov.current, None);
}

#[test]
fn zero_ops_and_zero_bytes_completes_in_zero_us() {
    let mut gov = JointGovernor::new(500, 0, 0);
    let w = Workload {
        compute_ops: 0,
        mem_bytes: 0,
        sparsity_pct: 0,
        deadline_us: 10_000,
        transition_uj: 20,
    };
    let d = gov.select(&SOC_TABLE, w).unwrap();
    assert!(d.met_deadline);
    assert_eq!(d.work_us, 0);
    // First selection pays transition_uj (20_000 nJ) + idle (500 mW * 10_000 us = 5_000_000 nJ).
    assert_eq!(d.energy_nj, 5_020_000);
}

#[test]
fn extreme_u64_max_and_zero_clocks_never_panic_or_overflow() {
    let zero_table = [
        OpPoint { cpu_mhz: 0, gpu_mhz: 0, mem_mhz: 0, power_mw: u32::MAX },
        OpPoint { cpu_mhz: 2, gpu_mhz: 0, mem_mhz: 2, power_mw: u32::MAX },
    ];
    let mut gov = JointGovernor::new(u32::MAX, 255, u32::MAX);
    let extreme = Workload {
        compute_ops: u64::MAX,
        mem_bytes: u64::MAX,
        sparsity_pct: 255, // clamped to 100 -> eff_ops = 0
        deadline_us: u64::MAX,
        transition_uj: u64::MAX,
    };
    let d1 = gov.select(&zero_table, extreme).unwrap();
    assert_eq!(d1.index, 1);

    let dense_max = Workload { sparsity_pct: 0, ..extreme };
    let d2 = gov.select(&zero_table, dense_max).unwrap();
    assert_eq!(d2.work_us, u64::MAX.div_ceil(2));

    // Shrinking the table below `gov.current` must not panic; zero-clock point saturates to u64::MAX
    // and must NOT claim `met_deadline: true` even when `deadline_us == u64::MAX`.
    let d3 = gov.select(&zero_table[..1], dense_max).unwrap();
    assert_eq!(d3.index, 0);
    assert_eq!(d3.work_us, u64::MAX);
    assert!(!d3.met_deadline);
    assert_eq!(gov.current, Some(0));
}

#[test]
fn dead_zero_mhz_point_never_beats_live_point_at_u64_max_deadline() {
    let table = [
        OpPoint { cpu_mhz: 0, gpu_mhz: 0, mem_mhz: 0, power_mw: 1 }, // dead 0-MHz ultra-low power
        OpPoint { cpu_mhz: 1000, gpu_mhz: 500, mem_mhz: 1600, power_mw: 10_000 }, // live point
    ];
    let mut gov = JointGovernor::new(100, 0, 0);
    let w = Workload {
        compute_ops: 1_000_000,
        mem_bytes: 500_000,
        sparsity_pct: 0,
        deadline_us: u64::MAX,
        transition_uj: 0,
    };
    let d = gov.select(&table, w).unwrap();
    assert_eq!(d.index, 1, "live point must beat dead 0-MHz point even at deadline_us == u64::MAX");
    assert!(d.met_deadline);
}

#[test]
fn hysteresis_dwell_and_margin_prevent_oscillation() {
    let table = [
        OpPoint { cpu_mhz: 1000, gpu_mhz: 1000, mem_mhz: 2000, power_mw: 10_000 },
        OpPoint { cpu_mhz: 1000, gpu_mhz: 1000, mem_mhz: 2000, power_mw: 9_600 }, // 4% cheaper
        OpPoint { cpu_mhz: 2000, gpu_mhz: 2000, mem_mhz: 4000, power_mw: 20_000 },
    ];
    let mut gov = JointGovernor::new(500, 10, 3); // 10% hysteresis margin, 3-step min_dwell
    gov.current = Some(0);

    let w = Workload {
        compute_ops: 2_000_000,
        mem_bytes: 1_000_000,
        sparsity_pct: 0,
        deadline_us: 2_000,
        transition_uj: 0,
    };
    // Index 1 is only 4% cheaper (< 10% hysteresis) and dwell < 3 -> must hold index 0.
    for _ in 0..5 {
        let d = gov.select(&table, w).unwrap();
        assert_eq!(d.index, 0, "hysteresis must hold index 0 against 4% jitter");
    }

    // Tight deadline that index 0 CANNOT meet (needs 1000 us, deadline 600 us):
    // must override hysteresis immediately and boost to index 2!
    let urgent = Workload { deadline_us: 600, ..w };
    let d = gov.select(&table, urgent).unwrap();
    assert_eq!(d.index, 2);
    assert!(d.met_deadline);
}

#[test]
fn sparsity_shifts_optimal_point_to_lower_clock() {
    let mut gov = JointGovernor::new(500, 0, 0);
    // Dense workload: compute-bound (25M ops, 16M bytes, 6000 us deadline).
    let dense = Workload {
        compute_ops: 25_000_000,
        mem_bytes: 16_000_000,
        sparsity_pct: 0,
        deadline_us: 6_000,
        transition_uj: 0,
    };
    let d_dense = gov.select(&SOC_TABLE, dense).unwrap();
    assert!(d_dense.met_deadline);
    assert!(
        SOC_TABLE[d_dense.index].gpu_mhz >= 2200,
        "dense compute should select high-compute point, got {:?}",
        SOC_TABLE[d_dense.index]
    );

    // Same workload at 85% sparsity (SparseDVFS): eff_ops drops to 3.75M,
    // making it memory-bound (16M / 6400 = 2500 us). Optimal shifts to point 1!
    let sparse = Workload { sparsity_pct: 85, ..dense };
    let d_sparse = gov.select(&SOC_TABLE, sparse).unwrap();
    assert!(d_sparse.met_deadline);
    assert_eq!(d_sparse.index, 1, "85% sparsity must shift to low-GPU high-Mem point 1");
    assert!(d_sparse.energy_nj < d_dense.energy_nj);
}

#[test]
fn deadline_pressure_forces_boost_and_fallback_picks_fastest() {
    let mut gov = JointGovernor::new(500, 0, 0);
    let base = Workload {
        compute_ops: 20_000_000,
        mem_bytes: 10_000_000,
        sparsity_pct: 0,
        deadline_us: 15_000,
        transition_uj: 0,
    };
    let relaxed = gov.select(&SOC_TABLE, base).unwrap();
    assert!(relaxed.met_deadline);

    // Tightening deadline to 3_000 us forces boost to a faster point.
    let tight = gov.select(&SOC_TABLE, Workload { deadline_us: 3_000, ..base }).unwrap();
    assert!(tight.met_deadline);
    assert!(tight.work_us <= 3_000);
    assert!(tight.index > relaxed.index);

    // Impossible deadline (100 us): cleanly falls back to fastest point (index 5).
    let impossible = gov.select(&SOC_TABLE, Workload { deadline_us: 100, ..base }).unwrap();
    assert!(!impossible.met_deadline);
    assert_eq!(impossible.index, 5);
}

#[test]
fn transition_energy_amortization_holds_current_when_switch_not_worth_it() {
    let table = [
        OpPoint { cpu_mhz: 2000, gpu_mhz: 2000, mem_mhz: 4000, power_mw: 12_000 },
        OpPoint { cpu_mhz: 2000, gpu_mhz: 2000, mem_mhz: 4000, power_mw: 10_000 },
    ];
    let mut gov = JointGovernor::new(500, 0, 0);
    gov.current = Some(0);

    // Work takes 1_000 us; index 1 saves 2_000 mW * 1_000 us = 2_000 uJ (2_000_000 nJ).
    // With transition_uj = 5_000 uJ, switching costs more than it saves -> stay at 0!
    let high_cost = Workload {
        compute_ops: 4_000_000,
        mem_bytes: 1_000_000,
        sparsity_pct: 0,
        deadline_us: 2_000,
        transition_uj: 5_000,
    };
    let d_hold = gov.select(&table, high_cost).unwrap();
    assert_eq!(d_hold.index, 0);

    // With transition_uj = 500 uJ, switching saves 1_500 uJ net -> switch to 1!
    let low_cost = Workload { transition_uj: 500, ..high_cost };
    let d_switch = gov.select(&table, low_cost).unwrap();
    assert_eq!(d_switch.index, 1);
}

#[test]
fn race_to_idle_cstate_amortization() {
    let table = [
        // Slow crawler: 500 us @ 10 W = 5 mJ active
        OpPoint { cpu_mhz: 1000, gpu_mhz: 1000, mem_mhz: 4000, power_mw: 10_000 },
        // Fast racer: 200 us @ 18 W = 3.6 mJ active + 300 us in deep C10 idle
        OpPoint { cpu_mhz: 2500, gpu_mhz: 2500, mem_mhz: 4000, power_mw: 18_000 },
    ];
    let w = Workload {
        compute_ops: 1_000_000,
        mem_bytes: 200_000,
        sparsity_pct: 0,
        deadline_us: 1_000,
        transition_uj: 0,
    };
    // With deep C10 idle (200 mW): racer uses 3.6 + 0.16 = 3.76 mJ vs crawler 5.0 + 0.10 = 5.10 mJ.
    let mut deep_c = JointGovernor::new(200, 0, 0);
    assert_eq!(deep_c.select(&table, w).unwrap().index, 1);

    // With shallow high-power idle (8_000 mW): racer uses 3.6 + 6.4 = 10.0 mJ vs crawler 5.0 + 4.0 = 9.0 mJ!
    let mut shallow_c = JointGovernor::new(8_000, 0, 0);
    assert_eq!(shallow_c.select(&table, w).unwrap().index, 0);
}

/// Evaluates the physical energy of choosing `idx` from `SOC_TABLE` given `prev` and `idle_mw`.
fn eval_physical(table: &[OpPoint], prev: Option<usize>, idx: usize, w: Workload, idle_mw: u32) -> (u64, u128, bool) {
    let mut probe = JointGovernor::new(idle_mw, 0, 0);
    probe.current = prev;
    // Evaluate single point directly via 1-element slice with matching current state.
    let single = [table[idx]];
    probe.current = if prev == Some(idx) { Some(0) } else { None };
    let d = probe.select(&single, w).unwrap();
    (d.work_us, d.energy_nj, d.met_deadline)
}

/// Baseline decoupled greedy CPU/GPU governor:
/// - Scales CPU+GPU clock greedily from *raw* un-sparsified `compute_ops / deadline_us`
/// - Scales Mem clock independently from `mem_bytes / deadline_us`
/// - Picks the lowest table index meeting both independent clock targets (no joint energy,
///   no SparseDVFS sparsity awareness, no race-to-idle C-state amortization).
fn decoupled_greedy_select(table: &[OpPoint], w: Workload) -> usize {
    let req_comp = (w.compute_ops as u128).div_ceil(w.deadline_us.max(1) as u128);
    let req_mem = (w.mem_bytes as u128).div_ceil(w.deadline_us.max(1) as u128);
    // Decoupled CPU/GPU governor adds a 25% headroom margin and ignores sparsity.
    let target_comp = req_comp.saturating_mul(125) / 100;
    let target_mem = req_mem.saturating_mul(125) / 100;
    table
        .iter()
        .position(|op| (op.cpu_mhz as u128 + op.gpu_mhz as u128) >= target_comp && op.mem_mhz as u128 >= target_mem)
        .unwrap_or(table.len() - 1)
}

#[test]
fn mixed_trace_pareto_energy_per_op_simulation() {
    let idle_mw = 400; // Deep C10 idle package power (0.4 W)
    let mut joint = JointGovernor::new(idle_mw, 4, 2);
    let mut greedy_prev: Option<usize> = None;

    let mut trace = Vec::with_capacity(300);
    // Phase 1: 100 steps of dense LLM prefill (compute-heavy, 0% sparsity)
    for i in 0..100u64 {
        trace.push(Workload {
            compute_ops: 22_000_000 + (i % 5) * 1_500_000,
            mem_bytes: 18_000_000,
            sparsity_pct: 0,
            deadline_us: 6_500,
            transition_uj: 120,
        });
    }
    // Phase 2: 100 steps of sparse LLM decode (82-88% sparsity, KV-cache memory-bound)
    for i in 0..100u64 {
        trace.push(Workload {
            compute_ops: 18_000_000 + (i % 4) * 1_000_000,
            mem_bytes: 28_000_000,
            sparsity_pct: 82 + (i % 7) as u8,
            deadline_us: 5_000,
            transition_uj: 120,
        });
    }
    // Phase 3: 100 steps of 60 Hz desktop compositor frames (race-to-idle + hysteresis)
    for i in 0..100u64 {
        trace.push(Workload {
            compute_ops: 6_000_000 + (i % 3) * 500_000,
            mem_bytes: 6_000_000,
            sparsity_pct: 25,
            deadline_us: 16_667,
            transition_uj: 120,
        });
    }

    let (mut joint_e_nj, mut greedy_e_nj, mut total_ops) = (0u128, 0u128, 0u128);
    let (mut joint_hits, mut greedy_hits) = (0usize, 0usize);
    let (mut joint_switches, mut greedy_switches) = (0usize, 0usize);
    let mut joint_prev: Option<usize> = None;

    for &w in &trace {
        total_ops += w.compute_ops as u128;

        let jd = joint.select(&SOC_TABLE, w).unwrap();
        if joint_prev.is_some() && joint_prev != Some(jd.index) {
            joint_switches += 1;
        }
        joint_prev = Some(jd.index);
        joint_e_nj += jd.energy_nj;
        joint_hits += usize::from(jd.met_deadline);

        let gi = decoupled_greedy_select(&SOC_TABLE, w);
        if greedy_prev.is_some() && greedy_prev != Some(gi) {
            greedy_switches += 1;
        }
        let (_, ge, ghit) = eval_physical(&SOC_TABLE, greedy_prev, gi, w, idle_mw);
        greedy_prev = Some(gi);
        greedy_e_nj += ge;
        greedy_hits += usize::from(ghit);
    }

    let joint_j_per_op = (joint_e_nj as f64 * 1e-9) / (total_ops as f64);
    let greedy_j_per_op = (greedy_e_nj as f64 * 1e-9) / (total_ops as f64);
    let reduction_pct = (1.0 - joint_j_per_op / greedy_j_per_op) * 100.0;

    println!(
        "[MV13-A Pareto Sim] trace={} steps | Greedy: {:.3} mJ ({:.3e} J/op, hits={}/300, sw={}) | Joint: {:.3} mJ ({:.3e} J/op, hits={}/300, sw={}) | J/op reduction: {:.2}%",
        trace.len(),
        greedy_e_nj as f64 * 1e-6,
        greedy_j_per_op,
        greedy_hits,
        greedy_switches,
        joint_e_nj as f64 * 1e-6,
        joint_j_per_op,
        joint_hits,
        joint_switches,
        reduction_pct,
    );

    assert_eq!(joint_hits, trace.len(), "JointGovernor must meet all 300 deadlines");
    assert!(
        reduction_pct >= 20.0,
        "Expected >= 20% J/op reduction over decoupled greedy governor, got {reduction_pct:.2}%"
    );
    assert!(joint_switches <= greedy_switches + 2);
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn any_op() -> OpPoint {
        OpPoint {
            cpu_mhz: kani::any(),
            gpu_mhz: kani::any(),
            mem_mhz: kani::any(),
            power_mw: kani::any(),
        }
    }

    fn any_workload() -> Workload {
        Workload {
            compute_ops: kani::any(),
            mem_bytes: kani::any(),
            sparsity_pct: kani::any(),
            deadline_us: kani::any(),
            transition_uj: kani::any(),
        }
    }

    #[kani::proof]
    fn kani_select_never_panics_and_respects_bounds() {
        let table = [any_op(), any_op(), any_op(), any_op()];
        let len: usize = kani::any();
        kani::assume(len <= table.len());
        let mut gov = JointGovernor::new(kani::any(), kani::any(), kani::any());
        let w = any_workload();
        let res = gov.select(&table[..len], w);
        if len == 0 {
            assert!(res.is_none());
        } else {
            let d = res.unwrap();
            assert!(d.index < len);
            assert_eq!(gov.current, Some(d.index));
        }
    }

    #[kani::proof]
    fn kani_pareto_optimal_without_hysteresis() {
        let table = [any_op(), any_op(), any_op()];
        let idle_mw: u32 = kani::any();
        let w = any_workload();
        let mut gov = JointGovernor::new(idle_mw, 0, 0);
        let chosen = gov.select(&table, w).unwrap();
        if chosen.met_deadline {
            for i in 0..table.len() {
                let mut probe = JointGovernor::new(idle_mw, 0, 0);
                let single = [table[i]];
                let d = probe.select(&single, w).unwrap();
                if d.met_deadline {
                    assert!(chosen.energy_nj <= d.energy_nj);
                }
            }
        }
    }
}
