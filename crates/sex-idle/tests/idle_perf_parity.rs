// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Bit-exact parity and release benchmark suite for `sex-idle` (`History::typical_us`,
//! `choose`, and `JointGovernor::select`) against the original reference algorithms.

use std::hint::black_box;
use std::time::Instant;

use sex_idle::joint_governor::{Decision, JointGovernor, OpPoint, Workload};
use sex_idle::{choose, History, State, Table, SAMPLES};

/// Verbatim baseline `History::typical_us` (exact `u64` implementation from before this change).
fn ref_typical_us_verbatim(us: &[u32; SAMPLES], filled: usize) -> Option<u32> {
    if filled < SAMPLES {
        return None;
    }
    let mut limit = u32::MAX;
    for _ in 0..3 {
        let (mut n, mut sum, mut max) = (0u64, 0u64, 0u32);
        for &v in us.iter().filter(|v| **v <= limit) {
            n += 1;
            sum += v as u64;
            max = max.max(v);
        }
        if n < (SAMPLES as u64 * 3) / 4 {
            return None;
        }
        let avg = sum / n;
        let var = us
            .iter()
            .filter(|v| **v <= limit)
            .map(|&v| {
                let d = v as i64 - avg as i64;
                (d * d) as u64
            })
            .sum::<u64>()
            / n;
        if var <= 400 || avg * avg > 36 * var {
            return Some(avg as u32);
        }
        limit = max.saturating_sub(1);
    }
    None
}

/// Overflow-safe `u128` oracle for extreme `u32::MAX` mixtures where baseline `u64` sum-of-squares overflows.
fn ref_typical_us_u128(us: &[u32; SAMPLES], filled: usize) -> Option<u32> {
    if filled < SAMPLES {
        return None;
    }
    let mut limit = u32::MAX;
    for _ in 0..3 {
        let (mut n, mut sum, mut max) = (0u64, 0u64, 0u32);
        for &v in us.iter().filter(|v| **v <= limit) {
            n += 1;
            sum += v as u64;
            max = max.max(v);
        }
        if n < (SAMPLES as u64 * 3) / 4 {
            return None;
        }
        let avg = sum / n;
        let var = us
            .iter()
            .filter(|v| **v <= limit)
            .map(|&v| {
                let d = v as i128 - avg as i128;
                (d * d) as u128
            })
            .sum::<u128>()
            / n as u128;
        if var <= 400 || (avg as u128) * (avg as u128) > 36 * var {
            return Some(avg as u32);
        }
        limit = max.saturating_sub(1);
    }
    None
}

/// Verbatim baseline `choose` using verbatim `u64` `typical_us`.
fn ref_choose_verbatim(t: &Table, us: &[u32; SAMPLES], filled: usize, until_event_us: u32, limit_us: u32) -> Option<usize> {
    let predicted = ref_typical_us_verbatim(us, filled).map_or(until_event_us, |typ| typ.min(until_event_us));
    t.states().iter().rposition(|s| s.residency_us() <= predicted && s.latency_us <= limit_us)
}

/// Overflow-safe baseline `choose` for extreme `u32::MAX` histories.
fn ref_choose_u128(t: &Table, us: &[u32; SAMPLES], filled: usize, until_event_us: u32, limit_us: u32) -> Option<usize> {
    let predicted = ref_typical_us_u128(us, filled).map_or(until_event_us, |typ| typ.min(until_event_us));
    t.states().iter().rposition(|s| s.residency_us() <= predicted && s.latency_us <= limit_us)
}

/// Verbatim baseline `JointGovernor::select`.
#[derive(Clone, Copy)]
struct RefJointGovernor {
    idle_mw: u32,
    hyst_pct: u8,
    min_dwell: u32,
    current: Option<usize>,
    dwell: u32,
}

impl RefJointGovernor {
    fn new(idle_mw: u32, hyst_pct: u8, min_dwell: u32) -> Self {
        Self { idle_mw, hyst_pct, min_dwell, current: None, dwell: 0 }
    }

    fn select(&mut self, table: &[OpPoint], w: Workload) -> Option<Decision> {
        let t = |n: u128, d: u128| n.div_ceil(d.max(1)) | u128::MAX * u128::from(n > 0 && d == 0);
        let eff = (w.compute_ops as u128 * (100 - w.sparsity_pct.min(100)) as u128).div_ceil(100);
        let eval = |index: usize| {
            let op = table[index];
            let c = t(eff, op.cpu_mhz as u128 + op.gpu_mhz as u128);
            let m = t(w.mem_bytes as u128, op.mem_mhz as u128);
            let work_us = c.max(m).min(u64::MAX as u128) as u64;
            let trans = u128::from(self.current != Some(index)) * (w.transition_uj as u128 * 1000);
            let slack = w.deadline_us.saturating_sub(work_us) as u128;
            let energy_nj =
                op.power_mw as u128 * work_us as u128 + trans + self.idle_mw as u128 * slack;
            Decision {
                index,
                work_us,
                energy_nj,
                met_deadline: c.max(m) <= w.deadline_us as u128,
            }
        };
        let mut b = (0..table.len()).map(eval).min_by_key(|d| {
            (
                !d.met_deadline,
                [d.work_us as u128, d.energy_nj][d.met_deadline as usize],
                d.work_us,
            )
        })?;
        if let Some(cur) = self.current.filter(|&c| c < table.len() && c != b.index) {
            let c = eval(cur);
            let k = 100 - self.hyst_pct.min(99) as u128;
            let hold = self.dwell < self.min_dwell || b.energy_nj * 100 >= c.energy_nj * k;
            b = if c.met_deadline && hold { c } else { b };
        }
        let same = self.current == Some(b.index);
        self.dwell = self.dwell.saturating_add(1) * u32::from(same) + u32::from(!same);
        self.current = Some(b.index);
        Some(b)
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 16) as u32
    }
}

fn history_from(arr: [u32; SAMPLES]) -> History {
    let mut h = History::new();
    for v in arr {
        h.record(v);
    }
    h
}

#[test]
fn typical_us_and_choose_bit_exact_parity() {
    let corners: [[u32; SAMPLES]; 16] = [
        [0; SAMPLES],
        [1; SAMPLES],
        [u32::MAX; SAMPLES],
        [0, 0, 0, 0, 0, 0, 0, u32::MAX],
        [0, 0, 0, 0, 0, 0, u32::MAX, u32::MAX],
        [0, 0, 0, 0, 0, u32::MAX, u32::MAX, u32::MAX],
        [0, 0, 0, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX],
        [0, 0, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX],
        [0, 0, 0, 0, 0, 0, u32::MAX - 1, u32::MAX],
        [0, 0, 0, 0, 0, u32::MAX - 1, u32::MAX - 1, u32::MAX],
        [100, 100, 100, 100, 100, 100, 900, 1000],
        [100, 100, 100, 100, 100, 900, 900, 1000],
        [100, 100, 100, 100, 100, 100, 1000, 1000],
        [1 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 30, 0, u32::MAX],
        [(1 << 30) - 1, (1 << 30) - 1, (1 << 30) - 1, (1 << 30) - 1, (1 << 30) - 1, (1 << 30) - 1, (1 << 30) - 1, (1 << 30) - 1],
        [118, 121, 125, 119, 122, 120, 124, 117],
    ];

    let mut t = Table::new();
    t.add(State { kind: 2, hint: 0x20, latency_us: 85 });
    t.add(State { kind: 3, hint: 0x40, latency_us: 200 });
    t.add(State { kind: 3, hint: 0x60, latency_us: 253 });
    t.add(State { kind: 3, hint: 0x70, latency_us: 0x7FFF_FFFF });
    t.add(State { kind: 3, hint: 0x80, latency_us: 0x8000_0000 });
    t.add(State { kind: 3, hint: 0x90, latency_us: u32::MAX });

    for arr in corners {
        let h = history_from(arr);
        assert_eq!(h.typical_us(), ref_typical_us_u128(&arr, SAMPLES), "corner {arr:?}");
        if arr.iter().copied().max().unwrap_or(0) <= 100_000_000 {
            assert_eq!(h.typical_us(), ref_typical_us_verbatim(&arr, SAMPLES), "verbatim corner {arr:?}");
        }
        for until in [0, 1, 169, 170, 400, 506, u32::MAX - 2, u32::MAX - 1, u32::MAX] {
            for limit in [0, 84, 85, 200, 253, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
                assert_eq!(
                    choose(&t, &h, until, limit),
                    ref_choose_u128(&t, &arr, SAMPLES, until, limit),
                    "choose mismatch corner={arr:?} until={until} limit={limit}"
                );
            }
        }
    }

    // 100,000 randomized histories spanning tight, 1-outlier, 2-outlier, multi-dup, and huge u32.
    let mut rng = Rng(0x5EED_C57A_7E12_3456);
    for case in 0..100_000u32 {
        let mut arr = [0u32; SAMPLES];
        match case % 6 {
            0 => {
                // Tight cluster around base +/- 30
                let base = rng.next_u32() % 5000;
                for x in &mut arr {
                    *x = base.saturating_add(rng.next_u32() % 45);
                }
            }
            1 => {
                // 1 outlier
                let base = rng.next_u32() % 2000;
                for x in &mut arr {
                    *x = base.saturating_add(rng.next_u32() % 25);
                }
                arr[(rng.next_u32() as usize) % SAMPLES] = base + 500 + (rng.next_u32() % 5000);
            }
            2 => {
                // 2 outliers (distinct or equal)
                let base = rng.next_u32() % 2000;
                for x in &mut arr {
                    *x = base.saturating_add(rng.next_u32() % 20);
                }
                let a = (rng.next_u32() as usize) % SAMPLES;
                let b = (a + 1 + (rng.next_u32() as usize) % (SAMPLES - 1)) % SAMPLES;
                let out1 = base + 500 + (rng.next_u32() % 5000);
                arr[a] = out1;
                arr[b] = if case % 12 == 2 { out1 } else { out1 + 1 + (rng.next_u32() % 5000) };
            }
            3 => {
                // Small alphabet with heavy ties (tests d1 >= 2 and d2 >= 2 paths)
                let vals = [0, rng.next_u32() % 200, rng.next_u32() % 2000, rng.next_u32() % 20000];
                for x in &mut arr {
                    *x = vals[(rng.next_u32() as usize) & 3];
                }
            }
            4 => {
                // Near u32::MAX boundary (tests u128 Popoviciu div_67 carry path!)
                let vals = [0u32, 1, u32::MAX - 2, u32::MAX - 1, u32::MAX];
                for x in &mut arr {
                    *x = vals[(rng.next_u32() as usize) % vals.len()];
                }
            }
            _ => {
                // Full-range random u32
                for x in &mut arr {
                    *x = rng.next_u32();
                }
            }
        }
        let h = history_from(arr);
        assert_eq!(h.typical_us(), ref_typical_us_u128(&arr, SAMPLES), "case {case} arr={arr:?}");
        if case % 6 < 4 {
            assert_eq!(h.typical_us(), ref_typical_us_verbatim(&arr, SAMPLES), "verbatim case {case} arr={arr:?}");
        }
        if case % 10 == 0 {
            let until = rng.next_u32();
            let limit = rng.next_u32();
            assert_eq!(
                choose(&t, &h, until, limit),
                ref_choose_u128(&t, &arr, SAMPLES, until, limit),
                "choose case {case}"
            );
        }
    }
}

#[test]
fn joint_governor_bit_exact_parity() {
    let mut rng = Rng(0xD7F5_607E_A110_C0DE);

    // Corner tables: empty, 1-point dead, duplicate ties, reverse-sorted, extreme u32/u64.
    let corner_tables: [&[OpPoint]; 4] = [
        &[],
        &[OpPoint { cpu_mhz: 0, gpu_mhz: 0, mem_mhz: 0, power_mw: 1 }],
        &[
            OpPoint { cpu_mhz: 2000, gpu_mhz: 1000, mem_mhz: 3200, power_mw: 10_000 },
            OpPoint { cpu_mhz: 2000, gpu_mhz: 1000, mem_mhz: 3200, power_mw: 10_000 },
            OpPoint { cpu_mhz: 0, gpu_mhz: 0, mem_mhz: 0, power_mw: 1 },
        ],
        &[
            OpPoint { cpu_mhz: u32::MAX, gpu_mhz: u32::MAX, mem_mhz: u32::MAX, power_mw: u32::MAX },
            OpPoint { cpu_mhz: 1, gpu_mhz: 0, mem_mhz: 1, power_mw: 0 },
            OpPoint { cpu_mhz: 0, gpu_mhz: 1, mem_mhz: 0, power_mw: 1 },
        ],
    ];
    let corner_workloads = [
        Workload { compute_ops: 0, mem_bytes: 0, sparsity_pct: 0, deadline_us: 0, transition_uj: 0 },
        Workload { compute_ops: 0, mem_bytes: 1, sparsity_pct: 100, deadline_us: 0, transition_uj: 1 },
        Workload { compute_ops: 1, mem_bytes: 0, sparsity_pct: 0, deadline_us: 0, transition_uj: 1 },
        Workload { compute_ops: u64::MAX, mem_bytes: u64::MAX, sparsity_pct: 0, deadline_us: u64::MAX, transition_uj: u64::MAX },
        Workload { compute_ops: u64::MAX, mem_bytes: u64::MAX, sparsity_pct: 99, deadline_us: u64::MAX, transition_uj: u64::MAX },
        Workload { compute_ops: u64::MAX, mem_bytes: 0, sparsity_pct: 255, deadline_us: 10, transition_uj: 100 },
    ];
    for &tbl in &corner_tables {
        for &idle_mw in &[0, 500, u32::MAX] {
            for &hyst in &[0, 10, 99, 255] {
                for &dwell in &[0, 2, u32::MAX] {
                    let mut fast = JointGovernor::new(idle_mw, hyst, dwell);
                    let mut slow = RefJointGovernor::new(idle_mw, hyst, dwell);
                    for &w in &corner_workloads {
                        assert_eq!(fast.select(tbl, w), slow.select(tbl, w), "corner mismatch");
                        assert_eq!(fast.current, slow.current);
                    }
                }
            }
        }
    }

    // 50,000 stateful randomized steps across random tables (including unsorted, ties, zeros).
    for trial in 0..500u32 {
        let idle_mw = if trial % 5 == 0 { rng.next_u32() } else { rng.next_u32() % 5000 };
        let hyst = (rng.next_u32() & 0xFF) as u8;
        let min_dwell = rng.next_u32() % 5;
        let mut fast = JointGovernor::new(idle_mw, hyst, min_dwell);
        let mut slow = RefJointGovernor::new(idle_mw, hyst, min_dwell);

        let len = 1 + (rng.next_u32() as usize % 8);
        let mut table = Vec::with_capacity(len);
        for _ in 0..len {
            let zero_chance = rng.next_u32() % 10 == 0;
            table.push(OpPoint {
                cpu_mhz: if zero_chance { 0 } else { rng.next_u32() % 6000 },
                gpu_mhz: if zero_chance { 0 } else { rng.next_u32() % 6000 },
                mem_mhz: if zero_chance { 0 } else { rng.next_u32() % 8000 },
                power_mw: rng.next_u32() % 100_000,
            });
        }
        // Inject exact duplicate point on every third trial to stress tie-breaking.
        if trial % 3 == 0 && len >= 2 {
            table[len - 1] = table[0];
        }

        for step in 0..100u32 {
            let w = if step % 17 == 0 {
                Workload {
                    compute_ops: rng.next_u64(),
                    mem_bytes: rng.next_u64(),
                    sparsity_pct: (rng.next_u32() & 0xFF) as u8,
                    deadline_us: rng.next_u64(),
                    transition_uj: rng.next_u64() % 1_000_000,
                }
            } else {
                Workload {
                    compute_ops: rng.next_u64() % 40_000_000,
                    mem_bytes: rng.next_u64() % 40_000_000,
                    sparsity_pct: (rng.next_u32() % 105) as u8,
                    deadline_us: rng.next_u64() % 20_000,
                    transition_uj: rng.next_u64() % 500,
                }
            };
            let sub_len = if step % 29 == 0 { 1 + (rng.next_u32() as usize % len) } else { len };
            let f = fast.select(&table[..sub_len], w);
            let s = slow.select(&table[..sub_len], w);
            assert_eq!(f, s, "mismatch trial={trial} step={step} w={w:?} table={:?}", &table[..sub_len]);
            assert_eq!(fast.current, slow.current);
        }
    }
}

#[test]
fn bench_sex_idle_release_black_box() {
    let mut t = Table::new();
    t.add(State { kind: 2, hint: 0x20, latency_us: 85 });
    t.add(State { kind: 3, hint: 0x40, latency_us: 200 });
    t.add(State { kind: 3, hint: 0x60, latency_us: 253 });

    let steady_arr = [118, 121, 125, 119, 122, 120, 124, 117];
    let out1_arr = [100, 102, 98, 101, 950, 99, 100, 103];
    let out2_arr = [100, 102, 98, 900, 950, 99, 100, 103];
    let scat_arr = [5, 900, 40, 700, 300, 1000, 15, 650];

    let h_steady = history_from(steady_arr);
    let h_out1 = history_from(out1_arr);
    let h_out2 = history_from(out2_arr);
    let h_scat = history_from(scat_arr);

    let iters = if cfg!(debug_assertions) { 20_000u64 } else { 1_000_000u64 };

    let bench_pair = |name: &str, mut f_ref: Box<dyn FnMut(u64) -> u64>, mut f_opt: Box<dyn FnMut(u64) -> u64>| {
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            acc = acc.wrapping_add(f_ref(i)).wrapping_add(f_opt(i));
        }
        black_box(acc);

        let t0 = Instant::now();
        let mut a1 = 0u64;
        for i in 0..iters {
            a1 = a1.wrapping_add(f_ref(i));
        }
        let d_ref = t0.elapsed();
        black_box(a1);

        let t1 = Instant::now();
        let mut a2 = 0u64;
        for i in 0..iters {
            a2 = a2.wrapping_add(f_opt(i));
        }
        let d_opt = t1.elapsed();
        black_box(a2);

        assert_eq!(a1, a2, "benchmark checksum mismatch on {name}");
        let ns_ref = d_ref.as_nanos() as f64 / iters as f64;
        let ns_opt = d_opt.as_nanos() as f64 / iters as f64;
        println!(
            "[sex-idle bench] {name:26}: ref={ns_ref:6.2} ns/op -> opt={ns_opt:6.2} ns/op ({:.2}x)",
            ns_ref / ns_opt.max(0.001)
        );
    };

    bench_pair(
        "typical_us(steady)",
        Box::new(move |_| ref_typical_us_verbatim(black_box(&steady_arr), SAMPLES).unwrap_or(0) as u64),
        Box::new(move |_| black_box(&h_steady).typical_us().unwrap_or(0) as u64),
    );
    bench_pair(
        "typical_us(1-outlier)",
        Box::new(move |_| ref_typical_us_verbatim(black_box(&out1_arr), SAMPLES).unwrap_or(0) as u64),
        Box::new(move |_| black_box(&h_out1).typical_us().unwrap_or(0) as u64),
    );
    bench_pair(
        "typical_us(2-outlier)",
        Box::new(move |_| ref_typical_us_verbatim(black_box(&out2_arr), SAMPLES).unwrap_or(0) as u64),
        Box::new(move |_| black_box(&h_out2).typical_us().unwrap_or(0) as u64),
    );
    bench_pair(
        "typical_us(scattered)",
        Box::new(move |_| ref_typical_us_verbatim(black_box(&scat_arr), SAMPLES).unwrap_or(0) as u64),
        Box::new(move |_| black_box(&h_scat).typical_us().unwrap_or(0) as u64),
    );
    bench_pair(
        "choose(short-timer 100us)",
        Box::new(move |_| ref_choose_verbatim(black_box(&t), black_box(&scat_arr), SAMPLES, black_box(100), black_box(500)).unwrap_or(9) as u64),
        Box::new(move |_| choose(black_box(&t), black_box(&h_scat), black_box(100), black_box(500)).unwrap_or(9) as u64),
    );

    let soc = [
        OpPoint { cpu_mhz: 800, gpu_mhz: 300, mem_mhz: 1600, power_mw: 4_000 },
        OpPoint { cpu_mhz: 1200, gpu_mhz: 500, mem_mhz: 6400, power_mw: 9_500 },
        OpPoint { cpu_mhz: 2000, gpu_mhz: 1200, mem_mhz: 3200, power_mw: 16_000 },
        OpPoint { cpu_mhz: 2800, gpu_mhz: 2200, mem_mhz: 6400, power_mw: 28_000 },
        OpPoint { cpu_mhz: 3600, gpu_mhz: 3400, mem_mhz: 6400, power_mw: 52_000 },
        OpPoint { cpu_mhz: 4200, gpu_mhz: 4200, mem_mhz: 6400, power_mw: 75_000 },
    ];
    let workloads = [
        Workload { compute_ops: 22_000_000, mem_bytes: 18_000_000, sparsity_pct: 0, deadline_us: 6_500, transition_uj: 120 },
        Workload { compute_ops: 18_000_000, mem_bytes: 28_000_000, sparsity_pct: 85, deadline_us: 5_000, transition_uj: 120 },
        Workload { compute_ops: 6_000_000, mem_bytes: 6_000_000, sparsity_pct: 25, deadline_us: 16_667, transition_uj: 120 },
        Workload { compute_ops: 20_000_000, mem_bytes: 10_000_000, sparsity_pct: 0, deadline_us: 3_000, transition_uj: 120 },
    ];
    let mut g_ref = RefJointGovernor::new(400, 4, 2);
    let mut g_opt = JointGovernor::new(400, 4, 2);
    bench_pair(
        "JointGovernor::select(6pt)",
        Box::new(move |i| {
            let mut w = workloads[(i & 3) as usize];
            w.compute_ops += (i & 15) * 1000;
            let d = g_ref.select(black_box(&soc), black_box(w)).unwrap();
            d.energy_nj as u64 ^ d.index as u64
        }),
        Box::new(move |i| {
            let mut w = workloads[(i & 3) as usize];
            w.compute_ops += (i & 15) * 1000;
            let d = g_opt.select(black_box(&soc), black_box(w)).unwrap();
            d.energy_nj as u64 ^ d.index as u64
        }),
    );
}
