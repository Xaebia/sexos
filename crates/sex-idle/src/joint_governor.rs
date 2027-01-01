// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Thermodynamic FUSE + SparseDVFS Joint Energy-Per-Op Governor.
//!
//! Evaluates discrete `(cpu_mhz, gpu_mhz, mem_mhz, power_mw)` operating points
//! against `(compute_ops, mem_bytes, sparsity_pct, deadline_us, transition_uj)`
//! using pure integer arithmetic (`u64`/`u128`, no floats, no alloc, panic-free).
//! Minimizes `E = P_active * t_work + E_transition + P_idle * t_slack` (in nJ).

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpPoint {
    pub cpu_mhz: u32,
    pub gpu_mhz: u32,
    pub mem_mhz: u32,
    pub power_mw: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Workload {
    pub compute_ops: u64,
    pub mem_bytes: u64,
    pub sparsity_pct: u8,
    pub deadline_us: u64,
    pub transition_uj: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub index: usize,
    pub work_us: u64,
    pub energy_nj: u128,
    pub met_deadline: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JointGovernor {
    idle_mw: u32,
    hyst_pct: u8,
    min_dwell: u32,
    pub current: Option<usize>,
    dwell: u32,
}

impl JointGovernor {
    pub const fn new(idle_mw: u32, hyst_pct: u8, min_dwell: u32) -> Self {
        Self {
            idle_mw,
            hyst_pct,
            min_dwell,
            current: None,
            dwell: 0,
        }
    }

    /// Selects the Pareto-optimal operating point, or the fastest fallback if none
    /// meets `w.deadline_us`. Returns `None` only when `table` is empty.
    pub fn select(&mut self, table: &[OpPoint], w: Workload) -> Option<Decision> {
        let keep = (100 - w.sparsity_pct.min(100)) as u64;
        let eff = match keep {
            0 => 0,
            100 => w.compute_ops,
            _ => (w.compute_ops / 100) * keep + ((w.compute_ops % 100) * keep + 99) / 100,
        };
        let (trans_nj, dl, dl128, cur_idx) =
            (w.transition_uj as u128 * 1000, w.deadline_us, w.deadline_us as u128, self.current);
        let (mut best, mut cur_dec): (Option<Decision>, Option<Decision>) = (None, None);
        // Walk from the back so fastest operating points establish `met_deadline` first and
        // slower points that miss the deadline are skipped without division; `<=` preserves
        // lowest-index tie-breaking.
        for (index, &op) in table.iter().enumerate().rev() {
            let (comp_mhz, mem_mhz) = (op.cpu_mhz as u64 + op.gpu_mhz as u64, op.mem_mhz as u64);
            let dead = (eff > 0 && comp_mhz == 0) || (w.mem_bytes > 0 && mem_mhz == 0);
            if best.is_some_and(|b| b.met_deadline)
                && (dead
                    || eff as u128 > comp_mhz as u128 * dl128
                    || w.mem_bytes as u128 > mem_mhz as u128 * dl128)
            {
                continue;
            }
            let work_us = if dead {
                u64::MAX
            } else if eff > 0
                && eff as u128 * mem_mhz as u128 >= w.mem_bytes as u128 * comp_mhz as u128
            {
                eff.div_ceil(comp_mhz)
            } else if w.mem_bytes > 0 {
                w.mem_bytes.div_ceil(mem_mhz)
            } else {
                0
            };
            let met = !dead && work_us <= dl;
            let is_cur = cur_idx == Some(index);
            let energy_nj = op.power_mw as u128 * work_us as u128
                + if is_cur { 0 } else { trans_nj }
                + self.idle_mw as u128 * dl.saturating_sub(work_us) as u128;
            let d = Decision { index, work_us, energy_nj, met_deadline: met };
            if is_cur && met {
                cur_dec = Some(d);
            }
            let better = match best {
                None => true,
                Some(b) if b.met_deadline => {
                    met && (energy_nj < b.energy_nj || (energy_nj == b.energy_nj && work_us <= b.work_us))
                }
                Some(b) => met || work_us <= b.work_us,
            };
            if better {
                best = Some(d);
            }
        }
        let mut b = best?;
        if let Some(c) = cur_dec.filter(|c| c.index != b.index) {
            let k = 100 - self.hyst_pct.min(99) as u128;
            if self.dwell < self.min_dwell || b.energy_nj * 100 >= c.energy_nj * k {
                b = c;
            }
        }
        self.dwell = if cur_idx == Some(b.index) { self.dwell.saturating_add(1) } else { 1 };
        self.current = Some(b.index);
        Some(b)
    }
}
