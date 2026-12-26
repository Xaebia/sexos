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
