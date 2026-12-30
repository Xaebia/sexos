// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Which C-state an idle core enters (the kernel's mechanism is MONITOR/MWAIT).
//!
//! The ACPI service hands the kernel the processor's `_CST` states that MWAIT enters
//! ([`Table::add`]). Each time a core goes idle the kernel asks [`choose`] with the time
//! until its next timer event and the core's [`History`] of how long recent idle
//! periods really lasted. A deep state saves power only when the core stays in it long
//! enough to pay for getting in and out (its target residency, here twice the exit
//! latency as ACPI idle drivers assume), so the choice is the deepest state whose
//! residency fits the predicted idle time and whose exit latency fits the limit.
//!
//! The prediction is the time to the next event, shortened by the typical recent idle
//! length when recent periods agree (Linux's menu governor finds that "typical
//! interval" the same way: drop the longest sample until the rest are close together).
//! An interrupt that is not a timer (a disk, the network, an IPI) is what ends idle
//! early, and that history is the only warning of it.
#![no_std]
#![forbid(unsafe_code)]

pub mod joint_governor;

/// States kept, deepest last. C1 (HLT) is not in the table; it is the default.
pub const MAX: usize = 6;
/// Samples of history per core.
pub const SAMPLES: usize = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    /// ACPI C-state type (2, 3; deeper `_CST` entries reuse 3).
    pub kind: u8,
    /// EAX for MWAIT (the C-state and sub-state).
    pub hint: u32,
    /// Worst-case exit latency, microseconds.
    pub latency_us: u32,
}
impl State {
    /// Minimum stay for the state to save energy.
    pub fn residency_us(&self) -> u32 { self.latency_us.saturating_mul(2) }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Table { states: [State; MAX], n: usize }

impl Table {
    pub const fn new() -> Table { Table { states: [State { kind: 0, hint: 0, latency_us: 0 }; MAX], n: 0 } }
    /// Adds a state, keeping the table ordered by exit latency. Refuses duplicates (same
    /// hint), C1, hints MWAIT cannot take, and a full table. Returns whether it was added.
    pub fn add(&mut self, s: State) -> bool {
        if s.kind < 2 || s.hint > 0xFF || self.n == MAX || self.states[..self.n].iter().any(|t| t.hint == s.hint) { return false; }
        let at = self.states[..self.n].iter().position(|t| t.latency_us > s.latency_us).unwrap_or(self.n);
        self.states.copy_within(at..self.n, at + 1);
        self.states[at] = s;
        self.n += 1;
        true
    }
    pub fn states(&self) -> &[State] { &self.states[..self.n] }
    pub fn len(&self) -> usize { self.n }
    pub fn is_empty(&self) -> bool { self.n == 0 }
}

/// How long one core's recent idle periods lasted.
#[derive(Clone, Copy, Debug, Default)]
pub struct History { us: [u32; SAMPLES], at: usize, filled: usize }

impl History {
    pub const fn new() -> History { History { us: [0; SAMPLES], at: 0, filled: 0 } }
    pub fn record(&mut self, us: u32) {
        self.us[self.at] = us;
        self.at = (self.at + 1) % SAMPLES;
        self.filled = (self.filled + 1).min(SAMPLES);
    }
    /// The typical recent idle length, when the samples agree; None otherwise.
    pub fn typical_us(&self) -> Option<u32> {
        if self.filled < SAMPLES {
            return None;
        }
        // Pass 0 (all 8 samples): pairwise tree reduction breaks serial add/mul chains
        // and uses pure u64 squares whenever max1 < 2^30 (~17.9 min).
        let v = self.us.map(|x| x as u64);
        let mut sum = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
        let max1 = self.us[0]
            .max(self.us[1])
            .max(self.us[2].max(self.us[3]))
            .max(self.us[4].max(self.us[5]).max(self.us[6].max(self.us[7])));
        let mut sum_sq: u128 = if max1 < (1 << 30) {
            (((v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]))
                + ((v[4] * v[4] + v[5] * v[5]) + (v[6] * v[6] + v[7] * v[7]))) as u128
        } else {
            v.iter().map(|&x| (x * x) as u128).sum()
        };
        if let Some(avg) = check_spread::<8>(sum, sum_sq) {
            return Some(avg);
        }
        // Pass 1: branchless count of max1 and second-highest value max2.
        let (mut d1, mut max2) = (0u32, 0u32);
        for &x in &self.us {
            let eq = x == max1;
            d1 += u32::from(eq);
            max2 = max2.max(if eq { 0 } else { x });
        }
        let m1 = max1 as u64;
        if d1 == 1 {
            sum -= m1;
            sum_sq -= (m1 * m1) as u128;
            if let Some(avg) = check_spread::<7>(sum, sum_sq) {
                return Some(avg);
            }
            if self.us.iter().filter(|&&x| x == max2).count() != 1 {
                return None;
            }
            let m2 = max2 as u64;
            return check_spread::<6>(sum - m2, sum_sq - (m2 * m2) as u128);
        } else if d1 == 2 {
            return check_spread::<6>(sum - 2 * m1, sum_sq - 2 * (m1 * m1) as u128);
        }
        None
    }
}

#[inline(always)]
fn check_spread<const N: u64>(sum: u64, sum_sq: u128) -> Option<u32> {
    let avg = sum / N;
    let a = avg as u128;
    let vn = sum_sq - a * (2 * sum as u128 - N as u128 * a);
    // Exact division for N in {6, 7, 8} and vn < 2 * 2^64 (Popoviciu bound) without __udivti3.
    let var = if N == 8 {
        (vn >> 3) as u64
    } else if vn <= u64::MAX as u128 {
        vn as u64 / N
    } else {
        let lo = vn as u64;
        let (q64, carry) = if N == 7 { (2_635_249_153_387_078_802, 5) } else { (3_074_457_345_618_258_602, 2) };
        q64 + lo / N + u64::from(lo % N >= carry)
    };
    // Close together: spread under 20 us, or a standard deviation under a sixth of the mean.
    if var <= 400 || (avg * avg) as u128 > 36 * var as u128 { Some(avg as u32) } else { None }
}

/// The index into `t.states()` of the state to enter, or None for C1 (HLT).
/// `until_event_us`: time to the next timer event; `limit_us`: the longest exit latency allowed.
pub fn choose(t: &Table, h: &History, until_event_us: u32, limit_us: u32) -> Option<usize> {
    if t.n == 0 {
        return None;
    }
    let cap_from = |p: u32| (if p == u32::MAX { u32::MAX } else { p >> 1 }).min(limit_us);
    let upper_cap = cap_from(until_event_us);
    if t.states[0].latency_us > upper_cap {
        return None;
    }
    let cap = match h.typical_us() {
        Some(typ) if typ < until_event_us => cap_from(typ),
        _ => upper_cap,
    };
    let mut count = 0usize;
    for s in &t.states[..t.n] {
        count += usize::from(s.latency_us <= cap);
    }
    count.checked_sub(1)
}
