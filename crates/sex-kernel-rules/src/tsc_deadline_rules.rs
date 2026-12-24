// SPDX-License-Identifier: GPL-3.0-only
//! Pure state machine and math for tickless `IA32_TSC_DEADLINE` one-shot timers and
//! coalesced wake beats. Hardware MSR/LVT/RDTSC access lives in `kernel/src/tsc_deadline.rs`.
use core::sync::atomic::{fence, AtomicU64, Ordering as O};

pub const IA32_TSC_DEADLINE_MSR: u32 = 0x6E0;
pub const LVT_MODE_TSC_DEADLINE: u32 = 0b10 << 17;
pub const MIN_ARM_CYCLES: u64 = 4_096;
pub const DISARM_DEADLINE: u64 = u64::MAX;

/// Converts a cycle delta to `unit` ticks/sec (`1_000` ms, `1_000_000` us) without overflow.
pub fn cycles_to_unit(delta: u64, hz: u64, unit: u64) -> u64 {
    if hz < 1_000 { return 0; }
    let (s, r) = (delta / hz, delta % hz);
    let sub = r.checked_mul(unit).map_or(r / (hz / unit).max(1), |v| v / hz);
    s.saturating_mul(unit).saturating_add(sub)
}

/// `[0:epoch, 1:anchor, 2:base, 3:hz, 4:last, 5:armed, 6:disarmed, 7:coalesced, 8:fallback]`
pub struct TscDeadlineState(pub [AtomicU64; 9]);

impl TscDeadlineState {
    pub const fn new() -> Self { Self([const { AtomicU64::new(0) }; 9]) }

    fn publish(&self, anchor: u64, base: u64, hz: Option<u64>) {
        self.0[0].fetch_add(1, O::AcqRel);
        self.0[1].store(anchor, O::Relaxed);
        self.0[2].store(base, O::Relaxed);
        if let Some(h) = hz { self.0[3].store(h, O::Release); }
        self.0[0].fetch_add(1, O::Release);
    }

    pub fn init_caps(&self, has_deadline: bool, has_invariant: bool, boot_tsc: u64, tsc_hz: u64) {
        let hz = if has_deadline && has_invariant && tsc_hz >= 1_000 { tsc_hz } else { 0 };
        self.publish(boot_tsc, 0, Some(hz));
    }

    pub fn ticks_now(&self, now: u64, fallback_ticks: u64) -> u64 {
        if self.0[3].load(O::Acquire) == 0 { self.0[8].fetch_add(1, O::Relaxed); return fallback_ticks; }
        let (a, b, hz) = loop {
            let e = self.0[0].load(O::Acquire);
            if e & 1 != 0 { core::hint::spin_loop(); continue; }
            let [a, b, hz] = [1, 2, 3].map(|i| self.0[i].load(O::Relaxed));
            fence(O::Acquire);
            if self.0[0].load(O::Relaxed) == e { break (a, b, hz); }
        };
        let c = b.saturating_add(cycles_to_unit(now.saturating_sub(a), hz, 1_000));
        self.0[4].fetch_max(c, O::AcqRel).max(c)
    }

    pub fn reanchor_after_s3(&self, now: u64, saved: u64) {
        let floor = self.0[4].fetch_max(saved, O::AcqRel).max(saved);
        self.publish(now, floor, None);
    }

    pub fn plan_arm(&self, now: u64, next: u64) -> Option<u64> {
        if next == DISARM_DEADLINE { self.0[6].fetch_add(1, O::Relaxed); return None; }
        self.0[5].fetch_add(1, O::Relaxed);
        Some(next.max(now.saturating_add(MIN_ARM_CYCLES)).max(1))
    }

    /// Snaps `raw` onto a shared wake beat in `[raw, raw + slack]` without overflow or disarming.
    pub fn coalesce(&self, raw: u64, slack: u64, beat: u64) -> u64 {
        if raw == DISARM_DEADLINE || slack == 0 || beat <= 1 { return raw; }
        let hi = raw.saturating_add(slack).min(DISARM_DEADLINE - 1);
        let out = (hi - hi % beat).max(raw);
        if out != raw { self.0[7].fetch_add(1, O::Relaxed); }
        out
    }

    pub fn until_deadline_us(&self, now: u64, armed: u64) -> u32 {
        if armed == 0 { u32::MAX } else {
            let hz = self.0[3].load(O::Acquire);
            cycles_to_unit(armed.saturating_sub(now), hz, 1_000_000).min(u32::MAX as u64) as u32
        }
    }
}

pub static STATE: TscDeadlineState = TscDeadlineState::new();
pub fn init_caps(d: bool, inv: bool, boot: u64, hz: u64) { STATE.init_caps(d, inv, boot, hz); }
pub fn available() -> bool { STATE.0[3].load(O::Acquire) != 0 }
pub fn coalesce_deadline(raw: u64, slack: u64, beat: u64) -> u64 { STATE.coalesce(raw, slack, beat) }
pub fn armed_count() -> u64 { STATE.0[5].load(O::Relaxed) }
pub fn disarmed_count() -> u64 { STATE.0[6].load(O::Relaxed) }
pub fn coalesced_count() -> u64 { STATE.0[7].load(O::Relaxed) }
pub fn fallback_count() -> u64 { STATE.0[8].load(O::Relaxed) }

#[cfg(test)]
#[path = "../tests/unit/tsc_deadline_rules.rs"]
mod tests;
