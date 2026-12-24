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
    let sub = (((delta % hz) as u128 * unit as u128) / hz as u128) as u64;
    (delta / hz).saturating_mul(unit).saturating_add(sub)
}

#[repr(align(64))]
pub struct Line<const N: usize>(pub [AtomicU64; N]);

/// Cache-line split: `ro` holds read-mostly `[0:epoch, 1:anchor, 2:base, 3:hz]`,
/// `rw` holds hot RMW `[0:last_ticks, 1:armed, 2:disarmed, 3:coalesced, 4:fallback]`.
pub struct TscDeadlineState { pub ro: Line<4>, pub rw: Line<5> }

const Z: AtomicU64 = AtomicU64::new(0);

impl TscDeadlineState {
    pub const fn new() -> Self { Self { ro: Line([Z; 4]), rw: Line([Z; 5]) } }

    fn publish(&self, anchor: u64, base: u64, hz: Option<u64>) {
        self.ro.0[0].fetch_add(1, O::AcqRel);
        fence(O::Release);
        self.ro.0[1].store(anchor, O::Relaxed);
        self.ro.0[2].store(base, O::Relaxed);
        if let Some(h) = hz { self.ro.0[3].store(h, O::Release); }
        self.ro.0[0].fetch_add(1, O::Release);
    }

    pub fn init_caps(&self, has_deadline: bool, has_invariant: bool, boot_tsc: u64, tsc_hz: u64) {
        let hz = u64::from(has_deadline && has_invariant && tsc_hz >= 1_000) * tsc_hz;
        self.publish(boot_tsc, 0, Some(hz));
    }

    pub fn ticks_now(&self, now: u64, fallback_ticks: u64) -> u64 {
        if self.ro.0[3].load(O::Acquire) == 0 { self.rw.0[4].fetch_add(1, O::Relaxed); return fallback_ticks; }
        let (a, b, hz) = loop {
            let e = self.ro.0[0].load(O::Acquire);
            if e & 1 != 0 { core::hint::spin_loop(); continue; }
            let [a, b, hz] = [1, 2, 3].map(|i| self.ro.0[i].load(O::Relaxed));
            fence(O::Acquire);
            if self.ro.0[0].load(O::Relaxed) == e { break (a, b, hz); }
        };
        let c = b.saturating_add(cycles_to_unit(now.saturating_sub(a), hz, 1_000));
        let p = self.rw.0[0].load(O::Relaxed);
        (c > p).then(|| self.rw.0[0].fetch_max(c, O::AcqRel).max(c)).unwrap_or(p)
    }

    pub fn reanchor_after_s3(&self, now: u64, saved: u64) {
        let floor = self.rw.0[0].fetch_max(saved, O::AcqRel).max(saved);
        self.publish(now, floor, None);
    }

    /// Plans MSR `0x6E0`: `None` disarms (`0`), else clamps strictly to `1..=DISARM_DEADLINE - 1`.
    pub fn plan_arm(&self, now: u64, next: u64) -> Option<u64> {
        if next == DISARM_DEADLINE { self.rw.0[2].fetch_add(1, O::Relaxed); return None; }
        self.rw.0[1].fetch_add(1, O::Relaxed);
        Some(next.max(now.saturating_add(MIN_ARM_CYCLES)).clamp(1, u64::MAX - 1))
    }

    /// Arms next 1 ms tick (`force=true`) or re-arms only if disarmed (`force=false`, IPI wake).
    pub fn arm_tick(&self, armed: &AtomicU64, now: u64, force: bool) -> Option<u64> {
        let per = self.ro.0[3].load(O::Acquire) / 1_000;
        let want = per != 0 && (force || armed.load(O::Relaxed) == 0);
        want.then(|| self.plan_arm(now, now.saturating_add(per).min(u64::MAX - 1))).flatten()
    }

    /// Snaps `raw` onto a shared wake beat in `[raw, raw + slack]` without overflow or disarming.
    pub fn coalesce(&self, raw: u64, slack: u64, beat: u64) -> u64 {
        if raw == DISARM_DEADLINE || slack == 0 || beat <= 1 { return raw; }
        let hi = raw.saturating_add(slack).min(u64::MAX - 1);
        let out = (hi - hi % beat).max(raw);
        if out != raw { self.rw.0[3].fetch_add(1, O::Relaxed); }
        out
    }

    pub fn until_deadline_us(&self, now: u64, armed: u64) -> u32 {
        let (hz, d) = (self.ro.0[3].load(O::Acquire), armed.saturating_sub(now));
        let us = cycles_to_unit(d, hz, 1_000_000).min(u32::MAX as u64) as u32;
        (armed == 0).then_some(u32::MAX).unwrap_or(us)
    }
}

pub static STATE: TscDeadlineState = TscDeadlineState::new();
pub fn available() -> bool { STATE.ro.0[3].load(O::Acquire) != 0 }
pub fn coalesce_deadline(raw: u64, slack: u64, beat: u64) -> u64 { STATE.coalesce(raw, slack, beat) }
pub fn armed_count() -> u64 { STATE.rw.0[1].load(O::Relaxed) }
pub fn disarmed_count() -> u64 { STATE.rw.0[2].load(O::Relaxed) }
pub fn coalesced_count() -> u64 { STATE.rw.0[3].load(O::Relaxed) }
pub fn fallback_count() -> u64 { STATE.rw.0[4].load(O::Relaxed) }

#[cfg(test)]
#[path = "../tests/unit/tsc_deadline_rules.rs"]
mod tests;
