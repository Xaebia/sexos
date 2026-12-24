// SPDX-License-Identifier: GPL-3.0-only
//! Host unit/model tests for MW10-A tickless deep-idle `IA32_TSC_DEADLINE` wiring.
//! Compiles directly against `crates/sex-kernel-rules/src/tsc_deadline_rules.rs`
//! and mirrors the exact `plan_idle_deadline` + wake-bucket invariants in
//! `kernel/src/hal/acpi.rs` and `kernel/src/scheduler.rs`.

#[allow(dead_code)]
#[path = "../crates/sex-kernel-rules/src/tsc_deadline_rules.rs"]
mod tsc_deadline_rules;

use core::sync::atomic::{AtomicU64, Ordering};
use tsc_deadline_rules::{TscDeadlineState, DISARM_DEADLINE, MIN_ARM_CYCLES};

const MAX_IDLE_TICKS: u64 = 64;
const WAKE_BUCKET_COUNT: usize = 65;

/// Exact mirror of `kernel/src/hal/acpi.rs::plan_idle_deadline`.
fn plan_idle_deadline(now_tsc: u64, now_ticks: u64, tsc_hz: u64, next_wake: Option<u64>) -> u64 {
    let floor = MIN_ARM_CYCLES;
    let max_arm = DISARM_DEADLINE - 1;
    let cycles_per_tick = tsc_hz / 1_000;
    if cycles_per_tick == 0 {
        return now_tsc.saturating_add(floor).clamp(1, max_arm);
    }
    let max_horizon = MAX_IDLE_TICKS.checked_mul(cycles_per_tick).unwrap_or(u64::MAX).max(floor);
    let delta_cycles = match next_wake {
        Some(wake) if wake <= now_ticks => floor,
        Some(wake) => wake
            .saturating_sub(now_ticks)
            .min(MAX_IDLE_TICKS)
            .checked_mul(cycles_per_tick)
            .unwrap_or(max_horizon)
            .clamp(floor, max_horizon),
        None => max_horizon,
    };
    now_tsc.saturating_add(delta_cycles).clamp(1, max_arm)
}

/// Mirror of `kernel/src/scheduler.rs` lock-free wake-bucket tracker.
struct WakeTracker {
    buckets: [AtomicU64; WAKE_BUCKET_COUNT],
    last_poll: AtomicU64,
}

impl WakeTracker {
    const fn new() -> Self {
        Self {
            buckets: [const { AtomicU64::new(0) }; WAKE_BUCKET_COUNT],
            last_poll: AtomicU64::new(0),
        }
    }
    fn record(&self, deadline: u64) {
        self.buckets[(deadline as usize) % WAKE_BUCKET_COUNT].fetch_max(deadline, Ordering::Release);
    }
    fn mark_polled(&self, now: u64) {
        self.last_poll.fetch_max(now, Ordering::Release);
    }
    fn next_wake_tick(&self) -> Option<u64> {
        let polled = self.last_poll.load(Ordering::Acquire);
        let mut earliest: Option<u64> = None;
        for slot in &self.buckets {
            let d = slot.load(Ordering::Acquire);
            if d > polled {
                earliest = Some(earliest.map_or(d, |e| e.min(d)));
            }
        }
        earliest
    }
}

#[test]
fn past_or_zero_deadline_never_sleeps_long() {
    let tsc_hz = 2_400_000_000u64; // 2.4 GHz (2_400_000 cycles/ms)
    let now_tsc = 10_000_000_000u64;
    let now_ticks = 500u64;

    // Equal (zero delta) and past deadlines both clamp to MIN_ARM_CYCLES floor.
    for wake in [0, 1, 499, 500] {
        let dl = plan_idle_deadline(now_tsc, now_ticks, tsc_hz, Some(wake));
        assert_eq!(dl, now_tsc + MIN_ARM_CYCLES, "wake={wake} must arm immediate floor");
        let st = TscDeadlineState::new();
        st.init_caps(true, true, 0, tsc_hz);
        assert_eq!(st.plan_arm(now_tsc, dl), Some(now_tsc + MIN_ARM_CYCLES));
    }
}

#[test]
fn future_deadline_computes_exact_bounded_tsc_target() {
    let tsc_hz = 3_000_000_000u64; // 3.0 GHz -> 3_000_000 cycles/ms
    let cycles_per_tick = tsc_hz / 1_000;
    let now_tsc = 1_000_000_000u64;
    let now_ticks = 1_000u64;

    // 7 ms in the future -> exact 7 * 3_000_000 cycles.
    let dl_7ms = plan_idle_deadline(now_tsc, now_ticks, tsc_hz, Some(now_ticks + 7));
    assert_eq!(dl_7ms, now_tsc + 7 * cycles_per_tick);

    // 1 ms in the future -> exact 1 * 3_000_000 cycles.
    let dl_1ms = plan_idle_deadline(now_tsc, now_ticks, tsc_hz, Some(now_ticks + 1));
    assert_eq!(dl_1ms, now_tsc + cycles_per_tick);

    // Beyond MAX_IDLE_TICKS (e.g., 200 ms) -> clamped to MAX_IDLE_TICKS (64 ms).
    let dl_far = plan_idle_deadline(now_tsc, now_ticks, tsc_hz, Some(now_ticks + 200));
    assert_eq!(dl_far, now_tsc + MAX_IDLE_TICKS * cycles_per_tick);

    // Very low TSC frequency (1 kHz -> 1 cycle/ms) -> still respects MIN_ARM_CYCLES floor.
    let dl_low_hz = plan_idle_deadline(now_tsc, now_ticks, 1_000, Some(now_ticks + 5));
    assert_eq!(dl_low_hz, now_tsc + MIN_ARM_CYCLES);

    // Verify end-to-end with TscDeadlineState::plan_arm and until_deadline_us.
    let st = TscDeadlineState::new();
    st.init_caps(true, true, 0, tsc_hz);
    let armed = st.plan_arm(now_tsc, dl_7ms).expect("must arm");
    assert_eq!(armed, dl_7ms);
    assert_eq!(st.until_deadline_us(now_tsc, armed), 7_000);
}

#[test]
fn none_waiters_uses_safe_max_horizon() {
    let tsc_hz = 2_000_000_000u64; // 2.0 GHz -> 2_000_000 cycles/ms
    let now_tsc = 500_000_000u64;
    let now_ticks = 250u64;

    let dl = plan_idle_deadline(now_tsc, now_ticks, tsc_hz, None);
    assert_eq!(dl, now_tsc + MAX_IDLE_TICKS * (tsc_hz / 1_000));
    assert!(dl < DISARM_DEADLINE, "must never accidentally disarm MSR 0x6E0");

    let st = TscDeadlineState::new();
    st.init_caps(true, true, 0, tsc_hz);
    let armed = st.plan_arm(now_tsc, dl).expect("must arm");
    assert_eq!(st.until_deadline_us(now_tsc, armed), (MAX_IDLE_TICKS * 1_000) as u32);
}

#[test]
fn overflow_safe_tsc_arithmetic() {
    // 1. now_tsc near u64::MAX must saturate strictly below DISARM_DEADLINE (u64::MAX).
    let dl_near_max = plan_idle_deadline(u64::MAX - 10, 100, 3_000_000_000, Some(110));
    assert_eq!(dl_near_max, DISARM_DEADLINE - 1);

    // 2. Extreme tsc_hz (u64::MAX): cycles_per_tick = u64::MAX / 1000, exact for 50/64 ticks,
    //    and saturates cleanly below DISARM_DEADLINE when added to high now_tsc.
    let cpt = u64::MAX / 1_000;
    let dl_huge_hz = plan_idle_deadline(1_000, 100, u64::MAX, Some(150));
    assert_eq!(dl_huge_hz, 1_000 + 50 * cpt);
    let dl_huge_none = plan_idle_deadline(1_000, 100, u64::MAX, None);
    assert_eq!(dl_huge_none, 1_000 + MAX_IDLE_TICKS * cpt);
    let dl_huge_sat = plan_idle_deadline(u64::MAX - 1_000_000, 100, u64::MAX, None);
    assert_eq!(dl_huge_sat, DISARM_DEADLINE - 1);

    // 3. Zero / sub-kHz tsc_hz never divides by zero or returns 0.
    for hz in [0, 1, 999] {
        let dl = plan_idle_deadline(0, 100, hz, Some(110));
        assert_eq!(dl, MIN_ARM_CYCLES);
    }

    // 4. Verified against TscDeadlineState::plan_arm: never disarms on saturation.
    let st = TscDeadlineState::new();
    st.init_caps(true, true, 0, 3_000_000_000);
    assert_eq!(st.plan_arm(u64::MAX - 10, dl_near_max), Some(DISARM_DEADLINE - 1));
    assert_eq!(st.rw.0[2].load(Ordering::Relaxed), 0, "must not increment disarmed counter");
}

#[test]
fn wake_tracker_returns_earliest_unpolled_and_retires_on_poll() {
    let tracker = WakeTracker::new();
    assert_eq!(tracker.next_wake_tick(), None);

    tracker.record(120);
    tracker.record(105);
    tracker.record(164);
    assert_eq!(tracker.next_wake_tick(), Some(105));

    // Poll at 105 retires 105, leaving 120 as earliest.
    tracker.mark_polled(105);
    assert_eq!(tracker.next_wake_tick(), Some(120));

    // Poll at 120 retires 120, leaving 164.
    tracker.mark_polled(120);
    assert_eq!(tracker.next_wake_tick(), Some(164));

    // Poll at 164 retires all; None returned.
    tracker.mark_polled(164);
    assert_eq!(tracker.next_wake_tick(), None);

    // Wraparound across 65 buckets: new deadline at 105 + 65 = 170 replaces old 105.
    tracker.record(170);
    assert_eq!(tracker.next_wake_tick(), Some(170));
}
