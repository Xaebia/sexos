// SPDX-License-Identifier: GPL-3.0-only
//! Host unit/model tests for MW10-A tickless deep-idle `IA32_TSC_DEADLINE` wiring.
//! Compiles directly against `crates/sex-kernel-rules/src/tsc_deadline_rules.rs`
//! and mirrors `plan_idle_deadline`, `sync_ticks`, and the race-free
//! `NEXT_WAKE_TICK` / `RECORD_NEXT_WAKE` coordination in `kernel/src/scheduler.rs`,
//! `kernel/src/tsc_deadline.rs`, `kernel/src/program_workers.rs`, and `kernel/src/hal/acpi.rs`.

#[allow(dead_code)]
#[path = "../crates/sex-kernel-rules/src/tsc_deadline_rules.rs"]
mod tsc_deadline_rules;

use core::sync::atomic::{AtomicU64, Ordering};
use tsc_deadline_rules::{TscDeadlineState, DISARM_DEADLINE, MIN_ARM_CYCLES};

const MAX_IDLE_TICKS: u64 = 64;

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

/// Mirror of `kernel/src/tsc_deadline.rs::sync_ticks`.
fn sync_ticks(state: &TscDeadlineState, ticks: &AtomicU64, now_tsc: u64) -> u64 {
    let cur = ticks.load(Ordering::Relaxed);
    if state.ro.0[3].load(Ordering::Acquire) == 0 {
        return cur;
    }
    let t = state.ticks_now(now_tsc, cur);
    if t > cur { ticks.fetch_max(t, Ordering::Relaxed).max(t) } else { cur }
}

/// Mirror of `kernel/src/scheduler.rs` `NEXT_WAKE_TICK` / `RECORD_NEXT_WAKE` + cross-core kick.
struct WakeCoord {
    next_wake: AtomicU64,
    record_next_wake: AtomicU64,
    guest_core: u32,
    tsc_available: bool,
}

impl WakeCoord {
    const fn new(guest_core: u32, tsc_available: bool) -> Self {
        Self {
            next_wake: AtomicU64::new(u64::MAX),
            record_next_wake: AtomicU64::new(u64::MAX),
            guest_core,
            tsc_available,
        }
    }

    /// Returns `Some(target_core)` when a cross-core wake IPI must be sent.
    fn record_wake_tick(&self, here: u32, deadline: u64, is_record: bool) -> Option<u32> {
        let slot = if is_record { &self.record_next_wake } else { &self.next_wake };
        if deadline < slot.fetch_min(deadline, Ordering::AcqRel) && self.tsc_available {
            let target = if is_record { self.guest_core } else { 0 };
            if target != here {
                return Some(target);
            }
        }
        None
    }

    /// Swap-before-scan poll on Core 0: resets `next_wake` to `u64::MAX` before
    /// scanning and re-inserts all still-armed deadlines (`> now`).
    fn poll_core0(&self, now: u64, armed_hints: &[u64]) {
        self.next_wake.swap(u64::MAX, Ordering::AcqRel);
        for &h in armed_hints {
            if h > now {
                self.next_wake.fetch_min(h, Ordering::AcqRel);
            }
        }
    }

    fn next_wake_tick(&self, core: usize, global_ticks: u64) -> Option<u64> {
        let mut best = if core == 0 { self.next_wake.load(Ordering::Acquire) } else { u64::MAX };
        if core as u32 == self.guest_core {
            let r = self.record_next_wake.load(Ordering::Acquire);
            if r != u64::MAX {
                if r <= global_ticks {
                    let _ = self.record_next_wake.compare_exchange(
                        r, u64::MAX, Ordering::AcqRel, Ordering::Acquire,
                    );
                }
                best = best.min(r);
            }
        }
        (best != u64::MAX).then_some(best)
    }
}

#[test]
fn past_or_zero_deadline_never_sleeps_long() {
    let tsc_hz = 2_400_000_000u64;
    let now_tsc = 10_000_000_000u64;
    let now_ticks = 500u64;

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
    let tsc_hz = 3_000_000_000u64;
    let cycles_per_tick = tsc_hz / 1_000;
    let now_tsc = 1_000_000_000u64;
    let now_ticks = 1_000u64;

    let dl_7ms = plan_idle_deadline(now_tsc, now_ticks, tsc_hz, Some(now_ticks + 7));
    assert_eq!(dl_7ms, now_tsc + 7 * cycles_per_tick);

    let dl_1ms = plan_idle_deadline(now_tsc, now_ticks, tsc_hz, Some(now_ticks + 1));
    assert_eq!(dl_1ms, now_tsc + cycles_per_tick);

    let dl_far = plan_idle_deadline(now_tsc, now_ticks, tsc_hz, Some(now_ticks + 200));
    assert_eq!(dl_far, now_tsc + MAX_IDLE_TICKS * cycles_per_tick);

    let dl_low_hz = plan_idle_deadline(now_tsc, now_ticks, 1_000, Some(now_ticks + 5));
    assert_eq!(dl_low_hz, now_tsc + MIN_ARM_CYCLES);

    let st = TscDeadlineState::new();
    st.init_caps(true, true, 0, tsc_hz);
    let armed = st.plan_arm(now_tsc, dl_7ms).expect("must arm");
    assert_eq!(armed, dl_7ms);
    assert_eq!(st.until_deadline_us(now_tsc, armed), 7_000);
}

#[test]
fn none_waiters_uses_safe_max_horizon() {
    let tsc_hz = 2_000_000_000u64;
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
    let dl_near_max = plan_idle_deadline(u64::MAX - 10, 100, 3_000_000_000, Some(110));
    assert_eq!(dl_near_max, DISARM_DEADLINE - 1);

    let cpt = u64::MAX / 1_000;
    let dl_huge_hz = plan_idle_deadline(1_000, 100, u64::MAX, Some(150));
    assert_eq!(dl_huge_hz, 1_000 + 50 * cpt);
    let dl_huge_none = plan_idle_deadline(1_000, 100, u64::MAX, None);
    assert_eq!(dl_huge_none, 1_000 + MAX_IDLE_TICKS * cpt);
    let dl_huge_sat = plan_idle_deadline(u64::MAX - 1_000_000, 100, u64::MAX, None);
    assert_eq!(dl_huge_sat, DISARM_DEADLINE - 1);

    for hz in [0, 1, 999] {
        let dl = plan_idle_deadline(0, 100, hz, Some(110));
        assert_eq!(dl, MIN_ARM_CYCLES);
    }

    let st = TscDeadlineState::new();
    st.init_caps(true, true, 0, 3_000_000_000);
    assert_eq!(st.plan_arm(u64::MAX - 10, dl_near_max), Some(DISARM_DEADLINE - 1));
    assert_eq!(st.rw.0[2].load(Ordering::Relaxed), 0, "must not increment disarmed counter");
}

#[test]
fn sync_ticks_is_monotonic_and_prevents_stale_tick_expiry() {
    let tsc_hz = 2_000_000_000u64; // 2_000_000 cycles/ms
    let cpt = tsc_hz / 1_000;
    let st = TscDeadlineState::new();
    let ticks = AtomicU64::new(100);

    // Before init_caps (fallback mode), sync_ticks returns existing TICKS unchanged.
    assert_eq!(sync_ticks(&st, &ticks, 500 * cpt), 100);

    // Enable TSC deadline anchored at TSC=0; 50 ms of tickless sleep elapsed -> TICKS advances to 150.
    st.init_caps(true, true, 0, tsc_hz);
    ticks.store(100, Ordering::Relaxed);
    assert_eq!(sync_ticks(&st, &ticks, 150 * cpt), 150);
    assert_eq!(ticks.load(Ordering::Relaxed), 150);

    // Earlier TSC observation never regresses TICKS (monotonicity).
    assert_eq!(sync_ticks(&st, &ticks, 120 * cpt), 150);
    assert_eq!(ticks.load(Ordering::Relaxed), 150);

    // Higher external TICKS is preserved and never regressed.
    ticks.store(200, Ordering::Relaxed);
    assert_eq!(sync_ticks(&st, &ticks, 180 * cpt), 200);
}

#[test]
fn next_wake_swap_before_scan_preserves_concurrent_arms_and_no_modulo_collision() {
    let coord = WakeCoord::new(1, true);
    assert_eq!(coord.next_wake_tick(0, 100), None);

    // Two deadlines separated by 65 ticks (would collide in a 65-bucket array) both survive.
    coord.record_wake_tick(0, 105, false);
    coord.record_wake_tick(0, 170, false);
    assert_eq!(coord.next_wake_tick(0, 100), Some(105));

    // Poll at 105 retires 105 and re-inserts still-armed 170.
    coord.poll_core0(105, &[170]);
    assert_eq!(coord.next_wake_tick(0, 105), Some(170));

    // Simulate concurrent arm of deadline == now (105) arriving AFTER swap(u64::MAX):
    // swap-before-scan guarantees it is never lost.
    coord.next_wake.swap(u64::MAX, Ordering::AcqRel);
    coord.record_wake_tick(2, 105, false);
    assert_eq!(coord.next_wake_tick(0, 105), Some(105));

    // Empty poll retires everything cleanly to None.
    coord.poll_core0(200, &[]);
    assert_eq!(coord.next_wake_tick(0, 200), None);
}

#[test]
fn core0_and_guest_core_are_isolated_and_up_merges_both() {
    // SMP: core 0 = timekeeper, core 1 = guest_core, core 2 = AP.
    let smp = WakeCoord::new(1, true);
    smp.record_wake_tick(0, 120, false);
    smp.record_wake_tick(1, 108, true);

    assert_eq!(smp.next_wake_tick(0, 100), Some(120));
    assert_eq!(smp.next_wake_tick(1, 100), Some(108));
    assert_eq!(smp.next_wake_tick(2, 100), None);

    // Once global_ticks reaches 108, guest_core sees 108 once (triggering immediate poll)
    // and atomically clears RECORD_NEXT_WAKE so it never spins forever.
    assert_eq!(smp.next_wake_tick(1, 108), Some(108));
    assert_eq!(smp.next_wake_tick(1, 108), None);

    // UP (guest_core == 0): core 0 sees the minimum across both slots.
    let up = WakeCoord::new(0, true);
    up.record_wake_tick(0, 130, false);
    up.record_wake_tick(0, 112, true);
    assert_eq!(up.next_wake_tick(0, 100), Some(112));
}

#[test]
fn cross_core_kick_fires_only_on_earlier_remote_arm_when_tsc_available() {
    let coord = WakeCoord::new(3, true);

    // Remote core 2 arms 120 for core 0 (< u64::MAX) -> kicks core 0.
    assert_eq!(coord.record_wake_tick(2, 120, false), Some(0));
    // Remote core 2 arms later deadline 130 (>= 120) -> no redundant IPI.
    assert_eq!(coord.record_wake_tick(2, 130, false), None);
    // Remote core 2 arms earlier deadline 110 (< 120) -> kicks core 0.
    assert_eq!(coord.record_wake_tick(2, 110, false), Some(0));
    // Local core 0 arms earlier deadline 105 -> no self-IPI.
    assert_eq!(coord.record_wake_tick(0, 105, false), None);

    // Record armed on core 0 for guest_core 3 -> kicks core 3.
    assert_eq!(coord.record_wake_tick(0, 115, true), Some(3));
    // Record armed on guest_core 3 itself -> no self-IPI.
    assert_eq!(coord.record_wake_tick(3, 109, true), None);

    // When TSC-deadline is unavailable (periodic fallback), never kicks.
    let no_tsc = WakeCoord::new(3, false);
    assert_eq!(no_tsc.record_wake_tick(2, 110, false), None);
    assert_eq!(no_tsc.record_wake_tick(0, 115, true), None);
}
