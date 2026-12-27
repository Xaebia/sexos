// SPDX-License-Identifier: GPL-3.0-only
//! Host property and unit tests for `crates/sex-kernel-rules/src/tsc_deadline_rules.rs`.
use super::*;
use core::sync::atomic::Ordering;

fn is_avail(s: &TscDeadlineState) -> bool { s.ro.0[3].load(Ordering::Acquire) != 0 }

#[test]
fn cache_line_separation_eliminates_ro_rw_false_sharing() {
    assert_eq!(core::mem::align_of::<Line<4>>(), 64);
    assert_eq!(core::mem::align_of::<Line<5>>(), 64);
    assert!(core::mem::offset_of!(TscDeadlineState, rw) >= 64);
}

#[test]
fn capability_gate_requires_all_three_invariants() {
    let s = TscDeadlineState::new();
    assert!(!is_avail(&s));

    s.init_caps(false, true, 1_000, 2_400_000_000);
    assert!(!is_avail(&s), "missing TSC_DEADLINE must stay unavailable");

    s.init_caps(true, false, 1_000, 2_400_000_000);
    assert!(!is_avail(&s), "non-invariant TSC must stay unavailable");

    s.init_caps(true, true, 1_000, 0);
    assert!(!is_avail(&s), "zero tsc_hz must stay unavailable");

    s.init_caps(true, true, 1_000, 999);
    assert!(!is_avail(&s), "sub-kHz tsc_hz must stay unavailable");

    s.init_caps(true, true, 1_000, 2_304_000_000);
    assert!(is_avail(&s));
    assert_eq!(s.ro.0[3].load(Ordering::Acquire) / 1_000, 2_304_000);
}

#[test]
fn fallback_path_returns_atomic_ticks_and_counts() {
    let s = TscDeadlineState::new();
    assert_eq!(s.ticks_now(9_999_999, 42), 42);
    assert_eq!(s.ticks_now(10_000_000, 43), 43);
    assert_eq!(s.rw.0[4].load(Ordering::Relaxed), 2);
}

#[test]
fn ticks_now_is_monotonic_and_accurate_across_huge_uptime() {
    let s = TscDeadlineState::new();
    let hz = 2_304_000_000u64; // Tiger Lake-H x17 R1 (38.4 MHz * 60)
    let boot = 500_000_000u64;
    s.init_caps(true, true, boot, hz);

    assert_eq!(s.ticks_now(boot, 999), 0);
    assert_eq!(s.ticks_now(boot + hz / 1_000, 0), 1);
    assert_eq!(s.ticks_now(boot + hz, 0), 1_000);
    // 100 days of continuous uptime: would overflow naive (delta * 1000) / hz!
    let hundred_days_cycles = hz.saturating_mul(86_400 * 100);
    assert_eq!(s.ticks_now(boot + hundred_days_cycles, 0), 86_400_000 * 100);

    // Slight cross-core TSC skew backwards must NEVER regress ticks.
    let high = s.ticks_now(boot + hundred_days_cycles, 0);
    assert_eq!(s.ticks_now(boot + hundred_days_cycles - 10_000_000, 0), high);
    assert_eq!(s.ticks_now(0, 0), high);
    assert_eq!(s.rw.0[4].load(Ordering::Relaxed), 0);
}

#[test]
fn s3_resume_with_tsc_reset_to_zero_preserves_monotonicity() {
    let s = TscDeadlineState::new();
    let hz = 2_500_000_000u64;
    s.init_caps(true, true, 10_000_000_000, hz);

    // Advance 60 seconds before suspend.
    let pre_s3 = s.ticks_now(10_000_000_000 + 60 * hz, 0);
    assert_eq!(pre_s3, 60_000);

    // Hardware resets TSC to 0 across S3. Even a read BEFORE reanchor never goes backwards.
    assert_eq!(s.ticks_now(0, 0), 60_000);

    // Re-anchor at now_tsc = 0 (or small post-BIOS TSC) with saved_ticks = 60_000.
    s.reanchor_after_s3(0, pre_s3);
    assert_eq!(s.ticks_now(0, 0), 60_000);
    assert_eq!(s.ticks_now(hz / 2, 0), 60_500);
    assert_eq!(s.ticks_now(10 * hz, 0), 70_000);

    // Re-anchor with stale saved_ticks < last_ticks must STILL not regress.
    s.reanchor_after_s3(500, 1_000);
    assert_eq!(s.ticks_now(500, 0), 70_000);
    assert_eq!(s.ticks_now(500 + hz, 0), 71_000);

    // Re-anchor with advanced saved_ticks (e.g. RTC sleep duration added) advances cleanly.
    s.reanchor_after_s3(123, 120_000);
    assert_eq!(s.ticks_now(123, 0), 120_000);
    assert_eq!(s.ticks_now(123 + hz / 1_000, 0), 120_001);
}

#[test]
fn plan_arm_never_loses_wake_and_handles_disarm_past_and_wrap() {
    let s = TscDeadlineState::new();
    s.init_caps(true, true, 0, 2_000_000_000);

    // u64::MAX disarms cleanly (returns None -> write 0 to MSR 0x6E0).
    assert_eq!(s.plan_arm(1_000_000, DISARM_DEADLINE), None);
    assert_eq!(s.rw.0[2].load(Ordering::Relaxed), 1);

    // Past deadline (deadline <= now) clamps to now + MIN_ARM_CYCLES, never 0.
    assert_eq!(s.plan_arm(1_000_000, 500_000), Some(1_000_000 + MIN_ARM_CYCLES));
    assert_eq!(s.plan_arm(1_000_000, 1_000_000), Some(1_000_000 + MIN_ARM_CYCLES));
    assert_eq!(s.plan_arm(1_000_000, 0), Some(1_000_000 + MIN_ARM_CYCLES));
    assert_eq!(s.plan_arm(0, 0), Some(MIN_ARM_CYCLES));

    // Near-future deadline inside MIN_ARM_CYCLES clamps up to floor.
    assert_eq!(s.plan_arm(1_000_000, 1_000_000 + MIN_ARM_CYCLES - 1), Some(1_000_000 + MIN_ARM_CYCLES));

    // Far-future deadline passes through untouched.
    assert_eq!(s.plan_arm(1_000_000, 5_000_000), Some(5_000_000));

    // Near u64::MAX wrap: strictly clamped to 1..=DISARM_DEADLINE - 1 (never 0, never u64::MAX!).
    for &(now, next) in &[(u64::MAX - 10, u64::MAX - 5), (u64::MAX, u64::MAX - 1), (u64::MAX, 0)] {
        let target = s.plan_arm(now, next).unwrap();
        assert!(target != 0 && target != DISARM_DEADLINE, "now={now} next={next} target={target}");
        assert_eq!(target, DISARM_DEADLINE - 1);
    }
    assert_eq!(s.rw.0[1].load(Ordering::Relaxed), 9);
}

#[test]
fn disarm_then_ipi_wake_ensure_armed_restores_preemption_tick() {
    let s = TscDeadlineState::new();
    let armed_slot = AtomicU64::new(0);

    // Unavailable state: ensure_armed (force=false) and arm_next_tick (force=true) are no-ops.
    assert_eq!(s.arm_tick(&armed_slot, 1_000_000, false), None);
    assert_eq!(s.arm_tick(&armed_slot, 1_000_000, true), None);

    let hz = 2_000_000_000u64; // 2_000_000 cycles/ms
    s.init_caps(true, true, 0, hz);

    // Disarm core before deep idle (ARMED slot becomes 0).
    assert_eq!(s.plan_arm(1_000_000, DISARM_DEADLINE), None);
    armed_slot.store(0, Ordering::Relaxed);

    // IPI wakes disarmed core at t = 5_000_000 -> ensure_armed MUST re-arm next 1 ms tick!
    let rearmed = s.arm_tick(&armed_slot, 5_000_000, false).expect("disarmed core must re-arm on IPI wake");
    assert_eq!(rearmed, 5_000_000 + 2_000_000);
    assert!(rearmed != 0 && rearmed != DISARM_DEADLINE);
    armed_slot.store(rearmed, Ordering::Relaxed);

    // Subsequent IPI on already-armed core is a zero-MSR-write no-op; forced tick re-arms.
    assert_eq!(s.arm_tick(&armed_slot, 5_100_000, false), None);
    assert_eq!(s.arm_tick(&armed_slot, 5_100_000, true), Some(5_100_000 + 2_000_000));
    assert_eq!(s.rw.0[1].load(Ordering::Relaxed), 2);
    assert_eq!(s.rw.0[2].load(Ordering::Relaxed), 1);
}

#[test]
fn coalesce_deadline_snaps_sleepers_onto_shared_beat() {
    let s = TscDeadlineState::new();
    let beat = 10_000_000u64; // ~4 ms beat at 2.5 GHz
    // Three sleepers with overlapping slack windows snap to the exact same beat (20_000_000).
    assert_eq!(s.coalesce(11_000_000, 10_000_000, beat), 20_000_000);
    assert_eq!(s.coalesce(14_500_000, 7_000_000, beat), 20_000_000);
    assert_eq!(s.coalesce(19_900_000, 500_000, beat), 20_000_000);

    // No beat inside [raw, raw + slack] -> returns raw unchanged (never wakes early!).
    assert_eq!(s.coalesce(12_000_000, 3_000_000, beat), 12_000_000);

    // Zero slack or trivial beat -> exact raw deadline.
    assert_eq!(s.coalesce(12_345_678, 0, beat), 12_345_678);
    assert_eq!(s.coalesce(12_345_678, 9_000_000, 0), 12_345_678);
    assert_eq!(s.coalesce(12_345_678, 9_000_000, 1), 12_345_678);

    // Disarm sentinel passes through untouched.
    assert_eq!(s.coalesce(DISARM_DEADLINE, 10_000, beat), DISARM_DEADLINE);

    // Telemetry counts only actual coalesced shifts (the 3 snapped sleepers above).
    assert_eq!(s.coalesce(20_000_000, 1_000_000, beat), 20_000_000); // already on beat
    assert_eq!(s.rw.0[3].load(Ordering::Relaxed), 3);
}

#[test]
fn coalesce_deadline_property_invariants_and_overflow_safety() {
    let s = TscDeadlineState::new();
    let raws = [
        0u64, 1, 7, 999, 1_000, 1_001, 12_345_678,
        u64::MAX - 1_000, u64::MAX - 10, u64::MAX - 2, u64::MAX - 1, u64::MAX,
    ];
    let slacks = [0u64, 1, 5, 50, 500, 10_000, u64::MAX / 2, u64::MAX];
    let beats = [0u64, 1, 2, 3, 10, 64, 1_000, 10_000, u64::MAX - 1, u64::MAX];

    for &raw in &raws {
        for &slack in &slacks {
            for &beat in &beats {
                let got = s.coalesce(raw, slack, beat);
                if raw == DISARM_DEADLINE {
                    assert_eq!(got, DISARM_DEADLINE);
                    continue;
                }
                // Never turns a real deadline into the disarm sentinel!
                assert_ne!(got, DISARM_DEADLINE, "raw={raw} slack={slack} beat={beat}");
                // Never wakes early!
                assert!(got >= raw, "early wake: got={got} < raw={raw} slack={slack} beat={beat}");
                // Never exceeds raw + slack!
                let hi = raw.saturating_add(slack);
                assert!(got <= hi, "late wake: got={got} > hi={hi} raw={raw} slack={slack} beat={beat}");
                // If shifted, MUST land on an exact multiple of beat!
                if got != raw {
                    assert!(beat > 1 && got % beat == 0, "off-beat shift: got={got} beat={beat}");
                }
            }
        }
    }
}

#[test]
fn until_deadline_us_handles_armed_past_and_disarmed() {
    let s = TscDeadlineState::new();
    let hz = 2_000_000_000u64;
    s.init_caps(true, true, 0, hz);

    assert_eq!(s.until_deadline_us(100, 0), u32::MAX); // disarmed -> unbounded idle
    assert_eq!(s.until_deadline_us(1_000_000, 1_000_000 + 2_000_000), 1_000); // 1 ms
    assert_eq!(s.until_deadline_us(1_000_000, 1_000_000 + 500_000), 250); // 250 us
    assert_eq!(s.until_deadline_us(2_000_000, 1_000_000), 0); // already due
    assert_eq!(s.until_deadline_us(0, u64::MAX), u32::MAX); // clamps cleanly
}

#[test]
fn cycles_to_ms_and_us_extreme_hz_never_panic() {
    assert_eq!(cycles_to_unit(u64::MAX, 0, 1_000), 0);
    assert_eq!(cycles_to_unit(u64::MAX, u64::MAX, 1_000), 1_000);
    assert_eq!(cycles_to_unit(u64::MAX, 1_000, 1_000), u64::MAX);
    assert_eq!(cycles_to_unit(u64::MAX, 0, 1_000_000), 0);
    assert_eq!(cycles_to_unit(u64::MAX, u64::MAX, 1_000_000), 1_000_000);
    assert_eq!(cycles_to_unit(u64::MAX, 1_000, 1_000_000).min(u32::MAX as u64) as u32, u32::MAX);
}

#[test]
fn concurrent_bsp_publish_and_s3_reanchor_are_race_free() {
    use std::sync::Arc;
    use std::thread;

    let state = Arc::new(TscDeadlineState::new());
    let hz = 2_000_000_000u64;
    let writers = {
        let s = Arc::clone(&state);
        thread::spawn(move || {
            s.init_caps(true, true, 1_000_000, hz);
            for i in 1..=200u64 {
                s.reanchor_after_s3(i * 100, i * 1_000);
            }
        })
    };
    let readers: Vec<_> = (0..4)
        .map(|tid| {
            let s = Arc::clone(&state);
            thread::spawn(move || {
                let mut prev = 0u64;
                for step in 0..5_000u64 {
                    if is_avail(&s) {
                        let t = s.ticks_now(1_000_000 + step * 2_000_000 + tid * 100, 0);
                        assert!(t >= prev, "monotonicity violated: {t} < {prev}");
                        prev = t;
                    }
                }
            })
        })
        .collect();

    writers.join().unwrap();
    for r in readers {
        r.join().unwrap();
    }
    assert!(is_avail(&state));
    assert!(state.ticks_now(200 * 100, 0) >= 200_000);
}
