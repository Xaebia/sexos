// SPDX-License-Identifier: GPL-3.0-only
//! Host gate for the W1a NVK v3 WaitPoint accounting state.
//!
//! No GPU, no kernel, no scheduler: this compiles the exact
//! `servers/sexgpu-nv/src/nvk_wait_stats.rs` state that the feature-gated
//! service instrumentation calls and checks the rules the x17 summary relies on:
//! wake classification, per-context accounting, no-progress derivation, the
//! sorted u32 TSC sample quantiles and the overflow behaviour.

#[path = "../servers/sexgpu-nv/src/nvk_wait_stats.rs"]
mod wait_stats;

use wait_stats::{classify, WaitStats, Wake, MAX_SAMPLES};

#[test]
fn classify_prefers_the_gpu_irq_bit_then_other_bits_then_the_deadline() {
    // The armed GPU vector bit wins whatever the elapsed ticks say.
    assert_eq!(classify(0b1, 0b1, 20, 0), Wake::Irq);
    assert_eq!(classify(0b11, 0b1, 20, 25), Wake::Irq);
    // Any other taken bit is OtherIrq, even when the deadline also elapsed.
    assert_eq!(classify(0b10, 0b1, 20, 25), Wake::OtherIrq);
    // No bit taken: elapsed >= requested is Timer; earlier is the early return
    // the ledger calls the inbox/spurious wake.
    assert_eq!(classify(0, 0b1, 20, 20), Wake::Timer);
    assert_eq!(classify(0, 0b1, 20, 21), Wake::Timer);
    assert_eq!(classify(0, 0b1, 20, 19), Wake::Inbox);
    // Unarmed lane: the service passes taken=0, irq_bits=0 and ticks=10
    // (GuardClock::wait() -> vtd_guard::TIMER_SLICE_MS).
    assert_eq!(classify(0, 0, 10, 10), Wake::Timer);
    assert_eq!(classify(0, 0, 10, 3), Wake::Inbox);
    // Every class has a distinct index/name (the report arrays are indexed).
    let mut names = [""; wait_stats::WAKE_CLASSES];
    for w in Wake::ALL {
        names[w.index()] = w.name();
    }
    names.sort_unstable();
    assert_eq!(names, ["err", "inbox", "irq", "other_irq", "timer"]);
}

#[test]
fn quantile_is_nearest_rank_over_sorted_u32_tsc_samples() {
    let mut s = WaitStats::new();
    assert_eq!((s.quantile(50), s.quantile(99), s.max(), s.lat_len), (0, 0, 0, 0));
    // Insert in descending order so the sorted insert is exercised too.
    for i in (0..1000u32).rev() {
        s.call(0);
        s.done(0, i, None);
    }
    assert_eq!(s.lat_len, 1000);
    // ceil(50*1000/100)-1 = 499; ceil(95*1000/100)-1 = 949; ceil(99*1000/100)-1 = 989.
    assert_eq!(s.quantile(50), 499);
    assert_eq!(s.quantile(95), 949);
    assert_eq!(s.quantile(99), 989);
    assert_eq!(s.max(), 999);
    // Out-of-range percent saturates at the maximum.
    assert_eq!(s.quantile(100), 999);
    assert_eq!(s.quantile(101), 999);
}

#[test]
fn two_contexts_count_done_again_and_wake_attribution_separately() {
    let mut s = WaitStats::new();
    // ctx 0: 500 completions — odd i is a Timer wake, even i is the spin path.
    // ctx 1: 500 completions — every one is an Irq wake.
    for i in 0..500u32 {
        s.call(0);
        if i % 2 == 0 {
            s.done_spin(0, i);
        } else {
            s.wake(0, Wake::Timer);
            s.done(0, i, Some(Wake::Timer));
        }
        s.call(1);
        s.wake(1, Wake::Irq);
        s.done(1, i, Some(Wake::Irq));
    }
    assert_eq!((s.calls, s.done, s.again, s.lost), (1000, 1000, 0, 0));
    assert_eq!(s.spin_done, 250);
    assert_eq!(s.steps, 750);
    assert_eq!(s.wakes[Wake::Timer.index()], 250);
    assert_eq!(s.wakes[Wake::Irq.index()], 500);
    assert_eq!(s.wake_done[Wake::Timer.index()], 250);
    assert_eq!(s.wake_done[Wake::Irq.index()], 500);
    assert_eq!(s.no_progress(), 0);
    assert_eq!(s.ctx[0].calls, 500);
    assert_eq!(s.ctx[0].done, 500);
    assert_eq!(s.ctx[0].spin_done, 250);
    assert_eq!(s.ctx[0].wake_done[Wake::Timer.index()], 250);
    assert_eq!(s.ctx[0].wake_done[Wake::Irq.index()], 0);
    assert_eq!(s.ctx[1].calls, 500);
    assert_eq!(s.ctx[1].done, 500);
    assert_eq!(s.ctx[1].wake_done[Wake::Irq.index()], 500);
    assert_eq!(s.ctx[1].no_progress(), 0);
    // Samples: every value 0..499 appears twice (spin/timer came from i, the
    // irq context contributes 0..499 again).
    assert_eq!(s.lat_len, 1000);
    assert_eq!(s.quantile(50), 249);
    assert_eq!(s.quantile(95), 474);
    assert_eq!(s.quantile(99), 494);
    assert_eq!(s.max(), 499);
}

#[test]
fn a_wake_only_counts_for_done_when_it_is_the_last_one_before_completion() {
    let mut s = WaitStats::new();
    s.call(0);
    s.wake(0, Wake::Timer);
    s.wake(0, Wake::Irq);
    s.done(0, 42, Some(Wake::Irq));
    assert_eq!(s.steps, 2);
    assert_eq!(s.wakes, [1, 1, 0, 0, 0]);
    assert_eq!(s.wake_done, [1, 0, 0, 0, 0]);
    assert_eq!(s.no_progress(), 1);
    assert_eq!(s.wake_noprogress(Wake::Timer), 1);
    assert_eq!(s.wake_noprogress(Wake::Irq), 0);
    assert_eq!(s.ctx[0].no_progress(), 1);
    // A WAIT_AGAIN after a wake is no-progress, not a completion.
    s.call(0);
    s.wake(0, Wake::Inbox);
    s.again(0);
    assert_eq!((s.calls, s.done, s.again, s.steps), (2, 1, 1, 3));
    assert_eq!(s.no_progress(), 2);
    assert_eq!(s.wake_noprogress(Wake::Inbox), 1);
    // A new call starts with no last wake: a bare-check completion uses None
    // and is counted done without a wake.
    s.call(1);
    s.done(1, 7, None);
    assert_eq!(s.done, 2);
    assert_eq!(s.ctx[1].done, 1);
    assert_eq!(s.no_progress(), 2);
    // LOST also leaves the wake unpaired.
    s.call(1);
    s.wake(1, Wake::OtherIrq);
    s.lost(1);
    assert_eq!(s.lost, 1);
    assert_eq!(s.ctx[1].lost, 1);
    assert_eq!(s.no_progress(), 3);
    // A fresh call has no carried-over last wake.
    s.call(0);
    assert_eq!(s.last(), None);
}

#[test]
fn samples_saturate_after_max_and_completions_still_count() {
    let mut s = WaitStats::new();
    for _ in 0..(MAX_SAMPLES + 5) {
        s.call(0);
        s.done(0, u32::MAX, None);
    }
    assert_eq!(s.calls, (MAX_SAMPLES + 5) as u64);
    assert_eq!(s.done, (MAX_SAMPLES + 5) as u64);
    assert_eq!(s.lat_len, MAX_SAMPLES);
    assert_eq!(s.lat_overflow, 5);
    assert_eq!(s.quantile(99), u32::MAX);
    assert_eq!(s.max(), u32::MAX);
    // A late small sample cannot enter the full array but must not disturb it.
    s.call(0);
    s.done(0, 1, None);
    assert_eq!(s.lat_len, MAX_SAMPLES);
    assert_eq!(s.lat_overflow, 6);
    assert_eq!(s.quantile(0), u32::MAX);
}

#[test]
fn error_wake_is_a_wake_class_and_its_unpaired_count_shows_up() {
    let mut s = WaitStats::new();
    s.call(0);
    s.wake(0, Wake::Error);
    s.lost(0);
    assert_eq!(s.wakes[Wake::Error.index()], 1);
    assert_eq!(s.wake_noprogress(Wake::Error), 1);
    assert_eq!(s.no_progress(), 1);
}
