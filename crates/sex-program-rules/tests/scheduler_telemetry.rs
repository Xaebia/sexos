// SPDX-License-Identifier: GPL-3.0-only
use core::sync::atomic::AtomicU32;
use sex_program_rules::scheduler_telemetry as st;

#[test]
fn class_and_priority_hint_work() {
    assert_eq!(st::class_of(1), st::CLASS_INTERACTIVE);
    assert_eq!(st::class_of(42), st::CLASS_NORMAL);
    st::set_priority_hint(42);
    assert_eq!(st::class_of(42), st::CLASS_INTERACTIVE);
    st::set_priority_hint(0);
    assert_eq!(st::class_of(42), st::CLASS_NORMAL);
}

#[test]
fn latency_histogram_and_switch_ring() {
    st::note_latency_cycles(1, 2048);
    let (n, avg, worst, hist) = st::latency_snapshot(st::CLASS_INTERACTIVE).unwrap();
    assert!(n >= 1 && avg >= 1 && worst >= 2048);
    assert!(hist.iter().sum::<u64>() >= 1);

    st::record_switch(0, 7, 0x1000, 0x2000, 0x2b, 0x202);
    let mut seen = false;
    st::for_each_recent_switch(0, |_, w| {
        if w[0] == 7 && w[2] == 0x2000 { seen = true; }
    });
    assert!(seen);
}

#[test]
fn self_wait_sampling_and_dispatch_window() {
    let per_task = [const { AtomicU32::new(0) }; 64];
    let (emit, own) = st::self_wait_sample(1, &per_task, 5);
    assert!(emit && own == 1);
    assert!(st::note_dispatch(3, 500).is_none());
    let summary = st::note_dispatch(4, 1500).unwrap();
    assert!(summary.0 >= 2 && summary.2 >= 2);
}
