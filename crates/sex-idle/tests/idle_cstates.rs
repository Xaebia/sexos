// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
use sex_idle::{choose, History, State, Table, MAX};

fn x17() -> Table {
    // Tiger Lake-H as Dell firmware lists it: C1 (HLT, not added), C6 and C10 through MWAIT.
    let mut t = Table::new();
    assert!(t.add(State { kind: 3, hint: 0x60, latency_us: 253 }));
    assert!(t.add(State { kind: 2, hint: 0x20, latency_us: 85 }));
    assert!(!t.add(State { kind: 1, hint: 0x00, latency_us: 1 }));
    assert!(!t.add(State { kind: 2, hint: 0x20, latency_us: 85 }));
    assert!(!t.add(State { kind: 3, hint: 0x100, latency_us: 400 }));
    t
}

#[test]
fn table_is_ordered_by_latency_and_bounded() {
    let t = x17();
    assert_eq!(
        t.states().iter().map(|s| s.hint).collect::<heapless_vec::V>(),
        heapless_vec::V::of(&[0x20, 0x60])
    );
    let mut full = Table::new();
    for i in 0..MAX as u32 {
        assert!(full.add(State { kind: 2, hint: i + 1, latency_us: 100 - i }));
    }
    assert!(!full.add(State { kind: 2, hint: 0x40, latency_us: 5 }));
    assert!(full.states().windows(2).all(|w| w[0].latency_us <= w[1].latency_us));
}

#[test]
fn deepest_state_that_pays_for_itself() {
    let (t, h) = (x17(), History::new());
    // A whole 1 ms tick ahead: C10 (residency 506 us) fits.
    assert_eq!(choose(&t, &h, 1000, u32::MAX), Some(1));
    // 300 us left: only C6 (170 us) pays back.
    assert_eq!(choose(&t, &h, 300, u32::MAX), Some(0));
    // 100 us left: HLT.
    assert_eq!(choose(&t, &h, 100, u32::MAX), None);
    // A latency limit keeps the core out of C10 however long it waits.
    assert_eq!(choose(&t, &h, 1000, 200), Some(0));
    assert_eq!(choose(&Table::new(), &h, 1000, u32::MAX), None);
}

#[test]
fn steady_short_idles_keep_the_core_shallow() {
    let t = x17();
    let mut h = History::new();
    // A device interrupting every ~120 us: deep states would never pay back.
    for v in [118, 121, 125, 119, 122, 120, 124, 117] {
        h.record(v);
    }
    assert_eq!(h.typical_us(), Some(120));
    assert_eq!(choose(&t, &h, 1000, u32::MAX), None);
    // Every ~400 us: C6 but not C10.
    for v in [400, 410, 395, 405, 398, 402, 407, 393] {
        h.record(v);
    }
    assert_eq!(choose(&t, &h, 1000, u32::MAX), Some(0));
}

#[test]
fn scattered_idles_trust_the_timer() {
    let t = x17();
    let mut h = History::new();
    for v in [5, 900, 40, 700, 300, 1000, 15, 650] {
        h.record(v);
    }
    assert_eq!(h.typical_us(), None);
    assert_eq!(choose(&t, &h, 1000, u32::MAX), Some(1));
    // Not enough samples yet: the timer alone decides.
    let mut young = History::new();
    for v in [10, 10, 10] {
        young.record(v);
    }
    assert_eq!(young.typical_us(), None);
    assert_eq!(choose(&t, &young, 1000, u32::MAX), Some(1));
}

#[test]
fn one_outlier_is_dropped() {
    let mut h = History::new();
    // Seven ticks that ran out, and one early wake: still the deepest state.
    for v in [998, 1000, 999, 1000, 20, 1000, 997, 999] {
        h.record(v);
    }
    assert_eq!(choose(&x17(), &h, 1000, u32::MAX), Some(1));
    let mut h2 = History::new();
    // Seven short periods and one long one: the long one goes, short wins.
    for v in [100, 102, 98, 101, 950, 99, 100, 103] {
        h2.record(v);
    }
    assert_eq!(h2.typical_us(), Some(100));
}

#[test]
fn tigerlake_fallback_table_picks_c6_c8_c10() {
    let mut t = Table::new();
    assert!(t.add(State { kind: 2, hint: 0x20, latency_us: 85 }));
    assert!(t.add(State { kind: 3, hint: 0x40, latency_us: 200 }));
    assert!(t.add(State { kind: 3, hint: 0x60, latency_us: 230 }));
    assert_eq!(
        t.states().iter().map(|s| s.hint).collect::<heapless_vec::V>(),
        heapless_vec::V::of(&[0x20, 0x40, 0x60])
    );
    let h = History::new();
    // Balanced profile limit (500 us): 1 ms tick enters C10 (residency 460 us).
    assert_eq!(choose(&t, &h, 1000, 500), Some(2));
    // 420 us left: C8 (residency 400 us) fits, C10 (460 us) does not.
    assert_eq!(choose(&t, &h, 420, 500), Some(1));
    // 200 us left: C6 (residency 170 us) fits, C8 (400 us) does not.
    assert_eq!(choose(&t, &h, 200, 500), Some(0));
    // 100 us left: HLT.
    assert_eq!(choose(&t, &h, 100, 500), None);
    // Performance profile limit (100 us): caps at C6 (85 us) even with 1 ms ahead.
    assert_eq!(choose(&t, &h, 1000, 100), Some(0));
}

/// A fixed-size vector for comparing without alloc.
mod heapless_vec {
    #[derive(Debug, PartialEq, Eq, Default)]
    pub struct V {
        v: [u32; super::MAX],
        n: usize,
    }
    impl V {
        pub fn of(s: &[u32]) -> V {
            let mut x = V::default();
            for &e in s {
                x.v[x.n] = e;
                x.n += 1;
            }
            x
        }
    }
    impl FromIterator<u32> for V {
        fn from_iter<I: IntoIterator<Item = u32>>(i: I) -> V {
            let mut x = V::default();
            for e in i {
                x.v[x.n] = e;
                x.n += 1;
            }
            x
        }
    }
}
