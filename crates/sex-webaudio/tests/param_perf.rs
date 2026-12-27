// SPDX-License-Identifier: GPL-3.0-only
//! Differential parity oracle tests, edge-case guards, and `--release` `black_box`
//! benchmarks for `sex_webaudio::param::Param`.

use sex_webaudio::param::{q16, Event, Kind, Param, Values, MAX_EVENTS};
use sex_webaudio::{QUANTUM, RATE};
use std::hint::black_box;
use std::time::Instant;

/// Verbatim copy of the original pre-optimization `Param` implementation used as
/// a differential oracle and BEFORE baseline.
#[derive(Clone, Debug)]
struct OracleParam {
    value: f32,
    min: f32,
    max: f32,
    events: Vec<Event>,
}

impl OracleParam {
    fn new(value: f32, min: f32, max: f32) -> Self {
        Self { value, min, max, events: Vec::new() }
    }

    fn push(&mut self, e: Event) {
        if !e.time.is_finite() || !e.value.is_finite() || e.time < 0.0 {
            return;
        }
        let same = |x: &Event| {
            x.time == e.time
                && core::mem::discriminant(&x.kind) == core::mem::discriminant(&e.kind)
        };
        if let Some(i) = self.events.iter().position(same) {
            self.events[i] = e;
            return;
        }
        let i = self.events.iter().position(|x| x.time > e.time).unwrap_or(self.events.len());
        self.events.insert(i, e);
        if self.events.len() > 4096 {
            self.events.remove(0);
        }
    }

    fn cancel(&mut self, t: f64) {
        self.events.retain(|e| e.time < t);
    }

    fn hold(&mut self, t: f64) {
        let v = self.at(t);
        self.cancel(t);
        self.push(Event { kind: Kind::Set, time: t, value: v });
    }

    fn settle(&mut self, t: f64) {
        while self.events.len() > 1 {
            let e = &self.events[1];
            let done = match e.kind {
                Kind::Set | Kind::Linear | Kind::Exp => e.time < t,
                _ => false,
            };
            let first_done = matches!(self.events[0].kind, Kind::Set | Kind::Linear | Kind::Exp);
            if !(done && first_done) {
                break;
            }
            self.events.remove(0);
        }
    }

    fn at(&self, t: f64) -> f32 {
        let v = self.raw(t);
        if v.is_nan() {
            return self.value;
        }
        v.clamp(self.min, self.max)
    }

    fn raw(&self, t: f64) -> f32 {
        let (mut pv, mut pt) = (self.value, 0.0f64);
        let ev = &self.events;
        for (i, e) in ev.iter().enumerate() {
            match &e.kind {
                Kind::Set => {
                    if t < e.time {
                        return pv;
                    }
                    pv = e.value;
                    pt = e.time;
                }
                Kind::Linear | Kind::Exp => {
                    if t < e.time {
                        if t < pt {
                            return pv;
                        }
                        let f = ((t - pt) / (e.time - pt).max(1e-12)) as f32;
                        return if e.kind == Kind::Linear {
                            pv + (e.value - pv) * f
                        } else if pv == 0.0 || e.value == 0.0 || (pv < 0.0) != (e.value < 0.0) {
                            pv
                        } else {
                            pv * libm::powf(e.value / pv, f)
                        };
                    }
                    pv = e.value;
                    pt = e.time;
                }
                Kind::Target(tau) => {
                    if t < e.time {
                        return pv;
                    }
                    let from = pv;
                    let target = |at: f64| {
                        if *tau <= 0.0 {
                            e.value
                        } else {
                            e.value + (from - e.value) * libm::exp(-(at - e.time) / *tau) as f32
                        }
                    };
                    match ev.get(i + 1) {
                        Some(n) if t >= n.time => {
                            pv = target(n.time);
                            pt = n.time;
                        }
                        _ => return target(t),
                    }
                }
                Kind::Curve(values, dur) => {
                    if t < e.time || values.is_empty() {
                        if values.is_empty() {
                            continue;
                        }
                        return pv;
                    }
                    let end = e.time + dur;
                    if t < end && *dur > 0.0 {
                        let pos = (t - e.time) / dur * (values.len() - 1) as f64;
                        let k = (pos as usize).min(values.len() - 1);
                        let f = (pos - k as f64) as f32;
                        let a = values[k];
                        let b = values.get(k + 1).copied().unwrap_or(a);
                        return a + (b - a) * f;
                    }
                    pv = values[values.len() - 1];
                    pt = end;
                }
            }
        }
        pv
    }

    fn moving(&self, t: f64) -> bool {
        match self.events.last() {
            None => false,
            Some(e) => match e.kind {
                Kind::Target(_) => true,
                Kind::Curve(_, d) => e.time + d >= t,
                _ => e.time >= t,
            },
        }
    }

    fn render(&self, frame: u64, rate: u32, out: &mut Values) {
        let t0 = frame as f64 / rate as f64;
        if !self.moving(t0) {
            let v = q16(self.at(t0));
            out.at = [v; QUANTUM];
            out.constant = true;
            return;
        }
        const STEP: usize = 16;
        let mut prev = q16(self.at(t0));
        let first = prev;
        let mut all = true;
        for k in 0..QUANTUM / STEP {
            let next = q16(self.at((frame + ((k + 1) * STEP) as u64) as f64 / rate as f64));
            all &= next == first;
            let jump = self.events.iter().any(|e| {
                e.kind == Kind::Set && {
                    let f = e.time * rate as f64;
                    f > (frame + (k * STEP) as u64) as f64
                        && f <= (frame + ((k + 1) * STEP) as u64) as f64
                }
            });
            for j in 0..STEP {
                out.at[k * STEP + j] = if jump {
                    q16(self.at((frame + (k * STEP + j) as u64) as f64 / rate as f64))
                } else {
                    (prev as i64 + (next as i64 - prev as i64) * j as i64 / STEP as i64) as i32
                };
            }
            prev = next;
        }
        out.constant = all;
    }
}

/// Deterministic SplitMix64 PRNG for reproducible fuzz/differential timelines.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn range_usize(&mut self, hi: usize) -> usize {
        (self.next_u64() as usize) % hi
    }
}

fn assert_params_equal(
    label: &str,
    fast: &Param,
    oracle: &OracleParam,
    rate: u32,
    quanta: &[u64],
    probe_times: &[f64],
) {
    assert_eq!(
        fast.events.len(),
        oracle.events.len(),
        "{label}: event queue len mismatch"
    );
    for (i, (a, b)) in fast.events.iter().zip(oracle.events.iter()).enumerate() {
        assert_eq!(a, b, "{label}: event[{i}] mismatch");
    }

    for &t in probe_times {
        let got = fast.at(t);
        let want = oracle.at(t);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{label}: at({t}) mismatch: got={got} want={want}"
        );
    }

    let mut fast_out = Values::new();
    let mut oracle_out = Values::new();
    for &q in quanta {
        let frame = q * QUANTUM as u64;
        fast.render(frame, rate, &mut fast_out);
        oracle.render(frame, rate, &mut oracle_out);
        assert_eq!(
            fast_out.at, oracle_out.at,
            "{label}: render(frame={frame}, rate={rate}) samples mismatch"
        );
        assert_eq!(
            fast_out.constant, oracle_out.constant,
            "{label}: render(frame={frame}, rate={rate}) constant flag mismatch (fast={} oracle={})",
            fast_out.constant, oracle_out.constant
        );
    }
}

#[test]
fn differential_parity_all_event_types_and_operations() {
    let mut fast = Param::new(0.25, -10.0, 10.0);
    let mut oracle = OracleParam::new(0.25, -10.0, 10.0);

    let events = vec![
        Event { kind: Kind::Set, time: 0.01, value: 0.5 },
        Event { kind: Kind::Linear, time: 0.05, value: 2.0 },
        Event { kind: Kind::Exp, time: 0.10, value: 0.125 },
        // Sign-change fallback in Exp (positive -> negative stays at pv).
        Event { kind: Kind::Exp, time: 0.12, value: -0.5 },
        // Negative-to-negative Exp ramp.
        Event { kind: Kind::Exp, time: 0.15, value: -4.0 },
        // Zero-value fallback in Exp.
        Event { kind: Kind::Exp, time: 0.17, value: 0.0 },
        // Target with tau == 0.0 (instant step).
        Event { kind: Kind::Target(0.0), time: 0.18, value: 1.5 },
        // Chained Target events with non-zero tau.
        Event { kind: Kind::Target(0.02), time: 0.20, value: 0.1 },
        Event { kind: Kind::Target(0.03), time: 0.24, value: 3.0 },
        Event { kind: Kind::Target(0.015), time: 0.28, value: -1.0 },
        // Multi-point curve.
        Event {
            kind: Kind::Curve(vec![-1.0, 2.5, -0.5, 4.0, 0.75], 0.06),
            time: 0.32,
            value: 0.0,
        },
        // Linear ramp starting from the curve's end time (`0.38`) and last value (`0.75`).
        Event { kind: Kind::Linear, time: 0.44, value: 5.0 },
        // Overlapping curve shadowing a later Set during `[0.46, 0.54)`.
        Event {
            kind: Kind::Curve(vec![5.0, 1.0, 3.0, 0.2], 0.08),
            time: 0.46,
            value: 0.0,
        },
        Event { kind: Kind::Set, time: 0.50, value: 2.25 },
        // Single-point curve (valid, len == 1, dur > 0).
        Event { kind: Kind::Curve(vec![1.75], 0.02), time: 0.56, value: 0.0 },
        // Multiple events at the exact same timestamp.
        Event { kind: Kind::Set, time: 0.60, value: 0.4 },
        Event { kind: Kind::Linear, time: 0.60, value: 0.9 },
        Event { kind: Kind::Target(0.01), time: 0.60, value: 2.0 },
        // Replacement of same-time + same-kind event.
        Event { kind: Kind::Set, time: 0.60, value: 0.6 },
        // Out-of-order insertion in the middle.
        Event { kind: Kind::Set, time: 0.03, value: 1.25 },
        // Clamping test above max and below min.
        Event { kind: Kind::Linear, time: 0.70, value: 25.0 },
        Event { kind: Kind::Linear, time: 0.75, value: -25.0 },
        // Final Set to terminate cleanly past all curves.
        Event { kind: Kind::Set, time: 0.80, value: 0.5 },
    ];

    for e in events {
        fast.push(e.clone());
        oracle.push(e);
    }

    let quanta: Vec<u64> = (0..350).collect();
    let probe_times: Vec<f64> = (0..900).map(|i| i as f64 * 0.001).collect();
    assert_params_equal("all_event_types", &fast, &oracle, RATE, &quanta, &probe_times);

    // Test `hold` (CancelAndHold) mid-curve, mid-target, mid-linear, and resume ramping.
    for hold_t in [0.65, 0.48, 0.26, 0.07] {
        let mut f = fast.clone();
        let mut o = oracle.clone();
        f.hold(hold_t);
        o.hold(hold_t);
        let next = Event { kind: Kind::Linear, time: hold_t + 0.10, value: 1.75 };
        f.push(next.clone());
        o.push(next);
        assert_params_equal(
            &format!("hold_at_{hold_t}"),
            &f,
            &o,
            RATE,
            &quanta,
            &probe_times,
        );
    }

    // Test `cancel` (CancelScheduledValues) at various points including exact timestamps.
    for cancel_t in [0.60, 0.32, 0.15, 0.01, 0.0] {
        let mut f = fast.clone();
        let mut o = oracle.clone();
        f.cancel(cancel_t);
        o.cancel(cancel_t);
        // Ensure any remaining curve doesn't outlast the final event for oracle parity.
        let end = Event { kind: Kind::Set, time: 0.90, value: 0.0 };
        f.push(end.clone());
        o.push(end);
        assert_params_equal(
            &format!("cancel_at_{cancel_t}"),
            &f,
            &o,
            RATE,
            &quanta,
            &probe_times,
        );
    }

    // Test `settle` across the timeline.
    for settle_t in [0.06, 0.16, 0.50, 0.90] {
        fast.settle(settle_t);
        oracle.settle(settle_t);
        assert_params_equal(
            &format!("settle_{settle_t}"),
            &fast,
            &oracle,
            RATE,
            &quanta,
            &probe_times,
        );
    }
}

#[test]
fn differential_parity_random_4096_event_timelines() {
    for seed in [0xDEAD_BEEF_CAFE_0001u64, 0x1234_5678_9ABC_DEF0, 0xA11C_E550_0000_0042] {
        let mut rng = Rng(seed);
        let mut fast = Param::new(0.5, -20.0, 20.0);
        let mut oracle = OracleParam::new(0.5, -20.0, 20.0);

        let mut t = 0.002;
        let mut max_end = 0.0f64;

        // Build 4,095 random events (covering chronological, same-time, and out-of-order pushes)
        // plus 1 terminating Set past `max_end` (4,096 total).
        for step in 0..4095 {
            // Mix dense clusters, constant gaps, same-time collisions, and occasional out-of-order.
            let time = if step % 37 == 0 && step > 0 {
                // Out-of-order insertion earlier in the timeline.
                (t * rng.next_f64()).max(0.0)
            } else if step % 19 == 0 {
                // Exact same timestamp as previous event.
                t
            } else if step % 23 == 0 {
                // Wide gap -> creates constant quanta in the middle of the timeline.
                t += 0.04 + rng.next_f64() * 0.05;
                t
            } else {
                t += 0.0005 + rng.next_f64() * 0.004;
                t
            };

            let val = (rng.next_f64() * 24.0 - 12.0) as f32;
            let kind = match rng.range_usize(6) {
                0 => Kind::Set,
                1 => Kind::Linear,
                2 => Kind::Exp,
                3 => {
                    let tau = if rng.range_usize(8) == 0 {
                        0.0
                    } else {
                        0.002 + rng.next_f64() * 0.05
                    };
                    Kind::Target(tau)
                }
                4 => {
                    let len = 2 + rng.range_usize(12);
                    let vals: Vec<f32> = (0..len)
                        .map(|_| (rng.next_f64() * 20.0 - 10.0) as f32)
                        .collect();
                    let dur = 0.001 + rng.next_f64() * 0.015;
                    if time + dur > max_end {
                        max_end = time + dur;
                    }
                    Kind::Curve(vals, dur)
                }
                _ => Kind::Set,
            };
            if time > max_end {
                max_end = time;
            }
            let e = Event { kind, time, value: val };
            fast.push(e.clone());
            oracle.push(e);
        }

        // Terminating event past any curve end.
        let tail = Event { kind: Kind::Set, time: max_end + 0.05, value: 0.25 };
        fast.push(tail.clone());
        oracle.push(tail);

        let total_quanta = (((max_end + 0.15) * RATE as f64) / QUANTUM as f64) as u64;
        // Sample 400 quanta spanning the entire timeline (including start, dense regions,
        // constant gaps, and post-end idle quanta).
        let stride = (total_quanta / 400).max(1);
        let quanta: Vec<u64> = (0..=total_quanta).step_by(stride as usize).collect();
        let probe_times: Vec<f64> = (0..300)
            .map(|i| (i as f64 / 300.0) * (max_end + 0.15))
            .collect();

        assert_params_equal(
            &format!("random_4096_seed_{seed:#x}"),
            &fast,
            &oracle,
            RATE,
            &quanta,
            &probe_times,
        );

        // Now push 300 MORE events to force cap evictions (4,096 cap) including front curves/targets.
        for _ in 0..300 {
            t += 0.002;
            let e = Event {
                kind: match rng.range_usize(4) {
                    0 => Kind::Set,
                    1 => Kind::Linear,
                    2 => Kind::Target(0.01),
                    _ => Kind::Curve(vec![0.1, 0.9, 0.3], 0.005),
                },
                time: t,
                value: (rng.next_f64() * 4.0 - 2.0) as f32,
            };
            fast.push(e.clone());
            oracle.push(e);
        }
        let end_after = Event { kind: Kind::Set, time: t + 0.1, value: 0.75 };
        fast.push(end_after.clone());
        oracle.push(end_after);

        let after_quanta: Vec<u64> = (0..150)
            .map(|i| {
                let sec = (i as f64 / 150.0) * (t + 0.15);
                ((sec * RATE as f64) / QUANTUM as f64) as u64
            })
            .collect();
        let after_probes: Vec<f64> = (0..150).map(|i| (i as f64 / 150.0) * (t + 0.15)).collect();
        assert_params_equal(
            &format!("random_cap_evict_seed_{seed:#x}"),
            &fast,
            &oracle,
            RATE,
            &after_quanta,
            &after_probes,
        );

        // Test `cancel` + `hold` + `settle` on the 4,096-event timeline.
        fast.settle(t * 0.25);
        oracle.settle(t * 0.25);
        fast.hold(t * 0.75);
        oracle.hold(t * 0.75);
        assert_params_equal(
            &format!("random_settle_hold_seed_{seed:#x}"),
            &fast,
            &oracle,
            RATE,
            &after_quanta,
            &after_probes,
        );
    }
}

#[test]
fn guards_nan_inf_negative_invalid_duration_empty_curve_and_cap() {
    let mut p = Param::new(0.5, 0.0, 2.0);

    // NaN / Inf / negative times & non-finite values are rejected cleanly.
    p.push(Event { kind: Kind::Set, time: f64::NAN, value: 1.0 });
    p.push(Event { kind: Kind::Set, time: f64::INFINITY, value: 1.0 });
    p.push(Event { kind: Kind::Set, time: f64::NEG_INFINITY, value: 1.0 });
    p.push(Event { kind: Kind::Set, time: -0.001, value: 1.0 });
    p.push(Event { kind: Kind::Set, time: 1.0, value: f32::NAN });
    p.push(Event { kind: Kind::Set, time: 1.0, value: f32::INFINITY });
    p.push(Event { kind: Kind::Set, time: 1.0, value: f32::NEG_INFINITY });

    // Invalid Target timeConstant.
    p.push(Event { kind: Kind::Target(f64::NAN), time: 1.0, value: 1.0 });
    p.push(Event { kind: Kind::Target(f64::INFINITY), time: 1.0, value: 1.0 });
    p.push(Event { kind: Kind::Target(-0.1), time: 1.0, value: 1.0 });

    // Invalid Curve: zero-length values or duration <= 0 / non-finite.
    p.push(Event { kind: Kind::Curve(vec![], 1.0), time: 1.0, value: 0.0 });
    p.push(Event { kind: Kind::Curve(vec![0.0, 1.0], 0.0), time: 1.0, value: 0.0 });
    p.push(Event { kind: Kind::Curve(vec![0.0, 1.0], -1.0), time: 1.0, value: 0.0 });
    p.push(Event { kind: Kind::Curve(vec![0.0, 1.0], f64::NAN), time: 1.0, value: 0.0 });
    p.push(Event { kind: Kind::Curve(vec![0.0, 1.0], f64::INFINITY), time: 1.0, value: 0.0 });

    assert!(p.events.is_empty(), "all invalid events must be ignored");

    // Push valid events and verify invalid cancel/hold/settle/at/render inputs don't corrupt state.
    p.push(Event { kind: Kind::Set, time: 1.0, value: 1.5 });
    p.push(Event { kind: Kind::Linear, time: 2.0, value: 0.25 });

    p.cancel(f64::NAN);
    p.cancel(f64::INFINITY);
    p.hold(f64::NAN);
    p.hold(f64::INFINITY);
    p.hold(-1.0);
    p.settle(f64::NAN);
    p.settle(f64::INFINITY);
    p.settle(-1.0);
    assert_eq!(p.events.len(), 2);

    assert_eq!(p.at(f64::NAN), 0.5);
    assert_eq!(p.at(f64::NEG_INFINITY), 0.5);
    assert_eq!(p.at(-5.0), 0.5);
    assert_eq!(p.at(f64::INFINITY), 0.25);

    // Zero sample rate guard in render.
    let mut out = Values::new();
    p.render(128, 0, &mut out);
    assert!(out.constant);
    assert_eq!(out.at, [q16(0.5); QUANTUM]);

    // Event-queue cap strictly enforced at MAX_EVENTS (4096).
    let mut capped = Param::new(0.0, -10.0, 10.0);
    for i in 0..(MAX_EVENTS + 500) {
        capped.push(Event {
            kind: Kind::Set,
            time: i as f64 * 0.001,
            value: (i % 10) as f32 * 0.5,
        });
    }
    assert_eq!(capped.events.len(), MAX_EVENTS);
    assert!((capped.events.front().unwrap().time - 0.5).abs() < 1e-9);
    assert!((capped.events.back().unwrap().time - ((MAX_EVENTS + 499) as f64 * 0.001)).abs() < 1e-9);

    // Inserting before oldest event when at capacity keeps len == MAX_EVENTS without shifting.
    capped.push(Event { kind: Kind::Set, time: 0.001, value: 9.0 });
    assert_eq!(capped.events.len(), MAX_EVENTS);
    assert!((capped.events.front().unwrap().time - 0.5).abs() < 1e-9);

    // Overlapping curve extending past `events.last()` must keep moving (fixes legacy moving() bug).
    let mut curve_p = Param::new(0.0, 0.0, 10.0);
    curve_p.push(Event { kind: Kind::Curve(vec![0.0, 10.0], 10.0), time: 0.0, value: 0.0 });
    curve_p.push(Event { kind: Kind::Set, time: 1.0, value: 3.0 });
    let mut v = Values::new();
    let frame = 2 * RATE as u64; // t = 2.0s: past `events.last().time` (1.0s), still inside curve [0, 10).
    curve_p.render(frame, RATE, &mut v);
    assert!(!v.constant, "active curve outlasting last event must not freeze");
    assert_eq!(v.at[0], q16(curve_p.at(2.0)));
    assert_eq!(v.at[QUANTUM - 16], q16(curve_p.at((frame + (QUANTUM - 16) as u64) as f64 / RATE as f64)));

    // Direct mutation of `pub p.value` (both with Set front and Target front) stays exact.
    let mut direct_set = Param::new(0.2, 0.0, 10.0);
    direct_set.push(Event { kind: Kind::Linear, time: 1.0, value: 2.2 });
    direct_set.value = 1.2;
    assert!((direct_set.at(0.5) - 1.7).abs() < 1e-5);

    let mut direct_target = Param::new(0.0, 0.0, 10.0);
    direct_target.push(Event { kind: Kind::Target(0.5), time: 0.0, value: 2.0 });
    direct_target.push(Event { kind: Kind::Linear, time: 2.0, value: 4.0 });
    direct_target.value = 1.0;
    let mut oracle_dt = OracleParam::new(1.0, 0.0, 10.0);
    oracle_dt.push(Event { kind: Kind::Target(0.5), time: 0.0, value: 2.0 });
    oracle_dt.push(Event { kind: Kind::Linear, time: 2.0, value: 4.0 });
    assert_params_equal(
        "direct_value_mutation_target_front",
        &direct_target,
        &oracle_dt,
        RATE,
        &[0, 10, 100, 500, 750, 900],
        &[0.0, 0.25, 1.0, 1.5, 2.0, 2.5],
    );
}

#[test]
fn bench_param_automation_before_vs_after() {
    // Print-only `black_box` benchmark (no wall-clock assertions so CI is never flaky).
    // Run with: `cargo test -p sex-webaudio --release --test param_perf bench_param -- --nocapture`
    const N_EVENTS: usize = 4096;
    const N_QUANTA: u64 = 1000;

    // 1. Mixed 4,096-event active timeline (Set / Linear / Exp / Target / Curve).
    let mut fast_mixed = Param::new(0.5, -10.0, 10.0);
    let mut oracle_mixed = OracleParam::new(0.5, -10.0, 10.0);
    let mut rng = Rng(0xC4_B37C_0000_0001);
    let mut t = 0.0;
    for i in 0..N_EVENTS {
        t += 0.002 + rng.next_f64() * 0.003;
        let kind = match i % 5 {
            0 => Kind::Set,
            1 => Kind::Linear,
            2 => Kind::Exp,
            3 => Kind::Target(0.02),
            _ => Kind::Curve(vec![0.2, 0.8, 0.4, 0.9], 0.002),
        };
        let e = Event { kind, time: t, value: 0.25 + (i % 7) as f32 * 0.25 };
        fast_mixed.push(e.clone());
        oracle_mixed.push(e);
    }

    let mut out_a = Values::new();
    let mut out_b = Values::new();
    let mut sum_before: i64 = 0;
    let t0 = Instant::now();
    for q in 0..N_QUANTA {
        let frame = black_box(q * QUANTUM as u64 * 4);
        oracle_mixed.render(frame, RATE, &mut out_a);
        sum_before = sum_before.wrapping_add(out_a.at[0] as i64 ^ out_a.at[QUANTUM - 1] as i64);
    }
    let dt_mixed_before = t0.elapsed();

    let mut sum_after: i64 = 0;
    let t1 = Instant::now();
    for q in 0..N_QUANTA {
        let frame = black_box(q * QUANTUM as u64 * 4);
        fast_mixed.render(frame, RATE, &mut out_b);
        sum_after = sum_after.wrapping_add(out_b.at[0] as i64 ^ out_b.at[QUANTUM - 1] as i64);
    }
    let dt_mixed_after = t1.elapsed();
    assert_eq!(black_box(sum_before), black_box(sum_after), "mixed checksum parity");

    // 2. Constant quanta inside a 4,096-event timeline (long gaps between Set events).
    let mut fast_const = Param::new(0.5, -10.0, 10.0);
    let mut oracle_const = OracleParam::new(0.5, -10.0, 10.0);
    for i in 0..N_EVENTS {
        let e = Event {
            kind: Kind::Set,
            time: (i as f64 + 1.0) * 1.0,
            value: (i % 10) as f32 * 0.1,
        };
        fast_const.push(e.clone());
        oracle_const.push(e);
    }

    let mut c_before: i64 = 0;
    let t0 = Instant::now();
    for q in 0..N_QUANTA {
        // Quanta in [2048.1s .. 2050.8s] — right in the middle of the 4,096-event timeline!
        let frame = black_box(2048 * RATE as u64 + 4800 + q * QUANTUM as u64);
        oracle_const.render(frame, RATE, &mut out_a);
        c_before = c_before.wrapping_add(out_a.at[0] as i64);
    }
    let dt_const_before = t0.elapsed();

    let mut c_after: i64 = 0;
    let t1 = Instant::now();
    for q in 0..N_QUANTA {
        let frame = black_box(2048 * RATE as u64 + 4800 + q * QUANTUM as u64);
        fast_const.render(frame, RATE, &mut out_b);
        c_after = c_after.wrapping_add(out_b.at[0] as i64);
    }
    let dt_const_after = t1.elapsed();
    assert_eq!(black_box(c_before), black_box(c_after), "constant checksum parity");

    // 3. Push 8,192 events (triggering 4,096 cap evictions) + settle all expired events.
    let t0 = Instant::now();
    let mut op = OracleParam::new(0.0, -10.0, 10.0);
    for i in 0..(N_EVENTS * 2) {
        op.push(black_box(Event {
            kind: Kind::Linear,
            time: i as f64 * 0.001,
            value: (i % 16) as f32 * 0.1,
        }));
    }
    op.settle(black_box(100.0));
    let dt_mut_before = t0.elapsed();

    let t1 = Instant::now();
    let mut fp = Param::new(0.0, -10.0, 10.0);
    for i in 0..(N_EVENTS * 2) {
        fp.push(black_box(Event {
            kind: Kind::Linear,
            time: i as f64 * 0.001,
            value: (i % 16) as f32 * 0.1,
        }));
    }
    fp.settle(black_box(100.0));
    let dt_mut_after = t1.elapsed();
    assert_eq!(fp.events.len(), op.events.len());
    assert_eq!(fp.at(100.0).to_bits(), op.at(100.0).to_bits());

    // 4. Random-access `at(t)` across 4,096 events.
    let mut at_before = 0.0f64;
    let t0 = Instant::now();
    for i in 0..N_EVENTS {
        let qt = black_box((i as f64 / N_EVENTS as f64) * t);
        at_before += oracle_mixed.at(qt) as f64;
    }
    let dt_at_before = t0.elapsed();

    let mut at_after = 0.0f64;
    let t1 = Instant::now();
    for i in 0..N_EVENTS {
        let qt = black_box((i as f64 / N_EVENTS as f64) * t);
        at_after += fast_mixed.at(qt) as f64;
    }
    let dt_at_after = t1.elapsed();
    assert_eq!(black_box(at_before).to_bits(), black_box(at_after).to_bits());

    let ratio = |before: std::time::Duration, after: std::time::Duration| -> f64 {
        before.as_secs_f64() / after.as_secs_f64().max(1e-12)
    };

    eprintln!(
        "\n=== sex-webaudio::Param BEFORE -> AFTER (4,096 events) ===\n\
         1. render(1000 active mixed quanta):  {:>10.3} ms -> {:>8.3} ms  ({:>7.1}x)\n\
         2. render(1000 constant mid-quanta):  {:>10.3} ms -> {:>8.3} ms  ({:>7.1}x)\n\
         3. push(8192 + cap) + settle(4096):   {:>10.3} ms -> {:>8.3} ms  ({:>7.1}x)\n\
         4. at(4096 random-access queries):    {:>10.3} ms -> {:>8.3} ms  ({:>7.1}x)\n",
        dt_mixed_before.as_secs_f64() * 1e3,
        dt_mixed_after.as_secs_f64() * 1e3,
        ratio(dt_mixed_before, dt_mixed_after),
        dt_const_before.as_secs_f64() * 1e3,
        dt_const_after.as_secs_f64() * 1e3,
        ratio(dt_const_before, dt_const_after),
        dt_mut_before.as_secs_f64() * 1e3,
        dt_mut_after.as_secs_f64() * 1e3,
        ratio(dt_mut_before, dt_mut_after),
        dt_at_before.as_secs_f64() * 1e3,
        dt_at_after.as_secs_f64() * 1e3,
        ratio(dt_at_before, dt_at_after),
    );
}
