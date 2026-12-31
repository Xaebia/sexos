// SPDX-License-Identifier: GPL-3.0-only
//! AudioParam: an intrinsic value and a timeline of automation events. Values are
//! worked out in floating point a few times per render quantum and handed to the
//! nodes as one Q16 integer per sample.
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use crate::{Block, QUANTUM};

/// Maximum number of scheduled automation events retained per parameter.
pub const MAX_EVENTS: usize = 4096;

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Set,
    Linear,
    Exp,
    /// Time constant (seconds).
    Target(f64),
    /// Values spread over a duration (seconds).
    Curve(Vec<f32>, f64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Event { pub kind: Kind, pub time: f64, pub value: f32 }

/// Precomputed state immediately after event `i` finishes, enabling O(log N)
/// random-access queries and O(1) monotonic stepping across render quanta.
#[derive(Clone, Copy, Debug)]
struct EventMeta {
    /// Value (`pv`) after this event completes (for `Target`, at the next event's time).
    pv_after: f32,
    /// Time (`pt`) after this event completes.
    pt_after: f64,
    /// Prefix maximum of `e.time + dur` over all non-empty `Curve` events with `dur > 0.0`
    /// in `0..=i`, or `-1.0` when none exist in `0..=i`.
    max_curve_end: f64,
}

impl EventMeta {
    const PLACEHOLDER: EventMeta = EventMeta {
        pv_after: 0.0,
        pt_after: 0.0,
        max_curve_end: -1.0,
    };
}

#[derive(Clone, Debug)]
pub struct Param {
    pub value: f32,
    pub min: f32,
    pub max: f32,
    pub events: VecDeque<Event>,
    /// Inputs connected to the param: (node, output).
    pub inputs: Vec<(usize, usize)>,
    meta: VecDeque<EventMeta>,
    meta_base_bits: u32,
}

/// One quantum of a param: Q16 per sample; `constant` when all are the same.
pub struct Values { pub at: Block, pub constant: bool }

impl Values {
    pub fn new() -> Values { Values { at: [0; QUANTUM], constant: true } }
}

impl Default for Values { fn default() -> Self { Self::new() } }

impl Param {
    pub fn new(value: f32, min: f32, max: f32) -> Param {
        Param {
            value,
            min,
            max,
            events: VecDeque::new(),
            inputs: Vec::new(),
            meta: VecDeque::new(),
            meta_base_bits: value.to_bits(),
        }
    }

    /// Adds an event, kept in time order (one at the same time and of the same kind
    /// as another replaces it).
    pub fn push(&mut self, e: Event) {
        if !e.time.is_finite() || !e.value.is_finite() || e.time < 0.0 {
            return;
        }
        match &e.kind {
            Kind::Target(tau) if !tau.is_finite() || *tau < 0.0 => return,
            Kind::Curve(values, dur) if values.is_empty() || !dur.is_finite() || *dur <= 0.0 => {
                return;
            }
            _ => {}
        }

        self.sync_meta_before_mutation();

        // Fast path: strict chronological append (O(1) amortized).
        if self.events.back().is_none_or(|last| e.time > last.time) {
            let idx = self.events.len();
            self.events.push_back(e);
            self.meta.push_back(EventMeta::PLACEHOLDER);
            self.recompute_meta_from(idx.saturating_sub(1), idx);
            self.enforce_cap();
            return;
        }

        // O(log N) search for equal-time window and insertion position.
        let lo = self.partition_point_events(|x| x.time < e.time);
        let disc = core::mem::discriminant(&e.kind);
        let mut hi = lo;
        while hi < self.events.len() && self.events[hi].time == e.time {
            if core::mem::discriminant(&self.events[hi].kind) == disc {
                self.events[hi] = e;
                self.recompute_meta_from(hi.saturating_sub(1), hi);
                return;
            }
            hi += 1;
        }

        // If already at capacity and inserting before the oldest event, the new event
        // would immediately be evicted by the cap.
        if hi == 0 && self.events.len() >= MAX_EVENTS {
            return;
        }

        self.events.insert(hi, e);
        self.meta.insert(hi, EventMeta::PLACEHOLDER);
        self.recompute_meta_from(hi.saturating_sub(1), hi);
        self.enforce_cap();
    }

    /// Forgets events at or after `t`.
    pub fn cancel(&mut self, t: f64) {
        if t.is_nan() {
            return;
        }
        if t <= 0.0 {
            self.events.clear();
            self.meta.clear();
            self.meta_base_bits = self.value.to_bits();
            return;
        }
        if !t.is_finite() {
            // +Inf: no finite event has `e.time >= +Inf`.
            return;
        }
        let keep = self.partition_point_events(|e| e.time < t);
        if keep < self.events.len() {
            self.events.truncate(keep);
            if self.meta.len() >= keep {
                self.meta.truncate(keep);
            } else {
                self.rebuild_meta();
            }
        }
    }

    /// Forgets events at or after `t` and holds the value it has then.
    pub fn hold(&mut self, t: f64) {
        if !t.is_finite() || t < 0.0 {
            return;
        }
        let v = self.at(t);
        self.cancel(t);
        self.push(Event { kind: Kind::Set, time: t, value: v });
    }

    /// Events that ended before `t` and no longer matter, folded into the value.
    pub fn settle(&mut self, t: f64) {
        if !t.is_finite() || t <= 0.0 {
            return;
        }
        let synced = self.meta.len() == self.events.len();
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
            self.events.pop_front();
            if synced {
                self.meta.pop_front();
            }
        }
        if !synced {
            self.rebuild_meta();
        }
    }

    /// The value at time `t` (seconds), clamped to the param's range.
    pub fn at(&self, t: f64) -> f32 {
        if t.is_nan() {
            return self.clamp_val(self.value);
        }
        let v = self.raw(t);
        if v.is_nan() {
            return self.value;
        }
        self.clamp_val(v)
    }

    /// The quantum from frame `frame` at `rate`, in Q16, without inputs.
    pub fn render(&self, frame: u64, rate: u32, out: &mut Values) {
        if rate == 0 {
            let v = q16(self.at(0.0));
            out.at.fill(v);
            out.constant = true;
            return;
        }
        if self.events.is_empty() {
            let v = q16(self.clamp_or_default(self.value));
            out.at.fill(v);
            out.constant = true;
            return;
        }
        if !self.meta_usable() {
            self.render_slow(frame, rate, out);
            return;
        }

        let rate_f = rate as f64;
        let t0 = frame as f64 / rate_f;
        let t_end = (frame + QUANTUM as u64) as f64 / rate_f;
        let n = self.events.len();

        // Fast path 1: past the end of the entire timeline -> O(1) (no binary search).
        let last = &self.events[n - 1];
        let last_max_ce = self.meta[n - 1].max_curve_end;
        if last.time < t0 && last.time * rate_f <= frame as f64 && last_max_ce <= t0 {
            if let Kind::Target(tau) = last.kind {
                let from = if n == 1 { self.value } else { self.meta[n - 2].pv_after };
                self.render_single_target(frame, rate_f, from, last.value, last.time, tau, out);
            } else {
                let v = q16(self.clamp_or_default(self.meta[n - 1].pv_after));
                out.at.fill(v);
                out.constant = true;
            }
            return;
        }

        // Single O(log N) binary search for the quantum start.
        let idx = self.partition_point_events(|e| e.time <= t0);
        let end_frame_f = (frame + QUANTUM as u64) as f64;
        let no_events_in_quantum = idx == n || {
            let next_t = self.events[idx].time;
            next_t > t_end && next_t * rate_f > end_frame_f
        };

        if no_events_in_quantum {
            if let Some(c) = self.find_first_active_curve(idx, t0) {
                if let Kind::Curve(ref values, dur) = self.events[c].kind {
                    let c_start = self.events[c].time;
                    if c_start + dur > t_end {
                        self.render_single_curve(frame, rate_f, values, c_start, dur, out);
                        return;
                    }
                }
            } else {
                if idx > 0 {
                    if let Kind::Target(tau) = self.events[idx - 1].kind {
                        let e = &self.events[idx - 1];
                        let from = if idx == 1 { self.value } else { self.meta[idx - 2].pv_after };
                        self.render_single_target(frame, rate_f, from, e.value, e.time, tau, out);
                        return;
                    }
                }

                let (pv, pt) = if idx == 0 {
                    (self.value, 0.0f64)
                } else {
                    let m = self.meta[idx - 1];
                    (m.pv_after, m.pt_after)
                };

                if idx < n {
                    let e = &self.events[idx];
                    match e.kind {
                        Kind::Linear => {
                            self.render_single_linear(frame, rate_f, pv, pt, e.value, e.time, out);
                            return;
                        }
                        Kind::Exp => {
                            self.render_single_exp(frame, rate_f, pv, pt, e.value, e.time, out);
                            return;
                        }
                        _ => {
                            let v = q16(self.clamp_or_default(pv));
                            out.at.fill(v);
                            out.constant = true;
                            return;
                        }
                    }
                } else {
                    let v = q16(self.clamp_or_default(pv));
                    out.at.fill(v);
                    out.constant = true;
                    return;
                }
            }
        }

        // General path: one or more events (or a curve boundary) occur within this quantum.
        self.render_general(frame, rate_f, idx, out);
    }

    #[inline]
    fn clamp_val(&self, v: f32) -> f32 {
        if self.min <= self.max {
            v.clamp(self.min, self.max)
        } else {
            v
        }
    }

    #[inline]
    fn clamp_or_default(&self, v: f32) -> f32 {
        if v.is_nan() {
            self.value
        } else {
            self.clamp_val(v)
        }
    }

    #[inline]
    fn meta_usable(&self) -> bool {
        if self.meta.len() != self.events.len() {
            return false;
        }
        if self.meta_base_bits == self.value.to_bits() {
            return true;
        }
        // If `self.value` was mutated directly, `meta[0..]` is still exact unless
        // `events[0]` depends on `self.value` (i.e. `Target` or an empty `Curve`).
        match self.events.front() {
            None => true,
            Some(e) => !matches!(e.kind, Kind::Target(_))
                && !matches!(e.kind, Kind::Curve(ref v, _) if v.is_empty()),
        }
    }

    fn sync_meta_before_mutation(&mut self) {
        if self.meta.len() != self.events.len() {
            self.rebuild_meta();
        } else if self.meta_base_bits != self.value.to_bits() {
            self.meta_base_bits = self.value.to_bits();
            if self.events.front().is_some_and(|e| {
                matches!(e.kind, Kind::Target(_))
                    || matches!(e.kind, Kind::Curve(ref v, _) if v.is_empty())
            }) {
                self.recompute_meta_from(0, 0);
            }
        }
    }

    fn rebuild_meta(&mut self) {
        self.meta.clear();
        self.meta.resize(self.events.len(), EventMeta::PLACEHOLDER);
        self.meta_base_bits = self.value.to_bits();
        let n = self.events.len();
        if n > 0 {
            self.recompute_meta_from(0, n - 1);
        }
    }

    fn enforce_cap(&mut self) {
        while self.events.len() > MAX_EVENTS {
            let popped = self.events.pop_front();
            self.meta.pop_front();
            let popped_active_curve = popped.is_some_and(|p| {
                matches!(p.kind, Kind::Curve(ref v, d) if !v.is_empty() && d > 0.0)
            });
            let front_depends_on_prev = self.events.front().is_some_and(|f| {
                matches!(f.kind, Kind::Target(_))
                    || matches!(f.kind, Kind::Curve(ref v, _) if v.is_empty())
            });
            if popped_active_curve || front_depends_on_prev {
                self.recompute_meta_from(0, 0);
            }
        }
    }

    fn recompute_meta_from(&mut self, start: usize, must_through: usize) {
        let n = self.events.len();
        if n == 0 {
            self.meta.clear();
            return;
        }
        debug_assert_eq!(self.meta.len(), n);
        let (mut pv, mut pt, mut max_ce) = if start == 0 {
            (self.value, 0.0f64, -1.0f64)
        } else {
            let m = self.meta[start - 1];
            (m.pv_after, m.pt_after, m.max_curve_end)
        };
        for i in start..n {
            let e = &self.events[i];
            let (next_pv, next_pt, next_ce) = match &e.kind {
                Kind::Set | Kind::Linear | Kind::Exp => (e.value, e.time, max_ce),
                Kind::Target(tau) => {
                    if let Some(next_ev) = self.events.get(i + 1) {
                        (
                            eval_target(pv, e.value, e.time, *tau, next_ev.time),
                            next_ev.time,
                            max_ce,
                        )
                    } else {
                        (pv, pt, max_ce)
                    }
                }
                Kind::Curve(values, dur) => {
                    if values.is_empty() {
                        (pv, pt, max_ce)
                    } else {
                        let end = e.time + *dur;
                        let ce = if *dur > 0.0 && end > max_ce { end } else { max_ce };
                        (values[values.len() - 1], end, ce)
                    }
                }
            };
            let updated = EventMeta {
                pv_after: next_pv,
                pt_after: next_pt,
                max_curve_end: next_ce,
            };
            let unchanged = i > must_through && {
                let cur = self.meta[i];
                cur.pv_after.to_bits() == updated.pv_after.to_bits()
                    && cur.pt_after.to_bits() == updated.pt_after.to_bits()
                    && cur.max_curve_end.to_bits() == updated.max_curve_end.to_bits()
            };
            self.meta[i] = updated;
            pv = next_pv;
            pt = next_pt;
            max_ce = next_ce;
            if unchanged {
                break;
            }
        }
    }

    #[inline]
    fn partition_point_events(&self, mut pred: impl FnMut(&Event) -> bool) -> usize {
        let (s0, s1) = self.events.as_slices();
        if s0.is_empty() {
            return s1.partition_point(pred);
        }
        if !pred(&s0[s0.len() - 1]) {
            s0.partition_point(pred)
        } else {
            s0.len() + s1.partition_point(pred)
        }
    }

    #[inline]
    fn find_first_active_curve(&self, limit: usize, t: f64) -> Option<usize> {
        if limit == 0 || self.meta[limit - 1].max_curve_end <= t {
            return None;
        }
        // Fast path: non-overlapping curve at `limit - 1` (avoids binary search).
        if limit == 1 || self.meta[limit - 2].max_curve_end <= t {
            return Some(limit - 1);
        }
        let (s0, s1) = self.meta.as_slices();
        let idx = if limit <= s0.len() {
            s0[..limit].partition_point(|m| m.max_curve_end <= t)
        } else if s0.is_empty() {
            s1[..limit].partition_point(|m| m.max_curve_end <= t)
        } else if s0[s0.len() - 1].max_curve_end > t {
            s0.partition_point(|m| m.max_curve_end <= t)
        } else {
            s0.len() + s1[..limit - s0.len()].partition_point(|m| m.max_curve_end <= t)
        };
        (idx < limit).then_some(idx)
    }

    fn raw(&self, t: f64) -> f32 {
        if self.events.is_empty() {
            return self.value;
        }
        if !self.meta_usable() {
            return self.raw_slow(t);
        }
        let idx = self.partition_point_events(|e| e.time <= t);
        self.raw_at_idx(t, idx)
    }

    #[inline]
    fn raw_at_idx(&self, t: f64, idx: usize) -> f32 {
        if let Some(c) = self.find_first_active_curve(idx, t) {
            if let Kind::Curve(ref values, dur) = self.events[c].kind {
                return eval_curve(values, self.events[c].time, dur, t);
            }
        }

        let (pv, pt) = if idx == 0 {
            (self.value, 0.0f64)
        } else {
            let last = &self.events[idx - 1];
            if let Kind::Target(tau) = last.kind {
                let from = if idx == 1 {
                    self.value
                } else {
                    self.meta[idx - 2].pv_after
                };
                return eval_target(from, last.value, last.time, tau, t);
            }
            let m = self.meta[idx - 1];
            (m.pv_after, m.pt_after)
        };

        let mut next_i = idx;
        while next_i < self.events.len() {
            let e = &self.events[next_i];
            match &e.kind {
                Kind::Linear | Kind::Exp => {
                    return eval_linear_or_exp(&e.kind, pv, pt, e.value, e.time, t);
                }
                Kind::Curve(values, _) if values.is_empty() => {
                    next_i += 1;
                }
                _ => return pv,
            }
        }
        pv
    }

    fn render_single_linear(
        &self,
        frame: u64,
        rate_f: f64,
        pv: f32,
        pt: f64,
        target_v: f32,
        target_t: f64,
        out: &mut Values,
    ) {
        let v0 = eval_linear_or_exp(&Kind::Linear, pv, pt, target_v, target_t, frame as f64 / rate_f);
        let v_end = eval_linear_or_exp(
            &Kind::Linear,
            pv,
            pt,
            target_v,
            target_t,
            (frame + QUANTUM as u64) as f64 / rate_f,
        );
        let q0 = q16(self.clamp_or_default(v0));
        let q_end = q16(self.clamp_or_default(v_end));
        if v0.is_finite() && v_end.is_finite() && q0 == q_end {
            out.at.fill(q0);
            out.constant = true;
            return;
        }
        const STEP: usize = 16;
        let mut prev = q0;
        for k in 0..QUANTUM / STEP {
            let next = if k + 1 == QUANTUM / STEP {
                q_end
            } else {
                let t = (frame + ((k + 1) * STEP) as u64) as f64 / rate_f;
                q16(self.clamp_or_default(eval_linear_or_exp(
                    &Kind::Linear,
                    pv,
                    pt,
                    target_v,
                    target_t,
                    t,
                )))
            };
            fill_step(&mut out.at[k * STEP..(k + 1) * STEP], prev, next);
            prev = next;
        }
        out.constant = false;
    }

    fn render_single_exp(
        &self,
        frame: u64,
        rate_f: f64,
        pv: f32,
        pt: f64,
        target_v: f32,
        target_t: f64,
        out: &mut Values,
    ) {
        if pv == 0.0 || target_v == 0.0 || (pv < 0.0) != (target_v < 0.0) {
            let v = q16(self.clamp_or_default(pv));
            out.at.fill(v);
            out.constant = true;
            return;
        }
        let v0 = eval_linear_or_exp(&Kind::Exp, pv, pt, target_v, target_t, frame as f64 / rate_f);
        let v_end = eval_linear_or_exp(
            &Kind::Exp,
            pv,
            pt,
            target_v,
            target_t,
            (frame + QUANTUM as u64) as f64 / rate_f,
        );
        let q0 = q16(self.clamp_or_default(v0));
        let q_end = q16(self.clamp_or_default(v_end));
        if v0.is_finite() && v_end.is_finite() && q0 == q_end {
            out.at.fill(q0);
            out.constant = true;
            return;
        }
        const STEP: usize = 16;
        let mut prev = q0;
        for k in 0..QUANTUM / STEP {
            let next = if k + 1 == QUANTUM / STEP {
                q_end
            } else {
                let t = (frame + ((k + 1) * STEP) as u64) as f64 / rate_f;
                q16(self.clamp_or_default(eval_linear_or_exp(
                    &Kind::Exp,
                    pv,
                    pt,
                    target_v,
                    target_t,
                    t,
                )))
            };
            fill_step(&mut out.at[k * STEP..(k + 1) * STEP], prev, next);
            prev = next;
        }
        out.constant = false;
    }

    fn render_single_target(
        &self,
        frame: u64,
        rate_f: f64,
        from: f32,
        target_v: f32,
        start_t: f64,
        tau: f64,
        out: &mut Values,
    ) {
        if tau <= 0.0 {
            let v = q16(self.clamp_or_default(target_v));
            out.at.fill(v);
            out.constant = true;
            return;
        }
        let v0 = eval_target(from, target_v, start_t, tau, frame as f64 / rate_f);
        let v_end = eval_target(
            from,
            target_v,
            start_t,
            tau,
            (frame + QUANTUM as u64) as f64 / rate_f,
        );
        let q0 = q16(self.clamp_or_default(v0));
        let q_end = q16(self.clamp_or_default(v_end));
        if v0.is_finite() && v_end.is_finite() && q0 == q_end {
            out.at.fill(q0);
            out.constant = true;
            return;
        }
        const STEP: usize = 16;
        let mut prev = q0;
        for k in 0..QUANTUM / STEP {
            let next = if k + 1 == QUANTUM / STEP {
                q_end
            } else {
                let t = (frame + ((k + 1) * STEP) as u64) as f64 / rate_f;
                q16(self.clamp_or_default(eval_target(from, target_v, start_t, tau, t)))
            };
            fill_step(&mut out.at[k * STEP..(k + 1) * STEP], prev, next);
            prev = next;
        }
        out.constant = false;
    }

    fn render_single_curve(
        &self,
        frame: u64,
        rate_f: f64,
        values: &[f32],
        start_t: f64,
        dur: f64,
        out: &mut Values,
    ) {
        const STEP: usize = 16;
        let mut prev = q16(self.clamp_or_default(eval_curve(
            values,
            start_t,
            dur,
            frame as f64 / rate_f,
        )));
        let first = prev;
        let mut all = true;
        for k in 0..QUANTUM / STEP {
            let t = (frame + ((k + 1) * STEP) as u64) as f64 / rate_f;
            let next = q16(self.clamp_or_default(eval_curve(values, start_t, dur, t)));
            all &= next == first;
            fill_step(&mut out.at[k * STEP..(k + 1) * STEP], prev, next);
            prev = next;
        }
        out.constant = all;
    }

    fn render_general(&self, frame: u64, rate_f: f64, mut idx: usize, out: &mut Values) {
        // Exact every 16 frames, linear between: a set lands within a third of a ms.
        const STEP: usize = 16;
        let n = self.events.len();
        let frame_f = frame as f64;
        let t0 = frame_f / rate_f;
        // Derive `set_cursor` (first index with `e.time * rate_f > frame_f`) in O(1)
        // from `idx` (first index with `e.time > frame_f / rate_f`), adjusting for any
        // 1-ULP rounding difference between division and multiplication.
        let mut set_cursor = idx;
        while set_cursor > 0 && self.events[set_cursor - 1].time * rate_f > frame_f {
            set_cursor -= 1;
        }
        while set_cursor < n && self.events[set_cursor].time * rate_f <= frame_f {
            set_cursor += 1;
        }

        let mut prev = q16(self.clamp_or_default(self.raw_at_idx(t0, idx)));
        let first = prev;
        let mut all = true;

        for k in 0..QUANTUM / STEP {
            let step_base = frame + (k * STEP) as u64;
            let hi_frame = frame + ((k + 1) * STEP) as u64;
            let hi_f = hi_frame as f64;

            // A set (a jump) lands on its own step rather than sliding into it.
            let mut jump = false;
            while set_cursor < n {
                let e = &self.events[set_cursor];
                if e.time * rate_f > hi_f {
                    break;
                }
                if e.kind == Kind::Set {
                    jump = true;
                }
                set_cursor += 1;
            }

            if jump {
                out.at[k * STEP] = prev;
                for j in 1..STEP {
                    let tj = (step_base + j as u64) as f64 / rate_f;
                    while idx < n && self.events[idx].time <= tj {
                        idx += 1;
                    }
                    out.at[k * STEP + j] = q16(self.clamp_or_default(self.raw_at_idx(tj, idx)));
                }
                let t_next = hi_f / rate_f;
                while idx < n && self.events[idx].time <= t_next {
                    idx += 1;
                }
                let next = q16(self.clamp_or_default(self.raw_at_idx(t_next, idx)));
                all &= next == first;
                prev = next;
            } else {
                let t_next = hi_f / rate_f;
                while idx < n && self.events[idx].time <= t_next {
                    idx += 1;
                }
                let next = q16(self.clamp_or_default(self.raw_at_idx(t_next, idx)));
                all &= next == first;
                fill_step(&mut out.at[k * STEP..(k + 1) * STEP], prev, next);
                prev = next;
            }
        }
        out.constant = all;
    }

    /// Fallback linear evaluator used only if `pub events` or `pub value` (with a
    /// leading `Target`) was mutated directly without going through `Param` methods.
    fn raw_slow(&self, t: f64) -> f32 {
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
                        return eval_linear_or_exp(&e.kind, pv, pt, e.value, e.time, t);
                    }
                    pv = e.value;
                    pt = e.time;
                }
                Kind::Target(tau) => {
                    if t < e.time {
                        return pv;
                    }
                    let from = pv;
                    match ev.get(i + 1) {
                        Some(n) if t >= n.time => {
                            pv = eval_target(from, e.value, e.time, *tau, n.time);
                            pt = n.time;
                        }
                        _ => return eval_target(from, e.value, e.time, *tau, t),
                    }
                }
                Kind::Curve(values, dur) => {
                    if values.is_empty() {
                        continue;
                    }
                    if t < e.time {
                        return pv;
                    }
                    let end = e.time + dur;
                    if t < end && *dur > 0.0 {
                        return eval_curve(values, e.time, *dur, t);
                    }
                    pv = values[values.len() - 1];
                    pt = end;
                }
            }
        }
        pv
    }

    fn render_slow(&self, frame: u64, rate: u32, out: &mut Values) {
        const STEP: usize = 16;
        let rate_f = rate as f64;
        let mut prev = q16(self.at(frame as f64 / rate_f));
        let first = prev;
        let mut all = true;
        for k in 0..QUANTUM / STEP {
            let next = q16(self.at((frame + ((k + 1) * STEP) as u64) as f64 / rate_f));
            all &= next == first;
            let jump = self.events.iter().any(|e| {
                e.kind == Kind::Set && {
                    let f = e.time * rate_f;
                    f > (frame + (k * STEP) as u64) as f64
                        && f <= (frame + ((k + 1) * STEP) as u64) as f64
                }
            });
            if jump {
                for j in 0..STEP {
                    out.at[k * STEP + j] =
                        q16(self.at((frame + (k * STEP + j) as u64) as f64 / rate_f));
                }
            } else {
                fill_step(&mut out.at[k * STEP..(k + 1) * STEP], prev, next);
            }
            prev = next;
        }
        out.constant = all;
    }
}

#[inline]
fn eval_linear_or_exp(kind: &Kind, pv: f32, pt: f64, target_v: f32, target_t: f64, t: f64) -> f32 {
    if t < pt {
        return pv;
    }
    let f = ((t - pt) / (target_t - pt).max(1e-12)) as f32;
    if *kind == Kind::Linear {
        pv + (target_v - pv) * f
    } else if pv == 0.0 || target_v == 0.0 || (pv < 0.0) != (target_v < 0.0) {
        pv
    } else {
        pv * libm::powf(target_v / pv, f)
    }
}

#[inline]
fn eval_target(from: f32, target_v: f32, start_t: f64, tau: f64, at: f64) -> f32 {
    if tau <= 0.0 {
        target_v
    } else {
        target_v + (from - target_v) * libm::exp(-(at - start_t) / tau) as f32
    }
}

#[inline]
fn eval_curve(values: &[f32], start_t: f64, dur: f64, t: f64) -> f32 {
    let pos = (t - start_t) / dur * (values.len() - 1) as f64;
    let k = (pos as usize).min(values.len() - 1);
    let f = (pos - k as f64) as f32;
    let a = values[k];
    let b = values.get(k + 1).copied().unwrap_or(a);
    a + (b - a) * f
}

#[inline]
fn fill_step(dst: &mut [i32], prev: i32, next: i32) {
    if prev == next {
        dst.fill(prev);
    } else {
        let diff = next as i64 - prev as i64;
        for (j, slot) in dst.iter_mut().enumerate() {
            *slot = (prev as i64 + diff * j as i64 / 16) as i32;
        }
    }
}

/// A float as Q16, saturating.
pub fn q16(v: f32) -> i32 {
    let x = v * 65536.0;
    if x >= i32::MAX as f32 {
        i32::MAX
    } else if x <= i32::MIN as f32 {
        i32::MIN
    } else {
        x as i32
    }
}
