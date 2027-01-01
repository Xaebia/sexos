// SPDX-License-Identifier: GPL-3.0-only
//! Send-side bandwidth estimate from transport-cc feedback, after Google Congestion Control
//! (draft-ietf-rmcat-gcc-02): a delay-based part (trendline of one-way delay growth,
//! adaptive threshold, AIMD rate) and a loss-based part, the target being the lower.
use crate::packet::SeqUnwrapper;
use crate::rtcp::TransportCc;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Usage {
    Normal,
    Over,
    Under,
}

fn fabs(x: f64) -> f64 {
    if x < 0.0 {
        -x
    } else {
        x
    }
}

#[derive(Clone, Copy)]
struct Sent {
    send_us: i64,
    size: usize,
    acked: bool,
}

/// Packets sent within 5 ms make one group.
#[derive(Clone, Copy)]
struct Group {
    first_send: i64,
    last_send: i64,
    last_arrival: i64,
}

const WINDOW: usize = 20;
const SENT_RING_INIT: usize = 2048;
const SENT_RING_MAX: usize = 16384;

pub struct BandwidthEstimator {
    unwrap: SeqUnwrapper,
    /// O(1) power-of-2 ring for in-flight sent packets `[sent_base, sent_base + cap)`.
    sent_ring: Vec<Option<(u64, Sent)>>,
    sent_base: u64,
    sent_count: usize,
    sent_max: u64,
    /// Sparse fallback (empty on normal streams).
    sent_overflow: BTreeMap<u64, Sent>,
    group: Option<Group>,
    prev_group: Option<Group>,
    // Trendline (inline ring, zero heap allocations).
    first_arrival: Option<i64>,
    acc_delay: f64,
    smoothed: f64,
    samples: [(f64, f64); WINDOW],
    samples_head: usize,
    samples_len: usize,
    num_deltas: u32,
    prev_trend: f64,
    // Overuse detector.
    threshold: f64,
    over_ms: f64,
    over_count: u32,
    last_update_ms: Option<f64>,
    pub usage: Usage,
    // AIMD.
    delay_bps: f64,
    increasing: bool,
    last_change_us: Option<i64>,
    link_bps: Option<f64>,
    // Loss.
    loss_bps: f64,
    last_loss_change_us: i64,
    pub last_loss: f64,
    // Acked bitrate over 500 ms of arrivals (O(1) running byte sum).
    acked: VecDeque<(i64, usize)>,
    acked_bytes: usize,
    pub min_bps: u32,
    pub max_bps: u32,
    /// Round-trip time, for the additive increase step.
    pub rtt_ms: u32,
}

impl BandwidthEstimator {
    pub fn new(start_bps: u32, min_bps: u32, max_bps: u32) -> BandwidthEstimator {
        let max_bps = max_bps.max(min_bps);
        BandwidthEstimator {
            unwrap: SeqUnwrapper::default(),
            sent_ring: Vec::new(),
            sent_base: 0,
            sent_count: 0,
            sent_max: 0,
            sent_overflow: BTreeMap::new(),
            group: None,
            prev_group: None,
            first_arrival: None,
            acc_delay: 0.0,
            smoothed: 0.0,
            samples: [(0.0, 0.0); WINDOW],
            samples_head: 0,
            samples_len: 0,
            num_deltas: 0,
            prev_trend: 0.0,
            threshold: 12.5,
            over_ms: -1.0,
            over_count: 0,
            last_update_ms: None,
            usage: Usage::Normal,
            delay_bps: start_bps as f64,
            increasing: true,
            last_change_us: None,
            link_bps: None,
            loss_bps: start_bps as f64,
            last_loss_change_us: 0,
            last_loss: 0.0,
            acked: VecDeque::new(),
            acked_bytes: 0,
            min_bps,
            max_bps,
            rtt_ms: 100,
        }
    }

    /// The bitrate the encoders together should aim for.
    pub fn target_bps(&self) -> u32 {
        let t = if self.delay_bps < self.loss_bps { self.delay_bps } else { self.loss_bps };
        (t as u32).clamp(self.min_bps, self.max_bps)
    }

    /// Bitrate the far end acknowledged receiving over the last 500 ms.
    pub fn acked_bps(&self) -> Option<f64> {
        let (a, b) = (self.acked.front()?, self.acked.back()?);
        let span = b.0.saturating_sub(a.0).max(1) as f64;
        if span < 100_000.0 {
            return None;
        }
        Some(self.acked_bytes as f64 * 8.0 * 1e6 / span)
    }

    fn promote_sent_overflow(&mut self) {
        if self.sent_overflow.is_empty() || self.sent_ring.is_empty() {
            return;
        }
        if self.sent_count == 0 {
            if let Some(&first) = self.sent_overflow.keys().next() {
                self.sent_base = first;
                self.sent_max = first;
            }
        }
        let cap = self.sent_ring.len();
        let mask = cap - 1;
        let cap_u64 = cap as u64;
        loop {
            let Some(&k) = self.sent_overflow.range(self.sent_base..).next().map(|(k, _)| k) else {
                break;
            };
            if k - self.sent_base >= cap_u64 {
                break;
            }
            if let Some(v) = self.sent_overflow.remove(&k) {
                let slot = &mut self.sent_ring[(k as usize) & mask];
                if slot.is_none() {
                    self.sent_count += 1;
                }
                *slot = Some((k, v));
                if self.sent_count == 1 || k > self.sent_max {
                    self.sent_max = k;
                }
            }
        }
    }

    fn grow_sent_ring(&mut self, target: usize) {
        let new_cap = target.next_power_of_two().clamp(SENT_RING_INIT, SENT_RING_MAX);
        if new_cap <= self.sent_ring.len() {
            return;
        }
        let mut next = alloc::vec![None; new_cap];
        let mask = new_cap - 1;
        for entry in self.sent_ring.iter().flatten() {
            next[(entry.0 as usize) & mask] = Some(*entry);
        }
        self.sent_ring = next;
        if !self.sent_overflow.is_empty() {
            self.promote_sent_overflow();
        }
    }

    fn evict_sent_first(&mut self) {
        if self.sent_count > 0 {
            let mask = self.sent_ring.len() - 1;
            let old_base = self.sent_base;
            let mut steps = 0usize;
            while steps < self.sent_ring.len() {
                if self.sent_ring[(self.sent_base as usize) & mask].is_some() {
                    break;
                }
                self.sent_base = self.sent_base.saturating_add(1);
                steps += 1;
            }
            if self.sent_overflow.keys().next().is_some_and(|&k| k < self.sent_base) {
                self.sent_overflow.pop_first();
                if self.sent_base != old_base && !self.sent_overflow.is_empty() {
                    self.promote_sent_overflow();
                }
                return;
            }
            self.sent_ring[(self.sent_base as usize) & mask] = None;
            self.sent_count -= 1;
            self.sent_base = self.sent_base.saturating_add(1);
            if !self.sent_overflow.is_empty() {
                self.promote_sent_overflow();
            }
        } else {
            self.sent_overflow.pop_first();
            if !self.sent_overflow.is_empty() {
                self.promote_sent_overflow();
            }
        }
    }

    #[inline]
    fn get_sent_mut(&mut self, s: u64) -> Option<&mut Sent> {
        if self.sent_count > 0
            && s >= self.sent_base
            && s - self.sent_base < self.sent_ring.len() as u64
        {
            let mask = self.sent_ring.len() - 1;
            if let Some(entry) = &mut self.sent_ring[(s as usize) & mask] {
                if entry.0 == s {
                    return Some(&mut entry.1);
                }
            }
            return None;
        }
        if !self.sent_overflow.is_empty() {
            self.sent_overflow.get_mut(&s)
        } else {
            None
        }
    }

    fn prune_sent_below(&mut self, floor: u64) {
        if self.sent_count > 0 && floor > self.sent_base {
            let cap = self.sent_ring.len() as u64;
            let mask = self.sent_ring.len() - 1;
            if floor > self.sent_max || floor.saturating_sub(self.sent_base) >= cap {
                for slot in &mut self.sent_ring {
                    *slot = None;
                }
                self.sent_count = 0;
            } else {
                for s in self.sent_base..floor {
                    if self.sent_ring[(s as usize) & mask].take().is_some() {
                        self.sent_count -= 1;
                    }
                }
                self.sent_base = floor;
            }
        }
        if !self.sent_overflow.is_empty() {
            while self.sent_overflow.first_key_value().is_some_and(|(&k, _)| k < floor) {
                self.sent_overflow.pop_first();
            }
            self.promote_sent_overflow();
        }
    }

    /// A packet carrying transport-wide sequence number `seq` left now.
    pub fn on_sent(&mut self, seq: u16, size: usize, now_us: i64) {
        let s = self.unwrap.unwrap(seq);
        let entry = Sent { send_us: now_us, size, acked: false };
        if self.sent_ring.is_empty() {
            self.sent_ring.resize(SENT_RING_INIT, None);
        }
        if self.sent_count == 0 && self.sent_overflow.is_empty() {
            let mask = self.sent_ring.len() - 1;
            self.sent_base = s;
            self.sent_max = s;
            self.sent_count = 1;
            self.sent_ring[(s as usize) & mask] = Some((s, entry));
            return;
        }
        if s >= self.sent_base {
            let diff = s - self.sent_base;
            if diff >= self.sent_ring.len() as u64
                && self.sent_ring.len() < SENT_RING_MAX
                && diff < SENT_RING_MAX as u64
            {
                self.grow_sent_ring((diff as usize) + 1);
            }
            if diff < self.sent_ring.len() as u64 {
                let mask = self.sent_ring.len() - 1;
                let slot = &mut self.sent_ring[(s as usize) & mask];
                if slot.is_none() {
                    self.sent_count += 1;
                }
                *slot = Some((s, entry));
                if s > self.sent_max {
                    self.sent_max = s;
                }
            } else {
                self.sent_overflow.insert(s, entry);
            }
        } else {
            self.sent_overflow.insert(s, entry);
        }
        while self.sent_count + self.sent_overflow.len() > 10_000 {
            self.evict_sent_first();
        }
    }

    pub fn on_feedback(&mut self, fb: &TransportCc, now_us: i64) {
        let (mut lost, mut total) = (0u32, 0u32);
        for (seq, arrival) in fb.arrivals_iter() {
            let s = self.unwrap.peek(seq);
            let Some(sent) = self.get_sent_mut(s) else { continue };
            if sent.acked {
                continue;
            }
            total += 1;
            let Some(at) = arrival else {
                lost += 1;
                continue;
            };
            sent.acked = true;
            let sent = *sent;
            self.acked.push_back((at, sent.size));
            self.acked_bytes = self.acked_bytes.saturating_add(sent.size);
            while self.acked.len() > 10_000
                || self.acked.front().map_or(false, |f| f.0 < at.saturating_sub(500_000))
            {
                if let Some((_, sz)) = self.acked.pop_front() {
                    self.acked_bytes = self.acked_bytes.saturating_sub(sz);
                }
            }
            self.on_arrival(sent.send_us, at, now_us);
        }
        if total > 0 {
            self.update_loss(lost as f64 / total as f64, now_us);
        }
        let max_k = if let Some(&k) = self.sent_overflow.keys().next_back() {
            if self.sent_count > 0 { k.max(self.sent_max) } else { k }
        } else if self.sent_count > 0 {
            self.sent_max
        } else {
            0
        };
        let floor = max_k.saturating_sub(2000);
        self.prune_sent_below(floor);
        self.update_rate(now_us);
    }

    fn on_arrival(&mut self, send: i64, arrival: i64, _now_us: i64) {
        match self.group.as_mut() {
            Some(g) if send.saturating_sub(g.first_send) <= 5_000 => {
                g.last_send = g.last_send.max(send);
                g.last_arrival = g.last_arrival.max(arrival);
                return;
            }
            Some(g) if send < g.first_send => return,
            _ => {}
        }
        if let (Some(prev), Some(cur)) = (self.prev_group, self.group) {
            let send_d = (cur.last_send as f64 - prev.last_send as f64) / 1000.0;
            let arr_d = (cur.last_arrival as f64 - prev.last_arrival as f64) / 1000.0;
            self.trendline(arr_d - send_d, cur.last_arrival);
        }
        self.prev_group = self.group;
        self.group = Some(Group { first_send: send, last_send: send, last_arrival: arrival });
    }

    /// Add one inter-group delay variation (ms) and classify the trend.
    fn trendline(&mut self, delta_ms: f64, arrival_us: i64) {
        if !delta_ms.is_finite() {
            return;
        }
        let first = *self.first_arrival.get_or_insert(arrival_us);
        let t_ms = (arrival_us as f64 - first as f64) / 1000.0;
        if !t_ms.is_finite() {
            return;
        }
        self.num_deltas = (self.num_deltas + 1).min(1000);
        self.acc_delay += delta_ms;
        self.smoothed = 0.9 * self.smoothed + 0.1 * self.acc_delay;
        let idx = (self.samples_head + self.samples_len) % WINDOW;
        self.samples[idx] = (t_ms, self.smoothed);
        if self.samples_len < WINDOW {
            self.samples_len += 1;
        } else {
            self.samples_head = (self.samples_head + 1) % WINDOW;
        }
        if self.samples_len < WINDOW {
            return;
        }
        const INV_W: f64 = 1.0 / (WINDOW as f64);
        let (mut sx, mut sy) = (0.0, 0.0);
        for &(x, y) in &self.samples {
            sx += x;
            sy += y;
        }
        let (mx, my) = (sx * INV_W, sy * INV_W);
        let (mut num, mut den) = (0.0, 0.0);
        for &(x, y) in &self.samples {
            let dx = x - mx;
            num += dx * (y - my);
            den += dx * dx;
        }
        let slope = if den == 0.0 { 0.0 } else { num / den };
        let trend = (self.num_deltas.min(60) as f64) * slope * 4.0;
        self.detect(trend, t_ms, delta_ms);
    }

    fn detect(&mut self, trend: f64, now_ms: f64, ts_delta_ms: f64) {
        if trend > self.threshold {
            if self.over_ms < 0.0 {
                self.over_ms = 0.0;
            }
            self.over_ms += fabs(ts_delta_ms).max(5.0);
            self.over_count += 1;
            if self.over_ms > 10.0 && self.over_count > 1 && trend >= self.prev_trend {
                self.over_ms = 0.0;
                self.over_count = 0;
                self.usage = Usage::Over;
            }
        } else if trend < -self.threshold {
            self.over_ms = -1.0;
            self.over_count = 0;
            self.usage = Usage::Under;
        } else {
            self.over_ms = -1.0;
            self.over_count = 0;
            self.usage = Usage::Normal;
        }
        self.prev_trend = trend;
        // Adapt the threshold toward |trend|, quickly down, slowly up.
        let last = self.last_update_ms.unwrap_or(now_ms);
        let dt = (now_ms - last).clamp(0.0, 100.0);
        self.last_update_ms = Some(now_ms);
        if fabs(trend) <= self.threshold + 15.0 {
            let k = if fabs(trend) < self.threshold { 0.039 } else { 0.0087 };
            self.threshold += k * (fabs(trend) - self.threshold) * dt;
            self.threshold = self.threshold.clamp(6.0, 600.0);
        }
    }

    fn update_rate(&mut self, now_us: i64) {
        let acked = self.acked_bps();
        let last = *self.last_change_us.get_or_insert(now_us);
        let dt_s = (now_us.saturating_sub(last).max(0) as f64 / 1e6).min(1.0);
        match self.usage {
            Usage::Over => {
                // Decrease once per round trip at most.
                if now_us.saturating_sub(last) >= (self.rtt_ms as i64 * 1000).max(100_000) || self.increasing {
                    let base = acked.unwrap_or(self.delay_bps);
                    let new = 0.85 * base;
                    if new < self.delay_bps {
                        self.delay_bps = new;
                    }
                    self.link_bps = Some(base);
                    self.increasing = false;
                    self.last_change_us = Some(now_us);
                }
            }
            Usage::Under => {
                self.last_change_us = Some(now_us);
            }
            Usage::Normal => {
                self.increasing = true;
                let near = self.link_bps.map_or(false, |l| self.delay_bps > 0.75 * l && self.delay_bps < 1.5 * l);
                let step = if near {
                    // About one packet per response time.
                    let rt = (self.rtt_ms as f64 + 100.0) / 1000.0;
                    1200.0 * 8.0 * dt_s / rt
                } else {
                    self.delay_bps * 0.08 * dt_s
                };
                self.delay_bps += step.max(0.0);
                if let Some(a) = acked {
                    self.delay_bps = self.delay_bps.min(1.5 * a + 10_000.0);
                }
                self.last_change_us = Some(now_us);
            }
        }
        if !self.delay_bps.is_finite() {
            self.delay_bps = self.min_bps as f64;
        }
        self.delay_bps = self.delay_bps.clamp(self.min_bps as f64, self.max_bps as f64);
    }

    fn update_loss(&mut self, loss: f64, now_us: i64) {
        if !loss.is_finite() {
            return;
        }
        self.last_loss = loss;
        if now_us.saturating_sub(self.last_loss_change_us) < 200_000 {
            return;
        }
        self.last_loss_change_us = now_us;
        if loss < 0.02 {
            self.loss_bps = (self.loss_bps * 1.05).max(self.delay_bps.min(self.loss_bps));
        } else if loss > 0.10 {
            self.loss_bps *= 1.0 - 0.5 * loss;
        }
        if !self.loss_bps.is_finite() {
            self.loss_bps = self.min_bps as f64;
        }
        self.loss_bps = self.loss_bps.clamp(self.min_bps as f64, self.max_bps as f64);
    }
}
