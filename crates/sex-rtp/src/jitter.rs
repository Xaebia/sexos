// SPDX-License-Identifier: GPL-3.0-only
//! Receive side: a jitter buffer that orders packets, hands back whole frames, asks for
//! missing packets with NACK, and gives up on a frame after `max_delay_ms`; and the send
//! side's history so NACKed packets can be sent again.
use crate::packet::{Packet, SeqUnwrapper};
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug)]
pub struct JitterConfig {
    /// How long a gap may hold up later frames.
    pub max_delay_ms: u64,
    /// Audio: every packet is a frame. Video: a frame ends at the marker.
    pub frame_per_packet: bool,
    /// NACK attempts per missing packet; 0 turns NACK off.
    pub max_nacks: u32,
    /// Packets kept at most.
    pub capacity: usize,
}

impl JitterConfig {
    pub fn video() -> JitterConfig {
        JitterConfig { max_delay_ms: 500, frame_per_packet: false, max_nacks: 10, capacity: 2048 }
    }
    pub fn audio() -> JitterConfig {
        JitterConfig { max_delay_ms: 120, frame_per_packet: true, max_nacks: 0, capacity: 256 }
    }
}

/// Hard cap on tracked missing-sequence entries so sparse-seq floods cannot OOM NACK state.
pub const MAX_MISSING_NACKS: usize = 1024;
/// Hard cap on buffered payload bytes across the jitter buffer (16 MiB).
pub const MAX_BUFFER_BYTES: usize = 16 * 1024 * 1024;

struct Missing {
    last_nack: Option<u64>,
    tries: u32,
}

pub struct JitterBuffer {
    cfg: JitterConfig,
    unwrap: SeqUnwrapper,
    /// Power-of-2 ring buffer holding packets with `seq in [ring_base, ring_base + ring_cap)`.
    ring: Vec<Option<(u64, Packet, u64)>>,
    ring_cap: usize,
    ring_mask: usize,
    ring_base: u64,
    ring_count: usize,
    ring_max_seq: u64,
    /// Sparse overflow for sequence numbers `>= ring_base + ring_cap` (empty on normal streams).
    overflow: BTreeMap<u64, (Packet, u64)>,
    /// Cached minimum arrival timestamp across all buffered packets; invalidated lazily on removal.
    oldest_ts: Option<u64>,
    buffered_bytes: usize,
    next: Option<u64>,
    delivered: bool,
    missing: BTreeMap<u64, Missing>,
    /// Round-trip time for NACK spacing.
    pub rtt_ms: u64,
    /// Frames given up on; the receiver should send a PLI when this grows.
    pub lost_frames: u64,
    pub late_packets: u64,
}

impl JitterBuffer {
    pub fn new(cfg: JitterConfig) -> JitterBuffer {
        let ring_cap = cfg.capacity.next_power_of_two().clamp(16, 4096);
        JitterBuffer {
            cfg,
            unwrap: SeqUnwrapper::default(),
            ring: Vec::new(),
            ring_cap,
            ring_mask: ring_cap - 1,
            ring_base: 0,
            ring_count: 0,
            ring_max_seq: 0,
            overflow: BTreeMap::new(),
            oldest_ts: None,
            buffered_bytes: 0,
            next: None,
            delivered: false,
            missing: BTreeMap::new(),
            rtt_ms: 100,
            lost_frames: 0,
            late_packets: 0,
        }
    }

    #[inline]
    fn total_len(&self) -> usize {
        self.ring_count + self.overflow.len()
    }

    #[inline]
    fn contains_seq(&self, s: u64) -> bool {
        if self.ring_count > 0
            && s >= self.ring_base
            && s < self.ring_base.saturating_add(self.ring_cap as u64)
        {
            return self.ring[(s as usize) & self.ring_mask]
                .as_ref()
                .is_some_and(|e| e.0 == s);
        }
        !self.overflow.is_empty() && self.overflow.contains_key(&s)
    }

    #[inline]
    fn max_seq(&self) -> Option<u64> {
        if let Some(&k) = self.overflow.keys().next_back() {
            Some(k)
        } else if self.ring_count > 0 {
            Some(self.ring_max_seq)
        } else {
            None
        }
    }

    #[inline]
    fn get_packet(&self, s: u64) -> Option<&Packet> {
        if self.ring_count > 0
            && s >= self.ring_base
            && s < self.ring_base.saturating_add(self.ring_cap as u64)
        {
            return self.ring[(s as usize) & self.ring_mask]
                .as_ref()
                .filter(|e| e.0 == s)
                .map(|e| &e.1);
        }
        if !self.overflow.is_empty() {
            self.overflow.get(&s).map(|v| &v.0)
        } else {
            None
        }
    }

    fn promote_overflow(&mut self) {
        if self.overflow.is_empty() {
            return;
        }
        if self.ring.is_empty() {
            self.ring.resize_with(self.ring_cap, || None);
        }
        if self.ring_count == 0 {
            if let Some(&first) = self.overflow.keys().next() {
                self.ring_base = first;
                self.ring_max_seq = first;
            }
        }
        let cap = self.ring_cap as u64;
        loop {
            let Some(&k) = self.overflow.range(self.ring_base..).next().map(|(k, _)| k) else {
                break;
            };
            if k - self.ring_base >= cap {
                break;
            }
            if let Some((p, ts)) = self.overflow.remove(&k) {
                let slot = &mut self.ring[(k as usize) & self.ring_mask];
                if slot.is_none() {
                    self.ring_count += 1;
                }
                *slot = Some((k, p, ts));
                if self.ring_count == 1 || k > self.ring_max_seq {
                    self.ring_max_seq = k;
                }
            }
        }
    }

    fn advance_ring_base_to_occupied(&mut self) {
        if self.ring_count == 0 {
            self.promote_overflow();
            return;
        }
        let mut steps = 0usize;
        while steps < self.ring_cap {
            if self.ring[(self.ring_base as usize) & self.ring_mask].is_some() {
                break;
            }
            self.ring_base = self.ring_base.saturating_add(1);
            steps += 1;
        }
        if !self.overflow.is_empty() {
            self.promote_overflow();
        }
    }

    fn insert_packet(&mut self, s: u64, p: Packet, now_ms: u64) {
        if self.total_len() == 0 {
            self.oldest_ts = Some(now_ms);
        } else if let Some(o) = self.oldest_ts {
            if now_ms < o {
                self.oldest_ts = Some(now_ms);
            }
        }
        self.buffered_bytes = self.buffered_bytes.saturating_add(p.payload.len());
        if self.ring.is_empty() {
            self.ring.resize_with(self.ring_cap, || None);
        }
        if self.ring_count == 0 && self.overflow.is_empty() {
            self.ring_base = s;
            self.ring_max_seq = s;
            self.ring_count = 1;
            self.ring[(s as usize) & self.ring_mask] = Some((s, p, now_ms));
            return;
        }
        if s >= self.ring_base && s < self.ring_base.saturating_add(self.ring_cap as u64) {
            self.ring[(s as usize) & self.ring_mask] = Some((s, p, now_ms));
            if self.ring_count == 0 || s > self.ring_max_seq {
                self.ring_max_seq = s;
            }
            self.ring_count += 1;
        } else if s < self.ring_base {
            // Rare pre-delivery rewind: lower ring_base to `s`, spilling any out-of-range tail slots to overflow.
            let new_limit = s.saturating_add(self.ring_cap as u64);
            let old_base = self.ring_base;
            let old_max = self.ring_max_seq;
            let mut new_max = s;
            if self.ring_count > 0 && old_max >= new_limit {
                let start = new_limit.max(old_base);
                for seq in start..=old_max {
                    if let Some((k, pkt, ts)) = self.ring[(seq as usize) & self.ring_mask].take() {
                        self.ring_count -= 1;
                        self.overflow.insert(k, (pkt, ts));
                    }
                }
                if self.ring_count > 0 {
                    let mut scan = new_limit.saturating_sub(1);
                    loop {
                        if self.ring[(scan as usize) & self.ring_mask].is_some() {
                            new_max = scan;
                            break;
                        }
                        if scan <= old_base {
                            break;
                        }
                        scan -= 1;
                    }
                }
            } else if self.ring_count > 0 {
                new_max = old_max;
            }
            self.ring_base = s;
            self.ring[(s as usize) & self.ring_mask] = Some((s, p, now_ms));
            self.ring_count += 1;
            self.ring_max_seq = new_max;
        } else {
            self.overflow.insert(s, (p, now_ms));
        }
    }

    #[inline]
    fn remove_packet(&mut self, s: u64) -> Option<(Packet, u64)> {
        if self.ring_count > 0
            && s >= self.ring_base
            && s < self.ring_base.saturating_add(self.ring_cap as u64)
        {
            let idx = (s as usize) & self.ring_mask;
            if self.ring[idx].as_ref().is_some_and(|e| e.0 == s) {
                let (_, p, ts) = self.ring[idx].take().unwrap();
                self.ring_count -= 1;
                self.buffered_bytes = self.buffered_bytes.saturating_sub(p.payload.len());
                if self.oldest_ts == Some(ts) {
                    self.oldest_ts = None;
                }
                if s == self.ring_base {
                    self.ring_base = self.ring_base.saturating_add(1);
                    if !self.overflow.is_empty() {
                        self.promote_overflow();
                    }
                } else if self.ring_count == 0 && !self.overflow.is_empty() {
                    self.promote_overflow();
                }
                if self.ring_count == 0 && self.overflow.is_empty() {
                    self.oldest_ts = None;
                }
                return Some((p, ts));
            }
        }
        if !self.overflow.is_empty() {
            if let Some((p, ts)) = self.overflow.remove(&s) {
                self.buffered_bytes = self.buffered_bytes.saturating_sub(p.payload.len());
                if self.oldest_ts == Some(ts) {
                    self.oldest_ts = None;
                }
                return Some((p, ts));
            }
        }
        None
    }

    fn pop_first_packet(&mut self) -> Option<(u64, Packet, u64)> {
        if self.ring_count > 0 {
            self.advance_ring_base_to_occupied();
            let idx = (self.ring_base as usize) & self.ring_mask;
            let (k, p, ts) = self.ring[idx].take()?;
            self.ring_count -= 1;
            self.ring_base = self.ring_base.saturating_add(1);
            self.buffered_bytes = self.buffered_bytes.saturating_sub(p.payload.len());
            if self.oldest_ts == Some(ts) {
                self.oldest_ts = None;
            }
            if !self.overflow.is_empty() {
                self.promote_overflow();
            }
            return Some((k, p, ts));
        }
        if let Some((k, (p, ts))) = self.overflow.pop_first() {
            self.buffered_bytes = self.buffered_bytes.saturating_sub(p.payload.len());
            if self.oldest_ts == Some(ts) {
                self.oldest_ts = None;
            }
            return Some((k, p, ts));
        }
        None
    }

    fn oldest_timestamp(&mut self) -> Option<u64> {
        if self.total_len() == 0 {
            return None;
        }
        if let Some(ts) = self.oldest_ts {
            return Some(ts);
        }
        let mut min_ts = u64::MAX;
        if self.ring_count > 0 {
            let mut found = 0usize;
            let mut seq = self.ring_base;
            let end = self.ring_max_seq;
            while seq <= end && found < self.ring_count {
                if let Some((_, _, ts)) = self.ring[(seq as usize) & self.ring_mask] {
                    if ts < min_ts {
                        min_ts = ts;
                    }
                    found += 1;
                }
                if seq == u64::MAX {
                    break;
                }
                seq += 1;
            }
        }
        for (_, ts) in self.overflow.values() {
            if *ts < min_ts {
                min_ts = *ts;
            }
        }
        self.oldest_ts = Some(min_ts);
        Some(min_ts)
    }

    #[inline]
    fn prune_missing_below(&mut self, threshold: u64) {
        if !self.missing.is_empty() {
            while self.missing.first_key_value().is_some_and(|(&k, _)| k < threshold) {
                self.missing.pop_first();
            }
        }
    }

    fn insert_missing(&mut self, seq: u64) {
        self.missing.insert(seq, Missing { last_nack: None, tries: 0 });
        while self.missing.len() > MAX_MISSING_NACKS {
            self.missing.pop_first();
        }
    }

    pub fn push(&mut self, p: Packet, now_ms: u64) {
        if p.payload.len() > MAX_BUFFER_BYTES {
            self.late_packets = self.late_packets.saturating_add(1);
            return;
        }
        let s = self.unwrap.unwrap(p.seq);
        let mut next = *self.next.get_or_insert(s);
        if s < next && !self.delivered && next - s < 512 {
            // Before the first frame goes out, the stream starts at the lowest seen.
            if self.cfg.max_nacks > 0 {
                for m in s.saturating_add(1)..next {
                    if !self.contains_seq(m) {
                        self.insert_missing(m);
                    }
                }
            }
            self.next = Some(s);
            next = s;
        }
        if s < next || self.contains_seq(s) {
            self.late_packets = self.late_packets.saturating_add(1);
            return;
        }
        let top = self.max_seq().map_or(next, |t| t.saturating_add(1)).max(next);
        if self.cfg.max_nacks > 0 && s > top {
            for m in top..s.min(top.saturating_add(512)) {
                self.insert_missing(m);
            }
        }
        if !self.missing.is_empty() {
            self.missing.remove(&s);
        }
        self.insert_packet(s, p, now_ms);
        while self.total_len() > self.cfg.capacity || self.buffered_bytes > MAX_BUFFER_BYTES {
            let Some((k, _, _)) = self.pop_first_packet() else { break };
            let new_next = k.saturating_add(1);
            self.next = Some(new_next);
            self.prune_missing_below(new_next);
        }
    }

    /// The next complete frame's packets, in order.
    pub fn pop(&mut self, now_ms: u64) -> Option<Vec<Packet>> {
        loop {
            let n = self.next?;
            if self.cfg.frame_per_packet {
                if let Some((p, _)) = self.remove_packet(n) {
                    self.next = Some(n.saturating_add(1));
                    self.delivered = true;
                    return Some(alloc::vec![p]);
                }
            } else {
                let mut end = None;
                let mut k = n;
                while let Some(p) = self.get_packet(k) {
                    if p.marker {
                        end = Some(k);
                        break;
                    }
                    let Some(next_k) = k.checked_add(1) else { break };
                    k = next_k;
                }
                if let Some(e) = end {
                    let count = (e - n + 1) as usize;
                    let mut v = Vec::with_capacity(count);
                    for k in n..=e {
                        let (p, _) = self.remove_packet(k).unwrap();
                        v.push(p);
                    }
                    self.next = Some(e.saturating_add(1));
                    self.delivered = true;
                    return Some(v);
                }
            }
            // Head incomplete: wait, unless the oldest packet has waited too long.
            let oldest = self.oldest_timestamp()?;
            if now_ms.saturating_sub(oldest) < self.cfg.max_delay_ms {
                return None;
            }
            self.skip_frame(n);
        }
    }

    /// Drop the broken frame at the head: everything up to its marker.
    fn skip_frame(&mut self, n: u64) {
        if self.ring_count > 0 {
            self.advance_ring_base_to_occupied();
        }
        let first = if self.ring_count > 0 {
            self.ring_base
        } else if let Some(&k) = self.overflow.keys().next() {
            k
        } else {
            return;
        };
        let target_next = if self.cfg.frame_per_packet {
            Some(first)
        } else {
            // Through the broken frame's marker; without one, all we have of it.
            let mut marker_seq = None;
            if self.ring_count > 0 {
                let mut found = 0usize;
                let mut seq = self.ring_base;
                let end = self.ring_max_seq;
                while seq <= end && found < self.ring_count {
                    if let Some((k, ref p, _)) = self.ring[(seq as usize) & self.ring_mask] {
                        if p.marker {
                            marker_seq = Some(k);
                            break;
                        }
                        found += 1;
                    }
                    if seq == u64::MAX {
                        break;
                    }
                    seq += 1;
                }
            }
            if marker_seq.is_none() {
                marker_seq = self.overflow.iter().find(|(_, v)| v.0.marker).map(|(&k, _)| k);
            }
            let e = marker_seq.unwrap_or_else(|| self.max_seq().unwrap());
            e.checked_add(1)
        };
        match target_next {
            Some(t) => {
                if self.ring_count > 0 {
                    if t >= self.ring_base.saturating_add(self.ring_cap as u64) || t > self.ring_max_seq {
                        for seq in self.ring_base..=self.ring_max_seq {
                            if let Some((_, p, _)) = self.ring[(seq as usize) & self.ring_mask].take() {
                                self.buffered_bytes = self.buffered_bytes.saturating_sub(p.payload.len());
                            }
                            if seq == u64::MAX {
                                break;
                            }
                        }
                        self.ring_count = 0;
                    } else if t > self.ring_base {
                        for seq in self.ring_base..t {
                            if let Some((_, p, _)) = self.ring[(seq as usize) & self.ring_mask].take() {
                                self.ring_count -= 1;
                                self.buffered_bytes = self.buffered_bytes.saturating_sub(p.payload.len());
                            }
                        }
                        self.ring_base = t;
                    }
                }
                while self.overflow.first_key_value().is_some_and(|(&k, _)| k < t) {
                    if let Some((_, (p, _))) = self.overflow.pop_first() {
                        self.buffered_bytes = self.buffered_bytes.saturating_sub(p.payload.len());
                    }
                }
                self.promote_overflow();
                self.oldest_ts = None;
                self.prune_missing_below(t);
                self.next = Some(t.max(n));
            }
            None => {
                if self.ring_count > 0 {
                    for slot in &mut self.ring {
                        *slot = None;
                    }
                    self.ring_count = 0;
                }
                self.overflow.clear();
                self.buffered_bytes = 0;
                self.oldest_ts = None;
                self.missing.clear();
                self.next = Some(u64::MAX);
            }
        }
        self.delivered = true;
        self.lost_frames = self.lost_frames.saturating_add(1);
    }

    /// Sequence numbers to NACK now.
    pub fn nacks(&mut self, now_ms: u64) -> Vec<u16> {
        let next = self.next.unwrap_or(0);
        self.prune_missing_below(next);
        if self.missing.is_empty() {
            return Vec::new();
        }
        let (rtt, max) = (self.rtt_ms.max(5), self.cfg.max_nacks);
        let mut v = Vec::new();
        self.missing.retain(|&s, m| {
            if m.last_nack.map_or(true, |t| now_ms.saturating_sub(t) >= rtt) {
                if m.tries >= max {
                    return false;
                }
                m.tries += 1;
                m.last_nack = Some(now_ms);
                v.push(s as u16);
            }
            true
        });
        v
    }
}

const HISTORY_CAP: usize = 512;
const HISTORY_MASK: usize = HISTORY_CAP - 1;

/// One outgoing RTP stream: numbering, counters for sender reports, and an O(1) ring history for
/// retransmission on NACK.
pub struct RtpStream {
    pub ssrc: u32,
    pub payload_type: u8,
    pub seq: u16,
    pub packets_sent: u32,
    pub octets_sent: u32,
    history: Vec<Option<Packet>>,
}

impl RtpStream {
    pub fn new(ssrc: u32, payload_type: u8, first_seq: u16) -> RtpStream {
        RtpStream { ssrc, payload_type, seq: first_seq, packets_sent: 0, octets_sent: 0, history: Vec::new() }
    }

    /// Wrap a frame's payloads in RTP packets; the last gets the marker.
    pub fn packets(&mut self, payloads: Vec<Vec<u8>>, timestamp: u32) -> Vec<Packet> {
        let n = payloads.len();
        if n > 0 && self.history.is_empty() {
            self.history.resize_with(HISTORY_CAP, || None);
        }
        let mut v = Vec::with_capacity(n);
        for (i, payload) in payloads.into_iter().enumerate() {
            let p = Packet {
                marker: i + 1 == n,
                payload_type: self.payload_type,
                seq: self.seq,
                timestamp,
                ssrc: self.ssrc,
                payload,
                ..Packet::default()
            };
            let slot = (self.seq as usize) & HISTORY_MASK;
            self.seq = self.seq.wrapping_add(1);
            self.packets_sent = self.packets_sent.wrapping_add(1);
            self.octets_sent = self.octets_sent.wrapping_add(p.payload.len() as u32);
            self.history[slot] = Some(p.clone());
            v.push(p);
        }
        v
    }

    /// A sent packet again, for a NACK (O(1) ring lookup).
    #[inline]
    pub fn resend(&self, seq: u16) -> Option<&Packet> {
        if self.history.is_empty() {
            return None;
        }
        self.history[(seq as usize) & HISTORY_MASK]
            .as_ref()
            .filter(|p| p.seq == seq)
    }

    pub fn sender_report(&self, ntp: u64, rtp_ts: u32) -> crate::rtcp::Rtcp {
        crate::rtcp::Rtcp::SenderReport {
            ssrc: self.ssrc,
            ntp,
            rtp_ts,
            packets: self.packets_sent,
            octets: self.octets_sent,
            reports: Vec::new(),
        }
    }
}
