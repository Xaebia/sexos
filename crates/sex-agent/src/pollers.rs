// SPDX-License-Identifier: GPL-3.0-only
//! Declarative HTTP cron poller engine supporting `tweet-fetcher`, `iss-proxy`,
//! RSS/webhook triggers, exponential backoff, dedup cache, and `Denim`
//! `AggressiveIdle` sleep hints between ticks.

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::{push_bool, push_json_escaped, push_u32, push_u64, push_usize};

/// Built-in declarative poller kinds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PollerKind {
    TweetFetcher,
    IssProxy,
    RssFeed,
    WebhookTrigger,
    HttpPoll,
}

impl PollerKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::TweetFetcher => "tweet-fetcher",
            Self::IssProxy => "iss-proxy",
            Self::RssFeed => "rss-feed",
            Self::WebhookTrigger => "webhook-trigger",
            Self::HttpPoll => "http-poll",
        }
    }
}

/// Exponential backoff configuration for failed polls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackoffPolicy {
    pub base_ms: u64,
    pub max_ms: u64,
    pub multiplier: u32,
}

impl Default for BackoffPolicy {
    fn default() -> Self {
        Self {
            base_ms: 5_000,
            max_ms: 300_000,
            multiplier: 2,
        }
    }
}

impl BackoffPolicy {
    /// Computes the backoff delay for `consecutive_failures` (>= 1).
    pub fn delay_ms(&self, consecutive_failures: u32) -> u64 {
        if consecutive_failures == 0 {
            return 0;
        }
        let mut delay = self.base_ms;
        let mult = self.multiplier.max(1) as u64;
        for _ in 1..consecutive_failures {
            delay = delay.saturating_mul(mult).min(self.max_ms);
            if delay == self.max_ms {
                break;
            }
        }
        delay.min(self.max_ms)
    }
}

/// Bounded FNV-1a 64-bit deduplication cache with O(1) open-addressed
/// backward-shift lookup/eviction and zero tombstones.
#[derive(Clone, Debug)]
pub struct DedupCache {
    capacity: usize,
    order: VecDeque<u64>,
    slots: Vec<u64>,
    nonzero_len: usize,
    has_zero: bool,
}

impl DedupCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            order: VecDeque::new(),
            slots: Vec::new(),
            nonzero_len: 0,
            has_zero: false,
        }
    }

    #[inline]
    fn contains_hash(&self, h: u64) -> bool {
        if h == 0 {
            return self.has_zero;
        }
        if self.slots.is_empty() {
            return false;
        }
        let mask = self.slots.len() - 1;
        let mut i = (h as usize) & mask;
        loop {
            let cur = self.slots[i];
            if cur == 0 {
                return false;
            }
            if cur == h {
                return true;
            }
            i = (i + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() {
            16
        } else {
            self.slots.len() * 2
        };
        let mask = new_cap - 1;
        let mut next = vec![0u64; new_cap];
        for &v in &self.slots {
            if v != 0 {
                let mut i = (v as usize) & mask;
                while next[i] != 0 {
                    i = (i + 1) & mask;
                }
                next[i] = v;
            }
        }
        self.slots = next;
    }

    #[inline]
    fn insert_hash_raw(&mut self, h: u64) {
        if h == 0 {
            self.has_zero = true;
            return;
        }
        if (self.nonzero_len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut i = (h as usize) & mask;
        while self.slots[i] != 0 {
            i = (i + 1) & mask;
        }
        self.slots[i] = h;
        self.nonzero_len += 1;
    }

    #[inline]
    fn remove_hash_raw(&mut self, h: u64) {
        if h == 0 {
            self.has_zero = false;
            return;
        }
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut i = (h as usize) & mask;
        loop {
            let cur = self.slots[i];
            if cur == 0 {
                return;
            }
            if cur == h {
                break;
            }
            i = (i + 1) & mask;
        }
        let mut hole = i;
        let mut next = (hole + 1) & mask;
        loop {
            let val = self.slots[next];
            if val == 0 {
                self.slots[hole] = 0;
                break;
            }
            let ideal = (val as usize) & mask;
            if (hole.wrapping_sub(ideal) & mask) < (next.wrapping_sub(ideal) & mask) {
                self.slots[hole] = val;
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.nonzero_len -= 1;
    }

    #[inline]
    fn insert_hash_if_new(&mut self, h: u64) -> bool {
        if self.contains_hash(h) {
            return false;
        }
        while self.order.len() >= self.capacity {
            if let Some(old) = self.order.pop_front() {
                self.remove_hash_raw(old);
            }
        }
        self.order.push_back(h);
        self.insert_hash_raw(h);
        true
    }

    /// Returns `true` if `key` is new and inserted, `false` if already present (duplicate).
    pub fn insert_if_new(&mut self, key: &str, _now_ms: u64) -> bool {
        let h = fnv1a_64(key.as_bytes());
        self.insert_hash_if_new(h)
    }

    pub fn len(&self) -> usize {
        self.nonzero_len + usize::from(self.has_zero)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_OFFSET_BASIS, bytes)
}

/// Sleep hint emitted to SexOS `Denim` compressed-RAM power manager between ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenimSleepHint {
    /// A poller is due immediately; stay awake.
    Active,
    /// Short sleep before the next tick; keep working set uncompressed.
    LightIdle { sleep_ms: u64 },
    /// Extended idle gap; Denim may aggressively compress cold pages.
    AggressiveIdle {
        sleep_ms: u64,
        compressible_pages_hint: u32,
    },
}

impl DenimSleepHint {
    pub const fn mode_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::LightIdle { .. } => "light-idle",
            Self::AggressiveIdle { .. } => "aggressive-idle",
        }
    }

    pub const fn sleep_ms(&self) -> u64 {
        match self {
            Self::Active => 0,
            Self::LightIdle { sleep_ms } => *sleep_ms,
            Self::AggressiveIdle { sleep_ms, .. } => *sleep_ms,
        }
    }
}

/// Declarative specification for a cron poller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PollerSpec {
    pub id: String,
    pub name: String,
    pub kind: PollerKind,
    pub url: String,
    pub interval_ms: u64,
    pub backoff: BackoffPolicy,
    pub enabled: bool,
}

/// Runtime state for a registered poller.
#[derive(Clone, Debug)]
pub struct PollerEntry {
    pub spec: PollerSpec,
    pub next_run_ms: u64,
    pub last_run_ms: Option<u64>,
    pub last_error: Option<String>,
    pub consecutive_failures: u32,
    pub total_runs: u64,
    pub total_events_emitted: u64,
    pub dedup_hits: u64,
}

/// Errors from the poller engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PollerError {
    NotFound,
}

/// Declarative HTTP cron poller engine.
#[derive(Clone, Debug)]
pub struct PollerEngine {
    pollers: BTreeMap<String, PollerEntry>,
    /// Ordered `(next_run_ms, poller_id)` schedule for enabled pollers.
    schedule: BTreeSet<(u64, String)>,
    dedup: DedupCache,
    /// Idle gap >= this threshold triggers `DenimSleepHint::AggressiveIdle`.
    pub aggressive_idle_threshold_ms: u64,
    /// Estimated cold pages that can be handed to Denim when aggressively idle.
    pub idle_compressible_pages: u32,
}

impl Default for PollerEngine {
    fn default() -> Self {
        Self::new(4096, 15_000, 512)
    }
}

impl PollerEngine {
    pub fn new(
        dedup_capacity: usize,
        aggressive_idle_threshold_ms: u64,
        idle_compressible_pages: u32,
    ) -> Self {
        Self {
            pollers: BTreeMap::new(),
            schedule: BTreeSet::new(),
            dedup: DedupCache::new(dedup_capacity),
            aggressive_idle_threshold_ms,
            idle_compressible_pages,
        }
    }

    /// Registers or replaces a declarative poller.
    pub fn register(&mut self, spec: PollerSpec, initial_run_ms: u64) {
        let id = spec.id.clone();
        let enabled = spec.enabled;
        if let Some(old) = self.pollers.insert(
            id.clone(),
            PollerEntry {
                spec,
                next_run_ms: initial_run_ms,
                last_run_ms: None,
                last_error: None,
                consecutive_failures: 0,
                total_runs: 0,
                total_events_emitted: 0,
                dedup_hits: 0,
            },
        ) {
            if old.spec.enabled {
                self.schedule.remove(&(old.next_run_ms, old.spec.id));
            }
        }
        if enabled {
            self.schedule.insert((initial_run_ms, id));
        }
    }

    /// Returns IDs of all enabled pollers due at `now_ms`.
    pub fn due_pollers(&self, now_ms: u64) -> Vec<String> {
        let mut out = Vec::new();
        for (next_run_ms, id) in &self.schedule {
            if *next_run_ms > now_ms {
                break;
            }
            out.push(id.clone());
        }
        if out.len() > 1 {
            out.sort_unstable();
        }
        out
    }

    /// Records a successful poll, filters `item_keys` through the dedup cache,
    /// resets backoff, and schedules the next interval tick. Returns newly seen keys.
    pub fn record_success(
        &mut self,
        poller_id: &str,
        now_ms: u64,
        item_keys: &[&str],
    ) -> Result<Vec<String>, PollerError> {
        let (enabled, old_next, new_next, emitted) = {
            let entry = self
                .pollers
                .get_mut(poller_id)
                .ok_or(PollerError::NotFound)?;
            let old_next = entry.next_run_ms;
            let new_next = now_ms.saturating_add(entry.spec.interval_ms);
            entry.last_run_ms = Some(now_ms);
            entry.last_error = None;
            entry.consecutive_failures = 0;
            entry.total_runs += 1;
            entry.next_run_ms = new_next;

            let base_hash = fnv1a_64_update(fnv1a_64(poller_id.as_bytes()), b":");
            let mut emitted = Vec::new();
            for &key in item_keys {
                let h = fnv1a_64_update(base_hash, key.as_bytes());
                if self.dedup.insert_hash_if_new(h) {
                    entry.total_events_emitted += 1;
                    emitted.push(key.to_string());
                } else {
                    entry.dedup_hits += 1;
                }
            }
            (entry.spec.enabled, old_next, new_next, emitted)
        };
        if enabled && old_next != new_next {
            let id = String::from(poller_id);
            self.schedule.remove(&(old_next, id.clone()));
            self.schedule.insert((new_next, id));
        }
        Ok(emitted)
    }

    /// Records a failed poll and schedules the next retry using exponential backoff.
    pub fn record_failure(
        &mut self,
        poller_id: &str,
        now_ms: u64,
        error_msg: impl Into<String>,
    ) -> Result<u64, PollerError> {
        let (enabled, old_next, new_next, delay) = {
            let entry = self
                .pollers
                .get_mut(poller_id)
                .ok_or(PollerError::NotFound)?;
            let old_next = entry.next_run_ms;
            entry.last_run_ms = Some(now_ms);
            entry.last_error = Some(error_msg.into());
            entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
            entry.total_runs += 1;
            let delay = entry.spec.backoff.delay_ms(entry.consecutive_failures);
            let new_next = now_ms.saturating_add(delay);
            entry.next_run_ms = new_next;
            (entry.spec.enabled, old_next, new_next, delay)
        };
        if enabled && old_next != new_next {
            let id = String::from(poller_id);
            self.schedule.remove(&(old_next, id.clone()));
            self.schedule.insert((new_next, id));
        }
        Ok(delay)
    }

    /// Computes the `Denim` power/compression sleep hint based on the earliest next due poller.
    pub fn next_sleep_hint(&self, now_ms: u64) -> DenimSleepHint {
        match self.schedule.first().map(|(next, _)| *next) {
            None => DenimSleepHint::AggressiveIdle {
                sleep_ms: self.aggressive_idle_threshold_ms,
                compressible_pages_hint: self.idle_compressible_pages,
            },
            Some(next) if next <= now_ms => DenimSleepHint::Active,
            Some(next) => {
                let gap = next - now_ms;
                if gap >= self.aggressive_idle_threshold_ms {
                    DenimSleepHint::AggressiveIdle {
                        sleep_ms: gap,
                        compressible_pages_hint: self.idle_compressible_pages,
                    }
                } else {
                    DenimSleepHint::LightIdle { sleep_ms: gap }
                }
            }
        }
    }

    pub fn get(&self, poller_id: &str) -> Option<&PollerEntry> {
        self.pollers.get(poller_id)
    }

    pub fn dedup_len(&self) -> usize {
        self.dedup.len()
    }

    pub(crate) fn estimated_json_len(&self) -> usize {
        80 + self.pollers.len() * 224
    }

    pub(crate) fn write_json(&self, now_ms: u64, out: &mut String) {
        let hint = self.next_sleep_hint(now_ms);
        out.push_str("{\"denim_hint\":\"");
        out.push_str(hint.mode_str());
        out.push_str("\",\"sleep_ms\":");
        push_u64(out, hint.sleep_ms());
        out.push_str(",\"dedup_entries\":");
        push_usize(out, self.dedup.len());
        out.push_str(",\"pollers\":[");
        for (i, p) in self.pollers.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":\"");
            push_json_escaped(out, &p.spec.id);
            out.push_str("\",\"name\":\"");
            push_json_escaped(out, &p.spec.name);
            out.push_str("\",\"kind\":\"");
            out.push_str(p.spec.kind.as_str());
            out.push_str("\",\"url\":\"");
            push_json_escaped(out, &p.spec.url);
            out.push_str("\",\"interval_ms\":");
            push_u64(out, p.spec.interval_ms);
            out.push_str(",\"enabled\":");
            push_bool(out, p.spec.enabled);
            out.push_str(",\"next_run_ms\":");
            push_u64(out, p.next_run_ms);
            out.push_str(",\"failures\":");
            push_u32(out, p.consecutive_failures);
            out.push_str(",\"runs\":");
            push_u64(out, p.total_runs);
            out.push_str(",\"emitted\":");
            push_u64(out, p.total_events_emitted);
            out.push_str(",\"dedup_hits\":");
            push_u64(out, p.dedup_hits);
            out.push('}');
        }
        out.push_str("]}");
    }

    pub fn to_json(&self, now_ms: u64) -> String {
        let mut out = String::with_capacity(self.estimated_json_len());
        self.write_json(now_ms, &mut out);
        out
    }
}
