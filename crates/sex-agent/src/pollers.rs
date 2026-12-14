// SPDX-License-Identifier: GPL-3.0-only
//! Declarative HTTP cron poller engine supporting `tweet-fetcher`, `iss-proxy`,
//! RSS/webhook triggers, exponential backoff, dedup cache, and `Denim`
//! `AggressiveIdle` sleep hints between ticks.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::json_escape;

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

/// Bounded FNV-1a 64-bit deduplication cache.
#[derive(Clone, Debug)]
pub struct DedupCache {
    capacity: usize,
    order: VecDeque<u64>,
    seen: BTreeMap<u64, u64>,
}

impl DedupCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            order: VecDeque::new(),
            seen: BTreeMap::new(),
        }
    }

    /// Returns `true` if `key` is new and inserted, `false` if already present (duplicate).
    pub fn insert_if_new(&mut self, key: &str, now_ms: u64) -> bool {
        let h = fnv1a_64(key.as_bytes());
        if self.seen.contains_key(&h) {
            return false;
        }
        while self.order.len() >= self.capacity {
            if let Some(old) = self.order.pop_front() {
                self.seen.remove(&old);
            }
        }
        self.order.push_back(h);
        self.seen.insert(h, now_ms);
        true
    }

    pub fn len(&self) -> usize {
        self.seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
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
            dedup: DedupCache::new(dedup_capacity),
            aggressive_idle_threshold_ms,
            idle_compressible_pages,
        }
    }

    /// Registers or replaces a declarative poller.
    pub fn register(&mut self, spec: PollerSpec, initial_run_ms: u64) {
        let id = spec.id.clone();
        self.pollers.insert(
            id,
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
        );
    }

    /// Returns IDs of all enabled pollers due at `now_ms`.
    pub fn due_pollers(&self, now_ms: u64) -> Vec<String> {
        self.pollers
            .values()
            .filter(|p| p.spec.enabled && p.next_run_ms <= now_ms)
            .map(|p| p.spec.id.clone())
            .collect()
    }

    /// Records a successful poll, filters `item_keys` through the dedup cache,
    /// resets backoff, and schedules the next interval tick. Returns newly seen keys.
    pub fn record_success(
        &mut self,
        poller_id: &str,
        now_ms: u64,
        item_keys: &[&str],
    ) -> Result<Vec<String>, PollerError> {
        let entry = self
            .pollers
            .get_mut(poller_id)
            .ok_or(PollerError::NotFound)?;
        entry.last_run_ms = Some(now_ms);
        entry.last_error = None;
        entry.consecutive_failures = 0;
        entry.total_runs += 1;
        entry.next_run_ms = now_ms.saturating_add(entry.spec.interval_ms);

        let mut emitted = Vec::new();
        for &key in item_keys {
            let scoped = format!("{}:{}", poller_id, key);
            if self.dedup.insert_if_new(&scoped, now_ms) {
                entry.total_events_emitted += 1;
                emitted.push(key.to_string());
            } else {
                entry.dedup_hits += 1;
            }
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
        let entry = self
            .pollers
            .get_mut(poller_id)
            .ok_or(PollerError::NotFound)?;
        entry.last_run_ms = Some(now_ms);
        entry.last_error = Some(error_msg.into());
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        entry.total_runs += 1;
        let delay = entry.spec.backoff.delay_ms(entry.consecutive_failures);
        entry.next_run_ms = now_ms.saturating_add(delay);
        Ok(delay)
    }

    /// Computes the `Denim` power/compression sleep hint based on the earliest next due poller.
    pub fn next_sleep_hint(&self, now_ms: u64) -> DenimSleepHint {
        let earliest = self
            .pollers
            .values()
            .filter(|p| p.spec.enabled)
            .map(|p| p.next_run_ms)
            .min();
        match earliest {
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

    pub fn to_json(&self, now_ms: u64) -> String {
        let hint = self.next_sleep_hint(now_ms);
        let mut out = format!(
            "{{\"denim_hint\":\"{}\",\"sleep_ms\":{},\"dedup_entries\":{},\"pollers\":[",
            hint.mode_str(),
            hint.sleep_ms(),
            self.dedup.len()
        );
        for (i, p) in self.pollers.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"id\":\"{}\",\"name\":\"{}\",\"kind\":\"{}\",\"url\":\"{}\",\"interval_ms\":{},\"enabled\":{},\"next_run_ms\":{},\"failures\":{},\"runs\":{},\"emitted\":{},\"dedup_hits\":{}}}",
                json_escape(&p.spec.id),
                json_escape(&p.spec.name),
                p.spec.kind.as_str(),
                json_escape(&p.spec.url),
                p.spec.interval_ms,
                p.spec.enabled,
                p.next_run_ms,
                p.consecutive_failures,
                p.total_runs,
                p.total_events_emitted,
                p.dedup_hits
            ));
        }
        out.push_str("]}");
        out
    }
}
