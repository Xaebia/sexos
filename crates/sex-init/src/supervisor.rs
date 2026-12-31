// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Runit-style runtime supervisor state machine with exponential backoff and
//! quarantine protection against tight crash loops.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::config::{RestartPolicy, ServiceEntry, ServiceTable};

/// Default base backoff when a restartable service has `backoff_ms == 0`.
pub const DEFAULT_BACKOFF_MS: u64 = 250;

/// Maximum exponential backoff cap (60 seconds).
pub const MAX_BACKOFF_MS: u64 = 60_000;

/// If a service stays running continuously for at least this long (60 seconds,
/// matching `CRASH_LOOP_TICKS` in `kernel/src/service_restart.rs`), its
/// consecutive crash counter resets on the next fault.
pub const HEALTHY_UPTIME_RESET_MS: u64 = 60_000;

/// Live lifecycle state of a supervised service or startup app.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServiceState {
    Down,
    Starting,
    Running,
    Backoff { retry_at_ms: u64, delay_ms: u64 },
    Quarantined { reason: String },
    Dormant,
}

impl ServiceState {
    pub fn short_label(&self) -> &'static str {
        match self {
            ServiceState::Down => "down",
            ServiceState::Starting => "starting",
            ServiceState::Running => "running",
            ServiceState::Backoff { .. } => "backoff",
            ServiceState::Quarantined { .. } => "quarantined",
            ServiceState::Dormant => "dormant",
        }
    }
}

/// Action emitted by the supervisor for the kernel or shell runtime to execute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SupervisorAction {
    Start { name: String },
    Stop { name: String },
    Quarantined { name: String, reason: String },
}

/// Per-service live runtime record tracked by [`Supervisor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeRecord {
    pub name: String,
    pub pd_id: Option<u32>,
    pub state: ServiceState,
    pub started_at_ms: u64,
    pub total_restarts: u32,
    pub consecutive_failures: u32,
    pub last_exit_code: Option<i32>,
    pub last_crash_ms: Option<u64>,
    pub desired_up: bool,
}

impl RuntimeRecord {
    pub fn new(name: &str, desired_up: bool) -> Self {
        Self {
            name: name.to_string(),
            pd_id: None,
            state: if desired_up {
                ServiceState::Down
            } else {
                ServiceState::Dormant
            },
            started_at_ms: 0,
            total_restarts: 0,
            consecutive_failures: 0,
            last_exit_code: None,
            last_crash_ms: None,
            desired_up,
        }
    }

    /// Current uptime in milliseconds (0 if not running).
    pub fn uptime_ms(&self, now_ms: u64) -> u64 {
        match self.state {
            ServiceState::Running => now_ms.saturating_sub(self.started_at_ms),
            _ => 0,
        }
    }
}

/// Runit-style supervisor state machine.
#[derive(Clone, Debug, Default)]
pub struct Supervisor {
    pub records: BTreeMap<String, RuntimeRecord>,
}

impl Supervisor {
    pub fn new() -> Self {
        Self {
            records: BTreeMap::new(),
        }
    }

    /// Initialize supervisor runtime records from a [`ServiceTable`].
    pub fn from_table(table: &ServiceTable) -> Self {
        let mut sup = Self::new();
        sup.sync_from_table(table);
        sup
    }

    /// Ensure every entry in `table` has a runtime record (without deleting
    /// existing runtime records, so `sv doctor` can detect orphaned records).
    pub fn sync_from_table(&mut self, table: &ServiceTable) {
        for entry in &table.entries {
            self.records
                .entry(entry.name.clone())
                .or_insert_with(|| RuntimeRecord::new(&entry.name, entry.enabled));
        }
    }

    pub fn record(&self, name: &str) -> Option<&RuntimeRecord> {
        self.records.get(name)
    }

    pub fn record_mut(&mut self, name: &str) -> Option<&mut RuntimeRecord> {
        self.records.get_mut(name)
    }

    /// Mark a service as started & running with a Protection Domain / PID.
    pub fn mark_running(&mut self, name: &str, pd_id: u32, now_ms: u64) {
        let rec = self
            .records
            .entry(name.to_string())
            .or_insert_with(|| RuntimeRecord::new(name, true));
        rec.pd_id = Some(pd_id);
        rec.state = ServiceState::Running;
        rec.started_at_ms = now_ms;
        rec.desired_up = true;
    }

    /// Request a service to come up (`sv up <name>`).
    pub fn request_up(&mut self, name: &str) -> SupervisorAction {
        let rec = self
            .records
            .entry(name.to_string())
            .or_insert_with(|| RuntimeRecord::new(name, true));
        rec.desired_up = true;
        rec.consecutive_failures = 0;
        rec.state = ServiceState::Starting;
        SupervisorAction::Start {
            name: name.to_string(),
        }
    }

    /// Request a service to stop (`sv down <name>`).
    pub fn request_down(&mut self, name: &str) -> SupervisorAction {
        let rec = self
            .records
            .entry(name.to_string())
            .or_insert_with(|| RuntimeRecord::new(name, false));
        rec.desired_up = false;
        rec.pd_id = None;
        rec.state = ServiceState::Down;
        SupervisorAction::Stop {
            name: name.to_string(),
        }
    }

    /// Request a clean restart (`sv restart <name>`), clearing any quarantine.
    pub fn request_restart(&mut self, name: &str) -> Vec<SupervisorAction> {
        let rec = self
            .records
            .entry(name.to_string())
            .or_insert_with(|| RuntimeRecord::new(name, true));
        let was_running = matches!(rec.state, ServiceState::Running | ServiceState::Starting);
        rec.desired_up = true;
        rec.consecutive_failures = 0;
        rec.pd_id = None;
        rec.state = ServiceState::Starting;
        let mut actions = Vec::new();
        if was_running {
            actions.push(SupervisorAction::Stop {
                name: name.to_string(),
            });
        }
        actions.push(SupervisorAction::Start {
            name: name.to_string(),
        });
        actions
    }

    /// Report that a supervised service or app exited with `exit_code` at `now_ms`.
    /// Applies the entry's [`RestartPolicy`], exponential backoff, healthy-uptime
    /// reset, and quarantine protection.
    pub fn report_exit(
        &mut self,
        entry: &ServiceEntry,
        exit_code: i32,
        now_ms: u64,
    ) -> Option<SupervisorAction> {
        let rec = self
            .records
            .entry(entry.name.clone())
            .or_insert_with(|| RuntimeRecord::new(&entry.name, entry.enabled));

        let uptime = rec.uptime_ms(now_ms);
        rec.pd_id = None;
        rec.last_exit_code = Some(exit_code);

        if !rec.desired_up {
            rec.state = ServiceState::Down;
            return None;
        }

        let should_restart = match entry.restart {
            RestartPolicy::Always => true,
            RestartPolicy::OnFailure => exit_code != 0,
            RestartPolicy::Never => false,
        };

        if !should_restart {
            rec.state = ServiceState::Down;
            return None;
        }

        // Long healthy uptime resets the crash-loop counter.
        if uptime >= HEALTHY_UPTIME_RESET_MS {
            rec.consecutive_failures = 0;
        }

        rec.consecutive_failures = rec.consecutive_failures.saturating_add(1);
        rec.last_crash_ms = Some(now_ms);

        // Enforce crash-loop quarantine once max_restarts is exceeded.
        if entry.max_restarts == 0 || rec.consecutive_failures > entry.max_restarts {
            let reason = format!(
                "crash loop ({} consecutive failures, limit {})",
                rec.consecutive_failures, entry.max_restarts
            );
            rec.state = ServiceState::Quarantined {
                reason: reason.clone(),
            };
            return Some(SupervisorAction::Quarantined {
                name: entry.name.clone(),
                reason,
            });
        }

        let delay_ms = compute_backoff_ms(entry.backoff_ms, rec.consecutive_failures);
        let retry_at_ms = now_ms.saturating_add(delay_ms);
        rec.state = ServiceState::Backoff {
            retry_at_ms,
            delay_ms,
        };
        None
    }

    /// Advance supervisor timers to `now_ms`, firing restarts for any service
    /// whose exponential backoff window has elapsed.
    pub fn tick(&mut self, now_ms: u64) -> Vec<SupervisorAction> {
        let mut actions = Vec::new();
        for rec in self.records.values_mut() {
            if !rec.desired_up {
                continue;
            }
            if let ServiceState::Backoff { retry_at_ms, .. } = rec.state {
                if now_ms >= retry_at_ms {
                    rec.total_restarts = rec.total_restarts.saturating_add(1);
                    rec.state = ServiceState::Starting;
                    actions.push(SupervisorAction::Start {
                        name: rec.name.clone(),
                    });
                }
            }
        }
        actions
    }

    /// Returns the earliest timestamp (`>= now_ms`) at which any supervised
    /// service needs scheduled action (exiting [`ServiceState::Backoff`]).
    ///
    /// Returns `None` when all services are steady/idle (`Running`, `Starting`,
    /// `Down`, `Quarantined`, `Dormant`, or `!desired_up`), allowing the
    /// supervisor daemon to block indefinitely (0 Hz) until an IPC arrives.
    /// Returns `Some(now_ms)` when at least one backoff timer is already due
    /// or overdue.
    pub fn next_deadline_ms(&self, now_ms: u64) -> Option<u64> {
        let mut earliest: Option<u64> = None;
        for rec in self.records.values() {
            if !rec.desired_up {
                continue;
            }
            if let ServiceState::Backoff { retry_at_ms, .. } = rec.state {
                let due = retry_at_ms.max(now_ms);
                if due == now_ms {
                    return Some(now_ms);
                }
                earliest = Some(match earliest {
                    Some(cur) => cur.min(due),
                    None => due,
                });
            }
        }
        earliest
    }

    /// Clear quarantine on a service so it can be started again cleanly.
    pub fn unquarantine(&mut self, name: &str) -> bool {
        if let Some(rec) = self.records.get_mut(name) {
            if matches!(rec.state, ServiceState::Quarantined { .. }) {
                rec.consecutive_failures = 0;
                rec.state = ServiceState::Down;
                return true;
            }
        }
        false
    }
}

/// Compute exponential backoff delay in milliseconds:
/// `min(MAX_BACKOFF_MS, base * 2^(failures - 1))`.
/// If `base == 0`, falls back to [`DEFAULT_BACKOFF_MS`] to prevent tight loops.
pub fn compute_backoff_ms(base_backoff_ms: u64, consecutive_failures: u32) -> u64 {
    let base = if base_backoff_ms == 0 {
        DEFAULT_BACKOFF_MS
    } else {
        base_backoff_ms
    };
    let shift = consecutive_failures.saturating_sub(1).min(10);
    base.saturating_mul(1u64 << shift).min(MAX_BACKOFF_MS)
}
