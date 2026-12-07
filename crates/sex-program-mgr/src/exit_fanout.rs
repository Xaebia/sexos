// SPDX-License-Identifier: GPL-3.0-only
//! Owner-exit watch subscriptions and fixed-holder ACK fanout with exponential
//! retry backoff.
//!
//! Matches `#1088` NVK owner-exit watch semantics so `sexgpu-nv`, `sexdisplay`,
//! `sexfiles`, `sexnet`, and `sexbell` immediately reclaim GPU loans, surfaces,
//! file handles, and sockets when a program crashes or exits.

use alloc::vec::Vec;

use crate::records::ProgramInstanceId;

/// Base retry backoff in ticks (matches `app_resources::gap`: `16 << tries.min(3)`).
pub const BACKOFF_BASE_TICKS: u64 = 16;
/// Maximum shift applied to `BACKOFF_BASE_TICKS` (16 -> 32 -> 64 -> 128 ticks).
pub const BACKOFF_MAX_SHIFT: u8 = 3;
/// Maximum concurrent dynamic owner-exit watchers per program incarnation.
pub const MAX_WATCHERS_PER_PROGRAM: usize = 16;

/// Role bit constants matching `sex_pdx::app_lifecycle`.
pub const ROLE_BIT_SHELL: u8 = 1 << 0;
pub const ROLE_BIT_DISPLAY: u8 = 1 << 1;
pub const ROLE_BIT_FILES: u8 = 1 << 2;
pub const ROLE_BIT_NET: u8 = 1 << 3;
pub const ROLE_BIT_BELL: u8 = 1 << 4;
pub const REQUIRED_FIXED_MASK: u8 =
    ROLE_BIT_SHELL | ROLE_BIT_DISPLAY | ROLE_BIT_FILES | ROLE_BIT_NET | ROLE_BIT_BELL;

/// Service identity participating in exit notifications.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ServiceRole {
    Shell,
    Display,
    Files,
    Net,
    Bell,
    GpuNv,
    Custom(u32),
}

/// Whether a subscription gates program reap or is an asynchronous owner-exit watch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchKind {
    /// Fixed desktop service whose ACK gates slot retirement/reuse.
    FixedHolder { ack_bit: u8 },
    /// Dynamic service watch (`#1088` NVK / GPU / resource lender) notified on exit.
    OwnerExitWatch,
}

/// Concrete notification message to be dispatched over ring-3 IPC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExitDispatch {
    pub watcher_pd: u32,
    pub role: ServiceRole,
    pub target: ProgramInstanceId,
    pub target_pd: u32,
    pub task_id: u32,
    /// `false` for fixed holders (`0`), `true` for dynamic watchers (`EXIT_WATCHED = 1`).
    pub is_watched: bool,
    pub attempt: u8,
}

/// Errors returned by `ExitNoticeFanout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FanoutError {
    InvalidWatcherPd,
    WatcherLimitReached,
    NotFound,
}

struct Subscription {
    target: ProgramInstanceId,
    target_pd: u32,
    task_id: u32,
    watcher_pd: u32,
    role: ServiceRole,
    kind: WatchKind,
    exited: bool,
    last_sent_tick: u64,
    tries: u8,
    sent: bool,
    acked: bool,
}

/// Computes the retry backoff in ticks after `tries` prior sends (16..=128 ticks).
pub const fn backoff_ticks(tries: u8) -> u64 {
    let shift = if tries > BACKOFF_MAX_SHIFT {
        BACKOFF_MAX_SHIFT
    } else {
        tries
    };
    BACKOFF_BASE_TICKS << shift
}

/// Coordinates fixed-holder ACK barriers and `#1088` owner-exit watch fanout.
pub struct ExitNoticeFanout {
    subs: Vec<Subscription>,
    triggered: Vec<ProgramInstanceId>,
}

impl ExitNoticeFanout {
    pub fn new() -> Self {
        Self {
            subs: Vec::new(),
            triggered: Vec::new(),
        }
    }

    /// Registers the fixed lifecycle holders (e.g. Shell, Display, Files, Net, Bell)
    /// for a newly launched program.
    pub fn register_fixed_holders(
        &mut self,
        target: ProgramInstanceId,
        target_pd: u32,
        task_id: u32,
        holders: &[(u32, ServiceRole, u8)],
    ) -> Result<(), FanoutError> {
        for &(watcher_pd, role, ack_bit) in holders {
            if watcher_pd == 0 {
                return Err(FanoutError::InvalidWatcherPd);
            }
            if self.subs.iter().any(|s| {
                s.target == target
                    && s.watcher_pd == watcher_pd
                    && matches!(s.kind, WatchKind::FixedHolder { .. })
            }) {
                continue;
            }
            self.subs.push(Subscription {
                target,
                target_pd,
                task_id,
                watcher_pd,
                role,
                kind: WatchKind::FixedHolder { ack_bit },
                exited: false,
                last_sent_tick: 0,
                tries: 0,
                sent: false,
                acked: false,
            });
        }
        Ok(())
    }

    /// Subscribes a dynamic owner-exit watcher (e.g. `sexgpu-nv`, `sexdisplay`,
    /// `sexfiles`, `sexnet`) to hear immediately when `target` exits.
    ///
    /// Idempotent if `(target, watcher_pd)` is already subscribed as a watcher.
    pub fn subscribe_watch(
        &mut self,
        target: ProgramInstanceId,
        target_pd: u32,
        task_id: u32,
        watcher_pd: u32,
        role: ServiceRole,
    ) -> Result<(), FanoutError> {
        if watcher_pd == 0 {
            return Err(FanoutError::InvalidWatcherPd);
        }
        if self.subs.iter().any(|s| {
            s.target == target
                && s.watcher_pd == watcher_pd
                && matches!(s.kind, WatchKind::OwnerExitWatch)
        }) {
            return Ok(());
        }
        let current_watchers = self
            .subs
            .iter()
            .filter(|s| s.target == target && matches!(s.kind, WatchKind::OwnerExitWatch))
            .count();
        if current_watchers >= MAX_WATCHERS_PER_PROGRAM {
            return Err(FanoutError::WatcherLimitReached);
        }
        let already_exited = self.triggered.contains(&target);
        self.subs.push(Subscription {
            target,
            target_pd,
            task_id,
            watcher_pd,
            role,
            kind: WatchKind::OwnerExitWatch,
            exited: already_exited,
            last_sent_tick: 0,
            tries: 0,
            sent: false,
            acked: false,
        });
        Ok(())
    }

    /// Triggers exit fanout for `target`, emitting immediate first-wave dispatches
    /// to every fixed holder and owner-exit watcher.
    ///
    /// Idempotent: calling `trigger_exit` a second time for the same `target`
    /// returns an empty vector so double-exit never causes a notification storm.
    pub fn trigger_exit(&mut self, target: ProgramInstanceId, now_tick: u64) -> Vec<ExitDispatch> {
        if self.triggered.contains(&target) {
            return Vec::new();
        }
        self.triggered.push(target);

        let mut out = Vec::new();
        for sub in &mut self.subs {
            if sub.target != target || sub.acked {
                continue;
            }
            sub.exited = true;
            sub.sent = true;
            sub.last_sent_tick = now_tick;
            sub.tries = 0;
            out.push(ExitDispatch {
                watcher_pd: sub.watcher_pd,
                role: sub.role,
                target: sub.target,
                target_pd: sub.target_pd,
                task_id: sub.task_id,
                is_watched: matches!(sub.kind, WatchKind::OwnerExitWatch),
                attempt: 0,
            });
        }
        out
    }

    /// Polls all exited, unacknowledged subscriptions and emits retries for those
    /// whose exponential backoff window (`16..=128` ticks) has elapsed.
    pub fn poll_retries(&mut self, now_tick: u64) -> Vec<ExitDispatch> {
        let mut out = Vec::new();
        for sub in &mut self.subs {
            if !sub.exited || sub.acked {
                continue;
            }
            if sub.sent && now_tick.wrapping_sub(sub.last_sent_tick) < backoff_ticks(sub.tries) {
                continue;
            }
            let next_tries = if sub.sent {
                sub.tries.saturating_add(1)
            } else {
                0
            };
            sub.sent = true;
            sub.tries = next_tries;
            sub.last_sent_tick = now_tick;
            out.push(ExitDispatch {
                watcher_pd: sub.watcher_pd,
                role: sub.role,
                target: sub.target,
                target_pd: sub.target_pd,
                task_id: sub.task_id,
                is_watched: matches!(sub.kind, WatchKind::OwnerExitWatch),
                attempt: next_tries,
            });
        }
        out
    }

    /// Acknowledges exit cleanup by `watcher_pd` for `target` (covers both fixed
    /// holder ACK and dynamic watcher `unwatch`).
    ///
    /// Returns `Ok(true)` if at least one subscription was newly acknowledged, or
    /// `Ok(false)` if already acknowledged.
    pub fn acknowledge(
        &mut self,
        target: ProgramInstanceId,
        watcher_pd: u32,
    ) -> Result<bool, FanoutError> {
        let mut found = false;
        let mut newly_acked = false;
        for sub in &mut self.subs {
            if sub.target == target && sub.watcher_pd == watcher_pd {
                found = true;
                if !sub.acked {
                    sub.acked = true;
                    newly_acked = true;
                }
            }
        }
        if !found {
            return Err(FanoutError::NotFound);
        }
        // Dynamic owner-exit watches are removed once acknowledged.
        self.subs.retain(|s| {
            !(s.target == target
                && s.watcher_pd == watcher_pd
                && matches!(s.kind, WatchKind::OwnerExitWatch)
                && s.acked)
        });
        Ok(newly_acked)
    }

    /// Marks a service as permanently gone/restarted so it never deadlocks retirement
    /// (matches `app_resources::gone`). Returns the number of subscriptions cleared.
    pub fn mark_service_gone(&mut self, watcher_pd: u32) -> usize {
        let mut cleared = 0;
        for sub in &mut self.subs {
            if sub.watcher_pd == watcher_pd && !sub.acked {
                sub.acked = true;
                cleared += 1;
            }
        }
        self.subs
            .retain(|s| !(s.watcher_pd == watcher_pd && matches!(s.kind, WatchKind::OwnerExitWatch)));
        cleared
    }

    /// Returns the bitmask of fixed holders that have acknowledged `target`.
    pub fn acked_fixed_mask(&self, target: ProgramInstanceId) -> u8 {
        let mut mask = 0u8;
        for sub in &self.subs {
            if sub.target == target && sub.acked {
                if let WatchKind::FixedHolder { ack_bit } = sub.kind {
                    mask |= ack_bit;
                }
            }
        }
        mask
    }

    /// Returns `true` when every fixed holder registered for `target` has acknowledged.
    pub fn all_fixed_acked(&self, target: ProgramInstanceId) -> bool {
        self.subs
            .iter()
            .filter(|s| s.target == target && matches!(s.kind, WatchKind::FixedHolder { .. }))
            .all(|s| s.acked)
    }

    /// Returns how many dynamic owner-exit watchers are still pending for `target`.
    pub fn pending_watchers(&self, target: ProgramInstanceId) -> usize {
        self.subs
            .iter()
            .filter(|s| {
                s.target == target
                    && matches!(s.kind, WatchKind::OwnerExitWatch)
                    && !s.acked
            })
            .count()
    }

    /// Purges all fixed-holder entries for a reaped program (dynamic watchers stay
    /// until they acknowledge or the watcher service is marked gone).
    pub fn purge_reaped(&mut self, target: ProgramInstanceId) {
        self.subs
            .retain(|s| !(s.target == target && matches!(s.kind, WatchKind::FixedHolder { .. })));
        if !self.subs.iter().any(|s| s.target == target) {
            self.triggered.retain(|&id| id != target);
        }
    }
}

impl Default for ExitNoticeFanout {
    fn default() -> Self {
        Self::new()
    }
}
