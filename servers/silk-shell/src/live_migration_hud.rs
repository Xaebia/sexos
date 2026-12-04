// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` + `alloc`, host-testable Live Migration & Hotswap HUD for Silk Shell.
//!
//! Provides a bounded, non-blocking toast/HUD banner queue (`MAX_TOASTS = 16`) that surfaces
//! live SexOS system events — server `hotswap`, kernel `SXKC` `hotswap`, instant rollback,
//! time-travel rewind, stream filter `graft`/`prune`, and X9 live migration progress — without
//! ever interrupting or stealing focus from the user's active window.
//!
//! Uses pure integer arithmetic only (compatible with `x86_64-sex.json` `+soft-float`),
//! `#![forbid(unsafe_code)]`, zero external dependencies, lock-screen privacy redaction, and
//! canonical SexOS UI terminology (`graft`, `prune`, `hotswap`, `Reboot`).

#![forbid(unsafe_code)]
#![allow(dead_code)]

#[cfg(test)]
extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Maximum number of concurrent toasts retained in the bounded HUD queue.
pub const MAX_TOASTS: usize = 16;

/// Default auto-expiry duration for informational HUD toasts (`3_000 ms`).
pub const INFO_DURATION_MS: u64 = 3_000;

/// Default auto-expiry duration for warning and rollback HUD toasts (`6_000 ms`).
pub const WARNING_DURATION_MS: u64 = 6_000;

/// Maximum progress value in permille (`1_000` == `100.0%`).
pub const MAX_PROGRESS_PERMILLE: u16 = 1_000;

/// Width in ASCII cells of the pure-integer progress bar rendered inside migration toasts.
const PROGRESS_BAR_CELLS: usize = 10;

/// Forbidden legacy terms disallowed in canonical SexOS UI surfaces.
const FORBIDDEN_LEGACY_TERMS: [&str; 4] = ["sudo", "uid 0", "hotwire", "inject"];

/// Severity tier for a Live Migration & Hotswap HUD toast.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HudSeverity {
    /// Routine live operation completion or progress update (`3_000 ms`).
    Info,
    /// Elevated attention event such as time-travel rewind or aborted migration (`6_000 ms`).
    Warning,
    /// Automatic instant rollback triggered after a canary or invariant fault (`6_000 ms`).
    Rollback,
}

impl HudSeverity {
    /// Returns the display duration in milliseconds for this severity tier.
    pub const fn duration_ms(self) -> u64 {
        match self {
            HudSeverity::Info => INFO_DURATION_MS,
            HudSeverity::Warning | HudSeverity::Rollback => WARNING_DURATION_MS,
        }
    }

    /// Returns the canonical short badge label for banner rendering.
    pub const fn badge(self) -> &'static str {
        match self {
            HudSeverity::Info => "INFO",
            HudSeverity::Warning => "WARN",
            HudSeverity::Rollback => "ROLLBACK",
        }
    }
}

/// Live system event displayed by the Silk Shell non-blocking HUD.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HudEventKind {
    /// A userspace server completed a live zero-Reboot `hotswap`.
    ServerHotswapCompleted {
        service: String,
        quiesce_us: u64,
        generation: u64,
    },
    /// The kernel completed a live `SXKC` `hotswap` handoff without a Reboot.
    KernelSxkcHotswapCompleted { handoff_us: u64, epoch: u64 },
    /// An automatic instant rollback restored a service to its prior healthy generation.
    InstantRollbackTriggered { service: String, reason: String },
    /// A service state was rewound to a prior deterministic snapshot.
    TimeTravelRewind {
        service: String,
        snapshot_id: u64,
        rewind_us: u64,
    },
    /// A live stream filter was grafted onto a service pipeline.
    FilterGrafted {
        service: String,
        filter_name: String,
    },
    /// A live stream filter was pruned from a service pipeline.
    FilterPruned {
        service: String,
        filter_name: String,
    },
    /// An X9 cross-node live migration reported integer permille progress (`0..=1_000`).
    X9MigrationProgress {
        service: String,
        target_node: String,
        progress_permille: u16,
    },
    /// An X9 cross-node live migration committed on the target node.
    X9MigrationCommitted {
        service: String,
        target_node: String,
    },
    /// An X9 cross-node live migration aborted cleanly while keeping the source live.
    X9MigrationAbortedSourceLive {
        service: String,
        target_node: String,
        reason: String,
    },
}

impl HudEventKind {
    /// Derives the default severity tier for this HUD event.
    pub const fn severity(&self) -> HudSeverity {
        match self {
            HudEventKind::ServerHotswapCompleted { .. }
            | HudEventKind::KernelSxkcHotswapCompleted { .. }
            | HudEventKind::FilterGrafted { .. }
            | HudEventKind::FilterPruned { .. }
            | HudEventKind::X9MigrationProgress { .. }
            | HudEventKind::X9MigrationCommitted { .. } => HudSeverity::Info,
            HudEventKind::TimeTravelRewind { .. }
            | HudEventKind::X9MigrationAbortedSourceLive { .. } => HudSeverity::Warning,
            HudEventKind::InstantRollbackTriggered { .. } => HudSeverity::Rollback,
        }
    }

    /// Normalizes numeric fields (such as clamping `progress_permille` to `0..=1_000`).
    fn normalized(mut self) -> Self {
        if let HudEventKind::X9MigrationProgress {
            ref mut progress_permille,
            ..
        } = self
        {
            *progress_permille = clamp_progress_permille(*progress_permille);
        }
        self
    }
}

/// Clamps a permille progress value into the valid integer range `0..=1_000`.
pub const fn clamp_progress_permille(permille: u16) -> u16 {
    if permille > MAX_PROGRESS_PERMILLE {
        MAX_PROGRESS_PERMILLE
    } else {
        permille
    }
}

/// Formats a clamped permille progress value (`0..=1_000`) into a pure-integer ASCII bar,
/// e.g. `[#####-----] 50.0%`.
pub fn format_progress_bar(permille: u16) -> String {
    let clamped = clamp_progress_permille(permille);
    let filled = (usize::from(clamped) * PROGRESS_BAR_CELLS) / usize::from(MAX_PROGRESS_PERMILLE);
    let empty = PROGRESS_BAR_CELLS.saturating_sub(filled);

    let mut bar = String::with_capacity(PROGRESS_BAR_CELLS + 10);
    bar.push('[');
    for _ in 0..filled {
        bar.push('#');
    }
    for _ in 0..empty {
        bar.push('-');
    }
    bar.push(']');

    let whole_pct = clamped / 10;
    let tenths_pct = clamped % 10;
    format!("{bar} {whole_pct}.{tenths_pct}%")
}

/// A queued non-blocking HUD toast entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HudToast {
    /// Monotonically increasing toast identifier.
    pub id: u64,
    /// Normalized event payload.
    pub event: HudEventKind,
    /// Derived severity tier controlling display duration.
    pub severity: HudSeverity,
    /// Enqueue timestamp in milliseconds.
    pub created_at_ms: u64,
    /// Auto-expiry timestamp in milliseconds (`created_at_ms.saturating_add(duration_ms)`).
    pub expires_at_ms: u64,
    /// Non-blocking HUD invariant: toasts never steal input focus.
    pub focus_stealing: bool,
}

/// A rendered HUD banner ready for Silk Shell compositing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedToast {
    /// Toast identifier matching `HudToast::id`.
    pub id: u64,
    /// Severity tier for banner styling.
    pub severity: HudSeverity,
    /// Short canonical headline.
    pub headline: String,
    /// Detail line (redacted when lock-screen privacy suppression is active).
    pub detail: String,
    /// Optional clamped permille progress (`0..=1_000`) for X9 migration events.
    pub progress_permille: Option<u16>,
    /// Optional pure-integer ASCII progress bar for X9 migration events.
    pub progress_bar: Option<String>,
    /// `true` if sensitive node/service details were redacted for the lock screen.
    pub redacted: bool,
    /// Expiry timestamp in milliseconds.
    pub expires_at_ms: u64,
}

impl RenderedToast {
    /// Formats this rendered toast into a single canonical banner line.
    pub fn to_banner_line(&self) -> String {
        match &self.progress_bar {
            Some(bar) => format!(
                "[{}] {} — {} {}",
                self.severity.badge(),
                self.headline,
                self.detail,
                bar
            ),
            None => format!(
                "[{}] {} — {}",
                self.severity.badge(),
                self.headline,
                self.detail
            ),
        }
    }
}

/// Audits a slice of rendered UI lines for forbidden legacy terms (case-insensitive).
///
/// Returns `Ok(())` when all lines use canonical SexOS terminology only, or `Err(term)` naming
/// the first forbidden term encountered.
pub fn audit_canonical_terminology_lines(lines: &[String]) -> Result<(), &'static str> {
    for line in lines {
        let lower = line.to_ascii_lowercase();
        for term in FORBIDDEN_LEGACY_TERMS {
            if lower.contains(term) {
                return Err(term);
            }
        }
    }
    Ok(())
}

/// Bounded, non-blocking Live Migration & Hotswap HUD queue for Silk Shell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveMigrationHud {
    toasts: Vec<HudToast>,
    next_id: u64,
    evicted_count: u64,
    expired_count: u64,
    /// When `true` (default), hides node names, service names, filter names, and reasons
    /// while the session is locked.
    pub suppress_sensitive_when_locked: bool,
    /// Always `true`: HUD banners never interrupt or steal focus from the active window.
    pub non_blocking: bool,
}

impl Default for LiveMigrationHud {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveMigrationHud {
    /// Creates a new empty `LiveMigrationHud` with fail-closed lock-screen redaction enabled.
    pub fn new() -> Self {
        Self::with_lock_suppression(true)
    }

    /// Creates a new empty `LiveMigrationHud` with explicit lock-screen suppression policy.
    pub fn with_lock_suppression(suppress_sensitive_when_locked: bool) -> Self {
        Self {
            toasts: Vec::new(),
            next_id: 1,
            evicted_count: 0,
            expired_count: 0,
            suppress_sensitive_when_locked,
            non_blocking: true,
        }
    }

    /// Enqueues a live event into the bounded HUD queue (`MAX_TOASTS = 16`).
    ///
    /// If the queue is already at capacity, the oldest toast is evicted (FIFO) and
    /// `evicted_count` is incremented. Returns the assigned toast ID.
    pub fn enqueue(&mut self, event: HudEventKind, now_ms: u64) -> u64 {
        let normalized = event.normalized();
        let severity = normalized.severity();
        let expires_at_ms = now_ms.saturating_add(severity.duration_ms());

        if self.toasts.len() >= MAX_TOASTS {
            self.toasts.remove(0);
            self.evicted_count = self.evicted_count.saturating_add(1);
        }

        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);

        self.toasts.push(HudToast {
            id,
            event: normalized,
            severity,
            created_at_ms: now_ms,
            expires_at_ms,
            focus_stealing: false,
        });

        id
    }

    /// Advances the auto-expiry timer to `now_ms`, removing all expired toasts
    /// (`now_ms >= toast.expires_at_ms`).
    ///
    /// Returns the number of expired toasts removed on this tick.
    pub fn tick(&mut self, now_ms: u64) -> usize {
        let before = self.toasts.len();
        self.toasts.retain(|toast| now_ms < toast.expires_at_ms);
        let removed = before.saturating_sub(self.toasts.len());
        self.expired_count = self.expired_count.saturating_add(removed as u64);
        removed
    }

    /// Dismisses a single toast by ID without stealing focus.
    /// Returns `true` if a toast with `toast_id` was removed.
    pub fn dismiss(&mut self, toast_id: u64) -> bool {
        if let Some(pos) = self.toasts.iter().position(|t| t.id == toast_id) {
            self.toasts.remove(pos);
            true
        } else {
            false
        }
    }

    /// Clears all active toasts from the HUD queue.
    pub fn clear(&mut self) {
        self.toasts.clear();
    }

    /// Returns the number of active toasts currently queued.
    pub fn len(&self) -> usize {
        self.toasts.len()
    }

    /// Returns `true` if no active toasts are queued.
    pub fn is_empty(&self) -> bool {
        self.toasts.is_empty()
    }

    /// Returns the total number of toasts evicted due to the `MAX_TOASTS` bound.
    pub fn evicted_count(&self) -> u64 {
        self.evicted_count
    }

    /// Returns the total number of toasts expired by `tick`.
    pub fn expired_count(&self) -> u64 {
        self.expired_count
    }

    /// Returns a read-only slice of active queued toasts.
    pub fn active_toasts(&self) -> &[HudToast] {
        &self.toasts
    }

    /// Renders all currently visible HUD toasts, applying lock-screen privacy redaction when
    /// `locked && self.suppress_sensitive_when_locked`.
    pub fn render_visible_toasts(&self, locked: bool) -> Vec<RenderedToast> {
        let redact = locked && self.suppress_sensitive_when_locked;
        self.toasts
            .iter()
            .map(|toast| render_single_toast(toast, redact))
            .collect()
    }

    /// Audits all rendered banners (in both unlocked and locked modes) to ensure strict
    /// adherence to canonical SexOS UI terminology (`graft`, `prune`, `hotswap`, `Reboot`)
    /// with zero forbidden legacy terms.
    pub fn audit_canonical_terminology(&self) -> Result<(), &'static str> {
        let mut lines = Vec::with_capacity(self.toasts.len() * 2);
        for toast in self.render_visible_toasts(false) {
            lines.push(toast.to_banner_line());
        }
        for toast in self.render_visible_toasts(true) {
            lines.push(toast.to_banner_line());
        }
        audit_canonical_terminology_lines(&lines)
    }
}

fn render_single_toast(toast: &HudToast, redact: bool) -> RenderedToast {
    let (headline, detail, progress_permille, progress_bar) = match &toast.event {
        HudEventKind::ServerHotswapCompleted {
            service,
            quiesce_us,
            generation,
        } => {
            if redact {
                (
                    String::from("Server hotswap completed"),
                    String::from("Service updated without Reboot"),
                    None,
                    None,
                )
            } else {
                (
                    format!("Server hotswap completed: {service}"),
                    format!("gen {generation}, quiesce {quiesce_us} us (zero Reboot)"),
                    None,
                    None,
                )
            }
        }
        HudEventKind::KernelSxkcHotswapCompleted { handoff_us, epoch } => {
            if redact {
                (
                    String::from("Kernel SXKC hotswap completed"),
                    String::from("Kernel handoff completed without Reboot"),
                    None,
                    None,
                )
            } else {
                (
                    format!("Kernel SXKC hotswap completed (epoch {epoch})"),
                    format!("handoff {handoff_us} us without Reboot"),
                    None,
                    None,
                )
            }
        }
        HudEventKind::InstantRollbackTriggered { service, reason } => {
            if redact {
                (
                    String::from("Instant rollback triggered"),
                    String::from("Service restored to prior healthy generation"),
                    None,
                    None,
                )
            } else {
                (
                    format!("Instant rollback triggered: {service}"),
                    format!("restored prior generation ({reason})"),
                    None,
                    None,
                )
            }
        }
        HudEventKind::TimeTravelRewind {
            service,
            snapshot_id,
            rewind_us,
        } => {
            if redact {
                (
                    String::from("Time-travel rewind completed"),
                    String::from("Service restored to prior snapshot"),
                    None,
                    None,
                )
            } else {
                (
                    format!("Time-travel rewind: {service}"),
                    format!("snapshot #{snapshot_id} in {rewind_us} us"),
                    None,
                    None,
                )
            }
        }
        HudEventKind::FilterGrafted {
            service,
            filter_name,
        } => {
            if redact {
                (
                    String::from("Filter graft applied"),
                    String::from("Live stream pipeline updated"),
                    None,
                    None,
                )
            } else {
                (
                    format!("Filter graft applied: {filter_name}"),
                    format!("grafted onto {service}"),
                    None,
                    None,
                )
            }
        }
        HudEventKind::FilterPruned {
            service,
            filter_name,
        } => {
            if redact {
                (
                    String::from("Filter prune applied"),
                    String::from("Live stream pipeline updated"),
                    None,
                    None,
                )
            } else {
                (
                    format!("Filter prune applied: {filter_name}"),
                    format!("pruned from {service}"),
                    None,
                    None,
                )
            }
        }
        HudEventKind::X9MigrationProgress {
            service,
            target_node,
            progress_permille,
        } => {
            let clamped = clamp_progress_permille(*progress_permille);
            let bar = format_progress_bar(clamped);
            if redact {
                (
                    String::from("X9 live migration in progress"),
                    String::from("Workload transfer underway"),
                    Some(clamped),
                    Some(bar),
                )
            } else {
                (
                    format!("X9 live migration: {service}"),
                    format!("transferring to {target_node}"),
                    Some(clamped),
                    Some(bar),
                )
            }
        }
        HudEventKind::X9MigrationCommitted {
            service,
            target_node,
        } => {
            let bar = format_progress_bar(MAX_PROGRESS_PERMILLE);
            if redact {
                (
                    String::from("X9 live migration committed"),
                    String::from("Workload transfer completed"),
                    Some(MAX_PROGRESS_PERMILLE),
                    Some(bar),
                )
            } else {
                (
                    format!("X9 live migration committed: {service}"),
                    format!("active on {target_node}"),
                    Some(MAX_PROGRESS_PERMILLE),
                    Some(bar),
                )
            }
        }
        HudEventKind::X9MigrationAbortedSourceLive {
            service,
            target_node,
            reason,
        } => {
            if redact {
                (
                    String::from("X9 live migration aborted"),
                    String::from("Source workload remains live"),
                    None,
                    None,
                )
            } else {
                (
                    format!("X9 live migration aborted: {service}"),
                    format!("target {target_node} declined ({reason}); source remains live"),
                    None,
                    None,
                )
            }
        }
    };

    RenderedToast {
        id: toast.id,
        severity: toast.severity,
        headline,
        detail,
        progress_permille,
        progress_bar,
        redacted: redact,
        expires_at_ms: toast.expires_at_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_01_default_hud_state_and_non_blocking_invariant() {
        let hud = LiveMigrationHud::new();
        assert!(hud.is_empty());
        assert_eq!(hud.len(), 0);
        assert_eq!(hud.evicted_count(), 0);
        assert_eq!(hud.expired_count(), 0);
        assert!(hud.suppress_sensitive_when_locked);
        assert!(hud.non_blocking);
        assert!(hud.render_visible_toasts(false).is_empty());
        assert!(hud.render_visible_toasts(true).is_empty());
    }

    #[test]
    fn test_02_enqueue_and_bounded_fifo_eviction_at_max_toasts() {
        let mut hud = LiveMigrationHud::new();
        for i in 1..=20u64 {
            let id = hud.enqueue(
                HudEventKind::ServerHotswapCompleted {
                    service: format!("svc-{i}"),
                    quiesce_us: 1_200,
                    generation: i,
                },
                1_000 + i,
            );
            assert_eq!(id, i);
        }

        assert_eq!(hud.len(), MAX_TOASTS);
        assert_eq!(hud.evicted_count(), 4);
        assert_eq!(hud.active_toasts()[0].id, 5);
        assert_eq!(hud.active_toasts()[MAX_TOASTS - 1].id, 20);
        assert!(hud.active_toasts().iter().all(|t| !t.focus_stealing));
    }

    #[test]
    fn test_03_severity_durations_info_3000ms_warning_and_rollback_6000ms() {
        let mut hud = LiveMigrationHud::new();
        let info_id = hud.enqueue(
            HudEventKind::ServerHotswapCompleted {
                service: String::from("sexnet"),
                quiesce_us: 950,
                generation: 4,
            },
            10_000,
        );
        let warn_id = hud.enqueue(
            HudEventKind::TimeTravelRewind {
                service: String::from("sexfiles"),
                snapshot_id: 42,
                rewind_us: 320,
            },
            10_000,
        );
        let rollback_id = hud.enqueue(
            HudEventKind::InstantRollbackTriggered {
                service: String::from("sexdisplay"),
                reason: String::from("canary fault spike"),
            },
            10_000,
        );

        assert_eq!(hud.active_toasts()[0].id, info_id);
        assert_eq!(hud.active_toasts()[0].severity, HudSeverity::Info);
        assert_eq!(hud.active_toasts()[0].expires_at_ms, 13_000);

        assert_eq!(hud.active_toasts()[1].id, warn_id);
        assert_eq!(hud.active_toasts()[1].severity, HudSeverity::Warning);
        assert_eq!(hud.active_toasts()[1].expires_at_ms, 16_000);

        assert_eq!(hud.active_toasts()[2].id, rollback_id);
        assert_eq!(hud.active_toasts()[2].severity, HudSeverity::Rollback);
        assert_eq!(hud.active_toasts()[2].expires_at_ms, 16_000);

        // At 12_999 ms: all 3 still active.
        assert_eq!(hud.tick(12_999), 0);
        assert_eq!(hud.len(), 3);

        // At 13_000 ms: info expires, warning & rollback remain.
        assert_eq!(hud.tick(13_000), 1);
        assert_eq!(hud.len(), 2);
        assert_eq!(hud.expired_count(), 1);
        assert_eq!(hud.active_toasts()[0].id, warn_id);
        assert_eq!(hud.active_toasts()[1].id, rollback_id);

        // At 15_999 ms: warning & rollback still active.
        assert_eq!(hud.tick(15_999), 0);
        assert_eq!(hud.len(), 2);

        // At 16_000 ms: both warning & rollback expire.
        assert_eq!(hud.tick(16_000), 2);
        assert!(hud.is_empty());
        assert_eq!(hud.expired_count(), 3);
    }

    #[test]
    fn test_04_expiry_saturating_timestamp_overflow_safety() {
        let mut hud = LiveMigrationHud::new();
        hud.enqueue(
            HudEventKind::KernelSxkcHotswapCompleted {
                handoff_us: 14_200,
                epoch: 7,
            },
            u64::MAX - 500,
        );
        assert_eq!(hud.active_toasts()[0].expires_at_ms, u64::MAX);
        assert_eq!(hud.tick(u64::MAX - 1), 0);
        assert_eq!(hud.len(), 1);
        assert_eq!(hud.tick(u64::MAX), 1);
        assert!(hud.is_empty());
    }

    #[test]
    fn test_05_lock_screen_privacy_redaction_hides_sensitive_details() {
        let mut hud = LiveMigrationHud::new();
        hud.enqueue(
            HudEventKind::ServerHotswapCompleted {
                service: String::from("secret-vault-svc"),
                quiesce_us: 1_800,
                generation: 9,
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::InstantRollbackTriggered {
                service: String::from("billing-core"),
                reason: String::from("internal token mismatch"),
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::FilterGrafted {
                service: String::from("audio-bus"),
                filter_name: String::from("private-noise-gate"),
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::X9MigrationProgress {
                service: String::from("ml-worker-01"),
                target_node: String::from("node-tokyo-prod-7"),
                progress_permille: 640,
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::X9MigrationAbortedSourceLive {
                service: String::from("ml-worker-02"),
                target_node: String::from("node-zurich-edge-3"),
                reason: String::from("peer quota exceeded"),
            },
            1_000,
        );

        let locked_toasts = hud.render_visible_toasts(true);
        assert_eq!(locked_toasts.len(), 5);
        for toast in &locked_toasts {
            assert!(toast.redacted);
            let banner = toast.to_banner_line();
            for secret in [
                "secret-vault-svc",
                "billing-core",
                "internal token mismatch",
                "audio-bus",
                "private-noise-gate",
                "ml-worker-01",
                "node-tokyo-prod-7",
                "ml-worker-02",
                "node-zurich-edge-3",
                "peer quota exceeded",
            ] {
                assert!(
                    !banner.contains(secret),
                    "locked HUD banner leaked sensitive string '{secret}': {banner}"
                );
            }
        }
    }

    #[test]
    fn test_06_lock_screen_redaction_can_be_explicitly_disabled() {
        let mut hud = LiveMigrationHud::with_lock_suppression(false);
        hud.enqueue(
            HudEventKind::X9MigrationCommitted {
                service: String::from("render-node"),
                target_node: String::from("workstation-b"),
            },
            2_000,
        );

        let rendered = hud.render_visible_toasts(true);
        assert_eq!(rendered.len(), 1);
        assert!(!rendered[0].redacted);
        let banner = rendered[0].to_banner_line();
        assert!(banner.contains("render-node"));
        assert!(banner.contains("workstation-b"));
    }

    #[test]
    fn test_07_server_and_kernel_sxkc_hotswap_rendering() {
        let mut hud = LiveMigrationHud::new();
        hud.enqueue(
            HudEventKind::ServerHotswapCompleted {
                service: String::from("sexdrive"),
                quiesce_us: 2_450,
                generation: 12,
            },
            500,
        );
        hud.enqueue(
            HudEventKind::KernelSxkcHotswapCompleted {
                handoff_us: 18_400,
                epoch: 5,
            },
            500,
        );

        let rendered = hud.render_visible_toasts(false);
        assert_eq!(rendered.len(), 2);

        let b0 = rendered[0].to_banner_line();
        assert!(b0.contains("hotswap"));
        assert!(b0.contains("sexdrive"));
        assert!(b0.contains("gen 12"));
        assert!(b0.contains("2450 us"));
        assert!(b0.contains("Reboot"));

        let b1 = rendered[1].to_banner_line();
        assert!(b1.contains("SXKC"));
        assert!(b1.contains("hotswap"));
        assert!(b1.contains("epoch 5"));
        assert!(b1.contains("18400 us"));
        assert!(b1.contains("Reboot"));
    }

    #[test]
    fn test_08_filter_graft_and_prune_rendering() {
        let mut hud = LiveMigrationHud::new();
        hud.enqueue(
            HudEventKind::FilterGrafted {
                service: String::from("sexnet"),
                filter_name: String::from("tls-inspector"),
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::FilterPruned {
                service: String::from("sexnet"),
                filter_name: String::from("legacy-trace"),
            },
            1_000,
        );

        let unlocked = hud.render_visible_toasts(false);
        assert!(unlocked[0].to_banner_line().contains("graft"));
        assert!(unlocked[0].to_banner_line().contains("tls-inspector"));
        assert!(unlocked[1].to_banner_line().contains("prune"));
        assert!(unlocked[1].to_banner_line().contains("legacy-trace"));

        let locked = hud.render_visible_toasts(true);
        assert!(locked[0].to_banner_line().contains("graft"));
        assert!(!locked[0].to_banner_line().contains("tls-inspector"));
        assert!(locked[1].to_banner_line().contains("prune"));
        assert!(!locked[1].to_banner_line().contains("legacy-trace"));
    }

    #[test]
    fn test_09_time_travel_rewind_and_instant_rollback_rendering() {
        let mut hud = LiveMigrationHud::new();
        hud.enqueue(
            HudEventKind::TimeTravelRewind {
                service: String::from("sexfiles"),
                snapshot_id: 901,
                rewind_us: 740,
            },
            3_000,
        );
        hud.enqueue(
            HudEventKind::InstantRollbackTriggered {
                service: String::from("collar"),
                reason: String::from("latency p99 regression"),
            },
            3_000,
        );

        let unlocked = hud.render_visible_toasts(false);
        assert_eq!(unlocked[0].severity, HudSeverity::Warning);
        assert!(unlocked[0].to_banner_line().contains("snapshot #901"));
        assert!(unlocked[0].to_banner_line().contains("740 us"));

        assert_eq!(unlocked[1].severity, HudSeverity::Rollback);
        assert!(unlocked[1].to_banner_line().contains("[ROLLBACK]"));
        assert!(unlocked[1].to_banner_line().contains("collar"));
        assert!(unlocked[1]
            .to_banner_line()
            .contains("latency p99 regression"));
    }

    #[test]
    fn test_10_x9_migration_lifecycle_variants() {
        let mut hud = LiveMigrationHud::new();
        hud.enqueue(
            HudEventKind::X9MigrationProgress {
                service: String::from("vegavis-tab-4"),
                target_node: String::from("studio-mac"),
                progress_permille: 455,
            },
            4_000,
        );
        hud.enqueue(
            HudEventKind::X9MigrationCommitted {
                service: String::from("vegavis-tab-4"),
                target_node: String::from("studio-mac"),
            },
            4_500,
        );
        hud.enqueue(
            HudEventKind::X9MigrationAbortedSourceLive {
                service: String::from("audio-daw"),
                target_node: String::from("laptop-air"),
                reason: String::from("link congestion"),
            },
            5_000,
        );

        let unlocked = hud.render_visible_toasts(false);
        assert_eq!(unlocked.len(), 3);
        assert_eq!(unlocked[0].progress_permille, Some(455));
        assert_eq!(
            unlocked[0].progress_bar.as_deref(),
            Some("[####------] 45.5%")
        );
        assert_eq!(unlocked[1].progress_permille, Some(1_000));
        assert_eq!(
            unlocked[1].progress_bar.as_deref(),
            Some("[##########] 100.0%")
        );
        assert_eq!(unlocked[2].severity, HudSeverity::Warning);
        assert!(unlocked[2]
            .to_banner_line()
            .contains("source remains live"));
        assert_eq!(unlocked[2].expires_at_ms, 5_000 + WARNING_DURATION_MS);
    }

    #[test]
    fn test_11_progress_permille_clamping_zero_to_thousand() {
        assert_eq!(clamp_progress_permille(0), 0);
        assert_eq!(clamp_progress_permille(500), 500);
        assert_eq!(clamp_progress_permille(1_000), 1_000);
        assert_eq!(clamp_progress_permille(1_001), 1_000);
        assert_eq!(clamp_progress_permille(u16::MAX), 1_000);

        assert_eq!(format_progress_bar(0), "[----------] 0.0%");
        assert_eq!(format_progress_bar(99), "[----------] 9.9%");
        assert_eq!(format_progress_bar(100), "[#---------] 10.0%");
        assert_eq!(format_progress_bar(500), "[#####-----] 50.0%");
        assert_eq!(format_progress_bar(999), "[#########-] 99.9%");
        assert_eq!(format_progress_bar(1_000), "[##########] 100.0%");
        assert_eq!(format_progress_bar(2_500), "[##########] 100.0%");

        let mut hud = LiveMigrationHud::new();
        hud.enqueue(
            HudEventKind::X9MigrationProgress {
                service: String::from("sync-daemon"),
                target_node: String::from("node-2"),
                progress_permille: 4_200,
            },
            1_000,
        );

        match &hud.active_toasts()[0].event {
            HudEventKind::X9MigrationProgress {
                progress_permille, ..
            } => assert_eq!(*progress_permille, 1_000),
            other => panic!("unexpected event variant: {other:?}"),
        }
        let rendered = hud.render_visible_toasts(false);
        assert_eq!(rendered[0].progress_permille, Some(1_000));
        assert_eq!(
            rendered[0].progress_bar.as_deref(),
            Some("[##########] 100.0%")
        );
    }

    #[test]
    fn test_12_canonical_terminology_audit_all_variants_and_forbidden_rejection() {
        let mut hud = LiveMigrationHud::new();
        hud.enqueue(
            HudEventKind::ServerHotswapCompleted {
                service: String::from("sexbell"),
                quiesce_us: 800,
                generation: 2,
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::KernelSxkcHotswapCompleted {
                handoff_us: 12_000,
                epoch: 3,
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::InstantRollbackTriggered {
                service: String::from("sexnet"),
                reason: String::from("watchdog trip"),
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::TimeTravelRewind {
                service: String::from("sexfiles"),
                snapshot_id: 7,
                rewind_us: 450,
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::FilterGrafted {
                service: String::from("sexnet"),
                filter_name: String::from("rate-limit"),
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::FilterPruned {
                service: String::from("sexnet"),
                filter_name: String::from("debug-tap"),
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::X9MigrationProgress {
                service: String::from("spindle"),
                target_node: String::from("peer-alpha"),
                progress_permille: 750,
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::X9MigrationCommitted {
                service: String::from("spindle"),
                target_node: String::from("peer-alpha"),
            },
            1_000,
        );
        hud.enqueue(
            HudEventKind::X9MigrationAbortedSourceLive {
                service: String::from("spindle"),
                target_node: String::from("peer-beta"),
                reason: String::from("memory cap"),
            },
            1_000,
        );

        assert_eq!(hud.audit_canonical_terminology(), Ok(()));

        // Verify the auditor catches every forbidden legacy term case-insensitively.
        assert_eq!(
            audit_canonical_terminology_lines(&[String::from("run SUDO command")]),
            Err("sudo")
        );
        assert_eq!(
            audit_canonical_terminology_lines(&[String::from("elevate to UID 0")]),
            Err("uid 0")
        );
        assert_eq!(
            audit_canonical_terminology_lines(&[String::from("Hotwire stream filter")]),
            Err("hotwire")
        );
        assert_eq!(
            audit_canonical_terminology_lines(&[String::from("Inject code into peer")]),
            Err("inject")
        );

        // If untrusted reason text contains a forbidden term, the HUD audit flags it.
        hud.enqueue(
            HudEventKind::InstantRollbackTriggered {
                service: String::from("test-svc"),
                reason: String::from("attempted hotwire"),
            },
            1_000,
        );
        assert_eq!(hud.audit_canonical_terminology(), Err("hotwire"));
    }

    #[test]
    fn test_13_dismiss_and_clear_toasts() {
        let mut hud = LiveMigrationHud::new();
        let id1 = hud.enqueue(
            HudEventKind::FilterGrafted {
                service: String::from("sexnet"),
                filter_name: String::from("f1"),
            },
            100,
        );
        let id2 = hud.enqueue(
            HudEventKind::FilterPruned {
                service: String::from("sexnet"),
                filter_name: String::from("f2"),
            },
            100,
        );

        assert!(hud.dismiss(id1));
        assert!(!hud.dismiss(id1));
        assert_eq!(hud.len(), 1);
        assert_eq!(hud.active_toasts()[0].id, id2);

        hud.clear();
        assert!(hud.is_empty());
    }
}
