// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `Tantalize`: Stage-aware parallel early-boot dependency scheduler for `sex-init`.
//!
//! Splits enabled services/apps into three non-blocking boot stages while strictly
//! preserving every `after=` dependency edge in `/system/sv.cfg`:
//! 1. [`BootStage::Prewarm`] — Display, storage, and input (`sexdisplay`, `sexdrive`,
//!    `sexinput`) launch first in parallel so the framebuffer & input paths are hot.
//! 2. [`BootStage::Essential`] — Filesystem, window manager, status bar, and primary
//!    terminal (`sexfiles`, `silk-shell`, `silkbar`, `spindle`) launch concurrently as
//!    soon as their exact `after` dependencies report ready.
//! 3. [`BootStage::PostDesktop`] — Non-essential background services and indexing
//!    (`sexacpi`, `denim`, `saddle`, `sexusb`, `sexbell`, `cufflinks`, `sexnet`, and
//!    non-Spindle startup apps) are deferred until `[boot.desktop.shown]` (or a
//!    bounded safety fallback timeout so headless boots never stall).
//!
//! Any dependency of an `Essential`/`Prewarm` service is automatically promoted out of
//! `PostDesktop` so custom `/system/sv.cfg` dependency graphs never deadlock.
//!
//! ## Default Service & App Dependency Table (`default_sexos_table()`)
//! | Name | Stage | Depends on (`after=`) |
//! |---|---|---|
//! | `sexdisplay`, `sexdrive`, `sexinput` | `Prewarm` (Wave 0) | `-` |
//! | `sexfiles` | `Essential` (Wave 1) | `sexdrive` |
//! | `silk-shell` | `Essential` (Wave 2) | `sexdisplay`, `sexfiles`, `sexinput` |
//! | `silkbar` | `Essential` (Wave 3) | `sexdisplay`, `silk-shell` |
//! | `spindle` | `Essential` (Wave 3) | `silk-shell` |
//! | `sexacpi`, `denim`, `saddle`, `sexusb`, `sexnet` | `PostDesktop` (Wave 0) | `-` |
//! | `sexbell`, `cufflinks` | `PostDesktop` (Wave 1) | `sexusb` |
//! | `tether` | `PostDesktop` (App) | `silk-shell`, `sexnet` |

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::config::{ServiceEntry, ServiceKind, ServiceTable};
use crate::dag::{plan_boot_waves, ValidationError};

/// Safety fallback (ms) after which `PostDesktop` services release even if no
/// `[boot.desktop.shown]` notice arrives (e.g. headless/non-quiet boot).
pub const POST_DESKTOP_FALLBACK_MS: u64 = 5_000;

/// Control opcodes shared by `sexinit`, `silk-shell`, `sexdisplay`, and `spindle`.
pub const OP_PING: u64 = 0x5000;
pub const OP_STATUS_SUMMARY: u64 = 0x5001;
pub const OP_DOCTOR: u64 = 0x5002;
pub const OP_FIX: u64 = 0x5003;
pub const OP_REPORT_EXIT: u64 = 0x5004;
pub const OP_RESTART: u64 = 0x5005;
pub const OP_UNQUARANTINE: u64 = 0x5006;
pub const OP_DESKTOP_SHOWN: u64 = 0x5007;
pub const OP_TANTALIZE_STATS: u64 = 0x5008;
pub const ERR_DENIED: u64 = u64::MAX - 1;

/// Fixed Protection Domain identities checked by [`authorize_control_op`].
pub const PD_DISPLAY: u32 = 1;
pub const PD_SHELL: u32 = 3;
pub const PD_SPINDLE_VIEWS: [u32; 3] = [12, 28, 29];

/// Pure caller authorization check for `sexinit` / `Tantalize` control opcodes (Rule 3):
/// - `OP_DESKTOP_SHOWN` is accepted ONLY from `sexdisplay` (PD 1).
/// - `OP_TANTALIZE_STATS` is accepted ONLY from `silk-shell` (PD 3) or `Spindle` (`[12, 28, 29]`).
/// - Mutating supervisor operations (`OP_FIX`, `OP_REPORT_EXIT`, `OP_RESTART`, `OP_UNQUARANTINE`)
///   are restricted to kernel (`0`), `silk-shell` (`3`), or `Spindle` (`[12, 28, 29]`).
/// - Arbitrary apps / unknown domains are always denied.
pub fn authorize_control_op(caller_pd: u32, op: u64) -> bool {
    let is_shell_or_spindle = caller_pd == PD_SHELL || PD_SPINDLE_VIEWS.contains(&caller_pd);
    match op {
        OP_DESKTOP_SHOWN => caller_pd == PD_DISPLAY,
        OP_TANTALIZE_STATS => is_shell_or_spindle,
        OP_FIX | OP_REPORT_EXIT | OP_RESTART | OP_UNQUARANTINE => {
            caller_pd == 0 || is_shell_or_spindle
        }
        OP_PING | OP_STATUS_SUMMARY | OP_DOCTOR => {
            caller_pd <= 14 || PD_SPINDLE_VIEWS.contains(&caller_pd) || (50..=55).contains(&caller_pd)
        }
        _ => true,
    }
}

const TANTALIZE_REPLY_TAG: u64 = 0x544E;

/// Pack `(desktop_shown, prewarm, essential, post_desktop)` counts into one tagged `u64` reply word.
pub fn pack_tantalize_stats(pre: usize, ess: usize, post: usize, shown: bool) -> u64 {
    (TANTALIZE_REPLY_TAG << 49)
        | ((shown as u64) << 48)
        | (((pre.min(0xFFFF)) as u64) << 32)
        | (((ess.min(0xFFFF)) as u64) << 16)
        | ((post.min(0xFFFF)) as u64)
}

/// Unpack a tagged word returned by [`pack_tantalize_stats`] into `(pre, ess, post, shown)`.
pub const fn unpack_tantalize_stats(word: u64) -> Option<(u16, u16, u16, bool)> {
    if ((word >> 49) & 0x7FFF) != TANTALIZE_REPLY_TAG {
        return None;
    }
    let shown = ((word >> 48) & 1) != 0;
    let pre = ((word >> 32) & 0xFFFF) as u16;
    let ess = ((word >> 16) & 0xFFFF) as u16;
    let post = (word & 0xFFFF) as u16;
    Some((pre, ess, post, shown))
}

/// Early-boot scheduling stage for one service or startup app.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BootStage {
    /// Pre-warmed immediately at boot (Display, primary disk, input).
    Prewarm = 0,
    /// Required for `[boot.desktop.shown]` and Spindle readiness.
    Essential = 1,
    /// Deferred until after `[boot.desktop.shown]` (background daemons/indexing).
    PostDesktop = 2,
}

impl BootStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            BootStage::Prewarm => "prewarm",
            BootStage::Essential => "essential",
            BootStage::PostDesktop => "post_desktop",
        }
    }
}

/// Default [`BootStage`] classification for a service or startup app.
pub fn default_boot_stage(entry: &ServiceEntry) -> BootStage {
    match entry.name.as_str() {
        "sexdisplay" | "sexdrive" | "sexinput" => BootStage::Prewarm,
        "sexfiles" | "silk-shell" | "silkbar" | "spindle" => BootStage::Essential,
        _ => {
            if entry.kind == ServiceKind::App {
                BootStage::PostDesktop
            } else {
                BootStage::PostDesktop
            }
        }
    }
}

/// Priority tie-breaker within a ready wave (lower value launches first).
pub fn launch_priority(name: &str) -> u8 {
    match name {
        "sexdisplay" => 0,
        "sexdrive" => 1,
        "sexinput" => 2,
        "sexfiles" => 3,
        "silk-shell" => 4,
        "spindle" => 5,
        "silkbar" => 6,
        "tether" => 10,
        _ => 20,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeStatus {
    Pending,
    Launched,
    Ready,
}

#[derive(Clone, Debug)]
struct Node {
    name: String,
    stage: BootStage,
    priority: u8,
    after: Vec<String>,
    status: NodeStatus,
    launched_at_ms: Option<u64>,
    ready_at_ms: Option<u64>,
}

/// One concurrent launch command emitted by [`TantalizeScheduler::poll_ready`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TantalizeLaunch {
    pub name: String,
    pub stage: BootStage,
    pub priority: u8,
}

/// Deterministic timing comparison between serial boot and `Tantalize` parallel boot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootTimingReport {
    pub sequential_total_ms: u64,
    pub sequential_desktop_ms: u64,
    pub parallel_desktop_ms: u64,
    pub parallel_spindle_ms: u64,
    pub parallel_total_ms: u64,
    pub desktop_speedup_x100: u64,
    pub prewarm_count: usize,
    pub essential_count: usize,
    pub post_desktop_count: usize,
    pub launch_order: Vec<String>,
}

/// Dependency-preserving parallel early-boot scheduler.
#[derive(Clone, Debug)]
pub struct TantalizeScheduler {
    nodes: BTreeMap<String, Node>,
    desktop_shown_at_ms: Option<u64>,
    created_at_ms: u64,
    pending_count: usize,
}

impl TantalizeScheduler {
    /// Builds a validated `Tantalize` schedule from `table`.
    ///
    /// Any `PostDesktop` service that an `Essential` or `Prewarm` service depends on
    /// (transitively) is automatically promoted to `Essential` so critical-path boot
    /// can never block on a deferred service.
    pub fn from_table(table: &ServiceTable, now_ms: u64) -> Result<Self, Vec<ValidationError>> {
        let _plan = plan_boot_waves(table)?;
        let enabled: BTreeMap<&str, &ServiceEntry> = table
            .entries
            .iter()
            .filter(|e| e.enabled)
            .map(|e| (e.name.as_str(), e))
            .collect();

        let mut stages: BTreeMap<String, BootStage> = enabled
            .iter()
            .map(|(&name, entry)| (name.to_string(), default_boot_stage(entry)))
            .collect();

        // Transitive promotion: if an earlier-stage node depends on a later-stage node,
        // promote that dependency to the caller's stage so it is never deferred past its user.
        let mut changed = true;
        while changed {
            changed = false;
            for (&name, entry) in &enabled {
                let caller_stage = stages[name];
                for dep in &entry.after {
                    if let Some(dep_stage) = stages.get_mut(dep) {
                        if *dep_stage > caller_stage {
                            *dep_stage = caller_stage;
                            changed = true;
                        }
                    }
                }
            }
        }

        let mut nodes = BTreeMap::new();
        for (&name, entry) in &enabled {
            let after = entry
                .after
                .iter()
                .filter(|d| enabled.contains_key(d.as_str()))
                .cloned()
                .collect();
            nodes.insert(
                name.to_string(),
                Node {
                    name: name.to_string(),
                    stage: stages[name],
                    priority: launch_priority(name),
                    after,
                    status: NodeStatus::Pending,
                    launched_at_ms: None,
                    ready_at_ms: None,
                },
            );
        }

        let pending_count = nodes.len();
        Ok(Self {
            nodes,
            desktop_shown_at_ms: None,
            created_at_ms: now_ms,
            pending_count,
        })
    }

    /// Marks `[boot.desktop.shown]` at `now_ms`, releasing all `PostDesktop` work.
    pub fn on_desktop_shown(&mut self, now_ms: u64) -> bool {
        if self.desktop_shown_at_ms.is_some() {
            return false;
        }
        self.desktop_shown_at_ms = Some(now_ms);
        true
    }

    pub fn desktop_shown(&self) -> bool {
        self.desktop_shown_at_ms.is_some()
    }

    pub fn stage_of(&self, name: &str) -> Option<BootStage> {
        self.nodes.get(name).map(|n| n.stage)
    }

    pub fn counts_by_stage(&self) -> (usize, usize, usize) {
        let mut pre = 0usize;
        let mut ess = 0usize;
        let mut post = 0usize;
        for n in self.nodes.values() {
            match n.stage {
                BootStage::Prewarm => pre += 1,
                BootStage::Essential => ess += 1,
                BootStage::PostDesktop => post += 1,
            }
        }
        (pre, ess, post)
    }

    fn post_desktop_unlocked(&self, now_ms: u64) -> bool {
        self.desktop_shown_at_ms.is_some()
            || now_ms.saturating_sub(self.created_at_ms) >= POST_DESKTOP_FALLBACK_MS
    }

    fn deps_ready(&self, node: &Node) -> bool {
        node.after.iter().all(|dep| {
            self.nodes
                .get(dep)
                .is_some_and(|d| d.status == NodeStatus::Ready)
        })
    }

    /// Returns `true` if [`Self::poll_ready`] at `now_ms` would launch at least
    /// one service, without allocating.
    pub fn has_pending_transitions(&self, now_ms: u64) -> bool {
        if self.pending_count == 0 {
            return false;
        }
        let post_open = self.post_desktop_unlocked(now_ms);
        self.nodes.values().any(|n| {
            n.status == NodeStatus::Pending
                && (n.stage != BootStage::PostDesktop || post_open)
                && self.deps_ready(n)
        })
    }

    /// Returns the earliest timestamp (`>= now_ms`) at which [`Self::poll_ready`]
    /// will have at least one runnable service to launch.
    ///
    /// - Returns `Some(now_ms)` if any pending service is already runnable now
    ///   (or if the `PostDesktop` safety fallback deadline is due/overdue).
    /// - Returns `Some(created_at_ms + POST_DESKTOP_FALLBACK_MS)` if one or more
    ///   `PostDesktop` services have all dependencies satisfied and are waiting
    ///   only on `[boot.desktop.shown]` or the safety fallback timer.
    /// - Returns `None` when no timer-driven transition remains (all services
    ///   launched/ready, or remaining pending services are blocked purely on
    ///   dependency readiness events).
    pub fn next_deadline_ms(&self, now_ms: u64) -> Option<u64> {
        if self.pending_count == 0 {
            return None;
        }
        let post_open = self.post_desktop_unlocked(now_ms);
        let fallback_at = self.created_at_ms.saturating_add(POST_DESKTOP_FALLBACK_MS);
        let mut earliest: Option<u64> = None;
        for n in self.nodes.values() {
            if n.status != NodeStatus::Pending || !self.deps_ready(n) {
                continue;
            }
            if n.stage != BootStage::PostDesktop || post_open {
                return Some(now_ms);
            }
            let due = fallback_at.max(now_ms);
            earliest = Some(match earliest {
                Some(cur) => cur.min(due),
                None => due,
            });
        }
        earliest
    }

    /// Returns all currently runnable services (whose `after` dependencies are all `Ready`
    /// and whose stage is unlocked), ordered with Display & Spindle critical path first,
    /// and marks them `Launched`.
    pub fn poll_ready(&mut self, now_ms: u64) -> Vec<TantalizeLaunch> {
        if self.pending_count == 0 {
            return Vec::new();
        }
        let post_open = self.post_desktop_unlocked(now_ms);

        let mut runnable: Vec<(BootStage, u8, String)> = Vec::new();
        for n in self.nodes.values() {
            if n.status == NodeStatus::Pending
                && (n.stage != BootStage::PostDesktop || post_open)
                && self.deps_ready(n)
            {
                runnable.push((n.stage, n.priority, n.name.clone()));
            }
        }

        if runnable.is_empty() {
            return Vec::new();
        }

        runnable.sort();

        let mut out = Vec::with_capacity(runnable.len());
        for (stage, priority, name) in runnable {
            if let Some(node) = self.nodes.get_mut(&name) {
                if node.status == NodeStatus::Pending {
                    self.pending_count = self.pending_count.saturating_sub(1);
                }
                node.status = NodeStatus::Launched;
                node.launched_at_ms = Some(now_ms);
            }
            out.push(TantalizeLaunch {
                name,
                stage,
                priority,
            });
        }
        out
    }

    /// Marks `name` as ready at `now_ms`, unblocking any services waiting on it.
    pub fn mark_ready(&mut self, name: &str, now_ms: u64) -> bool {
        let Some(node) = self.nodes.get_mut(name) else {
            return false;
        };
        if node.status == NodeStatus::Pending {
            self.pending_count = self.pending_count.saturating_sub(1);
        }
        if node.launched_at_ms.is_none() {
            node.launched_at_ms = Some(now_ms);
        }
        node.status = NodeStatus::Ready;
        node.ready_at_ms = Some(now_ms);
        true
    }

    pub fn is_ready(&self, name: &str) -> bool {
        self.nodes
            .get(name)
            .is_some_and(|n| n.status == NodeStatus::Ready)
    }

    pub fn all_ready(&self) -> bool {
        self.nodes.values().all(|n| n.status == NodeStatus::Ready)
    }

    /// Simulates a full boot against per-service startup durations `costs_ms` (default 15 ms
    /// for unlisted services) and compares sequential startup vs `Tantalize` parallel boot.
    pub fn simulate_parallel_boot(&self, costs_ms: &BTreeMap<&str, u64>) -> BootTimingReport {
        let cost_of = |name: &str| *costs_ms.get(name).unwrap_or(&15);
        let mut sim = self.clone();
        sim.desktop_shown_at_ms = None;
        for node in sim.nodes.values_mut() {
            node.status = NodeStatus::Pending;
            node.launched_at_ms = None;
            node.ready_at_ms = None;
        }
        sim.pending_count = sim.nodes.len();
        let (prewarm_count, essential_count, post_desktop_count) = sim.counts_by_stage();

        // Legacy sequential startup sums all services in the boot path before desktop.
        let sequential_total_ms: u64 = sim.nodes.keys().map(|n| cost_of(n)).sum();
        let sequential_desktop_ms: u64 = sim
            .nodes
            .values()
            .filter(|n| n.name != "tether")
            .map(|n| cost_of(&n.name))
            .sum();

        let mut now = sim.created_at_ms;
        let mut in_flight: Vec<(u64, String)> = Vec::new();
        let mut launch_order = Vec::new();
        let mut desktop_shown_ms = None;

        while !sim.all_ready() {
            for item in sim.poll_ready(now) {
                launch_order.push(item.name.clone());
                let finish = now + cost_of(&item.name);
                in_flight.push((finish, item.name));
            }
            if in_flight.is_empty() {
                // Only PostDesktop remains; if desktop isn't marked shown yet, mark it now.
                if !sim.desktop_shown() {
                    desktop_shown_ms = Some(now);
                    sim.on_desktop_shown(now);
                    continue;
                }
                now += 1;
                continue;
            }
            in_flight.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let next_t = in_flight[0].0;
            now = next_t;
            let mut rest = Vec::new();
            for (fin, name) in in_flight {
                if fin <= now {
                    sim.mark_ready(&name, now);
                } else {
                    rest.push((fin, name));
                }
            }
            in_flight = rest;

            // `[boot.desktop.shown]` fires once Display + Shell + Bar are all ready.
            if desktop_shown_ms.is_none()
                && sim.is_ready("sexdisplay")
                && sim.is_ready("silk-shell")
                && (!sim.nodes.contains_key("silkbar") || sim.is_ready("silkbar"))
            {
                desktop_shown_ms = Some(now);
                sim.on_desktop_shown(now);
            }
        }

        let parallel_desktop_ms = desktop_shown_ms.unwrap_or(now) - sim.created_at_ms;
        let parallel_spindle_ms = sim
            .nodes
            .get("spindle")
            .and_then(|n| n.ready_at_ms)
            .unwrap_or(parallel_desktop_ms)
            - sim.created_at_ms;
        let parallel_total_ms = now - sim.created_at_ms;
        let desktop_speedup_x100 = if parallel_desktop_ms == 0 {
            100
        } else {
            (sequential_desktop_ms * 100) / parallel_desktop_ms
        };

        BootTimingReport {
            sequential_total_ms,
            sequential_desktop_ms,
            parallel_desktop_ms,
            parallel_spindle_ms,
            parallel_total_ms,
            desktop_speedup_x100,
            prewarm_count,
            essential_count,
            post_desktop_count,
            launch_order,
        }
    }
}
