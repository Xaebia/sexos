// SPDX-License-Identifier: GPL-3.0-only
//! Deferred USB/removable media rescan gate.
//!
//! `sex_pdx::usb_disk::OP_CHANGED` is a one-way notification from SexUSB. Probing USB
//! disks synchronously inside the message loop blocks queued boot requests (notably
//! Shell's `config::OP` -> `[files.config.loaded]` and desktop startup). This gate
//! coalesces `OP_CHANGED` notifications and runs the probe only when the server is idle
//! after boot config has loaded (or after a bounded grace window for headless boots, or
//! immediately on demand when a client accesses `/media` or raw disks).

/// Maximum ticks to defer an early-boot `OP_CHANGED` USB probe while waiting for
/// `config_store` (`[files.config.loaded]`) so headless/no-shell boots still mount USB.
pub const USB_BOOT_DEFER_TICKS: u64 = 200;

/// State machine governing when a pending USB rescan notification should execute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UsbRescanGate {
    pending: bool,
    notified_at: u64,
}

impl UsbRescanGate {
    pub const fn new() -> Self {
        Self {
            pending: false,
            notified_at: 0,
        }
    }

    /// Record an authenticated `OP_CHANGED` notification at `now` ticks.
    /// Repeated notifications before the probe runs coalesce and keep the earliest timestamp.
    pub fn notify(&mut self, now: u64) {
        if !self.pending {
            self.notified_at = now;
        }
        self.pending = true;
    }

    pub fn is_pending(&self) -> bool {
        self.pending
    }

    /// Whether an idle poll may run the deferred USB probe now.
    pub fn should_run_idle(&self, config_loaded: bool, now: u64) -> bool {
        self.pending
            && (config_loaded || now.saturating_sub(self.notified_at) >= USB_BOOT_DEFER_TICKS)
    }

    /// Consume the pending flag when a probe is about to run (idle or on-demand).
    pub fn take(&mut self) -> bool {
        core::mem::replace(&mut self.pending, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boot_usb_notification_defers_until_config_loaded() {
        let mut gate = UsbRescanGate::new();
        assert!(!gate.is_pending());
        assert!(!gate.should_run_idle(false, 10));

        // SexUSB notifies during early boot before Shell's config::OP arrives.
        gate.notify(50);
        assert!(gate.is_pending());
        // Must NOT run before config is loaded while inside the boot grace window.
        assert!(!gate.should_run_idle(false, 50));
        assert!(!gate.should_run_idle(false, 50 + USB_BOOT_DEFER_TICKS - 1));

        // Repeated OP_CHANGED notifications coalesce and preserve the original timestamp.
        gate.notify(120);
        assert!(!gate.should_run_idle(false, 50 + USB_BOOT_DEFER_TICKS - 1));

        // As soon as `[files.config.loaded]` completes, idle polling runs USB mount immediately.
        assert!(gate.should_run_idle(true, 125));
        assert!(gate.take());
        assert!(!gate.is_pending());
        assert!(!gate.should_run_idle(true, 125));
    }

    #[test]
    fn headless_boot_mounts_usb_after_grace_window() {
        let mut gate = UsbRescanGate::new();
        gate.notify(100);
        assert!(!gate.should_run_idle(false, 100 + USB_BOOT_DEFER_TICKS - 1));
        assert!(gate.should_run_idle(false, 100 + USB_BOOT_DEFER_TICKS));
        assert!(gate.take());
        assert!(!gate.is_pending());
    }

    #[test]
    fn on_demand_media_access_consumes_pending_rescan_immediately() {
        let mut gate = UsbRescanGate::new();
        gate.notify(10);
        assert!(!gate.should_run_idle(false, 15));
        // Direct `/media` or `DISKS` access flushes immediately without waiting for boot config.
        assert!(gate.take());
        assert!(!gate.is_pending());
        assert!(!gate.take());
    }

    #[test]
    fn post_boot_hotplug_runs_on_next_idle_without_delay() {
        let mut gate = UsbRescanGate::new();
        gate.notify(5000);
        assert!(gate.should_run_idle(true, 5000));
        assert!(gate.take());
        assert!(!gate.is_pending());
    }
}
