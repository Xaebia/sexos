// SPDX-License-Identifier: GPL-3.0-only
//! PD 53 (`sexgpu-nv`) fault detection, FLR recovery, and clean D3cold release.
//!
//! Handles `EV_RC_TRIGGERED` / `EV_MMU_FAULT_QUEUED` / RPC timeouts / BAR0 loss
//! without leaving stale DMA holds or wedged display output:
//! 1. Immediately notifies `sexdisplay` (`GPU_EVENT_DEVICE_LOST`) so desktop
//!    presentation switches seamlessly to Intel iGPU / GOP.
//! 2. Clears per-client `CTL_DGPU_USE` holds via `sex_pdx::power::control`.
//! 3. Attempts clean GSP unload, falling back to kernel-driven PCIe FLR +
//!    VT-d reattach (`flr_begin` -> `flr_pci_after` -> `flr_restore_bars` ->
//!    `flr_vtd_reattach` -> `fresh_epoch`) before either returning to service
//!    or cleanly releasing the PCI lease so ACPI can enter D3cold.

use sex_gpu_nv::{Error, Mmio};
use sex_laptop::dgpu_policy::{ClientHoldTracker, Use};
use sex_pdx::nvidia_gpu as n;
use sex_pdx::pci_command as c;

/// Classified PD 53 GPU fault reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    Bar0Lost,
    RpcTimeout,
    GspEventError,
    MmuOrRcFault,
}

/// Outcome of PD 53 fault recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryOutcome {
    /// FLR + VT-d reattach succeeded; service can re-enter dormant or fresh epoch.
    FlrRecoveredToDormant { epoch: u64 },
    /// Clean release to D3cold completed without FLR.
    ReleasedToD3Cold,
    /// Recovery failed; lease parked safely to avoid wedged DMA.
    ParkedFailed,
}

/// Check BAR0 PCI config/boot0 register health (`u32::MAX` or `0` indicates link/power drop).
#[inline]
pub fn check_bar0_health(bar0: &mut impl Mmio) -> bool {
    let boot0 = bar0.read(0);
    boot0 != 0 && boot0 != u32::MAX
}

/// Classify a `sex_gpu_nv::Error` observed during event polling or RPC.
pub const fn classify_error(err: &Error) -> FaultKind {
    match err {
        Error::Timeout { .. } => FaultKind::RpcTimeout,
        Error::FalconFailed { .. } | Error::Wpr2Busy(_) => FaultKind::MmuOrRcFault,
        _ => FaultKind::GspEventError,
    }
}

/// Send an asynchronous GPU display state notification to `sexdisplay` over `SLOT_DISPLAY`.
#[inline]
pub fn notify_display_event(event: u64, arg1: u64, arg2: u64) {
    let _ = sex_pdx::pdx_call(sex_pdx::SLOT_DISPLAY, n::DISPLAY_EVENT_OP, event, arg1, arg2);
}

/// Publish current `ClientHoldTracker` counts to `sexacpi` via `CTL_DGPU_USE`.
#[inline]
pub fn report_dgpu_holds(tracker: &ClientHoldTracker) {
    let _ = sex_pdx::power::control(
        sex_pdx::power::CTL_DGPU_USE,
        tracker.encoded_use(Use::Clients),
    );
    let _ = sex_pdx::power::control(
        sex_pdx::power::CTL_DGPU_USE,
        tracker.encoded_use(Use::Displays),
    );
}

/// Clear all holds and notify `sexdisplay` + `sexacpi` before giving up the GPU lease.
pub fn clear_holds_and_notify(tracker: &mut ClientHoldTracker, event: u64) {
    tracker.clear_all();
    report_dgpu_holds(tracker);
    notify_display_event(event, 0, 0);
}

/// Execute PD 53 device fault recovery: notify `sexdisplay` (`DEVICE_LOST`), clear
/// holds, execute FLR + VT-d reattach if needed, and release the PCI lease so
/// ACPI can power-gate cleanly to D3cold instead of hanging the bus.
#[inline(never)]
pub fn handle_device_fault(
    kind: FaultKind,
    tracker: &mut ClientHoldTracker,
    bar0: &mut impl Mmio,
) -> RecoveryOutcome {
    clear_holds_and_notify(tracker, n::GPU_EVENT_DEVICE_LOST);
    let bar0_ok = check_bar0_health(bar0);

    // Run kernel-mediated FLR + VT-d reattach sequence so any wedge/MMU fault
    // resets the silicon cleanly before dropping the PCI lease.
    #[cfg(target_arch = "x86_64")]
    let flr_ok = if !bar0_ok || matches!(kind, FaultKind::Bar0Lost | FaultKind::MmuOrRcFault | FaultKind::RpcTimeout) {
        let b = n::flr_begin(n::SLOT);
        let p = b.and_then(|_| n::flr_pci_after(n::SLOT));
        let r = p.and_then(|_| n::flr_restore_bars(n::SLOT));
        let v = r.and_then(|_| n::flr_vtd_reattach(n::SLOT));
        let e = v.and_then(|_| n::fresh_epoch(n::SLOT));
        e.is_ok()
    } else {
        true
    };
    #[cfg(not(target_arch = "x86_64"))]
    let flr_ok = true;

    #[cfg(target_arch = "x86_64")]
    let epoch = n::current_epoch(n::SLOT).unwrap_or(0);
    #[cfg(not(target_arch = "x86_64"))]
    let epoch = 0u64;
    let released = c::lease_release(n::SLOT).is_ok();
    if flr_ok && released {
        if bar0_ok && matches!(kind, FaultKind::GspEventError) {
            RecoveryOutcome::ReleasedToD3Cold
        } else {
            RecoveryOutcome::FlrRecoveredToDormant { epoch }
        }
    } else if released {
        RecoveryOutcome::ReleasedToD3Cold
    } else {
        RecoveryOutcome::ParkedFailed
    }
}
