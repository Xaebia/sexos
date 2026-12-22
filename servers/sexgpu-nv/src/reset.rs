// SPDX-License-Identifier: GPL-3.0-only
//! PD 53 (`sexgpu-nv`) fault detection, FLR recovery, and clean D3cold release.
//!
//! Handles `EV_RC_TRIGGERED` / `EV_MMU_FAULT_QUEUED` / RPC timeouts / BAR0 loss
//! without leaving stale DMA holds or wedged bus-master state:
//! 1. Clears `CTL_DGPU_USE` client holds via `sex_pdx::power::control`.
//! 2. Runs kernel-driven PCIe FLR + VT-d reattach (`flr_begin` ->
//!    `flr_pci_after` -> `flr_restore_bars` -> `flr_vtd_reattach` ->
//!    `fresh_epoch`) before cleanly releasing the PCI lease (`lease_release`)
//!    so ACPI can enter D3cold.

use sex_gpu_nv::{Error, Mmio};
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

/// Publish current active client count to `sexacpi` via `CTL_DGPU_USE` (`Use::Clients = 0`).
#[inline]
pub fn report_client_holds(count: u8) {
    let _ = sex_pdx::power::control(
        sex_pdx::power::CTL_DGPU_USE,
        count.min(31) << 3,
    );
}

/// Execute PD 53 device fault recovery: clear `CTL_DGPU_USE` client holds,
/// execute FLR + VT-d reattach if needed, and release the PCI lease so
/// ACPI can power-gate cleanly to D3cold instead of hanging the bus.
#[inline(never)]
pub fn handle_device_fault(kind: FaultKind, bar0: &mut impl Mmio) -> RecoveryOutcome {
    report_client_holds(0);
    let bar0_ok = check_bar0_health(bar0);

    #[cfg(target_arch = "x86_64")]
    let flr_ok = if !bar0_ok
        || matches!(
            kind,
            FaultKind::Bar0Lost | FaultKind::MmuOrRcFault | FaultKind::RpcTimeout
        ) {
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
