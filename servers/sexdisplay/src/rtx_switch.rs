// SPDX-License-Identifier: GPL-3.0-only
//! Transactional live `iGPU <-> RTX` desktop switch controller for `sexdisplay`.
//!
//! Coordinates non-blocking scanout handoff without dropping the live desktop
//! plane or leaking dGPU lease/aperture/surface/fence handles:
//! 1. **Quiesce**: stop admitting new flips on the outgoing GPU and wait for
//!    `in_flight_flips == 0` within `QUIESCE_TIMEOUT_MS`.
//! 2. **Hand over**: acquire/release the dGPU lease and map/verify aperture
//!    within `HANDOVER_TIMEOUT_MS`.
//! 3. **Verify**: confirm the target GPU signals a fence for the new epoch
//!    within `FENCE_TIMEOUT_MS` before committing scanout.
//! 4. **Rollback**: any timeout, lease refusal, aperture error, readiness
//!    failure, or mid-switch fault deterministically rolls scanout back to
//!    `ActiveGpu::Igpu`, releases partial RTX handles, invalidates the failed
//!    epoch, and enqueues a bounded `RebindNotice`.
//!
//! Pure `no_std`, zero heap allocation, virtual-clock driven so both real
//! `sexdisplay` ticks and host soak tests exercise the exact same state machine.

/// Maximum time to wait for in-flight flips to drain before rolling back.
pub const QUIESCE_TIMEOUT_MS: u64 = 1_000;
/// Maximum time for dGPU lease handover and aperture setup.
pub const HANDOVER_TIMEOUT_MS: u64 = 2_000;
/// Maximum time to wait for target GPU readiness fence after handover.
pub const FENCE_TIMEOUT_MS: u64 = 2_000;
/// Bounded re-bind notification ring capacity (O(1) memory across 8h+ soaks).
pub const REBIND_RING_CAP: usize = 8;

/// Half-space monotonic elapsed time safe against `u64` wraparound and backward jitter.
#[inline]
fn elapsed_ms(now: u64, since: u64) -> u64 {
    let d = now.wrapping_sub(since);
    if d > u64::MAX / 2 {
        0
    } else {
        d
    }
}

/// Which GPU currently owns desktop scanout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveGpu {
    Igpu,
    Rtx,
}

impl ActiveGpu {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Igpu => "igpu",
            Self::Rtx => "rtx",
        }
    }
}

/// Cause of a switch request, rollback, or forced reset recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchReason {
    UserRequest,
    DemandStart,
    IdlePark,
    QuiesceTimeout,
    LeaseRefused,
    ApertureUnavailable,
    FenceTimeout,
    ReadyFailed,
    MidSwitchFault,
    GpuHangWatchdog,
    ForcedReset,
    DeviceSleep,
}

impl SwitchReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserRequest => "user_request",
            Self::DemandStart => "demand_start",
            Self::IdlePark => "idle_park",
            Self::QuiesceTimeout => "quiesce_timeout",
            Self::LeaseRefused => "lease_refused",
            Self::ApertureUnavailable => "aperture_unavailable",
            Self::FenceTimeout => "fence_timeout",
            Self::ReadyFailed => "ready_failed",
            Self::MidSwitchFault => "mid_switch_fault",
            Self::GpuHangWatchdog => "gpu_hang_watchdog",
            Self::ForcedReset => "forced_reset",
            Self::DeviceSleep => "device_sleep",
        }
    }
}

/// Current transactional phase of the switch controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchPhase {
    Idle,
    Quiescing {
        target: ActiveGpu,
        began_ms: u64,
        reason: SwitchReason,
    },
    HandingOver {
        target: ActiveGpu,
        began_ms: u64,
        new_generation: u64,
        lease_ready: bool,
        aperture_ready: bool,
    },
    VerifyingFence {
        target: ActiveGpu,
        began_ms: u64,
        new_generation: u64,
        required_epoch: u64,
    },
}

impl SwitchPhase {
    pub const fn code(self) -> u8 {
        match self {
            Self::Idle => 0,
            Self::Quiescing { .. } => 1,
            Self::HandingOver { .. } => 2,
            Self::VerifyingFence { .. } => 3,
        }
    }
}

/// External event fed into `RtxSwitchController::step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchEvent {
    Tick,
    FlipDrained,
    LeaseGranted { generation: u64 },
    LeaseRefused,
    ApertureMapped,
    ApertureFailed,
    FenceVerified { epoch: u64 },
    ReadyFailed,
    MidSwitchFault,
}

/// Action returned to the caller (`sexdisplay` or host driver harness).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchAction {
    None,
    QuiesceFlips {
        target: ActiveGpu,
    },
    HandoverLease {
        target: ActiveGpu,
        generation: u64,
    },
    VerifyFence {
        target: ActiveGpu,
        generation: u64,
        required_epoch: u64,
    },
    CommitScanout {
        active: ActiveGpu,
        generation: u64,
        epoch: u64,
    },
    RollbackToIgpu {
        generation: u64,
        invalidated_epoch: u64,
        reason: SwitchReason,
        released_surfaces: u32,
        invalidated_fences: u32,
    },
}

/// Fixed-size notice telling clients their old GPU epoch was invalidated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RebindNotice {
    pub invalidated_epoch: u64,
    pub new_generation: u64,
    pub reason: SwitchReason,
    pub at_ms: u64,
}

/// Diagnostic snapshot emitted in `[display.rtx_switch]` and verified by soak tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwitchSnapshot {
    pub active: ActiveGpu,
    pub phase_code: u8,
    pub generation: u64,
    pub epoch: u64,
    pub in_flight_flips: u32,
    pub live_leases: u32,
    pub live_surfaces: u32,
    pub live_fences: u32,
    pub peak_leases: u32,
    pub peak_surfaces: u32,
    pub peak_fences: u32,
    pub switches_ok: u64,
    pub switches_rolled_back: u64,
    pub reset_recoveries: u64,
    pub aborted_flips: u64,
    pub total_flips: u64,
    pub total_faults: u64,
    pub rebind_len: u8,
}

/// Non-blocking transactional switch controller.
pub struct RtxSwitchController {
    active: ActiveGpu,
    phase: SwitchPhase,
    generation: u64,
    epoch: u64,
    next_fence_id: u64,
    min_valid_fence_id: u64,
    in_flight_flips: u32,
    live_leases: u32,
    pending_rtx_lease: bool,
    live_surfaces: u32,
    live_fences: u32,
    peak_leases: u32,
    peak_surfaces: u32,
    peak_fences: u32,
    switches_ok: u64,
    switches_rolled_back: u64,
    reset_recoveries: u64,
    aborted_flips: u64,
    total_flips: u64,
    total_faults: u64,
    rebind_ring: [Option<RebindNotice>; REBIND_RING_CAP],
    rebind_head: usize,
    rebind_len: usize,
}

impl RtxSwitchController {
    pub const fn new() -> Self {
        Self {
            active: ActiveGpu::Igpu,
            phase: SwitchPhase::Idle,
            generation: 1,
            epoch: 1,
            next_fence_id: 1,
            min_valid_fence_id: 1,
            in_flight_flips: 0,
            live_leases: 0,
            pending_rtx_lease: false,
            live_surfaces: 0,
            live_fences: 0,
            peak_leases: 0,
            peak_surfaces: 0,
            peak_fences: 0,
            switches_ok: 0,
            switches_rolled_back: 0,
            reset_recoveries: 0,
            aborted_flips: 0,
            total_flips: 0,
            total_faults: 0,
            rebind_ring: [None; REBIND_RING_CAP],
            rebind_head: 0,
            rebind_len: 0,
        }
    }

    #[cfg(test)]
    pub const fn active(&self) -> ActiveGpu {
        self.active
    }

    #[cfg(test)]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[cfg(test)]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Track a new frame flip on the currently active scanout.
    ///
    /// Refuses new flips while a switch transaction is quiescing/handing over
    /// so the outgoing GPU drains deterministically.
    pub fn begin_flip(&mut self) -> Result<u64, SwitchReason> {
        if !matches!(self.phase, SwitchPhase::Idle) {
            return Err(SwitchReason::QuiesceTimeout);
        }
        let fence_id = self.next_fence_id;
        self.next_fence_id = self.next_fence_id.wrapping_add(1).max(1);
        self.in_flight_flips = self.in_flight_flips.saturating_add(1);
        self.live_fences = self.live_fences.saturating_add(1);
        if self.live_fences > self.peak_fences {
            self.peak_fences = self.live_fences;
        }
        self.total_flips = self.total_flips.wrapping_add(1);
        Ok(fence_id)
    }

    /// Retire a successfully presented flip and its fence.
    /// Rejects orphaned fences invalidated by an earlier rollback or drain.
    pub fn complete_flip(&mut self, fence_id: u64) -> bool {
        if fence_id == 0 || fence_id < self.min_valid_fence_id || self.in_flight_flips == 0 {
            return false;
        }
        self.in_flight_flips -= 1;
        self.live_fences = self.live_fences.saturating_sub(1);
        true
    }

    /// Abort a failed flip and retire its fence slot cleanly.
    /// Rejects orphaned fences invalidated by an earlier rollback or drain.
    pub fn abort_flip(&mut self, fence_id: u64) -> bool {
        if fence_id == 0 || fence_id < self.min_valid_fence_id || self.in_flight_flips == 0 {
            return false;
        }
        self.in_flight_flips -= 1;
        self.live_fences = self.live_fences.saturating_sub(1);
        self.aborted_flips = self.aborted_flips.wrapping_add(1);
        true
    }

    /// Acquire a tracked RTX-bound scanout surface handle.
    pub fn acquire_surface(&mut self) -> u32 {
        self.live_surfaces = self.live_surfaces.saturating_add(1);
        if self.live_surfaces > self.peak_surfaces {
            self.peak_surfaces = self.live_surfaces;
        }
        self.live_surfaces
    }

    /// Release a tracked RTX-bound scanout surface handle.
    pub fn release_surface(&mut self) -> bool {
        if self.live_surfaces == 0 {
            return false;
        }
        self.live_surfaces -= 1;
        true
    }

    fn inc_lease(&mut self) {
        self.live_leases = self.live_leases.saturating_add(1);
        if self.live_leases > self.peak_leases {
            self.peak_leases = self.live_leases;
        }
    }

    fn dec_lease(&mut self) {
        self.live_leases = self.live_leases.saturating_sub(1);
    }

    /// Begin a transactional live switch to `target`.
    pub fn request_switch(
        &mut self,
        target: ActiveGpu,
        now_ms: u64,
        reason: SwitchReason,
    ) -> SwitchAction {
        if !matches!(self.phase, SwitchPhase::Idle) || target == self.active {
            return SwitchAction::None;
        }
        if self.in_flight_flips > 0 {
            self.phase = SwitchPhase::Quiescing {
                target,
                began_ms: now_ms,
                reason,
            };
            return SwitchAction::QuiesceFlips { target };
        }
        self.enter_handover(target, now_ms)
    }

    fn enter_handover(&mut self, target: ActiveGpu, now_ms: u64) -> SwitchAction {
        let new_generation = self.generation.saturating_add(1);
        self.pending_rtx_lease = false;
        self.phase = SwitchPhase::HandingOver {
            target,
            began_ms: now_ms,
            new_generation,
            lease_ready: false,
            aperture_ready: target == ActiveGpu::Igpu,
        };
        SwitchAction::HandoverLease {
            target,
            generation: new_generation,
        }
    }

    /// Advance the switch state machine without blocking.
    pub fn step(&mut self, now_ms: u64, event: SwitchEvent) -> SwitchAction {
        match self.phase {
            SwitchPhase::Idle => {
                if matches!(event, SwitchEvent::MidSwitchFault) {
                    return self.record_display_fault(now_ms, SwitchReason::MidSwitchFault);
                }
                SwitchAction::None
            }
            SwitchPhase::Quiescing {
                target,
                began_ms,
                ..
            } => {
                if matches!(event, SwitchEvent::MidSwitchFault) {
                    return self.rollback(now_ms, SwitchReason::MidSwitchFault, false);
                }
                if self.in_flight_flips == 0 || matches!(event, SwitchEvent::FlipDrained) {
                    if self.in_flight_flips > 0 {
                        // Explicit drain signal retires drained flip accounting cleanly
                        // and invalidates any stale fence tokens issued before this drain.
                        self.live_fences = self.live_fences.saturating_sub(self.in_flight_flips);
                        self.in_flight_flips = 0;
                        self.min_valid_fence_id = self.next_fence_id;
                    }
                    return self.enter_handover(target, now_ms);
                }
                if elapsed_ms(now_ms, began_ms) >= QUIESCE_TIMEOUT_MS {
                    return self.rollback(now_ms, SwitchReason::QuiesceTimeout, false);
                }
                SwitchAction::None
            }
            SwitchPhase::HandingOver {
                target,
                began_ms,
                mut new_generation,
                mut lease_ready,
                mut aperture_ready,
            } => {
                match event {
                    SwitchEvent::LeaseGranted { generation } => {
                        if generation < new_generation || generation <= self.generation {
                            return self.rollback(now_ms, SwitchReason::LeaseRefused, false);
                        }
                        new_generation = generation;
                        if target == ActiveGpu::Rtx && !self.pending_rtx_lease {
                            self.pending_rtx_lease = true;
                            self.inc_lease();
                        }
                        lease_ready = true;
                    }
                    SwitchEvent::LeaseRefused => {
                        return self.rollback(now_ms, SwitchReason::LeaseRefused, false);
                    }
                    SwitchEvent::ApertureMapped => {
                        aperture_ready = true;
                    }
                    SwitchEvent::ApertureFailed => {
                        return self.rollback(now_ms, SwitchReason::ApertureUnavailable, false);
                    }
                    SwitchEvent::MidSwitchFault => {
                        return self.rollback(now_ms, SwitchReason::MidSwitchFault, false);
                    }
                    SwitchEvent::Tick => {
                        if elapsed_ms(now_ms, began_ms) >= HANDOVER_TIMEOUT_MS {
                            let reason = if !lease_ready {
                                SwitchReason::LeaseRefused
                            } else {
                                SwitchReason::ApertureUnavailable
                            };
                            return self.rollback(now_ms, reason, false);
                        }
                    }
                    _ => {}
                }
                if lease_ready && aperture_ready {
                    let required_epoch = self.epoch.saturating_add(1);
                    self.phase = SwitchPhase::VerifyingFence {
                        target,
                        began_ms: now_ms,
                        new_generation,
                        required_epoch,
                    };
                    return SwitchAction::VerifyFence {
                        target,
                        generation: new_generation,
                        required_epoch,
                    };
                }
                self.phase = SwitchPhase::HandingOver {
                    target,
                    began_ms,
                    new_generation,
                    lease_ready,
                    aperture_ready,
                };
                SwitchAction::None
            }
            SwitchPhase::VerifyingFence {
                target,
                began_ms,
                new_generation,
                required_epoch,
            } => match event {
                SwitchEvent::FenceVerified { epoch } if epoch == required_epoch => {
                    self.commit(target, new_generation, required_epoch)
                }
                SwitchEvent::FenceVerified { .. } | SwitchEvent::ReadyFailed => {
                    self.rollback(now_ms, SwitchReason::ReadyFailed, false)
                }
                SwitchEvent::MidSwitchFault => {
                    self.rollback(now_ms, SwitchReason::MidSwitchFault, false)
                }
                SwitchEvent::Tick if elapsed_ms(now_ms, began_ms) >= FENCE_TIMEOUT_MS => {
                    self.rollback(now_ms, SwitchReason::FenceTimeout, false)
                }
                _ => SwitchAction::None,
            },
        }
    }

    fn commit(&mut self, target: ActiveGpu, new_generation: u64, new_epoch: u64) -> SwitchAction {
        let prev = self.active;
        if prev == ActiveGpu::Rtx && target == ActiveGpu::Igpu {
            self.dec_lease();
            self.live_surfaces = 0;
        }
        self.pending_rtx_lease = false;
        self.active = target;
        self.generation = new_generation;
        self.epoch = new_epoch;
        self.phase = SwitchPhase::Idle;
        self.switches_ok = self.switches_ok.wrapping_add(1);
        SwitchAction::CommitScanout {
            active: target,
            generation: new_generation,
            epoch: new_epoch,
        }
    }

    fn rollback(
        &mut self,
        now_ms: u64,
        reason: SwitchReason,
        count_as_reset: bool,
    ) -> SwitchAction {
        let invalidated_epoch = self.epoch;
        self.epoch = self.epoch.saturating_add(1);
        if self.pending_rtx_lease {
            self.pending_rtx_lease = false;
            self.dec_lease();
        }
        if self.active == ActiveGpu::Rtx {
            self.dec_lease();
        }
        let invalidated_fences = self.live_fences;
        if self.in_flight_flips > 0 {
            self.aborted_flips = self.aborted_flips.wrapping_add(u64::from(self.in_flight_flips));
            self.in_flight_flips = 0;
        }
        self.live_fences = 0;
        self.min_valid_fence_id = self.next_fence_id;
        let released_surfaces = self.live_surfaces;
        self.live_surfaces = 0;
        self.active = ActiveGpu::Igpu;
        self.phase = SwitchPhase::Idle;
        self.switches_rolled_back = self.switches_rolled_back.wrapping_add(1);
        if count_as_reset {
            self.reset_recoveries = self.reset_recoveries.wrapping_add(1);
        }
        self.push_rebind(RebindNotice {
            invalidated_epoch,
            new_generation: self.generation,
            reason,
            at_ms: now_ms,
        });
        SwitchAction::RollbackToIgpu {
            generation: self.generation,
            invalidated_epoch,
            reason,
            released_surfaces,
            invalidated_fences,
        }
    }

    /// Integrate `#1673` forced RTX reset recovery mid-frame:
    /// invalidate the old epoch, abort in-flight RTX flips safely, fall back
    /// immediately to `iGPU` scanout, advance generation, and notify clients.
    pub fn handle_forced_reset(
        &mut self,
        now_ms: u64,
        new_generation: u64,
        reason: SwitchReason,
    ) -> SwitchAction {
        self.total_faults = self.total_faults.wrapping_add(1);
        if new_generation > self.generation {
            self.generation = new_generation;
        } else {
            self.generation = self.generation.saturating_add(1);
        }
        self.rollback(now_ms, reason, true)
    }

    /// Record a display backend fault (`intel_fallback` / `amd_fallback` / flip error).
    pub fn record_display_fault(
        &mut self,
        now_ms: u64,
        reason: SwitchReason,
    ) -> SwitchAction {
        self.total_faults = self.total_faults.wrapping_add(1);
        if self.active == ActiveGpu::Rtx || !matches!(self.phase, SwitchPhase::Idle) {
            return self.rollback(now_ms, reason, false);
        }
        SwitchAction::None
    }

    /// Handle system sleep/wake cleanly (`OP_DEVICE_SLEEP`).
    pub fn on_device_sleep(&mut self, asleep: bool, now_ms: u64) -> SwitchAction {
        if asleep && !matches!(self.phase, SwitchPhase::Idle) {
            return self.rollback(now_ms, SwitchReason::DeviceSleep, false);
        }
        if asleep && self.active == ActiveGpu::Rtx {
            return self.request_switch(ActiveGpu::Igpu, now_ms, SwitchReason::DeviceSleep);
        }
        if !asleep && !matches!(self.phase, SwitchPhase::Idle) {
            return self.rollback(now_ms, SwitchReason::DeviceSleep, false);
        }
        SwitchAction::None
    }

    fn push_rebind(&mut self, notice: RebindNotice) {
        let idx = (self.rebind_head + self.rebind_len) % REBIND_RING_CAP;
        if self.rebind_len == REBIND_RING_CAP {
            self.rebind_ring[self.rebind_head] = Some(notice);
            self.rebind_head = (self.rebind_head + 1) % REBIND_RING_CAP;
        } else {
            self.rebind_ring[idx] = Some(notice);
            self.rebind_len += 1;
        }
    }

    /// Pop the oldest pending client re-bind notice.
    pub fn pop_rebind_notice(&mut self) -> Option<RebindNotice> {
        if self.rebind_len == 0 {
            return None;
        }
        let notice = self.rebind_ring[self.rebind_head].take();
        self.rebind_head = (self.rebind_head + 1) % REBIND_RING_CAP;
        self.rebind_len -= 1;
        notice
    }

    pub fn snapshot(&self) -> SwitchSnapshot {
        SwitchSnapshot {
            active: self.active,
            phase_code: self.phase.code(),
            generation: self.generation,
            epoch: self.epoch,
            in_flight_flips: self.in_flight_flips,
            live_leases: self.live_leases,
            live_surfaces: self.live_surfaces,
            live_fences: self.live_fences,
            peak_leases: self.peak_leases,
            peak_surfaces: self.peak_surfaces,
            peak_fences: self.peak_fences,
            switches_ok: self.switches_ok,
            switches_rolled_back: self.switches_rolled_back,
            reset_recoveries: self.reset_recoveries,
            aborted_flips: self.aborted_flips,
            total_flips: self.total_flips,
            total_faults: self.total_faults,
            rebind_len: self.rebind_len as u8,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_switch(ctrl: &mut RtxSwitchController, target: ActiveGpu, now: &mut u64) {
        let a = ctrl.request_switch(target, *now, SwitchReason::UserRequest);
        match a {
            SwitchAction::QuiesceFlips { .. } => {
                *now += 8;
                let next = ctrl.step(*now, SwitchEvent::FlipDrained);
                assert!(matches!(next, SwitchAction::HandoverLease { .. }));
            }
            SwitchAction::HandoverLease { .. } => {}
            other => panic!("unexpected switch start action: {:?}", other),
        }
        let gen = ctrl.generation().saturating_add(1);
        *now += 16;
        let v = match ctrl.step(*now, SwitchEvent::LeaseGranted { generation: gen }) {
            SwitchAction::None => ctrl.step(*now, SwitchEvent::ApertureMapped),
            other => other,
        };
        let req_epoch = match v {
            SwitchAction::VerifyFence { required_epoch, .. } => required_epoch,
            other => panic!("expected VerifyFence, got {:?}", other),
        };
        *now += 16;
        let done = ctrl.step(*now, SwitchEvent::FenceVerified { epoch: req_epoch });
        assert_eq!(
            done,
            SwitchAction::CommitScanout {
                active: target,
                generation: gen,
                epoch: req_epoch,
            }
        );
    }

    #[test]
    fn basic_igpu_rtx_igpu_roundtrip() {
        let mut ctrl = RtxSwitchController::new();
        let mut now = 100;
        let f0 = ctrl.begin_flip().unwrap();
        assert_eq!(
            ctrl.request_switch(ActiveGpu::Rtx, now, SwitchReason::DemandStart),
            SwitchAction::QuiesceFlips { target: ActiveGpu::Rtx }
        );
        // New flips rejected while quiescing.
        assert_eq!(ctrl.begin_flip(), Err(SwitchReason::QuiesceTimeout));
        assert!(ctrl.complete_flip(f0));
        now += 10;
        assert!(matches!(
            ctrl.step(now, SwitchEvent::Tick),
            SwitchAction::HandoverLease { target: ActiveGpu::Rtx, .. }
        ));
        let gen = ctrl.generation() + 1;
        let _ = ctrl.step(now + 5, SwitchEvent::LeaseGranted { generation: gen });
        let verify = ctrl.step(now + 10, SwitchEvent::ApertureMapped);
        let req_epoch = match verify {
            SwitchAction::VerifyFence { required_epoch, .. } => required_epoch,
            other => panic!("expected VerifyFence, got {:?}", other),
        };
        assert!(matches!(
            ctrl.step(now + 15, SwitchEvent::FenceVerified { epoch: req_epoch }),
            SwitchAction::CommitScanout { active: ActiveGpu::Rtx, .. }
        ));
        let s = ctrl.snapshot();
        assert_eq!(s.active, ActiveGpu::Rtx);
        assert_eq!(s.live_leases, 1);
        assert_eq!(s.live_fences, 0);
        assert_eq!(s.in_flight_flips, 0);

        // Switch back to iGPU and verify zero leaked handles.
        ctrl.acquire_surface();
        now += 50;
        run_switch(&mut ctrl, ActiveGpu::Igpu, &mut now);
        let s = ctrl.snapshot();
        assert_eq!(s.active, ActiveGpu::Igpu);
        assert_eq!(s.live_leases, 0);
        assert_eq!(s.live_surfaces, 0);
        assert_eq!(s.live_fences, 0);
        assert_eq!(s.switches_ok, 2);
    }

    #[test]
    fn fifty_consecutive_live_switches_zero_leaks_and_rollback_injection() {
        let mut ctrl = RtxSwitchController::new();
        let mut now = 0u64;

        for i in 0..50u64 {
            let target = if i % 2 == 0 {
                ActiveGpu::Rtx
            } else {
                ActiveGpu::Igpu
            };
            // Keep real frame flip active before switching.
            let flip = ctrl.begin_flip().unwrap();
            if target == ActiveGpu::Rtx {
                let _ = ctrl.acquire_surface();
            }
            assert!(ctrl.complete_flip(flip));

            // Inject a mid-switch failure on every 10th switch and verify clean rollback.
            if i % 10 == 5 {
                let _ = ctrl.request_switch(target, now, SwitchReason::UserRequest);
                now += 5;
                let rb = ctrl.step(now, SwitchEvent::MidSwitchFault);
                assert!(matches!(
                    rb,
                    SwitchAction::RollbackToIgpu {
                        reason: SwitchReason::MidSwitchFault,
                        ..
                    }
                ));
                assert_eq!(ctrl.active(), ActiveGpu::Igpu);
                assert_eq!(ctrl.snapshot().live_leases, 0);
                assert_eq!(ctrl.snapshot().live_surfaces, 0);
                assert_eq!(ctrl.snapshot().live_fences, 0);
                assert!(ctrl.pop_rebind_notice().is_some());
            }

            // Always complete the full requested live switch.
            if ctrl.active() != target {
                run_switch(&mut ctrl, target, &mut now);
            }
            assert_eq!(ctrl.active(), target);
            assert_eq!(ctrl.snapshot().in_flight_flips, 0);
            assert_eq!(ctrl.snapshot().live_fences, 0);
            let expected_leases = u32::from(target == ActiveGpu::Rtx);
            assert_eq!(ctrl.snapshot().live_leases, expected_leases);
        }

        // Return to iGPU and verify spotless counters.
        if ctrl.active() != ActiveGpu::Igpu {
            run_switch(&mut ctrl, ActiveGpu::Igpu, &mut now);
        }
        let s = ctrl.snapshot();
        assert_eq!(s.active, ActiveGpu::Igpu);
        assert_eq!(s.live_leases, 0);
        assert_eq!(s.live_surfaces, 0);
        assert_eq!(s.live_fences, 0);
        assert_eq!(s.in_flight_flips, 0);
        assert_eq!(s.switches_rolled_back, 5);
        assert!(s.switches_ok >= 45);
        assert_eq!(s.peak_leases, 1);
    }

    #[test]
    fn rollback_on_every_phase_timeout_and_failure() {
        let mut ctrl = RtxSwitchController::new();
        let mut now = 1_000;

        // 1. QuiesceTimeout
        let _f = ctrl.begin_flip().unwrap();
        let _ = ctrl.request_switch(ActiveGpu::Rtx, now, SwitchReason::DemandStart);
        let rb = ctrl.step(now + QUIESCE_TIMEOUT_MS, SwitchEvent::Tick);
        assert!(matches!(
            rb,
            SwitchAction::RollbackToIgpu {
                reason: SwitchReason::QuiesceTimeout,
                ..
            }
        ));
        assert_eq!(ctrl.snapshot().in_flight_flips, 0);
        assert_eq!(ctrl.snapshot().live_leases, 0);

        // 2. LeaseRefused
        let _ = ctrl.request_switch(ActiveGpu::Rtx, now + 2_000, SwitchReason::DemandStart);
        let rb = ctrl.step(now + 2_010, SwitchEvent::LeaseRefused);
        assert!(matches!(
            rb,
            SwitchAction::RollbackToIgpu {
                reason: SwitchReason::LeaseRefused,
                ..
            }
        ));

        // 3. ApertureUnavailable after lease already granted -> partial lease released!
        let _ = ctrl.request_switch(ActiveGpu::Rtx, now + 3_000, SwitchReason::DemandStart);
        let gen = ctrl.generation() + 1;
        let _ = ctrl.step(now + 3_010, SwitchEvent::LeaseGranted { generation: gen });
        assert_eq!(ctrl.snapshot().live_leases, 1);
        let rb = ctrl.step(now + 3_020, SwitchEvent::ApertureFailed);
        assert!(matches!(
            rb,
            SwitchAction::RollbackToIgpu {
                reason: SwitchReason::ApertureUnavailable,
                ..
            }
        ));
        assert_eq!(ctrl.snapshot().live_leases, 0);

        // 4. FenceTimeout
        let _ = ctrl.request_switch(ActiveGpu::Rtx, now + 4_000, SwitchReason::DemandStart);
        let gen = ctrl.generation() + 1;
        let _ = ctrl.step(now + 4_010, SwitchEvent::LeaseGranted { generation: gen });
        let _ = ctrl.step(now + 4_020, SwitchEvent::ApertureMapped);
        let rb = ctrl.step(now + 4_020 + FENCE_TIMEOUT_MS, SwitchEvent::Tick);
        assert!(matches!(
            rb,
            SwitchAction::RollbackToIgpu {
                reason: SwitchReason::FenceTimeout,
                ..
            }
        ));
        assert_eq!(ctrl.snapshot().live_leases, 0);
        assert_eq!(ctrl.snapshot().active, ActiveGpu::Igpu);

        // 5. ReadyFailed
        let _ = ctrl.request_switch(ActiveGpu::Rtx, now + 7_000, SwitchReason::DemandStart);
        let gen = ctrl.generation() + 1;
        let _ = ctrl.step(now + 7_010, SwitchEvent::LeaseGranted { generation: gen });
        let _ = ctrl.step(now + 7_020, SwitchEvent::ApertureMapped);
        let rb = ctrl.step(now + 7_030, SwitchEvent::ReadyFailed);
        assert!(matches!(
            rb,
            SwitchAction::RollbackToIgpu {
                reason: SwitchReason::ReadyFailed,
                ..
            }
        ));
        assert_eq!(ctrl.snapshot().live_leases, 0);

        // Controller recovers cleanly for the next live switch.
        now = 9_000;
        run_switch(&mut ctrl, ActiveGpu::Rtx, &mut now);
        assert_eq!(ctrl.active(), ActiveGpu::Rtx);
    }

    #[test]
    fn forced_reset_mid_frame_invalidates_epoch_and_keeps_igpu_scanout() {
        let mut ctrl = RtxSwitchController::new();
        let mut now = 500;
        run_switch(&mut ctrl, ActiveGpu::Rtx, &mut now);
        let old_epoch = ctrl.epoch();
        let old_gen = ctrl.generation();
        let _surface = ctrl.acquire_surface();
        let _mid_frame_flip = ctrl.begin_flip().unwrap();

        // Simulate #1673 forced reset + broker power-cycle at generation + 1.
        let rb = ctrl.handle_forced_reset(now + 20, old_gen + 1, SwitchReason::ForcedReset);
        assert!(matches!(
            rb,
            SwitchAction::RollbackToIgpu {
                generation,
                invalidated_epoch,
                reason: SwitchReason::ForcedReset,
                released_surfaces: 1,
                invalidated_fences: 1,
            } if generation == old_gen + 1 && invalidated_epoch == old_epoch
        ));
        let s = ctrl.snapshot();
        assert_eq!(s.active, ActiveGpu::Igpu);
        assert_eq!(s.live_leases, 0);
        assert_eq!(s.live_surfaces, 0);
        assert_eq!(s.live_fences, 0);
        assert_eq!(s.in_flight_flips, 0);
        assert_eq!(s.reset_recoveries, 1);
        assert!(s.epoch > old_epoch);

        let notice = ctrl.pop_rebind_notice().unwrap();
        assert_eq!(notice.invalidated_epoch, old_epoch);
        assert_eq!(notice.new_generation, old_gen + 1);

        // Desktop continues scanning out on iGPU immediately.
        let igpu_flip = ctrl.begin_flip().unwrap();
        assert!(ctrl.complete_flip(igpu_flip));

        // After power cycle, RTX can be re-enabled cleanly on the next generation.
        now += 100;
        run_switch(&mut ctrl, ActiveGpu::Rtx, &mut now);
        assert_eq!(ctrl.active(), ActiveGpu::Rtx);
        assert_eq!(ctrl.snapshot().live_leases, 1);
    }

    #[test]
    fn accelerated_eight_hour_rtx_desktop_soak_zero_growth() {
        const EIGHT_HOURS_MS: u64 = 28_800 * 1_000;
        const FRAME_STEP_MS: u64 = 1_000; // 1 s virtual ticks with batched 60-frame bursts

        let mut ctrl = RtxSwitchController::new();
        let mut now = 0u64;
        let mut injected_reset = false;
        let mut last_switch_bucket = 0u64;
        run_switch(&mut ctrl, ActiveGpu::Rtx, &mut now);

        while now < EIGHT_HOURS_MS {
            // Simulate 60 desktop frames per second presented on the active GPU.
            for _ in 0..60 {
                let f = ctrl.begin_flip().unwrap();
                assert!(ctrl.complete_flip(f));
            }
            // Periodic surface open/close churn.
            if (now / 1_000) % 30 == 0 {
                let _ = ctrl.acquire_surface();
                assert!(ctrl.release_surface());
            }
            // Periodic live switch every 15 minutes (32 switches across 8 hours).
            let bucket = now / (900 * 1_000);
            if bucket > last_switch_bucket {
                last_switch_bucket = bucket;
                let target = if ctrl.active() == ActiveGpu::Rtx {
                    ActiveGpu::Igpu
                } else {
                    ActiveGpu::Rtx
                };
                run_switch(&mut ctrl, target, &mut now);
            }
            // Inject a single mid-soak forced reset at hour 4 and recover back to RTX.
            if !injected_reset && now >= 14_400 * 1_000 {
                injected_reset = true;
                let gen = ctrl.generation() + 1;
                let _ = ctrl.handle_forced_reset(now, gen, SwitchReason::GpuHangWatchdog);
                assert_eq!(ctrl.active(), ActiveGpu::Igpu);
                while ctrl.pop_rebind_notice().is_some() {}
                run_switch(&mut ctrl, ActiveGpu::Rtx, &mut now);
            }
            now += FRAME_STEP_MS;
        }

        // Drain any remaining rebind notices and inspect high-water marks.
        while ctrl.pop_rebind_notice().is_some() {}
        let s = ctrl.snapshot();
        assert_eq!(s.in_flight_flips, 0);
        assert_eq!(s.live_fences, 0);
        assert_eq!(s.live_surfaces, 0);
        assert_eq!(s.live_leases, u32::from(s.active == ActiveGpu::Rtx));
        assert!(s.peak_leases <= 1);
        assert!(s.peak_surfaces <= 1);
        assert!(s.peak_fences <= 1);
        assert_eq!(s.rebind_len, 0);
        assert!(s.total_flips >= 1_700_000);
        assert_eq!(s.reset_recoveries, 1);
    }

    #[test]
    fn clock_wraparound_uses_elapsed_ms_safely() {
        let mut ctrl = RtxSwitchController::new();
        let start = u64::MAX - 200;
        let _f = ctrl.begin_flip().unwrap();
        let _ = ctrl.request_switch(ActiveGpu::Rtx, start, SwitchReason::DemandStart);
        // Crossing u64::MAX by +400 ms must NOT falsely time out quiesce.
        assert_eq!(ctrl.step(start.wrapping_add(400), SwitchEvent::Tick), SwitchAction::None);
        // Crossing past QUIESCE_TIMEOUT_MS triggers deterministic rollback.
        let rb = ctrl.step(start.wrapping_add(QUIESCE_TIMEOUT_MS), SwitchEvent::Tick);
        assert!(matches!(
            rb,
            SwitchAction::RollbackToIgpu {
                reason: SwitchReason::QuiesceTimeout,
                ..
            }
        ));
    }

    #[test]
    fn sleep_mid_handover_rolls_back_without_leaking_pending_lease() {
        let mut ctrl = RtxSwitchController::new();
        let _ = ctrl.request_switch(ActiveGpu::Rtx, 100, SwitchReason::DemandStart);
        let gen = ctrl.generation() + 1;
        let _ = ctrl.step(110, SwitchEvent::LeaseGranted { generation: gen });
        assert_eq!(ctrl.snapshot().live_leases, 1);

        let rb = ctrl.on_device_sleep(true, 120);
        assert!(matches!(
            rb,
            SwitchAction::RollbackToIgpu {
                reason: SwitchReason::DeviceSleep,
                ..
            }
        ));
        assert_eq!(ctrl.active(), ActiveGpu::Igpu);
        assert_eq!(ctrl.snapshot().live_leases, 0);
        assert_eq!(ctrl.snapshot().phase_code, 0);
    }

    #[test]
    fn lease_granted_rejects_stale_and_commits_real_future_generation() {
        let mut ctrl = RtxSwitchController::new();
        let base_gen = ctrl.generation();
        let _ = ctrl.request_switch(ActiveGpu::Rtx, 10, SwitchReason::UserRequest);
        // Reject generation equal to current generation (stale/non-advancing).
        let rb = ctrl.step(20, SwitchEvent::LeaseGranted { generation: base_gen });
        assert!(matches!(
            rb,
            SwitchAction::RollbackToIgpu {
                reason: SwitchReason::LeaseRefused,
                ..
            }
        ));

        // Accept a higher real generation (e.g. broker skipped a power-cycle gen) and commit it.
        let _ = ctrl.request_switch(ActiveGpu::Rtx, 30, SwitchReason::UserRequest);
        let real_gen = ctrl.generation() + 5;
        let _ = ctrl.step(40, SwitchEvent::LeaseGranted { generation: real_gen });
        let req_epoch = match ctrl.step(50, SwitchEvent::ApertureMapped) {
            SwitchAction::VerifyFence { required_epoch, .. } => required_epoch,
            other => panic!("expected VerifyFence, got {:?}", other),
        };
        assert_eq!(
            ctrl.step(60, SwitchEvent::FenceVerified { epoch: req_epoch }),
            SwitchAction::CommitScanout {
                active: ActiveGpu::Rtx,
                generation: real_gen,
                epoch: req_epoch,
            }
        );
        assert_eq!(ctrl.generation(), real_gen);
    }

    #[test]
    fn orphaned_fence_rejected_after_rollback_and_flip_drained() {
        let mut ctrl = RtxSwitchController::new();
        let old_fence = ctrl.begin_flip().unwrap();
        let _ = ctrl.request_switch(ActiveGpu::Rtx, 100, SwitchReason::UserRequest);
        let _ = ctrl.step(110, SwitchEvent::FlipDrained);
        // New flip cannot enter mid-switch; after rollback/commit old_fence stays rejected.
        let _ = ctrl.step(120, SwitchEvent::MidSwitchFault);
        let fresh_fence = ctrl.begin_flip().unwrap();
        assert!(!ctrl.complete_flip(old_fence));
        assert!(!ctrl.abort_flip(old_fence));
        assert_eq!(ctrl.snapshot().in_flight_flips, 1);
        assert!(ctrl.complete_flip(fresh_fence));
        assert_eq!(ctrl.snapshot().in_flight_flips, 0);
    }
}
