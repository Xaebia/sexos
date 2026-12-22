// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Host-testable routing of a GSP-RM robust-channel (RC) notice to a program lane.
//!
//! The x17 Xid 13 was an `EV_RC_TRIGGERED` notice, not an MMU-fault record:
//! `Recovery { engine: 1, chid: 48, exception: 13, scope: 1, partition: 233 }`.
//! 48 is `ProgramSlot::new(1).chid()`. In R535.113.01 `nverror.h`, exception 13
//! is `ROBUST_CHANNEL_GR_EXCEPTION` (the same value the catalog calls Xid 13).
//!
//! R535's `_kgspRpcRCTriggered` comment says the hardware "Channel Teardown
//! sequence" is executed in GSP-RM; CPU-RM only sends client notifications.
//! So by the time this notice is readable the faulting channel has already been
//! torn down by firmware. What remains is a service-side decision:
//!
//! * the notice names exactly one of our chids -> quarantine that one lane and
//!   never run on its channel again before a verified teardown/rebuild;
//! * anything else (another chid, another engine or exception, a queued MMU
//!   notice, a malformed notice) -> the global path in `servers/sexgpu-nv`
//!   (`reset.rs`: FLR + fresh epoch, or D3cold), because nothing here may
//!   pretend that it can attribute the fault to one lane.
//!
//! These tests prove routing arithmetic and state bookkeeping only. Whether
//! the other lanes really keep completing, and whether a quarantined lane can
//! be freed and rebuilt, is an x17 hardware experiment, not a unit test.

use crate::program_slot::{ProgramSlot, COUNT};
use crate::rm::FaultNotice;

/// `ROBUST_CHANNEL_GR_EXCEPTION` (535.113.01 `nverror.h`), Xid 13.
pub const XID_GR_EXCEPTION: u32 = 13;
/// `RC_NOTIFIER_SCOPE_CHANNEL` and `RC_NOTIFIER_SCOPE_TSG`
/// (535.113.01 `g_kernel_rc_nvoc.h`). The x17 notice carried TSG (1).
pub const RC_NOTIFIER_SCOPE_CHANNEL: u32 = 0;
pub const RC_NOTIFIER_SCOPE_TSG: u32 = 1;
/// `RM_ENGINE_TYPE_GR0` (535.113.01 `gpu_engine_type.h`); also
/// `NV2080_ENGINE_TYPE_GRAPHICS`.
pub const RM_ENGINE_TYPE_GR0: u32 = 1;

/// `NV906F_CTRL_CMD_RESET_CHANNEL`, aliased as `NVC56F_CTRL_CMD_RESET_CHANNEL`
/// (535.113.01 `ctrlc36f.h` / `ctrlc56f.h`). A channel-class control.
pub const CTRL_CHANNEL_RESET: u32 = 0xc36f_0102;
/// `NV2080_CTRL_CMD_FIFO_CHANNEL_PREEMPTIVE_REMOVAL` (535.113.01
/// `ctrl2080fifo.h`): remove one channel from its runlist, then initiate RC
/// recovery after preempting it. A subdevice control taking one `hChannel`.
pub const CTRL_FIFO_CHANNEL_PREEMPTIVE_REMOVAL: u32 = 0x2080_110a;
/// `NV2080_CTRL_CMD_FIFO_CLEAR_FAULTED_BIT` (535.113.01 `ctrl2080fifo.h`):
/// clear ENGINE/PBDMA FAULTED and reschedule the faulted channel.
pub const CTRL_FIFO_CLEAR_FAULTED_BIT: u32 = 0x2080_1113;
/// `NV2080_CTRL_FIFO_CLEAR_FAULTED_BIT_FAULT_TYPE_ENGINE`.
pub const FIFO_FAULT_TYPE_ENGINE: u32 = 1;

/// What this service should do with one fault notice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultRoute {
    /// Xid 13 on a chid and engine that name exactly one program slot.
    /// GSP-RM has already run the channel teardown; quarantine this lane's
    /// channel and its clients only. Other lanes must be allowed to continue.
    Lane(ProgramSlot),
    /// Not attributable to exactly one of our lanes: use the global path.
    Global,
}

/// Route one notice. Only the exact Xid 13 / GR0 shape on one of our program
/// chids is lane-scoped. The TSG scope value is accepted because the observed
/// notice had it: sexgpu-nv allocates one channel per program tree, so a
/// channel's TSG notification can only name this lane's own channel. Every
/// other combination is deliberately fail-closed to [`FaultRoute::Global`].
pub fn route(notice: &FaultNotice) -> FaultRoute {
    match *notice {
        FaultNotice::Recovery { engine, chid, exception, scope, .. }
            if exception == XID_GR_EXCEPTION
                && engine == RM_ENGINE_TYPE_GR0
                && (scope == RC_NOTIFIER_SCOPE_CHANNEL || scope == RC_NOTIFIER_SCOPE_TSG) =>
        {
            match ProgramSlot::from_chid(chid) {
                Some(slot) => FaultRoute::Lane(slot),
                None => FaultRoute::Global,
            }
        }
        _ => FaultRoute::Global,
    }
}

/// Experiment B's retry gate: the notice must route to exactly `lane`, and the
/// v3 call that returned `LOST` must have been a `WaitPoint` (re-issuing a
/// WaitPoint is read-only at the protocol level; re-issuing a Kick would not be).
pub fn lab_retry_eligible(notice: &FaultNotice, lane: ProgramSlot, waitpoint: bool) -> bool {
    waitpoint && route(notice) == FaultRoute::Lane(lane)
}

/// Per-lane quarantine bookkeeping. This is a model of the routing state a
/// production service would hold, not a GPU recovery mechanism.
pub struct LaneQuarantine {
    quarantined: [bool; COUNT as usize],
}

impl LaneQuarantine {
    pub const fn new() -> Self {
        Self { quarantined: [false; COUNT as usize] }
    }

    pub fn is_quarantined(&self, slot: ProgramSlot) -> bool {
        self.quarantined[slot.index() as usize]
    }

    /// Bits of the lanes still allowed to run. Slot 1 is bit 2.
    pub fn live_mask(&self) -> u8 {
        let mut mask = 0u8;
        for index in 0..COUNT {
            if ProgramSlot::new(index).is_some_and(|slot| !self.is_quarantined(slot)) {
                mask |= 1 << index;
            }
        }
        mask
    }

    /// Apply the routing decision. Returns the quarantined slot for a lane
    /// notice, or `None` for the global path (no lane state is changed).
    pub fn note(&mut self, notice: &FaultNotice) -> Option<ProgramSlot> {
        match route(notice) {
            FaultRoute::Lane(slot) => {
                self.quarantined[slot.index() as usize] = true;
                Some(slot)
            }
            FaultRoute::Global => None,
        }
    }

    /// Call only after a verified lane teardown and rebuild: the bitmap alone
    /// is not evidence that the channel, RM tree or VRAM are usable again.
    pub fn clear_after_rebuild(&mut self, slot: ProgramSlot) {
        self.quarantined[slot.index() as usize] = false;
    }
}

/// Pending fault notices owned by their lane instead of one shared first-fault
/// slot. A lane-scoped Xid 13 notice is recorded only in its ProgramSlot's cell;
/// an unknown/global notice is recorded once in `global` and remains visible to
/// every lane. Each cell preserves the first notice for its owner until that
/// owner explicitly consumes it via `take_fault_for_slot`.
///
/// `first_fault()`/`take_first_fault()` retain the historical any-fault API for
/// global health checks. The service hot path must consult the scoped methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultLedger {
    global: Option<FaultNotice>,
    lanes: [Option<FaultNotice>; COUNT as usize],
}

impl FaultLedger {
    pub const fn new() -> Self {
        Self { global: None, lanes: [None; COUNT as usize] }
    }

    /// Record one decoded notice under the original "first fault per episode"
    /// rule, extended only to keep *lane-owned* notices separate.
    ///
    /// A lane notice is accepted while no global notice is pending; that lets
    /// lane 1 and lane 2 both retain their own Xid 13 notice for interleaved
    /// checks. An unattributable/global notice is accepted only when no lane
    /// notice is pending: reset/clear RPCs can poll an additional global event
    /// during an Xid 13 recovery, and the pre-W5 single `first_fault` dropped
    /// that secondary notice. Keeping it in a second cell made the owner's
    /// retry/teardown see a fault after it consumed its lane notice (v594
    /// regression). A global notice that is actually first still blocks all
    /// lanes. The returned route is the classification, not a retention flag.
    pub fn record(&mut self, notice: FaultNotice) -> FaultRoute {
        let route = route(&notice);
        match route {
            FaultRoute::Lane(slot) => {
                let cell = &mut self.lanes[slot.index() as usize];
                if self.global.is_none() && cell.is_none() { *cell = Some(notice); }
            }
            FaultRoute::Global => {
                if self.global.is_none() && !self.lanes.iter().any(Option::is_some) {
                    self.global = Some(notice);
                }
            }
        }
        route
    }

    pub fn has_any(&self) -> bool {
        self.global.is_some() || self.lanes.iter().any(Option::is_some)
    }

    /// True when a global (unattributable) notice is currently pending. Used by
    /// diagnostics to distinguish a secondary event dropped during lane retry.
    pub fn has_global(&self) -> bool { self.global.is_some() }

    /// Compatibility view: any pending notice (global first, then lane order).
    /// This is deliberately NOT the per-lane check used by a lane's wait path.
    pub fn first_fault(&self) -> Option<FaultNotice> {
        self.global.or_else(|| self.lanes.iter().flatten().copied().next())
    }

    /// What one lane may observe: its own notice plus an unrouteable/global one.
    /// Another lane's Xid 13 notice is invisible here and stays owned there.
    pub fn first_fault_for_slot(&self, slot: ProgramSlot) -> Option<FaultNotice> {
        self.global.or(self.lanes[slot.index() as usize])
    }

    /// Consume this lane's notice only. A foreign lane's cell and the global
    /// cell are untouched.
    pub fn take_fault_for_slot(&mut self, slot: ProgramSlot) -> Option<FaultNotice> {
        self.lanes[slot.index() as usize].take()
    }

    pub fn take_first_fault(&mut self) -> Option<FaultNotice> {
        if let Some(notice) = self.global.take() { return Some(notice); }
        for cell in &mut self.lanes {
            if let Some(notice) = cell.take() { return Some(notice); }
        }
        None
    }
}

/// `NV906F_CTRL_CMD_RESET_CHANNEL`'s three NvU32 parameters, little-endian:
/// `engineID`, `subdeviceInstance`, `resetReason` (0 = DEFAULT). The control
/// is sent on the channel object itself (535.113.01 `kernel_channel.c`
/// `kchannelCtrlCmdResetChannel_IMPL`).
pub fn channel_reset_params(engine_id: u32, subdevice_instance: u32, reset_reason: u32) -> [u8; 12] {
    let mut out = [0u8; 12];
    out[0..4].copy_from_slice(&engine_id.to_le_bytes());
    out[4..8].copy_from_slice(&subdevice_instance.to_le_bytes());
    out[8..12].copy_from_slice(&reset_reason.to_le_bytes());
    out
}

/// `NV2080_CTRL_FIFO_CHANNEL_PREEMPTIVE_REMOVAL_PARAMS`: one `NvHandle hChannel`.
pub fn channel_preemptive_removal_params(channel: u32) -> [u8; 4] {
    channel.to_le_bytes()
}

/// `NV2080_CTRL_CMD_FIFO_CLEAR_FAULTED_BIT_PARAMS`: `engineType`, `vChid`,
/// `faultType`.
pub fn clear_faulted_bit_params(engine_type: u32, v_chid: u32, fault_type: u32) -> [u8; 12] {
    let mut out = [0u8; 12];
    out[0..4].copy_from_slice(&engine_type.to_le_bytes());
    out[4..8].copy_from_slice(&v_chid.to_le_bytes());
    out[8..12].copy_from_slice(&fault_type.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact notice text captured on the x17 on 2026-12-20
    /// (`session-20261220-004329.log`, the `--wide-blas --stop-sorthist` run).
    const OBSERVED_XID13: FaultNotice = FaultNotice::Recovery {
        engine: 1,
        chid: 48,
        exception: 13,
        scope: 1,
        partition: 233,
    };

    #[test]
    fn observed_xid13_names_program_slot_1_and_nothing_else() {
        let slot = ProgramSlot::new(1).unwrap();
        assert_eq!(route(&OBSERVED_XID13), FaultRoute::Lane(slot));
        assert_eq!(ProgramSlot::from_chid(48), Some(slot));

        let mut quarantine = LaneQuarantine::new();
        assert_eq!(quarantine.live_mask(), 0xff);
        assert_eq!(quarantine.note(&OBSERVED_XID13), Some(slot));
        assert!(quarantine.is_quarantined(slot));
        assert!(!quarantine.is_quarantined(ProgramSlot::new(0).unwrap()));
        assert_eq!(quarantine.live_mask(), 0xfd);
        // A second copy of the same notice changes nothing and touches no
        // other slot.
        assert_eq!(quarantine.note(&OBSERVED_XID13), Some(slot));
        assert_eq!(quarantine.live_mask(), 0xfd);
    }

    #[test]
    fn xid13_on_chid_56_routes_to_program_slot_2_and_leaves_slot_1_live() {
        let notice = FaultNotice::Recovery {
            engine: 1, chid: 56, exception: 13, scope: 1, partition: 233,
        };
        let slot = ProgramSlot::new(2).unwrap();
        assert_eq!(ProgramSlot::from_chid(56), Some(slot));
        assert_eq!(route(&notice), FaultRoute::Lane(slot));
        let mut quarantine = LaneQuarantine::new();
        assert_eq!(quarantine.note(&notice), Some(slot));
        assert!(quarantine.is_quarantined(slot));
        assert!(!quarantine.is_quarantined(ProgramSlot::new(1).unwrap()));
        assert_eq!(quarantine.live_mask(), 0xfb);
    }

    #[test]
    fn chid_zero_and_off_stride_chids_are_never_rounded_to_a_lane() {
        for chid in [0u32, 39, 41, 47, 49, 97, 104, 0xffff_ffff] {
            let notice = FaultNotice::Recovery {
                engine: 1, chid, exception: 13, scope: 1, partition: 233,
            };
            assert_eq!(route(&notice), FaultRoute::Global, "chid {chid}");
            let mut quarantine = LaneQuarantine::new();
            assert_eq!(quarantine.note(&notice), None, "chid {chid}");
            assert_eq!(quarantine.live_mask(), 0xff, "chid {chid}");
        }
    }

    #[test]
    fn only_the_engine_one_gr_exception_shape_is_lane_scoped() {
        let other_engine = FaultNotice::Recovery {
            engine: 2, chid: 48, exception: 13, scope: 1, partition: 233,
        };
        let other_exception = FaultNotice::Recovery {
            engine: 1, chid: 48, exception: 31, scope: 1, partition: 233,
        };
        let other_scope = FaultNotice::Recovery {
            engine: 1, chid: 48, exception: 13, scope: 2, partition: 233,
        };
        for notice in [other_engine, other_exception, other_scope] {
            assert_eq!(route(&notice), FaultRoute::Global, "{notice:?}");
        }
        assert_eq!(route(&FaultNotice::MmuFaultQueued), FaultRoute::Global);
        assert_eq!(route(&FaultNotice::Malformed { event: 0x1004, bytes: 0, result: 1 }),
                   FaultRoute::Global);
        // The x17 Xid 13 error-log record had chid 0xffffffff (and runlist
        // 0xffff): the error log alone cannot attribute a lane.
        let error_log_only = FaultNotice::Recovery {
            engine: 1, chid: 0xffff_ffff, exception: 13, scope: 1, partition: 233,
        };
        assert_eq!(route(&error_log_only), FaultRoute::Global);
    }

    #[test]
    fn channel_scope_is_accepted_too() {
        let notice = FaultNotice::Recovery {
            engine: 1, chid: 40, exception: 13, scope: 0, partition: 0,
        };
        assert_eq!(route(&notice), FaultRoute::Lane(ProgramSlot::new(0).unwrap()));
    }

    #[test]
    fn lab_retry_gate_is_one_lane_and_waitpoint_only() {
        let slot1 = ProgramSlot::new(1).unwrap();
        assert!(lab_retry_eligible(&OBSERVED_XID13, slot1, true));
        // A WaitPoint that returned LOST without this lane's Xid 13 is not
        // reset-eligible, and a Kick on the right lane is never re-issued.
        assert!(!lab_retry_eligible(&OBSERVED_XID13, ProgramSlot::new(0).unwrap(), true));
        assert!(!lab_retry_eligible(&OBSERVED_XID13, slot1, false));
        let global = FaultNotice::Recovery {
            engine: 1, chid: 48, exception: 31, scope: 1, partition: 233,
        };
        assert!(!lab_retry_eligible(&global, slot1, true));
        assert!(!lab_retry_eligible(&FaultNotice::MmuFaultQueued, slot1, true));
    }

    #[test]
    fn quarantine_only_clears_after_an_explicit_rebuild() {
        let mut quarantine = LaneQuarantine::new();
        let slot = ProgramSlot::new(1).unwrap();
        assert_eq!(quarantine.note(&OBSERVED_XID13), Some(slot));
        quarantine.clear_after_rebuild(slot);
        assert!(!quarantine.is_quarantined(slot));
        assert_eq!(quarantine.live_mask(), 0xff);
    }

    #[test]
    fn control_numbers_and_parameter_wire_order_match_535() {
        assert_eq!(CTRL_CHANNEL_RESET, 0xc36f_0102);
        assert_eq!(CTRL_FIFO_CHANNEL_PREEMPTIVE_REMOVAL, 0x2080_110a);
        assert_eq!(CTRL_FIFO_CLEAR_FAULTED_BIT, 0x2080_1113);
        assert_eq!(FIFO_FAULT_TYPE_ENGINE, 1);

        let reset = channel_reset_params(1, 0, 0);
        assert_eq!(reset, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let removal = channel_preemptive_removal_params(0xf1f0_0030);
        assert_eq!(removal, 0xf1f0_0030u32.to_le_bytes());
        let clear = clear_faulted_bit_params(1, 48, FIFO_FAULT_TYPE_ENGINE);
        assert_eq!(clear[0..4], 1u32.to_le_bytes());
        assert_eq!(clear[4..8], 48u32.to_le_bytes());
        assert_eq!(clear[8..12], 1u32.to_le_bytes());
    }

    #[test]
    fn interleaved_notices_are_owned_and_consumed_per_slot() {
        let slot1 = ProgramSlot::new(1).unwrap();
        let slot2 = ProgramSlot::new(2).unwrap();
        let notice1 = FaultNotice::Recovery {
            engine: 1, chid: 48, exception: 13, scope: 1, partition: 233,
        };
        let notice2 = FaultNotice::Recovery {
            engine: 1, chid: 56, exception: 13, scope: 1, partition: 233,
        };
        let mut ledger = FaultLedger::new();
        assert_eq!(ledger.record(notice2), FaultRoute::Lane(slot2));
        assert_eq!(ledger.record(notice1), FaultRoute::Lane(slot1));
        // A lane checks its own cell only; lane 2's notice must not fail a
        // lane-1 WaitPoint or Kick before lane 2 has consumed it.
        assert_eq!(ledger.first_fault_for_slot(slot1), Some(notice1));
        assert_eq!(ledger.first_fault_for_slot(slot2), Some(notice2));
        assert_eq!(ledger.take_fault_for_slot(slot2), Some(notice2));
        assert_eq!(ledger.first_fault_for_slot(slot2), None);
        assert_eq!(ledger.first_fault_for_slot(slot1), Some(notice1));
        assert_eq!(ledger.take_fault_for_slot(slot1), Some(notice1));
        assert!(!ledger.has_any());
    }

    #[test]
    fn xid13_lab_retry_flow_survives_extra_global_notice_polled_by_reset_clear_rpc() {
        // Mirrors the actual V3 lab sequence: the WaitPoint poll records the
        // lane-2 Xid13 Recovery; the reset_channel / clear_faulted RPCs can
        // observe one more (global/unattributable) event in the same episode.
        // The old single first_fault kept only the first. The ledger must not
        // let a secondary global notice turn the retry (after taking the own
        // lane's notice) into LOST or block teardown.
        let slot2 = ProgramSlot::new(2).unwrap();
        let xid = FaultNotice::Recovery {
            engine: 1, chid: 56, exception: 13, scope: 1, partition: 233,
        };
        assert_eq!(route(&xid), FaultRoute::Lane(slot2));
        assert!(lab_retry_eligible(&xid, slot2, true));
        let mut ledger = FaultLedger::new();
        ledger.record(xid);
        assert_eq!(ledger.first_fault_for_slot(slot2), Some(xid));
        assert_eq!(ledger.first_fault_for_slot(ProgramSlot::new(1).unwrap()), None);

        // Secondary event observed while reset/clear are in flight.
        ledger.record(FaultNotice::MmuFaultQueued);
        assert!(!ledger.has_global());

        // After clear the handler takes only its lane notice.
        assert_eq!(ledger.take_fault_for_slot(slot2), Some(xid));
        // check_events_for_lane(slot2) on the retried WaitPoint sees nothing,
        // so it reaches WAIT_AGAIN instead of returning LOST.
        assert_eq!(ledger.first_fault_for_slot(slot2), None);
        assert_eq!(ledger.first_fault(), None);
        assert!(!ledger.has_any());

        // A global fault that really is first still blocks both lanes.
        let mut fresh = FaultLedger::new();
        fresh.record(FaultNotice::MmuFaultQueued);
        assert!(fresh.has_global());
        assert_eq!(fresh.first_fault_for_slot(slot2), Some(FaultNotice::MmuFaultQueued));
        assert_eq!(fresh.first_fault_for_slot(ProgramSlot::new(1).unwrap()), Some(FaultNotice::MmuFaultQueued));
    }

    #[test]
    fn foreign_lane_notice_does_not_turn_other_lanes_wait_or_kick_into_lost() {
        let slot1 = ProgramSlot::new(1).unwrap();
        let slot2 = ProgramSlot::new(2).unwrap();
        let n2 = FaultNotice::Recovery {
            engine: 1, chid: 56, exception: 13, scope: 1, partition: 233,
        };
        let mut ledger = FaultLedger::new();
        ledger.record(n2);
        // check_events_for_lane(slot1) tests exactly this view. It must stay
        // empty, so lane 1's sealed/queue wait and kick path continue normally.
        assert_eq!(ledger.first_fault_for_slot(slot1), None);
        assert_eq!(ledger.take_fault_for_slot(slot1), None);
        // Repeating the foreign view never consumes the owner's notice.
        assert_eq!(ledger.first_fault_for_slot(slot1), None);
        assert_eq!(ledger.first_fault_for_slot(slot2), Some(n2));
        assert_eq!(ledger.take_fault_for_slot(slot2), Some(n2));
        assert_eq!(ledger.first_fault_for_slot(slot1), None);
        assert!(!ledger.has_any());
    }

    #[test]
    fn taking_one_lane_never_consumes_or_clears_the_other_lane() {
        let slot1 = ProgramSlot::new(1).unwrap();
        let slot2 = ProgramSlot::new(2).unwrap();
        let o1 = FaultNotice::Recovery { engine: 1, chid: 48, exception: 13, scope: 1, partition: 1 };
        let o2 = FaultNotice::Recovery { engine: 1, chid: 56, exception: 13, scope: 0, partition: 2 };
        let mut ledger = FaultLedger::new();
        ledger.record(o1);
        ledger.record(o2);
        assert_eq!(ledger.take_fault_for_slot(slot2), Some(o2));
        assert_eq!(ledger.take_first_fault(), Some(o1)); // never treats o2 as o1
        assert_eq!(ledger.take_fault_for_slot(slot1), None);
        // MmuFaultQueued is global: it blocks both lane views, not one lane.
        let global = FaultNotice::MmuFaultQueued;
        assert_eq!(ledger.record(global), FaultRoute::Global);
        assert_eq!(ledger.first_fault_for_slot(slot1), Some(global));
        assert_eq!(ledger.first_fault_for_slot(slot2), Some(global));
        ledger.take_fault_for_slot(slot1);
        assert_eq!(ledger.first_fault_for_slot(slot2), Some(global));
        assert_eq!(ledger.take_fault_for_slot(slot2), None);
        assert_eq!(ledger.take_first_fault(), Some(global));
        assert!(!ledger.has_any());
    }

    #[test]
    fn duplicate_lane_notices_do_not_overwrite_first_or_leak_across_slots() {
        let slot1 = ProgramSlot::new(1).unwrap();
        let slot2 = ProgramSlot::new(2).unwrap();
        let first = FaultNotice::Recovery { engine: 1, chid: 48, exception: 13, scope: 1, partition: 1 };
        let second = FaultNotice::Recovery { engine: 1, chid: 48, exception: 13, scope: 1, partition: 2 };
        let mut ledger = FaultLedger::new();
        ledger.record(first);
        ledger.record(second);
        assert_eq!(ledger.first_fault_for_slot(slot1), Some(first));
        assert_eq!(ledger.first_fault_for_slot(slot2), None);
        assert_eq!(ledger.take_fault_for_slot(slot2), None);
        assert_eq!(ledger.take_fault_for_slot(slot1), Some(first));
        assert!(!ledger.has_any());
    }

}
