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
//! * the notice names exactly one of our chids -> that lane is torn down and
//!   rebuilt; the other lanes never see the notice;
//! * anything else (another chid, another engine or exception, a queued MMU
//!   notice, a malformed notice) -> the global path in `servers/sexgpu-nv`
//!   (`reset.rs`: FLR + fresh epoch, or D3cold), because nothing here may
//!   pretend that it can attribute the fault to one lane.
//!
//! These tests prove routing and bookkeeping only. On the x17 (2026-12-21) reset
//! and clear alone never made the channel usable again; teardown and rebuild did.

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
/// `NV2080_CTRL_CMD_FIFO_CLEAR_FAULTED_BIT` (535.113.01 `ctrl2080fifo.h`):
/// clear ENGINE/PBDMA FAULTED and reschedule the faulted channel.
pub const CTRL_FIFO_CLEAR_FAULTED_BIT: u32 = 0x2080_1113;
/// `NV2080_CTRL_FIFO_CLEAR_FAULTED_BIT_FAULT_TYPE_ENGINE`.
pub const FIFO_FAULT_TYPE_ENGINE: u32 = 1;

/// What this service should do with one fault notice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultRoute {
    /// Xid 13 on a chid and engine that name exactly one program slot.
    /// GSP-RM has already run the channel teardown; only this lane's channel
    /// and clients are lost.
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

/// Fault notices waiting for their owner: one cell per program lane and one for
/// everything that names no lane. The first notice of an episode wins, as with
/// the single cell this replaces: while a lane's notice waits, a later global one
/// is dropped (reset and clear RPCs poll such echoes), and a global notice that
/// came first blocks every lane.
#[derive(Default)]
pub struct FaultLedger {
    global: Option<FaultNotice>,
    lanes: [Option<FaultNotice>; COUNT as usize],
}

impl FaultLedger {
    pub fn record(&mut self, notice: FaultNotice) {
        if self.global.is_some() {
            return;
        }
        match route(&notice) {
            FaultRoute::Lane(slot) => {
                self.lanes[slot.index() as usize].get_or_insert(notice);
            }
            FaultRoute::Global if self.first(None).is_none() => self.global = Some(notice),
            FaultRoute::Global => {}
        }
    }

    /// What `lane` must react to: its own notice or a global one. Without a
    /// lane, any notice.
    pub fn first(&self, lane: Option<ProgramSlot>) -> Option<FaultNotice> {
        self.global.or_else(|| match lane {
            Some(slot) => self.lanes[slot.index() as usize],
            None => self.lanes.iter().flatten().next().copied(),
        })
    }

    /// Consume `lane`'s own notice; no other cell changes.
    pub fn take(&mut self, lane: ProgramSlot) -> Option<FaultNotice> {
        self.lanes[lane.index() as usize].take()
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
    }

    #[test]
    fn chid_zero_and_off_stride_chids_are_never_rounded_to_a_lane() {
        for chid in [0u32, 39, 41, 47, 49, 97, 104, 0xffff_ffff] {
            let notice = FaultNotice::Recovery {
                engine: 1, chid, exception: 13, scope: 1, partition: 233,
            };
            assert_eq!(route(&notice), FaultRoute::Global, "chid {chid}");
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

    fn xid13(chid: u32) -> FaultNotice {
        FaultNotice::Recovery { engine: 1, chid, exception: 13, scope: 1, partition: 233 }
    }

    #[test]
    fn each_lane_sees_and_takes_only_its_own_notice() {
        let (one, two) = (ProgramSlot::new(1).unwrap(), ProgramSlot::new(2).unwrap());
        let mut ledger = FaultLedger::default();
        ledger.record(xid13(56));
        assert_eq!(ledger.first(Some(one)), None);
        assert_eq!(ledger.take(one), None);
        ledger.record(xid13(48));
        assert_eq!(ledger.first(Some(one)), Some(xid13(48)));
        assert_eq!(ledger.first(None), Some(xid13(48)));
        assert_eq!(ledger.take(two), Some(xid13(56)));
        assert_eq!(ledger.first(Some(two)), None);
        assert_eq!(ledger.take(one), Some(xid13(48)));
        assert_eq!(ledger.first(None), None);
    }

    #[test]
    fn first_notice_of_an_episode_wins() {
        let (one, two) = (ProgramSlot::new(1).unwrap(), ProgramSlot::new(2).unwrap());
        let mut ledger = FaultLedger::default();
        ledger.record(OBSERVED_XID13);
        ledger.record(FaultNotice::Recovery {
            engine: 1, chid: 48, exception: 13, scope: 1, partition: 9,
        });
        // The echo polled by the reset and clear RPCs (x17 v594) must not
        // outlive the lane's own notice.
        ledger.record(FaultNotice::MmuFaultQueued);
        assert_eq!(ledger.take(one), Some(OBSERVED_XID13));
        assert_eq!(ledger.first(None), None);

        // A global notice that came first blocks every lane and stays.
        ledger.record(FaultNotice::MmuFaultQueued);
        ledger.record(OBSERVED_XID13);
        assert_eq!(ledger.take(one), None);
        for lane in [None, Some(one), Some(two)] {
            assert_eq!(ledger.first(lane), Some(FaultNotice::MmuFaultQueued));
        }
    }

    #[test]
    fn control_numbers_and_parameter_wire_order_match_535() {
        assert_eq!(CTRL_CHANNEL_RESET, 0xc36f_0102);
        assert_eq!(CTRL_FIFO_CLEAR_FAULTED_BIT, 0x2080_1113);
        assert_eq!(FIFO_FAULT_TYPE_ENGINE, 1);

        let reset = channel_reset_params(1, 0, 0);
        assert_eq!(reset, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let clear = clear_faulted_bit_params(1, 48, FIFO_FAULT_TYPE_ENGINE);
        assert_eq!(clear[0..4], 1u32.to_le_bytes());
        assert_eq!(clear[4..8], 48u32.to_le_bytes());
        assert_eq!(clear[8..12], 1u32.to_le_bytes());
    }
}
