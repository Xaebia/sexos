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
//!   never run on its channel again before a verified teardown/rebuild. The
//!   exception number does not matter: Nouveau's `r535_gsp_msg_rc_triggered`
//!   (Linux 6.13, `nvkm/subdev/gsp/r535.c`) also looks up the channel by chid
//!   alone and marks only that channel dead, for every exception type;
//! * a queued MMU notice names nobody. Nouveau ignores it (`r535_gsp_msg_mmu_fault_queued`);
//!   the robust-channel notice with the chid follows -> wait for that one;
//! * anything else (a chid that is not ours, a malformed notice) -> the global
//!   path, because nothing here may pretend that it can attribute the fault.
//!
//! These tests prove routing arithmetic and state bookkeeping only. Whether
//! the other lanes really keep completing, and whether a quarantined lane can
//! be freed and rebuilt, is an x17 hardware experiment, not a unit test.

use crate::program_slot::ProgramSlot;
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
    /// A robust-channel notice whose chid names exactly one program slot.
    /// GSP-RM has already run the channel teardown; quarantine this lane's
    /// channel and its clients only. Other lanes must be allowed to continue.
    Lane(ProgramSlot),
    /// A page fault was queued; the notice naming its channel follows.
    Pending,
    /// Not attributable to exactly one of our lanes: use the global path.
    Global,
}

/// Route one notice by its chid. The scope value (channel or TSG) does not
/// matter: sexgpu-nv allocates one channel per program tree, so a TSG
/// notification can only name this lane's own channel.
pub fn route(notice: &FaultNotice) -> FaultRoute {
    match *notice {
        FaultNotice::Recovery { chid, scope, .. }
            if scope == RC_NOTIFIER_SCOPE_CHANNEL || scope == RC_NOTIFIER_SCOPE_TSG =>
        {
            match ProgramSlot::from_chid(chid) {
                Some(slot) => FaultRoute::Lane(slot),
                None => FaultRoute::Global,
            }
        }
        FaultNotice::MmuFaultQueued => FaultRoute::Pending,
        _ => FaultRoute::Global,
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

/// The GPU address in GSP-RM's text for an MMU fault, such as `faulted @ 0x3f_fffd6000.`
/// (x17 v648).
pub fn address(text: &str) -> Option<u64> {
    let digits = text.split_once("faulted @ 0x")?.1;
    let mut found = None;
    for c in digits.chars().filter(|&c| c != '_') {
        let Some(digit) = c.to_digit(16) else { break };
        found = Some((found.unwrap_or(0u64) << 4) | u64::from(digit));
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_address_is_read_from_the_fault_text() {
        let text = "MMU Fault: ENGINE GRAPHICS HUBCLIENT_SCC faulted @ 0x3f_fffd6000. Fault is of type FAULT_PTE";
        assert_eq!(address(text), Some(0x3f_fffd_6000));
        assert_eq!(address("Graphics Exception: ESR 0x404600"), None);
        assert_eq!(address("faulted @ 0x"), None);
    }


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
    fn the_chid_alone_names_the_lane() {
        let slot = ProgramSlot::new(1).unwrap();
        // 31 = page fault, 32 = bad push buffer, 109 = context switch timeout.
        for (engine, exception) in [(1, 13), (1, 31), (1, 32), (2, 31), (1, 109)] {
            let notice = FaultNotice::Recovery { engine, chid: 48, exception, scope: 1, partition: 233 };
            assert_eq!(route(&notice), FaultRoute::Lane(slot), "{notice:?}");
        }
        let other_scope = FaultNotice::Recovery {
            engine: 1, chid: 48, exception: 13, scope: 2, partition: 233,
        };
        assert_eq!(route(&other_scope), FaultRoute::Global);
        assert_eq!(route(&FaultNotice::MmuFaultQueued), FaultRoute::Pending);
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
