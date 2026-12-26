// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Multi-monitor layout query and arrangement PDX protocol (`SexDisplay` <-> `Settings`/`Spindle`/`Shell`).
//!
//! Uses collision-free opcodes `0x350..=0x352` (moved off `0x307` which collided with
//! `app_permissions::OP` and `ruffle::OP_RUFFLE_EVENT`).

/// BOOT PD IDs authorized for display topology / lid control.
pub const SHELL_PD: u32 = 3;
pub const ACPI_SERVICE_PD: u32 = 50;

/// Client -> `SLOT_DISPLAY`: arrange or scale a monitor.
/// - `arg0`: `monitor_id` (`0` = primary panel, `0x100+port` = Intel secondary, `0x200+idx` = AMD secondary)
/// - `arg1`: `kind | (anchor << 8) | (scale_pct << 40)`
/// - `arg2`: `align_offset as i32 as u64`
pub const OP_MONITOR_ARRANGE: u64 = 0x350;

/// Client -> `SLOT_DISPLAY`: query monitor topology summary.
/// Reply word: `(count << 48) | ((virtual_w & 0xffff) << 16) | (virtual_h & 0xffff)`.
pub const OP_MONITOR_QUERY: u64 = 0x351;

/// `Shell` -> `SLOT_DISPLAY`: notify display server of internal laptop lid open/closed state.
/// - `arg0`: `1` = lid open, `0` = lid closed
/// - Reply word: `1` if lid-closed docked mode is active (external display active, eDP parked,
///   system must NOT sleep); `0` otherwise.
pub const OP_LID_STATE: u64 = 0x352;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arrangement {
    LeftOf = 0,
    RightOf = 1,
    Above = 2,
    Below = 3,
    Mirror = 4,
    SetPrimary = 5,
    SetScale = 6,
}

impl Arrangement {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::LeftOf),
            1 => Some(Self::RightOf),
            2 => Some(Self::Above),
            3 => Some(Self::Below),
            4 => Some(Self::Mirror),
            5 => Some(Self::SetPrimary),
            6 => Some(Self::SetScale),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MonitorSummary {
    pub count: u16,
    pub virtual_w: u16,
    pub virtual_h: u16,
}

impl MonitorSummary {
    pub const fn pack(self) -> u64 {
        ((self.count as u64) << 48)
            | (((self.virtual_w as u64) & 0xFFFF) << 16)
            | ((self.virtual_h as u64) & 0xFFFF)
    }

    pub const fn unpack(word: u64) -> Self {
        Self {
            count: ((word >> 48) & 0xFFFF) as u16,
            virtual_w: ((word >> 16) & 0xFFFF) as u16,
            virtual_h: (word & 0xFFFF) as u16,
        }
    }
}

pub const fn encode_arrange_arg1(kind: Arrangement, anchor: u32, scale_pct: u16) -> u64 {
    (kind as u64) | ((anchor as u64) << 8) | ((scale_pct as u64) << 40)
}

/// Pure caller authorization for `OP_LID_STATE` (`0x352`): ONLY `Shell` (`SHELL_PD = 3`)
/// or `sexacpi` (`ACPI_SERVICE_PD = 50`) may park/unpark the internal panel. Arbitrary
/// user apps and unprivileged services are strictly denied.
#[inline]
pub const fn lid_state_caller_allowed(caller_pd: u32) -> bool {
    caller_pd == SHELL_PD || caller_pd == ACPI_SERVICE_PD
}

/// Pure caller authorization for `OP_MONITOR_ARRANGE` (`0x350`): `Shell`, `Spindle`,
/// or `Settings` (`App::Program`) are permitted; arbitrary domains are denied.
#[inline]
pub const fn monitor_arrange_caller_allowed(
    caller_pd: u32,
    is_spindle: bool,
    is_program_app: bool,
) -> bool {
    caller_pd == SHELL_PD || is_spindle || is_program_app
}

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
fn display_call_sync(opcode: u64, arg0: u64, arg1: u64, arg2: u64) -> Option<u64> {
    let deadline = crate::get_ticks().saturating_add(300);
    let mut cur = crate::ipc_recv::pdx_call_recv(crate::SLOT_DISPLAY, opcode, arg0, arg1, arg2).ok()?;
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == crate::display_ready::DISPLAY_PD_ID {
                if crate::ipc_recv::is_peer_restarted(&m, crate::display_ready::DISPLAY_PD_ID) {
                    return None;
                }
                return Some(m.arg0);
            }
        }
        if crate::get_ticks() > deadline {
            return None;
        }
        cur = crate::pdx_try_listen_raw(0);
        if cur.is_none() {
            crate::sys_yield();
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
fn display_call_sync(_opcode: u64, _arg0: u64, _arg1: u64, _arg2: u64) -> Option<u64> {
    None
}

pub fn query_monitors() -> Option<MonitorSummary> {
    display_call_sync(OP_MONITOR_QUERY, 0, 0, 0).map(MonitorSummary::unpack)
}

pub fn arrange_monitor(
    monitor_id: u32,
    kind: Arrangement,
    anchor: u32,
    scale_pct: u16,
    align_offset: i32,
) -> bool {
    let arg1 = encode_arrange_arg1(kind, anchor, scale_pct);
    display_call_sync(OP_MONITOR_ARRANGE, monitor_id as u64, arg1, align_offset as i64 as u64) == Some(0)
}

/// Notify `SexDisplay` of internal lid state (`true` = open, `false` = closed).
/// Returns `Some(true)` when lid-closed docked mode is active (external active, eDP parked).
pub fn notify_lid_state(lid_open: bool) -> Option<bool> {
    display_call_sync(OP_LID_STATE, lid_open as u64, 0, 0).map(|v| v != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monitor_summary_and_arrange_pack_roundtrip() {
        let s = MonitorSummary { count: 2, virtual_w: 3840, virtual_h: 1080 };
        assert_eq!(MonitorSummary::unpack(s.pack()), s);
        let arg1 = encode_arrange_arg1(Arrangement::RightOf, 0, 125);
        assert_eq!((arg1 & 0xFF) as u8, Arrangement::RightOf as u8);
        assert_eq!(((arg1 >> 8) & 0xFFFF_FFFF) as u32, 0);
        assert_eq!(((arg1 >> 40) & 0xFFFF) as u16, 125);
        assert_eq!(Arrangement::from_u8(6), Some(Arrangement::SetScale));
    }

    #[test]
    fn lid_state_and_monitor_arrange_caller_checks() {
        // OP_LID_STATE: only SHELL_PD (3) and ACPI_SERVICE_PD (50) allowed.
        assert!(lid_state_caller_allowed(SHELL_PD));
        assert!(lid_state_caller_allowed(ACPI_SERVICE_PD));
        assert!(!lid_state_caller_allowed(0));
        assert!(!lid_state_caller_allowed(12)); // Spindle
        assert!(!lid_state_caller_allowed(41)); // App::Program
        assert!(!lid_state_caller_allowed(999));

        // OP_MONITOR_ARRANGE: Shell, Spindle, or Settings (App::Program).
        assert!(monitor_arrange_caller_allowed(SHELL_PD, false, false));
        assert!(monitor_arrange_caller_allowed(12, true, false));
        assert!(monitor_arrange_caller_allowed(41, false, true));
        assert!(!monitor_arrange_caller_allowed(15, false, false));
        assert!(!monitor_arrange_caller_allowed(0, false, false));
    }
}
