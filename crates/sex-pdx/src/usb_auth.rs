// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! USB authentication & Thunderbolt security PDX protocol (`SexUSB` <-> `Shell` <-> clients).
//!
//! All calls use collision-free opcodes `0x348..=0x34B`:
//! - `OP_USB_FIDO` (`0x348`): FIDO2 CTAP2 security key status / Wink / MakeCredential / GetAssertion / ClientPin
//! - `OP_USB_FINGERPRINT` (`0x349`): USB biometric fingerprint sensor status / enroll
//! - `OP_TBT_PROMPT` (`0x34A`): SexUSB -> Shell prompt for pending Thunderbolt PCIe device
//! - `OP_TBT_APPROVAL` (`0x34B`): Shell -> SexUSB approval decision
//!
//! Authority: only `Shell` (`SHELL_PD = 3`) holds [`crate::boot_routes::SLOT_SHELL_USB`] to `SexUSB`.
//! Clients (`Settings`, `Spindle`, `Web`/`Browser`) call `SLOT_SHELL`; `Shell` enforces per-op
//! caller policy before forwarding to `SexUSB`, and `SexUSB` rejects any caller other than `SHELL_PD`.

/// FIDO2 CTAP2 request opcode (client -> `SLOT_SHELL` -> `SLOT_SHELL_USB` -> `SexUSB`).
pub const OP_USB_FIDO: u64 = 0x348;
/// USB fingerprint sensor request opcode (client -> `SLOT_SHELL` -> `SLOT_SHELL_USB` -> `SexUSB`).
pub const OP_USB_FINGERPRINT: u64 = 0x349;
/// SexUSB -> `SLOT_SHELL`: Thunderbolt PCIe device approval prompt (`arg0 = route`).
pub const OP_TBT_PROMPT: u64 = 0x34A;
/// Shell -> `SLOT_SHELL_USB`: Thunderbolt PCIe device approval decision (`arg0 = route`, `arg1 = approve`).
pub const OP_TBT_APPROVAL: u64 = 0x34B;

/// `OP_USB_FIDO` sub-operations (`arg0`).
pub const FIDO_STATUS: u64 = 0;
pub const FIDO_WINK: u64 = 1;
pub const FIDO_MAKE_CREDENTIAL: u64 = 2;
pub const FIDO_GET_ASSERTION: u64 = 3;
pub const FIDO_CLIENT_PIN_RETRIES: u64 = 4;

/// `OP_USB_FINGERPRINT` sub-operations (`arg0`).
pub const FP_STATUS: u64 = 0;
pub const FP_ENROLL: u64 = 1;

/// `SexUSB` domain ID (`Usb = 5`).
pub const USB_PD: u32 = 5;

/// Decoded FIDO2 CTAP2 status word returned by `OP_USB_FIDO(FIDO_STATUS)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FidoStatus {
    pub present: bool,
    pub ready: bool,
    pub waiting_up: bool,
    pub supports_cbor: bool,
    pub supports_wink: bool,
    pub keepalive_code: u8,
}

impl FidoStatus {
    pub const ABSENT: Self = Self {
        present: false,
        ready: false,
        waiting_up: false,
        supports_cbor: false,
        supports_wink: false,
        keepalive_code: 0,
    };

    pub const fn decode(raw: u64) -> Option<Self> {
        if raw == u64::MAX {
            return None;
        }
        Some(Self {
            present: (raw & 1) != 0,
            ready: (raw & (1 << 1)) != 0,
            waiting_up: (raw & (1 << 2)) != 0,
            supports_cbor: (raw & (1 << 3)) != 0,
            supports_wink: (raw & (1 << 4)) != 0,
            keepalive_code: ((raw >> 8) & 0xFF) as u8,
        })
    }
}

/// Decoded fingerprint sensor status word returned by `OP_USB_FINGERPRINT(FP_STATUS)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FingerprintStatus {
    pub ready: bool,
    pub enrolled_count: u8,
    pub last_matched_id: u32,
}

impl FingerprintStatus {
    pub const ABSENT: Self = Self {
        ready: false,
        enrolled_count: 0,
        last_matched_id: 0,
    };

    pub const fn decode(raw: u64) -> Option<Self> {
        if raw == u64::MAX {
            return None;
        }
        Some(Self {
            ready: (raw & 1) != 0,
            enrolled_count: ((raw >> 8) & 0xFF) as u8,
            last_matched_id: ((raw >> 16) & 0xFFFF_FFFF) as u32,
        })
    }
}

/// Synchronous bounded-wait call to `Shell` (`SLOT_SHELL`) for FIDO2 or Fingerprint requests.
/// Returns `None` on transport refusal, timeout, or peer restart.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn shell_auth_call(opcode: u64, sub_op: u64, arg1: u64, arg2: u64) -> Option<u64> {
    let deadline = crate::get_ticks().saturating_add(300);
    let mut cur = crate::ipc_recv::pdx_call_recv(crate::SLOT_SHELL, opcode, sub_op, arg1, arg2).ok()?;
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == crate::shell_ready::SHELL_PD_ID {
                if crate::ipc_recv::is_peer_restarted(&m, crate::shell_ready::SHELL_PD_ID) {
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

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn query_fido() -> Option<FidoStatus> {
    shell_auth_call(OP_USB_FIDO, FIDO_STATUS, 0, 0).and_then(FidoStatus::decode)
}

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn fido_request(sub_op: u64, arg1: u64, arg2: u64) -> Option<u64> {
    shell_auth_call(OP_USB_FIDO, sub_op, arg1, arg2).filter(|&v| v != u64::MAX)
}

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn query_fingerprint() -> Option<FingerprintStatus> {
    shell_auth_call(OP_USB_FINGERPRINT, FP_STATUS, 0, 0).and_then(FingerprintStatus::decode)
}

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn enroll_fingerprint(finger_id: u32) -> bool {
    shell_auth_call(OP_USB_FINGERPRINT, FP_ENROLL, finger_id.max(1) as u64, 0) == Some(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fido_and_fingerprint_status_decode_roundtrip() {
        assert_eq!(FidoStatus::decode(u64::MAX), None);
        let f = FidoStatus::decode(0b11011 | (2u64 << 8)).unwrap();
        assert!(f.present && f.ready && !f.waiting_up && f.supports_cbor && f.supports_wink);
        assert_eq!(f.keepalive_code, 2);

        assert_eq!(FingerprintStatus::decode(u64::MAX), None);
        let fp = FingerprintStatus::decode(1 | (3 << 8) | (7 << 16)).unwrap();
        assert!(fp.ready);
        assert_eq!(fp.enrolled_count, 3);
        assert_eq!(fp.last_matched_id, 7);
    }
}
