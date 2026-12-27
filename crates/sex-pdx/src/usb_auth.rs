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
/// Stage bytes `0..16` of the 32-byte SHA-256 `clientDataHash` (`arg1 = [0..8]`, `arg2 = [8..16]`).
pub const FIDO_HASH_LO: u64 = 5;
/// Stage bytes `16..32` of the 32-byte SHA-256 `clientDataHash` (`arg1 = [16..24]`, `arg2 = [24..32]`).
pub const FIDO_HASH_HI: u64 = 6;

/// Leeloo keychain prefix/kind for sealed biometric fingerprint templates (never plaintext on disk).
pub const BIOMETRIC_KEYCHAIN_PREFIX: &str = "biometric.fp.";
pub const BIOMETRIC_KEYCHAIN_KIND: &str = "biometric";

/// Pure caller authorization helper enforced at `SexUSB` (`OP_USB_FIDO`, `OP_USB_FINGERPRINT`, `OP_TBT_APPROVAL`).
#[inline]
pub const fn fido_caller_allowed(caller_pd: u32) -> bool {
    caller_pd == crate::shell_ready::SHELL_PD_ID
}

#[inline]
pub fn pack_hash_lo(hash: &[u8; 32]) -> (u64, u64) {
    (
        u64::from_le_bytes([hash[0], hash[1], hash[2], hash[3], hash[4], hash[5], hash[6], hash[7]]),
        u64::from_le_bytes([hash[8], hash[9], hash[10], hash[11], hash[12], hash[13], hash[14], hash[15]]),
    )
}

#[inline]
pub fn pack_hash_hi(hash: &[u8; 32]) -> (u64, u64) {
    (
        u64::from_le_bytes([hash[16], hash[17], hash[18], hash[19], hash[20], hash[21], hash[22], hash[23]]),
        u64::from_le_bytes([hash[24], hash[25], hash[26], hash[27], hash[28], hash[29], hash[30], hash[31]]),
    )
}

#[inline]
pub fn unpack_hash_half(dst: &mut [u8; 32], hi: bool, a: u64, b: u64) {
    let off = if hi { 16 } else { 0 };
    dst[off..off + 8].copy_from_slice(&a.to_le_bytes());
    dst[off + 8..off + 16].copy_from_slice(&b.to_le_bytes());
}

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
    pub moc: bool,
    pub enrolled_count: u8,
    pub last_matched_id: u32,
}

impl FingerprintStatus {
    pub const ABSENT: Self = Self {
        ready: false,
        moc: false,
        enrolled_count: 0,
        last_matched_id: 0,
    };

    pub const fn decode(raw: u64) -> Option<Self> {
        if raw == u64::MAX {
            return None;
        }
        Some(Self {
            ready: (raw & 1) != 0,
            moc: (raw & (1 << 1)) != 0,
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

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
pub fn shell_auth_call(_opcode: u64, _sub_op: u64, _arg1: u64, _arg2: u64) -> Option<u64> {
    None
}

pub fn query_fido() -> Option<FidoStatus> {
    shell_auth_call(OP_USB_FIDO, FIDO_STATUS, 0, 0).and_then(FidoStatus::decode)
}

pub fn fido_request(sub_op: u64, arg1: u64, arg2: u64) -> Option<u64> {
    shell_auth_call(OP_USB_FIDO, sub_op, arg1, arg2).filter(|&v| v != u64::MAX)
}

pub fn fido_make_credential(client_data_hash: &[u8; 32], user_id: u64) -> Option<u64> {
    let (lo0, lo1) = pack_hash_lo(client_data_hash);
    let (hi0, hi1) = pack_hash_hi(client_data_hash);
    if fido_request(FIDO_HASH_LO, lo0, lo1) != Some(0) { return None; }
    if fido_request(FIDO_HASH_HI, hi0, hi1) != Some(0) { return None; }
    fido_request(FIDO_MAKE_CREDENTIAL, user_id, 0)
}

pub fn fido_get_assertion(client_data_hash: &[u8; 32]) -> Option<u64> {
    let (lo0, lo1) = pack_hash_lo(client_data_hash);
    let (hi0, hi1) = pack_hash_hi(client_data_hash);
    if fido_request(FIDO_HASH_LO, lo0, lo1) != Some(0) { return None; }
    if fido_request(FIDO_HASH_HI, hi0, hi1) != Some(0) { return None; }
    fido_request(FIDO_GET_ASSERTION, 0, 0)
}

pub fn query_fingerprint() -> Option<FingerprintStatus> {
    shell_auth_call(OP_USB_FINGERPRINT, FP_STATUS, 0, 0).and_then(FingerprintStatus::decode)
}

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
        let fp = FingerprintStatus::decode(0b11 | (3 << 8) | (7 << 16)).unwrap();
        assert!(fp.ready && fp.moc);
        assert_eq!(fp.enrolled_count, 3);
        assert_eq!(fp.last_matched_id, 7);
    }

    #[test]
    fn client_data_hash_stages_all_32_distinct_bytes_and_caller_gate() {
        let mut expected = [0u8; 32];
        for (idx, b) in expected.iter_mut().enumerate() {
            *b = (idx as u8).wrapping_mul(19).wrapping_add(5);
        }
        let (lo0, lo1) = pack_hash_lo(&expected);
        let (hi0, hi1) = pack_hash_hi(&expected);
        let mut reconstructed = [0u8; 32];
        unpack_hash_half(&mut reconstructed, false, lo0, lo1);
        unpack_hash_half(&mut reconstructed, true, hi0, hi1);
        assert_eq!(reconstructed, expected);
        assert!(fido_caller_allowed(crate::shell_ready::SHELL_PD_ID));
        assert!(!fido_caller_allowed(0));
        assert!(!fido_caller_allowed(15));
    }
}
