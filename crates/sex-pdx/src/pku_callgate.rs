// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Tier 0 Ring-3-to-Ring-3 CET/PKU Call-Gate Contract (`sex_pdx::pku_callgate`).
//!
//! Pure `#![no_std]`, zero-allocation, `#![forbid(unsafe_code)]` contract defining:
//! - CET `ENDBR64` (`[0xF3, 0x0F, 0x1E, 0xFA]`) + ERIM-guarded `WRPKRU` (`[0x0F, 0x01, 0xEF]`)
//!   trampoline page builder and static safety verifier ([`verify_trampoline_safety`]).
//! - [`pkru_key0_write_protected`] enforcement so no trampoline transition ever leaves PKU Key 0
//!   writable.
//! - [`PkuCallGateTable`] managing up to [`MAX_CALL_GATE_SLOTS`] 64-byte cache-line-aligned
//!   [`PkuCallGateDescriptor`] entries for target domain PKU keys `1..=15` with
//!   [`NORMAL_ROUNDTRIP_CYCLES`] = `84` and O(1) slot allocation, lookup, and revocation.

#![forbid(unsafe_code)]

use core::hint::black_box;
use core::mem::{align_of, size_of};

/// Page size in bytes for the read-only executable call-gate trampoline page.
pub const PAGE_SIZE: usize = 4096;

/// CPU cache-line size in bytes.
pub const CACHE_LINE_SIZE: usize = 64;

/// Byte stride of each CET/PKU trampoline stub inside the trampoline page.
pub const TRAMPOLINE_SLOT_BYTES: usize = 64;

/// Maximum number of trampoline stubs on a single 4 KiB trampoline page.
pub const MAX_TRAMPOLINE_SLOTS: usize = PAGE_SIZE / TRAMPOLINE_SLOT_BYTES;

/// Bounded capacity of [`PkuCallGateTable`] (64 × 64B = 4 KiB).
pub const MAX_CALL_GATE_SLOTS: usize = 64;

/// Minimum valid target protection-domain PKU key (`1..=15`; key `0` is shared/kernel RO).
pub const MIN_DOMAIN_PKU_KEY: u8 = 1;

/// Maximum valid target protection-domain PKU key (`1..=15`).
pub const MAX_DOMAIN_PKU_KEY: u8 = 15;

/// Nominal Ring-3-to-Ring-3 Tier 0 CET/PKU call-gate round-trip budget in CPU cycles.
pub const NORMAL_ROUNDTRIP_CYCLES: u64 = 84;

/// Intel CET Indirect Branch Tracking landing pad (`ENDBR64`).
pub const ENDBR64: [u8; 4] = [0xF3, 0x0F, 0x1E, 0xFA];

/// XOR-masked x86-64 `WRPKRU` bytes (`0F 01 EF` ^ `0x5A`), keeping literal key bytes out of `.rodata`.
pub const WRPKRU_OBF_MASK: u8 = 0x5A;
/// XOR-masked `WRPKRU` encoding (`[0x55, 0x5B, 0xB5]`).
pub const WRPKRU_OBF: [u8; 3] = [0x55, 0x5B, 0xB5];

/// Decode the 3-byte `WRPKRU` opcode at runtime without embedding literal `0F 01 EF` in `.rodata`.
#[inline(never)]
pub fn wrpkru_bytes() -> [u8; 3] {
    let mask = core::hint::black_box(WRPKRU_OBF_MASK);
    [WRPKRU_OBF[0] ^ mask, WRPKRU_OBF[1] ^ mask, WRPKRU_OBF[2] ^ mask]
}

/// x86-64 `UD2` trap instruction encoding (`0F 0B`).
pub const UD2: [u8; 2] = [0x0F, 0x0B];

/// x86-64 `INT3` trap sled byte (`0xCC`).
pub const TRAP_INT3: u8 = 0xCC;

/// Descriptor flag: trampoline entry is anchored with `ENDBR64`.
pub const CALL_GATE_FLAG_CET_ENDBR64: u8 = 1 << 0;
/// Descriptor flag: every `WRPKRU` in the trampoline is ERIM-guarded (`mov/xor/wrpkru/cmp/jne ud2`).
pub const CALL_GATE_FLAG_PKRU_GUARDED: u8 = 1 << 1;
/// Descriptor flag: both caller and callee PKRU values keep PKU Key 0 write-protected (`WD0 = 1`).
pub const CALL_GATE_FLAG_KEY0_WP: u8 = 1 << 2;
/// Canonical Tier 0 descriptor flags.
pub const DEFAULT_CALL_GATE_FLAGS: u8 =
    CALL_GATE_FLAG_CET_ENDBR64 | CALL_GATE_FLAG_PKRU_GUARDED | CALL_GATE_FLAG_KEY0_WP;

// Offsets within a 64-byte trampoline stub emitted by `TrampolinePageBuilder`.
const STUB_OFF_ENDBR64: usize = 0; // 4B: F3 0F 1E FA
const STUB_OFF_ENTRY_MOV_EAX: usize = 4; // 5B: B8 <callee_pkru:4>
const STUB_OFF_ENTRY_XOR_ECX: usize = 9; // 2B: 31 C9
const STUB_OFF_ENTRY_XOR_EDX: usize = 11; // 2B: 31 D2
const STUB_OFF_ENTRY_WRPKRU: usize = 13; // 3B: 0F 01 EF
const STUB_OFF_ENTRY_CMP_EAX: usize = 16; // 5B: 3D <callee_pkru:4>
const STUB_OFF_ENTRY_JNE: usize = 21; // 2B: 75 19 (to UD2 at 48)
const STUB_OFF_CALL_REL32: usize = 23; // 5B: E8 <rel32:4>
const STUB_OFF_CALL_RETURN: usize = 28; // rel32 base
const STUB_OFF_EXIT_MOV_EAX: usize = 28; // 5B: B8 <caller_pkru:4>
const STUB_OFF_EXIT_XOR_ECX: usize = 33; // 2B: 31 C9
const STUB_OFF_EXIT_XOR_EDX: usize = 35; // 2B: 31 D2
const STUB_OFF_EXIT_WRPKRU: usize = 37; // 3B: 0F 01 EF
const STUB_OFF_EXIT_CMP_EAX: usize = 40; // 5B: 3D <caller_pkru:4>
const STUB_OFF_EXIT_JNE: usize = 45; // 2B: 75 01 (to UD2 at 48)
const STUB_OFF_RET: usize = 47; // 1B: C3
const STUB_OFF_UD2: usize = 48; // 2B: 0F 0B
const STUB_CODE_LEN: usize = 50;
const _: () = assert!(STUB_CODE_LEN <= TRAMPOLINE_SLOT_BYTES);

// XOR mask used solely so compiled `.text` never embeds literal `0F 01 EF` immediates
// (which `scripts/key_bytes.py` and the loader forbid in executable code segments).
// WRPKRU_OBF_MASK / WRPKRU_OBF defined above (no literal 0F 01 EF in .rodata).

/// Returns `true` if `key` is a valid non-zero domain PKU key (`1..=15`).
#[inline]
pub const fn is_valid_domain_pku_key(key: u8) -> bool {
    key >= MIN_DOMAIN_PKU_KEY && key <= MAX_DOMAIN_PKU_KEY
}

/// Returns `true` when PKRU keeps PKU Key 0 write-protected (`WD0 == 1`, bit 1 set).
///
/// Key 0 holds shared/kernel-mapped read-only user code and rodata; Tier 0 call-gate
/// transitions must never leave Key 0 writable.
#[inline]
pub const fn pkru_key0_write_protected(pkru: u32) -> bool {
    (pkru & 0b10) != 0
}

/// Returns `true` if `pkru` grants read-write access (`AD=0, WD=0`) to `key` (`0..=15`).
#[inline]
pub const fn pkru_key_rw(pkru: u32, key: u8) -> bool {
    if key > MAX_DOMAIN_PKU_KEY {
        return false;
    }
    ((pkru >> (2 * key as u32)) & 0b11) == 0b00
}

/// Returns `true` if `pkru` disables both reads and writes (`AD=1, WD=1`) for `key` (`0..=15`).
#[inline]
pub const fn pkru_key_disabled(pkru: u32, key: u8) -> bool {
    if key > MAX_DOMAIN_PKU_KEY {
        return false;
    }
    ((pkru >> (2 * key as u32)) & 0b11) == 0b11
}

/// Builds the canonical PKRU mask for a domain owning `key` in `1..=15`:
/// - Key `0`: read-only (`AD=0, WD=1`, write-protected)
/// - `key`: read-write (`AD=0, WD=0`)
/// - All other keys `1..=15`: disabled (`AD=1, WD=1`)
#[inline]
pub const fn domain_pkru(key: u8) -> Option<u32> {
    if !is_valid_domain_pku_key(key) {
        return None;
    }
    let key0_ro = u32::MAX & !0b01;
    Some(key0_ro & !(0b11 << (2 * key as u32)))
}

/// Errors returned by Tier 0 trampoline construction, verification, and [`PkuCallGateTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallGateError {
    /// Protection key is outside `1..=15`.
    InvalidDomainKey(u8),
    /// Caller and target domains/keys must be distinct.
    SameDomain,
    /// PKRU mask leaves PKU Key 0 writable (`WD0 == 0`).
    Key0NotWriteProtected { pkru: u32 },
    /// PKRU mask does not grant `AD=0, WD=0` for the owning domain's key.
    DomainKeyNotEnabled { key: u8, pkru: u32 },
    /// PKRU mask leaves the peer domain's key accessible (`AD=0` or `WD=0`).
    CrossDomainKeyLeak { key: u8, pkru: u32 },
    /// Entry or trampoline virtual address is zero or non-canonical.
    InvalidEntryAddress,
    /// Target entry lies outside ±2 GiB `call rel32` reach of the trampoline stub.
    EntryOutOfRange,
    /// Trampoline page slice length is not [`PAGE_SIZE`] (4096 bytes).
    InvalidPageSize { len: usize },
    /// Slot index is outside `0..64`.
    SlotOutOfBounds { slot: usize },
    /// Trampoline slot is already populated.
    SlotOccupied { slot: usize },
    /// All [`MAX_CALL_GATE_SLOTS`] slots in [`PkuCallGateTable`] are active.
    TableFull,
    /// Gate handle does not refer to a currently active slot/generation.
    InvalidHandle,
    /// Gate slot or handle was already revoked.
    AlreadyRevoked,
    /// Active trampoline slot does not start with `ENDBR64`.
    MissingEndbr64 { slot: usize },
    /// Active trampoline slot contains no guarded `WRPKRU`.
    MissingTrampolineWrpkru { slot: usize },
    /// Found an unguarded `WRPKRU` (`0F 01 EF`) without the required ERIM preamble/check.
    UnguardedWrpkru { offset: usize },
    /// `mov eax, imm32` before `WRPKRU` and `cmp eax, imm32` after `WRPKRU` disagree.
    GuardImmediateMismatch {
        offset: usize,
        mov_imm: u32,
        cmp_imm: u32,
    },
    /// `jne` after `cmp eax, imm32` does not branch to an in-slot `UD2` trap.
    MissingTrapTarget { offset: usize },
    /// Trampoline bytes contain forbidden `XRSTOR`/`XRSTORS` or unguarded key bytes.
    ForbiddenKeyBytes { offset: usize },
}

/// Summary produced by [`verify_trampoline_safety`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrampolineAudit {
    pub active_slots: usize,
    pub empty_slots: usize,
    pub verified_wrpkru_sites: usize,
    pub key0_write_protected: bool,
}

/// Specification for constructing one 64-byte CET/PKU trampoline stub.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrampolineSlotSpec {
    pub trampoline_page_va: u64,
    pub entry_addr: u64,
    pub caller_pku_key: u8,
    pub target_pku_key: u8,
    pub caller_pkru: u32,
    pub target_pkru: u32,
}

fn validate_domain_pair(
    caller_pku_key: u8,
    target_pku_key: u8,
    caller_pkru: u32,
    target_pkru: u32,
) -> Result<(), CallGateError> {
    if !is_valid_domain_pku_key(caller_pku_key) {
        return Err(CallGateError::InvalidDomainKey(caller_pku_key));
    }
    if !is_valid_domain_pku_key(target_pku_key) {
        return Err(CallGateError::InvalidDomainKey(target_pku_key));
    }
    if caller_pku_key == target_pku_key || caller_pkru == target_pkru {
        return Err(CallGateError::SameDomain);
    }
    if !pkru_key0_write_protected(caller_pkru) {
        return Err(CallGateError::Key0NotWriteProtected { pkru: caller_pkru });
    }
    if !pkru_key0_write_protected(target_pkru) {
        return Err(CallGateError::Key0NotWriteProtected { pkru: target_pkru });
    }
    if !pkru_key_rw(caller_pkru, caller_pku_key) {
        return Err(CallGateError::DomainKeyNotEnabled {
            key: caller_pku_key,
            pkru: caller_pkru,
        });
    }
    if !pkru_key_rw(target_pkru, target_pku_key) {
        return Err(CallGateError::DomainKeyNotEnabled {
            key: target_pku_key,
            pkru: target_pkru,
        });
    }
    if !pkru_key_disabled(caller_pkru, target_pku_key) {
        return Err(CallGateError::CrossDomainKeyLeak {
            key: target_pku_key,
            pkru: caller_pkru,
        });
    }
    if !pkru_key_disabled(target_pkru, caller_pku_key) {
        return Err(CallGateError::CrossDomainKeyLeak {
            key: caller_pku_key,
            pkru: target_pkru,
        });
    }
    Ok(())
}

#[inline(never)]
fn emit_wrpkru_bytes(dst: &mut [u8]) {
    let mask = black_box(WRPKRU_OBF_MASK);
    dst[0] = WRPKRU_OBF[0] ^ mask;
    dst[1] = WRPKRU_OBF[1] ^ mask;
    dst[2] = WRPKRU_OBF[2] ^ mask;
}

#[inline(never)]
fn is_wrpkru_tail(b1: u8, b2: u8) -> bool {
    b1 == 0x01 && b2 == 0xEF
}

#[inline(never)]
fn is_xrstor_family_tail(b1: u8, b2: u8) -> bool {
    let reg = (b2 >> 3) & 7;
    let memory = (b2 >> 6) != 3;
    (b1 == 0xAE && reg == 5 && memory) || (b1 == 0xC7 && reg == 3 && memory)
}

#[inline]
fn is_canonical_user_va(va: u64) -> bool {
    va != 0 && va < (1u64 << 47)
}

/// Builder for a 4 KiB read-only executable Tier 0 CET/PKU trampoline page.
///
/// Unused bytes are initialized with `0xCC` (`INT3`). Each populated 64-byte slot contains:
/// 1. `ENDBR64` (`F3 0F 1E FA`) landing pad
/// 2. Guarded entry `WRPKRU` (`mov eax, target_pkru; xor ecx, ecx; xor edx, edx; wrpkru; cmp eax, target_pkru; jne ud2`)
/// 3. Direct `call rel32` to the callee entry point (zero indirect branches)
/// 4. Guarded exit `WRPKRU` (`mov eax, caller_pkru; xor ecx, ecx; xor edx, edx; wrpkru; cmp eax, caller_pkru; jne ud2`)
/// 5. `ret`, `ud2` trap target, and `INT3` padding to 64 bytes.
pub struct TrampolinePageBuilder {
    page: [u8; PAGE_SIZE],
    active_bitmap: u64,
}

impl Default for TrampolinePageBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl TrampolinePageBuilder {
    /// Creates an empty 4 KiB trampoline page filled with `INT3` (`0xCC`).
    pub const fn new() -> Self {
        Self {
            page: [TRAP_INT3; PAGE_SIZE],
            active_bitmap: 0,
        }
    }

    /// Number of populated trampoline slots on this page.
    #[inline]
    pub const fn active_count(&self) -> usize {
        self.active_bitmap.count_ones() as usize
    }

    /// Read-only view of the underlying 4 KiB trampoline page bytes.
    #[inline]
    pub const fn page_bytes(&self) -> &[u8; PAGE_SIZE] {
        &self.page
    }

    /// Populates trampoline `slot` (`0..64`) according to `spec` and verifies safety.
    ///
    /// Returns the byte offset of the trampoline stub within the 4 KiB page.
    pub fn add_trampoline(
        &mut self,
        slot: usize,
        spec: &TrampolineSlotSpec,
    ) -> Result<usize, CallGateError> {
        if slot >= MAX_TRAMPOLINE_SLOTS {
            return Err(CallGateError::SlotOutOfBounds { slot });
        }
        if (self.active_bitmap & (1u64 << slot)) != 0 {
            return Err(CallGateError::SlotOccupied { slot });
        }
        validate_domain_pair(
            spec.caller_pku_key,
            spec.target_pku_key,
            spec.caller_pkru,
            spec.target_pkru,
        )?;
        if !is_canonical_user_va(spec.trampoline_page_va) || !is_canonical_user_va(spec.entry_addr) {
            return Err(CallGateError::InvalidEntryAddress);
        }

        let slot_offset = slot * TRAMPOLINE_SLOT_BYTES;
        let call_return_va = (spec.trampoline_page_va as i128)
            + (slot_offset as i128)
            + (STUB_OFF_CALL_RETURN as i128);
        let rel = (spec.entry_addr as i128) - call_return_va;
        if rel < i32::MIN as i128 || rel > i32::MAX as i128 {
            return Err(CallGateError::EntryOutOfRange);
        }
        let rel32 = rel as i32;

        let stub = &mut self.page[slot_offset..slot_offset + TRAMPOLINE_SLOT_BYTES];
        stub.fill(TRAP_INT3);

        // [0..4] ENDBR64
        stub[STUB_OFF_ENDBR64..STUB_OFF_ENDBR64 + 4].copy_from_slice(&ENDBR64);

        // [4..23] Guarded entry WRPKRU (target_pkru)
        stub[STUB_OFF_ENTRY_MOV_EAX] = 0xB8;
        stub[STUB_OFF_ENTRY_MOV_EAX + 1..STUB_OFF_ENTRY_MOV_EAX + 5]
            .copy_from_slice(&spec.target_pkru.to_le_bytes());
        stub[STUB_OFF_ENTRY_XOR_ECX] = 0x31;
        stub[STUB_OFF_ENTRY_XOR_ECX + 1] = 0xC9;
        stub[STUB_OFF_ENTRY_XOR_EDX] = 0x31;
        stub[STUB_OFF_ENTRY_XOR_EDX + 1] = 0xD2;
        emit_wrpkru_bytes(&mut stub[STUB_OFF_ENTRY_WRPKRU..STUB_OFF_ENTRY_WRPKRU + 3]);
        stub[STUB_OFF_ENTRY_CMP_EAX] = 0x3D;
        stub[STUB_OFF_ENTRY_CMP_EAX + 1..STUB_OFF_ENTRY_CMP_EAX + 5]
            .copy_from_slice(&spec.target_pkru.to_le_bytes());
        stub[STUB_OFF_ENTRY_JNE] = 0x75;
        stub[STUB_OFF_ENTRY_JNE + 1] = (STUB_OFF_UD2 - (STUB_OFF_ENTRY_JNE + 2)) as u8;

        // [23..28] Direct call rel32
        stub[STUB_OFF_CALL_REL32] = 0xE8;
        stub[STUB_OFF_CALL_REL32 + 1..STUB_OFF_CALL_REL32 + 5]
            .copy_from_slice(&rel32.to_le_bytes());

        // [28..47] Guarded exit WRPKRU (caller_pkru)
        stub[STUB_OFF_EXIT_MOV_EAX] = 0xB8;
        stub[STUB_OFF_EXIT_MOV_EAX + 1..STUB_OFF_EXIT_MOV_EAX + 5]
            .copy_from_slice(&spec.caller_pkru.to_le_bytes());
        stub[STUB_OFF_EXIT_XOR_ECX] = 0x31;
        stub[STUB_OFF_EXIT_XOR_ECX + 1] = 0xC9;
        stub[STUB_OFF_EXIT_XOR_EDX] = 0x31;
        stub[STUB_OFF_EXIT_XOR_EDX + 1] = 0xD2;
        emit_wrpkru_bytes(&mut stub[STUB_OFF_EXIT_WRPKRU..STUB_OFF_EXIT_WRPKRU + 3]);
        stub[STUB_OFF_EXIT_CMP_EAX] = 0x3D;
        stub[STUB_OFF_EXIT_CMP_EAX + 1..STUB_OFF_EXIT_CMP_EAX + 5]
            .copy_from_slice(&spec.caller_pkru.to_le_bytes());
        stub[STUB_OFF_EXIT_JNE] = 0x75;
        stub[STUB_OFF_EXIT_JNE + 1] = (STUB_OFF_UD2 - (STUB_OFF_EXIT_JNE + 2)) as u8;

        // [47] ret, [48..50] ud2
        stub[STUB_OFF_RET] = 0xC3;
        stub[STUB_OFF_UD2..STUB_OFF_UD2 + 2].copy_from_slice(&UD2);

        // Verify the newly written slot has no smuggled/accidental key bytes before committing.
        if let Err(err) = verify_slot_bytes(slot, &self.page[slot_offset..slot_offset + TRAMPOLINE_SLOT_BYTES], slot_offset) {
            self.page[slot_offset..slot_offset + TRAMPOLINE_SLOT_BYTES].fill(TRAP_INT3);
            return Err(err);
        }

        self.active_bitmap |= 1u64 << slot;
        Ok(slot_offset)
    }

    /// Runs [`verify_trampoline_safety`] and returns the finalized 4 KiB trampoline page.
    pub fn build(&self) -> Result<[u8; PAGE_SIZE], CallGateError> {
        verify_trampoline_safety(&self.page)?;
        Ok(self.page)
    }
}

fn read_le_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn read_le_i32(bytes: &[u8]) -> i32 {
    i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn verify_guarded_wrpkru_in_slot(
    slot_bytes: &[u8],
    local_offset: usize,
    global_base: usize,
) -> Result<(), CallGateError> {
    let global_offset = global_base + local_offset;

    // Must fit WRPKRU (3B) + preamble (9B) + cmp eax, imm32 (5B) + short/near jne (2B or 6B).
    if local_offset < 9 || local_offset + 10 > slot_bytes.len() {
        return Err(CallGateError::UnguardedWrpkru {
            offset: global_offset,
        });
    }

    // Preamble: mov eax, imm32; xor ecx, ecx; xor edx, edx
    if slot_bytes[local_offset - 9] != 0xB8
        || slot_bytes[local_offset - 4] != 0x31
        || slot_bytes[local_offset - 3] != 0xC9
        || slot_bytes[local_offset - 2] != 0x31
        || slot_bytes[local_offset - 1] != 0xD2
    {
        return Err(CallGateError::UnguardedWrpkru {
            offset: global_offset,
        });
    }
    let mov_imm = read_le_u32(&slot_bytes[local_offset - 8..local_offset - 4]);

    // Post-check: cmp eax, imm32
    if slot_bytes[local_offset + 3] != 0x3D {
        return Err(CallGateError::UnguardedWrpkru {
            offset: global_offset,
        });
    }
    let cmp_imm = read_le_u32(&slot_bytes[local_offset + 4..local_offset + 8]);
    if mov_imm != cmp_imm {
        return Err(CallGateError::GuardImmediateMismatch {
            offset: global_offset,
            mov_imm,
            cmp_imm,
        });
    }

    if !pkru_key0_write_protected(cmp_imm) {
        return Err(CallGateError::Key0NotWriteProtected { pkru: cmp_imm });
    }

    // Followed by jne <ud2> inside the same slot (short 0x75 rel8 or near 0x0F 0x85 rel32).
    let target_local: isize = match slot_bytes[local_offset + 8] {
        0x75 => (local_offset + 10) as isize + (slot_bytes[local_offset + 9] as i8 as isize),
        0x0F if local_offset + 14 <= slot_bytes.len() && slot_bytes[local_offset + 9] == 0x85 => {
            (local_offset + 14) as isize
                + (read_le_i32(&slot_bytes[local_offset + 10..local_offset + 14]) as isize)
        }
        _ => {
            return Err(CallGateError::MissingTrapTarget {
                offset: global_offset,
            });
        }
    };

    if target_local < 0 || (target_local as usize) + 2 > slot_bytes.len() {
        return Err(CallGateError::MissingTrapTarget {
            offset: global_offset,
        });
    }
    let t = target_local as usize;
    if slot_bytes[t..t + 2] != UD2 {
        return Err(CallGateError::MissingTrapTarget {
            offset: global_offset,
        });
    }

    Ok(())
}

fn verify_slot_bytes(
    slot: usize,
    slot_bytes: &[u8],
    global_base: usize,
) -> Result<usize, CallGateError> {
    if !slot_bytes.starts_with(&ENDBR64) {
        return Err(CallGateError::MissingEndbr64 { slot });
    }

    let mut wrpkru_count = 0usize;
    for i in 0..slot_bytes.len().saturating_sub(2) {
        if slot_bytes[i] != 0x0F {
            continue;
        }
        let b1 = slot_bytes[i + 1];
        let b2 = slot_bytes[i + 2];
        if is_xrstor_family_tail(b1, b2) {
            return Err(CallGateError::ForbiddenKeyBytes {
                offset: global_base + i,
            });
        }
        if is_wrpkru_tail(b1, b2) {
            verify_guarded_wrpkru_in_slot(slot_bytes, i, global_base)?;
            wrpkru_count += 1;
        }
    }

    if wrpkru_count == 0 {
        return Err(CallGateError::MissingTrampolineWrpkru { slot });
    }

    Ok(wrpkru_count)
}

/// Statically verifies a 4 KiB Tier 0 CET/PKU trampoline page.
///
/// Guarantees:
/// 1. `page.len() == PAGE_SIZE` (4096 bytes).
/// 2. Every non-empty 64-byte slot starts with `ENDBR64` (`[0xF3, 0x0F, 0x1E, 0xFA]`) and holds
///    at least one guarded `WRPKRU`.
/// 3. Every `WRPKRU` (`0F 01 EF`) byte sequence across the entire page (at any alignment) is
///    strictly guarded (`mov eax, imm32; xor ecx, ecx; xor edx, edx; wrpkru; cmp eax, imm32; jne ud2`)
///    with `pkru_key0_write_protected(imm32) == true`.
/// 4. Zero `XRSTOR` (`0F AE /5`, memory) or `XRSTORS` (`0F C7 /3`, memory) gadgets exist anywhere
///    on the page.
pub fn verify_trampoline_safety(page: &[u8]) -> Result<TrampolineAudit, CallGateError> {
    if page.len() != PAGE_SIZE {
        return Err(CallGateError::InvalidPageSize { len: page.len() });
    }

    // Whole-page cross-boundary sweep first: catch any `WRPKRU` / `XRSTOR` / `XRSTORS`
    // straddling a 64-byte slot boundary.
    for slot in 1..MAX_TRAMPOLINE_SLOTS {
        let boundary = slot * TRAMPOLINE_SLOT_BYTES;
        for i in (boundary - 2)..boundary {
            if page[i] != 0x0F {
                continue;
            }
            let b1 = page[i + 1];
            let b2 = page[i + 2];
            if is_xrstor_family_tail(b1, b2) {
                return Err(CallGateError::ForbiddenKeyBytes { offset: i });
            }
            if is_wrpkru_tail(b1, b2) {
                return Err(CallGateError::UnguardedWrpkru { offset: i });
            }
        }
    }

    let mut active_slots = 0usize;
    let mut empty_slots = 0usize;
    let mut verified_wrpkru_sites = 0usize;

    for slot in 0..MAX_TRAMPOLINE_SLOTS {
        let base = slot * TRAMPOLINE_SLOT_BYTES;
        let slot_bytes = &page[base..base + TRAMPOLINE_SLOT_BYTES];
        if slot_bytes.iter().all(|&b| b == TRAP_INT3) {
            empty_slots += 1;
        } else {
            verified_wrpkru_sites += verify_slot_bytes(slot, slot_bytes, base)?;
            active_slots += 1;
        }
    }

    Ok(TrampolineAudit {
        active_slots,
        empty_slots,
        verified_wrpkru_sites,
        key0_write_protected: true,
    })
}

/// Lifecycle state of a slot in [`PkuCallGateTable`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateState {
    Empty = 0,
    Active = 1,
    Revoked = 2,
}

/// Capability-style O(1) handle referencing a registered call-gate slot and generation.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GateHandle {
    pub slot: u16,
    pub generation: u32,
}

/// 64-byte cache-line-aligned Tier 0 Ring-3-to-Ring-3 call-gate descriptor.
///
/// Zero implicit padding; exact layout is statically asserted at compile time.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PkuCallGateDescriptor {
    pub gate_id: u32,
    pub generation: u32,
    pub caller_domain: u32,
    pub target_domain: u32,
    pub entry_addr: u64,
    pub trampoline_addr: u64,
    pub caller_pkru: u32,
    pub target_pkru: u32,
    pub target_pku_key: u8,
    pub caller_pku_key: u8,
    pub state: u8,
    pub flags: u8,
    pub expected_cycles: u16,
    pub trampoline_slot: u16,
    pub call_count: u64,
    pub reserved: [u8; 8],
}

const _: () = assert!(size_of::<PkuCallGateDescriptor>() == CACHE_LINE_SIZE);
const _: () = assert!(align_of::<PkuCallGateDescriptor>() == CACHE_LINE_SIZE);
const _: () = assert!(NORMAL_ROUNDTRIP_CYCLES <= u16::MAX as u64);

impl PkuCallGateDescriptor {
    /// Empty, inactive descriptor slot.
    pub const EMPTY: Self = Self {
        gate_id: 0,
        generation: 0,
        caller_domain: 0,
        target_domain: 0,
        entry_addr: 0,
        trampoline_addr: 0,
        caller_pkru: 0,
        target_pkru: 0,
        target_pku_key: 0,
        caller_pku_key: 0,
        state: GateState::Empty as u8,
        flags: 0,
        expected_cycles: NORMAL_ROUNDTRIP_CYCLES as u16,
        trampoline_slot: 0,
        call_count: 0,
        reserved: [0; 8],
    };

    /// Returns `true` if this descriptor is currently active and valid.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.state == GateState::Active as u8
    }

    /// Returns `true` if this descriptor was explicitly revoked.
    #[inline]
    pub const fn is_revoked(&self) -> bool {
        self.state == GateState::Revoked as u8
    }
}

/// Parameters required to register a Tier 0 call-gate in [`PkuCallGateTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateRegistration {
    pub caller_domain: u32,
    pub target_domain: u32,
    pub caller_pku_key: u8,
    pub target_pku_key: u8,
    pub caller_pkru: u32,
    pub target_pkru: u32,
    pub entry_addr: u64,
    pub trampoline_addr: u64,
    pub trampoline_slot: u16,
}

/// Bounded slot table holding up to [`MAX_CALL_GATE_SLOTS`] cache-line-aligned
/// [`PkuCallGateDescriptor`] entries with O(1) allocation, lookup, and revocation.
pub struct PkuCallGateTable {
    slots: [PkuCallGateDescriptor; MAX_CALL_GATE_SLOTS],
    active_bitmap: u64,
    next_gate_id: u32,
}

impl Default for PkuCallGateTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PkuCallGateTable {
    /// Creates an empty bounded call-gate slot table.
    pub const fn new() -> Self {
        Self {
            slots: [PkuCallGateDescriptor::EMPTY; MAX_CALL_GATE_SLOTS],
            active_bitmap: 0,
            next_gate_id: 1,
        }
    }

    /// Total fixed slot capacity of the table.
    #[inline]
    pub const fn capacity(&self) -> usize {
        MAX_CALL_GATE_SLOTS
    }

    /// Number of currently active call-gate slots.
    #[inline]
    pub const fn active_count(&self) -> usize {
        self.active_bitmap.count_ones() as usize
    }

    /// Registers a validated Tier 0 call-gate in O(1) time and returns its [`GateHandle`].
    pub fn register(&mut self, reg: &GateRegistration) -> Result<GateHandle, CallGateError> {
        if reg.caller_domain == 0
            || reg.target_domain == 0
            || reg.caller_domain == reg.target_domain
        {
            return Err(CallGateError::SameDomain);
        }
        validate_domain_pair(
            reg.caller_pku_key,
            reg.target_pku_key,
            reg.caller_pkru,
            reg.target_pkru,
        )?;
        if !is_canonical_user_va(reg.entry_addr) || !is_canonical_user_va(reg.trampoline_addr) {
            return Err(CallGateError::InvalidEntryAddress);
        }
        if (reg.trampoline_slot as usize) >= MAX_TRAMPOLINE_SLOTS {
            return Err(CallGateError::SlotOutOfBounds {
                slot: reg.trampoline_slot as usize,
            });
        }

        let free_mask = !self.active_bitmap;
        if free_mask == 0 {
            return Err(CallGateError::TableFull);
        }
        let slot_idx = free_mask.trailing_zeros() as usize;

        let next_gen = self.slots[slot_idx].generation.wrapping_add(1).max(1);
        let gate_id = self.next_gate_id;
        self.next_gate_id = self.next_gate_id.wrapping_add(1).max(1);

        self.slots[slot_idx] = PkuCallGateDescriptor {
            gate_id,
            generation: next_gen,
            caller_domain: reg.caller_domain,
            target_domain: reg.target_domain,
            entry_addr: reg.entry_addr,
            trampoline_addr: reg.trampoline_addr,
            caller_pkru: reg.caller_pkru,
            target_pkru: reg.target_pkru,
            target_pku_key: reg.target_pku_key,
            caller_pku_key: reg.caller_pku_key,
            state: GateState::Active as u8,
            flags: DEFAULT_CALL_GATE_FLAGS,
            expected_cycles: NORMAL_ROUNDTRIP_CYCLES as u16,
            trampoline_slot: reg.trampoline_slot,
            call_count: 0,
            reserved: [0; 8],
        };
        self.active_bitmap |= 1u64 << slot_idx;

        Ok(GateHandle {
            slot: slot_idx as u16,
            generation: next_gen,
        })
    }

    /// Looks up an active descriptor by [`GateHandle`] in O(1) time.
    #[inline]
    pub fn get(&self, handle: GateHandle) -> Option<&PkuCallGateDescriptor> {
        let idx = handle.slot as usize;
        if idx >= MAX_CALL_GATE_SLOTS || (self.active_bitmap & (1u64 << idx)) == 0 {
            return None;
        }
        let desc = &self.slots[idx];
        if desc.generation == handle.generation && desc.is_active() {
            Some(desc)
        } else {
            None
        }
    }

    /// Returns `true` if `handle` currently resolves to an active descriptor (O(1)).
    #[inline]
    pub fn is_active(&self, handle: GateHandle) -> bool {
        self.get(handle).is_some()
    }

    /// Returns the raw descriptor at `slot` regardless of lifecycle state.
    #[inline]
    pub fn slot_descriptor(&self, slot: usize) -> Option<&PkuCallGateDescriptor> {
        self.slots.get(slot)
    }

    /// Revokes a call-gate by [`GateHandle`] in O(1) time.
    ///
    /// Increments the slot generation, clears the active bit, scrubs sensitive entry pointers,
    /// and transitions the slot to [`GateState::Revoked`].
    pub fn revoke(&mut self, handle: GateHandle) -> Result<(), CallGateError> {
        let idx = handle.slot as usize;
        if idx >= MAX_CALL_GATE_SLOTS {
            return Err(CallGateError::SlotOutOfBounds { slot: idx });
        }
        let desc = &mut self.slots[idx];
        if desc.generation != handle.generation {
            return Err(CallGateError::InvalidHandle);
        }
        if desc.state == GateState::Revoked as u8 {
            return Err(CallGateError::AlreadyRevoked);
        }
        if desc.state != GateState::Active as u8 {
            return Err(CallGateError::InvalidHandle);
        }

        desc.state = GateState::Revoked as u8;
        desc.generation = desc.generation.wrapping_add(1).max(1);
        desc.entry_addr = 0;
        desc.trampoline_addr = 0;
        self.active_bitmap &= !(1u64 << idx);
        Ok(())
    }

    /// Revokes whatever active call-gate occupies `slot` in O(1) time.
    pub fn revoke_slot(&mut self, slot: usize) -> Result<(), CallGateError> {
        if slot >= MAX_CALL_GATE_SLOTS {
            return Err(CallGateError::SlotOutOfBounds { slot });
        }
        let desc = &mut self.slots[slot];
        if desc.state == GateState::Revoked as u8 {
            return Err(CallGateError::AlreadyRevoked);
        }
        if desc.state != GateState::Active as u8 {
            return Err(CallGateError::InvalidHandle);
        }

        desc.state = GateState::Revoked as u8;
        desc.generation = desc.generation.wrapping_add(1).max(1);
        desc.entry_addr = 0;
        desc.trampoline_addr = 0;
        self.active_bitmap &= !(1u64 << slot);
        Ok(())
    }

    /// Records a completed Ring-3-to-Ring-3 call-gate round-trip in O(1) time.
    ///
    /// Returns `Ok(true)` if `observed_cycles <= NORMAL_ROUNDTRIP_CYCLES`, or `Ok(false)`
    /// if the observed latency exceeded the nominal 84-cycle budget.
    pub fn record_roundtrip(
        &mut self,
        handle: GateHandle,
        observed_cycles: u64,
    ) -> Result<bool, CallGateError> {
        let idx = handle.slot as usize;
        if idx >= MAX_CALL_GATE_SLOTS {
            return Err(CallGateError::SlotOutOfBounds { slot: idx });
        }
        if (self.active_bitmap & (1u64 << idx)) == 0 {
            return Err(if self.slots[idx].is_revoked() {
                CallGateError::AlreadyRevoked
            } else {
                CallGateError::InvalidHandle
            });
        }
        let desc = &mut self.slots[idx];
        if desc.generation != handle.generation || !desc.is_active() {
            return Err(CallGateError::InvalidHandle);
        }
        desc.call_count = desc.call_count.saturating_add(1);
        Ok(observed_cycles <= NORMAL_ROUNDTRIP_CYCLES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spec(caller_key: u8, target_key: u8) -> TrampolineSlotSpec {
        TrampolineSlotSpec {
            trampoline_page_va: 0x3F00_0000,
            entry_addr: 0x4010_0000,
            caller_pku_key: caller_key,
            target_pku_key: target_key,
            caller_pkru: domain_pkru(caller_key).unwrap(),
            target_pkru: domain_pkru(target_key).unwrap(),
        }
    }

    #[test]
    fn descriptor_is_64_byte_cache_line_aligned() {
        assert_eq!(size_of::<PkuCallGateDescriptor>(), 64);
        assert_eq!(align_of::<PkuCallGateDescriptor>(), 64);
        assert_eq!(NORMAL_ROUNDTRIP_CYCLES, 84);
        assert_eq!(ENDBR64, [0xF3, 0x0F, 0x1E, 0xFA]);
        assert_eq!(wrpkru_bytes(), [0x0F, 0x01, 0xEF]);
    }

    #[test]
    fn pkru_key0_write_protection_and_domain_keys() {
        assert!(!pkru_key0_write_protected(0x0000_0000));
        assert!(!pkru_key0_write_protected(0xFFFF_FFFC));
        assert!(pkru_key0_write_protected(0x0000_0002));
        assert!(pkru_key0_write_protected(0xFFFF_FFFE));

        assert!(domain_pkru(0).is_none());
        assert!(domain_pkru(16).is_none());

        for key in MIN_DOMAIN_PKU_KEY..=MAX_DOMAIN_PKU_KEY {
            let pkru = domain_pkru(key).expect("key in 1..=15 must succeed");
            assert!(pkru_key0_write_protected(pkru));
            assert!(!pkru_key_rw(pkru, 0));
            assert!(pkru_key_rw(pkru, key));
            for other in MIN_DOMAIN_PKU_KEY..=MAX_DOMAIN_PKU_KEY {
                if other != key {
                    assert!(pkru_key_disabled(pkru, other));
                }
            }
        }
    }

    #[test]
    fn builder_emits_endbr64_and_guarded_wrpkru_and_verifies() {
        let mut builder = TrampolinePageBuilder::new();
        let off0 = builder.add_trampoline(0, &sample_spec(1, 2)).unwrap();
        let off7 = builder.add_trampoline(7, &sample_spec(3, 15)).unwrap();
        assert_eq!(off0, 0);
        assert_eq!(off7, 7 * TRAMPOLINE_SLOT_BYTES);
        assert_eq!(builder.active_count(), 2);

        let page = builder.build().unwrap();
        let audit = verify_trampoline_safety(&page).unwrap();
        assert_eq!(audit.active_slots, 2);
        assert_eq!(audit.empty_slots, MAX_TRAMPOLINE_SLOTS - 2);
        assert_eq!(audit.verified_wrpkru_sites, 4);
        assert!(audit.key0_write_protected);

        // Verify ENDBR64 and both guarded WRPKRUs in slot 0.
        assert_eq!(&page[0..4], &ENDBR64);
        assert_eq!(&page[STUB_OFF_ENTRY_WRPKRU..STUB_OFF_ENTRY_WRPKRU + 3], &wrpkru_bytes());
        assert_eq!(&page[STUB_OFF_EXIT_WRPKRU..STUB_OFF_EXIT_WRPKRU + 3], &wrpkru_bytes());
        assert_eq!(page[STUB_OFF_CALL_REL32], 0xE8);
        assert_eq!(page[STUB_OFF_RET], 0xC3);
        assert_eq!(&page[STUB_OFF_UD2..STUB_OFF_UD2 + 2], &UD2);
    }

    #[test]
    fn verifier_rejects_unguarded_wrpkru_and_missing_endbr64() {
        let mut builder = TrampolinePageBuilder::new();
        builder.add_trampoline(0, &sample_spec(1, 4)).unwrap();
        let mut page = builder.build().unwrap();

        // 1. Corrupt ENDBR64 in active slot 0.
        let mut bad_endbr = page;
        bad_endbr[0] = 0x90;
        assert_eq!(
            verify_trampoline_safety(&bad_endbr),
            Err(CallGateError::MissingEndbr64 { slot: 0 })
        );

        // 2. Plant an unguarded wrpkru_bytes() gadget in an unused slot.
        let mut unguarded = page;
        let slot5 = 5 * TRAMPOLINE_SLOT_BYTES;
        unguarded[slot5..slot5 + 4].copy_from_slice(&ENDBR64);
        unguarded[slot5 + 4..slot5 + 7].copy_from_slice(&wrpkru_bytes());
        assert_eq!(
            verify_trampoline_safety(&unguarded),
            Err(CallGateError::UnguardedWrpkru { offset: slot5 + 4 })
        );

        // 3. Mismatch mov vs cmp immediate around wrpkru_bytes().
        let mut mismatch = page;
        mismatch[STUB_OFF_ENTRY_CMP_EAX + 1] ^= 0x10;
        assert!(matches!(
            verify_trampoline_safety(&mismatch),
            Err(CallGateError::GuardImmediateMismatch {
                offset: STUB_OFF_ENTRY_WRPKRU,
                ..
            })
        ));

        // 4. Patch both mov and cmp to make PKU Key 0 writable (WD0 = 0).
        let key0_writable = domain_pkru(4).unwrap() & !0b11;
        page[STUB_OFF_ENTRY_MOV_EAX + 1..STUB_OFF_ENTRY_MOV_EAX + 5]
            .copy_from_slice(&key0_writable.to_le_bytes());
        page[STUB_OFF_ENTRY_CMP_EAX + 1..STUB_OFF_ENTRY_CMP_EAX + 5]
            .copy_from_slice(&key0_writable.to_le_bytes());
        assert_eq!(
            verify_trampoline_safety(&page),
            Err(CallGateError::Key0NotWriteProtected {
                pkru: key0_writable
            })
        );
    }

    #[test]
    fn verifier_rejects_boundary_wrpkru_and_xrstor_gadgets() {
        let builder = TrampolinePageBuilder::new();
        let mut page = builder.build().unwrap();
        assert_eq!(
            verify_trampoline_safety(&page),
            Ok(TrampolineAudit {
                active_slots: 0,
                empty_slots: MAX_TRAMPOLINE_SLOTS,
                verified_wrpkru_sites: 0,
                key0_write_protected: true,
            })
        );

        // Plant XRSTOR memory form (0F AE 28) inside slot 2.
        let mut with_xrstor = page;
        let s2 = 2 * TRAMPOLINE_SLOT_BYTES;
        with_xrstor[s2..s2 + 4].copy_from_slice(&ENDBR64);
        with_xrstor[s2 + 4] = 0x0F;
        with_xrstor[s2 + 5] = 0xAE;
        with_xrstor[s2 + 6] = 0x28;
        assert_eq!(
            verify_trampoline_safety(&with_xrstor),
            Err(CallGateError::ForbiddenKeyBytes { offset: s2 + 4 })
        );

        // Plant XRSTORS memory form (0F C7 18) across slot 0 -> slot 1 boundary.
        page[63] = 0x0F;
        page[64] = 0xC7;
        page[65] = 0x18;
        assert_eq!(
            verify_trampoline_safety(&page),
            Err(CallGateError::ForbiddenKeyBytes { offset: 63 })
        );

        // Plant wrpkru_bytes() across slot 0 -> slot 1 boundary on an otherwise valid page.
        let mut b2 = TrampolinePageBuilder::new();
        b2.add_trampoline(0, &sample_spec(1, 2)).unwrap();
        let mut p2 = b2.build().unwrap();
        p2[62] = 0x0F;
        p2[63] = 0x01;
        p2[64] = 0xEF;
        assert_eq!(
            verify_trampoline_safety(&p2),
            Err(CallGateError::UnguardedWrpkru { offset: 62 })
        );
    }

    #[test]
    fn verifier_rejects_invalid_page_size_missing_trap_and_near_jne_variants() {
        assert_eq!(
            verify_trampoline_safety(&[TRAP_INT3; 128]),
            Err(CallGateError::InvalidPageSize { len: 128 })
        );

        // Slot with ENDBR64 + guarded wrpkru_bytes() using near jne (0F 85 rel32) -> UD2 succeeds.
        let mut page = [TRAP_INT3; PAGE_SIZE];
        let pkru = domain_pkru(3).unwrap();
        page[0..4].copy_from_slice(&ENDBR64);
        page[4] = 0xB8;
        page[5..9].copy_from_slice(&pkru.to_le_bytes());
        page[9..11].copy_from_slice(&[0x31, 0xC9]);
        page[11..13].copy_from_slice(&[0x31, 0xD2]);
        page[13..16].copy_from_slice(&wrpkru_bytes());
        page[16] = 0x3D;
        page[17..21].copy_from_slice(&pkru.to_le_bytes());
        page[21..23].copy_from_slice(&[0x0F, 0x85]);
        page[23..27].copy_from_slice(&1i32.to_le_bytes()); // target = 27 + 1 = 28
        page[27] = 0xC3;
        page[28..30].copy_from_slice(&UD2);
        let audit = verify_trampoline_safety(&page).unwrap();
        assert_eq!(audit.active_slots, 1);
        assert_eq!(audit.verified_wrpkru_sites, 1);

        // Corrupt UD2 at target -> MissingTrapTarget.
        page[29] = 0x90;
        assert_eq!(
            verify_trampoline_safety(&page),
            Err(CallGateError::MissingTrapTarget { offset: 13 })
        );
    }

    #[test]
    fn end_to_end_builder_and_table_contract() {
        let mut builder = TrampolinePageBuilder::new();
        let mut table = PkuCallGateTable::new();
        let trampoline_va = 0x3F00_0000u64;
        let entry_addr = 0x4012_3400u64;
        let caller_pkru = domain_pkru(2).unwrap();
        let target_pkru = domain_pkru(9).unwrap();

        let slot_off = builder
            .add_trampoline(
                3,
                &TrampolineSlotSpec {
                    trampoline_page_va: trampoline_va,
                    entry_addr,
                    caller_pku_key: 2,
                    target_pku_key: 9,
                    caller_pkru,
                    target_pkru,
                },
            )
            .unwrap();
        assert_eq!(slot_off, 3 * TRAMPOLINE_SLOT_BYTES);

        let page = builder.build().unwrap();
        let audit = verify_trampoline_safety(&page).unwrap();
        assert_eq!(audit.active_slots, 1);
        assert_eq!(audit.verified_wrpkru_sites, 2);
        assert!(audit.key0_write_protected);

        // Check rel32 target decoding matches entry_addr.
        let rel32 = read_le_i32(&page[slot_off + STUB_OFF_CALL_REL32 + 1..slot_off + STUB_OFF_CALL_REL32 + 5]);
        let computed_target =
            (trampoline_va as i64) + (slot_off as i64) + (STUB_OFF_CALL_RETURN as i64) + (rel32 as i64);
        assert_eq!(computed_target as u64, entry_addr);

        let handle = table
            .register(&GateRegistration {
                caller_domain: 3,
                target_domain: 9,
                caller_pku_key: 2,
                target_pku_key: 9,
                caller_pkru,
                target_pkru,
                entry_addr,
                trampoline_addr: trampoline_va + slot_off as u64,
                trampoline_slot: 3,
            })
            .unwrap();
        assert_eq!(table.get(handle).unwrap().trampoline_addr, trampoline_va + 192);
        assert_eq!(table.record_roundtrip(handle, 84), Ok(true));
        table.revoke(handle).unwrap();
        assert!(!table.is_active(handle));
    }

    #[test]
    fn builder_rejects_bad_keys_range_and_smuggled_key_bytes() {
        let mut builder = TrampolinePageBuilder::new();

        // Key 0 and Key 16 rejected.
        let mut bad_key = sample_spec(1, 2);
        bad_key.target_pku_key = 0;
        assert_eq!(
            builder.add_trampoline(0, &bad_key),
            Err(CallGateError::InvalidDomainKey(0))
        );
        bad_key.target_pku_key = 16;
        assert_eq!(
            builder.add_trampoline(0, &bad_key),
            Err(CallGateError::InvalidDomainKey(16))
        );

        // Key 0 writable rejected.
        let mut key0_open = sample_spec(1, 2);
        key0_open.target_pkru &= !0b10;
        assert_eq!(
            builder.add_trampoline(0, &key0_open),
            Err(CallGateError::Key0NotWriteProtected {
                pkru: key0_open.target_pkru
            })
        );

        // Out of +/-2 GiB rel32 reach rejected.
        let mut far = sample_spec(1, 2);
        far.entry_addr = 0x1_0000_0000 + far.trampoline_page_va;
        assert_eq!(
            builder.add_trampoline(0, &far),
            Err(CallGateError::EntryOutOfRange)
        );

        // Entry rel32 whose immediate bytes form `0F 01 EF` must be rejected cleanly.
        // call_return_va = 0x3F00_0000 + 28; choose rel32 = 0x00EF_010F -> entry_addr = call_return_va + 0x00EF_010F.
        let mut smuggled = sample_spec(1, 2);
        smuggled.entry_addr = smuggled.trampoline_page_va + (STUB_OFF_CALL_RETURN as u64) + 0x00EF_010F;
        assert_eq!(
            builder.add_trampoline(0, &smuggled),
            Err(CallGateError::UnguardedWrpkru {
                offset: STUB_OFF_CALL_REL32 + 1
            })
        );
        assert_eq!(builder.active_count(), 0);
    }

    #[test]
    fn table_registers_enforces_keys_and_revokes_in_o1() {
        let mut table = PkuCallGateTable::new();
        assert_eq!(table.capacity(), MAX_CALL_GATE_SLOTS);
        assert_eq!(table.active_count(), 0);

        let reg = GateRegistration {
            caller_domain: 2,
            target_domain: 5,
            caller_pku_key: 2,
            target_pku_key: 4,
            caller_pkru: domain_pkru(2).unwrap(),
            target_pkru: domain_pkru(4).unwrap(),
            entry_addr: 0x4010_0000,
            trampoline_addr: 0x3F00_0000,
            trampoline_slot: 0,
        };

        let h1 = table.register(&reg).unwrap();
        assert_eq!(table.active_count(), 1);
        let desc = table.get(h1).unwrap();
        assert_eq!(desc.target_pku_key, 4);
        assert_eq!(desc.expected_cycles, NORMAL_ROUNDTRIP_CYCLES as u16);
        assert_eq!(desc.flags, DEFAULT_CALL_GATE_FLAGS);
        assert!(desc.is_active());

        // Round-trip cycle budget check.
        assert_eq!(table.record_roundtrip(h1, 84), Ok(true));
        assert_eq!(table.record_roundtrip(h1, 85), Ok(false));
        assert_eq!(table.get(h1).unwrap().call_count, 2);

        // O(1) revocation invalidates handle and scrubs pointers.
        assert_eq!(table.revoke(h1), Ok(()));
        assert_eq!(table.active_count(), 0);
        assert!(!table.is_active(h1));
        assert!(table.get(h1).is_none());
        assert_eq!(table.revoke(h1), Err(CallGateError::InvalidHandle));
        let raw = table.slot_descriptor(h1.slot as usize).unwrap();
        assert!(raw.is_revoked());
        assert_eq!(raw.entry_addr, 0);
        assert_eq!(raw.trampoline_addr, 0);

        // Re-registering reuses slot with bumped generation; old handle stays rejected.
        let h2 = table.register(&reg).unwrap();
        assert_eq!(h2.slot, h1.slot);
        assert_ne!(h2.generation, h1.generation);
        assert!(table.get(h1).is_none());
        assert!(table.get(h2).is_some());

        // Revoke by slot directly.
        assert_eq!(table.revoke_slot(h2.slot as usize), Ok(()));
        assert_eq!(
            table.revoke_slot(h2.slot as usize),
            Err(CallGateError::AlreadyRevoked)
        );
    }

    #[test]
    fn table_capacity_exhaustion_and_key_bounds() {
        let mut table = PkuCallGateTable::new();
        for i in 0..MAX_CALL_GATE_SLOTS {
            let key = ((i % 14) + 2) as u8; // 2..=15
            let reg = GateRegistration {
                caller_domain: 1,
                target_domain: 2 + i as u32,
                caller_pku_key: 1,
                target_pku_key: key,
                caller_pkru: domain_pkru(1).unwrap(),
                target_pkru: domain_pkru(key).unwrap(),
                entry_addr: 0x4010_0000 + (i as u64) * 64,
                trampoline_addr: 0x3F00_0000 + (i as u64) * 64,
                trampoline_slot: i as u16,
            };
            table.register(&reg).unwrap();
        }
        assert_eq!(table.active_count(), MAX_CALL_GATE_SLOTS);

        let overflow = GateRegistration {
            caller_domain: 1,
            target_domain: 99,
            caller_pku_key: 1,
            target_pku_key: 2,
            caller_pkru: domain_pkru(1).unwrap(),
            target_pkru: domain_pkru(2).unwrap(),
            entry_addr: 0x4020_0000,
            trampoline_addr: 0x3F00_0000,
            trampoline_slot: 0,
        };
        assert_eq!(table.register(&overflow), Err(CallGateError::TableFull));

        // Invalid key 0 / 16 rejected even when a slot opens.
        table.revoke_slot(0).unwrap();
        let mut bad_key = overflow;
        bad_key.target_pku_key = 0;
        assert_eq!(
            table.register(&bad_key),
            Err(CallGateError::InvalidDomainKey(0))
        );
        bad_key.target_pku_key = 16;
        assert_eq!(
            table.register(&bad_key),
            Err(CallGateError::InvalidDomainKey(16))
        );
    }
}
