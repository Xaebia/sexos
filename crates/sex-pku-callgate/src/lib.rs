//! CET-Guarded Ring-3-to-Ring-3 PKU Trampoline Call-Gate (`sex-pku-callgate`)
//!
//! Enables ~25-40 ns zero-syscall cross-domain IPC in SexOS SASOS without ever
//! trapping into ring 0 (`syscall_traps == 0`, `cr3_writes == 0`, `tlb_flushes == 0`).
//!
//! # Architecture
//! 1. **Kernel-Minted Read-Only Executable Trampoline Pages (`TrampolinePageBuilder`)**:
//!    - Every entry point begins with Intel CET/IBT `ENDBR64` (`F3 0F 1E FA`).
//!    - Every `WRPKRU` (`0F 01 EF`) is immediately preceded by `XOR ECX, ECX; XOR EDX, EDX; MOV EAX, imm32`
//!      with a compile/mint-time constant PKRU value that keeps PKU Key 0 write-disabled (`WD0 = 1`).
//!    - Direct `CALL rel32` only — zero arbitrary indirect jumps or calls anywhere in the page.
//!    - Unused page bytes are filled with `INT3` (`0xCC`) traps.
//! 2. **Static Safety Verifier (`verify_trampoline_safety`)**:
//!    - Decodes every active stub from `ENDBR64` to `RET` against a strict allowlist.
//!    - Performs a full-page raw byte sweep to defeat unaligned `WRPKRU` gadget smuggling.
//! 3. **Capability-Paired Call-Gate Registry & Switch Simulator (`PkuCallGateTable`)**:
//!    - Generation-tagged handles with O(1) slot & domain revocation.
//!    - Isolated caller-to-callee stack pivot, strict re-entrancy depth cap,
//!      guaranteed PKRU restore on both normal return and fault/abort, and pure-integer
//!      cycle/nanosecond telemetry.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

/// Standard x86_64 4 KiB page size for kernel-minted trampoline pages.
pub const PAGE_SIZE: usize = 4096;

/// Intel CET Indirect Branch Tracking landing pad (`ENDBR64`).
pub const ENDBR64: [u8; 4] = [0xF3, 0x0F, 0x1E, 0xFA];

/// x86_64 `WRPKRU` instruction bytes.
pub const WRPKRU: [u8; 3] = [0x0F, 0x01, 0xEF];

/// `XOR ECX, ECX` (required zeroing before `WRPKRU`).
pub const XOR_ECX_ECX: [u8; 2] = [0x31, 0xC9];

/// `XOR EDX, EDX` (required zeroing before `WRPKRU`).
pub const XOR_EDX_EDX: [u8; 2] = [0x31, 0xD2];

/// `MOV EAX, imm32` opcode.
pub const MOV_EAX_IMM32_OPCODE: u8 = 0xB8;

/// Single-byte trap padding (`INT3`) for unused trampoline page bytes.
pub const INT3_TRAP: u8 = 0xCC;

/// `AD0` bit in PKRU (bit 0): disables read+write to PKU Key 0 when set.
pub const PKRU_KEY0_AD: u32 = 1 << 0;

/// `WD0` bit in PKRU (bit 1): disables writes to PKU Key 0 when set.
/// SexOS invariant: Ring-3 PKU trampolines must ALWAYS keep `WD0 == 1`.
pub const PKRU_KEY0_WD: u32 = 1 << 1;

/// PKRU value denying access and writes to all 16 protection keys.
pub const PKRU_ALL_DENY: u32 = 0xFFFF_FFFF;

/// Minimum isolated callee stack size (4 KiB).
pub const MIN_CALLEE_STACK_BYTES: usize = 4096;

/// Maximum isolated callee stack size (1 MiB).
pub const MAX_CALLEE_STACK_BYTES: usize = 1024 * 1024;

/// Guard gap placed between isolated callee stacks in the stack arena.
pub const STACK_GUARD_BYTES: u64 = 4096;

/// Default maximum nested / re-entrant call-gate depth.
pub const DEFAULT_MAX_REENTRANCY_DEPTH: u32 = 16;

/// Default nominal CPU frequency in MHz used for pure-integer ns conversion.
pub const DEFAULT_CPU_FREQ_MHZ: u64 = 3000;

/// Nominal x86_64 Ring-3 CET + dual-WRPKRU round-trip cycle cost:
/// ENDBR64+call (6) + stack pivot (4) + entry WRPKRU (22) + direct call/ret (6)
/// + exit WRPKRU (22) + stack unpivot/ret (4) + pipeline serialization (20) = 84 cycles (~28 ns @ 3 GHz).
pub const NORMAL_ROUNDTRIP_CYCLES: u64 = 84;

/// Nominal fault/abort unwind round-trip cycle cost (still zero syscalls):
/// Normal path + abort landing pad & stack frame scrub (+12 cycles) = 96 cycles (~32 ns @ 3 GHz).
pub const FAULT_ABORT_ROUNDTRIP_CYCLES: u64 = 96;

/// Protection Domain identifier in SexOS SASOS.
pub type ProtectionDomainId = u32;

/// Validated Ring-3 assignable x86_64 Protection Key (`1..=15`).
///
/// Key `0` is reserved for shared read-only / kernel-protected mappings and can
/// never be granted writable domain ownership via a Ring-3 call-gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PkuKey(u8);

impl PkuKey {
    /// Creates a validated Ring-3 domain PKU key (`1..=15`).
    ///
    /// Returns `Err(CallGateError::Key0WriteDisallowed)` if `key == 0`,
    /// or `Err(CallGateError::InvalidPkuKey(key))` if `key > 15`.
    pub const fn new(key: u8) -> Result<Self, CallGateError> {
        if key == 0 {
            Err(CallGateError::Key0WriteDisallowed)
        } else if key > 15 {
            Err(CallGateError::InvalidPkuKey(key))
        } else {
            Ok(Self(key))
        }
    }

    /// Returns the raw numeric key (`1..=15`).
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Computes the exact 32-bit x86_64 PKRU register value for this domain:
    /// - Key `self`: `AD = 0, WD = 0` (read + write enabled).
    /// - Key `0`: `AD = 0, WD = 1` (read-only shared trampoline/rodata; writes strictly disabled).
    /// - All other keys `1..=15`: `AD = 1, WD = 1` (access and write disabled).
    pub const fn pkru_domain_mask(self) -> u32 {
        let key_bits = 0b11u32 << (2 * (self.0 as u32));
        // Clear AD0 (bit 0) for read-only trampoline/shared access, keep WD0 (bit 1) = 1.
        // Clear AD_k and WD_k for the active domain key.
        (PKRU_ALL_DENY & !PKRU_KEY0_AD & !key_bits) | PKRU_KEY0_WD
    }
}

/// Returns `true` if `pkru` allows reading pages tagged with `key` (`0..=15`).
pub const fn pkru_allows_read(pkru: u32, key: u8) -> bool {
    if key >= 16 {
        return false;
    }
    (pkru & (1u32 << (2 * (key as u32)))) == 0
}

/// Returns `true` if `pkru` allows writing pages tagged with `key` (`0..=15`).
/// Note: in x86_64 PKU hardware, `AD_k == 1` also blocks writes even if `WD_k == 0`.
pub const fn pkru_allows_write(pkru: u32, key: u8) -> bool {
    if key >= 16 {
        return false;
    }
    let ad_bit = 1u32 << (2 * (key as u32));
    let wd_bit = 1u32 << (2 * (key as u32) + 1);
    (pkru & (ad_bit | wd_bit)) == 0
}

/// Returns `true` if PKRU strictly enforces write-disable on PKU Key 0 (`WD0 == 1`).
pub const fn pkru_key0_write_protected(pkru: u32) -> bool {
    (pkru & PKRU_KEY0_WD) != 0
}

/// Converts cycles to nanoseconds using pure integer arithmetic (`+soft-float` safe).
pub const fn cycles_to_ns(cycles: u64, cpu_freq_mhz: u64) -> u64 {
    if cpu_freq_mhz == 0 {
        return 0;
    }
    (cycles.saturating_mul(1_000)) / cpu_freq_mhz
}

// ============================================================================
// Trampoline Descriptor, Bytecode Emitter, and Static Safety Verifier
// ============================================================================

/// Isolated stack-pivot metadata embedded into a kernel-minted trampoline stub.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackPivotMetadata {
    /// Lowest valid byte address of the isolated callee stack.
    pub callee_stack_base: u64,
    /// Highest (initial top, 16-byte aligned) address of the isolated callee stack.
    pub callee_stack_top: u64,
    /// Maximum stack allocation in bytes (`callee_stack_top - callee_stack_base`).
    pub max_stack_bytes: usize,
    /// Required ABI stack alignment in bytes (16 for System V AMD64).
    pub frame_alignment: usize,
}

impl StackPivotMetadata {
    /// Constructs and validates stack-pivot metadata.
    pub const fn new(callee_stack_base: u64, max_stack_bytes: usize) -> Result<Self, CallGateError> {
        if max_stack_bytes < MIN_CALLEE_STACK_BYTES || max_stack_bytes > MAX_CALLEE_STACK_BYTES {
            return Err(CallGateError::InvalidStackSize(max_stack_bytes));
        }
        if callee_stack_base == 0 || (callee_stack_base & 0xF) != 0 || (max_stack_bytes & 0xF) != 0 {
            return Err(CallGateError::UnalignedStack);
        }
        let Some(callee_stack_top) = callee_stack_base.checked_add(max_stack_bytes as u64) else {
            return Err(CallGateError::StackAddressOverflow);
        };
        Ok(Self {
            callee_stack_base,
            callee_stack_top,
            max_stack_bytes,
            frame_alignment: 16,
        })
    }
}

/// Specification for emitting a single CET+PKU trampoline stub.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrampolineSpec {
    pub caller_pku_key: PkuKey,
    pub callee_pku_key: PkuKey,
    pub entry_vaddr: u64,
    pub stack_pivot: StackPivotMetadata,
}

/// Kernel-minted metadata describing a verified trampoline stub on a read-only executable page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrampolineDescriptor {
    /// Virtual address of the 4 KiB read-only executable trampoline page.
    pub page_vaddr: u64,
    /// Byte offset of the primary `ENDBR64` entry point within the page.
    pub entry_offset: usize,
    /// Byte offset of the `ENDBR64` fault/abort return gate within the page.
    pub abort_offset: usize,
    /// Total byte length of the primary + abort stub footprint (including alignment pad).
    pub stub_len: usize,
    /// Constant PKRU value restored upon return/abort to the caller.
    pub caller_pkru: u32,
    /// Constant PKRU value loaded upon entry to the callee.
    pub callee_pkru: u32,
    /// Direct target virtual address of the callee entry point.
    pub entry_vaddr: u64,
    /// Isolated stack-pivot metadata for the callee.
    pub stack_pivot: StackPivotMetadata,
    /// Hardware page mapping invariant: always read-only (`W = 0`).
    pub page_readonly: bool,
    /// Hardware page mapping invariant: always executable (`NX = 0`).
    pub page_executable: bool,
    /// Indicates `verify_trampoline_safety` succeeded on this stub.
    pub cet_endbr64_verified: bool,
}

impl TrampolineDescriptor {
    /// Virtual address of the primary `ENDBR64` call-gate entry point.
    pub const fn gate_entry_vaddr(&self) -> u64 {
        self.page_vaddr.wrapping_add(self.entry_offset as u64)
    }

    /// Virtual address of the `ENDBR64` fault/abort unwind gate.
    pub const fn abort_gate_vaddr(&self) -> u64 {
        self.page_vaddr.wrapping_add(self.abort_offset as u64)
    }
}

/// Errors produced while building a trampoline page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrampolineBuildError {
    InvalidEntryAddress,
    InvalidStackPivot,
    TargetOutOfRel32Range {
        call_site: u64,
        target: u64,
    },
    PageFull {
        needed: usize,
        remaining: usize,
    },
    SafetyVerificationFailed(TrampolineSafetyError),
}

/// Errors reported by [`verify_trampoline_safety`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrampolineSafetyError {
    /// Input buffer is empty.
    EmptyPage,
    /// Input buffer exceeds a single 4 KiB trampoline page.
    PageTooLarge { len: usize },
    /// Active code region does not start with Intel CET `ENDBR64` (`F3 0F 1E FA`).
    MissingEndbr64 { offset: usize },
    /// `WRPKRU` (`0F 01 EF`) is not immediately preceded by `XOR ECX, ECX; XOR EDX, EDX; MOV EAX, imm32`.
    CallerControlledWrpkru { offset: usize },
    /// A `WRPKRU` immediate clears `WD0`, which would allow Ring-3 writes to PKU Key 0.
    Key0WriteAllowed { offset: usize, pkru: u32 },
    /// A `WRPKRU` instruction exists outside any `ENDBR64`-rooted valid stub.
    UnreachableWrpkru { offset: usize },
    /// Raw `0F 01 EF` bytes appear unaligned inside another instruction's immediate/displacement.
    UnalignedWrpkruGadget { offset: usize },
    /// An arbitrary indirect `CALL` or `JMP` (`FF /2..5`) was detected.
    IndirectBranchForbidden { offset: usize },
    /// A ring-0 trap instruction (`SYSCALL`, `SYSENTER`, `INT 0x80`) was detected.
    ForbiddenSyscallInstruction { offset: usize },
    /// An instruction outside the strict trampoline allowlist was detected.
    UnexpectedInstruction { offset: usize, opcode: u8 },
    /// An `ENDBR64` stub reached end-of-page without a `RET` (`0xC3`).
    UnterminatedStub { offset: usize },
}

/// Summary report returned when [`verify_trampoline_safety`] proves a page safe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SafetyReport {
    /// Number of valid `ENDBR64` entry points found.
    pub endbr64_count: usize,
    /// Number of verified constant-immediate `WRPKRU` instructions found.
    pub wrpkru_count: usize,
    /// Number of direct `CALL rel32` instructions found.
    pub direct_call_count: usize,
    /// Number of `RET` exit gates found.
    pub ret_count: usize,
    /// Total active instruction bytes across all stubs.
    pub active_bytes: usize,
    /// Total `INT3` (`0xCC`) trap padding bytes.
    pub trap_padding_bytes: usize,
}

/// Sealed, immutable, verified 4 KiB read-only executable trampoline page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedTrampolinePage {
    page_vaddr: u64,
    bytes: Vec<u8>,
    descriptors: Vec<TrampolineDescriptor>,
    report: SafetyReport,
}

impl SealedTrampolinePage {
    /// Virtual address where the kernel maps this page (`R-X`, `W=0`).
    pub const fn page_vaddr(&self) -> u64 {
        self.page_vaddr
    }

    /// Read-only view of the exact 4096-byte machine-code page.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// All trampoline descriptors minted into this page.
    pub fn descriptors(&self) -> &[TrampolineDescriptor] {
        &self.descriptors
    }

    /// Safety verification report produced at seal time.
    pub const fn safety_report(&self) -> SafetyReport {
        self.report
    }
}

/// Deterministic x86_64 bytecode emitter for kernel-minted CET+PKU trampoline pages.
pub struct TrampolinePageBuilder {
    page_vaddr: u64,
    buf: Vec<u8>,
    cursor: usize,
    descriptors: Vec<TrampolineDescriptor>,
}

impl TrampolinePageBuilder {
    /// Primary stub byte length:
    /// ENDBR64(4) + MOV R11,RSP(3) + MOV RSP,imm64(10) + PUSH R11(2) + PUSH RBP(1)
    /// + MOV RBP,RSP(3) + XOR ECX,ECX(2) + XOR EDX,EDX(2) + MOV EAX,imm32(5) + WRPKRU(3)
    /// + CALL rel32(5) + XOR ECX,ECX(2) + XOR EDX,EDX(2) + MOV EAX,imm32(5) + WRPKRU(3)
    /// + POP RBP(1) + POP R11(2) + MOV RSP,R11(3) + RET(1) = 59 bytes.
    pub const PRIMARY_STUB_LEN: usize = 59;

    /// Fault/abort return gate byte length:
    /// ENDBR64(4) + XOR ECX,ECX(2) + XOR EDX,EDX(2) + MOV EAX,imm32(5) + WRPKRU(3)
    /// + MOV EAX,0xFFFF_FFFF(5) + POP RBP(1) + POP R11(2) + MOV RSP,R11(3) + RET(1) = 28 bytes.
    pub const ABORT_STUB_LEN: usize = 28;

    /// Creates a new 4 KiB trampoline page builder pre-filled with `INT3` (`0xCC`) traps.
    pub fn new(page_vaddr: u64) -> Self {
        Self {
            page_vaddr,
            buf: vec![INT3_TRAP; PAGE_SIZE],
            cursor: 0,
            descriptors: Vec::new(),
        }
    }

    /// Returns the remaining unused byte capacity in the 4 KiB page.
    pub const fn remaining_bytes(&self) -> usize {
        PAGE_SIZE.saturating_sub(self.cursor)
    }

    /// Emits a deterministic CET+PKU call-gate stub + abort return gate into the page.
    pub fn emit_stub(
        &mut self,
        spec: TrampolineSpec,
    ) -> Result<TrampolineDescriptor, TrampolineBuildError> {
        if spec.entry_vaddr == 0 {
            return Err(TrampolineBuildError::InvalidEntryAddress);
        }
        if spec.stack_pivot.callee_stack_top <= spec.stack_pivot.callee_stack_base
            || (spec.stack_pivot.callee_stack_top & 0xF) != 0
        {
            return Err(TrampolineBuildError::InvalidStackPivot);
        }

        // Align entry point to 16-byte boundary for CET & I-cache alignment.
        let entry_offset = align_up_16(self.cursor);
        let abort_offset = align_up_16(entry_offset + Self::PRIMARY_STUB_LEN);
        let end_offset = abort_offset + Self::ABORT_STUB_LEN;

        if end_offset > PAGE_SIZE {
            return Err(TrampolineBuildError::PageFull {
                needed: end_offset.saturating_sub(self.cursor),
                remaining: self.remaining_bytes(),
            });
        }

        let caller_pkru = spec.caller_pku_key.pkru_domain_mask();
        let callee_pkru = spec.callee_pku_key.pkru_domain_mask();

        // Compute direct CALL rel32 displacement.
        // CALL rel32 starts at entry_offset + 35, and is 5 bytes long (next_rip = entry_offset + 40).
        let call_offset = entry_offset + 35;
        let next_rip = self.page_vaddr.wrapping_add((call_offset + 5) as u64);
        let delta = (spec.entry_vaddr as i128) - (next_rip as i128);
        if delta < (i32::MIN as i128) || delta > (i32::MAX as i128) {
            return Err(TrampolineBuildError::TargetOutOfRel32Range {
                call_site: self.page_vaddr.wrapping_add(call_offset as u64),
                target: spec.entry_vaddr,
            });
        }
        let rel32 = delta as i32;

        // Assemble primary stub into a temporary slice first so failures leave the page untouched.
        let mut primary = [0u8; Self::PRIMARY_STUB_LEN];
        let mut p = 0usize;
        // 1. Intel CET/IBT landing pad
        write_bytes(&mut primary, &mut p, &ENDBR64);
        // 2. Stack pivot: save caller RSP in R11, load isolated callee stack top, push frame
        write_bytes(&mut primary, &mut p, &[0x49, 0x89, 0xE3]); // MOV R11, RSP
        write_bytes(&mut primary, &mut p, &[0x48, 0xBC]); // MOV RSP, imm64
        write_bytes(
            &mut primary,
            &mut p,
            &spec.stack_pivot.callee_stack_top.to_le_bytes(),
        );
        write_bytes(&mut primary, &mut p, &[0x41, 0x53]); // PUSH R11
        write_bytes(&mut primary, &mut p, &[0x55]); // PUSH RBP
        write_bytes(&mut primary, &mut p, &[0x48, 0x89, 0xE5]); // MOV RBP, RSP
        // 3. Switch PKRU to callee domain (constant immediate only)
        write_bytes(&mut primary, &mut p, &XOR_ECX_ECX);
        write_bytes(&mut primary, &mut p, &XOR_EDX_EDX);
        write_bytes(&mut primary, &mut p, &[MOV_EAX_IMM32_OPCODE]);
        write_bytes(&mut primary, &mut p, &callee_pkru.to_le_bytes());
        write_bytes(&mut primary, &mut p, &WRPKRU);
        // 4. Direct PC-relative call to callee entry (zero indirect jump)
        write_bytes(&mut primary, &mut p, &[0xE8]);
        write_bytes(&mut primary, &mut p, &rel32.to_le_bytes());
        // 5. Return gate: restore caller PKRU unconditionally
        write_bytes(&mut primary, &mut p, &XOR_ECX_ECX);
        write_bytes(&mut primary, &mut p, &XOR_EDX_EDX);
        write_bytes(&mut primary, &mut p, &[MOV_EAX_IMM32_OPCODE]);
        write_bytes(&mut primary, &mut p, &caller_pkru.to_le_bytes());
        write_bytes(&mut primary, &mut p, &WRPKRU);
        // 6. Unpivot stack and return via CET shadow-stack-checked RET
        write_bytes(&mut primary, &mut p, &[0x5D]); // POP RBP
        write_bytes(&mut primary, &mut p, &[0x41, 0x5B]); // POP R11
        write_bytes(&mut primary, &mut p, &[0x4C, 0x89, 0xDC]); // MOV RSP, R11
        write_bytes(&mut primary, &mut p, &[0xC3]); // RET
        debug_assert_eq!(p, Self::PRIMARY_STUB_LEN);

        // Assemble fault/abort return gate (separate ENDBR64 landing pad).
        let mut abort_stub = [0u8; Self::ABORT_STUB_LEN];
        let mut a = 0usize;
        write_bytes(&mut abort_stub, &mut a, &ENDBR64);
        write_bytes(&mut abort_stub, &mut a, &XOR_ECX_ECX);
        write_bytes(&mut abort_stub, &mut a, &XOR_EDX_EDX);
        write_bytes(&mut abort_stub, &mut a, &[MOV_EAX_IMM32_OPCODE]);
        write_bytes(&mut abort_stub, &mut a, &caller_pkru.to_le_bytes());
        write_bytes(&mut abort_stub, &mut a, &WRPKRU);
        write_bytes(&mut abort_stub, &mut a, &[MOV_EAX_IMM32_OPCODE]);
        write_bytes(&mut abort_stub, &mut a, &0xFFFF_FFFFu32.to_le_bytes());
        write_bytes(&mut abort_stub, &mut a, &[0x5D]); // POP RBP
        write_bytes(&mut abort_stub, &mut a, &[0x41, 0x5B]); // POP R11
        write_bytes(&mut abort_stub, &mut a, &[0x4C, 0x89, 0xDC]); // MOV RSP, R11
        write_bytes(&mut abort_stub, &mut a, &[0xC3]); // RET
        debug_assert_eq!(a, Self::ABORT_STUB_LEN);

        // Verify both stubs before committing them into the page buffer.
        verify_trampoline_safety(&primary)
            .map_err(TrampolineBuildError::SafetyVerificationFailed)?;
        verify_trampoline_safety(&abort_stub)
            .map_err(TrampolineBuildError::SafetyVerificationFailed)?;

        self.buf[entry_offset..entry_offset + Self::PRIMARY_STUB_LEN].copy_from_slice(&primary);
        self.buf[abort_offset..abort_offset + Self::ABORT_STUB_LEN].copy_from_slice(&abort_stub);
        self.cursor = end_offset;

        let desc = TrampolineDescriptor {
            page_vaddr: self.page_vaddr,
            entry_offset,
            abort_offset,
            stub_len: end_offset - entry_offset,
            caller_pkru,
            callee_pkru,
            entry_vaddr: spec.entry_vaddr,
            stack_pivot: spec.stack_pivot,
            page_readonly: true,
            page_executable: true,
            cet_endbr64_verified: true,
        };
        self.descriptors.push(desc.clone());
        Ok(desc)
    }

    /// Finalizes and seals the 4 KiB page after running [`verify_trampoline_safety`]
    /// over the entire page image.
    pub fn finalize(self) -> Result<SealedTrampolinePage, TrampolineBuildError> {
        let report = verify_trampoline_safety(&self.buf)
            .map_err(TrampolineBuildError::SafetyVerificationFailed)?;
        Ok(SealedTrampolinePage {
            page_vaddr: self.page_vaddr,
            bytes: self.buf,
            descriptors: self.descriptors,
            report,
        })
    }
}

const fn align_up_16(val: usize) -> usize {
    (val + 15) & !15
}

fn write_bytes(dst: &mut [u8], cursor: &mut usize, src: &[u8]) {
    let end = *cursor + src.len();
    dst[*cursor..end].copy_from_slice(src);
    *cursor = end;
}

/// Verifies that a trampoline page (or stub slice) satisfies SexOS CET+PKU security invariants:
///
/// 1. Every executable stub starts with Intel CET `ENDBR64` (`F3 0F 1E FA`) and terminates with `RET`.
/// 2. Every `WRPKRU` (`0F 01 EF`) anywhere in the page (including raw unaligned byte windows)
///    is reachable from a valid `ENDBR64` entry point, immediately preceded by
///    `XOR ECX, ECX; XOR EDX, EDX; MOV EAX, imm32`, and keeps PKU Key 0 write-disabled (`WD0 == 1`).
/// 3. Zero unauthorized `WRPKRU` gadgets, zero arbitrary indirect jumps/calls (`FF /2..5`),
///    and zero ring-0 trap instructions (`SYSCALL`, `SYSENTER`, `INT 0x80`) exist anywhere in the page.
pub fn verify_trampoline_safety(bytes: &[u8]) -> Result<SafetyReport, TrampolineSafetyError> {
    if bytes.is_empty() {
        return Err(TrampolineSafetyError::EmptyPage);
    }
    if bytes.len() > PAGE_SIZE {
        return Err(TrampolineSafetyError::PageTooLarge { len: bytes.len() });
    }

    let mut verified_wrpkru_offsets: Vec<usize> = Vec::new();
    let mut endbr64_count = 0usize;
    let mut direct_call_count = 0usize;
    let mut ret_count = 0usize;
    let mut active_bytes = 0usize;
    let mut trap_padding_bytes = 0usize;

    let mut i = 0usize;
    while i < bytes.len() {
        // Skip INT3 trap padding between stubs.
        if bytes[i] == INT3_TRAP {
            trap_padding_bytes += 1;
            i += 1;
            continue;
        }

        // If an unreachable WRPKRU sits outside any ENDBR64 stub, classify it explicitly.
        if bytes[i..].starts_with(&WRPKRU) {
            return Err(TrampolineSafetyError::UnreachableWrpkru { offset: i });
        }

        // Any active executable region MUST begin with ENDBR64.
        if !bytes[i..].starts_with(&ENDBR64) {
            // Check if someone placed a bare indirect branch or syscall right here.
            if let Some(err) = check_forbidden_branch_or_syscall(bytes, i) {
                return Err(err);
            }
            return Err(TrampolineSafetyError::MissingEndbr64 { offset: i });
        }

        let stub_start = i;
        endbr64_count += 1;
        i += ENDBR64.len();
        active_bytes += ENDBR64.len();

        // Track the strict 3-instruction prelude required immediately before WRPKRU:
        // XOR ECX, ECX -> XOR EDX, EDX -> MOV EAX, imm32.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PreludeState {
            None,
            XorEcx,
            XorEcxEdx,
            ReadyImm32(u32),
        }
        let mut prelude = PreludeState::None;
        let mut terminated = false;

        while i < bytes.len() {
            // Explicitly detect forbidden indirect branches & ring-0 traps first.
            if let Some(err) = check_forbidden_branch_or_syscall(bytes, i) {
                return Err(err);
            }

            // Detect caller-controlled register MOV into EAX followed by WRPKRU:
            // `89 /r` (e.g. `mov eax, edi` = `89 F8`, `mov eax, ebx` = `89 D8`) or `8B /r`.
            if (bytes[i] == 0x89 || bytes[i] == 0x8B)
                && i + 2 < bytes.len()
                && bytes[i + 2..].starts_with(&WRPKRU)
            {
                return Err(TrampolineSafetyError::CallerControlledWrpkru { offset: i + 2 });
            }

            // Match allowlisted trampoline instructions.
            if bytes[i..].starts_with(&XOR_ECX_ECX) {
                prelude = PreludeState::XorEcx;
                i += 2;
                active_bytes += 2;
            } else if bytes[i..].starts_with(&XOR_EDX_EDX) {
                prelude = if prelude == PreludeState::XorEcx {
                    PreludeState::XorEcxEdx
                } else {
                    PreludeState::None
                };
                i += 2;
                active_bytes += 2;
            } else if bytes[i] == MOV_EAX_IMM32_OPCODE && i + 5 <= bytes.len() {
                let imm = u32::from_le_bytes([
                    bytes[i + 1],
                    bytes[i + 2],
                    bytes[i + 3],
                    bytes[i + 4],
                ]);
                prelude = if prelude == PreludeState::XorEcxEdx {
                    PreludeState::ReadyImm32(imm)
                } else {
                    PreludeState::None
                };
                i += 5;
                active_bytes += 5;
            } else if bytes[i..].starts_with(&WRPKRU) {
                match prelude {
                    PreludeState::ReadyImm32(imm) => {
                        if !pkru_key0_write_protected(imm) {
                            return Err(TrampolineSafetyError::Key0WriteAllowed {
                                offset: i,
                                pkru: imm,
                            });
                        }
                        verified_wrpkru_offsets.push(i);
                        prelude = PreludeState::None;
                        i += WRPKRU.len();
                        active_bytes += WRPKRU.len();
                    }
                    _ => {
                        return Err(TrampolineSafetyError::CallerControlledWrpkru { offset: i });
                    }
                }
            } else if bytes[i..].starts_with(&[0x49, 0x89, 0xE3]) {
                // MOV R11, RSP
                prelude = PreludeState::None;
                i += 3;
                active_bytes += 3;
            } else if bytes[i..].starts_with(&[0x48, 0xBC]) && i + 10 <= bytes.len() {
                // MOV RSP, imm64
                prelude = PreludeState::None;
                i += 10;
                active_bytes += 10;
            } else if bytes[i..].starts_with(&[0x41, 0x53]) {
                // PUSH R11
                prelude = PreludeState::None;
                i += 2;
                active_bytes += 2;
            } else if bytes[i] == 0x55 {
                // PUSH RBP
                prelude = PreludeState::None;
                i += 1;
                active_bytes += 1;
            } else if bytes[i..].starts_with(&[0x48, 0x89, 0xE5]) {
                // MOV RBP, RSP
                prelude = PreludeState::None;
                i += 3;
                active_bytes += 3;
            } else if bytes[i] == 0xE8 && i + 5 <= bytes.len() {
                // Direct CALL rel32
                prelude = PreludeState::None;
                direct_call_count += 1;
                i += 5;
                active_bytes += 5;
            } else if bytes[i] == 0x5D {
                // POP RBP
                prelude = PreludeState::None;
                i += 1;
                active_bytes += 1;
            } else if bytes[i..].starts_with(&[0x41, 0x5B]) {
                // POP R11
                prelude = PreludeState::None;
                i += 2;
                active_bytes += 2;
            } else if bytes[i..].starts_with(&[0x4C, 0x89, 0xDC]) {
                // MOV RSP, R11
                prelude = PreludeState::None;
                i += 3;
                active_bytes += 3;
            } else if bytes[i] == 0xC3 {
                // RET — terminates stub
                ret_count += 1;
                i += 1;
                active_bytes += 1;
                terminated = true;
                break;
            } else {
                return Err(TrampolineSafetyError::UnexpectedInstruction {
                    offset: i,
                    opcode: bytes[i],
                });
            }
        }

        if !terminated {
            return Err(TrampolineSafetyError::UnterminatedStub { offset: stub_start });
        }
    }

    if endbr64_count == 0 {
        return Err(TrampolineSafetyError::MissingEndbr64 { offset: 0 });
    }

    // Raw byte-window sweep across the entire page to defeat unaligned WRPKRU gadget smuggling
    // (e.g., `0F 01 EF` hidden inside an immediate or displacement).
    if bytes.len() >= WRPKRU.len() {
        for offset in 0..=(bytes.len() - WRPKRU.len()) {
            if bytes[offset..].starts_with(&WRPKRU) && !verified_wrpkru_offsets.contains(&offset) {
                return Err(TrampolineSafetyError::UnalignedWrpkruGadget { offset });
            }
        }
    }

    Ok(SafetyReport {
        endbr64_count,
        wrpkru_count: verified_wrpkru_offsets.len(),
        direct_call_count,
        ret_count,
        active_bytes,
        trap_padding_bytes,
    })
}

fn check_forbidden_branch_or_syscall(bytes: &[u8], offset: usize) -> Option<TrampolineSafetyError> {
    let rem = &bytes[offset..];
    // SYSCALL (`0F 05`), SYSENTER (`0F 34`), INT 0x80 (`CD 80`).
    if rem.starts_with(&[0x0F, 0x05])
        || rem.starts_with(&[0x0F, 0x34])
        || rem.starts_with(&[0xCD, 0x80])
    {
        return Some(TrampolineSafetyError::ForbiddenSyscallInstruction { offset });
    }
    // Indirect CALL/JMP (`FF /2`, `FF /3`, `FF /4`, `FF /5`).
    if rem.len() >= 2 && rem[0] == 0xFF {
        let reg = (rem[1] >> 3) & 0x07;
        if (2..=5).contains(&reg) {
            return Some(TrampolineSafetyError::IndirectBranchForbidden { offset });
        }
    }
    // REX-prefixed indirect CALL/JMP (`40..=4F FF /2..5`).
    if rem.len() >= 3 && (0x40..=0x4F).contains(&rem[0]) && rem[1] == 0xFF {
        let reg = (rem[2] >> 3) & 0x07;
        if (2..=5).contains(&reg) {
            return Some(TrampolineSafetyError::IndirectBranchForbidden { offset });
        }
    }
    None
}

// ============================================================================
// Call-Gate Registry & Zero-Syscall Switch Simulator
// ============================================================================

/// Generation-tagged capability handle identifying a registered call-gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CallGateHandle {
    pub slot: u32,
    pub generation: u64,
    pub capability_token: u64,
}

/// Configuration for registering a capability-paired fast-path call-gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallGateConfig {
    pub caller_pd: ProtectionDomainId,
    pub caller_pku_key: PkuKey,
    pub callee_pd: ProtectionDomainId,
    pub callee_pku_key: PkuKey,
    pub entry_vaddr: u64,
    pub max_stack_bytes: usize,
}

/// Faults that a callee domain may raise while executing inside a call-gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalleeFault {
    /// Callee attempted a read or write disallowed by the active PKRU register.
    MemoryProtectionViolation { attempted_key: u8, is_write: bool },
    /// Callee exceeded its isolated `max_stack_bytes` allocation.
    StackOverflow {
        requested_bytes: usize,
        max_bytes: usize,
    },
    /// Callee explicitly aborted with a domain-specific error code.
    DomainAbort(u32),
    /// Simulated trap/panic inside callee.
    Trap,
}

/// Errors returned by call-gate registration, revocation, or invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallGateError {
    /// Attempted to assign or write PKU Key 0 (strictly disallowed in Ring-3).
    Key0WriteDisallowed,
    /// PKU key outside `0..=15`.
    InvalidPkuKey(u8),
    /// Invalid or zero entry address.
    InvalidEntryAddress,
    /// Stack size outside `[MIN_CALLEE_STACK_BYTES, MAX_CALLEE_STACK_BYTES]`.
    InvalidStackSize(usize),
    /// Stack base or size not 16-byte aligned.
    UnalignedStack,
    /// Stack address arithmetic overflow.
    StackAddressOverflow,
    /// Call-gate slot does not exist.
    InvalidSlot(u32),
    /// Call-gate was revoked or handle carries a stale generation / token.
    RevokedOrStaleGeneration,
    /// Invoking thread's active protection domain or PKU key does not match the gate's caller pairing.
    CallerDomainMismatch {
        expected_pd: ProtectionDomainId,
        actual_pd: ProtectionDomainId,
        expected_key: PkuKey,
        actual_key: PkuKey,
    },
    /// Thread's current PKRU violates the Key-0 write-disable invariant.
    CorruptedCallerPkru(u32),
    /// Nested / re-entrant call-gate depth exceeded the configured cap.
    ReentrancyDepthExceeded { current_depth: u32, max_depth: u32 },
    /// Underlying trampoline minting or safety verification failed.
    TrampolineBuildFailed(TrampolineBuildError),
    /// Callee faulted; PKRU and caller stack were automatically restored before returning.
    CalleeFaulted {
        fault: CalleeFault,
        pkru_restored: bool,
        cycles: u64,
        latency_ns: u64,
    },
}

/// Successful zero-syscall call-gate round-trip result and telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallGateReturn {
    pub value: u64,
    pub cycles: u64,
    pub latency_ns: u64,
    pub syscall_traps: u64,
    pub cr3_writes: u64,
    pub tlb_flushes: u64,
}

/// Cumulative per-thread telemetry for PKU call-gate invocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CallGateTelemetry {
    /// Always `0` for Ring-3 PKU trampoline IPC.
    pub syscall_traps: u64,
    /// Always `0` for SASOS PKU switches (no address-space switch).
    pub cr3_writes: u64,
    /// Always `0` for SASOS PKU switches (no TLB invalidation).
    pub tlb_flushes: u64,
    /// Total completed call-gate invocations (normal + faulted).
    pub total_calls: u64,
    /// Total invocations that exited via the fault/abort PKRU-restore gate.
    pub total_faults: u64,
    /// Cycle count of the most recent invocation.
    pub last_cycles: u64,
    /// Nanosecond latency of the most recent invocation (integer math).
    pub last_ns: u64,
    /// Cumulative cycles across all invocations.
    pub total_cycles: u64,
    /// Cumulative nanoseconds across all invocations.
    pub total_ns: u64,
    /// Peak observed re-entrancy / nesting depth.
    pub max_observed_depth: u32,
}

impl CallGateTelemetry {
    /// Average nanosecond latency per call using pure integer division.
    pub const fn avg_ns(&self) -> u64 {
        if self.total_calls == 0 {
            return 0;
        }
        self.total_ns / self.total_calls
    }
}

/// Simulated Ring-3 thread execution context tracking active PKU domain, PKRU register,
/// isolated stack bounds, re-entrancy depth, and zero-syscall telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadPkuContext {
    active_pd: ProtectionDomainId,
    active_pku_key: PkuKey,
    pkru: u32,
    rsp: u64,
    stack_base: u64,
    stack_top: u64,
    call_depth: u32,
    max_reentrancy_depth: u32,
    cpu_freq_mhz: u64,
    telemetry: CallGateTelemetry,
}

impl ThreadPkuContext {
    /// Initializes a Ring-3 thread context in `pd` with `pku_key` and its own isolated stack.
    pub fn new(
        pd: ProtectionDomainId,
        pku_key: PkuKey,
        stack_base: u64,
        stack_size: usize,
    ) -> Result<Self, CallGateError> {
        let meta = StackPivotMetadata::new(stack_base, stack_size)?;
        Ok(Self {
            active_pd: pd,
            active_pku_key: pku_key,
            pkru: pku_key.pkru_domain_mask(),
            rsp: meta.callee_stack_top,
            stack_base: meta.callee_stack_base,
            stack_top: meta.callee_stack_top,
            call_depth: 0,
            max_reentrancy_depth: DEFAULT_MAX_REENTRANCY_DEPTH,
            cpu_freq_mhz: DEFAULT_CPU_FREQ_MHZ,
            telemetry: CallGateTelemetry::default(),
        })
    }

    /// Overrides the maximum re-entrancy depth cap for this thread.
    pub const fn with_max_reentrancy_depth(mut self, max_depth: u32) -> Self {
        self.max_reentrancy_depth = max_depth;
        self
    }

    /// Overrides the nominal CPU frequency (MHz) used for integer ns telemetry.
    pub const fn with_cpu_freq_mhz(mut self, freq_mhz: u64) -> Self {
        if freq_mhz > 0 {
            self.cpu_freq_mhz = freq_mhz;
        }
        self
    }

    pub const fn active_pd(&self) -> ProtectionDomainId {
        self.active_pd
    }

    pub const fn active_pku_key(&self) -> PkuKey {
        self.active_pku_key
    }

    pub const fn pkru(&self) -> u32 {
        self.pkru
    }

    pub const fn rsp(&self) -> u64 {
        self.rsp
    }

    pub const fn stack_range(&self) -> (u64, u64) {
        (self.stack_base, self.stack_top)
    }

    pub const fn call_depth(&self) -> u32 {
        self.call_depth
    }

    pub const fn max_reentrancy_depth(&self) -> u32 {
        self.max_reentrancy_depth
    }

    pub const fn telemetry(&self) -> CallGateTelemetry {
        self.telemetry
    }

    /// Checks whether the current hardware PKRU register allows reading `key`.
    pub const fn can_read_key(&self, key: u8) -> bool {
        pkru_allows_read(self.pkru, key)
    }

    /// Checks whether the current hardware PKRU register allows writing `key`.
    pub const fn can_write_key(&self, key: u8) -> bool {
        pkru_allows_write(self.pkru, key)
    }

    /// Simulates a hardware PKU read check for `key`.
    pub const fn check_read_access(&self, key: u8) -> Result<(), CalleeFault> {
        if self.can_read_key(key) {
            Ok(())
        } else {
            Err(CalleeFault::MemoryProtectionViolation {
                attempted_key: key,
                is_write: false,
            })
        }
    }

    /// Simulates a hardware PKU write check for `key`.
    /// Key 0 writes are always refused (`WD0 == 1`).
    pub const fn check_write_access(&self, key: u8) -> Result<(), CalleeFault> {
        if key == 0 || !self.can_write_key(key) {
            Err(CalleeFault::MemoryProtectionViolation {
                attempted_key: key,
                is_write: true,
            })
        } else {
            Ok(())
        }
    }

    /// Simulates downward stack allocation within the currently active isolated stack.
    pub fn allocate_stack_bytes(&mut self, bytes: usize) -> Result<u64, CalleeFault> {
        let aligned = align_up_16(bytes);
        let max_bytes = (self.stack_top - self.stack_base) as usize;
        let used = (self.stack_top - self.rsp) as usize;
        if used.saturating_add(aligned) > max_bytes {
            return Err(CalleeFault::StackOverflow {
                requested_bytes: aligned,
                max_bytes,
            });
        }
        self.rsp -= aligned as u64;
        Ok(self.rsp)
    }
}

#[derive(Debug, Clone)]
struct CallGateEntry {
    config: CallGateConfig,
    trampoline: TrampolineDescriptor,
    trampoline_page_bytes: Vec<u8>,
    capability_token: u64,
}

#[derive(Debug, Clone)]
struct CallGateSlot {
    generation: u64,
    active: Option<CallGateEntry>,
}

/// Capability-paired registry and zero-syscall switch simulator for Ring-3 PKU call-gates.
pub struct PkuCallGateTable {
    trampoline_page_vaddr: u64,
    next_stack_cursor: u64,
    next_token_nonce: u64,
    slots: Vec<CallGateSlot>,
}

impl PkuCallGateTable {
    /// Creates a new call-gate registry with a base virtual address for kernel-minted
    /// trampoline pages and a base virtual address for the isolated callee stack arena.
    pub const fn new(trampoline_page_vaddr: u64, callee_stack_arena_base: u64) -> Self {
        Self {
            trampoline_page_vaddr,
            next_stack_cursor: callee_stack_arena_base,
            next_token_nonce: 0x5E50_5CA1_16A7_0001,
            slots: Vec::new(),
        }
    }

    /// Returns the number of currently active (non-revoked) call-gates.
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.active.is_some()).count()
    }

    /// Registers a capability-paired fast-path call-gate, mints and verifies its
    /// CET+PKU trampoline stub, and returns a generation-tagged [`CallGateHandle`].
    pub fn register_callgate(
        &mut self,
        config: CallGateConfig,
    ) -> Result<CallGateHandle, CallGateError> {
        if config.entry_vaddr == 0 {
            return Err(CallGateError::InvalidEntryAddress);
        }

        // Allocate an isolated callee stack region with a guard page gap.
        let stack_base = (self.next_stack_cursor + 15) & !15;
        let stack_pivot = StackPivotMetadata::new(stack_base, config.max_stack_bytes)?;
        let next_cursor = stack_pivot
            .callee_stack_top
            .checked_add(STACK_GUARD_BYTES)
            .ok_or(CallGateError::StackAddressOverflow)?;

        // Mint and statically verify the CET+PKU trampoline page for this gate.
        let mut builder = TrampolinePageBuilder::new(self.trampoline_page_vaddr);
        let trampoline = builder
            .emit_stub(TrampolineSpec {
                caller_pku_key: config.caller_pku_key,
                callee_pku_key: config.callee_pku_key,
                entry_vaddr: config.entry_vaddr,
                stack_pivot,
            })
            .map_err(CallGateError::TrampolineBuildFailed)?;
        let sealed = builder
            .finalize()
            .map_err(CallGateError::TrampolineBuildFailed)?;

        self.next_stack_cursor = next_cursor;

        // Derive a deterministic, non-trivial capability token.
        self.next_token_nonce = self
            .next_token_nonce
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let token = self.next_token_nonce
            ^ ((config.caller_pd as u64) << 32)
            ^ (config.callee_pd as u64);

        let entry = CallGateEntry {
            config,
            trampoline,
            trampoline_page_bytes: sealed.as_bytes().to_vec(),
            capability_token: token,
        };

        // Reuse an inactive slot if available (bumping generation), otherwise append.
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.active.is_none() {
                slot.generation = slot.generation.wrapping_add(1);
                slot.active = Some(entry);
                return Ok(CallGateHandle {
                    slot: idx as u32,
                    generation: slot.generation,
                    capability_token: token,
                });
            }
        }

        let slot_idx = self.slots.len() as u32;
        self.slots.push(CallGateSlot {
            generation: 1,
            active: Some(entry),
        });
        Ok(CallGateHandle {
            slot: slot_idx,
            generation: 1,
            capability_token: token,
        })
    }

    /// Revokes a single call-gate by handle, bumping its slot generation so any
    /// outstanding handle copies immediately fail with `RevokedOrStaleGeneration`.
    pub fn revoke_callgate(&mut self, handle: CallGateHandle) -> Result<(), CallGateError> {
        let slot = self
            .slots
            .get_mut(handle.slot as usize)
            .ok_or(CallGateError::InvalidSlot(handle.slot))?;
        let Some(entry) = slot.active.as_ref() else {
            return Err(CallGateError::RevokedOrStaleGeneration);
        };
        if slot.generation != handle.generation || entry.capability_token != handle.capability_token
        {
            return Err(CallGateError::RevokedOrStaleGeneration);
        }
        slot.active = None;
        slot.generation = slot.generation.wrapping_add(1);
        Ok(())
    }

    /// Revokes all active call-gates where `pd` is either the caller or callee domain.
    /// Returns the number of gates revoked.
    pub fn revoke_domain(&mut self, pd: ProtectionDomainId) -> usize {
        let mut revoked = 0usize;
        for slot in &mut self.slots {
            let matches = slot
                .active
                .as_ref()
                .map(|e| e.config.caller_pd == pd || e.config.callee_pd == pd)
                .unwrap_or(false);
            if matches {
                slot.active = None;
                slot.generation = slot.generation.wrapping_add(1);
                revoked += 1;
            }
        }
        revoked
    }

    /// Retrieves the verified [`TrampolineDescriptor`] for an active handle.
    pub fn get_trampoline_descriptor(
        &self,
        handle: CallGateHandle,
    ) -> Result<&TrampolineDescriptor, CallGateError> {
        let entry = self.resolve_active(handle)?;
        Ok(&entry.trampoline)
    }

    /// Retrieves the verified read-only trampoline machine-code page bytes for an active handle.
    pub fn get_trampoline_bytes(&self, handle: CallGateHandle) -> Result<&[u8], CallGateError> {
        let entry = self.resolve_active(handle)?;
        Ok(&entry.trampoline_page_bytes)
    }

    /// Executes a zero-syscall Ring-3-to-Ring-3 PKU call-gate invocation.
    ///
    /// Guarantees:
    /// - `syscall_traps == 0`, `cr3_writes == 0`, `tlb_flushes == 0`.
    /// - Enforces generation-tagged capability validity and caller domain pairing.
    /// - Enforces strict re-entrancy depth cap.
    /// - Pivots to the isolated callee stack and switches PKRU to `callee_pkru`.
    /// - Automatically restores caller PKRU and caller stack on BOTH normal return
    ///   AND callee fault/abort (never leaks callee PKU key to caller).
    pub fn invoke_callgate<F>(
        &self,
        handle: CallGateHandle,
        ctx: &mut ThreadPkuContext,
        args: [u64; 6],
        callee: F,
    ) -> Result<CallGateReturn, CallGateError>
    where
        F: FnOnce(&mut ThreadPkuContext, [u64; 6]) -> Result<u64, CalleeFault>,
    {
        let entry = self.resolve_active(handle)?;

        // Verify caller domain & PKU key pairing.
        if ctx.active_pd != entry.config.caller_pd
            || ctx.active_pku_key != entry.config.caller_pku_key
        {
            return Err(CallGateError::CallerDomainMismatch {
                expected_pd: entry.config.caller_pd,
                actual_pd: ctx.active_pd,
                expected_key: entry.config.caller_pku_key,
                actual_key: ctx.active_pku_key,
            });
        }

        // Verify caller PKRU invariant (Key 0 must remain write-protected).
        if !pkru_key0_write_protected(ctx.pkru) {
            return Err(CallGateError::CorruptedCallerPkru(ctx.pkru));
        }

        // Enforce strict re-entrancy depth cap.
        if ctx.call_depth >= ctx.max_reentrancy_depth {
            return Err(CallGateError::ReentrancyDepthExceeded {
                current_depth: ctx.call_depth,
                max_depth: ctx.max_reentrancy_depth,
            });
        }

        // Save caller execution state before stack pivot + WRPKRU.
        let saved_pd = ctx.active_pd;
        let saved_key = ctx.active_pku_key;
        let saved_pkru = ctx.pkru;
        let saved_rsp = ctx.rsp;
        let saved_stack_base = ctx.stack_base;
        let saved_stack_top = ctx.stack_top;
        let saved_depth = ctx.call_depth;

        // Execute entry trampoline: stack pivot + constant WRPKRU to callee domain.
        ctx.active_pd = entry.config.callee_pd;
        ctx.active_pku_key = entry.config.callee_pku_key;
        ctx.pkru = entry.trampoline.callee_pkru;
        ctx.stack_base = entry.trampoline.stack_pivot.callee_stack_base;
        ctx.stack_top = entry.trampoline.stack_pivot.callee_stack_top;
        // Account for 16 bytes pushed by trampoline (R11 + RBP).
        ctx.rsp = entry.trampoline.stack_pivot.callee_stack_top - 16;
        ctx.call_depth = saved_depth + 1;
        if ctx.call_depth > ctx.telemetry.max_observed_depth {
            ctx.telemetry.max_observed_depth = ctx.call_depth;
        }

        // Run callee in isolated PKU domain & isolated stack.
        let callee_result = callee(ctx, args);

        // Execute return / abort gate: UNCONDITIONALLY restore caller PKRU & stack.
        ctx.active_pd = saved_pd;
        ctx.active_pku_key = saved_key;
        ctx.pkru = saved_pkru;
        ctx.rsp = saved_rsp;
        ctx.stack_base = saved_stack_base;
        ctx.stack_top = saved_stack_top;
        ctx.call_depth = saved_depth;

        match callee_result {
            Ok(value) => {
                let cycles = NORMAL_ROUNDTRIP_CYCLES;
                let latency_ns = cycles_to_ns(cycles, ctx.cpu_freq_mhz);
                ctx.telemetry.total_calls += 1;
                ctx.telemetry.last_cycles = cycles;
                ctx.telemetry.last_ns = latency_ns;
                ctx.telemetry.total_cycles = ctx.telemetry.total_cycles.saturating_add(cycles);
                ctx.telemetry.total_ns = ctx.telemetry.total_ns.saturating_add(latency_ns);
                Ok(CallGateReturn {
                    value,
                    cycles,
                    latency_ns,
                    syscall_traps: 0,
                    cr3_writes: 0,
                    tlb_flushes: 0,
                })
            }
            Err(fault) => {
                let cycles = FAULT_ABORT_ROUNDTRIP_CYCLES;
                let latency_ns = cycles_to_ns(cycles, ctx.cpu_freq_mhz);
                ctx.telemetry.total_calls += 1;
                ctx.telemetry.total_faults += 1;
                ctx.telemetry.last_cycles = cycles;
                ctx.telemetry.last_ns = latency_ns;
                ctx.telemetry.total_cycles = ctx.telemetry.total_cycles.saturating_add(cycles);
                ctx.telemetry.total_ns = ctx.telemetry.total_ns.saturating_add(latency_ns);
                Err(CallGateError::CalleeFaulted {
                    fault,
                    pkru_restored: ctx.pkru == saved_pkru && ctx.active_pku_key == saved_key,
                    cycles,
                    latency_ns,
                })
            }
        }
    }

    fn resolve_active(&self, handle: CallGateHandle) -> Result<&CallGateEntry, CallGateError> {
        let slot = self
            .slots
            .get(handle.slot as usize)
            .ok_or(CallGateError::InvalidSlot(handle.slot))?;
        if slot.generation != handle.generation {
            return Err(CallGateError::RevokedOrStaleGeneration);
        }
        let Some(entry) = slot.active.as_ref() else {
            return Err(CallGateError::RevokedOrStaleGeneration);
        };
        if entry.capability_token != handle.capability_token {
            return Err(CallGateError::RevokedOrStaleGeneration);
        }
        Ok(entry)
    }
}

// ============================================================================
// Unit Tests (24 comprehensive tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const TRAMPOLINE_PAGE_VADDR: u64 = 0x0000_7000_0000_0000;
    const CALLEE_ENTRY_VADDR: u64 = 0x0000_7000_0010_0000;
    const CALLER_STACK_BASE: u64 = 0x0000_6000_0000_0000;
    const CALLEE_STACK_ARENA: u64 = 0x0000_6100_0000_0000;

    fn make_table_and_ctx() -> (PkuCallGateTable, ThreadPkuContext, CallGateHandle) {
        let mut table = PkuCallGateTable::new(TRAMPOLINE_PAGE_VADDR, CALLEE_STACK_ARENA);
        let k1 = PkuKey::new(1).unwrap();
        let k2 = PkuKey::new(2).unwrap();
        let handle = table
            .register_callgate(CallGateConfig {
                caller_pd: 10,
                caller_pku_key: k1,
                callee_pd: 20,
                callee_pku_key: k2,
                entry_vaddr: CALLEE_ENTRY_VADDR,
                max_stack_bytes: 16 * 1024,
            })
            .unwrap();
        let ctx = ThreadPkuContext::new(10, k1, CALLER_STACK_BASE, 16 * 1024).unwrap();
        (table, ctx, handle)
    }

    #[test]
    fn test_01_endbr64_trampoline_generation_and_safety_verification() {
        let mut builder = TrampolinePageBuilder::new(TRAMPOLINE_PAGE_VADDR);
        let spec = TrampolineSpec {
            caller_pku_key: PkuKey::new(1).unwrap(),
            callee_pku_key: PkuKey::new(2).unwrap(),
            entry_vaddr: CALLEE_ENTRY_VADDR,
            stack_pivot: StackPivotMetadata::new(CALLEE_STACK_ARENA, 16 * 1024).unwrap(),
        };
        let desc = builder.emit_stub(spec).unwrap();
        assert_eq!(desc.entry_offset, 0);
        assert!(desc.page_readonly);
        assert!(desc.page_executable);
        assert!(desc.cet_endbr64_verified);

        let sealed = builder.finalize().unwrap();
        let bytes = sealed.as_bytes();
        assert_eq!(bytes.len(), PAGE_SIZE);
        // Primary entry starts with ENDBR64.
        assert_eq!(&bytes[desc.entry_offset..desc.entry_offset + 4], &ENDBR64);
        // Abort gate starts with ENDBR64.
        assert_eq!(&bytes[desc.abort_offset..desc.abort_offset + 4], &ENDBR64);
        // Remaining page is INT3 trap-padded.
        assert_eq!(bytes[PAGE_SIZE - 1], INT3_TRAP);

        let report = sealed.safety_report();
        assert_eq!(report.endbr64_count, 2); // primary + abort
        assert_eq!(report.wrpkru_count, 3); // entry + normal return + abort return
        assert_eq!(report.direct_call_count, 1);
        assert_eq!(report.ret_count, 2);
    }

    #[test]
    fn test_02_deterministic_trampoline_emission() {
        let spec = TrampolineSpec {
            caller_pku_key: PkuKey::new(3).unwrap(),
            callee_pku_key: PkuKey::new(7).unwrap(),
            entry_vaddr: CALLEE_ENTRY_VADDR + 0x240,
            stack_pivot: StackPivotMetadata::new(CALLEE_STACK_ARENA, 8192).unwrap(),
        };
        let mut b1 = TrampolinePageBuilder::new(TRAMPOLINE_PAGE_VADDR);
        b1.emit_stub(spec).unwrap();
        let s1 = b1.finalize().unwrap();

        let mut b2 = TrampolinePageBuilder::new(TRAMPOLINE_PAGE_VADDR);
        b2.emit_stub(spec).unwrap();
        let s2 = b2.finalize().unwrap();

        assert_eq!(s1.as_bytes(), s2.as_bytes());
    }

    #[test]
    fn test_03_verifier_rejects_missing_endbr64() {
        let mut stub = Vec::new();
        stub.extend_from_slice(&XOR_ECX_ECX);
        stub.extend_from_slice(&XOR_EDX_EDX);
        stub.push(MOV_EAX_IMM32_OPCODE);
        stub.extend_from_slice(&PkuKey::new(2).unwrap().pkru_domain_mask().to_le_bytes());
        stub.extend_from_slice(&WRPKRU);
        stub.push(0xC3);

        let err = verify_trampoline_safety(&stub).unwrap_err();
        assert_eq!(err, TrampolineSafetyError::MissingEndbr64 { offset: 0 });
    }

    #[test]
    fn test_04_verifier_rejects_caller_controlled_wrpkru_register_mov() {
        // ENDBR64; XOR ECX, ECX; XOR EDX, EDX; MOV EAX, EDI (89 F8); WRPKRU; RET
        let mut stub = Vec::new();
        stub.extend_from_slice(&ENDBR64);
        stub.extend_from_slice(&XOR_ECX_ECX);
        stub.extend_from_slice(&XOR_EDX_EDX);
        stub.extend_from_slice(&[0x89, 0xF8]); // caller-controlled register!
        stub.extend_from_slice(&WRPKRU);
        stub.push(0xC3);

        let err = verify_trampoline_safety(&stub).unwrap_err();
        assert_eq!(
            err,
            TrampolineSafetyError::CallerControlledWrpkru { offset: 10 }
        );
    }

    #[test]
    fn test_05_verifier_rejects_wrpkru_without_xor_ecx_edx_prelude() {
        // ENDBR64; MOV EAX, imm32; WRPKRU; RET (missing XOR ECX, ECX; XOR EDX, EDX)
        let mut stub = Vec::new();
        stub.extend_from_slice(&ENDBR64);
        stub.push(MOV_EAX_IMM32_OPCODE);
        stub.extend_from_slice(&PkuKey::new(2).unwrap().pkru_domain_mask().to_le_bytes());
        stub.extend_from_slice(&WRPKRU);
        stub.push(0xC3);

        let err = verify_trampoline_safety(&stub).unwrap_err();
        assert_eq!(
            err,
            TrampolineSafetyError::CallerControlledWrpkru { offset: 9 }
        );
    }

    #[test]
    fn test_06_verifier_rejects_unreachable_wrpkru_gadget_after_ret() {
        let mut stub = Vec::new();
        stub.extend_from_slice(&ENDBR64);
        stub.push(0xC3); // RET
        stub.push(INT3_TRAP);
        stub.extend_from_slice(&WRPKRU); // unreachable gadget!

        let err = verify_trampoline_safety(&stub).unwrap_err();
        assert_eq!(err, TrampolineSafetyError::UnreachableWrpkru { offset: 6 });
    }

    #[test]
    fn test_07_verifier_rejects_unaligned_wrpkru_gadget_inside_immediate() {
        // Smuggle `0F 01 EF` inside a `MOV RSP, imm64` immediate!
        let mut stub = Vec::new();
        stub.extend_from_slice(&ENDBR64);
        stub.extend_from_slice(&[0x48, 0xBC]); // MOV RSP, imm64
        stub.extend_from_slice(&[0x00, 0x0F, 0x01, 0xEF, 0x00, 0x00, 0x00, 0x00]);
        stub.push(0xC3);

        let err = verify_trampoline_safety(&stub).unwrap_err();
        assert_eq!(
            err,
            TrampolineSafetyError::UnalignedWrpkruGadget { offset: 7 }
        );
    }

    #[test]
    fn test_08_verifier_rejects_indirect_jump_and_indirect_call() {
        // Indirect JMP RAX (`FF E0`)
        let mut jmp_stub = Vec::new();
        jmp_stub.extend_from_slice(&ENDBR64);
        jmp_stub.extend_from_slice(&[0xFF, 0xE0]);
        jmp_stub.push(0xC3);
        assert_eq!(
            verify_trampoline_safety(&jmp_stub).unwrap_err(),
            TrampolineSafetyError::IndirectBranchForbidden { offset: 4 }
        );

        // REX-prefixed indirect CALL R11 (`41 FF D3`)
        let mut call_stub = Vec::new();
        call_stub.extend_from_slice(&ENDBR64);
        call_stub.extend_from_slice(&[0x41, 0xFF, 0xD3]);
        call_stub.push(0xC3);
        assert_eq!(
            verify_trampoline_safety(&call_stub).unwrap_err(),
            TrampolineSafetyError::IndirectBranchForbidden { offset: 4 }
        );
    }

    #[test]
    fn test_09_verifier_rejects_syscall_and_key0_write_pkru() {
        // SYSCALL (`0F 05`) forbidden in trampoline page.
        let mut sys_stub = Vec::new();
        sys_stub.extend_from_slice(&ENDBR64);
        sys_stub.extend_from_slice(&[0x0F, 0x05]);
        sys_stub.push(0xC3);
        assert_eq!(
            verify_trampoline_safety(&sys_stub).unwrap_err(),
            TrampolineSafetyError::ForbiddenSyscallInstruction { offset: 4 }
        );

        // PKRU immediate with WD0 == 0 (allows writing Key 0!) must be rejected.
        let bad_pkru = PkuKey::new(2).unwrap().pkru_domain_mask() & !PKRU_KEY0_WD;
        let mut key0_stub = Vec::new();
        key0_stub.extend_from_slice(&ENDBR64);
        key0_stub.extend_from_slice(&XOR_ECX_ECX);
        key0_stub.extend_from_slice(&XOR_EDX_EDX);
        key0_stub.push(MOV_EAX_IMM32_OPCODE);
        key0_stub.extend_from_slice(&bad_pkru.to_le_bytes());
        key0_stub.extend_from_slice(&WRPKRU);
        key0_stub.push(0xC3);
        assert_eq!(
            verify_trampoline_safety(&key0_stub).unwrap_err(),
            TrampolineSafetyError::Key0WriteAllowed {
                offset: 13,
                pkru: bad_pkru,
            }
        );
    }

    #[test]
    fn test_10_disallowed_key0_write_refusal_at_key_and_runtime() {
        // Key 0 cannot be registered as a Ring-3 domain key.
        assert_eq!(PkuKey::new(0), Err(CallGateError::Key0WriteDisallowed));
        assert_eq!(PkuKey::new(16), Err(CallGateError::InvalidPkuKey(16)));

        // Every valid key 1..=15 has WD0 == 1 (read-only Key 0, write strictly refused).
        for k in 1..=15 {
            let key = PkuKey::new(k).unwrap();
            let mask = key.pkru_domain_mask();
            assert!(pkru_key0_write_protected(mask));
            assert!(pkru_allows_read(mask, 0));
            assert!(!pkru_allows_write(mask, 0));
            assert!(pkru_allows_read(mask, k));
            assert!(pkru_allows_write(mask, k));
        }

        // Runtime context check_write_access(0) refuses Key 0 write.
        let (table, mut ctx, handle) = make_table_and_ctx();
        assert_eq!(
            ctx.check_write_access(0),
            Err(CalleeFault::MemoryProtectionViolation {
                attempted_key: 0,
                is_write: true,
            })
        );
        // Callee attempting to write Key 0 triggers MemoryProtectionViolation and restores PKRU.
        let err = table
            .invoke_callgate(handle, &mut ctx, [0; 6], |c, _| {
                c.check_write_access(0)?;
                Ok(1)
            })
            .unwrap_err();
        match err {
            CallGateError::CalleeFaulted {
                fault,
                pkru_restored,
                ..
            } => {
                assert_eq!(
                    fault,
                    CalleeFault::MemoryProtectionViolation {
                        attempted_key: 0,
                        is_write: true,
                    }
                );
                assert!(pkru_restored);
            }
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn test_11_full_zero_syscall_roundtrip_and_latency_budget() {
        let (table, mut ctx, handle) = make_table_and_ctx();
        let caller_pkru_before = ctx.pkru();
        let caller_rsp_before = ctx.rsp();

        let ret = table
            .invoke_callgate(handle, &mut ctx, [10, 20, 30, 0, 0, 0], |callee_ctx, args| {
                // Inside callee: PD=20, Key=2, caller Key=1 is inaccessible!
                assert_eq!(callee_ctx.active_pd(), 20);
                assert_eq!(callee_ctx.active_pku_key().raw(), 2);
                assert!(callee_ctx.can_write_key(2));
                assert!(!callee_ctx.can_read_key(1));
                assert!(!callee_ctx.can_write_key(1));
                assert!(!callee_ctx.can_write_key(0));
                assert_eq!(callee_ctx.call_depth(), 1);
                Ok(args[0] + args[1] + args[2])
            })
            .unwrap();

        assert_eq!(ret.value, 60);
        assert_eq!(ret.syscall_traps, 0);
        assert_eq!(ret.cr3_writes, 0);
        assert_eq!(ret.tlb_flushes, 0);
        // Latency must sit squarely within the ~25-40 ns zero-syscall budget at 3 GHz.
        assert!(ret.latency_ns >= 25 && ret.latency_ns <= 40);

        // Caller state is cleanly restored; callee Key 2 is no longer accessible.
        assert_eq!(ctx.active_pd(), 10);
        assert_eq!(ctx.active_pku_key().raw(), 1);
        assert_eq!(ctx.pkru(), caller_pkru_before);
        assert_eq!(ctx.rsp(), caller_rsp_before);
        assert_eq!(ctx.call_depth(), 0);
        assert!(!ctx.can_read_key(2));
        assert!(!ctx.can_write_key(2));

        let telem = ctx.telemetry();
        assert_eq!(telem.syscall_traps, 0);
        assert_eq!(telem.cr3_writes, 0);
        assert_eq!(telem.tlb_flushes, 0);
        assert_eq!(telem.total_calls, 1);
        assert_eq!(telem.total_faults, 0);
    }

    #[test]
    fn test_12_fault_path_pkru_restore_never_leaks_callee_key() {
        let (table, mut ctx, handle) = make_table_and_ctx();
        let saved_pkru = ctx.pkru();
        let saved_rsp = ctx.rsp();

        let err = table
            .invoke_callgate(handle, &mut ctx, [0; 6], |callee_ctx, _| {
                assert!(callee_ctx.can_write_key(2));
                Err(CalleeFault::DomainAbort(0xDEAD))
            })
            .unwrap_err();

        match err {
            CallGateError::CalleeFaulted {
                fault,
                pkru_restored,
                latency_ns,
                ..
            } => {
                assert_eq!(fault, CalleeFault::DomainAbort(0xDEAD));
                assert!(pkru_restored);
                assert!(latency_ns >= 25 && latency_ns <= 40);
            }
            other => panic!("expected CalleeFaulted, got {:?}", other),
        }

        // Caller PKRU and stack MUST be restored; Key 2 must NEVER leak to caller!
        assert_eq!(ctx.pkru(), saved_pkru);
        assert_eq!(ctx.active_pd(), 10);
        assert_eq!(ctx.active_pku_key().raw(), 1);
        assert_eq!(ctx.rsp(), saved_rsp);
        assert_eq!(ctx.call_depth(), 0);
        assert!(!ctx.can_read_key(2));
        assert!(!ctx.can_write_key(2));
        assert_eq!(ctx.telemetry().total_faults, 1);
        assert_eq!(ctx.telemetry().syscall_traps, 0);
    }

    #[test]
    fn test_13_generation_revocation_invalidates_stale_handles() {
        let (mut table, mut ctx, handle_v1) = make_table_and_ctx();
        assert_eq!(table.active_count(), 1);

        // Works before revocation.
        let r = table
            .invoke_callgate(handle_v1, &mut ctx, [7, 0, 0, 0, 0, 0], |_, a| Ok(a[0]))
            .unwrap();
        assert_eq!(r.value, 7);

        // Revoke handle_v1.
        table.revoke_callgate(handle_v1).unwrap();
        assert_eq!(table.active_count(), 0);

        // Stale handle is rejected.
        assert_eq!(
            table.invoke_callgate(handle_v1, &mut ctx, [0; 6], |_, _| Ok(0)),
            Err(CallGateError::RevokedOrStaleGeneration)
        );
        // Double revoke is rejected.
        assert_eq!(
            table.revoke_callgate(handle_v1),
            Err(CallGateError::RevokedOrStaleGeneration)
        );

        // Re-registering reuses slot 0 with a strictly higher generation.
        let handle_v2 = table
            .register_callgate(CallGateConfig {
                caller_pd: 10,
                caller_pku_key: PkuKey::new(1).unwrap(),
                callee_pd: 20,
                callee_pku_key: PkuKey::new(2).unwrap(),
                entry_vaddr: CALLEE_ENTRY_VADDR,
                max_stack_bytes: 16 * 1024,
            })
            .unwrap();
        assert_eq!(handle_v2.slot, handle_v1.slot);
        assert!(handle_v2.generation > handle_v1.generation);

        // Old handle_v1 STILL rejected even though slot 0 is active again!
        assert_eq!(
            table.invoke_callgate(handle_v1, &mut ctx, [0; 6], |_, _| Ok(0)),
            Err(CallGateError::RevokedOrStaleGeneration)
        );
        // New handle_v2 succeeds.
        let r2 = table
            .invoke_callgate(handle_v2, &mut ctx, [99, 0, 0, 0, 0, 0], |_, a| Ok(a[0]))
            .unwrap();
        assert_eq!(r2.value, 99);
    }

    #[test]
    fn test_14_domain_revocation_clears_all_paired_gates() {
        let mut table = PkuCallGateTable::new(TRAMPOLINE_PAGE_VADDR, CALLEE_STACK_ARENA);
        let k1 = PkuKey::new(1).unwrap();
        let k2 = PkuKey::new(2).unwrap();
        let k3 = PkuKey::new(3).unwrap();

        let h12 = table
            .register_callgate(CallGateConfig {
                caller_pd: 1,
                caller_pku_key: k1,
                callee_pd: 2,
                callee_pku_key: k2,
                entry_vaddr: CALLEE_ENTRY_VADDR,
                max_stack_bytes: 8192,
            })
            .unwrap();
        let h23 = table
            .register_callgate(CallGateConfig {
                caller_pd: 2,
                caller_pku_key: k2,
                callee_pd: 3,
                callee_pku_key: k3,
                entry_vaddr: CALLEE_ENTRY_VADDR + 0x100,
                max_stack_bytes: 8192,
            })
            .unwrap();
        let h13 = table
            .register_callgate(CallGateConfig {
                caller_pd: 1,
                caller_pku_key: k1,
                callee_pd: 3,
                callee_pku_key: k3,
                entry_vaddr: CALLEE_ENTRY_VADDR + 0x200,
                max_stack_bytes: 8192,
            })
            .unwrap();

        // Revoking PD 2 should revoke both h12 (callee=2) and h23 (caller=2), leaving h13 active.
        assert_eq!(table.revoke_domain(2), 2);
        assert_eq!(table.active_count(), 1);
        assert!(table.get_trampoline_descriptor(h12).is_err());
        assert!(table.get_trampoline_descriptor(h23).is_err());
        assert!(table.get_trampoline_descriptor(h13).is_ok());
    }

    #[test]
    fn test_15_reentrancy_depth_cap_enforced_on_ping_pong_calls() {
        let mut table = PkuCallGateTable::new(TRAMPOLINE_PAGE_VADDR, CALLEE_STACK_ARENA);
        let k1 = PkuKey::new(1).unwrap();
        let k2 = PkuKey::new(2).unwrap();
        let h_1_to_2 = table
            .register_callgate(CallGateConfig {
                caller_pd: 1,
                caller_pku_key: k1,
                callee_pd: 2,
                callee_pku_key: k2,
                entry_vaddr: CALLEE_ENTRY_VADDR,
                max_stack_bytes: 8192,
            })
            .unwrap();
        let h_2_to_1 = table
            .register_callgate(CallGateConfig {
                caller_pd: 2,
                caller_pku_key: k2,
                callee_pd: 1,
                callee_pku_key: k1,
                entry_vaddr: CALLEE_ENTRY_VADDR + 0x100,
                max_stack_bytes: 8192,
            })
            .unwrap();

        let mut ctx = ThreadPkuContext::new(1, k1, CALLER_STACK_BASE, 16 * 1024)
            .unwrap()
            .with_max_reentrancy_depth(3);

        // Depth 1 (PD1->PD2) -> Depth 2 (PD2->PD1) -> Depth 3 (PD1->PD2) -> Depth 4 (REJECTED!)
        let res = table
            .invoke_callgate(h_1_to_2, &mut ctx, [0; 6], |c1, _| {
                assert_eq!(c1.call_depth(), 1);
                let r2 = table
                    .invoke_callgate(h_2_to_1, c1, [0; 6], |c2, _| {
                        assert_eq!(c2.call_depth(), 2);
                        let r3 = table
                            .invoke_callgate(h_1_to_2, c2, [0; 6], |c3, _| {
                                assert_eq!(c3.call_depth(), 3);
                                let depth_err = table
                                    .invoke_callgate(h_2_to_1, c3, [0; 6], |_, _| Ok(1))
                                    .unwrap_err();
                                assert_eq!(
                                    depth_err,
                                    CallGateError::ReentrancyDepthExceeded {
                                        current_depth: 3,
                                        max_depth: 3,
                                    }
                                );
                                Ok(42)
                            })
                            .unwrap();
                        Ok(r3.value + 1)
                    })
                    .unwrap();
                Ok(r2.value + 1)
            })
            .unwrap();

        assert_eq!(res.value, 44);
        assert_eq!(ctx.call_depth(), 0);
        assert_eq!(ctx.telemetry().max_observed_depth, 3);
        assert_eq!(ctx.telemetry().total_calls, 3);
        assert_eq!(ctx.telemetry().syscall_traps, 0);
    }

    #[test]
    fn test_16_caller_to_callee_stack_isolation_and_overflow_guard() {
        let (table, mut ctx, handle) = make_table_and_ctx();
        let (caller_base, caller_top) = ctx.stack_range();

        let err = table
            .invoke_callgate(handle, &mut ctx, [0; 6], |callee_ctx, _| {
                let (callee_base, callee_top) = callee_ctx.stack_range();
                // Stacks must be completely disjoint.
                assert!(callee_base >= caller_top || callee_top <= caller_base);
                // Callee RSP starts inside callee stack, 16 bytes below top (saved R11+RBP).
                assert_eq!(callee_ctx.rsp(), callee_top - 16);
                // Moderate allocation succeeds.
                let sp = callee_ctx.allocate_stack_bytes(4096)?;
                assert!(sp >= callee_base && sp < callee_top);
                // Exceeding max_stack_bytes (16 KiB) triggers StackOverflow fault.
                callee_ctx.allocate_stack_bytes(16 * 1024)?;
                Ok(0)
            })
            .unwrap_err();

        match err {
            CallGateError::CalleeFaulted {
                fault: CalleeFault::StackOverflow { max_bytes, .. },
                pkru_restored,
                ..
            } => {
                assert_eq!(max_bytes, 16 * 1024);
                assert!(pkru_restored);
            }
            other => panic!("expected StackOverflow fault, got {:?}", other),
        }

        // Caller stack range and RSP remain completely intact.
        assert_eq!(ctx.stack_range(), (caller_base, caller_top));
        assert_eq!(ctx.rsp(), caller_top);
    }

    #[test]
    fn test_17_caller_domain_mismatch_rejected() {
        let (table, _, handle) = make_table_and_ctx();
        // Wrong PD (99 instead of 10) and wrong key (3 instead of 1).
        let mut wrong_ctx =
            ThreadPkuContext::new(99, PkuKey::new(3).unwrap(), CALLER_STACK_BASE, 8192).unwrap();

        let err = table
            .invoke_callgate(handle, &mut wrong_ctx, [0; 6], |_, _| Ok(0))
            .unwrap_err();
        assert_eq!(
            err,
            CallGateError::CallerDomainMismatch {
                expected_pd: 10,
                actual_pd: 99,
                expected_key: PkuKey::new(1).unwrap(),
                actual_key: PkuKey::new(3).unwrap(),
            }
        );
    }

    #[test]
    fn test_18_forged_capability_token_rejected() {
        let (table, mut ctx, mut handle) = make_table_and_ctx();
        handle.capability_token ^= 1;
        assert_eq!(
            table.invoke_callgate(handle, &mut ctx, [0; 6], |_, _| Ok(0)),
            Err(CallGateError::RevokedOrStaleGeneration)
        );
    }

    #[test]
    fn test_19_multiple_stubs_on_single_trampoline_page() {
        let mut builder = TrampolinePageBuilder::new(TRAMPOLINE_PAGE_VADDR);
        let mut descs = Vec::new();
        for i in 0..8u64 {
            let k_caller = PkuKey::new(((i % 7) + 1) as u8).unwrap();
            let k_callee = PkuKey::new((((i + 1) % 7) + 8) as u8).unwrap();
            let desc = builder
                .emit_stub(TrampolineSpec {
                    caller_pku_key: k_caller,
                    callee_pku_key: k_callee,
                    entry_vaddr: CALLEE_ENTRY_VADDR + i * 0x1000,
                    stack_pivot: StackPivotMetadata::new(
                        CALLEE_STACK_ARENA + i * 0x1_0000,
                        8192,
                    )
                    .unwrap(),
                })
                .unwrap();
            assert_eq!(desc.entry_offset % 16, 0);
            assert_eq!(desc.abort_offset % 16, 0);
            descs.push(desc);
        }

        let sealed = builder.finalize().unwrap();
        assert_eq!(sealed.descriptors().len(), 8);
        let report = sealed.safety_report();
        assert_eq!(report.endbr64_count, 16); // 8 primary + 8 abort
        assert_eq!(report.wrpkru_count, 24); // 3 WRPKRU per pair
        assert_eq!(report.direct_call_count, 8);
        assert_eq!(report.ret_count, 16);
    }

    #[test]
    fn test_20_rel32_out_of_range_target_rejected() {
        let mut builder = TrampolinePageBuilder::new(0x0000_1000_0000_0000);
        let err = builder
            .emit_stub(TrampolineSpec {
                caller_pku_key: PkuKey::new(1).unwrap(),
                callee_pku_key: PkuKey::new(2).unwrap(),
                // More than +2 GiB away from trampoline page!
                entry_vaddr: 0x0000_2000_0000_0000,
                stack_pivot: StackPivotMetadata::new(CALLEE_STACK_ARENA, 8192).unwrap(),
            })
            .unwrap_err();
        assert!(matches!(
            err,
            TrampolineBuildError::TargetOutOfRel32Range { .. }
        ));
    }

    #[test]
    fn test_21_verifier_rejects_empty_oversized_and_unterminated_pages() {
        assert_eq!(
            verify_trampoline_safety(&[]).unwrap_err(),
            TrampolineSafetyError::EmptyPage
        );
        let too_big = vec![INT3_TRAP; PAGE_SIZE + 1];
        assert_eq!(
            verify_trampoline_safety(&too_big).unwrap_err(),
            TrampolineSafetyError::PageTooLarge { len: PAGE_SIZE + 1 }
        );
        // All INT3 with zero ENDBR64 entry points is rejected.
        let all_traps = vec![INT3_TRAP; 64];
        assert_eq!(
            verify_trampoline_safety(&all_traps).unwrap_err(),
            TrampolineSafetyError::MissingEndbr64 { offset: 0 }
        );
        // ENDBR64 without RET is rejected as UnterminatedStub.
        let mut unterminated = Vec::new();
        unterminated.extend_from_slice(&ENDBR64);
        unterminated.extend_from_slice(&XOR_ECX_ECX);
        assert_eq!(
            verify_trampoline_safety(&unterminated).unwrap_err(),
            TrampolineSafetyError::UnterminatedStub { offset: 0 }
        );
    }

    #[test]
    fn test_22_high_frequency_telemetry_pure_integer_math() {
        let (table, mut ctx, handle) = make_table_and_ctx();
        let mut sum = 0u64;
        for i in 0..1000u64 {
            let ret = table
                .invoke_callgate(handle, &mut ctx, [i, 1, 0, 0, 0, 0], |_, a| Ok(a[0] + a[1]))
                .unwrap();
            sum += ret.value;
        }
        assert_eq!(sum, (0..1000u64).map(|i| i + 1).sum::<u64>());
        let t = ctx.telemetry();
        assert_eq!(t.total_calls, 1000);
        assert_eq!(t.total_faults, 0);
        assert_eq!(t.syscall_traps, 0);
        assert_eq!(t.cr3_writes, 0);
        assert_eq!(t.tlb_flushes, 0);
        assert_eq!(t.avg_ns(), 28); // 84 cycles / 3.0 GHz = 28 ns
        assert_eq!(t.total_cycles, 84_000);
        assert_eq!(t.total_ns, 28_000);
    }

    #[test]
    fn test_23_invalid_stack_sizes_and_alignment_rejected() {
        assert_eq!(
            StackPivotMetadata::new(CALLEE_STACK_ARENA, 1024),
            Err(CallGateError::InvalidStackSize(1024))
        );
        assert_eq!(
            StackPivotMetadata::new(CALLEE_STACK_ARENA, 2 * 1024 * 1024),
            Err(CallGateError::InvalidStackSize(2 * 1024 * 1024))
        );
        assert_eq!(
            StackPivotMetadata::new(CALLEE_STACK_ARENA + 8, 8192),
            Err(CallGateError::UnalignedStack)
        );
        assert_eq!(
            StackPivotMetadata::new(0, 8192),
            Err(CallGateError::UnalignedStack)
        );
    }

    #[test]
    fn test_24_registered_trampoline_bytes_pass_independent_safety_verification() {
        let (table, _, handle) = make_table_and_ctx();
        let bytes = table.get_trampoline_bytes(handle).unwrap();
        let report = verify_trampoline_safety(bytes).unwrap();
        assert_eq!(report.endbr64_count, 2);
        assert_eq!(report.wrpkru_count, 3);
        assert_eq!(report.direct_call_count, 1);
        assert_eq!(report.ret_count, 2);
        assert_eq!(
            report.active_bytes + report.trap_padding_bytes,
            PAGE_SIZE
        );
    }
}
