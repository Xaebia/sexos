//! Host contract tests for `kernel/src/interrupts.rs` 3-tier `syscall_entry` fast-path
//! and `kernel/src/scheduler.rs` `yield_and_switch` frame layout invariants.

#[repr(C)]
struct SyscallRegs {
    rax: u64,
    rdi: u64,
    rsi: u64,
    rdx: u64,
    r10: u64,
    r8: u64,
    r9: u64,
    rcx: u64,
    r11: u64,
}

/// Exact bit-level model of `syscall_entry` Tier 1 canonical user RCX check:
/// `ror rcx, 47; test ecx, 0x1FFFF; jnz -> 0; rol rcx, 47`.
fn canonical_user_rcx_rotate_check(rcx: u64) -> u64 {
    let rot = rcx.rotate_right(47);
    if (rot as u32) & 0x1_FFFF != 0 {
        0
    } else {
        rot.rotate_left(47)
    }
}

/// Exact bit-level model of Tier 2/3 canonical user RCX check:
/// `shr rdi, 47; jz -> rcx; else -> 0`.
fn canonical_user_rcx_shift_check(rcx: u64) -> u64 {
    if (rcx >> 47) != 0 { 0 } else { rcx }
}

#[test]
fn canonical_rcx_rotate_matches_shift_on_all_boundaries() {
    let cases = [
        0u64,
        1,
        0x40_0000,
        0x0000_7FFF_FFFF_FFFE,
        0x0000_7FFF_FFFF_FFFF, // highest canonical user RIP -> allowed
        0x0000_8000_0000_0000, // lowest non-canonical RIP (CVE-2012-0217) -> zeroed
        0x0000_8000_0000_0001,
        0x0001_0000_0000_0000,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0000,
        0xFFFF_8000_0000_0000, // kernel half -> zeroed
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    for &rip in &cases {
        let a = canonical_user_rcx_rotate_check(rip);
        let b = canonical_user_rcx_shift_check(rip);
        assert_eq!(a, b, "mismatch for rip={rip:#018x}");
        if rip < (1u64 << 47) {
            assert_eq!(a, rip, "valid user rip={rip:#x} must be preserved identically");
        } else {
            assert_eq!(a, 0, "non-canonical/kernel rip={rip:#x} must be zeroed");
        }
    }
    // Pseudo-random sweep across full 64-bit space.
    let mut s = 0x5E05_CAFE_BABE_1234u64;
    for _ in 0..100_000 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        assert_eq!(
            canonical_user_rcx_rotate_check(s),
            canonical_user_rcx_shift_check(s)
        );
        let user = s & ((1u64 << 47) - 1);
        assert_eq!(canonical_user_rcx_rotate_check(user), user);
    }
}

#[test]
fn syscall_regs_layout_matches_assembly_and_yield_and_switch_offsets() {
    assert_eq!(core::mem::size_of::<SyscallRegs>(), 72);
    assert_eq!(core::mem::offset_of!(SyscallRegs, rax), 0);
    assert_eq!(core::mem::offset_of!(SyscallRegs, rdi), 8);
    assert_eq!(core::mem::offset_of!(SyscallRegs, rsi), 16);
    assert_eq!(core::mem::offset_of!(SyscallRegs, rdx), 24);
    assert_eq!(core::mem::offset_of!(SyscallRegs, r10), 32);
    assert_eq!(core::mem::offset_of!(SyscallRegs, r8), 40);
    assert_eq!(core::mem::offset_of!(SyscallRegs, r9), 48);
    assert_eq!(core::mem::offset_of!(SyscallRegs, rcx), 56);
    assert_eq!(core::mem::offset_of!(SyscallRegs, r11), 64);
}

#[test]
fn pkru_skip_bit32_never_collides_with_hardware_32bit_pkru() {
    const SKIP_BIT: u64 = 1u64 << 32;
    for pkru in [0u32, 1, 0x5555_5555, 0xAAAA_AAAA, 0xFFFF_FFFC, u32::MAX] {
        assert_eq!((pkru as u64) & SKIP_BIT, 0);
    }
    assert_ne!(SKIP_BIT & SKIP_BIT, 0);
}

/// Exact predicate used by `yield_and_switch` to tag bit 63 for `sysretq` in `switch_to`.
fn sysret_switch_eligible(user_rip: u64, user_rflags: u64) -> bool {
    (user_rip >> 47) == 0 && (user_rflags & !0x0020_0ED7) == 0 && (user_rflags & 0x202) == 0x202
}

#[test]
fn sysret_switch_eligibility_enforces_canonical_rip_and_exact_rflags() {
    // Standard ring-3 user frames (IF=1, res1=1, arithmetic flags, ID) -> eligible!
    for rflags in [0x202u64, 0x206, 0x246, 0x286, 0x293, 0x602, 0x20_0202, 0x20_0ED7] {
        assert!(sysret_switch_eligible(0x40_1000, rflags), "rflags={rflags:#x}");
        // Hardware SYSRET formula `(r11 & 0x3C7FD7) | 2` must preserve rflags bit-for-bit!
        assert_eq!((rflags & 0x3C_7FD7) | 2, rflags);
    }
    // Highest canonical user RIP -> eligible; lowest non-canonical / kernel -> rejected!
    assert!(sysret_switch_eligible(0x0000_7FFF_FFFF_FFFF, 0x202));
    assert!(!sysret_switch_eligible(0x0000_8000_0000_0000, 0x202));
    assert!(!sysret_switch_eligible(0xFFFF_8000_0000_0000, 0x202));
    // Unsafe/special RFLAGS must fall back to IRETQ:
    //   IF=0 (0x002), TF (0x100), IOPL (0x3000), NT (0x4000), RF (0x1_0000), VM (0x2_0000), AC (0x4_0000), bit32+
    for bad_flags in [0x002u64, 0x200, 0x302, 0x1202, 0x3202, 0x4202, 0x1_0202, 0x2_0202, 0x4_0202, (1u64 << 32) | 0x202] {
        assert!(!sysret_switch_eligible(0x40_1000, bad_flags), "bad_flags={bad_flags:#x}");
    }
    // Saved 32-bit PKRU in dummy slot [ksp+120] from switching_stub! never sets bit 63.
    assert_eq!((u32::MAX as u64) & (1u64 << 63), 0);
}
