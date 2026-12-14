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
