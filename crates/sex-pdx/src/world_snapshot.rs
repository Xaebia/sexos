// SPDX-License-Identifier: GPL-3.0-only
//! Moonshot #4, L0: sequential snapshot/restore of one pure Program record (syscall 112).
//!
//! The caller must be the currently running program record; the kernel refuses a
//! BOOT service, app row, or driver. There is no global or cross-domain operation:
//! one record's own 2 MiB window (its leaf page table, user `TaskContext` and FPU
//! state) is saved, armed copy-on-write, and restored. It clones no capability,
//! protection domain, view or device state.
//!
//! `SNAPSHOT` returns 0 the first time. It then arms the record's originally
//! writable pages read-only. `RESTORE(tag)` reinstalls the snapshot and resumes at
//! the instruction after the SNAPSHOT call with `tag` as its return value. After
//! the last branch, `DROP` commits the live branch. Errors set bit 63, so small
//! branch tags can never be confused with them.

pub const SYS_WORLD: u64 = 112;
pub const OP_SNAPSHOT: u64 = 0;
pub const OP_RESTORE: u64 = 1;
pub const OP_DROP: u64 = 2;

pub const ERR_BIT: u64 = 1 << 63;
pub const ERR_INVALID: u64 = ERR_BIT | 1;
pub const ERR_DENIED: u64 = ERR_BIT | 2;
pub const ERR_STATE: u64 = ERR_BIT | 3;
pub const ERR_BUSY: u64 = ERR_BIT | 4;
pub const ERR_NOMEM: u64 = ERR_BIT | 5;

#[inline]
pub fn is_error(status: u64) -> bool {
    status & ERR_BIT != 0
}

/// Syscall 112: rdi = op, rsi = tag (only RESTORE uses it). Returns the status, or
/// for a restored SNAPSHOT call the tag written by RESTORE.
#[inline]
pub unsafe fn sys_world(op: u64, tag: u64) -> u64 {
    let ret: u64;
    core::arch::asm!(
        "syscall",
        inlateout("rax") SYS_WORLD => ret,
        in("rdi") op,
        in("rsi") tag,
        out("rcx") _,
        out("r11") _,
        options(nostack),
    );
    ret
}
