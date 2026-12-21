// SPDX-License-Identifier: GPL-3.0-only
//! Moonshot #4 L0+L1: snapshot/restore and two persistent leaf worlds for one pure
//! Program record (syscall 112).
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
//!
//! L1 adds `FORK`: world 0 returns 0 and the suspended world 1 returns 1 the
//! first time it is switched to. `SWITCH` saves the caller's leaf/context/FPU
//! and resumes the other world's saved syscall boundary. Both worlds have
//! private leaf images; a write COWs only the current world's leaf. `DROP`
//! commits the current world and releases the other world's frames. There is
//! still no protection domain, view, capability, task, or device cloning.

pub const SYS_WORLD: u64 = 112;
pub const OP_SNAPSHOT: u64 = 0;
pub const OP_RESTORE: u64 = 1;
pub const OP_DROP: u64 = 2;
/// L1: fork the current record world. World 0 returns 0 here; world 1 is
/// suspended at this call and returns 1 the first time it is switched to.
pub const OP_FORK: u64 = 3;
/// L1: save this world and resume world `rsi` (0 or 1).
pub const OP_SWITCH: u64 = 4;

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
