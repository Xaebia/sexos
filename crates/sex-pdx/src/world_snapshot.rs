// SPDX-License-Identifier: GPL-3.0-only
//! Two worlds for one program record (syscall 112).
//!
//! Only the running program record may call this; services, app rows and drivers are
//! refused. A world is the record's own 2 MiB window, its registers and its FPU state.
//! Pages are shared until one world writes them. Nothing else is copied: no capability,
//! protection domain, view, task or device state.
//!
//! `SNAPSHOT` returns 0. `RESTORE(tag)` puts the snapshot back and returns from that same
//! `SNAPSHOT` call again with `tag`, as often as wanted. `FORK` returns 0 in world 0 and,
//! the first time it is switched to, 1 in world 1; `SWITCH(world)` saves the caller and
//! continues the other world. `DROP` keeps the calling world and frees the other. One
//! record at a time may have a second world. Errors set bit 63, so a tag is never one.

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
#[cfg(target_arch = "x86_64")]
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
