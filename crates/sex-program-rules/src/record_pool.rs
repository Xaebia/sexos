// SPDX-License-Identifier: GPL-3.0-only
//! How much memory BOOT sets aside for program records (`kernel::program_records`),
//! as a pure rule over the free memory it finds. This file stands alone so the host
//! test includes it directly (`tests/record_pool.rs`).

const MIB: u64 = 1024 * 1024;
/// A record's share of the pool when the record count is derived from the pool size.
pub const RECORD_SHARE: u64 = 128 * 1024;
/// The pool never grows past this, however large the machine.
pub const LARGEST_POOL: u64 = 1024 * MIB;
/// The pool of a machine with memory to spare never shrinks below this.
pub const SMALLEST_POOL: u64 = 64 * MIB;
/// Free memory left alone before the pool takes anything: the desktop and its
/// programs come first on a small machine.
pub const KEPT_FREE: u64 = 1024 * MIB;

/// (records, pool bytes) for a machine with `free_bytes` free at BOOT, at most
/// `capacity` records. Small machines keep a token pool, so the same code runs
/// everywhere. Above that the pool is the largest power-of-two size that is at most
/// half of what is free beyond `KEPT_FREE`: a 2 GiB machine gives 256 MiB (it used to
/// give 1 GiB and left the desktop 549 MiB), a 4 GiB machine and larger give 1 GiB.
pub const fn sizing(free_bytes: u64, capacity: usize) -> (usize, u64) {
    if free_bytes < 768 * MIB {
        return (if capacity < 16 { capacity } else { 16 }, 4 * MIB);
    }
    let room = free_bytes.saturating_sub(KEPT_FREE) / 2;
    let mut pool = LARGEST_POOL;
    while pool > SMALLEST_POOL && pool > room {
        pool /= 2;
    }
    let records = pool / RECORD_SHARE;
    (if records > capacity as u64 { capacity } else { records as usize }, pool)
}
