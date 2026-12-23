// SPDX-License-Identifier: GPL-3.0-only
//! What each page-table entry of a forked program record means (`kernel/src/world_snapshot.rs`).
//!
//! A record's window has at most two worlds: the live one (its real leaf table) and the
//! parked one (a copy of the entries). A page is shared exactly when both name the same
//! frame, so no reference counts are kept. `COW` marks an entry that was writable before
//! the fork and must become private before it is written.

/// A PTE bit the processor ignores.
pub const COW: u64 = 1 << 9;
pub const WRITE: u64 = 2;
pub const FRAME: u64 = 0x000f_ffff_ffff_f000;

/// The entry both worlds hold after a fork: a writable page waits for its first write.
pub fn arm(entry: u64) -> u64 {
    if entry & WRITE != 0 { entry & !WRITE | COW } else { entry }
}
/// Whether the two worlds' entries for one page name the same frame.
pub fn shared(live: u64, parked: u64) -> bool {
    (live ^ parked) & FRAME == 0
}
/// The entry after a write to a `COW` page now held in `frame`, or once only one world is left.
pub fn own(entry: u64, frame: u64) -> u64 {
    if entry & COW != 0 { entry & !(COW | FRAME) | frame & FRAME | WRITE } else { entry }
}
/// The frame only `gone` names, to free when that world ends.
pub fn orphan(gone: u64, kept: u64) -> Option<u64> {
    (gone & FRAME != 0 && !shared(gone, kept)).then_some(gone & FRAME)
}
