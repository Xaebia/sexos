// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The program row pool: the numbers the Shell, the holder services and the kernel share
//! for rows that are opened and closed at run time. A row is one program run's place: a
//! domain, a view and the fixed capability slots its holders use for it. This file is
//! data and arithmetic only; it grants nothing. The kernel makes every grant, at BOOT
//! for the slots and through `OPEN` for the run.
//!
//! Slot map (row `r`, counted from 0):
//!
//! | Holder  | Slots               | Order                               |
//! |---------|---------------------|-------------------------------------|
//! | Shell   | `264 + 4r ..= +3`   | lifecycle, close, activation, route |
//! | Display | `264 + 3r ..= +2`   | lifecycle, pixel, text              |
//! | Bell    | `264 + 2r ..= +1`   | lifecycle, ring                     |
//! | Pager   | `264 + r`           | lifecycle                           |
//! | Files   | `400 + 2r ..= +1`   | lifecycle, provider                 |
//! | Net     | `400 + 2r ..= +1`   | lifecycle, provider                 |
//!
//! Files and Net start at 400 because their tables already hold the Spindle and browser
//! provider slots at 300-308 and 340-351. In a row's own table slot 265 is the GPU
//! sweep slot (`nvidia_gpu::SWEEP_SLOT`); it is not part of this map.

/// Rows in the pool. Bounded by the domain id space (ids stay below 256) and by the
/// Shell's table: `264 + 4 * ROWS` must stay inside 1,024 slots.
pub const ROWS: usize = 33;
/// First pool slot in the Shell, Display, Bell and pager tables.
pub const BASE: usize = 264;
/// First pool slot in the Files and Net tables.
pub const PROVIDER_BASE: usize = 400;
/// Slots in one capability table (the kernel's `CAPABILITY_SLOT_COUNT`).
pub const TABLE_SLOTS: usize = 1024;
/// The Shell's slot for the pool itself. Only its holder may `OPEN`, `CLOSE` or `LIST`.
pub const POOL_SLOT: usize = 239;

/// The domain (and main task) of each row.
pub const TARGETS: [u32; ROWS] = [
    41, 42, 43, 44, 45, 46, 47, 48, 49, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68,
    69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holder { Shell, Display, Bell, Pager, Files, Net }
pub const HOLDERS: [Holder; 6] = [Holder::Shell, Holder::Display, Holder::Bell, Holder::Pager, Holder::Files, Holder::Net];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grant { Lifecycle, Close, Activation, Route, Pixel, Text, Ring, Provider }

impl Holder {
    /// What this holder is granted for every row, in slot order.
    pub const fn grants(self) -> &'static [Grant] {
        match self {
            Holder::Shell => &[Grant::Lifecycle, Grant::Close, Grant::Activation, Grant::Route],
            Holder::Display => &[Grant::Lifecycle, Grant::Pixel, Grant::Text],
            Holder::Bell => &[Grant::Lifecycle, Grant::Ring],
            Holder::Pager => &[Grant::Lifecycle],
            Holder::Files | Holder::Net => &[Grant::Lifecycle, Grant::Provider],
        }
    }
    pub const fn base(self) -> usize {
        match self { Holder::Files | Holder::Net => PROVIDER_BASE, _ => BASE }
    }
    /// One past the holder's last pool slot.
    pub const fn end(self) -> usize { self.base() + self.grants().len() * ROWS }
}

/// The slot `holder` uses for `grant` of `row`. `None`: no such row, or the holder is
/// not granted that for a row.
pub const fn slot(holder: Holder, grant: Grant, row: usize) -> Option<usize> {
    if row >= ROWS { return None; }
    let grants = holder.grants();
    let mut i = 0;
    while i < grants.len() {
        if grants[i] as u8 == grant as u8 { return Some(holder.base() + grants.len() * row + i); }
        i += 1;
    }
    None
}
/// The row and grant a holder's slot stands for.
pub const fn of_slot(holder: Holder, slot: usize) -> Option<(usize, Grant)> {
    if slot < holder.base() || slot >= holder.end() { return None; }
    let grants = holder.grants();
    let at = slot - holder.base();
    Some((at / grants.len(), grants[at % grants.len()]))
}
pub const fn row_of(target: u32) -> Option<usize> {
    let mut row = 0;
    while row < ROWS { if TARGETS[row] == target { return Some(row); } row += 1; }
    None
}
pub const fn target_of(row: usize) -> Option<u32> { if row < ROWS { Some(TARGETS[row]) } else { None } }

/// Shared-memory region id of a row's provider link.
pub const FILES_REGION_BASE: u32 = 0x5000 + 9;
pub const NET_REGION_BASE: u32 = 0x5100 + 12;
pub const fn region(holder: Holder, row: usize) -> Option<u32> {
    if row >= ROWS { return None; }
    match holder {
        Holder::Files => Some(FILES_REGION_BASE + row as u32),
        Holder::Net => Some(NET_REGION_BASE + row as u32),
        _ => None,
    }
}

const _: () = {
    assert!(Holder::Shell.end() <= PROVIDER_BASE && Holder::Files.end() <= TABLE_SLOTS);
    assert!(POOL_SLOT < BASE);
    let mut row = 0;
    while row < ROWS {
        assert!(TARGETS[row] != 0 && TARGETS[row] < 256);
        if row > 0 { assert!(TARGETS[row] > TARGETS[row - 1]); }
        row += 1;
    }
};

// The call. It is the program lifecycle query (`app_lifecycle::SYS_INFO`) made on
// `POOL_SLOT`; the second word names the operation.

/// The system call number (equal to `app_lifecycle::SYS_INFO`; `lib.rs` asserts it).
pub const SYS: u64 = 63;
/// Take a free row and make what a run needs in it (domain, view, grants). The word is
/// 0. Answers the row and its target. All or nothing: on any other status no row
/// changed. The Shell then loads the program through the row's activation slot with
/// `app_lifecycle::load_program`, the same path BOOT rows use.
pub const OPEN: u64 = 16;
/// Give a row back: one that was opened and never loaded, or one whose run has ended
/// and whose holders have all acknowledged. Its domain, view and slots stay and are
/// used again.
pub const CLOSE: u64 = 17;
/// Read up to `LIST_ENTRIES` rows from a cursor.
pub const LIST: u64 = 18;

pub const OK: u64 = 0;
pub const INVALID: u64 = 1;
pub const RETRY: u64 = 2;
pub const DENIED: u64 = 3;
/// `OPEN`: every row is in use. `CLOSE`: the run is still alive.
pub const BUSY: u64 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Never opened, or closed: `OPEN` may take it.
    Free = 0,
    /// A run is alive in it.
    Running = 1,
    /// The run has ended; holders are still letting go. `CLOSE` answers `RETRY`.
    Ending = 2,
    /// Opened, no program loaded yet.
    Open = 3,
}

/// One row as `LIST` reports it, packed in a word that is never zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry { pub row: u8, pub target: u16, pub task: u32, pub state: State }
impl Entry {
    pub const fn pack(self) -> u64 {
        (self.state as u64 + 1) << 56 | (self.row as u64) << 48 | (self.target as u64) << 32 | self.task as u64
    }
    pub const fn unpack(word: u64) -> Option<Self> {
        let state = match word >> 56 { 1 => State::Free, 2 => State::Running, 3 => State::Ending, 4 => State::Open, _ => return None };
        let entry = Self { row: (word >> 48) as u8, target: (word >> 32) as u16, task: word as u32, state };
        if entry.row as usize >= ROWS || TARGETS[entry.row as usize] != entry.target as u32 { return None; }
        if matches!(state, State::Free | State::Open) != (entry.task == 0) { return None; }
        Some(entry)
    }
}
pub const LIST_ENTRIES: usize = 3;
/// A `LIST` answer: the entries read and the cursor for the next call (`ROWS` at the end).
pub fn list_decode(words: [u64; 4]) -> Option<([Option<Entry>; LIST_ENTRIES], usize)> {
    let next = usize::try_from(words[3]).ok().filter(|next| *next <= ROWS)?;
    let mut out = [None; LIST_ENTRIES];
    let mut ended = false;
    for (slot, word) in out.iter_mut().zip(words) {
        if word == 0 { ended = true; continue; }
        if ended { return None; }
        *slot = Some(Entry::unpack(word)?);
    }
    Some((out, next))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Opened { pub row: usize, pub target: u32 }
/// Checks an `OPEN` answer before the Shell trusts its numbers.
pub fn opened(words: [u64; 2]) -> Option<Opened> {
    let row = usize::try_from(words[0]).ok()?;
    (target_of(row).map(u64::from) == Some(words[1])).then(|| Opened { row, target: words[1] as u32 })
}

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
fn call(op: u64, word: u64) -> Result<[u64; 4], u64> {
    let (status, a, b, c, d): (u64, u64, u64, u64, u64);
    unsafe { core::arch::asm!("syscall", inlateout("rax") SYS => status,
        in("rdi") POOL_SLOT as u64, inlateout("rsi") op => a, inlateout("rdx") word => b,
        lateout("r10") c, lateout("r8") d, out("rcx") _, out("r11") _, options(nostack)); }
    if status == OK { Ok([a, b, c, d]) } else { Err(status) }
}
/// Takes a free row. Load the program next, on `slot(Holder::Shell, Grant::Activation, row)`.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn open() -> Result<Opened, u64> {
    let r = call(OPEN, 0)?;
    opened([r[0], r[1]]).ok_or(INVALID)
}
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn close(row: usize) -> Result<(), u64> { call(CLOSE, row as u64).map(|_| ()) }
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn list(cursor: usize) -> Result<([Option<Entry>; LIST_ENTRIES], usize), u64> {
    list_decode(call(LIST, cursor as u64)?).ok_or(INVALID)
}
