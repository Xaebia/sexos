// SPDX-License-Identifier: GPL-3.0-only
//! What the kernel decides about the program row pool, as pure functions: which row an
//! `OPEN` takes, when a row may be given back, and what `LIST` reports. The kernel reads
//! each row's facts from its own program records and asks `serve`; it keeps no second
//! copy of a row's life. The numbers are those of `sex_pdx::program_pool`.
//! Host test: `tests/program_pool_rules.rs`.

pub const OK: u64 = 0;
pub const INVALID: u64 = 1;
pub const RETRY: u64 = 2;
pub const BUSY: u64 = 5;

/// `LIST` states (the numbers of `sex_pdx::program_pool::State`).
pub const FREE: u8 = 0;
pub const RUNNING: u8 = 1;
pub const ENDING: u8 = 2;
pub const OPEN: u8 = 3;

/// What the kernel's own program record says about one row, read under its lock. The
/// pool keeps no second copy of a row's life: its state is derived from these facts,
/// so it cannot drift from what the loader, the exit path and the release did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    /// `OPEN` took the row and no program has been loaded since.
    pub open: bool,
    /// The row has had a run.
    pub started: bool,
    /// A new run is being prepared (holders are forgetting the old one).
    pub preparing: bool,
    /// The last run's pages went back: every holder acknowledged and the pager released.
    pub released: bool,
    /// The run's main task has not exited.
    pub alive: bool,
}
impl Facts {
    pub const fn state(self) -> u8 {
        if self.open { OPEN }
        else if self.preparing { RUNNING }
        else if !self.started || self.released { FREE }
        else if self.alive { RUNNING }
        else { ENDING }
    }
    /// May `OPEN` take this row? `follows` says the row before it has started, which a
    /// row's first run waits for. `Err(RETRY)`: free but not yet; `Err(BUSY)`: in use.
    pub const fn take(self, follows: bool) -> Result<(), u64> {
        if self.state() != FREE { return Err(BUSY); }
        if self.started || follows { Ok(()) } else { Err(RETRY) }
    }
    /// `CLOSE`: an open row is given back and a free row stays free; a row whose holders
    /// have not let go answers `RETRY`, a live run `BUSY`.
    pub const fn close(self) -> u64 {
        match self.state() { OPEN | FREE => OK, ENDING => RETRY, _ => BUSY }
    }
}

/// One row as the kernel read it for a pool call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen {
    pub facts: Facts,
    /// The row before it has started (see `Facts::take`).
    pub follows: bool,
    pub target: u32,
    pub task: u32,
}
/// The call numbers and the size of a `LIST` answer (`sex_pdx::program_pool`).
pub const CALL_OPEN: u64 = 16;
pub const CALL_CLOSE: u64 = 17;
pub const CALL_LIST: u64 = 18;
pub const LIST_ENTRIES: usize = 3;
/// A `LIST` word (`sex_pdx::program_pool::Entry::pack`): never zero, no task unless a run exists.
pub const fn entry(row: usize, seen: Seen) -> u64 {
    let state = seen.facts.state();
    let task = if state == FREE || state == OPEN { 0 } else { seen.task as u64 };
    (state as u64 + 1) << 56 | (row as u64) << 48 | (seen.target as u64) << 32 | task
}
/// Answers one pool call from the rows as read (`None`: no such row). The second value
/// is the one change the kernel then makes: this row's open mark, set or cleared.
/// `OPEN` takes the lowest row that may be taken; when none may, it says whether
/// waiting can help (`RETRY`) or every row is in use (`BUSY`).
pub fn serve<const N: usize>(op: u64, word: u64, rows: &[Option<Seen>; N]) -> Result<([u64; 5], Option<(usize, bool)>), u64> {
    let row = if word < N as u64 { word as usize } else { N };
    match op {
        CALL_OPEN => {
            if word != 0 { return Err(INVALID); }
            let mut status = BUSY;
            for (row, seen) in rows.iter().enumerate() {
                let Some(seen) = seen else { continue };
                match seen.facts.take(seen.follows) {
                    Ok(()) => return Ok(([0, row as u64, seen.target as u64, 0, 0], Some((row, true)))),
                    Err(why) => if why == RETRY { status = RETRY },
                }
            }
            Err(status)
        }
        CALL_CLOSE => {
            let Some(Some(seen)) = rows.get(row) else { return Err(INVALID) };
            match seen.facts.close() { OK => Ok(([0; 5], Some((row, false)))), why => Err(why) }
        }
        CALL_LIST => {
            if word > N as u64 { return Err(INVALID); }
            let (mut out, mut count, mut next) = ([0; 5], 0, row);
            while next < N && count < LIST_ENTRIES {
                if let Some(seen) = rows[next] { count += 1; out[count] = entry(next, seen); }
                next += 1;
            }
            out[4] = next as u64;
            Ok((out, None))
        }
        _ => Err(INVALID),
    }
}
