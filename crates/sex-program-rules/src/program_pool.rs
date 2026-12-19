// SPDX-License-Identifier: GPL-3.0-only
//! What the kernel decides about the program row pool, as a pure table: which row an
//! `OPEN` takes, when a row may be closed, and what `LIST` reports. The kernel keeps the
//! mechanism (domain, view, tasks, grants) and asks this table; the numbers are those of
//! `sex_pdx::program_pool`. Host test: `tests/program_pool_rules.rs`.

pub const OK: u64 = 0;
pub const INVALID: u64 = 1;
pub const RETRY: u64 = 2;
pub const BUSY: u64 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    /// No run. `used` says the row's domain and view exist from an earlier run.
    Free { used: bool },
    /// The row's domain, view and grants are being made; nothing may read the row yet.
    Opening,
    /// Opened: everything a run needs is there, no program is loaded.
    Open,
    Running { task: u32 },
    /// The run ended; `owed` holds one bit per holder that has not let go.
    Ending { task: u32, owed: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool<const N: usize> { rows: [Row; N] }

impl<const N: usize> Pool<N> {
    pub const fn new() -> Self { Self { rows: [Row::Free { used: false }; N] } }
    pub const fn row(&self, row: usize) -> Option<Row> { if row < N { Some(self.rows[row]) } else { None } }

    /// The row an `OPEN` takes: a used free row before a fresh one (its domain and view
    /// are already there), the lowest of each. The row is held as `Opening` until
    /// `opened` or `abandon`, so a second `OPEN` cannot take it.
    pub fn reserve(&mut self) -> Result<(usize, bool), u64> {
        let pick = |want: bool| self.rows.iter().position(|row| *row == Row::Free { used: want });
        let (row, used) = match pick(true) { Some(row) => (row, true), None => (pick(false).ok_or(BUSY)?, false) };
        self.rows[row] = Row::Opening;
        Ok((row, used))
    }
    /// Everything was made in a reserved row: `OPEN` answers OK.
    pub fn opened(&mut self, row: usize) -> Result<(), u64> {
        if self.row(row) != Some(Row::Opening) { return Err(INVALID); }
        self.rows[row] = Row::Open;
        Ok(())
    }
    /// A program was loaded into an open row and its run `task` started.
    pub fn loaded(&mut self, row: usize, task: u32) -> Result<(), u64> {
        if task == 0 || self.row(row) != Some(Row::Open) { return Err(INVALID); }
        self.rows[row] = Row::Running { task };
        Ok(())
    }
    /// A reserved row could not be made. `used`: its domain and view exist (they did
    /// before, or the failed attempt made them and they are kept).
    pub fn abandon(&mut self, row: usize, used: bool) -> Result<(), u64> {
        if self.row(row) != Some(Row::Opening) { return Err(INVALID); }
        self.rows[row] = Row::Free { used };
        Ok(())
    }
    /// The run's main task ended. `owed`: the holders that must still let go.
    pub fn ended(&mut self, row: usize, task: u32, owed: u64) -> Result<(), u64> {
        if self.row(row) != Some(Row::Running { task }) { return Err(INVALID); }
        self.rows[row] = Row::Ending { task, owed };
        Ok(())
    }
    /// One or more holders let go of run `task`. Bits not owed are ignored.
    pub fn released(&mut self, row: usize, task: u32, holders: u64) -> Result<u64, u64> {
        match self.row(row) {
            Some(Row::Ending { task: held, owed }) if held == task => {
                let owed = owed & !holders;
                self.rows[row] = Row::Ending { task, owed };
                Ok(owed)
            }
            _ => Err(INVALID),
        }
    }
    /// `CLOSE`: the row becomes free when it never ran, or when its run has ended and
    /// nobody holds it.
    pub fn close(&mut self, row: usize) -> u64 {
        match self.row(row) {
            Some(Row::Ending { owed: 0, .. }) | Some(Row::Open) => { self.rows[row] = Row::Free { used: true }; OK }
            Some(Row::Ending { .. }) | Some(Row::Opening) => RETRY,
            Some(Row::Running { .. }) => BUSY,
            Some(Row::Free { .. }) | None => INVALID,
        }
    }
    /// `LIST` from `cursor`: up to `M` rows as (row, task, state) with state 0 free,
    /// 1 running, 2 ending, 3 open, and the next cursor (`N` at the end). A row that is being
    /// opened reads as free: its run does not exist yet.
    pub fn list<const M: usize>(&self, cursor: usize) -> Result<([Option<(usize, u32, u8)>; M], usize), u64> {
        if cursor > N { return Err(INVALID); }
        let mut out = [None; M];
        let mut next = cursor;
        for slot in out.iter_mut() {
            if next == N { break; }
            *slot = Some(match self.rows[next] {
                Row::Free { .. } | Row::Opening => (next, 0, 0),
                Row::Running { task } => (next, task, 1),
                Row::Ending { task, .. } => (next, task, 2),
                Row::Open => (next, 0, 3),
            });
            next += 1;
        }
        Ok((out, next))
    }
    pub fn running(&self) -> usize { self.rows.iter().filter(|row| matches!(row, Row::Running { .. })).count() }
}
