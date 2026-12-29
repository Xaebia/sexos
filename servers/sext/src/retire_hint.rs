// SPDX-License-Identifier: GPL-3.0-only
//! What the pager does with the kernel's answer to a retire it asked for on an exit hint.
//!
//! The kernel repeats an exit hint until the row is retired, so a copy can still sit in
//! the pager's inbox when the retire succeeds. If the Shell starts the row's next run
//! before that copy is read, the copy still names the row, but the retire it leads to
//! answers for the new run: `LIVE` while it runs, or another task once it has ended.
//! Both mean "this hint is out of date". The new run gets hints of its own when it ends.

pub const RETRY: u64 = 2;
pub const LIVE: u64 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The hinted run's row is retired; `true` when it handed back a pool to keep.
    Retired(bool),
    /// Not yet: keep the hint and ask again.
    Wait,
    /// The row belongs to a later run: forget the hint.
    Stale,
    /// The kernel refused for a reason no hint explains.
    Broken(u64),
}

/// `answer` is the retired run's task and pool length, or the kernel's status.
pub fn verdict(hinted_task: u32, answer: Result<(u32, u64), u64>) -> Verdict {
    match answer {
        Ok((task, length)) if task == hinted_task => Verdict::Retired(length != 0),
        Ok(_) | Err(LIVE) => Verdict::Stale,
        Err(RETRY) => Verdict::Wait,
        Err(status) => Verdict::Broken(status),
    }
}
